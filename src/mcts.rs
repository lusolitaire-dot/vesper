//! Experimental CPU PUCT-MCTS search backend for Vesper (Monty/Princhess-style).
//!
//! Architecture:
//! - Contiguous arena (`Vec<MctsNode>` + `Vec<MctsEdge>`) — zero per-node heap
//!   allocations, 24 B/node + 16 B/edge (8 edges per 128 B Apple Silicon cache line).
//! - Value head: Vesper's incremental `v6-1024` / SCReLU / SF15 NNUE (via `Finny`
//!   + incremental `make_move`/`unmake_move` along the descent path), with optional
//!   lightweight capture-only `mcts_qsearch` at leaves to avoid horizon hanging pieces.
//! - Policy prior: Vesper's Lc0-distilled sparse policy head (`crate::policy::Ctx`)
//!   with softmax temperature and a small tactical check boost.
//! - Selection: Lc0 logarithmic PUCT + Monty Gini-impurity dynamic exploration +
//!   visited-policy-scaled FPU + exact MCTS-Solver terminal/mate propagation.

use crate::eval::{self, EvalCore};
use crate::movegen::MoveList;
use crate::nnue::FinnyTable;
use crate::policy;
use crate::position::Position;
use crate::screlu::ScreluFinny;
use crate::search::{Limits, Searcher, INF, MATE, MATE_IN_MAX, PONDERING, SHOW_WDL, STOP_REQUESTED};
use crate::types::*;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const TERM_NONE: u8 = 0;
const TERM_DRAW: u8 = 1;
const TERM_WIN: u8 = 2; // side-to-move at THIS node has a proven win
const TERM_LOSS: u8 = 3; // side-to-move at THIS node is proven lost

const FLAG_EXPANDED: u8 = 1;
const FLAG_SCOUTED: u8 = 2;
const EVAL_SCALE_CP: f32 = 320.0;
const MAX_TREE_PLY: usize = 128;

#[derive(Clone, Copy)]
#[repr(C)]
struct MctsEdge {
    mv: Move,
    policy: u16, // fixed-point prior in [1, 65535]
    child: u32,  // index into `nodes`, 0 = unexpanded
    visits: u32, // N(s, a)
    q_mean: f32, // mean value in [0, 1] from PARENT's side-to-move POV
}

#[derive(Clone, Copy)]
#[repr(C)]
struct MctsNode {
    first_edge: u32,
    num_edges: u16,
    terminal: u8,
    flags: u8,
    visits: u32,
    q_mean: f32, // mean value in [0, 1] from THIS node's side-to-move POV
    gini: f32,   // sum(p_i^2) in (0, 1] for Monty-style dynamic cpuct
    eval_v: f32, // initial leaf value in [0, 1]
}

impl MctsNode {
    #[inline]
    fn new(eval_v: f32, terminal: u8) -> Self {
        MctsNode {
            first_edge: 0,
            num_edges: 0,
            terminal,
            flags: 0,
            visits: 0,
            q_mean: eval_v,
            gini: 0.25,
            eval_v,
        }
    }

    #[inline]
    fn is_expanded(&self) -> bool {
        (self.flags & FLAG_EXPANDED) != 0
    }
}

#[derive(Clone, Copy)]
pub struct MctsConfig {
    pub use_qsearch: bool,
    pub use_scout: bool,
    pub cpuct: f32,
    pub cpuct_factor: f32,
    pub cpuct_base: f32,
    pub fpu_reduction: f32,
    pub root_fpu_reduction: f32,
    pub policy_temp: f32,
    pub root_policy_temp: f32,
    pub hash_mb: usize,
}

impl Default for MctsConfig {
    fn default() -> Self {
        MctsConfig {
            use_qsearch: false,
            use_scout: true,
            cpuct: 1.45,
            cpuct_factor: 2.0,
            cpuct_base: 19_652.0,
            fpu_reduction: 0.33,
            root_fpu_reduction: 0.12,
            policy_temp: 1.05,
            root_policy_temp: 1.25,
            hash_mb: 64,
        }
    }
}

const EVAL_TT_BITS: usize = 18; // 262,144 entries (~4 MB)
const EVAL_TT_SIZE: usize = 1 << EVAL_TT_BITS;
const EVAL_TT_MASK: usize = EVAL_TT_SIZE - 1;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct EvalTTEntry {
    key: u64,
    eval_v: f32,
    _pad: u32,
}

pub struct MctsArena {
    nodes: Vec<MctsNode>,
    edges: Vec<MctsEdge>,
    eval_tt: Vec<EvalTTEntry>,
    last_root_pos: Option<Position>,
    max_nodes: usize,
    max_edges: usize,
}

impl MctsArena {
    pub fn new(hash_mb: usize) -> Self {
        let bytes = hash_mb.max(16) * 1024 * 1024;
        // Budget ~24B/node + ~30 edges * 16B/edge ≈ 504 B per expanded node,
        // while most nodes stay unexpanded leaves (average ~80 B/node).
        let max_nodes = (bytes / 88).clamp(32_768, 16_000_000);
        let max_edges = ((bytes - max_nodes * 24) / 16).clamp(131_072, 64_000_000);
        MctsArena {
            nodes: Vec::with_capacity(max_nodes.min(262_144)),
            edges: Vec::with_capacity(max_edges.min(1_048_576)),
            eval_tt: vec![EvalTTEntry::default(); EVAL_TT_SIZE],
            last_root_pos: None,
            max_nodes,
            max_edges,
        }
    }

    pub fn resize(&mut self, hash_mb: usize) {
        *self = MctsArena::new(hash_mb);
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.eval_tt.fill(EvalTTEntry::default());
        self.last_root_pos = None;
    }

    #[inline]
    fn has_capacity(&self, extra_edges: usize) -> bool {
        self.nodes.len() + 2 <= self.max_nodes && self.edges.len() + extra_edges <= self.max_edges
    }

    /// Attempt to find `target_key` at the previous root (0 plies), any child
    /// (1 ply), or any grandchild (2 plies = our move + opponent reply), and
    /// compact only that live subtree into `nodes`/`edges` (preserving all visits
    /// and backed-up Q values across moves!).
    fn try_reuse_subtree(&mut self, target_key: u64) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let Some(mut prev) = self.last_root_pos.clone() else {
            return false;
        };

        let mut found_idx: Option<usize> = None;
        if prev.zobrist == target_key {
            found_idx = Some(0);
        } else if self.nodes[0].is_expanded() {
            let r_start = self.nodes[0].first_edge as usize;
            let r_end = r_start + self.nodes[0].num_edges as usize;
            'outer: for ei1 in r_start..r_end {
                let e1 = self.edges[ei1];
                if e1.child == 0 {
                    continue;
                }
                prev.make_move(e1.mv);
                if prev.zobrist == target_key {
                    found_idx = Some(e1.child as usize);
                    prev.unmake_move(e1.mv);
                    break 'outer;
                }
                let c1 = self.nodes[e1.child as usize];
                if c1.is_expanded() && c1.visits >= 4 {
                    let c_start = c1.first_edge as usize;
                    let c_end = c_start + c1.num_edges as usize;
                    for ei2 in c_start..c_end {
                        let e2 = self.edges[ei2];
                        if e2.child == 0 || e2.visits == 0 {
                            continue;
                        }
                        prev.make_move(e2.mv);
                        if prev.zobrist == target_key {
                            found_idx = Some(e2.child as usize);
                            prev.unmake_move(e2.mv);
                            prev.unmake_move(e1.mv);
                            break 'outer;
                        }
                        prev.unmake_move(e2.mv);
                    }
                }
                prev.unmake_move(e1.mv);
            }
        }

        let Some(sub_root) = found_idx else {
            self.nodes.clear();
            self.edges.clear();
            return false;
        };

        if sub_root == 0 {
            // Exact same root position — keep entire tree intact.
            return true;
        }
        if self.nodes[sub_root].visits < 8 || !self.nodes[sub_root].is_expanded() {
            self.nodes.clear();
            self.edges.clear();
            return false;
        }

        // Compact live subtree rooted at `sub_root` via iterative BFS.
        let est_nodes = (self.nodes[sub_root].visits as usize).min(self.nodes.len());
        let mut new_nodes: Vec<MctsNode> = Vec::with_capacity(est_nodes.max(256));
        let mut new_edges: Vec<MctsEdge> = Vec::with_capacity((est_nodes * 3).min(self.edges.len()).max(1024));
        let mut queue: Vec<(usize, usize)> = Vec::with_capacity(est_nodes.max(256));

        let mut root_copy = self.nodes[sub_root];
        if root_copy.terminal == TERM_DRAW {
            root_copy.terminal = TERM_NONE;
        }
        root_copy.first_edge = 0;
        new_nodes.push(root_copy);
        queue.push((sub_root, 0));

        let mut qh = 0usize;
        while qh < queue.len() {
            let (old_idx, new_idx) = queue[qh];
            qh += 1;
            let old_node = self.nodes[old_idx];
            if !old_node.is_expanded() || old_node.num_edges == 0 {
                new_nodes[new_idx].first_edge = 0;
                new_nodes[new_idx].num_edges = 0;
                continue;
            }
            let old_start = old_node.first_edge as usize;
            let old_end = old_start + old_node.num_edges as usize;
            let new_first = new_edges.len() as u32;
            new_nodes[new_idx].first_edge = new_first;
            new_nodes[new_idx].num_edges = old_node.num_edges;

            for ei in old_start..old_end {
                let mut e = self.edges[ei];
                if e.child != 0 {
                    let old_child = e.child as usize;
                    let mut child_copy = self.nodes[old_child];
                    // Clear path-dependent draws on reused subtrees so repetitions
                    // relative to the new root are always re-checked accurately.
                    if child_copy.terminal == TERM_DRAW && child_copy.num_edges > 0 {
                        child_copy.terminal = TERM_NONE;
                    }
                    let new_child_idx = new_nodes.len();
                    new_nodes.push(child_copy);
                    e.child = new_child_idx as u32;
                    queue.push((old_child, new_child_idx));
                }
                new_edges.push(e);
            }
        }

        self.nodes = new_nodes;
        self.edges = new_edges;
        true
    }
}

#[inline]
fn cp_to_winprob(cp: i32) -> f32 {
    if cp >= MATE_IN_MAX {
        return 1.0;
    }
    if cp <= -MATE_IN_MAX {
        return 0.0;
    }
    1.0 / (1.0 + (-(cp as f32) / EVAL_SCALE_CP).exp())
}

#[inline]
fn winprob_to_cp(q: f32) -> i32 {
    let qc = q.clamp(1e-4, 1.0 - 1e-4);
    (-EVAL_SCALE_CP * (1.0 / qc - 1.0).ln()).round() as i32
}

#[inline]
fn eval_static_cp(
    pos: &mut Position,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> i32 {
    let raw = eval::evaluate_with_finny(pos, net, Some(finny), Some(screlu_finny));
    let mut damped = if pos.halfmove > 20 {
        raw * (200 - pos.halfmove as i32) / 200
    } else {
        raw
    };
    damped = damped * pos.endgame_scale_factor(damped) / 64;
    damped
}

#[inline]
fn eval_static_cached(
    arena: &mut MctsArena,
    pos: &mut Position,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> f32 {
    if pos.halfmove <= 20 {
        let key = pos.zobrist;
        let slot = (key as usize) & EVAL_TT_MASK;
        let entry = arena.eval_tt[slot];
        if entry.key == key {
            return entry.eval_v;
        }
        let cp = eval_static_cp(pos, net, finny, screlu_finny);
        let ev = cp_to_winprob(cp);
        arena.eval_tt[slot] = EvalTTEntry {
            key,
            eval_v: ev,
            _pad: 0,
        };
        ev
    } else {
        let cp = eval_static_cp(pos, net, finny, screlu_finny);
        cp_to_winprob(cp)
    }
}

/// NNUE Tactical Scout: cheaply peeks 1 ply ahead across unvisited/low-visit
/// moves using Vesper's incremental `v6-1024` NNUE (~180 ns/move).
/// - Instantly catches checkmate-in-1 (sets `TERM_WIN` on the node & winning edge).
/// - Detects sudden eval spikes (`my_v - base_v > 0.06`) in low-policy moves and
///   boosts their PUCT policy prior so tactical refutations and sacrifices are
///   explored immediately instead of waiting tens of thousands of rollouts.
/// - Populates `eval_tt` as a free side-effect so PUCT pays zero duplicate eval cost.
/// Returns `Some(winning_edge_idx)` if a mate-in-1 was proven.
fn scout_node(
    arena: &mut MctsArena,
    node_idx: usize,
    pos: &mut Position,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> Option<usize> {
    let node = arena.nodes[node_idx];
    if !node.is_expanded() || node.num_edges == 0 || (node.flags & FLAG_SCOUTED) != 0 {
        return None;
    }
    arena.nodes[node_idx].flags |= FLAG_SCOUTED;

    let start = node.first_edge as usize;
    let end = start + node.num_edges as usize;
    let base_v = node.q_mean;

    let us_occ = pos.occ[pos.stm.idx()];
    let dc_cands = pos.blockers_for_king(pos.stm.flip()) & us_occ;
    let csq = pos.check_squares();

    let n_edges = (end - start).min(256);
    let mut old_p = [0.0f32; 256];
    let mut my_vs = [0.0f32; 256];
    let mut max_v = f32::NEG_INFINITY;
    for i in 0..n_edges {
        old_p[i] = (arena.edges[start + i].policy as f32) * (1.0 / 65535.0);
        my_vs[i] = (base_v - 0.12).max(0.01);
    }

    for i in 0..n_edges {
        let ei = start + i;
        let e = arena.edges[ei];
        let gives_chk = pos.gives_check_fast(e.mv, &csq, dc_cands);
        let is_cap = e.mv.is_ep() || e.mv.is_promo() || pos.board[e.mv.to() as usize] != EMPTY;
        let see_ok = !is_cap || pos.see_ge(e.mv, 0);
        if !see_ok && !gives_chk {
            if my_vs[i] > max_v {
                max_v = my_vs[i];
            }
            continue;
        }
        pos.make_move(e.mv);

        // Instant checkmate-in-1 check when the move gives check!
        if gives_chk {
            let opp_occ = pos.occ[pos.stm.idx()];
            let opp_pinned = pos.blockers_for_king(pos.stm) & opp_occ;
            let mut ml = MoveList::new();
            pos.generate_evasions(&mut ml);
            let mut any_legal = false;
            for j in 0..ml.len {
                if pos.is_legal_fast(ml.get(j), opp_pinned, true) {
                    any_legal = true;
                    break;
                }
            }
            if !any_legal {
                pos.unmake_move(e.mv);
                arena.nodes[node_idx].terminal = TERM_WIN;
                arena.nodes[node_idx].q_mean = 1.0;
                arena.edges[ei].q_mean = 1.0;
                arena.edges[ei].policy = 65535;
                arena.edges[ei].visits = arena.edges[ei].visits.max(1);
                if arena.edges[ei].child == 0 && arena.has_capacity(0) {
                    let cidx = arena.nodes.len();
                    let mut cn = MctsNode::new(0.0, TERM_LOSS);
                    cn.visits = 1;
                    arena.nodes.push(cn);
                    arena.edges[ei].child = cidx as u32;
                } else if arena.edges[ei].child != 0 {
                    let cidx = arena.edges[ei].child as usize;
                    arena.nodes[cidx].terminal = TERM_LOSS;
                    arena.nodes[cidx].q_mean = 0.0;
                }
                return Some(ei);
            }
            if !see_ok {
                pos.unmake_move(e.mv);
                if my_vs[i] > max_v {
                    max_v = my_vs[i];
                }
                continue;
            }
        }

        let child_v = eval_static_cached(arena, pos, net, finny, screlu_finny);
        pos.unmake_move(e.mv);

        let mv_val = 1.0 - child_v;
        my_vs[i] = mv_val;
        if mv_val > max_v {
            max_v = mv_val;
        }
    }

    // Blend 60% Lc0-distilled linear policy + 40% 1-ply v6-1024 NNUE value softmax!
    // Surfaces sudden tactical spikes & suppresses obvious 1-ply blunders at <3% NPS cost.
    let inv_temp = 1.0 / 0.08f32;
    let mut sum_exp = 0.0f32;
    let mut val_p = [0.0f32; 256];
    for i in 0..n_edges {
        let ex = ((my_vs[i] - max_v) * inv_temp).exp();
        val_p[i] = ex;
        sum_exp += ex;
    }
    if sum_exp > 0.0 {
        let inv_s = 1.0 / sum_exp;
        let mut gini = 0.0f32;
        for i in 0..n_edges {
            let p = (0.60 * old_p[i] + 0.40 * (val_p[i] * inv_s)).clamp(1e-5, 1.0);
            gini += p * p;
            arena.edges[start + i].policy = (p * 65535.0).round().clamp(1.0, 65535.0) as u16;
        }
        arena.nodes[node_idx].gini = gini;
    }
    None
}

/// Fast, bounded capture-only qsearch for MCTS leaf evaluation so static NNUE
/// doesn't mis-evaluate hanging pieces right after a capture or sacrifice.
fn mcts_qsearch(
    pos: &mut Position,
    mut alpha: i32,
    beta: i32,
    qs_ply: u8,
    in_check: bool,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> i32 {
    if qs_ply >= 6 {
        return eval_static_cp(pos, net, finny, screlu_finny);
    }

    let stand_pat = if in_check {
        -INF
    } else {
        let sp = eval_static_cp(pos, net, finny, screlu_finny);
        if sp >= beta {
            return sp;
        }
        if sp > alpha {
            alpha = sp;
        }
        sp
    };

    let mut ml = MoveList::new();
    if in_check {
        pos.generate_evasions(&mut ml);
    } else {
        pos.generate_captures(&mut ml);
    }
    if ml.len == 0 {
        return if in_check { -MATE + qs_ply as i32 } else { stand_pat };
    }

    let us_occ = pos.occ[pos.stm.idx()];
    let pinned = pos.blockers_for_king(pos.stm) & us_occ;
    let dc_cands = pos.blockers_for_king(pos.stm.flip()) & us_occ;
    let csq = pos.check_squares();

    // Order captures by MVV-LVA (small inline array, zero heap alloc).
    let n = ml.len.min(128);
    let mut scores = [0i32; 128];
    for i in 0..n {
        let m = ml.get(i);
        scores[i] = if m.is_ep() {
            100 * eval::MG_VALUE[PAWN] - eval::MG_VALUE[PAWN]
        } else {
            let vic = pos.board[m.to() as usize];
            if vic == EMPTY {
                if m.is_promo() {
                    1000 + eval::MG_VALUE[m.promo_pt()]
                } else {
                    0
                }
            } else {
                let att = piece_type(pos.board[m.from() as usize]);
                100 * eval::MG_VALUE[piece_type(vic)] - eval::MG_VALUE[att]
            }
        };
    }

    let mut best = stand_pat;
    let mut legal = 0u32;
    for i in 0..n {
        let mut bi = i;
        let mut bs = scores[i];
        for j in (i + 1)..n {
            if scores[j] > bs {
                bs = scores[j];
                bi = j;
            }
        }
        let m = ml.get(bi);
        if bi != i {
            scores[bi] = scores[i];
            ml.set(bi, ml.get(i));
        }
        if !in_check {
            if m.is_promo() && m.promo_pt() != QUEEN {
                continue;
            }
            if !m.is_ep() && !m.is_promo() {
                let pc = pos.board[m.to() as usize];
                if pc != EMPTY && stand_pat + eval::MG_VALUE[piece_type(pc)] + 200 < alpha {
                    continue;
                }
            }
            if !pos.see_ge(m, 0) {
                continue;
            }
        }
        if !pos.is_legal_fast(m, pinned, in_check) {
            continue;
        }
        let child_ic = pos.gives_check_fast(m, &csq, dc_cands);
        pos.make_move(m);
        legal += 1;
        let sc = -mcts_qsearch(pos, -beta, -alpha, qs_ply + 1, child_ic, net, finny, screlu_finny);
        pos.unmake_move(m);
        if sc > best {
            best = sc;
            if sc > alpha {
                alpha = sc;
                if sc >= beta {
                    break;
                }
            }
        }
    }

    if in_check && legal == 0 {
        return -MATE + qs_ply as i32;
    }
    best
}

fn eval_leaf(
    pos: &mut Position,
    in_check: bool,
    use_qsearch: bool,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> (f32, u8) {
    if use_qsearch {
        let cp = mcts_qsearch(pos, -INF, INF, 0, in_check, net, finny, screlu_finny);
        if cp >= MATE_IN_MAX {
            return (1.0, TERM_WIN);
        }
        if cp <= -MATE_IN_MAX {
            return (0.0, TERM_LOSS);
        }
        (cp_to_winprob(cp), TERM_NONE)
    } else {
        let cp = eval_static_cp(pos, net, finny, screlu_finny);
        (cp_to_winprob(cp), TERM_NONE)
    }
}

/// Expand `node_idx`: generate legal moves, compute softmax policy priors from
/// Vesper's Lc0-distilled sparse policy head, and detect checkmate/stalemate.
/// Returns `(leaf_v, terminal)` if terminal, or `None` if expanded cleanly.
fn expand_node(
    arena: &mut MctsArena,
    node_idx: usize,
    pos: &mut Position,
    in_check: bool,
    is_root: bool,
    searchmoves: &[Move],
    cfg: &MctsConfig,
) -> Option<(f32, u8)> {
    let us_occ = pos.occ[pos.stm.idx()];
    let pinned = pos.blockers_for_king(pos.stm) & us_occ;
    let dc_cands = pos.blockers_for_king(pos.stm.flip()) & us_occ;
    let csq = pos.check_squares();

    let mut ml = MoveList::new();
    if in_check {
        pos.generate_evasions(&mut ml);
    } else {
        pos.generate_pseudo(&mut ml);
    }

    let mut legal_moves = [Move::NULL; 256];
    let mut n_legal = 0usize;
    for i in 0..ml.len {
        let m = ml.get(i);
        if is_root && !searchmoves.is_empty() && !searchmoves.contains(&m) {
            continue;
        }
        if pos.is_legal_fast(m, pinned, in_check) {
            legal_moves[n_legal] = m;
            n_legal += 1;
        }
    }

    if n_legal == 0 {
        let (v, term) = if in_check {
            (0.0, TERM_LOSS)
        } else {
            (0.5, TERM_DRAW)
        };
        let node = &mut arena.nodes[node_idx];
        node.terminal = term;
        node.flags |= FLAG_EXPANDED;
        node.eval_v = v;
        return Some((v, term));
    }

    if !arena.has_capacity(n_legal) {
        return None;
    }

    // Policy priors from Vesper's Lc0-distilled v6 sparse policy head + small check boost.
    let pctx = policy::Ctx::new(pos);
    let temp = if is_root {
        cfg.root_policy_temp
    } else {
        cfg.policy_temp
    };
    let inv_scale = 1.0 / (1000.0 * temp.max(0.1));

    let mut logits = [0.0f32; 256];
    let mut max_logit = f32::NEG_INFINITY;
    for i in 0..n_legal {
        let m = legal_moves[i];
        let mut l = (pctx.raw_score(pos, m) as f32) * inv_scale;
        if pos.gives_check_fast(m, &csq, dc_cands) {
            l += 0.35;
        }
        if l > max_logit {
            max_logit = l;
        }
        logits[i] = l;
    }

    let mut sum_exp = 0.0f32;
    let mut probs = [0.0f32; 256];
    for i in 0..n_legal {
        let e = (logits[i] - max_logit).exp();
        probs[i] = e;
        sum_exp += e;
    }
    let inv_sum = if sum_exp > 0.0 {
        1.0 / sum_exp
    } else {
        1.0 / (n_legal as f32)
    };

    let first_edge = arena.edges.len() as u32;
    let mut gini = 0.0f32;
    for i in 0..n_legal {
        let p = probs[i] * inv_sum;
        gini += p * p;
        let p_u16 = (p * 65535.0).round().clamp(1.0, 65535.0) as u16;
        arena.edges.push(MctsEdge {
            mv: legal_moves[i],
            policy: p_u16,
            child: 0,
            visits: 0,
            q_mean: 0.5,
        });
    }

    let node = &mut arena.nodes[node_idx];
    node.first_edge = first_edge;
    node.num_edges = n_legal as u16;
    node.gini = gini;
    node.flags |= FLAG_EXPANDED;
    None
}

/// Select the best child edge index at `node_idx` using Lc0 PUCT + Monty Gini
/// scaling + visited-policy FPU + exact MCTS-Solver mate avoidance/selection.
#[inline]
fn select_edge(arena: &MctsArena, node_idx: usize, is_root: bool, cfg: &MctsConfig) -> usize {
    let node = arena.nodes[node_idx];
    let start = node.first_edge as usize;
    let end = start + node.num_edges as usize;

    let mut visited_policy = 0.0f32;
    let mut total_child_visits = 0u32;
    let mut all_children_win = true;

    for ei in start..end {
        let e = arena.edges[ei];
        if e.child != 0 {
            let ct = arena.nodes[e.child as usize].terminal;
            if ct == TERM_LOSS {
                // Child is proven lost for opponent -> immediate proven win for us!
                return ei;
            }
            if ct != TERM_WIN {
                all_children_win = false;
            }
        } else {
            all_children_win = false;
        }
        if e.visits > 0 {
            visited_policy += (e.policy as f32) * (1.0 / 65535.0);
            total_child_visits += e.visits;
        }
    }

    let fpu_red = if is_root {
        cfg.root_fpu_reduction
    } else {
        cfg.fpu_reduction
    };
    let fpu = (node.q_mean - fpu_red * visited_policy.sqrt()).clamp(0.0, 1.0);

    let n_parent = total_child_visits.max(1) as f32;
    let cpuct_log = 1.0 + cfg.cpuct_factor * ((n_parent + cfg.cpuct_base) / cfg.cpuct_base).ln();
    let gini_mult = (1.0 - 0.5 * (node.gini - 0.25)).clamp(0.65, 1.50);
    let explore_mult = cfg.cpuct * cpuct_log * gini_mult * n_parent.sqrt();

    let mut best_ei = start;
    let mut best_score = f32::NEG_INFINITY;

    for ei in start..end {
        let e = arena.edges[ei];
        // Skip proven losing moves unless every legal move loses.
        if !all_children_win && e.child != 0 && arena.nodes[e.child as usize].terminal == TERM_WIN {
            continue;
        }
        let q = if e.visits > 0 { e.q_mean } else { fpu };
        let p = (e.policy as f32) * (1.0 / 65535.0);
        let u = explore_mult * p / (1.0 + e.visits as f32);
        let sc = q + u;
        if sc > best_score {
            best_score = sc;
            best_ei = ei;
        }
    }
    best_ei
}

fn extract_pv(arena: &MctsArena, root_idx: usize, max_len: usize) -> Vec<Move> {
    let mut pv = Vec::with_capacity(max_len);
    let mut cur = root_idx;
    for _ in 0..max_len {
        let node = arena.nodes[cur];
        if !node.is_expanded() || node.num_edges == 0 {
            break;
        }
        let start = node.first_edge as usize;
        let end = start + node.num_edges as usize;
        let mut best_ei = None;
        let mut best_key = (0u8, 0u32, f32::NEG_INFINITY);
        for ei in start..end {
            let e = arena.edges[ei];
            if e.visits == 0 && best_ei.is_some() {
                continue;
            }
            let win_rank = if e.child != 0 {
                match arena.nodes[e.child as usize].terminal {
                    TERM_LOSS => 2, // winning move for stm
                    TERM_WIN => 0,  // losing move for stm
                    _ => 1,
                }
            } else {
                1
            };
            let key = (win_rank, e.visits, e.q_mean);
            if best_ei.is_none() || key.0 > best_key.0 || (key.0 == best_key.0 && (key.1 > best_key.1 || (key.1 == best_key.1 && key.2 > best_key.2))) {
                best_key = key;
                best_ei = Some(ei);
            }
        }
        let Some(ei) = best_ei else { break };
        let e = arena.edges[ei];
        pv.push(e.mv);
        if e.child == 0 || e.visits == 0 {
            break;
        }
        cur = e.child as usize;
    }
    pv
}

fn best_root_edges(arena: &MctsArena, root_idx: usize) -> (Option<usize>, Option<usize>) {
    let node = arena.nodes[root_idx];
    let start = node.first_edge as usize;
    let end = start + node.num_edges as usize;
    let mut best1: Option<usize> = None;
    let mut best2: Option<usize> = None;

    let rank_of = |ei: usize| -> (u8, u32, i32) {
        let e = arena.edges[ei];
        let win_rank = if e.child != 0 {
            match arena.nodes[e.child as usize].terminal {
                TERM_LOSS => 2,
                TERM_WIN => 0,
                _ => 1,
            }
        } else {
            1
        };
        (win_rank, e.visits, (e.q_mean * 1_000_000.0) as i32)
    };

    for ei in start..end {
        let r = rank_of(ei);
        if best1.map_or(true, |b1| r > rank_of(b1)) {
            best2 = best1;
            best1 = Some(ei);
        } else if best2.map_or(true, |b2| r > rank_of(b2)) {
            best2 = Some(ei);
        }
    }
    (best1, best2)
}

fn compute_time_budget(pos: &Position, limits: &Limits, overhead_ms: u64) -> (Option<Duration>, Option<Duration>, bool) {
    if limits.infinite || limits.ponder {
        return (None, None, false);
    }
    if let Some(mt) = limits.movetime {
        let d = Duration::from_millis(mt.saturating_sub(overhead_ms.min(mt / 4)).max(1));
        return (Some(d), Some(d), false);
    }
    let (rem, inc) = match pos.stm {
        Color::White => (limits.wtime, limits.winc),
        Color::Black => (limits.btime, limits.binc),
    };
    if let Some(rem_ms) = rem {
        let rem_u = rem_ms.max(1) as u64;
        let inc_u = inc.unwrap_or(0).max(0) as u64;
        let avail = rem_u.saturating_sub(overhead_ms).max(1);
        let mtg = limits.movestogo.unwrap_or(28).clamp(4, 60) as u64;
        let base = avail / mtg + (inc_u * 3) / 4;
        let soft_ms = base.clamp(1, (avail * 4) / 10 + 1);
        let hard_ms = (soft_ms * 3).min((avail * 6) / 10 + 1).max(soft_ms);
        return (
            Some(Duration::from_millis(soft_ms)),
            Some(Duration::from_millis(hard_ms)),
            true,
        );
    }
    (None, None, false)
}

fn print_mcts_info(
    pos: &Position,
    avg_depth: u32,
    max_depth: usize,
    q: f32,
    terminal: u8,
    visits: u64,
    elapsed: Duration,
    pv: &[Move],
) {
    let ms = elapsed.as_millis().max(1) as u64;
    let nps = visits * 1000 / ms;
    let score_str = match terminal {
        TERM_WIN => format!("mate {}", ((pv.len() + 1) / 2).max(1)),
        TERM_LOSS => format!("mate -{}", ((pv.len() + 1) / 2).max(1)),
        _ => format!("cp {}", winprob_to_cp(q)),
    };
    let pv_str: Vec<String> = pv.iter().map(|&m| pos.format_uci_move(m)).collect();
    if SHOW_WDL.load(Ordering::Relaxed) {
        let w = (q * 1000.0).round().clamp(0.0, 1000.0) as i32;
        let l = 1000 - w;
        println!(
            "info depth {} seldepth {} score {} wdl {} 0 {} nodes {} nps {} time {} pv {}",
            avg_depth.max(1),
            max_depth.max(1),
            score_str,
            w,
            l,
            visits,
            nps,
            ms,
            pv_str.join(" ")
        );
    } else {
        println!(
            "info depth {} seldepth {} score {} nodes {} nps {} time {} pv {}",
            avg_depth.max(1),
            max_depth.max(1),
            score_str,
            visits,
            nps,
            ms,
            pv_str.join(" ")
        );
    }
}

/// Run PUCT-MCTS search using `searcher`'s NNUE snapshot, Finny caches, and
/// reusable MCTS arena.
pub fn search_mcts(searcher: &mut Searcher, pos: &mut Position, limits: &Limits) -> (Move, i32) {
    STOP_REQUESTED.store(false, Ordering::Relaxed);
    let start = Instant::now();
    let cfg = searcher.mcts_cfg;
    let overhead = searcher.move_overhead_ms;

    // Snapshot loaded NNUE core (v6-1024 / SCReLU / SF15).
    let net = eval::snapshot();
    let (soft, hard, time_managed) = compute_time_budget(pos, limits, overhead);

    // Map `go depth D` into a sensible rollout target if no nodes/time given.
    let node_limit: Option<u64> = limits.nodes.or_else(|| {
        if soft.is_none() && !limits.infinite && !limits.ponder {
            limits.depth.map(|d| {
                // ~250 * 2^(d-1) capped sensibly for interactive `go depth` tests
                let d_clamped = d.clamp(1, 20);
                (200u64).saturating_mul(1u64 << (d_clamped - 1).min(18))
            })
        } else {
            None
        }
    });

    let arena = searcher
        .mcts_arena
        .get_or_insert_with(|| MctsArena::new(cfg.hash_mb));

    let root_ic = pos.in_check(pos.stm);
    let root_idx = 0usize;
    let reused = limits.searchmoves.is_empty() && arena.try_reuse_subtree(pos.zobrist);
    let root_v = if reused {
        arena.nodes[root_idx].q_mean
    } else {
        arena.nodes.clear();
        arena.edges.clear();
        let (rv, _root_term) = eval_leaf(
            pos,
            root_ic,
            cfg.use_qsearch,
            net.as_ref(),
            &mut searcher.finny,
            &mut searcher.screlu_finny,
        );
        arena.nodes.push(MctsNode::new(rv, TERM_NONE));
        if let Some((_tv, _tt)) = expand_node(
            arena,
            root_idx,
            pos,
            root_ic,
            true,
            &limits.searchmoves,
            &cfg,
        ) {
            return (Move::NULL, if root_ic { -MATE } else { 0 });
        }
        rv
    };
    arena.last_root_pos = Some(pos.clone());

    // Single legal move fast exit in timed games.
    if time_managed && arena.nodes[root_idx].num_edges == 1 {
        let only_mv = arena.edges[arena.nodes[root_idx].first_edge as usize].mv;
        let cp = winprob_to_cp(root_v);
        print_mcts_info(pos, 1, 1, root_v, TERM_NONE, 1, start.elapsed(), &[only_mv]);
        searcher.nodes = 1;
        searcher.best_move = only_mv;
        searcher.best_score = cp;
        searcher.best_pv = vec![only_mv];
        return (only_mv, cp);
    }

    if cfg.use_scout && arena.nodes[root_idx].terminal == TERM_NONE {
        scout_node(
            arena,
            root_idx,
            pos,
            net.as_ref(),
            &mut searcher.finny,
            &mut searcher.screlu_finny,
        );
    }

    let mut path_nodes = [0usize; MAX_TREE_PLY];
    let mut path_edges = [0usize; MAX_TREE_PLY];
    let mut path_moves = [Move::NULL; MAX_TREE_PLY];

    let mut total_rollouts: u64 = 0;
    let mut sum_depth: u64 = 0;
    let mut max_depth: usize = 1;
    let mut last_info_time = start;
    let mut last_info_rollouts: u64 = 0;
    let mut prev_best_mv = Move::NULL;
    let mut best_changes: u32 = 0;

    loop {
        if let Some(nl) = node_limit {
            if total_rollouts >= nl {
                break;
            }
        }
        if (total_rollouts & 127) == 0 && total_rollouts > 0 {
            if STOP_REQUESTED.load(Ordering::Relaxed) {
                break;
            }
            if !PONDERING.load(Ordering::Acquire) {
                let el = start.elapsed();
                if let Some(h) = hard {
                    if el >= h {
                        break;
                    }
                }
                if let Some(s) = soft {
                    if !time_managed {
                        if el >= s {
                            break;
                        }
                    } else if total_rollouts >= 256 {
                        let (b1, b2) = best_root_edges(arena, root_idx);
                        if let Some(e1) = b1 {
                            let mv1 = arena.edges[e1].mv;
                            if prev_best_mv != Move::NULL && mv1 != prev_best_mv {
                                best_changes = best_changes.saturating_add(1);
                            }
                            prev_best_mv = mv1;

                            let v1 = arena.edges[e1].visits;
                            let v2 = b2.map_or(0, |e2| arena.edges[e2].visits);
                            let el_ms = el.as_millis().max(1) as f64;
                            let soft_ms = s.as_millis().max(1) as f64;

                            // Early stop if #1 is mathematically uncatchable in remaining soft time,
                            // or extend up to 1.8x soft if #1 and #2 are contested!
                            let mut scale = 1.0f64;
                            if v1 > 0 && v2 * 5 < v1 && best_changes == 0 {
                                scale = 0.55;
                            } else if v2 * 3 > v1 * 2 || best_changes >= 2 {
                                scale = 1.65;
                            }
                            let adj_soft = (soft_ms * scale).min(hard.map_or(soft_ms * 2.0, |h| h.as_millis() as f64));
                            if el_ms >= adj_soft {
                                break;
                            }
                            if el_ms >= soft_ms * 0.45 && v1 > v2 {
                                let rate = (total_rollouts as f64) / el_ms;
                                let rem_rollouts = (rate * (adj_soft - el_ms).max(0.0)) as u32;
                                if v2 + rem_rollouts < v1 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Stop if root is proven win/loss and we have at least 64 visits.
        if total_rollouts >= 64 && arena.nodes[root_idx].terminal != TERM_NONE {
            break;
        }

        // 1. SELECTION: descend from root to an unexpanded leaf or terminal.
        let mut cur = root_idx;
        let mut ply = 0usize;
        let mut cur_ic = root_ic;
        let leaf_v: f32;
        let mut leaf_term = TERM_NONE;

        loop {
            let node = arena.nodes[cur];
            if node.terminal != TERM_NONE {
                leaf_term = node.terminal;
                leaf_v = match leaf_term {
                    TERM_WIN => 1.0,
                    TERM_LOSS => 0.0,
                    _ => 0.5,
                };
                break;
            }
            if !node.is_expanded() || node.num_edges == 0 {
                // Expand this leaf if it has already been visited once (or is root).
                if node.visits > 0 && ply + 1 < MAX_TREE_PLY {
                    if let Some((tv, tt)) =
                        expand_node(arena, cur, pos, cur_ic, false, &[], &cfg)
                    {
                        leaf_v = tv;
                        leaf_term = tt;
                        break;
                    }
                    // If arena was full, evaluate as leaf without expanding.
                    if !arena.nodes[cur].is_expanded() {
                        leaf_v = node.eval_v;
                        break;
                    }
                } else {
                    leaf_v = node.eval_v;
                    break;
                }
            }
            // Trigger NNUE Value-Policy Scout once when an important internal node
            // reaches 64 visits (< 3% NPS overhead).
            if cfg.use_scout
                && ply > 0
                && arena.nodes[cur].visits >= 64
                && (arena.nodes[cur].flags & FLAG_SCOUTED) == 0
            {
                if scout_node(
                    arena,
                    cur,
                    pos,
                    net.as_ref(),
                    &mut searcher.finny,
                    &mut searcher.screlu_finny,
                )
                .is_some()
                {
                    leaf_v = 1.0;
                    leaf_term = TERM_WIN;
                    break;
                }
            }
            if ply + 1 >= MAX_TREE_PLY {
                leaf_v = node.eval_v;
                break;
            }

            let ei = select_edge(arena, cur, ply == 0, &cfg);
            let mv = arena.edges[ei].mv;
            path_nodes[ply] = cur;
            path_edges[ply] = ei;
            path_moves[ply] = mv;

            pos.make_move(mv);
            cur_ic = pos.in_check(pos.stm);
            ply += 1;

            let child_idx = arena.edges[ei].child as usize;
            if child_idx != 0 {
                cur = child_idx;
                continue;
            }

            // 2. EXPANSION + EVALUATION of newly reached child leaf.
            let is_draw = pos.is_repetition(ply, ply)
                || pos.is_insufficient_material()
                || pos.halfmove >= 100;

            let (v, term) = if is_draw {
                // Check if 50-move draw is actually checkmate.
                if pos.halfmove >= 100 && cur_ic {
                    let us_occ = pos.occ[pos.stm.idx()];
                    let pinned = pos.blockers_for_king(pos.stm) & us_occ;
                    let mut ml = MoveList::new();
                    pos.generate_evasions(&mut ml);
                    let mut any_legal = false;
                    for i in 0..ml.len {
                        if pos.is_legal_fast(ml.get(i), pinned, true) {
                            any_legal = true;
                            break;
                        }
                    }
                    if !any_legal {
                        (0.0, TERM_LOSS)
                    } else {
                        (0.5, TERM_DRAW)
                    }
                } else {
                    (0.5, TERM_DRAW)
                }
            } else {
                // Check terminal mate/stalemate quickly when in check (or via leaf eval).
                let mut check_terminal = None;
                if cur_ic {
                    let us_occ = pos.occ[pos.stm.idx()];
                    let pinned = pos.blockers_for_king(pos.stm) & us_occ;
                    let mut ml = MoveList::new();
                    pos.generate_evasions(&mut ml);
                    let mut any_legal = false;
                    for i in 0..ml.len {
                        if pos.is_legal_fast(ml.get(i), pinned, true) {
                            any_legal = true;
                            break;
                        }
                    }
                    if !any_legal {
                        check_terminal = Some((0.0, TERM_LOSS));
                    }
                }
                if let Some(t) = check_terminal {
                    t
                } else if !cfg.use_qsearch {
                    let ev = eval_static_cached(
                        arena,
                        pos,
                        net.as_ref(),
                        &mut searcher.finny,
                        &mut searcher.screlu_finny,
                    );
                    (ev, TERM_NONE)
                } else {
                    eval_leaf(
                        pos,
                        cur_ic,
                        cfg.use_qsearch,
                        net.as_ref(),
                        &mut searcher.finny,
                        &mut searcher.screlu_finny,
                    )
                }
            };

            if arena.has_capacity(0) {
                let new_idx = arena.nodes.len();
                let mut leaf_node = MctsNode::new(v, term);
                leaf_node.visits = 1;
                arena.nodes.push(leaf_node);
                arena.edges[ei].child = new_idx as u32;
                cur = new_idx;
            }
            leaf_v = v;
            leaf_term = term;
            break;
        }

        // Unmake all moves back to root cleanly (keeps incremental NNUE stack aligned!).
        for k in (0..ply).rev() {
            pos.unmake_move(path_moves[k]);
        }

        // 3. BACKUP + MCTS-Solver terminal propagation.
        if cur < arena.nodes.len() && ply == 0 {
            let n = &mut arena.nodes[cur];
            n.visits = n.visits.saturating_add(1);
            n.q_mean += (leaf_v - n.q_mean) / (n.visits as f32);
        }

        let mut v_up = leaf_v;
        let mut child_term = leaf_term;
        for k in (0..ply).rev() {
            v_up = 1.0 - v_up; // flip perspective to parent's stm!
            let p_idx = path_nodes[k];
            let ei = path_edges[k];

            let edge = &mut arena.edges[ei];
            edge.visits = edge.visits.saturating_add(1);
            edge.q_mean += (v_up - edge.q_mean) / (edge.visits as f32);

            let p_node = &mut arena.nodes[p_idx];
            p_node.visits = p_node.visits.saturating_add(1);
            p_node.q_mean += (v_up - p_node.q_mean) / (p_node.visits as f32);

            // MCTS-Solver backpropagation:
            if p_node.terminal == TERM_NONE {
                if child_term == TERM_LOSS {
                    // Opponent is proven lost after this move -> parent has a proven win!
                    p_node.terminal = TERM_WIN;
                    p_node.q_mean = 1.0;
                    edge.q_mean = 1.0;
                    v_up = 1.0;
                    child_term = TERM_WIN;
                } else if child_term == TERM_WIN {
                    // This move loses; check if ALL moves of parent lose!
                    let start = p_node.first_edge as usize;
                    let end = start + p_node.num_edges as usize;
                    let mut all_lose = true;
                    for ci in start..end {
                        let c = arena.edges[ci].child;
                        if c == 0 || arena.nodes[c as usize].terminal != TERM_WIN {
                            all_lose = false;
                            break;
                        }
                    }
                    if all_lose {
                        arena.nodes[p_idx].terminal = TERM_LOSS;
                        arena.nodes[p_idx].q_mean = 0.0;
                        v_up = 0.0;
                        child_term = TERM_LOSS;
                    } else {
                        child_term = TERM_NONE;
                    }
                } else {
                    child_term = TERM_NONE;
                }
            } else {
                child_term = arena.nodes[p_idx].terminal;
            }
        }

        total_rollouts += 1;
        sum_depth += ply as u64;
        if ply > max_depth {
            max_depth = ply;
        }

        // Periodic UCI info output.
        if total_rollouts >= last_info_rollouts + 512 && last_info_time.elapsed() >= Duration::from_millis(120) {
            let pv = extract_pv(arena, root_idx, 16);
            if let Some((Some(b1), _)) = Some(best_root_edges(arena, root_idx)) {
                let q = arena.edges[b1].q_mean;
                let term = arena.nodes[root_idx].terminal;
                let avg_d = (sum_depth / total_rollouts.max(1)) as u32;
                print_mcts_info(pos, avg_d, max_depth, q, term, total_rollouts, start.elapsed(), &pv);
            }
            last_info_time = Instant::now();
            last_info_rollouts = total_rollouts;
        }
    }

    // Final PV & bestmove selection.
    let pv = extract_pv(arena, root_idx, 20);
    let (b1, _) = best_root_edges(arena, root_idx);
    let (best_mv, best_q) = if let Some(ei) = b1 {
        (arena.edges[ei].mv, arena.edges[ei].q_mean)
    } else {
        (Move::NULL, 0.5)
    };
    let root_term_final = arena.nodes[root_idx].terminal;
    let avg_d = (sum_depth / total_rollouts.max(1)) as u32;
    let best_cp = match root_term_final {
        TERM_WIN => MATE - (pv.len() as i32).max(1),
        TERM_LOSS => -MATE + (pv.len() as i32).max(1),
        _ => winprob_to_cp(best_q),
    };
    print_mcts_info(
        pos,
        avg_d,
        max_depth,
        best_q,
        root_term_final,
        total_rollouts,
        start.elapsed(),
        &pv,
    );

    searcher.nodes = total_rollouts;
    searcher.seldepth = max_depth;
    searcher.best_move = best_mv;
    searcher.best_score = best_cp;
    searcher.best_pv = pv;
    (best_mv, best_cp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcts_finds_mate_in_1() {
        let mut pos = Position::from_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        let mut s = Searcher::new(16);
        s.use_mcts = true;
        let mut lim = Limits::default();
        lim.nodes = Some(500);
        let (mv, score) = s.search(&mut pos, lim);
        assert_eq!(pos.format_uci_move(mv), "e1e8");
        assert!(score > MATE_IN_MAX, "expected mate score, got {score}");
    }

    #[test]
    fn mcts_startpos_smoke() {
        let mut pos = Position::startpos();
        let mut s = Searcher::new(16);
        s.use_mcts = true;
        let mut lim = Limits::default();
        lim.nodes = Some(500);
        let (mv, _score) = s.search(&mut pos, lim);
        assert_ne!(mv, Move::NULL);
    }
}
