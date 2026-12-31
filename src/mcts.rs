//! Alnitak — Vesper's CPU PUCT-MCTS search backend (Monty/Princhess-style).
//!
//! Architecture (v0.4 — Lock-Free Shared-DAG Virtual-Loss SMP):
//! - Fixed pre-allocated atomic node & edge slabs (`Box<[AtomicNode]>`,
//!   `Box<[AtomicEdge]>`) with atomic bump allocators and zero locks/mutexes.
//!   All `Threads` search **one shared cycle-free DAG** simultaneously using
//!   virtual loss (`vloss`) during descent so threads spread cleanly across
//!   branches and search deeper together.
//! - Value head: Vesper's incremental `v6-1024` / SCReLU / SF15 NNUE with
//!   persistent per-thread Finny caches and a lock-free `AtomicU64` eval cache.
//! - Policy prior: NEON SIMD 16-wide factorized neural policy loader
//!   (`MctsPolicyDir`, runtime-loaded) with fallback to Vesper's Lc0-distilled
//!   sparse policy head (`crate::policy::Ctx`), plus `MctsDynamism` style tilt.
//! - Selection: Lc0 logarithmic PUCT + Monty Gini-impurity dynamic exploration +
//!   visited-policy FPU + cross-transposition shared DAG `Q` + KataGo/Monty LCB
//!   root move selection + exact MCTS-Solver terminal/mate propagation.

use crate::eval::{self, EvalCore};
use crate::mcts_policy_v2::MctsPolicyV2;
use crate::mcts_value::{self, MctsValFinny, MctsValueNet};
use crate::movegen::MoveList;
use crate::nnue::FinnyTable;
use crate::policy;
use crate::position::Position;
use crate::screlu::ScreluFinny;
use crate::search::{Limits, Searcher, INF, MATE, MATE_IN_MAX, PONDERING, SHOW_WDL, STOP_REQUESTED};
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ NEON 16-wide factorized policy net
// Runtime-loaded via `setoption name MctsPolicyDir value <dir>`.
// Architecture: 768 -> 32 ctx + 11 x (64 x 768 -> 16) factorized square subnets.

const EXT_POL_IN: usize = 768;
const EXT_POL_ATTN: usize = 16;
const EXT_POL_CTX: usize = 32;
const EXT_POL_QA: i32 = 256;
const EXT_POL_SUBNET_ELEMS: usize = 64 * (EXT_POL_IN + 1) * EXT_POL_ATTN;
const EXT_POL_CTX_ELEMS: usize = (EXT_POL_IN + 1) * EXT_POL_CTX;
const EXT_POL_TOTAL_BYTES: usize = (EXT_POL_CTX_ELEMS + 11 * EXT_POL_SUBNET_ELEMS) * 2;

struct ExtPolicyHalf {
    data: Box<[i16]>,
    is_eg: bool,
}

impl ExtPolicyHalf {
    fn load(path: &std::path::Path, is_eg: bool) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if bytes.len() != EXT_POL_TOTAL_BYTES {
            return Err(format!(
                "unexpected policy size {}: got {}, expected {}",
                path.display(),
                bytes.len(),
                EXT_POL_TOTAL_BYTES
            ));
        }
        let n_i16 = bytes.len() / 2;
        let mut data = vec![0i16; n_i16].into_boxed_slice();
        for (i, chunk) in bytes.chunks_exact(2).enumerate() {
            data[i] = i16::from_le_bytes([chunk[0], chunk[1]]);
        }
        Ok(ExtPolicyHalf { data, is_eg })
    }

    #[inline]
    fn subnet_offset(subnet_idx: usize) -> usize {
        EXT_POL_CTX_ELEMS + subnet_idx * EXT_POL_SUBNET_ELEMS
    }

    #[inline]
    fn piece_subnet_idx(pt: usize, good_see: bool) -> usize {
        match pt {
            PAWN => if good_see { 1 } else { 0 },
            KNIGHT => if good_see { 3 } else { 2 },
            BISHOP => if good_see { 5 } else { 4 },
            ROOK => if good_see { 7 } else { 6 },
            QUEEN => if good_see { 9 } else { 8 },
            _ => 10, // KING
        }
    }

    fn eval_moves(&self, pos: &Position, moves: &[Move], out: &mut [f32]) {
        let stm = pos.stm;
        let ksq = pos.king_sq[stm.idx()];
        let flip: u8 = if stm == Color::Black { 0x38 } else { 0 }
            | if (ksq & 7) <= 3 { 0x07 } else { 0 };

        let mut feats = [0usize; 32];
        let mut nf = 0usize;
        let mut occ = pos.occ[2];
        while occ != 0 {
            let sq = occ.trailing_zeros() as u8;
            occ &= occ - 1;
            let pc = pos.board[sq as usize];
            let pt = piece_type(pc);
            let is_opp = (piece_color(pc) != stm) as usize;
            let sq_idx = (sq ^ flip) as usize;
            feats[nf] = is_opp * 384 + pt * 64 + sq_idx;
            nf += 1;
        }
        let feats = &feats[..nf];

        // 1. Accumulate ctx[32] (NEON 4x int16x8_t on aarch64)
        let mut ctx = [0i16; EXT_POL_CTX];
        let ctx_bias_off = EXT_POL_IN * EXT_POL_CTX;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let base_ptr = self.data.as_ptr();
            let bp = base_ptr.add(ctx_bias_off);
            let mut c0 = vld1q_s16(bp);
            let mut c1 = vld1q_s16(bp.add(8));
            let mut c2 = vld1q_s16(bp.add(16));
            let mut c3 = vld1q_s16(bp.add(24));
            for &f in feats {
                let rp = base_ptr.add(f * EXT_POL_CTX);
                c0 = vaddq_s16(c0, vld1q_s16(rp));
                c1 = vaddq_s16(c1, vld1q_s16(rp.add(8)));
                c2 = vaddq_s16(c2, vld1q_s16(rp.add(16)));
                c3 = vaddq_s16(c3, vld1q_s16(rp.add(24)));
            }
            vst1q_s16(ctx.as_mut_ptr(), c0);
            vst1q_s16(ctx.as_mut_ptr().add(8), c1);
            vst1q_s16(ctx.as_mut_ptr().add(16), c2);
            vst1q_s16(ctx.as_mut_ptr().add(24), c3);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            ctx.copy_from_slice(&self.data[ctx_bias_off..ctx_bias_off + EXT_POL_CTX]);
            for &f in feats {
                let row = &self.data[f * EXT_POL_CTX..f * EXT_POL_CTX + EXT_POL_CTX];
                for j in 0..EXT_POL_CTX {
                    ctx[j] = ctx[j].wrapping_add(row[j]);
                }
            }
        }
        if self.is_eg {
            let t1 = EXT_POL_QA / 2;
            let t3 = EXT_POL_QA + t1;
            let off = EXT_POL_QA / 4;
            for x in ctx.iter_mut() {
                let v = *x as i32;
                let av = v.abs();
                let ay = if av >= t3 {
                    EXT_POL_QA
                } else if av > EXT_POL_QA {
                    av / 2 + off
                } else if av > t1 {
                    av - off
                } else {
                    av / 2
                };
                *x = if v >= 0 { ay } else { -ay } as i16;
            }
        } else {
            for x in ctx.iter_mut() {
                *x = (*x as i32).clamp(-EXT_POL_QA, EXT_POL_QA) as i16;
            }
        }
        let ctx_to = &ctx[0..EXT_POL_ATTN];
        let ctx_from = &ctx[EXT_POL_ATTN..EXT_POL_CTX];

        #[inline(always)]
        fn eval_subnet_16(
            data: &[i16],
            w_base: usize,
            b_base: usize,
            feats: &[usize],
            ctx_half: &[i16],
        ) -> i32 {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let dp = data.as_ptr();
                let bp = dp.add(b_base);
                let mut a0 = vld1q_s16(bp);
                let mut a1 = vld1q_s16(bp.add(8));
                let wp = dp.add(w_base);
                let mut b0 = vdupq_n_s16(0);
                let mut b1 = vdupq_n_s16(0);
                let mut idx = 0usize;
                while idx + 1 < feats.len() {
                    let rp0 = wp.add(*feats.get_unchecked(idx) * EXT_POL_ATTN);
                    let rp1 = wp.add(*feats.get_unchecked(idx + 1) * EXT_POL_ATTN);
                    a0 = vaddq_s16(a0, vld1q_s16(rp0));
                    a1 = vaddq_s16(a1, vld1q_s16(rp0.add(8)));
                    b0 = vaddq_s16(b0, vld1q_s16(rp1));
                    b1 = vaddq_s16(b1, vld1q_s16(rp1.add(8)));
                    idx += 2;
                }
                if idx < feats.len() {
                    let rp = wp.add(*feats.get_unchecked(idx) * EXT_POL_ATTN);
                    a0 = vaddq_s16(a0, vld1q_s16(rp));
                    a1 = vaddq_s16(a1, vld1q_s16(rp.add(8)));
                }
                a0 = vaddq_s16(a0, b0);
                a1 = vaddq_s16(a1, b1);
                let zero = vdupq_n_s16(0);
                a0 = vmaxq_s16(a0, zero);
                a1 = vmaxq_s16(a1, zero);
                let cp = ctx_half.as_ptr();
                let c0 = vld1q_s16(cp);
                let c1 = vld1q_s16(cp.add(8));
                let mut p0 = vmull_s16(vget_low_s16(c0), vget_low_s16(a0));
                let mut p1 = vmull_s16(vget_high_s16(c0), vget_high_s16(a0));
                p0 = vmlal_s16(p0, vget_low_s16(c1), vget_low_s16(a1));
                p1 = vmlal_s16(p1, vget_high_s16(c1), vget_high_s16(a1));
                vaddvq_s32(vaddq_s32(p0, p1))
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut acc = [0i16; EXT_POL_ATTN];
                acc.copy_from_slice(&data[b_base..b_base + EXT_POL_ATTN]);
                for &f in feats {
                    let row = &data[w_base + f * EXT_POL_ATTN..w_base + (f + 1) * EXT_POL_ATTN];
                    for j in 0..EXT_POL_ATTN {
                        acc[j] = acc[j].wrapping_add(row[j]);
                    }
                }
                let mut dot = 0i32;
                for j in 0..EXT_POL_ATTN {
                    dot += (ctx_half[j] as i32) * (acc[j] as i32).max(0);
                }
                dot
            }
        }

        let mut from_cache_val = [0.0f32; 64];
        let mut from_cache_hit = [false; 64];
        let inv_qaa = 1.0f32 / ((EXT_POL_QA * EXT_POL_QA) as f32);

        // Precompute opponent attack map once per node to skip `see_ge` on
        // ~80% of quiet moves (mathematically 100% bit-exact!).
        let opp = stm.flip();
        let opp_base = opp.idx() * 6;
        let opp_pawns = pos.bb[opp_base + PAWN];
        let opp_knights = pos.bb[opp_base + KNIGHT];
        let opp_bq = pos.bb[opp_base + BISHOP] | pos.bb[opp_base + QUEEN];
        let opp_rq = pos.bb[opp_base + ROOK] | pos.bb[opp_base + QUEEN];
        let t = crate::bitboard::tables();
        let full_occ = pos.occ[2];
        let mut opp_att = if opp == Color::White {
            ((opp_pawns & !crate::bitboard::FILE_A) << 7)
                | ((opp_pawns & !crate::bitboard::FILE_H) << 9)
        } else {
            ((opp_pawns & !crate::bitboard::FILE_A) >> 9)
                | ((opp_pawns & !crate::bitboard::FILE_H) >> 7)
        } | t.king[pos.king_sq[opp.idx()] as usize];
        let mut bb_n = opp_knights;
        while bb_n != 0 {
            let sq = bb_n.trailing_zeros() as usize;
            bb_n &= bb_n - 1;
            opp_att |= t.knight[sq];
        }
        let mut bb_b = opp_bq;
        while bb_b != 0 {
            let sq = bb_b.trailing_zeros() as u8;
            bb_b &= bb_b - 1;
            opp_att |= pos.magics.bishop_attacks(sq, full_occ);
        }
        let mut bb_r = opp_rq;
        while bb_r != 0 {
            let sq = bb_r.trailing_zeros() as u8;
            bb_r &= bb_r - 1;
            opp_att |= pos.magics.rook_attacks(sq, full_occ);
        }

        for (i, &m) in moves.iter().enumerate() {
            let from_sq = m.from();
            let to_sq = m.to();
            let pt = piece_type(pos.board[from_sq as usize]);
            let flip_from = (from_sq ^ flip) as usize;
            let flip_to = (to_sq ^ flip) as usize;

            let adj_to = if m.is_castle() {
                let file = if (flip_to & 7) < (flip_from & 7) { 1 } else { 0 };
                (flip_to & !7) | file
            } else if m.is_promo() {
                match m.promo_pt() {
                    KNIGHT => flip_to & 7,
                    BISHOP | ROOK => 8 | (flip_to & 7),
                    _ => flip_to,
                }
            } else {
                flip_to
            };

            let from_score = if from_cache_hit[flip_from] {
                from_cache_val[flip_from]
            } else {
                let sub_off = Self::subnet_offset(Self::piece_subnet_idx(pt, false));
                let w_base = sub_off + flip_from * EXT_POL_IN * EXT_POL_ATTN;
                let b_base = sub_off + 64 * EXT_POL_IN * EXT_POL_ATTN + flip_from * EXT_POL_ATTN;
                let dot = eval_subnet_16(&self.data, w_base, b_base, feats, ctx_from);
                let sc = (dot as f32) * inv_qaa;
                from_cache_hit[flip_from] = true;
                from_cache_val[flip_from] = sc;
                sc
            };

            let good_see = if pt == KING {
                false
            } else if !m.is_ep() && !m.is_promo() && pos.board[to_sq as usize] == EMPTY {
                let to_bb = 1u64 << to_sq;
                let from_bb = 1u64 << from_sq;
                let ti = to_sq as usize;
                if (opp_att & to_bb) == 0
                    && ((t.bishop_rays[ti] & from_bb) == 0 || (t.bishop_rays[ti] & opp_bq) == 0)
                    && ((t.rook_rays[ti] & from_bb) == 0 || (t.rook_rays[ti] & opp_rq) == 0)
                {
                    true
                } else {
                    pos.see_ge(m, 0)
                }
            } else {
                pos.see_ge(m, 0)
            };
            let to_sub_off = Self::subnet_offset(Self::piece_subnet_idx(pt, good_see));
            let tw_base = to_sub_off + adj_to * EXT_POL_IN * EXT_POL_ATTN;
            let tb_base = to_sub_off + 64 * EXT_POL_IN * EXT_POL_ATTN + adj_to * EXT_POL_ATTN;
            let tdot = eval_subnet_16(&self.data, tw_base, tb_base, feats, ctx_to);
            out[i] = from_score + (tdot as f32) * inv_qaa;
        }
    }
}

pub struct ExtPolicyPair {
    mg: ExtPolicyHalf,
    eg: ExtPolicyHalf,
}

impl ExtPolicyPair {
    fn eval_moves(&self, pos: &Position, moves: &[Move], out: &mut [f32]) {
        let majors = (pos.occ[2]
            & !(pos.bb[piece_index(Color::White, PAWN) as usize]
                | pos.bb[piece_index(Color::Black, PAWN) as usize]
                | pos.bb[piece_index(Color::White, KING) as usize]
                | pos.bb[piece_index(Color::Black, KING) as usize]))
            .count_ones();
        if majors <= 6 {
            self.eg.eval_moves(pos, moves, out);
        } else {
            self.mg.eval_moves(pos, moves, out);
        }
    }
}

pub enum AnyExtPolicy {
    V1(ExtPolicyPair),
    V2(MctsPolicyV2),
}

impl AnyExtPolicy {
    #[inline]
    fn eval_moves(&self, pos: &Position, moves: &[Move], out: &mut [f32]) {
        match self {
            AnyExtPolicy::V1(p) => p.eval_moves(pos, moves, out),
            AnyExtPolicy::V2(p) => p.eval_moves(pos, moves, out),
        }
    }
}

static EXT_POLICY: RwLock<Option<Arc<AnyExtPolicy>>> = RwLock::new(None);

pub fn load_ext_policy_dir(dir: &str) -> Result<(), String> {
    if dir.is_empty() || dir == "<empty>" || dir.eq_ignore_ascii_case("none") {
        *EXT_POLICY.write().unwrap() = None;
        return Ok(());
    }
    let p = std::path::Path::new(dir);
    let mg = ExtPolicyHalf::load(&p.join("mg-policy.bin"), false)?;
    let eg = ExtPolicyHalf::load(&p.join("eg-policy.bin"), true)?;
    *EXT_POLICY.write().unwrap() = Some(Arc::new(AnyExtPolicy::V1(ExtPolicyPair { mg, eg })));
    Ok(())
}

pub fn load_ext_policy_v2_file(path: &str) -> Result<(), String> {
    if path.is_empty() || path == "<empty>" || path.eq_ignore_ascii_case("none") {
        *EXT_POLICY.write().unwrap() = None;
        return Ok(());
    }
    let pol = MctsPolicyV2::load(std::path::Path::new(path))?;
    *EXT_POLICY.write().unwrap() = Some(Arc::new(AnyExtPolicy::V2(pol)));
    Ok(())
}

fn ext_policy_snapshot() -> Option<Arc<AnyExtPolicy>> {
    EXT_POLICY.read().ok().and_then(|g| g.clone())
}

// ------------------------------------------------------------------ Lock-free Shared-DAG slabs

const TERM_NONE: u8 = 0;
const TERM_DRAW: u8 = 1;
const TERM_WIN: u8 = 2;  // side-to-move at THIS node has a proven win
const TERM_LOSS: u8 = 3; // side-to-move at THIS node is proven lost

const STATE_UNEXPANDED: u8 = 0;
const STATE_EXPANDING: u8 = 1;
const STATE_EXPANDED: u8 = 2;

const Q_SCALE: f64 = 1_000_000.0;
const EVAL_SCALE_CP: f32 = 320.0;
const MAX_TREE_PLY: usize = 128;

const DAG_TT_BITS: usize = 20; // 1,048,576 slots (~4 MB)
const DAG_TT_SIZE: usize = 1 << DAG_TT_BITS;
const DAG_TT_MASK: usize = DAG_TT_SIZE - 1;

const EVAL_TT_BITS: usize = 20; // 1,048,576 slots (~8 MB)
const EVAL_TT_SIZE: usize = 1 << EVAL_TT_BITS;
const EVAL_TT_MASK: usize = EVAL_TT_SIZE - 1;

const EDGE_CHILD_MASK: u32 = 0x1FFF_FFFF;
const EDGE_TRANSPOSED: u32 = 1 << 29;
const EDGE_TERM_SHIFT: u32 = 30;

#[repr(C)]
struct AtomicEdge {
    mv: AtomicU16,
    policy: AtomicU16, // [1..65535]
    child: AtomicU32,  // bits 0..29 = child node idx (0 = unlinked), bit 29 = transposed, bits 30..31 = child terminal
    visits: AtomicU32,
    vloss: AtomicU32,  // in-flight threads descending this edge
    q_sum: AtomicU64,  // sum of outcomes in [0..Q_SCALE] from PARENT's stm POV
}

impl AtomicEdge {
    fn zeroed() -> Self {
        AtomicEdge {
            mv: AtomicU16::new(0),
            policy: AtomicU16::new(1),
            child: AtomicU32::new(0),
            visits: AtomicU32::new(0),
            vloss: AtomicU32::new(0),
            q_sum: AtomicU64::new(0),
        }
    }

    #[inline]
    fn init(&self, mv: Move, policy: u16) {
        self.mv.store(mv.0, Ordering::Relaxed);
        self.policy.store(policy, Ordering::Relaxed);
        self.child.store(0, Ordering::Relaxed);
        self.visits.store(0, Ordering::Relaxed);
        self.vloss.store(0, Ordering::Relaxed);
        self.q_sum.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn get_move(&self) -> Move {
        Move(self.mv.load(Ordering::Relaxed))
    }

    #[inline]
    fn child_idx(&self) -> usize {
        (self.child.load(Ordering::Acquire) & EDGE_CHILD_MASK) as usize
    }

    #[inline]
    fn mark_child_term(&self, term: u8) {
        if term != TERM_NONE {
            self.child.fetch_or((term as u32) << EDGE_TERM_SHIFT, Ordering::Relaxed);
        }
    }

    #[inline]
    fn q_mean(&self, vis: u32) -> f32 {
        if vis == 0 {
            0.5
        } else {
            let qs = self.q_sum.load(Ordering::Relaxed) as f64;
            (qs / ((vis as f64) * Q_SCALE)) as f32
        }
    }
}

#[repr(C)]
struct AtomicNode {
    zobrist: AtomicU64,
    q_sum: AtomicU64,          // fixed-point sum of q from THIS node's stm POV
    q_sq_sum: AtomicU64,       // fixed-point sum of q^2 for online Q-variance cpuct
    first_edge: AtomicU32,
    visits: AtomicU32,
    vloss: AtomicU32,          // in-flight threads currently descending through this node
    visited_policy: AtomicU32, // sum of policy u16 for edges with visits > 0
    eval_v_bits: AtomicU32,
    gini_bits: AtomicU32,
    num_edges: AtomicU16,
    seen_hi: AtomicU16,        // 1 + highest edge offset ever selected (edges sorted by descending policy!)
    terminal: AtomicU8,
    state: AtomicU8,           // 0=unexpanded, 1=expanding, 2=expanded
}

impl AtomicNode {
    fn zeroed() -> Self {
        AtomicNode {
            zobrist: AtomicU64::new(0),
            q_sum: AtomicU64::new(0),
            q_sq_sum: AtomicU64::new(0),
            first_edge: AtomicU32::new(0),
            visits: AtomicU32::new(0),
            vloss: AtomicU32::new(0),
            visited_policy: AtomicU32::new(0),
            eval_v_bits: AtomicU32::new(0.5f32.to_bits()),
            gini_bits: AtomicU32::new(0.25f32.to_bits()),
            num_edges: AtomicU16::new(0),
            seen_hi: AtomicU16::new(0),
            terminal: AtomicU8::new(TERM_NONE),
            state: AtomicU8::new(STATE_UNEXPANDED),
        }
    }

    #[inline]
    fn init(&self, zobrist: u64, eval_v: f32, terminal: u8, init_visits: u32) {
        self.zobrist.store(zobrist, Ordering::Relaxed);
        let (q0, qsq0) = if init_visits > 0 {
            let vf = eval_v as f64;
            let iv = init_visits as f64;
            (
                (vf * Q_SCALE * iv).round() as u64,
                (vf * vf * Q_SCALE * iv).round() as u64,
            )
        } else {
            (0, 0)
        };
        self.q_sum.store(q0, Ordering::Relaxed);
        self.q_sq_sum.store(qsq0, Ordering::Relaxed);
        self.first_edge.store(0, Ordering::Relaxed);
        self.visits.store(init_visits, Ordering::Relaxed);
        self.vloss.store(0, Ordering::Relaxed);
        self.visited_policy.store(0, Ordering::Relaxed);
        self.eval_v_bits.store(eval_v.to_bits(), Ordering::Relaxed);
        self.gini_bits.store(0.25f32.to_bits(), Ordering::Relaxed);
        self.num_edges.store(0, Ordering::Relaxed);
        self.seen_hi.store(0, Ordering::Relaxed);
        self.terminal.store(terminal, Ordering::Relaxed);
        self.state.store(STATE_UNEXPANDED, Ordering::Relaxed);
    }

    #[inline]
    fn eval_v(&self) -> f32 {
        f32::from_bits(self.eval_v_bits.load(Ordering::Relaxed))
    }

    #[inline]
    fn gini(&self) -> f32 {
        f32::from_bits(self.gini_bits.load(Ordering::Relaxed))
    }

    #[inline]
    fn q_mean(&self) -> f32 {
        let v = self.visits.load(Ordering::Relaxed);
        if v == 0 {
            self.eval_v()
        } else {
            let qs = self.q_sum.load(Ordering::Relaxed) as f64;
            (qs / ((v as f64) * Q_SCALE)) as f32
        }
    }
}

#[derive(Clone, Copy)]
pub struct MctsConfig {
    pub use_qsearch: bool,
    pub use_scout: bool,
    pub cpuct: f32,
    pub root_cpuct: f32,
    pub cpuct_factor: f32,
    pub cpuct_base: f32,
    pub fpu_reduction: f32,
    pub root_fpu_reduction: f32,
    pub policy_temp: f32,
    pub root_policy_temp: f32,
    pub dynamism: i32,
    pub hash_mb: usize,
}

impl Default for MctsConfig {
    fn default() -> Self {
        MctsConfig {
            use_qsearch: false,
            use_scout: false,
            cpuct: 1.09,
            root_cpuct: 1.21,
            cpuct_factor: 1.59,
            cpuct_base: 19_652.0,
            fpu_reduction: 0.16,
            root_fpu_reduction: 0.11,
            policy_temp: 1.02,
            root_policy_temp: 1.17,
            dynamism: 51,
            hash_mb: 64,
        }
    }
}

/// Fixed-capacity lock-free shared DAG arena. Allocated once per `Hash` resize
/// and never moved during search, enabling zero-lock virtual-loss multi-threading.
pub struct MctsArena {
    nodes: Box<[AtomicNode]>,
    edges: Box<[AtomicEdge]>,
    node_len: AtomicUsize,
    edge_len: AtomicUsize,
    dag_tt: Box<[AtomicU32]>,
    eval_tt: Box<[AtomicU64]>,
    last_root_pos: Option<Position>,
    /// Persistent main-thread & per-helper Finny caches (allocated once, never per-move!).
    main_val_finny: MctsValFinny,
    helper_finnys: Vec<(FinnyTable, ScreluFinny, MctsValFinny)>,
}

impl MctsArena {
    pub fn new(hash_mb: usize) -> Self {
        let bytes = hash_mb.max(16) * 1024 * 1024;
        // Budget 56B/node + ~16 edges avg * 24B/edge ≈ 440B/node so edge slab never starves on sharp 45-move positions.
        let max_nodes = (bytes / 440).clamp(32_768, 8_000_000);
        let max_edges = ((bytes.saturating_sub(max_nodes * 56)) / 24).clamp(262_144, 64_000_000);

        let mut nv = Vec::with_capacity(max_nodes);
        for _ in 0..max_nodes {
            nv.push(AtomicNode::zeroed());
        }
        let mut ev = Vec::with_capacity(max_edges);
        for _ in 0..max_edges {
            ev.push(AtomicEdge::zeroed());
        }
        let mut dtt = Vec::with_capacity(DAG_TT_SIZE);
        for _ in 0..DAG_TT_SIZE {
            dtt.push(AtomicU32::new(0));
        }
        let mut ett = Vec::with_capacity(EVAL_TT_SIZE);
        for _ in 0..EVAL_TT_SIZE {
            ett.push(AtomicU64::new(0));
        }

        MctsArena {
            nodes: nv.into_boxed_slice(),
            edges: ev.into_boxed_slice(),
            node_len: AtomicUsize::new(0),
            edge_len: AtomicUsize::new(0),
            dag_tt: dtt.into_boxed_slice(),
            eval_tt: ett.into_boxed_slice(),
            last_root_pos: None,
            main_val_finny: MctsValFinny::new(),
            helper_finnys: Vec::new(),
        }
    }

    pub fn resize(&mut self, hash_mb: usize) {
        *self = MctsArena::new(hash_mb);
    }

    pub fn clear(&mut self) {
        self.node_len.store(0, Ordering::Relaxed);
        self.edge_len.store(0, Ordering::Relaxed);
        for s in self.dag_tt.iter() {
            s.store(0, Ordering::Relaxed);
        }
        for s in self.eval_tt.iter() {
            s.store(0, Ordering::Relaxed);
        }
        self.last_root_pos = None;
        self.main_val_finny.clear();
        for (hf, hsf, hvf) in self.helper_finnys.iter_mut() {
            hf.clear();
            hsf.clear();
            hvf.clear();
        }
    }

    #[inline]
    fn has_capacity(&self, extra_edges: usize) -> bool {
        self.node_len.load(Ordering::Relaxed) + 16 < self.nodes.len()
            && self.edge_len.load(Ordering::Relaxed) + extra_edges + 256 < self.edges.len()
    }

    #[inline]
    fn dag_insert(&self, key: u64, node_idx: usize) {
        let slot = (key as usize) & DAG_TT_MASK;
        self.dag_tt[slot].store((node_idx + 1) as u32, Ordering::Release);
    }

    #[inline]
    fn dag_probe(&self, key: u64) -> Option<usize> {
        let slot = (key as usize) & DAG_TT_MASK;
        let v = self.dag_tt[slot].load(Ordering::Acquire);
        if v != 0 {
            let idx = (v - 1) as usize;
            if idx < self.node_len.load(Ordering::Acquire)
                && self.nodes[idx].zobrist.load(Ordering::Relaxed) == key
            {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn eval_tt_probe(&self, key: u64) -> Option<f32> {
        let val = self.eval_tt[(key as usize) & EVAL_TT_MASK].load(Ordering::Relaxed);
        if val != 0 && (val >> 16) == (key >> 16) {
            Some(((val & 0xFFFF) as f32) * (1.0 / 65535.0))
        } else {
            None
        }
    }

    #[inline]
    fn eval_tt_store(&self, key: u64, v: f32) {
        let u = (v * 65535.0).round().clamp(1.0, 65535.0) as u64;
        let packed = (key & !0xFFFF) | u;
        self.eval_tt[(key as usize) & EVAL_TT_MASK].store(packed, Ordering::Relaxed);
    }

    /// Single-threaded compaction between moves (runs before worker threads spawn).
    /// Finds `target_key` at 0, 1, or 2 plies from the previous root and compacts
    /// only the reachable live DAG back into `nodes[0..new_n]` / `edges[0..new_e]`
    /// with zero slab reallocation.
    fn try_reuse_subtree(&mut self, target_key: u64) -> bool {
        let old_n = self.node_len.load(Ordering::Relaxed);
        if old_n == 0 {
            return false;
        }
        let Some(mut prev) = self.last_root_pos.clone() else {
            return false;
        };

        let mut found_idx: Option<usize> = None;
        if prev.zobrist == target_key {
            found_idx = Some(0);
        } else if self.nodes[0].state.load(Ordering::Relaxed) == STATE_EXPANDED {
            let r_start = self.nodes[0].first_edge.load(Ordering::Relaxed) as usize;
            let r_end = r_start + self.nodes[0].num_edges.load(Ordering::Relaxed) as usize;
            'outer: for ei1 in r_start..r_end {
                let c1_idx = self.edges[ei1].child_idx();
                if c1_idx == 0 {
                    continue;
                }
                let mv1 = self.edges[ei1].get_move();
                prev.make_move(mv1);
                if prev.zobrist == target_key {
                    found_idx = Some(c1_idx);
                    prev.unmake_move(mv1);
                    break 'outer;
                }
                if self.nodes[c1_idx].state.load(Ordering::Relaxed) == STATE_EXPANDED
                    && self.nodes[c1_idx].visits.load(Ordering::Relaxed) >= 4
                {
                    let c_start = self.nodes[c1_idx].first_edge.load(Ordering::Relaxed) as usize;
                    let c_end = c_start + self.nodes[c1_idx].num_edges.load(Ordering::Relaxed) as usize;
                    for ei2 in c_start..c_end {
                        let c2_idx = self.edges[ei2].child_idx();
                        if c2_idx == 0 || self.edges[ei2].visits.load(Ordering::Relaxed) == 0 {
                            continue;
                        }
                        let mv2 = self.edges[ei2].get_move();
                        prev.make_move(mv2);
                        if prev.zobrist == target_key {
                            found_idx = Some(c2_idx);
                            prev.unmake_move(mv2);
                            prev.unmake_move(mv1);
                            break 'outer;
                        }
                        prev.unmake_move(mv2);
                    }
                }
                prev.unmake_move(mv1);
            }
        }

        let Some(sub_root) = found_idx else {
            self.reset_dag();
            return false;
        };

        if sub_root == 0 {
            return true;
        }
        if self.nodes[sub_root].visits.load(Ordering::Relaxed) < 8
            || self.nodes[sub_root].state.load(Ordering::Relaxed) != STATE_EXPANDED
        {
            self.reset_dag();
            return false;
        }

        #[derive(Clone, Copy)]
        struct SnapNode {
            zobrist: u64,
            q_sum: u64,
            q_sq_sum: u64,
            first_edge: u32,
            visits: u32,
            visited_policy: u32,
            eval_v_bits: u32,
            gini_bits: u32,
            num_edges: u16,
            seen_hi: u16,
            terminal: u8,
            state: u8,
        }
        #[derive(Clone, Copy)]
        struct SnapEdge {
            mv: u16,
            policy: u16,
            child: u32,
            visits: u32,
            q_sum: u64,
        }

        let snap_node = |n: &AtomicNode| -> SnapNode {
            let mut term = n.terminal.load(Ordering::Relaxed);
            let ne = n.num_edges.load(Ordering::Relaxed);
            if term == TERM_DRAW && ne > 0 {
                term = TERM_NONE;
            }
            SnapNode {
                zobrist: n.zobrist.load(Ordering::Relaxed),
                q_sum: n.q_sum.load(Ordering::Relaxed),
                q_sq_sum: n.q_sq_sum.load(Ordering::Relaxed),
                first_edge: n.first_edge.load(Ordering::Relaxed),
                visits: n.visits.load(Ordering::Relaxed),
                visited_policy: 0,
                eval_v_bits: n.eval_v_bits.load(Ordering::Relaxed),
                gini_bits: n.gini_bits.load(Ordering::Relaxed),
                num_edges: ne,
                seen_hi: 0,
                terminal: term,
                state: if n.state.load(Ordering::Relaxed) == STATE_EXPANDED {
                    STATE_EXPANDED
                } else {
                    STATE_UNEXPANDED
                },
            }
        };

        let est = (self.nodes[sub_root].visits.load(Ordering::Relaxed) as usize).min(old_n);
        let mut new_nodes: Vec<SnapNode> = Vec::with_capacity(est.max(256));
        let mut new_edges: Vec<SnapEdge> = Vec::with_capacity((est * 4).max(1024));
        let mut queue: Vec<(usize, usize)> = Vec::with_capacity(est.max(256));
        let mut remap: Vec<u32> = vec![u32::MAX; old_n];

        let mut root_s = snap_node(&self.nodes[sub_root]);
        if root_s.terminal == TERM_DRAW {
            root_s.terminal = TERM_NONE;
        }
        root_s.first_edge = 0;
        new_nodes.push(root_s);
        remap[sub_root] = 0;
        queue.push((sub_root, 0));

        let mut qh = 0usize;
        while qh < queue.len() {
            let (old_idx, new_idx) = queue[qh];
            qh += 1;
            let on = &self.nodes[old_idx];
            let st = on.state.load(Ordering::Relaxed);
            let ne = on.num_edges.load(Ordering::Relaxed);
            if st != STATE_EXPANDED || ne == 0 {
                new_nodes[new_idx].first_edge = 0;
                new_nodes[new_idx].num_edges = 0;
                continue;
            }
            let old_start = on.first_edge.load(Ordering::Relaxed) as usize;
            let old_end = old_start + ne as usize;
            if new_edges.len() + ne as usize >= self.edges.len() {
                new_nodes[new_idx].first_edge = 0;
                new_nodes[new_idx].num_edges = 0;
                new_nodes[new_idx].state = STATE_UNEXPANDED;
                continue;
            }
            new_nodes[new_idx].first_edge = new_edges.len() as u32;
            new_nodes[new_idx].num_edges = ne;

            let mut vp_sum = 0u32;
            let mut max_vis_off = 0u16;
            for (local_off, ei) in (old_start..old_end).enumerate() {
                let oe = &self.edges[ei];
                let old_raw = oe.child.load(Ordering::Relaxed);
                let old_c = (old_raw & EDGE_CHILD_MASK) as usize;
                let trans_bit = old_raw & EDGE_TRANSPOSED;
                let mut new_c_packed = 0u32;
                if old_c != 0 && old_c < old_n {
                    let m = remap[old_c];
                    let mapped_idx = if m != u32::MAX {
                        Some(m as usize)
                    } else if new_nodes.len() + 1 < self.nodes.len() {
                        let cs = snap_node(&self.nodes[old_c]);
                        let nci = new_nodes.len();
                        new_nodes.push(cs);
                        remap[old_c] = nci as u32;
                        queue.push((old_c, nci));
                        Some(nci)
                    } else {
                        None
                    };
                    if let Some(nci) = mapped_idx {
                        let cterm = new_nodes[nci].terminal;
                        new_c_packed =
                            (nci as u32) | trans_bit | ((cterm as u32) << EDGE_TERM_SHIFT);
                    }
                }
                let evis = oe.visits.load(Ordering::Relaxed);
                let epol = oe.policy.load(Ordering::Relaxed);
                if evis > 0 {
                    vp_sum = vp_sum.saturating_add(epol as u32);
                    max_vis_off = (local_off + 1) as u16;
                }
                new_edges.push(SnapEdge {
                    mv: oe.mv.load(Ordering::Relaxed),
                    policy: epol,
                    child: new_c_packed,
                    visits: evis,
                    q_sum: oe.q_sum.load(Ordering::Relaxed),
                });
            }
            new_nodes[new_idx].visited_policy = vp_sum;
            new_nodes[new_idx].seen_hi = max_vis_off;
        }

        // Write compacted snapshots back into the fixed atomic slabs.
        for (i, sn) in new_nodes.iter().enumerate() {
            let dst = &self.nodes[i];
            dst.zobrist.store(sn.zobrist, Ordering::Relaxed);
            dst.q_sum.store(sn.q_sum, Ordering::Relaxed);
            dst.q_sq_sum.store(sn.q_sq_sum, Ordering::Relaxed);
            dst.first_edge.store(sn.first_edge, Ordering::Relaxed);
            dst.visits.store(sn.visits, Ordering::Relaxed);
            dst.vloss.store(0, Ordering::Relaxed);
            dst.visited_policy.store(sn.visited_policy, Ordering::Relaxed);
            dst.eval_v_bits.store(sn.eval_v_bits, Ordering::Relaxed);
            dst.gini_bits.store(sn.gini_bits, Ordering::Relaxed);
            dst.num_edges.store(sn.num_edges, Ordering::Relaxed);
            dst.seen_hi.store(sn.seen_hi, Ordering::Relaxed);
            dst.terminal.store(sn.terminal, Ordering::Relaxed);
            dst.state.store(sn.state, Ordering::Relaxed);
        }
        for (i, se) in new_edges.iter().enumerate() {
            let dst = &self.edges[i];
            dst.mv.store(se.mv, Ordering::Relaxed);
            dst.policy.store(se.policy, Ordering::Relaxed);
            dst.child.store(se.child, Ordering::Relaxed);
            dst.visits.store(se.visits, Ordering::Relaxed);
            dst.vloss.store(0, Ordering::Relaxed);
            dst.q_sum.store(se.q_sum, Ordering::Relaxed);
        }
        self.node_len.store(new_nodes.len(), Ordering::Relaxed);
        self.edge_len.store(new_edges.len(), Ordering::Relaxed);

        for s in self.dag_tt.iter() {
            s.store(0, Ordering::Relaxed);
        }
        for (i, sn) in new_nodes.iter().enumerate() {
            if sn.terminal != TERM_DRAW && sn.zobrist != 0 {
                self.dag_insert(sn.zobrist, i);
            }
        }
        true
    }

    fn reset_dag(&self) {
        self.node_len.store(0, Ordering::Relaxed);
        self.edge_len.store(0, Ordering::Relaxed);
        for s in self.dag_tt.iter() {
            s.store(0, Ordering::Relaxed);
        }
    }
}

// ------------------------------------------------------------------ Leaf evaluation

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
    arena: &MctsArena,
    pos: &mut Position,
    net: Option<&EvalCore>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
) -> f32 {
    if pos.halfmove <= 20 {
        let key = pos.zobrist;
        if let Some(ev) = arena.eval_tt_probe(key) {
            return ev;
        }
        let cp = eval_static_cp(pos, net, finny, screlu_finny);
        let ev = cp_to_winprob(cp);
        arena.eval_tt_store(key, ev);
        ev
    } else {
        let cp = eval_static_cp(pos, net, finny, screlu_finny);
        cp_to_winprob(cp)
    }
}

/// Fast incremental 2-ply Micro-QSearch for MCTS leaves.
/// Resolves hanging pieces, winning recaptures (`SEE >= 50`), queen promotions,
/// and check evasions by exploiting `V5Net`'s ~0.25us 1-ply incremental path
/// immediately under the stand-pat leaf evaluation. Quiet leaves pay 0 extra NNUE evals!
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
    if qs_ply >= 2 {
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
    let mut tried = 0u32;
    let max_tries = if in_check { 64 } else { 3 };
    for i in 0..n {
        if tried >= max_tries {
            break;
        }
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
                if pc != EMPTY && stand_pat + eval::MG_VALUE[piece_type(pc)] + 150 < alpha {
                    continue;
                }
            }
            // Only chase genuinely winning captures/recaptures (SEE >= 50) to keep NPS blazing fast!
            if !pos.see_ge(m, 50) {
                continue;
            }
        }
        if !pos.is_legal_fast(m, pinned, in_check) {
            continue;
        }
        let child_ic = pos.gives_check_fast(m, &csq, dc_cands);
        pos.make_move(m);
        legal += 1;
        tried += 1;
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
    arena: &MctsArena,
    pos: &mut Position,
    in_check: bool,
    cfg: &MctsConfig,
    net: Option<&EvalCore>,
    val_net: Option<&MctsValueNet>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
    val_finny: &mut MctsValFinny,
) -> (f32, u8) {
    if let Some(vnet) = val_net {
        // Dedicated MCTS-native WDL value network (trained on unfiltered tactical + quiet positions!).
        if pos.halfmove <= 20 {
            if let Some(ev) = arena.eval_tt_probe(pos.zobrist) {
                return (ev, TERM_NONE);
            }
            let draw_val = 0.50 - 0.03 * ((cfg.dynamism.clamp(0, 100) as f32) * 0.01);
            let ev = vnet.evaluate_q(pos, val_finny, draw_val);
            arena.eval_tt_store(pos.zobrist, ev);
            return (ev, TERM_NONE);
        } else {
            let draw_val = 0.50 - 0.03 * ((cfg.dynamism.clamp(0, 100) as f32) * 0.01);
            return (vnet.evaluate_q(pos, val_finny, draw_val), TERM_NONE);
        }
    }
    if cfg.use_qsearch {
        if pos.halfmove <= 20 && !in_check {
            if let Some(ev) = arena.eval_tt_probe(pos.zobrist) {
                return (ev, TERM_NONE);
            }
        }
        let cp = mcts_qsearch(pos, -INF, INF, 0, in_check, net, finny, screlu_finny);
        if cp >= MATE_IN_MAX {
            return (1.0, TERM_WIN);
        }
        if cp <= -MATE_IN_MAX {
            return (0.0, TERM_LOSS);
        }
        let ev = cp_to_winprob(cp);
        if pos.halfmove <= 20 && !in_check {
            arena.eval_tt_store(pos.zobrist, ev);
        }
        (ev, TERM_NONE)
    } else {
        (eval_static_cached(arena, pos, net, finny, screlu_finny), TERM_NONE)
    }
}

// ------------------------------------------------------------------ Lock-free node expansion

/// Atomically claim and expand `node_idx` via CAS (`STATE_UNEXPANDED -> STATE_EXPANDING -> STATE_EXPANDED`).
/// Returns `Some((leaf_v, terminal))` if this node is terminal, or if another thread is currently expanding it.
fn try_expand_node(
    arena: &MctsArena,
    node_idx: usize,
    pos: &mut Position,
    in_check: bool,
    is_root: bool,
    searchmoves: &[Move],
    cfg: &MctsConfig,
    ext_pol: Option<&AnyExtPolicy>,
) -> Option<(f32, u8)> {
    let node = &arena.nodes[node_idx];
    if node
        .state
        .compare_exchange(
            STATE_UNEXPANDED,
            STATE_EXPANDING,
            Ordering::Acquire,
            Ordering::Acquire,
        )
        .is_err()
    {
        // Either already expanded (caller checks) or another thread is mid-expansion;
        // return current leaf value cleanly without spinning.
        return Some((node.eval_v(), node.terminal.load(Ordering::Relaxed)));
    }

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
        let (v, term): (f32, u8) = if in_check {
            (0.0, TERM_LOSS)
        } else {
            (0.5, TERM_DRAW)
        };
        node.terminal.store(term, Ordering::Relaxed);
        node.eval_v_bits.store(v.to_bits(), Ordering::Relaxed);
        node.state.store(STATE_EXPANDED, Ordering::Release);
        return Some((v, term));
    }

    // Immediate mate-in-1 detection: prove TERM_WIN 2 plies earlier and skip neural policy!
    for &m in &legal_moves[..n_legal] {
        if pos.gives_check_fast(m, &csq, dc_cands) {
            pos.make_move(m);
            let opp_occ = pos.occ[pos.stm.idx()];
            let opp_pinned = pos.blockers_for_king(pos.stm) & opp_occ;
            let mut eml = MoveList::new();
            pos.generate_evasions(&mut eml);
            let mut any_evasion = false;
            for ei in 0..eml.len {
                if pos.is_legal_fast(eml.get(ei), opp_pinned, true) {
                    any_evasion = true;
                    break;
                }
            }
            pos.unmake_move(m);
            if !any_evasion {
                if is_root {
                    let fe = arena.edge_len.fetch_add(1, Ordering::Relaxed);
                    if fe < arena.edges.len() {
                        arena.edges[fe].init(m, 65535);
                        arena.edges[fe].child.store((TERM_LOSS as u32) << EDGE_TERM_SHIFT, Ordering::Relaxed);
                        arena.edges[fe].visits.store(1, Ordering::Relaxed);
                        arena.edges[fe].q_sum.store(Q_SCALE as u64, Ordering::Relaxed);
                        node.first_edge.store(fe as u32, Ordering::Relaxed);
                        node.num_edges.store(1, Ordering::Relaxed);
                    }
                }
                node.terminal.store(TERM_WIN, Ordering::Relaxed);
                node.eval_v_bits.store(1.0f32.to_bits(), Ordering::Relaxed);
                node.state.store(STATE_EXPANDED, Ordering::Release);
                return Some((1.0, TERM_WIN));
            }
        }
    }

    // Reserve contiguous edge slice atomically.
    let first_edge = arena.edge_len.fetch_add(n_legal, Ordering::Relaxed);
    if first_edge + n_legal > arena.edges.len() {
        // Out of edge capacity — roll back state to unexpanded and evaluate as leaf.
        node.state.store(STATE_UNEXPANDED, Ordering::Release);
        return Some((node.eval_v(), TERM_NONE));
    }

    let temp = if is_root {
        cfg.root_policy_temp
    } else {
        cfg.policy_temp
    };
    let mut logits = [0.0f32; 256];
    let mut max_logit = f32::NEG_INFINITY;
    let dyn_scale = (cfg.dynamism.clamp(0, 100) as f32) * 0.01;
    let opp_ksq = pos.king_sq[pos.stm.flip().idx()];
    let opp_kf = (opp_ksq & 7) as i32;
    let opp_kr = (opp_ksq >> 3) as i32;

    if let Some(ep) = ext_pol {
        ep.eval_moves(pos, &legal_moves[..n_legal], &mut logits[..n_legal]);
        let inv_t = 1.0 / temp.max(0.1);
        for i in 0..n_legal {
            let mut l = logits[i] * inv_t;
            if dyn_scale > 0.0 {
                let m = legal_moves[i];
                if pos.gives_check_fast(m, &csq, dc_cands) {
                    l += 0.45 * dyn_scale;
                }
                if m.is_promo() || m.is_ep() || pos.board[m.to() as usize] != EMPTY {
                    l += 0.25 * dyn_scale;
                }
                let tf = (m.to() & 7) as i32;
                let tr = (m.to() >> 3) as i32;
                if (tf - opp_kf).abs().max((tr - opp_kr).abs()) <= 2 {
                    l += 0.20 * dyn_scale;
                }
            }
            logits[i] = l;
            if l > max_logit {
                max_logit = l;
            }
        }
    } else {
        let pctx = policy::Ctx::new(pos);
        let inv_scale = 1.0 / (1000.0 * temp.max(0.1));
        for i in 0..n_legal {
            let m = legal_moves[i];
            let mut l = (pctx.raw_score(pos, m) as f32) * inv_scale;
            if pos.gives_check_fast(m, &csq, dc_cands) {
                l += 0.35 + 0.25 * dyn_scale;
            }
            if l > max_logit {
                max_logit = l;
            }
            logits[i] = l;
        }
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

    let mut gini = 0.0f32;
    let mut ranked = [(Move::NULL, 0u16); 256];
    for i in 0..n_legal {
        let p = probs[i] * inv_sum;
        gini += p * p;
        let p_u16 = (p * 65535.0).round().clamp(1.0, 65535.0) as u16;
        ranked[i] = (legal_moves[i], p_u16);
    }
    // Sort edges by descending policy so `select_edge` only scans visited prefix + 1 unvisited edge!
    for i in 1..n_legal {
        let key = ranked[i];
        let mut j = i;
        while j > 0 && ranked[j - 1].1 < key.1 {
            ranked[j] = ranked[j - 1];
            j -= 1;
        }
        ranked[j] = key;
    }
    for i in 0..n_legal {
        arena.edges[first_edge + i].init(ranked[i].0, ranked[i].1);
    }

    node.first_edge.store(first_edge as u32, Ordering::Relaxed);
    node.num_edges.store(n_legal as u16, Ordering::Relaxed);
    node.seen_hi.store(0, Ordering::Relaxed);
    node.gini_bits.store(gini.to_bits(), Ordering::Relaxed);
    node.state.store(STATE_EXPANDED, Ordering::Release);
    None
}

// ------------------------------------------------------------------ Lock-free PUCT selection + Virtual Loss

#[inline]
fn edge_q_shared(arena: &MctsArena, e: &AtomicEdge, e_vis: u32) -> f32 {
    let c_raw = e.child.load(Ordering::Acquire);
    if (c_raw & EDGE_TRANSPOSED) != 0 {
        let c = (c_raw & EDGE_CHILD_MASK) as usize;
        if c != 0 {
            let cn = &arena.nodes[c];
            let c_vis = cn.visits.load(Ordering::Relaxed);
            if c_vis > e_vis {
                return 1.0 - cn.q_mean();
            }
        }
    }
    e.q_mean(e_vis)
}

#[inline]
fn select_edge(arena: &MctsArena, node_idx: usize, is_root: bool, cfg: &MctsConfig) -> usize {
    let node = &arena.nodes[node_idx];
    let start = node.first_edge.load(Ordering::Relaxed) as usize;
    let ne = node.num_edges.load(Ordering::Relaxed) as usize;
    // Edges are sorted by descending policy: every unvisited edge beyond `seen_hi`
    // has policy <= edges[start + seen_hi], so scanning `0..=(seen_hi).min(ne-1)`
    // is 100% mathematically identical to scanning all `ne` edges (~8-10x faster)!
    let scan_n = ((node.seen_hi.load(Ordering::Relaxed) as usize) + 1).min(ne);
    let end = start + scan_n;

    let visited_policy = ((node.visited_policy.load(Ordering::Relaxed) as f32) * (1.0 / 65535.0))
        .min(1.0);
    let total_eff_visits = node
        .visits
        .load(Ordering::Relaxed)
        .saturating_sub(1)
        .saturating_add(node.vloss.load(Ordering::Relaxed));

    let q_mean = node.q_mean();
    let fpu_red = if is_root {
        cfg.root_fpu_reduction
    } else {
        cfg.fpu_reduction
    };
    let fpu = (q_mean - fpu_red * visited_policy.sqrt()).clamp(0.0, 1.0);

    let n_parent = total_eff_visits.max(1) as f32;
    let cpuct_log = 1.0 + cfg.cpuct_factor * ((n_parent + cfg.cpuct_base) / cfg.cpuct_base).ln();
    let gini_mult = (1.0 - 0.5 * (node.gini() - 0.25)).clamp(0.65, 1.50);
    let explore_mult = cfg.cpuct * cpuct_log * gini_mult * n_parent.sqrt();

    let mut best_ei = start;
    let mut best_score = f32::NEG_INFINITY;

    for ei in start..end {
        let e = &arena.edges[ei];
        let c_raw = e.child.load(Ordering::Relaxed);
        let ct = (c_raw >> EDGE_TERM_SHIFT) as u8;
        if ct == TERM_LOSS {
            return ei;
        }
        let p = (e.policy.load(Ordering::Relaxed) as f32) * (1.0 / 65535.0);
        let sc = if ct == TERM_WIN {
            -100.0 + p
        } else {
            let vis = e.visits.load(Ordering::Relaxed);
            let vl = e.vloss.load(Ordering::Relaxed);
            let n_eff = vis + vl;
            let q = if vis > 0 {
                let raw_q = if (c_raw & EDGE_TRANSPOSED) != 0 {
                    let c = (c_raw & EDGE_CHILD_MASK) as usize;
                    let cn = &arena.nodes[c];
                    if cn.visits.load(Ordering::Relaxed) > vis {
                        1.0 - cn.q_mean()
                    } else {
                        e.q_mean(vis)
                    }
                } else {
                    e.q_mean(vis)
                };
                if vl > 0 {
                    raw_q * (vis as f32) / (n_eff as f32)
                } else {
                    raw_q
                }
            } else if vl > 0 {
                (fpu * 0.5).clamp(0.0, 1.0)
            } else {
                fpu
            };
            q + explore_mult * p / (1.0 + n_eff as f32)
        };
        if sc > best_score {
            best_score = sc;
            best_ei = ei;
        }
    }
    let next_hi = ((best_ei - start) + 1) as u16;
    if next_hi > node.seen_hi.load(Ordering::Relaxed) {
        node.seen_hi.fetch_max(next_hi, Ordering::Relaxed);
    }
    best_ei
}

fn extract_pv(arena: &MctsArena, root_idx: usize, max_len: usize) -> Vec<Move> {
    let mut pv = Vec::with_capacity(max_len);
    let mut cur = root_idx;
    let mut seen = [0usize; 32];
    let mut n_seen = 0usize;
    for _ in 0..max_len {
        let node = &arena.nodes[cur];
        if node.state.load(Ordering::Acquire) != STATE_EXPANDED {
            break;
        }
        let ne = node.num_edges.load(Ordering::Relaxed) as usize;
        if ne == 0 {
            break;
        }
        if n_seen < seen.len() {
            seen[n_seen] = cur;
            n_seen += 1;
        }
        let start = node.first_edge.load(Ordering::Relaxed) as usize;
        let end = start + ne;
        let mut best_ei = None;
        let mut best_key = (0u8, 0u32, f32::NEG_INFINITY);
        for ei in start..end {
            let e = &arena.edges[ei];
            let vis = e.visits.load(Ordering::Relaxed);
            if vis == 0 && best_ei.is_some() {
                continue;
            }
            let c = e.child_idx();
            let win_rank = if c != 0 {
                match arena.nodes[c].terminal.load(Ordering::Relaxed) {
                    TERM_LOSS => 2,
                    TERM_WIN => 0,
                    _ => 1,
                }
            } else {
                1
            };
            let q = edge_q_shared(arena, e, vis);
            let key = (win_rank, vis, q);
            if best_ei.is_none()
                || key.0 > best_key.0
                || (key.0 == best_key.0 && (key.1 > best_key.1 || (key.1 == best_key.1 && key.2 > best_key.2)))
            {
                best_key = key;
                best_ei = Some(ei);
            }
        }
        let Some(ei) = best_ei else { break };
        let e = &arena.edges[ei];
        pv.push(e.get_move());
        let next = e.child_idx();
        if next == 0 || e.visits.load(Ordering::Relaxed) == 0 || seen[..n_seen].contains(&next) {
            break;
        }
        cur = next;
    }
    pv
}

/// KataGo/Monty-style LCB root move selection over the shared DAG root.
fn best_root_edges(arena: &MctsArena, root_idx: usize) -> (Option<usize>, Option<usize>) {
    let node = &arena.nodes[root_idx];
    if node.state.load(Ordering::Acquire) != STATE_EXPANDED {
        return (None, None);
    }
    let start = node.first_edge.load(Ordering::Relaxed) as usize;
    let end = start + node.num_edges.load(Ordering::Relaxed) as usize;
    let mut max_visits = 0u32;
    for ei in start..end {
        let v = arena.edges[ei].visits.load(Ordering::Relaxed);
        if v > max_visits {
            max_visits = v;
        }
    }
    let use_lcb = max_visits >= 64;
    let lcb_min_visits = (max_visits / 4).max(32);

    let rank_of = |ei: usize| -> (u8, i32, u32) {
        let e = &arena.edges[ei];
        let vis = e.visits.load(Ordering::Relaxed);
        let c = e.child_idx();
        let win_rank = if c != 0 {
            match arena.nodes[c].terminal.load(Ordering::Relaxed) {
                TERM_LOSS => 2,
                TERM_WIN => 0,
                _ => 1,
            }
        } else {
            1
        };
        let q = edge_q_shared(arena, e, vis);
        if use_lcb && vis >= lcb_min_visits {
            let lcb = q - 0.55 / (vis as f32).sqrt();
            (win_rank, (lcb * 1_000_000.0) as i32, vis)
        } else if use_lcb {
            (win_rank, -1_000_000 + (vis as i32), vis)
        } else {
            (win_rank, (vis as i32) * 1000 + (q * 100.0) as i32, vis)
        }
    };

    let mut best1: Option<usize> = None;
    let mut best2: Option<usize> = None;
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
        let mtg = limits.movestogo.unwrap_or(22).clamp(4, 50) as u64;
        let base = avail / mtg + (inc_u * 4) / 5;
        let soft_ms = base.clamp(1, (avail * 4) / 10 + 1);
        let hard_ms = (soft_ms * 3).min((avail * 65) / 100 + 1).max(soft_ms);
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

/// Shared-DAG worker loop: every thread concurrently descends, expands via CAS,
/// evaluates via its thread-local Finny cache + shared lock-free eval TT, and
/// backs up via lock-free atomic adds with virtual-loss removal.
#[allow(clippy::too_many_arguments)]
fn shared_dag_worker(
    arena: &MctsArena,
    pos: &mut Position,
    root_ic: bool,
    cfg: MctsConfig,
    net: Option<&EvalCore>,
    val_net: Option<&MctsValueNet>,
    ext_pol: Option<&AnyExtPolicy>,
    finny: &mut FinnyTable,
    screlu_finny: &mut ScreluFinny,
    val_finny: &mut MctsValFinny,
    smp_stop: &AtomicBool,
    shared_rollouts: &AtomicU64,
    multi_thread: bool,
    is_main: bool,
    start: Instant,
    soft: Option<Duration>,
    hard: Option<Duration>,
    time_managed: bool,
    node_limit: Option<u64>,
) -> (u64, u64, usize) {
    let root_idx = 0usize;
    let mut path_nodes = [0usize; MAX_TREE_PLY];
    let mut path_edges = [0usize; MAX_TREE_PLY];
    let mut path_moves = [Move::NULL; MAX_TREE_PLY];

    let mut local_rollouts: u64 = 0;
    let mut reported: u64 = 0;
    let mut sum_depth: u64 = 0;
    let mut max_depth: usize = 1;
    let mut last_info_time = start;
    let mut last_info_rollouts: u64 = 0;
    let mut prev_best_mv = Move::NULL;
    let mut best_changes: u32 = 0;
    let root_init_q = arena.nodes[root_idx].q_mean();
    let root_init_visits = arena.nodes[root_idx].visits.load(Ordering::Relaxed);

    loop {
        if (local_rollouts & 63) == 0 && local_rollouts > 0 {
            let delta = local_rollouts - reported;
            let tot = shared_rollouts.fetch_add(delta, Ordering::Relaxed) + delta;
            reported = local_rollouts;

            if let Some(nl) = node_limit {
                if tot >= nl {
                    smp_stop.store(true, Ordering::Relaxed);
                    break;
                }
            }
            if STOP_REQUESTED.load(Ordering::Relaxed) || smp_stop.load(Ordering::Relaxed) {
                break;
            }
            if !arena.has_capacity(256) {
                smp_stop.store(true, Ordering::Relaxed);
                break;
            }
            if tot >= 64 && arena.nodes[root_idx].terminal.load(Ordering::Relaxed) != TERM_NONE {
                smp_stop.store(true, Ordering::Relaxed);
                break;
            }
            if is_main && !PONDERING.load(Ordering::Acquire) {
                let el = start.elapsed();
                if let Some(h) = hard {
                    if el >= h {
                        smp_stop.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                if let Some(s) = soft {
                    if !time_managed {
                        if el >= s {
                            smp_stop.store(true, Ordering::Relaxed);
                            break;
                        }
                    } else if tot >= 256 {
                        let (b1, b2) = best_root_edges(arena, root_idx);
                        if let Some(e1) = b1 {
                            let mv1 = arena.edges[e1].get_move();
                            if prev_best_mv != Move::NULL && mv1 != prev_best_mv {
                                best_changes = best_changes.saturating_add(1);
                            }
                            prev_best_mv = mv1;

                            let v1 = arena.edges[e1].visits.load(Ordering::Relaxed);
                            let v2 = b2.map_or(0, |e2| arena.edges[e2].visits.load(Ordering::Relaxed));
                            let q1 = edge_q_shared(arena, &arena.edges[e1], v1);
                            let q2 = b2.map_or(0.0, |e2| edge_q_shared(arena, &arena.edges[e2], v2));
                            let el_ms = el.as_millis().max(1) as f64;
                            let soft_ms = s.as_millis().max(1) as f64;

                            let mut scale = 1.0f64;
                            if v1 > 0 && v2 * 6 < v1 && best_changes == 0 && q1 >= q2 + 0.02 {
                                scale = 0.72;
                            } else if v2 * 3 > v1 * 2 || best_changes >= 2 || (q1 - q2).abs() < 0.02 {
                                scale = 1.65;
                            }
                            // Tactical alarm: if root Q dropped sharply, extend to find the refutation/defense!
                            if q1 + 0.04 < root_init_q {
                                scale = scale.max(1.85);
                            }
                            let adj_soft = (soft_ms * scale)
                                .min(hard.map_or(soft_ms * 2.5, |h| h.as_millis() as f64));
                            if el_ms >= adj_soft {
                                smp_stop.store(true, Ordering::Relaxed);
                                break;
                            }
                            // Only early-stop on uncatchable visit lead when NOT riding stale reused visits
                            // AND the leading move is clearly ahead in Q as well.
                            if el_ms >= soft_ms * 0.65
                                && v1 > v2
                                && q1 >= q2 + 0.015
                                && (tot as u32) > root_init_visits
                            {
                                let rate = (tot as f64) / el_ms;
                                let rem_rollouts = (rate * (adj_soft - el_ms).max(0.0)) as u32;
                                if v2 + rem_rollouts < v1 {
                                    smp_stop.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 1. SELECTION: lock-free descent with virtual loss on each traversed edge.
        let mut cur = root_idx;
        let mut ply = 0usize;
        let leaf_v: f32;
        let mut leaf_term = TERM_NONE;

        loop {
            let node = &arena.nodes[cur];
            let nt = node.terminal.load(Ordering::Relaxed);
            if nt != TERM_NONE {
                leaf_term = nt;
                leaf_v = match nt {
                    TERM_WIN => 1.0,
                    TERM_LOSS => 0.0,
                    _ => 0.5,
                };
                break;
            }
            let st = node.state.load(Ordering::Acquire);
            if st != STATE_EXPANDED {
                if st == STATE_UNEXPANDED
                    && node.visits.load(Ordering::Relaxed) > 0
                    && ply + 1 < MAX_TREE_PLY
                {
                    let cur_ic = if ply == 0 { root_ic } else { pos.in_check(pos.stm) };
                    if let Some((tv, tt)) =
                        try_expand_node(arena, cur, pos, cur_ic, false, &[], &cfg, ext_pol)
                    {
                        leaf_v = tv;
                        leaf_term = tt;
                        break;
                    }
                    // Successfully expanded; check num_edges.
                    if arena.nodes[cur].num_edges.load(Ordering::Relaxed) == 0 {
                        leaf_v = arena.nodes[cur].eval_v();
                        leaf_term = arena.nodes[cur].terminal.load(Ordering::Relaxed);
                        break;
                    }
                } else {
                    leaf_v = node.eval_v();
                    break;
                }
            } else if node.num_edges.load(Ordering::Relaxed) == 0 {
                leaf_v = node.eval_v();
                break;
            }

            if ply + 1 >= MAX_TREE_PLY {
                leaf_v = node.eval_v();
                break;
            }

            let ei = select_edge(arena, cur, ply == 0, &cfg);
            if multi_thread {
                arena.edges[ei].vloss.fetch_add(1, Ordering::Relaxed);
                arena.nodes[cur].vloss.fetch_add(1, Ordering::Relaxed);
            }
            let mv = arena.edges[ei].get_move();
            path_nodes[ply] = cur;
            path_edges[ply] = ei;
            path_moves[ply] = mv;

            pos.make_move(mv);
            ply += 1;

            let child_idx = arena.edges[ei].child_idx();
            if child_idx != 0 {
                if (pos.halfmove >= 4 && (pos.halfmove >= 100 || pos.is_repetition(ply, ply)))
                    || path_nodes[..ply].contains(&child_idx)
                {
                    leaf_v = 0.5;
                    leaf_term = TERM_DRAW;
                    break;
                }
                cur = child_idx;
                continue;
            }

            // 2. NEW LEAF / DAG TRANSPOSITION LINK
            let is_draw = (pos.halfmove >= 4
                && (pos.halfmove >= 100 || pos.is_repetition(ply, ply)))
                || pos.is_insufficient_material();

            if !is_draw && pos.halfmove <= 20 {
                if let Some(existing_idx) = arena.dag_probe(pos.zobrist) {
                    let et = arena.nodes[existing_idx].terminal.load(Ordering::Relaxed);
                    if et != TERM_DRAW && !path_nodes[..ply].contains(&existing_idx) {
                        let packed = (existing_idx as u32)
                            | EDGE_TRANSPOSED
                            | ((et as u32) << EDGE_TERM_SHIFT);
                        let _ = arena.edges[ei].child.compare_exchange(
                            0,
                            packed,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        );
                        leaf_v = arena.nodes[existing_idx].q_mean();
                        leaf_term = et;
                        break;
                    }
                }
            }

            let cur_ic = pos.in_check(pos.stm);

            let (v, term) = if is_draw {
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
                } else {
                    eval_leaf(
                        arena,
                        pos,
                        cur_ic,
                        &cfg,
                        net,
                        val_net,
                        finny,
                        screlu_finny,
                        val_finny,
                    )
                }
            };

            let new_idx = arena.node_len.fetch_add(1, Ordering::Relaxed);
            if new_idx < arena.nodes.len() {
                arena.nodes[new_idx].init(pos.zobrist, v, term, 1);
                let packed = (new_idx as u32) | ((term as u32) << EDGE_TERM_SHIFT);
                if arena.edges[ei]
                    .child
                    .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    if term != TERM_DRAW && pos.halfmove <= 20 {
                        arena.dag_insert(pos.zobrist, new_idx);
                    }
                }
            }
            leaf_v = v;
            leaf_term = term;
            break;
        }

        // Unmake all moves cleanly back to root.
        for k in (0..ply).rev() {
            pos.unmake_move(path_moves[k]);
        }

        // 3. LOCK-FREE BACKUP + VIRTUAL LOSS REMOVAL + MCTS-SOLVER PROPAGATION
        let mut v_up = leaf_v;
        let mut child_term = leaf_term;
        for k in (0..ply).rev() {
            v_up = 1.0 - v_up;
            let p_idx = path_nodes[k];
            let ei = path_edges[k];
            let edge = &arena.edges[ei];
            let p_node = &arena.nodes[p_idx];

            // Cache child's proven terminal status right in the edge for 1-pass select_edge.
            if child_term != TERM_NONE {
                edge.mark_child_term(child_term);
            }

            // MCTS-Solver propagation.
            let p_term = p_node.terminal.load(Ordering::Relaxed);
            if p_term == TERM_NONE {
                if child_term == TERM_LOSS {
                    p_node.terminal.store(TERM_WIN, Ordering::Relaxed);
                    v_up = 1.0;
                    child_term = TERM_WIN;
                } else if child_term == TERM_WIN {
                    let ne = p_node.num_edges.load(Ordering::Relaxed) as usize;
                    let mut all_lose = (p_node.seen_hi.load(Ordering::Relaxed) as usize) >= ne;
                    if all_lose {
                        let start = p_node.first_edge.load(Ordering::Relaxed) as usize;
                        let end = start + ne;
                        for ci in start..end {
                            let c = arena.edges[ci].child_idx();
                            if c == 0 || arena.nodes[c].terminal.load(Ordering::Relaxed) != TERM_WIN
                            {
                                all_lose = false;
                                break;
                            }
                        }
                    }
                    if all_lose {
                        p_node.terminal.store(TERM_LOSS, Ordering::Relaxed);
                        v_up = 0.0;
                        child_term = TERM_LOSS;
                    } else {
                        child_term = TERM_NONE;
                    }
                } else {
                    child_term = TERM_NONE;
                }
            } else {
                child_term = p_term;
            }

            let vf = v_up as f64;
            let q_fp = (vf * Q_SCALE).round() as u64;
            let q_sq_fp = (vf * vf * Q_SCALE).round() as u64;
            edge.q_sum.fetch_add(q_fp, Ordering::Relaxed);
            if edge.visits.fetch_add(1, Ordering::Relaxed) == 0 {
                p_node
                    .visited_policy
                    .fetch_add(edge.policy.load(Ordering::Relaxed) as u32, Ordering::Relaxed);
            }
            if multi_thread {
                edge.vloss.fetch_sub(1, Ordering::Relaxed);
                p_node.vloss.fetch_sub(1, Ordering::Relaxed);
            }
            p_node.q_sum.fetch_add(q_fp, Ordering::Relaxed);
            p_node.q_sq_sum.fetch_add(q_sq_fp, Ordering::Relaxed);
            p_node.visits.fetch_add(1, Ordering::Relaxed);
        }

        local_rollouts += 1;
        sum_depth += ply as u64;
        if ply > max_depth {
            max_depth = ply;
        }

        if is_main
            && local_rollouts >= last_info_rollouts + 512
            && last_info_time.elapsed() >= Duration::from_millis(120)
        {
            let pv = extract_pv(arena, root_idx, 16);
            if let (Some(b1), _) = best_root_edges(arena, root_idx) {
                let e = &arena.edges[b1];
                let q = edge_q_shared(arena, e, e.visits.load(Ordering::Relaxed));
                let term = arena.nodes[root_idx].terminal.load(Ordering::Relaxed);
                let avg_d = (sum_depth / local_rollouts.max(1)) as u32;
                let disp_nodes = shared_rollouts.load(Ordering::Relaxed).max(local_rollouts);
                print_mcts_info(pos, avg_d, max_depth, q, term, disp_nodes, start.elapsed(), &pv);
            }
            last_info_time = Instant::now();
            last_info_rollouts = local_rollouts;
        }
    }

    let delta = local_rollouts - reported;
    if delta > 0 {
        shared_rollouts.fetch_add(delta, Ordering::Relaxed);
    }
    (local_rollouts, sum_depth, max_depth)
}

/// Run Alnitak (Lock-Free Shared-DAG Virtual-Loss PUCT-MCTS).
pub fn search_mcts(searcher: &mut Searcher, pos: &mut Position, limits: &Limits) -> (Move, i32) {
    STOP_REQUESTED.store(false, Ordering::Relaxed);
    let start = Instant::now();
    let cfg = searcher.mcts_cfg;
    let overhead = searcher.move_overhead_ms;
    let threads = searcher.threads.clamp(1, 64);

    let net = eval::snapshot();
    let val_net = mcts_value::snapshot();
    let ext_pol = ext_policy_snapshot();
    let (soft, hard, time_managed) = compute_time_budget(pos, limits, overhead);

    let node_limit: Option<u64> = limits.nodes.or_else(|| {
        if soft.is_none() && !limits.infinite && !limits.ponder {
            limits.depth.map(|d| {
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

    let mut main_val_finny = std::mem::take(&mut arena.main_val_finny);
    let root_ic = pos.in_check(pos.stm);
    let root_idx = 0usize;
    let reused = limits.searchmoves.is_empty() && arena.try_reuse_subtree(pos.zobrist);
    let root_v = if reused {
        arena.nodes[root_idx].q_mean()
    } else {
        arena.reset_dag();
        let (rv, _rt) = eval_leaf(
            arena,
            pos,
            root_ic,
            &cfg,
            net.as_ref(),
            val_net.as_deref(),
            &mut searcher.finny,
            &mut searcher.screlu_finny,
            &mut main_val_finny,
        );
        arena.nodes[root_idx].init(pos.zobrist, rv, TERM_NONE, 1);
        arena.node_len.store(1, Ordering::Relaxed);
        arena.dag_insert(pos.zobrist, root_idx);
        if let Some((_tv, tt)) = try_expand_node(
            arena,
            root_idx,
            pos,
            root_ic,
            true,
            &limits.searchmoves,
            &cfg,
            ext_pol.as_deref(),
        ) {
            arena.main_val_finny = main_val_finny;
            if tt == TERM_WIN && arena.nodes[root_idx].num_edges.load(Ordering::Relaxed) >= 1 {
                let mate_mv = arena.edges
                    [arena.nodes[root_idx].first_edge.load(Ordering::Relaxed) as usize]
                    .get_move();
                let cp = MATE - 1;
                print_mcts_info(pos, 1, 1, 1.0, TERM_WIN, 1, start.elapsed(), &[mate_mv]);
                searcher.nodes = 1;
                searcher.best_move = mate_mv;
                searcher.best_score = cp;
                searcher.best_pv = vec![mate_mv];
                return (mate_mv, cp);
            }
            return (Move::NULL, if root_ic { -MATE } else { 0 });
        }
        rv
    };
    arena.last_root_pos = Some(pos.clone());

    if time_managed && arena.nodes[root_idx].num_edges.load(Ordering::Relaxed) == 1 {
        arena.main_val_finny = main_val_finny;
        let only_mv = arena.edges[arena.nodes[root_idx].first_edge.load(Ordering::Relaxed) as usize].get_move();
        let cp = winprob_to_cp(root_v);
        print_mcts_info(pos, 1, 1, root_v, TERM_NONE, 1, start.elapsed(), &[only_mv]);
        searcher.nodes = 1;
        searcher.best_move = only_mv;
        searcher.best_score = cp;
        searcher.best_pv = vec![only_mv];
        return (only_mv, cp);
    }

    let smp_stop = AtomicBool::new(false);
    let shared_rollouts = AtomicU64::new(0);

    let (total_rollouts, total_depth, max_depth) = if threads <= 1 {
        let res = shared_dag_worker(
            arena,
            pos,
            root_ic,
            cfg,
            net.as_ref(),
            val_net.as_deref(),
            ext_pol.as_deref(),
            &mut searcher.finny,
            &mut searcher.screlu_finny,
            &mut main_val_finny,
            &smp_stop,
            &shared_rollouts,
            false,
            true,
            start,
            soft,
            hard,
            time_managed,
            node_limit,
        );
        arena.main_val_finny = main_val_finny;
        res
    } else {
        // Ensure persistent per-helper Finny caches exist (allocated ONCE, never per-move!).
        let mut helper_finnys = std::mem::take(&mut arena.helper_finnys);
        while helper_finnys.len() < threads - 1 {
            helper_finnys.push((FinnyTable::new(), ScreluFinny::new(), MctsValFinny::new()));
        }
        helper_finnys.truncate(threads - 1);

        let arena_ref: &MctsArena = arena;
        let smp_stop_ref = &smp_stop;
        let shared_rollouts_ref = &shared_rollouts;
        let net_ref = net.as_ref();
        let vnet_ref = val_net.as_deref();
        let pol_ref = ext_pol.as_deref();

        let (m_res, h_res) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(helper_finnys.len());
            for (i, (h_finny, h_sfinny, h_vfinny)) in helper_finnys.iter_mut().enumerate() {
                let tid = i + 1;
                let mut h_pos = pos.clone();
                let mut h_cfg = cfg;
                // Gentle per-thread cpuct spread complements virtual loss cleanly.
                match tid % 3 {
                    1 => {
                        h_cfg.cpuct *= 0.94;
                        h_cfg.root_cpuct *= 0.94;
                    }
                    2 => {
                        h_cfg.cpuct *= 1.07;
                        h_cfg.root_cpuct *= 1.07;
                    }
                    _ => {}
                }
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(s, move || {
                            crate::search::set_high_qos();
                            shared_dag_worker(
                                arena_ref,
                                &mut h_pos,
                                root_ic,
                                h_cfg,
                                net_ref,
                                vnet_ref,
                                pol_ref,
                                h_finny,
                                h_sfinny,
                                h_vfinny,
                                smp_stop_ref,
                                shared_rollouts_ref,
                                true,
                                false,
                                start,
                                soft,
                                hard,
                                time_managed,
                                node_limit,
                            )
                        })
                        .expect("spawn alnitak helper"),
                );
            }

            let mr = shared_dag_worker(
                arena_ref,
                pos,
                root_ic,
                cfg,
                net_ref,
                vnet_ref,
                pol_ref,
                &mut searcher.finny,
                &mut searcher.screlu_finny,
                &mut main_val_finny,
                smp_stop_ref,
                shared_rollouts_ref,
                true,
                true,
                start,
                soft,
                hard,
                time_managed,
                node_limit,
            );
            smp_stop_ref.store(true, Ordering::Relaxed);
            let mut hrs = Vec::with_capacity(handles.len());
            for h in handles {
                hrs.push(h.join().expect("join alnitak helper"));
            }
            (mr, hrs)
        });

        arena.main_val_finny = main_val_finny;
        arena.helper_finnys = helper_finnys;
        let mut tot_r = m_res.0;
        let mut tot_d = m_res.1;
        let mut mx_d = m_res.2;
        for (r, d, m) in h_res {
            tot_r += r;
            tot_d += d;
            if m > mx_d {
                mx_d = m;
            }
        }
        (tot_r, tot_d, mx_d)
    };

    let pv = extract_pv(arena, root_idx, 20);
    let (b1, _) = best_root_edges(arena, root_idx);
    let (best_mv, best_q) = if let Some(ei) = b1 {
        let e = &arena.edges[ei];
        (e.get_move(), edge_q_shared(arena, e, e.visits.load(Ordering::Relaxed)))
    } else {
        (Move::NULL, 0.5)
    };
    let root_term_final = arena.nodes[root_idx].terminal.load(Ordering::Relaxed);
    let avg_d = (total_depth / total_rollouts.max(1)) as u32;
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

    #[test]
    fn mcts_multithread_smoke() {
        let mut pos = Position::startpos();
        let mut s = Searcher::new(32);
        s.use_mcts = true;
        s.threads = 4;
        let mut lim = Limits::default();
        lim.nodes = Some(2000);
        let (mv, _score) = s.search(&mut pos, lim);
        assert_ne!(mv, Move::NULL);
        assert!(s.nodes >= 2000);
    }

    #[test]
    fn ext_policy_parity_if_configured() {
        let Ok(dir) = std::env::var("ALNITAK_PARITY_DIR") else {
            return;
        };
        let p = std::path::Path::new(&dir);
        let pair = ExtPolicyPair {
            mg: ExtPolicyHalf::load(&p.join("mg-policy.bin"), false).unwrap(),
            eg: ExtPolicyHalf::load(&p.join("eg-policy.bin"), true).unwrap(),
        };
        let fens = [
            // 0: MG, White STM, standard
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            // 1: MG, White STM, castling + captures + SEE
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // 2: MG, Black STM, king on queenside (c8 -> file 2 <= 3, file-mirror!) + en passant
            "2kr1b1r/ppp1pppp/2n2n2/3pP3/3P4/2N2N2/PPP2PPP/R1BQKB1R b KQ - 0 6",
            // 3: EG, White STM, king on b6 (file 1 <= 3, file-mirror!) + underpromotions + captures
            "3r2k1/2P2ppp/1K6/8/8/8/5PPP/3R4 w - - 0 1",
        ];
        for (fi, fen) in fens.iter().enumerate() {
            let pos = Position::from_fen(fen);
            let mut ml = MoveList::new();
            pos.generate_pseudo(&mut ml);
            let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
            let in_check = pos.in_check(pos.stm);
            let mut legal = Vec::new();
            for i in 0..ml.len {
                let m = ml.get(i);
                if pos.is_legal_fast(m, pinned, in_check) {
                    legal.push(m);
                }
            }
            let mut out = vec![0.0f32; legal.len()];
            pair.eval_moves(&pos, &legal, &mut out);
            for (m, &l) in legal.iter().zip(out.iter()) {
                println!("PARITY {} {} {:.6}", fi, pos.format_uci_move(*m), l);
            }
        }
    }
}
