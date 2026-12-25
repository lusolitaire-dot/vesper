//! Iterative-deepening PVS with a transposition table, killers, history and
//! quiescence search. This is the M1 search: correct and reasonably strong, but
//! deliberately missing the pruning stack that arrives at M2.

use crate::eval;
use crate::movegen::MoveList;
use crate::position::Position;
use crate::tt::{TT, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, EVAL_NONE};
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
pub const MATE: i32 = 30_000;
pub const MATE_IN_MAX: i32 = MATE - 1000;
pub const INF: i32 = 32_000;

const HIST_MAX: i32 = 16_384;
/// Correction-history table size (power of two) and update grain.
const CORR_SIZE: usize = 16_384;
const CORR_MASK: usize = CORR_SIZE - 1;

/// Set by the UCI input thread when the GUI sends `stop` while a search is
/// running.  The synchronous search thread polls it in `check_limits`.
pub static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

/// Set while a `go ponder` search is running; cleared by the UCI input thread
/// on `ponderhit` (transitioning cleanly into timed search) or `stop`/`quit`.
pub static PONDERING: AtomicBool = AtomicBool::new(false);

/// Hint macOS to schedule search threads onto Apple Silicon Super/Performance
/// cores instead of Efficiency cores.
#[cfg(target_os = "macos")]
pub fn set_high_qos() {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // QOS_CLASS_USER_INTERACTIVE = 0x21 (prefers Super cores on Apple M6+)
    unsafe {
        pthread_set_qos_class_self_np(0x21, 0);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_high_qos() {}

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct QuietEntry {
    sc: i32,
    qh: i32,
    tb: i16,
    mv: Move,
    _pad: u32,
}

#[derive(Copy, Clone)]
struct PickedMove {
    mv: Move,
    is_quiet: bool,
    bad_cap: bool,
    qh: i32,
    threat_delta: i32,
    has_quiet_stats: bool,
}

struct MovePicker {
    tt_move: Move,
    excluded: Move,
    in_check: bool,
    skip_quiets: bool,
    stage: u8,
    /// Shared capture buffer: good captures grow upward `0..good_n`,
    /// bad captures grow downward `bad_lo..96` (max legal captures in chess <= 74).
    caps: [std::mem::MaybeUninit<(i32, Move, bool)>; 96],
    good_n: usize,
    good_i: usize,
    bad_lo: usize,
    bad_i: usize,
    /// Quiet buffer (max legal moves in any chess position is 218).
    quiets: [std::mem::MaybeUninit<QuietEntry>; 218],
    quiets_n: usize,
    quiets_i: usize,
    killer_idx: usize,
    yielded_killers: [Move; 3],
    yielded_killers_n: usize,
    threats: (Bitboard, Bitboard, Bitboard),
    threats_ready: bool,
}

#[inline]
fn hist_idx(c: usize, from: usize, to: usize, threats: Bitboard) -> usize {
    let ft = ((threats >> from) & 1) as usize;
    let tt = ((threats >> to) & 1) as usize;
    (((c << 12) | (from << 6) | to) << 2) | (ft << 1) | tt
}

#[inline]
fn threat_bonus(
    pt: usize,
    from: u8,
    to: u8,
    threats: (Bitboard, Bitboard, Bitboard),
) -> i32 {
    let fbb = crate::bitboard::bb(from);
    let tbb = crate::bitboard::bb(to);
    let (by_pawn, by_minor, by_rook) = threats;
    match pt {
        KNIGHT | BISHOP => {
            if (fbb & by_pawn) != 0 && (tbb & by_pawn) == 0 {
                3000
            } else if (tbb & by_pawn) != 0 {
                -3000
            } else {
                0
            }
        }
        ROOK => {
            if (fbb & by_minor) != 0 && (tbb & by_minor) == 0 {
                4500
            } else if (tbb & by_minor) != 0 {
                -4500
            } else {
                0
            }
        }
        QUEEN => {
            if (fbb & by_rook) != 0 && (tbb & by_rook) == 0 {
                6000
            } else if (tbb & by_rook) != 0 {
                -6000
            } else {
                0
            }
        }
        _ => 0,
    }
}

impl MovePicker {
    #[inline]
    fn new(tt_move: Move, excluded: Move, in_check: bool) -> Self {
        MovePicker {
            tt_move,
            excluded,
            in_check,
            skip_quiets: false,
            stage: 0,
            // SAFETY: MaybeUninit arrays need no initialisation.
            caps: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            good_n: 0,
            good_i: 0,
            bad_lo: 96,
            bad_i: 96,
            quiets: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            quiets_n: 0,
            quiets_i: 0,
            killer_idx: 0,
            yielded_killers: [Move::NULL; 3],
            yielded_killers_n: 0,
            threats: (0, 0, 0),
            threats_ready: false,
        }
    }

    #[inline]
    fn get_threats(&mut self, pos: &Position) -> (Bitboard, Bitboard, Bitboard) {
        if !self.threats_ready {
            self.threats = pos.opponent_threats();
            self.threats_ready = true;
        }
        self.threats
    }

    #[inline]
    fn pick_best_good(
        arr: &mut [std::mem::MaybeUninit<(i32, Move, bool)>],
        start: usize,
        end: usize,
    ) -> (Move, bool) {
        debug_assert!(start < end && end <= arr.len());
        unsafe {
            let mut bi = start;
            let mut bs = arr.get_unchecked(start).assume_init_ref().0;
            for j in (start + 1)..end {
                let s = arr.get_unchecked(j).assume_init_ref().0;
                if s > bs {
                    bs = s;
                    bi = j;
                }
            }
            let ptr = arr.as_mut_ptr();
            std::ptr::swap(ptr.add(start), ptr.add(bi));
            let e = *(*ptr.add(start)).assume_init_ref();
            (e.1, e.2)
        }
    }

    #[inline]
    fn pick_best_bad(
        arr: &mut [std::mem::MaybeUninit<(i32, Move, bool)>],
        start: usize,
        end: usize,
    ) -> Move {
        debug_assert!(start < end && end <= arr.len());
        unsafe {
            let mut bi = start;
            let mut bs = arr.get_unchecked(start).assume_init_ref().0;
            for j in (start + 1)..end {
                let s = arr.get_unchecked(j).assume_init_ref().0;
                if s > bs {
                    bs = s;
                    bi = j;
                }
            }
            let ptr = arr.as_mut_ptr();
            std::ptr::swap(ptr.add(start), ptr.add(bi));
            (*ptr.add(start)).assume_init_ref().1
        }
    }

    #[inline]
    fn pick_best_quiet(
        arr: &mut [std::mem::MaybeUninit<QuietEntry>],
        start: usize,
        end: usize,
    ) -> QuietEntry {
        debug_assert!(start < end && end <= arr.len());
        unsafe {
            let mut bi = start;
            let mut bs = arr.get_unchecked(start).assume_init_ref().sc;
            for j in (start + 1)..end {
                let s = arr.get_unchecked(j).assume_init_ref().sc;
                if s > bs {
                    bs = s;
                    bi = j;
                }
            }
            let ptr = arr.as_mut_ptr();
            std::ptr::swap(ptr.add(start), ptr.add(bi));
            *(*ptr.add(start)).assume_init_ref()
        }
    }

    fn score_quiet_list(
        &mut self,
        searcher: &Searcher,
        pos: &Position,
        ply: usize,
        qml: &MoveList,
        checks: &[Bitboard; 6],
        skip: &[Move],
        boost_killers: bool,
    ) {
        if qml.len == 0 {
            return;
        }
        let threats = self.get_threats(pos);
        let all_thr = threats.2;
        let pol_ctx = if searcher.policy_active {
            Some(crate::policy::Ctx::new(pos))
        } else {
            None
        };
        let c = pos.stm.idx();
        let pawn_slice = &searcher.pawn_hist[(pos.pawn_key as usize) & 511];
        let ch1 = if ply >= 1 {
            let (pp, pt) = searcher.move_stack[ply - 1];
            if pp < 6 { Some(&searcher.cont_hist[pp][pt]) } else { None }
        } else { None };
        let ch2 = if ply >= 2 {
            let (pp, pt) = searcher.move_stack[ply - 2];
            if pp < 6 { Some(&searcher.cont2_hist[pp][pt]) } else { None }
        } else { None };
        let ch3 = if ply >= 3 {
            let (pp, pt) = searcher.move_stack[ply - 3];
            if pp < 6 { Some(&searcher.cont3_hist[pp][pt]) } else { None }
        } else { None };
        let ch4 = if ply >= 4 {
            let (pp, pt) = searcher.move_stack[ply - 4];
            if pp < 6 { Some(&searcher.cont4_hist[pp][pt]) } else { None }
        } else { None };
        let ch6 = if ply >= 6 {
            let (pp, pt) = searcher.move_stack[ply - 6];
            if pp < 6 { Some(&searcher.cont6_hist[pp][pt]) } else { None }
        } else { None };
        let sk0 = searcher.killers[ply][0];
        let sk1 = searcher.killers[ply][1];
        for i in 0..qml.len {
            let m = qml.get(i);
            if m == self.tt_move || m == self.excluded || skip.contains(&m) {
                continue;
            }
            if self.quiets_n >= self.quiets.len() {
                break;
            }
            let from = m.from() as usize;
            let to = m.to() as usize;
            let mut qh = searcher.history[hist_idx(c, from, to, all_thr)] as i32;
            let pc = pos.board[from];
            let mut tb = 0i32;
            let mut sc = 1_000_000;
            if pc != EMPTY {
                let pt = piece_type(pc);
                qh += (pawn_slice[pt][to] as i32) / 2;
                if let Some(t1) = ch1 {
                    qh += t1[pt][to] as i32;
                }
                if let Some(t2) = ch2 {
                    qh += (t2[pt][to] as i32) * 345 / 511;
                }
                if let Some(t3) = ch3 {
                    qh += (t3[pt][to] as i32) * 151 / 511;
                }
                if let Some(t4) = ch4 {
                    qh += (t4[pt][to] as i32) * 257 / 511;
                }
                if let Some(t6) = ch6 {
                    qh += (t6[pt][to] as i32) * 203 / 511;
                }
                tb = threat_bonus(pt, m.from(), m.to(), threats);
                sc += qh + tb;
                if (crate::bitboard::bb(m.to()) & checks[pt]) != 0 && tb >= 0 {
                    sc += 4000;
                }
            } else {
                sc += qh;
            }
            if boost_killers {
                if m == sk0 {
                    sc = 6_000_000;
                } else if m == sk1 {
                    sc = 5_900_000;
                }
            }
            if let Some(ref ctx) = pol_ctx {
                sc += ctx.bonus(pos, m, searcher.params.pol_scale);
            }
            self.quiets[self.quiets_n].write(QuietEntry {
                sc,
                qh,
                tb: tb as i16,
                mv: m,
                _pad: 0,
            });
            self.quiets_n += 1;
        }
    }

    fn next(
        &mut self,
        searcher: &Searcher,
        pos: &Position,
        ply: usize,
        checks: &[Bitboard; 6],
    ) -> Option<PickedMove> {
        if self.stage == 0 {
            self.stage = 1;
            if self.tt_move != Move::NULL
                && self.tt_move != self.excluded
                && pos.is_pseudo_legal(self.tt_move)
            {
                let m = self.tt_move;
                let is_quiet = !(m.is_ep() || pos.board[m.to() as usize] != EMPTY || m.is_promo());
                return Some(PickedMove {
                    mv: m,
                    is_quiet,
                    bad_cap: false,
                    qh: 0,
                    threat_delta: 0,
                    has_quiet_stats: false,
                });
            }
        }

        if self.stage == 1 {
            self.stage = 2;
            if self.in_check {
                // Dedicated check-evasion generation: only ~2-8 candidate moves instead
                // of generating all ~35 pseudo-legal captures + quiets.
                let mut ev_ml = MoveList::new();
                pos.generate_evasions(&mut ev_ml);
                let mut qml = MoveList::new();
                for i in 0..ev_ml.len {
                    let m = ev_ml.get(i);
                    if m == self.tt_move || m == self.excluded {
                        continue;
                    }
                    let is_tact = m.is_ep() || m.is_promo() || pos.board[m.to() as usize] != EMPTY;
                    if is_tact {
                        let (sc, see_ok) = searcher.score_capture(pos, m);
                        if sc >= 1_000_000 {
                            if self.good_n < self.bad_lo {
                                self.caps[self.good_n].write((sc, m, !see_ok));
                                self.good_n += 1;
                            }
                        } else if self.bad_lo > self.good_n {
                            self.bad_lo -= 1;
                            self.caps[self.bad_lo].write((sc, m, true));
                        }
                    } else {
                        qml.push(m);
                    }
                }
                self.bad_i = self.bad_lo;
                self.score_quiet_list(searcher, pos, ply, &qml, checks, &[], true);
            } else {
                let mut cap_ml = MoveList::new();
                pos.generate_captures(&mut cap_ml);
                for i in 0..cap_ml.len {
                    let m = cap_ml.get(i);
                    if m == self.tt_move || m == self.excluded {
                        continue;
                    }
                    let (sc, see_ok) = searcher.score_capture(pos, m);
                    if sc >= 1_000_000 {
                        if self.good_n < self.bad_lo {
                            self.caps[self.good_n].write((sc, m, !see_ok));
                            self.good_n += 1;
                        }
                    } else if self.bad_lo > self.good_n {
                        self.bad_lo -= 1;
                        self.caps[self.bad_lo].write((sc, m, true));
                    }
                }
                self.bad_i = self.bad_lo;
            }
        }

        if self.stage == 2 {
            if self.good_i < self.good_n {
                let (mv, bad_cap) = Self::pick_best_good(&mut self.caps, self.good_i, self.good_n);
                self.good_i += 1;
                return Some(PickedMove {
                    mv,
                    is_quiet: false,
                    bad_cap,
                    qh: 0,
                    threat_delta: 0,
                    has_quiet_stats: false,
                });
            }
            self.stage = if self.in_check { 5 } else { 3 };
        }

        if self.stage == 3 {
            if self.skip_quiets {
                self.stage = 6;
            } else {
                let max_k = if searcher.params.countermove != 0 { 3 } else { 2 };
                while self.killer_idx < max_k {
                    let km = if self.killer_idx < 2 {
                        searcher.killers[ply][self.killer_idx]
                    } else if ply >= 1 {
                        let (pp, pt) = searcher.move_stack[ply - 1];
                        if pp < 6 {
                            searcher.countermoves[pos.stm.idx()][pp][pt]
                        } else {
                            Move::NULL
                        }
                    } else {
                        Move::NULL
                    };
                    self.killer_idx += 1;
                    if km == Move::NULL
                        || km == self.tt_move
                        || km == self.excluded
                        || self.yielded_killers[..self.yielded_killers_n].contains(&km)
                        || km.is_ep()
                        || km.is_promo()
                        || pos.board[km.to() as usize] != EMPTY
                    {
                        continue;
                    }
                    if pos.is_pseudo_legal(km) {
                        self.yielded_killers[self.yielded_killers_n] = km;
                        self.yielded_killers_n += 1;
                        return Some(PickedMove {
                            mv: km,
                            is_quiet: true,
                            bad_cap: false,
                            qh: 0,
                            threat_delta: 0,
                            has_quiet_stats: false,
                        });
                    }
                }
                self.stage = 4;
            }
        }

        if self.stage == 4 {
            if self.skip_quiets {
                self.stage = 6;
            } else {
                self.stage = 5;
                let mut qml = MoveList::new();
                pos.generate_quiets(&mut qml);
                let skip = self.yielded_killers;
                let skip_n = self.yielded_killers_n;
                self.score_quiet_list(searcher, pos, ply, &qml, checks, &skip[..skip_n], false);
            }
        }

        if self.stage == 5 {
            if !self.skip_quiets && self.quiets_i < self.quiets_n {
                let e = Self::pick_best_quiet(&mut self.quiets, self.quiets_i, self.quiets_n);
                self.quiets_i += 1;
                return Some(PickedMove {
                    mv: e.mv,
                    is_quiet: true,
                    bad_cap: false,
                    qh: e.qh,
                    threat_delta: e.tb as i32,
                    has_quiet_stats: true,
                });
            }
            self.stage = 6;
        }

        if self.stage == 6 {
            if self.bad_i < 96 {
                let mv = Self::pick_best_bad(&mut self.caps, self.bad_i, 96);
                self.bad_i += 1;
                return Some(PickedMove {
                    mv,
                    is_quiet: false,
                    bad_cap: true,
                    qh: 0,
                    threat_delta: 0,
                    has_quiet_stats: false,
                });
            }
            self.stage = 7;
        }

        None
    }
}

/// Whether to append `wdl W D L` (permille, side-to-move) to `info` lines,
/// for lichess-bot's `!eval` chat command.  Set via the `UCI_ShowWDL` UCI
/// option; see `uci.rs`.  Display-only: nothing in search reads it back.
pub static SHOW_WDL: AtomicBool = AtomicBool::new(false);

/// Stockfish-form material-aware WDL model coefficients calibrated to Vesper's
/// default SCReLU centipawn scale (`EVAL_SCALE = 160`). Refit from self-play
/// PGNs via `tools/calibrate_wdl.py`.
const WDL_AS: [f64; 4] = [-5.7230, 17.3502, -15.6120, 163.9854];
const WDL_BS: [f64; 4] = [67.5300, -115.9788, 63.5867, 34.4847];

/// Win/draw/loss permille (side-to-move POV) from a search score and total
/// board material (`p + 3*n + 3*b + 5*r + 9*q`).
///
/// Uses the symmetric material-dependent logistic model:
///   `W(v, m) = 1000 / (1 + exp((a(m) - v) / b(m)))`
///   `L(v, m) = W(-v, m)`
///   `D(v, m) = 1000 - W - L`
/// so `W == L` at `v = 0` and draw mass narrows cleanly as material drops.
pub fn wdl_from_score(score: i32, material: i32) -> (i32, i32, i32) {
    if score >= MATE_IN_MAX {
        return (1000, 0, 0);
    }
    if score <= -MATE_IN_MAX {
        return (0, 0, 1000);
    }
    let m = (material.clamp(17, 78) as f64) / 58.0;
    let a = ((WDL_AS[0] * m + WDL_AS[1]) * m + WDL_AS[2]) * m + WDL_AS[3];
    let b = (((WDL_BS[0] * m + WDL_BS[1]) * m + WDL_BS[2]) * m + WDL_BS[3]).max(1.0);

    // Keep WDL invariant if the user overrides ScreluScale at runtime.
    let scale_norm = if crate::screlu::is_enabled() {
        let s = crate::screlu::SCRELU_SCALE.load(Ordering::Relaxed).max(1) as f64;
        (crate::screlu::EVAL_SCALE as f64) / s
    } else {
        1.0
    };
    let v = (score as f64 * scale_norm).clamp(-4000.0, 4000.0);

    let win_rate = |val: f64| -> i32 {
        (1000.0 / (1.0 + ((a - val) / b).exp())).round() as i32
    };
    let w = win_rate(v).clamp(0, 1000);
    let l = win_rate(-v).clamp(0, 1000 - w);
    let d = 1000 - w - l;
    (w, d, l)
}

#[inline]
fn update_history_entry(entry: &mut i16, delta: i32) {
    let clamped = delta.clamp(-HIST_MAX, HIST_MAX);
    let cur = *entry as i32;
    *entry = (cur + clamped - (cur * clamped.abs()) / HIST_MAX) as i16;
}

#[inline]
fn update_corr_entry(entry: &mut i16, bonus: i32) {
    const CORR_MAX: i32 = 16_384; // 64 cp * 256 grain
    let clamped = bonus.clamp(-CORR_MAX / 4, CORR_MAX / 4);
    let cur = *entry as i32;
    *entry = (cur + clamped - (cur * clamped.abs()) / CORR_MAX) as i16;
}

#[derive(Default, Clone)]
pub struct Limits {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub mate: Option<u32>,
    pub searchmoves: Vec<Move>,
    pub wtime: Option<i64>,
    pub btime: Option<i64>,
    pub winc: Option<i64>,
    pub binc: Option<i64>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
    pub ponder: bool,
}

/// Tunable search parameters (SPSA).  Defaults reproduce the hand-set
/// constants exactly, so behaviour is unchanged until tuned.  Set via the
/// `SearchParams` UCI string option (`name=value,name=value,...`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchParams {
    pub rfp_mult: i32,       // RFP margin per depth (was 80)
    pub rfp_improving: i32,  // RFP improving bonus (was 50)
    pub razor_mult: i32,     // razoring margin per depth (was 450)
    pub probcut_margin: i32, // ProbCut beta margin (was 200)
    pub qs_delta: i32,       // qsearch delta-pruning margin (was 200)
    pub futility_base: i32,  // move-loop futility base (was 100)
    pub futility_mult: i32,  // move-loop futility per depth (was 85)
    pub lmp_base: i32,       // LMP base move limit (was 3, x100)
    pub lmr_base: i32,       // LMR additive constant x100 (was 75)
    pub lmr_div: i32,        // LMR divisor x100 (was 225)
    pub nmp_base: i32,       // NMP reduction base (was 3, x10)
    pub asp_delta: i32,      // aspiration window half-width (was 25)
    /// Policy ordering bonus scale, percent of the distilled logit sum
    /// (default 200 = the original `raw * 2`). 0 disables the prior's effect
    /// on ordering without rebuilding, which is how its contribution is
    /// isolated from the rest of the search.
    pub pol_scale: i32,
    /// Correction-history strength, percent (100 = as designed, 0 = raw eval).
    pub corr_scale: i32,
    // --- audit-round toggles (defaults reproduce checkpoint behavior) ---
    pub nmp_div: i32,        // NMP reduction depth divisor (6 = old)
    pub nmp_eval_div: i32,   // NMP eval-over-beta divisor (0 = off)
    pub lmr_min_depth: i32,  // minimum new_depth for LMR (3 = old)
    pub lmr_floor: i32,      // reduced-search depth floor (2 = old)
    pub check_ext: i32,      // blanket in-check extension (1 = on)
    pub lmr_prune: i32,      // move_count + lmr_depth pruning (1 = SF-style)
    pub cut_lmr: i32,        // extra reduction at cut nodes, 1024ths (0 = off)
    pub iir_cut: i32,        // IIR at cut nodes too (1 = on)
    pub cap_malus: i32,      // capture-history malus for failed captures
    pub tt_eval: i32,        // use TT bound score as static eval where better
    pub rfp_avg: i32,        // RFP returns (eval+beta)/2 instead of eval-margin
    pub singular_bound: i32, // 1 = EXACT entries qualify for singular
    pub sing_cap: i32,       // 1 = at most one singular extension per line
    pub probcut_sf: i32,     // 1 = SF-style ProbCut (all captures, depth-4)
    pub qs_queen: i32,       // 1 = queen promotions only in qsearch
    pub premake_prune: i32,   // 2 = prune before make_move (clone check)
    pub tm_v2: i32,           // 1 = SF-style optimum/maximum time pacing
    pub cap_lmr_hist: i32,    // 1 = include capture_history in capture LMR
    pub hist_futility: i32,   // 1 = history-modulated quiet futility margin
    pub hist_v2: i32,         // 1 = Stockfish linear bonus / gentler malus + LMR fail-low malus
    pub qs_evasion_v2: i32,   // 1 = qsearch cap_hist + quiet evasion ordering + bad-evasion pruning
    pub skip_quiets_lmp: i32, // 1 = Stockfish skip_quiets once LMP fires
    pub asp_v2: i32,          // 1 = score-scaled aspiration delta + fail-high depth reduction
    pub lin_cap_see: i32,     // 1 = linear capture SEE pruning (-180*d - cap_h/16)
    pub opp_worsening: i32,   // 1 = opponent_worsening RFP + in-check eval_stack inheritance
    pub nmp_verify: i32,      // 1 = Stockfish NMP verification search at depth >= 12
    pub countermove: i32,     // 1 = Stockfish countermove heuristic in MovePicker Stage 3
    pub hindsight_lmr: i32,   // 1 = Stockfish 17 hindsight depth adjustment from parent reduction
    pub corr_complexity: i32, // 1 = correction-history complexity modulation on RFP/futility/LMR
    pub fail_low_bonus: i32,  // 1 = Stockfish 16/17 parent quiet bonus when child fails low
    pub mate_threat: i32,     // 1 = NMP mate-threat detection disables LMP/futility & trims LMR
    pub endgame_scale: i32,   // 1 = OCB + zero-pawn lone-minor endgame drawish scaling
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            rfp_mult: 69,
            rfp_improving: 39,
            razor_mult: 451,
            probcut_margin: 215,
            qs_delta: 195,
            futility_base: 94,
            futility_mult: 108,
            lmp_base: 348,
            lmr_base: 112,
            lmr_div: 199,
            nmp_base: 34,
            asp_delta: 21,
            pol_scale: 0,
            corr_scale: 86,
            nmp_div: 6,
            nmp_eval_div: 156,
            lmr_min_depth: 2,
            lmr_floor: 1,
            check_ext: 1,
            lmr_prune: 1,
            cut_lmr: 2204,
            iir_cut: 1,
            cap_malus: 1,
            tt_eval: 0,
            rfp_avg: 0,
            singular_bound: 0,
            sing_cap: 0,
            probcut_sf: 0,
            qs_queen: 0,
            premake_prune: 0,
            tm_v2: 1,
            cap_lmr_hist: 1,
            hist_futility: 1,
            hist_v2: 1,
            qs_evasion_v2: 0,
            skip_quiets_lmp: 0,
            asp_v2: 0,
            lin_cap_see: 0,
            opp_worsening: 0,
            nmp_verify: 0,
            countermove: 0,
            hindsight_lmr: 0,
            corr_complexity: 0,
            fail_low_bonus: 0,
            mate_threat: 0,
            endgame_scale: 0,
        }
    }
}

impl SearchParams {
    pub fn apply_kv(&mut self, s: &str) -> Result<(), String> {
        for item in s.split(',') {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            let (k, v) = item.split_once('=').ok_or_else(|| format!("bad param '{item}'"))?;
            let v: i32 = v.trim().parse().map_err(|_| format!("bad value in '{item}'"))?;
            match k.trim() {
                "rfp_mult" => self.rfp_mult = v,
                "rfp_improving" => self.rfp_improving = v,
                "razor_mult" => self.razor_mult = v,
                "probcut_margin" => self.probcut_margin = v,
                "qs_delta" => self.qs_delta = v,
                "futility_base" => self.futility_base = v,
                "futility_mult" => self.futility_mult = v,
                "lmp_base" => self.lmp_base = v,
                "lmr_base" => self.lmr_base = v,
                "lmr_div" => self.lmr_div = v,
                "nmp_base" => self.nmp_base = v,
                "asp_delta" => self.asp_delta = v,
                "pol_scale" => self.pol_scale = v,
                "corr_scale" => self.corr_scale = v,
                "nmp_div" => self.nmp_div = v,
                "nmp_eval_div" => self.nmp_eval_div = v,
                "lmr_min_depth" => self.lmr_min_depth = v,
                "lmr_floor" => self.lmr_floor = v,
                "check_ext" => self.check_ext = v,
                "lmr_prune" => self.lmr_prune = v,
                "cut_lmr" => self.cut_lmr = v,
                "iir_cut" => self.iir_cut = v,
                "cap_malus" => self.cap_malus = v,
                "tt_eval" => self.tt_eval = v,
                "rfp_avg" => self.rfp_avg = v,
                "singular_bound" => self.singular_bound = v,
                "sing_cap" => self.sing_cap = v,
                "probcut_sf" => self.probcut_sf = v,
                "qs_queen" => self.qs_queen = v,
                "premake_prune" => self.premake_prune = v,
                "tm_v2" => self.tm_v2 = v,
                "cap_lmr_hist" => self.cap_lmr_hist = v,
                "hist_futility" => self.hist_futility = v,
                "hist_v2" => self.hist_v2 = v,
                "qs_evasion_v2" => self.qs_evasion_v2 = v,
                "skip_quiets_lmp" => self.skip_quiets_lmp = v,
                "asp_v2" => self.asp_v2 = v,
                "lin_cap_see" => self.lin_cap_see = v,
                "opp_worsening" => self.opp_worsening = v,
                "nmp_verify" => self.nmp_verify = v,
                "countermove" => self.countermove = v,
                "hindsight_lmr" => self.hindsight_lmr = v,
                "corr_complexity" => self.corr_complexity = v,
                "fail_low_bonus" => self.fail_low_bonus = v,
                "mate_threat" => self.mate_threat = v,
                "endgame_scale" => self.endgame_scale = v,
                "screlu_scale" => crate::screlu::set_eval_scale(v),
                other => return Err(format!("unknown search param '{other}'")),
            }
        }
        Ok(())
    }

    pub fn to_kv_string(&self) -> String {
        format!(
            "rfp_mult={},rfp_improving={},razor_mult={},probcut_margin={},qs_delta={},futility_base={},futility_mult={},lmp_base={},lmr_base={},lmr_div={},nmp_base={},asp_delta={},pol_scale={},corr_scale={},nmp_div={},nmp_eval_div={},lmr_min_depth={},lmr_floor={},check_ext={},lmr_prune={},cut_lmr={},iir_cut={},cap_malus={},tt_eval={},rfp_avg={},singular_bound={},sing_cap={},probcut_sf={},qs_queen={},premake_prune={},tm_v2={},cap_lmr_hist={},hist_futility={},hist_v2={},qs_evasion_v2={},skip_quiets_lmp={},asp_v2={},lin_cap_see={},opp_worsening={},nmp_verify={},countermove={},hindsight_lmr={},corr_complexity={},fail_low_bonus={},mate_threat={},endgame_scale={}",
            self.rfp_mult,
            self.rfp_improving,
            self.razor_mult,
            self.probcut_margin,
            self.qs_delta,
            self.futility_base,
            self.futility_mult,
            self.lmp_base,
            self.lmr_base,
            self.lmr_div,
            self.nmp_base,
            self.asp_delta,
            self.pol_scale,
            self.corr_scale,
            self.nmp_div,
            self.nmp_eval_div,
            self.lmr_min_depth,
            self.lmr_floor,
            self.check_ext,
            self.lmr_prune,
            self.cut_lmr,
            self.iir_cut,
            self.cap_malus,
            self.tt_eval,
            self.rfp_avg,
            self.singular_bound,
            self.sing_cap,
            self.probcut_sf,
            self.qs_queen,
            self.premake_prune,
            self.tm_v2,
            self.cap_lmr_hist,
            self.hist_futility,
            self.hist_v2,
            self.qs_evasion_v2,
            self.skip_quiets_lmp,
            self.asp_v2,
            self.lin_cap_see,
            self.opp_worsening,
            self.nmp_verify,
            self.countermove,
            self.hindsight_lmr,
            self.corr_complexity,
            self.fail_low_bonus,
            self.mate_threat,
            self.endgame_scale
        )
    }

    /// LMR reduction in 1/1024 ply units (fractional, Stockfish-style):
    /// base table scaled by 1024, then contextual adjustments applied by
    /// the caller (PV decreases, TT-PV increases, history adjusts).
    pub fn lmr(&self, depth: usize, moves: usize) -> i32 {
        let base = self.lmr_base as f64 / 100.0;
        let div = (self.lmr_div as f64 / 100.0).max(0.5);
        let r = base + (depth as f64).ln() * (moves as f64).ln() / div;
        (r * 1024.0).round() as i32
    }

    pub fn fill_lmr_table(&self, table: &mut [[i32; 64]; 64]) {
        for d in 0..64 {
            for m in 0..64 {
                table[d][m] = self.lmr(d, m);
            }
        }
    }
}

pub struct Searcher {
    pub tt: Arc<TT>,
    pub threads: usize,
    pub multi_pv: usize,
    pub move_overhead_ms: u64,
    pub params: SearchParams,
    killers: [[Move; 2]; MAX_PLY],
    /// Threat-indexed butterfly history: [side][from][to][from_thr][to_thr].
    history: Box<[i16]>,
    /// Capture history: [colour][attacker piece][to][victim piece].
    cap_hist: Box<[[[[i16; 6]; 64]; 6]; 2]>,
    /// Continuation history (1-ply): [prev piece][prev to][piece][to].
    cont_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    /// Multi-ply continuation histories (plies 2/3/4/6): same indexing,
    /// Stockfish weights 345/151/257/203 (1-ply is 511 above via cont_hist).
    cont2_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    cont3_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    cont4_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    cont6_hist: Box<[[[[i16; 64]; 6]; 64]; 6]>,
    /// Pawn history: [pawn_key & 511][piece][to].
    pawn_hist: Box<[[[i16; 64]; 6]; 512]>,
    /// Correction history (1/256 cp grain): [stm][hash] -> eval bias (side-to-move POV).
    pawn_corr: Box<[[i16; CORR_SIZE]; 2]>,
    /// Split per-colour non-pawn correction history: [stm][piece_colour][hash].
    nonpawn_corr: Box<[[[i16; CORR_SIZE]; 2]; 2]>,
    /// 1-ply and 2-ply continuation correction history: [stm][prev_piece][prev_to].
    cont_corr: Box<[[[i16; 64]; 6]; 2]>,
    cont2_corr: Box<[[[i16; 64]; 6]; 2]>,
    /// Opponent-move stack for continuation indexing: (piece, to) per ply.
    move_stack: [(usize, usize); MAX_PLY],
    /// Precomputed threat-aware main-history index for the quiet move at each ply
    /// (`usize::MAX` for non-quiet / null moves), used by fail-low parent quiet bonus.
    quiet_hidx_stack: [usize; MAX_PLY],
    eval_stack: [i32; MAX_PLY],
    /// LMR reduction applied to reach each ply (for hindsight depth adjustment).
    red_stack: [i32; MAX_PLY],
    /// Countermove heuristic: `[color][prev_piece][prev_to] -> best quiet reply`.
    countermoves: Box<[[[Move; 64]; 6]; 2]>,
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    pv_len: [usize; MAX_PLY],

    pub nodes: u64,
    pub seldepth: usize,
    start: Instant,
    soft: Option<Duration>,
    hard: Option<Duration>,
    time_managed: bool,
    pondering: bool,
    node_limit: Option<u64>,
    mate_limit: Option<u32>,
    root_searchmoves: Vec<Move>,
    root_excluded: [Move; 64],
    root_excluded_len: usize,
    stopped: bool,
    smp_stop: Option<Arc<AtomicBool>>,
    shared_nodes: Option<Arc<AtomicU64>>,
    last_reported_nodes: u64,
    is_helper: bool,
    /// Persistent SMP helper searchers (main thread only).  Created lazily
    /// on first multi-threaded search and reused so their histories persist
    /// across moves (decayed in `reset` like the main thread's).
    helpers: Vec<Searcher>,
    /// Nodes spent per root move `(from << 6) | to` for dynamic time scaling.
    root_nodes: Box<[u64; 4096]>,
    /// Best fully-searched root move of the current (possibly unfinished)
    /// iteration; salvaged when a stop interrupts iterative deepening.
    root_partial_best: Move,
    /// Last completed iteration result (used for Lazy SMP best-thread voting).
    best_move: Move,
    best_score: i32,
    best_pv: Vec<Move>,
    /// Singular extensions already used on the current line, per ply.
    ext_used: [i32; MAX_PLY],
    /// Count of beta cutoffs seen at each ply (Stockfish `cutoffCnt`).
    cutoff_cnt: [u8; MAX_PLY],

    null_ply: usize,
    min_nmp_ply: usize,
    prev_score: i32,
    finished_depth: i32,
    net: Option<eval::EvalCore>,
    finny: crate::nnue::FinnyTable,
    screlu_finny: crate::screlu::ScreluFinny,
    /// Precomputed `[depth][moves]` LMR reduction table (1024ths of a ply).
    lmr_table: Box<[[i32; 64]; 64]>,
    /// Consult the distilled policy prior for quiet ordering at deep nodes.
    policy_active: bool,
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Searcher {
        Searcher {
            tt: Arc::new(TT::new(hash_mb)),
            threads: 1,
            multi_pv: 1,
            move_overhead_ms: 25,
            params: SearchParams::default(),
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: vec![0; 2 * 64 * 64 * 4].into_boxed_slice(),
            cap_hist: Box::new([[[[0; 6]; 64]; 6]; 2]),
            cont_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont2_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont3_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont4_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont6_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            pawn_hist: Box::new([[[0; 64]; 6]; 512]),
            pawn_corr: Box::new([[0; CORR_SIZE]; 2]),
            nonpawn_corr: Box::new([[[0; CORR_SIZE]; 2]; 2]),
            cont_corr: Box::new([[[0; 64]; 6]; 2]),
            cont2_corr: Box::new([[[0; 64]; 6]; 2]),
            move_stack: [(6, 0); MAX_PLY],
            quiet_hidx_stack: [usize::MAX; MAX_PLY],
            eval_stack: [INF; MAX_PLY],
            red_stack: [0; MAX_PLY],
            countermoves: Box::new([[[Move::NULL; 64]; 6]; 2]),
            pv: Box::new([[Move::NULL; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            soft: None,
            hard: None,
            time_managed: false,
            pondering: false,
            node_limit: None,
            mate_limit: None,
            root_searchmoves: Vec::new(),
            root_excluded: [Move::NULL; 64],
            root_excluded_len: 0,
            stopped: false,
            smp_stop: None,
            shared_nodes: None,
            last_reported_nodes: 0,
            is_helper: false,
            helpers: Vec::new(),
            root_nodes: Box::new([0; 4096]),
            root_partial_best: Move::NULL,
            best_move: Move::NULL,
            best_score: -INF,
            best_pv: Vec::new(),
            ext_used: [0; MAX_PLY],
            cutoff_cnt: [0; MAX_PLY],
            null_ply: 0,
            min_nmp_ply: 0,
            prev_score: 0,
            finished_depth: 0,
            net: None,
            finny: crate::nnue::FinnyTable::new(),
            screlu_finny: crate::screlu::ScreluFinny::new(),
            lmr_table: Box::new([[0; 64]; 64]),
            policy_active: false,
        }
    }

    fn new_helper(
        tt: Arc<TT>,
        smp_stop: Arc<AtomicBool>,
        shared_nodes: Arc<AtomicU64>,
        net: Option<eval::EvalCore>,
    ) -> Searcher {
        Searcher {
            tt,
            threads: 1,
            multi_pv: 1,
            move_overhead_ms: 25,
            params: SearchParams::default(),
            killers: [[Move::NULL; 2]; MAX_PLY],
            history: vec![0; 2 * 64 * 64 * 4].into_boxed_slice(),
            cap_hist: Box::new([[[[0; 6]; 64]; 6]; 2]),
            cont_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont2_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont3_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont4_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            cont6_hist: Box::new([[[[0; 64]; 6]; 64]; 6]),
            pawn_hist: Box::new([[[0; 64]; 6]; 512]),
            pawn_corr: Box::new([[0; CORR_SIZE]; 2]),
            nonpawn_corr: Box::new([[[0; CORR_SIZE]; 2]; 2]),
            cont_corr: Box::new([[[0; 64]; 6]; 2]),
            cont2_corr: Box::new([[[0; 64]; 6]; 2]),
            move_stack: [(6, 0); MAX_PLY],
            quiet_hidx_stack: [usize::MAX; MAX_PLY],
            eval_stack: [INF; MAX_PLY],
            red_stack: [0; MAX_PLY],
            countermoves: Box::new([[[Move::NULL; 64]; 6]; 2]),
            pv: Box::new([[Move::NULL; MAX_PLY]; MAX_PLY]),
            pv_len: [0; MAX_PLY],
            nodes: 0,
            seldepth: 0,
            start: Instant::now(),
            soft: None,
            hard: None,
            time_managed: false,
            pondering: false,
            node_limit: None,
            mate_limit: None,
            root_searchmoves: Vec::new(),
            root_excluded: [Move::NULL; 64],
            root_excluded_len: 0,
            stopped: false,
            smp_stop: Some(smp_stop),
            shared_nodes: Some(shared_nodes),
            last_reported_nodes: 0,
            is_helper: true,
            helpers: Vec::new(),
            root_nodes: Box::new([0; 4096]),
            root_partial_best: Move::NULL,
            best_move: Move::NULL,
            best_score: -INF,
            best_pv: Vec::new(),
            ext_used: [0; MAX_PLY],
            cutoff_cnt: [0; MAX_PLY],
            null_ply: 0,
            min_nmp_ply: 0,
            prev_score: 0,
            finished_depth: 0,
            net,
            finny: crate::nnue::FinnyTable::new(),
            screlu_finny: crate::screlu::ScreluFinny::new(),
            lmr_table: Box::new([[0; 64]; 64]),
            policy_active: false,
        }
    }

    pub fn resize(&mut self, mb: usize) {
        self.tt = Arc::new(TT::new(mb));
    }

    pub fn new_game(&mut self) {
        self.tt.clear_with_threads(self.threads);
        self.reset_tables();
        // Persistent SMP helpers keep their own learned tables; reset them
        // too or they leak across games (the UCI layer only sees `self`).
        for h in self.helpers.iter_mut() {
            h.reset_tables();
        }
    }

    fn reset_tables(&mut self) {
        self.history.fill(0);
        self.cap_hist = Box::new([[[[0; 6]; 64]; 6]; 2]);
        self.cont_hist = Box::new([[[[0; 64]; 6]; 64]; 6]);
        self.cont2_hist = Box::new([[[[0; 64]; 6]; 64]; 6]);
        self.cont3_hist = Box::new([[[[0; 64]; 6]; 64]; 6]);
        self.cont4_hist = Box::new([[[[0; 64]; 6]; 64]; 6]);
        self.cont6_hist = Box::new([[[[0; 64]; 6]; 64]; 6]);
        self.pawn_hist = Box::new([[[0; 64]; 6]; 512]);
        self.pawn_corr = Box::new([[0; CORR_SIZE]; 2]);
        self.nonpawn_corr = Box::new([[[0; CORR_SIZE]; 2]; 2]);
        self.cont_corr = Box::new([[[0; 64]; 6]; 2]);
        self.cont2_corr = Box::new([[[0; 64]; 6]; 2]);
        self.countermoves = Box::new([[[Move::NULL; 64]; 6]; 2]);
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.params.fill_lmr_table(&mut self.lmr_table);
        self.finny.clear();
        self.screlu_finny.clear();
    }

    /// Halve all learned histories (called once per root search).
    fn decay_histories(&mut self) {
        for v in self.history.iter_mut() {
            *v /= 2;
        }
        for c in 0..2 {
            for a in 0..6 {
                for t in 0..64 {
                    for v in 0..6 {
                        self.cap_hist[c][a][t][v] /= 2;
                    }
                }
            }
        }
        for p in 0..6 {
            for pt in 0..64 {
                for q in 0..6 {
                    for t in 0..64 {
                        self.cont_hist[p][pt][q][t] /= 2;
                        self.cont2_hist[p][pt][q][t] /= 2;
                        self.cont3_hist[p][pt][q][t] /= 2;
                        self.cont4_hist[p][pt][q][t] /= 2;
                        self.cont6_hist[p][pt][q][t] /= 2;
                    }
                }
            }
        }
        for slot in self.pawn_hist.iter_mut() {
            for row in slot.iter_mut() {
                for v in row.iter_mut() {
                    *v /= 2;
                }
            }
        }
    }

    fn reset(&mut self, limits: &Limits, pos: &Position) {
        self.nodes = 0;
        self.seldepth = 0;
        self.start = Instant::now();
        self.stopped = false;
        self.null_ply = 0;
        self.min_nmp_ply = 0;
        self.prev_score = 0;
        self.finished_depth = 0;
        self.best_move = Move::NULL;
        self.best_score = -INF;
        self.best_pv.clear();
        self.root_nodes.fill(0);
        self.ext_used = [0; MAX_PLY];
        self.cutoff_cnt = [0; MAX_PLY];
        self.net = eval::snapshot();
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.params.fill_lmr_table(&mut self.lmr_table);
        for i in 0..MAX_PLY {
            self.pv_len[i] = i;
        }
        self.decay_histories();
        self.move_stack = [(6, 0); MAX_PLY];
        self.quiet_hidx_stack = [usize::MAX; MAX_PLY];
        self.red_stack = [0; MAX_PLY];
        self.tt.new_generation();
        self.node_limit = limits.nodes;
        self.mate_limit = limits.mate;
        self.root_searchmoves = limits.searchmoves.clone();
        self.soft = None;
        self.hard = None;
        self.time_managed = false;
        self.pondering = limits.ponder;
        self.root_excluded_len = 0;
        if limits.infinite {
            return;
        }
        if let Some(mt) = limits.movetime {
            self.soft = Some(Duration::from_millis(mt));
            self.hard = Some(Duration::from_millis(mt));
            return;
        }
        let (time, inc) = match pos.stm {
            Color::White => (limits.wtime, limits.winc),
            Color::Black => (limits.btime, limits.binc),
        };
        if let Some(t) = time {
            self.time_managed = true;
            let t = (t.max(1)) as f64;
            let inc = inc.unwrap_or(0).max(0) as f64;
            let overhead = (self.move_overhead_ms as f64).min(t * 0.5);
            let avail = (t - overhead).max(1.0);
            // Derive ply from fullmove/side-to-move, NOT history.len().
            let ply = (pos.fullmove.saturating_sub(1) as i32) * 2
                + if pos.stm == Color::Black { 1 } else { 0 };
            let (mut soft, mut hard);
            if self.params.tm_v2 != 0 {
                // SF-style pacing: optimum ~ avail/50 capped at 8% of the
                // clock (plus 80% of increment); maximum ~3x optimum capped
                // at 30%. The old scheme allowed soft ~6.8s on a 300s clock
                // with bonuses stacking to 2x, overspending early massively.
                let mtg = limits.movestogo.unwrap_or(0) as f64;
                let remaining = if mtg > 0.0 { mtg } else { 50.0 - (ply as f64) * 0.4 }.clamp(6.0, 50.0);
                soft = (avail / remaining + inc * 0.8).min(avail * 0.08).max(1.0);
                hard = (soft * 3.0).min(avail * 0.30).max(soft);
                if inc == 0.0 && avail < 1500.0 {
                    let panic = (avail * 0.04).max(1.0);
                    soft = soft.min(panic);
                    hard = hard.min((panic * 2.0).max(1.0));
                }
            } else {
                let (est_moves, soft_cap_frac, hard_cap_frac, hard_mult) = if let Some(mtg) = limits.movestogo {
                    ((mtg.max(1) as f64) + 1.0, 0.15, 0.35, 3.0)
                } else if inc == 0.0 {
                    let em = (55.0 - (ply as f64) * 0.35).clamp(28.0, 55.0);
                    (em, 0.08, 0.20, 2.5)
                } else {
                    let em = (44.0 - (ply as f64) * 0.35).clamp(20.0, 44.0);
                    (em, 0.12, 0.30, 3.0)
                };
                let base = (avail / est_moves + inc * 0.80).max(1.0);
                soft = base.min((avail * soft_cap_frac).max(1.0));
                let hard_cap = (avail * hard_cap_frac).min(avail).max(soft);
                hard = (soft * hard_mult).min(hard_cap).max(soft);
                if inc == 0.0 && avail < 1500.0 {
                    let panic = (avail * 0.04).max(1.0);
                    soft = soft.min(panic);
                    hard = hard.min((panic * 2.0).max(1.0));
                }
            }
            self.soft = Some(Duration::from_millis(soft as u64));
            self.hard = Some(Duration::from_millis(hard as u64));
        }
    }

    #[inline]
    fn poll_ponder(&mut self) {
        if self.pondering && !PONDERING.load(Ordering::Acquire) {
            self.pondering = false;
            self.start = Instant::now();
        }
    }

    #[inline]
    fn check_limits(&mut self) {
        if self.stopped {
            return;
        }
        self.poll_ponder();
        if let Some(ref shared) = self.shared_nodes {
            let delta = self.nodes - self.last_reported_nodes;
            if delta > 0 {
                shared.fetch_add(delta, Ordering::Relaxed);
                self.last_reported_nodes = self.nodes;
            }
        }
        if STOP_REQUESTED.load(Ordering::Relaxed) {
            self.stopped = true;
            return;
        }
        if let Some(ref smp) = self.smp_stop {
            if smp.load(Ordering::Relaxed) {
                self.stopped = true;
                return;
            }
        }
        if self.is_helper || self.pondering {
            return;
        }
        if let Some(h) = self.hard {
            if self.start.elapsed() >= h {
                self.stopped = true;
                return;
            }
        }
        if let Some(n) = self.node_limit {
            let total = self
                .shared_nodes
                .as_ref()
                .map_or(self.nodes, |s| s.load(Ordering::Relaxed));
            if total >= n {
                self.stopped = true;
            }
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    // ---------------------------------------------------------------- ordering

    #[inline]
    fn score_capture(&self, pos: &Position, m: Move) -> (i32, bool) {
        let from = m.from();
        let to = m.to();
        let see_ok = pos.see_ge(m, 0);
        if m.is_promo() {
            let base = if see_ok { 8_000_000 } else { 1_000_000 };
            return (base + eval::MG_VALUE[m.promo_pt()], see_ok);
        }
        let victim = if m.is_ep() {
            PAWN
        } else {
            piece_type(pos.board[to as usize])
        };
        let attacker = piece_type(pos.board[from as usize]);
        let mvv_lva = 100 * eval::MG_VALUE[victim] - eval::MG_VALUE[attacker];
        let ch = self.capture_history(pos, m) / 16;
        let sc = if see_ok {
            7_000_000 + mvv_lva + ch
        } else {
            50_000 + mvv_lva + ch
        };
        (sc, see_ok)
    }

    #[inline]
    fn score_move(&self, pos: &Position, m: Move, tt_move: Move, ply: usize) -> i32 {
        if m == tt_move {
            return 10_000_000;
        }
        if m.is_promo() || m.is_ep() || pos.board[m.to() as usize] != EMPTY {
            return self.score_capture(pos, m).0;
        }
        if self.killers[ply][0] == m {
            return 6_000_000;
        }
        if self.killers[ply][1] == m {
            return 5_900_000;
        }
        1_000_000 + self.quiet_history_raw(pos, ply, m, 0)
    }

    /// Combined quiet-move history (raw, centered around 0): threat-indexed
    /// butterfly + multi-ply continuation (plies 1/2/3/4/6, Stockfish weights
    /// 511/345/151/257/203) + pawn history.
    #[inline]
    fn quiet_history_raw(&self, pos: &Position, ply: usize, m: Move, all_threats: Bitboard) -> i32 {
        let from = m.from() as usize;
        let to = m.to() as usize;
        let c = pos.stm.idx();
        let pc = pos.board[from];
        let pt_piece = if pc == EMPTY { 6 } else { piece_type(pc) };
        let mut h = self.history[hist_idx(c, from, to, all_threats)] as i32;
        if pt_piece < 6 {
            h += (self.pawn_hist[(pos.pawn_key as usize) & 511][pt_piece][to] as i32) / 2;
            if ply >= 1 {
                let (pp, pt) = self.move_stack[ply - 1];
                if pp < 6 {
                    h += self.cont_hist[pp][pt][pt_piece][to] as i32;
                }
            }
            if ply >= 2 {
                let (pp, pt) = self.move_stack[ply - 2];
                if pp < 6 {
                    h += (self.cont2_hist[pp][pt][pt_piece][to] as i32) * 345 / 511;
                }
            }
            if ply >= 3 {
                let (pp, pt) = self.move_stack[ply - 3];
                if pp < 6 {
                    h += (self.cont3_hist[pp][pt][pt_piece][to] as i32) * 151 / 511;
                }
            }
            if ply >= 4 {
                let (pp, pt) = self.move_stack[ply - 4];
                if pp < 6 {
                    h += (self.cont4_hist[pp][pt][pt_piece][to] as i32) * 257 / 511;
                }
            }
            if ply >= 6 {
                let (pp, pt) = self.move_stack[ply - 6];
                if pp < 6 {
                    h += (self.cont6_hist[pp][pt][pt_piece][to] as i32) * 203 / 511;
                }
            }
        }
        h
    }

    /// Capture history key for ordering captures beyond MVV-LVA.
    #[inline]
    fn capture_history(&self, pos: &Position, m: Move) -> i32 {
        let from = m.from() as usize;
        let to = m.to() as usize;
        let c = pos.stm.idx();
        let attacker_pc = pos.board[from];
        let victim_pc = if m.is_ep() {
            piece_index(pos.stm.flip(), PAWN)
        } else {
            pos.board[to]
        };
        if attacker_pc == EMPTY || victim_pc == EMPTY {
            return 0;
        }
        let att = piece_type(attacker_pc);
        let vic = piece_type(victim_pc);
        self.cap_hist[c][att][to][vic] as i32
    }

    fn update_quiet_stats(
        &mut self,
        pos: &Position,
        best_move: Move,
        quiets_tried: &[Move],
        ply: usize,
        depth: i32,
        all_threats: Bitboard,
    ) {
        if self.killers[ply][0] != best_move {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = best_move;
        }
        let c = pos.stm.idx();
        if self.params.countermove != 0 && ply >= 1 {
            let (pp, pt) = self.move_stack[ply - 1];
            if pp < 6 {
                self.countermoves[c][pp][pt] = best_move;
            }
        }
        let (bonus, malus) = if self.params.hist_v2 != 0 {
            (
                (160 * depth - 80).clamp(32, 2048),
                (140 * depth - 70).clamp(32, 1600),
            )
        } else {
            let b = (depth * depth * 16).clamp(16, 2048);
            (b, b)
        };
        let bidx = hist_idx(c, best_move.from() as usize, best_move.to() as usize, all_threats);
        update_history_entry(&mut self.history[bidx], bonus);
        // Continuation histories: reward this move following earlier moves
        // (plies 1/2/3/4/6), plus pawn history for the best move.
        let bp = pos.board[best_move.from() as usize];
        if bp != EMPTY {
            let bpt = piece_type(bp);
            let bto = best_move.to() as usize;
            if ply >= 1 {
                let (pp, pt) = self.move_stack[ply - 1];
                if pp < 6 {
                    update_history_entry(&mut self.cont_hist[pp][pt][bpt][bto], bonus);
                }
            }
            if ply >= 2 {
                let (pp, pt) = self.move_stack[ply - 2];
                if pp < 6 {
                    update_history_entry(&mut self.cont2_hist[pp][pt][bpt][bto], bonus * 345 / 511);
                }
            }
            if ply >= 3 {
                let (pp, pt) = self.move_stack[ply - 3];
                if pp < 6 {
                    update_history_entry(&mut self.cont3_hist[pp][pt][bpt][bto], bonus * 151 / 511);
                }
            }
            if ply >= 4 {
                let (pp, pt) = self.move_stack[ply - 4];
                if pp < 6 {
                    update_history_entry(&mut self.cont4_hist[pp][pt][bpt][bto], bonus * 257 / 511);
                }
            }
            if ply >= 6 {
                let (pp, pt) = self.move_stack[ply - 6];
                if pp < 6 {
                    update_history_entry(&mut self.cont6_hist[pp][pt][bpt][bto], bonus * 203 / 511);
                }
            }
            let pi = (pos.pawn_key as usize) & 511;
            update_history_entry(&mut self.pawn_hist[pi][bpt][bto], bonus);
        }
        for &qm in quiets_tried {
            if qm != best_move {
                let qidx = hist_idx(c, qm.from() as usize, qm.to() as usize, all_threats);
                update_history_entry(&mut self.history[qidx], -malus);
                let qp = pos.board[qm.from() as usize];
                if qp != EMPTY {
                    let qpt = piece_type(qp);
                    let qto = qm.to() as usize;
                    if ply > 0 {
                        let (pp, pt) = self.move_stack[ply - 1];
                        if pp < 6 {
                            update_history_entry(&mut self.cont_hist[pp][pt][qpt][qto], -malus);
                        }
                        if ply >= 2 {
                            let (pp, pt) = self.move_stack[ply - 2];
                            if pp < 6 {
                                update_history_entry(&mut self.cont2_hist[pp][pt][qpt][qto], -malus * 345 / 511);
                            }
                        }
                        if ply >= 3 {
                            let (pp, pt) = self.move_stack[ply - 3];
                            if pp < 6 {
                                update_history_entry(&mut self.cont3_hist[pp][pt][qpt][qto], -malus * 151 / 511);
                            }
                        }
                        if ply >= 4 {
                            let (pp, pt) = self.move_stack[ply - 4];
                            if pp < 6 {
                                update_history_entry(&mut self.cont4_hist[pp][pt][qpt][qto], -malus * 257 / 511);
                            }
                        }
                        if ply >= 6 {
                            let (pp, pt) = self.move_stack[ply - 6];
                            if pp < 6 {
                                update_history_entry(&mut self.cont6_hist[pp][pt][qpt][qto], -malus * 203 / 511);
                            }
                        }
                    }
                    if ply > 0 || self.params.hist_v2 != 0 {
                        let pi = (pos.pawn_key as usize) & 511;
                        update_history_entry(&mut self.pawn_hist[pi][qpt][qto], -malus);
                    }
                }
            }
        }
    }

    /// Update capture history on a beta cutoff by a capture.
    fn update_capture_stats(
        &mut self,
        pos: &Position,
        best_move: Move,
        depth: i32,
        tried: &[Move],
    ) {
        let bonus = (depth * depth * 16).clamp(16, 2048);
        self.update_one_capture(pos, best_move, bonus);
        if self.params.cap_malus != 0 {
            for &cm in tried {
                if cm != best_move {
                    self.update_one_capture(pos, cm, -bonus / 2);
                }
            }
        }
    }

    fn penalize_captures(&mut self, pos: &Position, tried: &[Move], depth: i32) {
        let bonus = (depth * depth * 16).clamp(16, 2048);
        for &cm in tried {
            self.update_one_capture(pos, cm, -bonus / 2);
        }
    }

    fn update_one_capture(&mut self, pos: &Position, m: Move, delta: i32) {
        let from = m.from() as usize;
        let to = m.to() as usize;
        let c = pos.stm.idx();
        let attacker_pc = pos.board[from];
        let victim_pc = if m.is_ep() {
            piece_index(pos.stm.flip(), PAWN)
        } else {
            pos.board[to]
        };
        if attacker_pc == EMPTY || victim_pc == EMPTY {
            return;
        }
        let att = piece_type(attacker_pc);
        let vic = piece_type(victim_pc);
        update_history_entry(&mut self.cap_hist[c][att][to][vic], delta);
    }

    #[inline]
    fn adjust_eval_qsearch(&self, pos: &Position, raw: i32) -> i32 {
        let c = pos.stm.idx();
        let pc = self.pawn_corr[c][(pos.pawn_key as usize) & CORR_MASK] as i32;
        let ncw = self.nonpawn_corr[c][0][(pos.nonpawn_key[0] as usize) & CORR_MASK] as i32;
        let ncb = self.nonpawn_corr[c][1][(pos.nonpawn_key[1] as usize) & CORR_MASK] as i32;
        let corr = (pc * 100 + (ncw + ncb) * 75) / (256 * 100);
        (raw + corr * self.params.corr_scale / 100).clamp(-MATE_IN_MAX + 1, MATE_IN_MAX - 1)
    }

    #[inline]
    fn adjust_eval(&self, pos: &Position, ply: usize, raw: i32) -> i32 {
        let c = pos.stm.idx();
        let pc = self.pawn_corr[c][(pos.pawn_key as usize) & CORR_MASK] as i32;
        let ncw = self.nonpawn_corr[c][0][(pos.nonpawn_key[0] as usize) & CORR_MASK] as i32;
        let ncb = self.nonpawn_corr[c][1][(pos.nonpawn_key[1] as usize) & CORR_MASK] as i32;
        let cc1 = if ply >= 1 {
            let (pp, pt) = self.move_stack[ply - 1];
            if pp < 6 {
                self.cont_corr[c][pp][pt] as i32
            } else {
                0
            }
        } else {
            0
        };
        let cc2 = if ply >= 2 {
            let (pp, pt) = self.move_stack[ply - 2];
            if pp < 6 {
                self.cont2_corr[c][pp][pt] as i32
            } else {
                0
            }
        } else {
            0
        };
        let corr = (pc * 100 + (ncw + ncb) * 75 + cc1 * 50 + cc2 * 40) / (256 * 100);
        (raw + corr * self.params.corr_scale / 100).clamp(-MATE_IN_MAX + 1, MATE_IN_MAX - 1)
    }

    // ---------------------------------------------------------------- quiescence

    fn qsearch(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize, in_check: bool) -> i32 {
        self.nodes += 1;
        if self.nodes & 2047 == 0 {
            self.check_limits();
        }
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 2 {
            return eval::evaluate_with_finny(pos, self.net.as_ref(), Some(&mut self.finny), Some(&mut self.screlu_finny));
        }
        self.seldepth = self.seldepth.max(ply);

        // TT probe & cutoff check FIRST so qsearch TT hits skip NNUE completely.
        let key = pos.zobrist;
        let tt_entry = self.tt.probe(key);
        let tt_move = tt_entry.as_ref().map_or(Move::NULL, |e| e.get_move());
        if !in_check {
            if let Some(e) = tt_entry {
                let mut score = e.score as i32;
                if score >= MATE_IN_MAX {
                    score -= ply as i32;
                } else if score <= -MATE_IN_MAX {
                    score += ply as i32;
                }
                let cut = match e.bound {
                    BOUND_EXACT => true,
                    BOUND_LOWER => score >= beta,
                    BOUND_UPPER => score <= alpha,
                    _ => false,
                };
                if cut {
                    return score;
                }
            }
        }

        let (raw_eval, stand_pat) = if in_check {
            (EVAL_NONE as i32, -INF)
        } else {
            let pure_raw = if let Some(e) = tt_entry {
                if e.eval != EVAL_NONE {
                    e.eval as i32
                } else {
                    eval::evaluate_with_finny(
                        pos,
                        self.net.as_ref(),
                        Some(&mut self.finny),
                        Some(&mut self.screlu_finny),
                    )
                }
            } else {
                eval::evaluate_with_finny(
                    pos,
                    self.net.as_ref(),
                    Some(&mut self.finny),
                    Some(&mut self.screlu_finny),
                )
            };
            let mut damped = if pos.halfmove > 20 {
                pure_raw * (200 - pos.halfmove as i32) / 200
            } else {
                pure_raw
            };
            if self.params.endgame_scale != 0 {
                damped = damped * pos.endgame_scale_factor(damped) / 64;
            }
            (pure_raw, self.adjust_eval_qsearch(pos, damped))
        };

        if !in_check {
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        let mut best = stand_pat;
        let mut best_move = Move::NULL;
        let mut legal = 0;
        let orig_alpha = alpha;

        // Lazily compute `(pinned, dc_cands, check_sq)` only when a move
        // survives delta/SEE pruning so stand-pat & pruned leaves pay zero cost.
        let mut leg_ctx: Option<(Bitboard, Bitboard, [Bitboard; 6])> = None;

        // Try TT move before generating captures/evasions so TT cutoffs skip movegen.
        let mut tried_tt = Move::NULL;
        if tt_move != Move::NULL && pos.is_pseudo_legal(tt_move) {
            let is_tact = tt_move.is_ep()
                || tt_move.is_promo()
                || pos.board[tt_move.to() as usize] != EMPTY;
            if in_check || is_tact {
                let mut skip_tt = false;
                if !in_check && self.params.qs_queen != 0 && tt_move.is_promo() && tt_move.promo_pt() != QUEEN {
                    skip_tt = true;
                }
                if !skip_tt && !in_check && !tt_move.is_ep() && !tt_move.is_promo() {
                    let pc = pos.board[tt_move.to() as usize];
                    if pc != EMPTY && stand_pat + eval::MG_VALUE[piece_type(pc)] + self.params.qs_delta < alpha {
                        skip_tt = true;
                    }
                }
                if !skip_tt && !in_check && !pos.see_ge(tt_move, 0) {
                    skip_tt = true;
                }
                tried_tt = tt_move;
                if !skip_tt {
                    let (pinned, dc_cands, csq) = *leg_ctx.get_or_insert_with(|| {
                        let us_occ = pos.occ[pos.stm.idx()];
                        (
                            pos.blockers_for_king(pos.stm) & us_occ,
                            pos.blockers_for_king(pos.stm.flip()) & us_occ,
                            pos.check_squares(),
                        )
                    });
                    if pos.is_legal_fast(tt_move, pinned, in_check) {
                        let child_ic = pos.gives_check_fast(tt_move, &csq, dc_cands);
                        pos.make_move(tt_move);
                        self.tt.prefetch(pos.zobrist);
                        legal += 1;
                        let score = -self.qsearch(pos, -beta, -alpha, ply + 1, child_ic);
                        pos.unmake_move(tt_move);
                        if self.stopped {
                            return 0;
                        }
                        if score > best {
                            best = score;
                            best_move = tt_move;
                            if score > alpha {
                                alpha = score;
                                if score >= beta {
                                    let stored = if best >= MATE_IN_MAX {
                                        best + ply as i32
                                    } else if best <= -MATE_IN_MAX {
                                        best - ply as i32
                                    } else {
                                        best
                                    };
                                    self.tt.store_qsearch(key, best_move, stored, raw_eval, BOUND_LOWER);
                                    return best;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut ml = MoveList::new();
        if in_check {
            pos.generate_evasions(&mut ml);
        } else {
            pos.generate_captures(&mut ml);
        }

        // SAFETY: An uninitialized `[MaybeUninit<i32>; 256]` is valid.
        let mut scores: [std::mem::MaybeUninit<i32>; 256] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let qs_ev_v2 = self.params.qs_evasion_v2;
        let qs_threats = if qs_ev_v2 != 0 && in_check {
            pos.opponent_threats().2
        } else {
            0
        };
        for i in 0..ml.len {
            let m = ml.get(i);
            let sc = if m == tt_move && tt_move != Move::NULL {
                10_000_000
            } else if m.is_ep() {
                7_000_000 + 100 * eval::MG_VALUE[PAWN] - eval::MG_VALUE[PAWN]
                    + if qs_ev_v2 != 0 { self.capture_history(pos, m) / 16 } else { 0 }
            } else {
                let pc = pos.board[m.to() as usize];
                if pc == EMPTY {
                    if m.is_promo() {
                        8_000_000 + eval::MG_VALUE[m.promo_pt()]
                    } else if qs_ev_v2 != 0 && in_check {
                        1_000_000 + self.quiet_history_raw(pos, ply, m, qs_threats)
                    } else {
                        0
                    }
                } else {
                    let attacker = piece_type(pos.board[m.from() as usize]);
                    7_000_000 + 100 * eval::MG_VALUE[piece_type(pc)] - eval::MG_VALUE[attacker]
                        + if qs_ev_v2 != 0 { self.capture_history(pos, m) / 16 } else { 0 }
                }
            };
            scores[i].write(sc);
        }

        for i in 0..ml.len {
            let mut bi = i;
            // SAFETY: indices `0..ml.len` were initialized in the scoring loop.
            let mut bs = unsafe { scores.get_unchecked(i).assume_init() };
            for j in i + 1..ml.len {
                let sj = unsafe { scores.get_unchecked(j).assume_init() };
                if sj > bs {
                    bs = sj;
                    bi = j;
                }
            }
            ml.swap(i, bi);
            unsafe {
                let sp = scores.as_mut_ptr();
                std::ptr::swap(sp.add(i), sp.add(bi));
            }
            let m = ml.get(i);
            if m == tried_tt && tried_tt != Move::NULL {
                continue;
            }

            // Delta pruning first (cheap): if standing pat plus the victim value
            // (plus a margin) cannot reach alpha, skip expensive SEE+search.
            let is_tactical = bs >= 7_000_000;
            if !in_check && !is_tactical {
                continue;
            }
            if !in_check && self.params.qs_queen != 0 && m.is_promo() && m.promo_pt() != QUEEN {
                continue;
            }
            if !in_check && !m.is_ep() && !m.is_promo() {
                let pc = pos.board[m.to() as usize];
                if pc != EMPTY {
                    let victim = eval::MG_VALUE[piece_type(pc)];
                    if stand_pat + victim + self.params.qs_delta < alpha {
                        continue;
                    }
                }
            }
            // Any capture with a negative SEE is skipped; quiet moves only
            // matter when we are in check.
            if !in_check && !pos.see_ge(m, 0) {
                continue;
            }
            if qs_ev_v2 >= 2 && in_check && !is_tactical && legal >= 3 && best > -MATE_IN_MAX && !pos.see_ge(m, -150) {
                let (_, dc_cands, csq) = *leg_ctx.get_or_insert_with(|| {
                    let us_occ = pos.occ[pos.stm.idx()];
                    (
                        pos.blockers_for_king(pos.stm) & us_occ,
                        pos.blockers_for_king(pos.stm.flip()) & us_occ,
                        pos.check_squares(),
                    )
                });
                if !pos.gives_check_fast(m, &csq, dc_cands) {
                    continue;
                }
            }

            let (pinned, dc_cands, csq) = *leg_ctx.get_or_insert_with(|| {
                let us_occ = pos.occ[pos.stm.idx()];
                (
                    pos.blockers_for_king(pos.stm) & us_occ,
                    pos.blockers_for_king(pos.stm.flip()) & us_occ,
                    pos.check_squares(),
                )
            });
            if !pos.is_legal_fast(m, pinned, in_check) {
                continue;
            }
            let child_ic = pos.gives_check_fast(m, &csq, dc_cands);
            pos.make_move(m);
            self.tt.prefetch(pos.zobrist);
            legal += 1;

            let score = -self.qsearch(pos, -beta, -alpha, ply + 1, child_ic);
            pos.unmake_move(m);
            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                best_move = m;
                if score > alpha {
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }

        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }
        // Store as a depth-0 entry so other move orders hit it.  Only store
        // when we actually searched something (not a pure stand-pat cutoff
        // handled above) to avoid polluting the table with static evals.
        if !self.stopped && (legal > 0 || in_check) {
            let bound = if best >= beta {
                BOUND_LOWER
            } else if best > orig_alpha {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            let stored = if best >= MATE_IN_MAX {
                best + ply as i32
            } else if best <= -MATE_IN_MAX {
                best - ply as i32
            } else {
                best
            };
            self.tt.store_qsearch(key, best_move, stored, raw_eval, bound);
        }
        best
    }

    #[inline(always)]
    fn search_child(
        &mut self,
        pos: &mut Position,
        alpha: i32,
        beta: i32,
        depth: i32,
        ply: usize,
        cut_node: bool,
        in_check: bool,
    ) -> i32 {
        if depth <= 0 {
            self.pv_len[ply] = ply;
            self.qsearch(pos, alpha, beta, ply, in_check)
        } else {
            self.negamax(pos, alpha, beta, depth, ply, Move::NULL, cut_node, in_check)
        }
    }

    /// Outlined ProbCut helper so `pc_ml` + `caps` (1 KB) never inflate `negamax`'s stack frame.
    #[inline(never)]
    fn try_probcut(
        &mut self,
        pos: &mut Position,
        beta: i32,
        depth: i32,
        ply: usize,
        excluded: Move,
        cut_node: bool,
        tt_move: Move,
        tt_pv: bool,
        tt_entry: Option<crate::tt::Entry>,
        key: u64,
        static_eval: i32,
        tt_store_eval: i32,
        improving: bool,
    ) -> Option<i32> {
        let p = self.params;
        if p.probcut_sf == 2 {
            let prob_beta = beta + p.probcut_margin - 50 * (improving as i32);
            let tt_blocks = tt_entry.map_or(false, |e| {
                let mut tts = e.score as i32;
                if tts >= MATE_IN_MAX {
                    tts -= ply as i32;
                } else if tts <= -MATE_IN_MAX {
                    tts += ply as i32;
                }
                e.depth as i32 >= depth - 3 && tts < prob_beta
            });
            if !tt_blocks {
                let see_thresh = (prob_beta - static_eval).max(1);
                let mut pc_ml = MoveList::new();
                pos.generate_captures(&mut pc_ml);
                let mut caps: [(i32, Move); 64] = [(i32::MIN, Move::NULL); 64];
                let mut caps_n = 0usize;
                for i in 0..pc_ml.len {
                    let cm = pc_ml.get(i);
                    if cm == excluded || !pos.see_ge(cm, see_thresh) {
                        continue;
                    }
                    if caps_n < 64 {
                        caps[caps_n] = (self.score_capture(pos, cm).0, cm);
                        caps_n += 1;
                    }
                }
                caps[..caps_n].sort_by(|a, b| b.0.cmp(&a.0));
                for k in 0..caps_n {
                    let cm = caps[k].1;
                    let piece_before = piece_type(pos.board[cm.from() as usize]);
                    pos.make_move(cm);
                    self.tt.prefetch(pos.zobrist);
                    self.move_stack[ply] = (piece_before, cm.to() as usize);
                    let legal_pc = !pos.in_check(pos.stm.flip());
                    let mut v = -INF;
                    if legal_pc {
                        let child_ic = pos.in_check(pos.stm);
                        v = -self.qsearch(pos, -prob_beta, -prob_beta + 1, ply + 1, child_ic);
                        if v >= prob_beta && !self.stopped {
                            v = -self.search_child(
                                pos,
                                -prob_beta,
                                -prob_beta + 1,
                                depth - 4,
                                ply + 1,
                                !cut_node,
                                child_ic,
                            );
                        }
                    }
                    pos.unmake_move(cm);
                    if self.stopped {
                        return Some(0);
                    }
                    if v >= prob_beta {
                        if excluded == Move::NULL {
                            self.tt.store(
                                key,
                                cm,
                                v,
                                tt_store_eval,
                                depth - 3,
                                BOUND_LOWER,
                                tt_pv,
                            );
                        }
                        return Some(v);
                    }
                }
            }
        } else if p.probcut_sf == 1 {
            let prob_beta = beta + p.probcut_margin;
            if static_eval < prob_beta {
                let mut pc_ml = MoveList::new();
                pos.generate_captures(&mut pc_ml);
                let mut caps: [(i32, Move); 64] = [(i32::MIN, Move::NULL); 64];
                let mut caps_n = 0usize;
                for i in 0..pc_ml.len {
                    let cm = pc_ml.get(i);
                    if cm == excluded || !pos.see_ge(cm, 0) {
                        continue;
                    }
                    if caps_n < 64 {
                        caps[caps_n] = (self.score_move(pos, cm, tt_move, ply), cm);
                        caps_n += 1;
                    }
                }
                caps[..caps_n].sort_by(|a, b| b.0.cmp(&a.0));
                for k in 0..caps_n {
                    let cm = caps[k].1;
                    let piece_before = piece_type(pos.board[cm.from() as usize]);
                    pos.make_move(cm);
                    self.tt.prefetch(pos.zobrist);
                    self.move_stack[ply] = (piece_before, cm.to() as usize);
                    let legal_pc = !pos.in_check(pos.stm.flip());
                    let v = if legal_pc {
                        let child_ic = pos.in_check(pos.stm);
                        -self.search_child(
                            pos,
                            -prob_beta,
                            -prob_beta + 1,
                            depth - 4,
                            ply + 1,
                            !cut_node,
                            child_ic,
                        )
                    } else {
                        -INF
                    };
                    pos.unmake_move(cm);
                    if self.stopped {
                        return Some(0);
                    }
                    if v >= prob_beta {
                        return Some(prob_beta);
                    }
                }
            }
        } else if static_eval - p.probcut_margin >= beta {
            let prob_beta = beta + p.probcut_margin;
            let mut pc_ml = MoveList::new();
            pos.generate_captures(&mut pc_ml);
            let mut best_cap = Move::NULL;
            let mut best_cap_score = i32::MIN;
            for i in 0..pc_ml.len {
                let cm = pc_ml.get(i);
                if cm == excluded || !pos.see_ge(cm, 0) {
                    continue;
                }
                let sc = self.score_move(pos, cm, tt_move, ply);
                if sc > best_cap_score {
                    best_cap_score = sc;
                    best_cap = cm;
                }
            }
            if best_cap != Move::NULL {
                let piece_before = piece_type(pos.board[best_cap.from() as usize]);
                pos.make_move(best_cap);
                self.tt.prefetch(pos.zobrist);
                self.move_stack[ply] = (piece_before, best_cap.to() as usize);
                let legal_pc = !pos.in_check(pos.stm.flip());
                let v = if legal_pc {
                    let child_ic = pos.in_check(pos.stm);
                    -self.search_child(
                        pos,
                        -prob_beta,
                        -prob_beta + 1,
                        depth - 2,
                        ply + 1,
                        !cut_node,
                        child_ic,
                    )
                } else {
                    -INF
                };
                pos.unmake_move(best_cap);
                if self.stopped {
                    return Some(0);
                }
                if v >= prob_beta {
                    return Some(prob_beta);
                }
            }
        }
        None
    }

    // ---------------------------------------------------------------- main search

    fn negamax(
        &mut self,
        pos: &mut Position,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        excluded: Move,
        cut_node: bool,
        in_check: bool,
    ) -> i32 {
        self.pv_len[ply] = ply;

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply, in_check);
        }

        self.nodes += 1;
        if self.nodes & 2047 == 0 {
            self.check_limits();
        }
        if self.stopped {
            return 0;
        }
        if ply >= MAX_PLY - 2 {
            return eval::evaluate_with_finny(pos, self.net.as_ref(), Some(&mut self.finny), Some(&mut self.screlu_finny));
        }

        let root = ply == 0;
        if !root {
            if pos.is_repetition(ply - self.null_ply, ply) || pos.is_insufficient_material() {
                return 0;
            }
            if pos.halfmove >= 100 {
                // Fifty-move draw — unless the side to move is already mated,
                // in which case the mating move wins over the draw rule.
                if in_check {
                    let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
                    let mut ml = MoveList::new();
                    pos.generate_evasions(&mut ml);
                    let mut has_legal = false;
                    for i in 0..ml.len {
                        if pos.is_legal_fast(ml.get(i), pinned, true) {
                            has_legal = true;
                            break;
                        }
                    }
                    if !has_legal {
                        return -MATE + ply as i32;
                    }
                }
                return 0;
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let pv_node = beta - alpha > 1;
        // Policy prior only at nodes deep enough for ordering to matter, and
        // only when enabled. It is off by default: measured neutral in play and
        // slightly negative in ACPL against Stockfish (see HANDOFF). With
        // `pol_scale=0` the per-node context is not built at all, so the
        // default build is bit-identical to the plain search.
        let policy_on = depth >= 6 && self.params.pol_scale != 0;
        if in_check
            && ((self.params.check_ext == 1 && (pv_node || depth < 4))
                || (self.params.check_ext == 2 && pv_node))
        {
            depth += 1;
        }
        self.seldepth = self.seldepth.max(ply);

        let key = pos.zobrist;
        let tt_entry = self.tt.probe(key);
        let tt_move = tt_entry.as_ref().map_or(Move::NULL, |e| e.get_move());
        let tt_pv = pv_node || tt_entry.as_ref().map_or(false, |e| e.tt_pv);

        if !pv_node && excluded == Move::NULL {
            if let Some(e) = tt_entry {
                if e.depth as i32 >= depth {
                    let mut score = e.score as i32;
                    if score >= MATE_IN_MAX {
                        score -= ply as i32;
                    } else if score <= -MATE_IN_MAX {
                        score += ply as i32;
                    }
                    let cut = match e.bound {
                        BOUND_EXACT => true,
                        BOUND_LOWER => score >= beta,
                        BOUND_UPPER => score <= alpha,
                        _ => false,
                    };
                    if cut {
                        if score >= beta
                            && tt_move != Move::NULL
                            && !tt_move.is_ep()
                            && !tt_move.is_promo()
                            && pos.board[tt_move.to() as usize] == EMPTY
                            && pos.board[tt_move.from() as usize] != EMPTY
                        {
                            let all_threats = pos.opponent_threats().2;
                            self.update_quiet_stats(pos, tt_move, &[], ply, depth, all_threats);
                        }
                        return score;
                    }
                }
            }
        }

        // Correction history: side-to-move pawn / split W+B non-pawn / 1+2-ply
        // continuation bias, plus 50-move draw dampening when halfmove > 20.
        // Note: materialize NNUE at internal non-check nodes even on TT hits so
        // `nnue_stack[ply]` stays warm for all child moves (1-ply 2-row delta
        // instead of forcing 15+ children to replay multi-ply chains).
        let (tt_store_eval, raw_eval, corrected_eval) = if in_check {
            (EVAL_NONE as i32, EVAL_NONE as i32, INF)
        } else {
            let pure_raw = eval::evaluate_with_finny(
                pos,
                self.net.as_ref(),
                Some(&mut self.finny),
                Some(&mut self.screlu_finny),
            );
            let mut damped = if pos.halfmove > 20 {
                pure_raw * (200 - pos.halfmove as i32) / 200
            } else {
                pure_raw
            };
            if self.params.endgame_scale != 0 {
                damped = damped * pos.endgame_scale_factor(damped) / 64;
            }
            (pure_raw, damped, self.adjust_eval(pos, ply, damped))
        };
        let corr_delta = if !in_check && self.params.corr_complexity != 0 {
            (corrected_eval - raw_eval).abs()
        } else {
            -1
        };
        let mut static_eval = corrected_eval;
        if !in_check && self.params.tt_eval != 0 {
            if let Some(e) = tt_entry {
                let mut tts = e.score as i32;
                if tts >= MATE_IN_MAX {
                    tts -= ply as i32;
                } else if tts <= -MATE_IN_MAX {
                    tts += ply as i32;
                }
                if e.bound == BOUND_EXACT
                    || (e.bound == BOUND_LOWER && tts > static_eval)
                    || (e.bound == BOUND_UPPER && tts < static_eval)
                {
                    static_eval = tts;
                }
            }
        }
        self.eval_stack[ply] = static_eval;
        // Stockfish 17 hindsight depth adjustment from parent's LMR reduction.
        if self.params.hindsight_lmr != 0
            && !root
            && !pv_node
            && !in_check
            && ply >= 1
            && self.eval_stack[ply - 1] != INF
        {
            let eval_sum = static_eval + self.eval_stack[ply - 1];
            let prev_r = self.red_stack[ply];
            if prev_r >= 4 && eval_sum < -80 {
                depth += 1;
            } else if prev_r >= 2 && depth >= 2 && eval_sum > 150 {
                depth -= 1;
            }
        }
        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] != INF {
            static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] != INF {
            static_eval > self.eval_stack[ply - 4]
        } else {
            true
        };
        let opp_worsening = self.params.opp_worsening != 0
            && !in_check
            && ply >= 1
            && self.eval_stack[ply - 1] != INF
            && static_eval + self.eval_stack[ply - 1] > 0;

        // Internal iterative reduction: with no TT move to guide ordering, search
        // one ply shallower; the next iteration will have a hash move and reach
        // full depth. Never shorten a checking line (mate safety) or a leaf.
        if !root && (pv_node || (self.params.iir_cut != 0 && cut_node)) && !in_check && depth >= 4 && tt_move == Move::NULL {
            depth -= 1;
        }

        // Singular extension + multi-cut + negative extension (PV & non-PV,
        // depth >= 7, Stockfish-style).
        let mut extension = 0;
        if !root
            && excluded == Move::NULL
            && !in_check
            && depth >= 7
            && tt_move != Move::NULL
            && beta.abs() < MATE_IN_MAX
        {
            if let Some(e) = tt_entry {
                if e.depth as i32 >= depth - 3
                    && ((self.params.singular_bound != 0 && e.bound != BOUND_UPPER)
                        || (self.params.singular_bound == 0 && e.bound & BOUND_LOWER != 0))
                {
                    let mut tt_score = e.score as i32;
                    if tt_score >= MATE_IN_MAX {
                        tt_score -= ply as i32;
                    } else if tt_score <= -MATE_IN_MAX {
                        tt_score += ply as i32;
                    }
                    if tt_score.abs() < MATE_IN_MAX {
                        let singular_beta = tt_score - depth;
                        let singular_depth = (depth - 1) / 2;
                        let value = self.negamax(
                            pos,
                            singular_beta - 1,
                            singular_beta,
                            singular_depth,
                            ply,
                            tt_move,
                            cut_node,
                            false,
                        );
                        if self.stopped {
                            return 0;
                        }
                        if value < singular_beta {
                            extension = if self.params.sing_cap != 0 && self.ext_used[ply] > 0 {
                                0
                            } else if value < singular_beta - 25 && self.ext_used[ply] < 6 {
                                2
                            } else {
                                1
                            };
                        } else if value >= beta && value.abs() < MATE_IN_MAX {
                            return value;
                        } else if tt_score >= beta {
                            extension = -1;
                        } else if cut_node {
                            extension = -1;
                        }
                    }
                }
            }
        }

        // Reverse futility pruning (static null move pruning)
        let p = self.params;
        if !pv_node && !in_check && depth <= 7 && beta.abs() < MATE_IN_MAX {
            let corr_rfp = if corr_delta < 0 {
                0
            } else if corr_delta > 60 {
                (corr_delta - 30) / 2
            } else if corr_delta < 12 {
                -12
            } else {
                0
            };
            let margin = p.rfp_mult * depth
                - p.rfp_improving * (improving as i32)
                - 20 * (opp_worsening as i32)
                + corr_rfp;
            if static_eval - margin >= beta {
                return if p.rfp_avg != 0 {
                    (static_eval + beta) / 2
                } else {
                    static_eval - margin
                };
            }
        }

        // Razoring
        if !pv_node && !in_check && depth <= 2 && alpha.abs() < MATE_IN_MAX {
            let margin = p.razor_mult * depth;
            if static_eval + margin < alpha {
                let q = self.qsearch(pos, alpha, alpha + 1, ply, false);
                if self.stopped {
                    return 0;
                }
                if q <= alpha {
                    return q;
                }
            }
        }

        // ProbCut: depth >= 5, non-PV, not in check (outlined to keep `negamax` stack tiny).
        if !pv_node && !in_check && depth >= 5 && beta.abs() < MATE_IN_MAX {
            if let Some(v) = self.try_probcut(
                pos,
                beta,
                depth,
                ply,
                excluded,
                cut_node,
                tt_move,
                tt_pv,
                tt_entry,
                key,
                static_eval,
                tt_store_eval,
                improving,
            ) {
                return v;
            }
        }

        // null move pruning
        let mut mate_threat = false;
        if !pv_node
            && !in_check
            && depth >= 3
            && beta.abs() < MATE_IN_MAX
            && excluded == Move::NULL
            && static_eval >= beta
            && pos.has_non_pawn_material(pos.stm)
            && (p.nmp_verify == 0 || ply >= self.min_nmp_ply)
        {
            let mut r = p.nmp_base / 10 + depth / p.nmp_div.max(1);
            if p.nmp_eval_div > 0 {
                r += ((static_eval - beta) / p.nmp_eval_div).clamp(0, 3);
            }
            let saved_null = self.null_ply;
            let saved_ctx = self.move_stack[ply];
            let saved_qhidx = self.quiet_hidx_stack[ply];
            self.move_stack[ply] = (6, 0);
            self.quiet_hidx_stack[ply] = usize::MAX;
            pos.make_null_move();
            self.tt.prefetch(pos.zobrist);
            self.null_ply = ply + 1;
            let score = -self.search_child(pos, -beta, -beta + 1, depth - 1 - r, ply + 1, !cut_node, false);
            self.null_ply = saved_null;
            pos.unmake_null_move();
            self.move_stack[ply] = saved_ctx;
            self.quiet_hidx_stack[ply] = saved_qhidx;
            if self.stopped {
                return 0;
            }
            if score >= beta {
                let mut ret = if score >= MATE_IN_MAX { beta } else { score };
                if p.nmp_verify != 0 && depth >= 12 && self.min_nmp_ply == 0 {
                    // Stockfish-style zugzwang verification at high depth.
                    let ver_d = (depth - 1 - r).max(1);
                    self.min_nmp_ply = ply + (ver_d as usize) * 3 / 4;
                    let v = self.negamax(pos, beta - 1, beta, ver_d, ply, Move::NULL, false, false);
                    self.min_nmp_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        ret = v.min(MATE_IN_MAX - 1);
                        return ret;
                    }
                } else {
                    return ret;
                }
            } else if p.mate_threat != 0 && score <= -MATE_IN_MAX {
                mate_threat = true;
            }
        }

        let tt_capture = tt_move != Move::NULL
            && (tt_move.is_ep() || pos.board[tt_move.to() as usize] != EMPTY);
        self.cutoff_cnt[ply + 1] = 0;
        let us_occ = pos.occ[pos.stm.idx()];
        let pinned = pos.blockers_for_king(pos.stm) & us_occ;
        let dc_cands = pos.blockers_for_king(pos.stm.flip()) & us_occ;
        let check_sq = pos.check_squares();
        let mut picker = MovePicker::new(tt_move, excluded, in_check);

        let mut best = -INF;
        let mut best_move = Move::NULL;
        let mut legal = 0;
        let orig_alpha = alpha;
        let mut quiets_tried = [Move::NULL; 64];
        let mut quiets_len = 0usize;
        let mut move_count = 0usize;
        let mut caps_tried = [Move::NULL; 64];
        let mut caps_len = 0usize;
        let p = self.params;

        loop {
            // Re-arm the flag on every pick: a child search (especially one
            // entering qsearch) can change `policy_active`, and that must not
            // leak into the parent's remaining quiet ordering.
            self.policy_active = policy_on;
            let Some(picked) = picker.next(self, pos, ply, &check_sq) else {
                break;
            };
            let m = picked.mv;
            if root
                && !self.root_searchmoves.is_empty()
                && !self.root_searchmoves.contains(&m)
            {
                continue;
            }
            if root
                && self.root_excluded_len > 0
                && self.root_excluded[..self.root_excluded_len].contains(&m)
            {
                continue;
            }
            let is_quiet = picked.is_quiet;

            // Must read quiet_history, capture_history, and threats BEFORE
            // make_move(m) flips stm and clears pos.board[m.from()].
            // Skip threats + quiet_history on `legal == 0` (TT move): neither
            // pruning nor LMR runs on move 1, and we only need `all_threats`
            // if it actually cuts off.
            let piece_before = piece_type(pos.board[m.from() as usize]);
            let (qh, threat_delta) = if is_quiet {
                if picked.has_quiet_stats {
                    (picked.qh, if legal >= 1 { picked.threat_delta } else { 0 })
                } else if legal >= 1 {
                    let thr = picker.get_threats(pos);
                    let qh = self.quiet_history_raw(pos, ply, m, thr.2);
                    let td = threat_bonus(piece_before, m.from(), m.to(), thr);
                    (qh, td)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let cap_h = if !is_quiet && legal >= 1 && p.cap_lmr_hist != 0 {
                self.capture_history(pos, m)
            } else {
                0
            };
            let new_depth = depth - 1 + if m == tt_move { extension } else { 0 };
            let next_mc = move_count + 1;
            let prune_depth = if self.params.lmr_prune != 0 && new_depth >= 1 {
                (new_depth - self.lmr_table[(new_depth as usize).min(63)][next_mc.min(63)] / 1024).max(0)
            } else {
                depth
            };

            // Prune-before-make: check cheapest pruning conditions first (LMP ->
            // futility -> history -> SEE), and only if one fires verify
            // `!pos.gives_check_fast(...)` via precomputed bitboards so pruned
            // moves skip `make_move`, `nnue::record_move`, and `unmake_move`.
            let bad_cap = picked.bad_cap;
            if !root && !pv_node && !in_check && !mate_threat && legal >= 1 && best > -MATE_IN_MAX {
                let mut prune_now = false;
                if is_quiet {
                    if depth <= 7 {
                        let lmp_limit = p.lmp_base / 100 + depth * depth / if improving { 1 } else { 2 };
                        if (if self.params.lmr_prune != 0 { next_mc } else { legal }) as i32 >= lmp_limit {
                            prune_now = true;
                            if p.skip_quiets_lmp != 0 {
                                picker.skip_quiets = true;
                            }
                        }
                    }
                    if !prune_now && prune_depth <= 6 {
                        let hist_adj = if p.hist_futility != 0 { qh / 32 } else { 0 };
                        let corr_fut = if corr_delta > 60 { (corr_delta - 30) / 2 } else { 0 };
                        if static_eval + p.futility_base + p.futility_mult * prune_depth + hist_adj + corr_fut <= alpha {
                            prune_now = true;
                        }
                    }
                    if !prune_now && prune_depth <= 4 && qh < -2048 * prune_depth {
                        prune_now = true;
                    }
                } else if !m.is_promo() && prune_depth <= 6 {
                    let victim_val = if m.is_ep() {
                        eval::MG_VALUE[PAWN]
                    } else {
                        let pc = pos.board[m.to() as usize];
                        if pc == EMPTY { 0 } else { eval::MG_VALUE[piece_type(pc)] }
                    };
                    if static_eval + 200 + 180 * prune_depth + victim_val <= alpha {
                        prune_now = true;
                    }
                }
                if !prune_now && prune_depth <= 6 {
                    let thresh = if is_quiet {
                        -20 * prune_depth * prune_depth
                    } else if p.lin_cap_see != 0 {
                        -180 * prune_depth.max(1) - cap_h / 16
                    } else {
                        -90 * prune_depth * prune_depth
                    };
                    if !pos.see_ge(m, thresh) {
                        prune_now = true;
                    }
                }
                if prune_now && !pos.gives_check_fast(m, &check_sq, dc_cands) {
                    move_count += 1;
                    continue;
                }
            }

            if !pos.is_legal_fast(m, pinned, in_check) {
                continue;
            }
            let gives_check = pos.gives_check_fast(m, &check_sq, dc_cands);
            let q_hidx = if self.params.fail_low_bonus != 0 && is_quiet {
                hist_idx(
                    pos.stm.idx(),
                    m.from() as usize,
                    m.to() as usize,
                    picker.get_threats(pos).2,
                )
            } else {
                usize::MAX
            };
            pos.make_move(m);
            self.tt.prefetch(pos.zobrist);
            self.move_stack[ply] = (piece_before, m.to() as usize);
            self.quiet_hidx_stack[ply] = q_hidx;
            move_count += 1;
            let saved_ext = self.ext_used[ply + 1];
            if m == tt_move && extension != 0 {
                self.ext_used[ply + 1] = self.ext_used[ply] + extension;
            }
            legal += 1;
            let root_nodes_before = if root { self.nodes } else { 0 };

            let mut score;
            if legal == 1 || (self.net.is_none() && ply == 0 && depth < 4) {
                // First move: full window. Later root moves use PVS+LMR at all
                // depths when NNUE is loaded (keep depths 1-3 full-window on
                // HCE fallback so quiet mate-in-2 sacrifices aren't RFP-pruned).
                self.red_stack[ply + 1] = 0;
                score = -self.search_child(pos, -beta, -alpha, new_depth, ply + 1, false, gives_check);
            } else {
                // Fractional LMR (1024ths of a ply).  Base table from
                // params, then context: PV nodes reduce less, non-PV and
                // non-improving reduce more, killers reduce less (quiets),
                // history adjusts.  Captures are reduced too (half rate),
                // checks never.  Negative r (extension) only via PV-node
                // adjustment on the TT move, capped at +1 ply.
                let mut r: i32 = 0;
                if new_depth >= self.params.lmr_min_depth && legal > 1 && !gives_check {
                    r = self.lmr_table[(new_depth as usize).min(63)][if self.params.lmr_prune != 0 { move_count } else { legal }.min(63)];
                    if is_quiet {
                        if !tt_pv {
                            r += 1024;
                        }
                        if !pv_node {
                            r += 512;
                        }
                        if !improving {
                            r += 1024;
                        }
                        if m == self.killers[ply][0] || m == self.killers[ply][1] {
                            r -= 1024;
                        }
                        if tt_capture {
                            r += 1024;
                        }
                        if threat_delta > 0 {
                            r -= 1024;
                        } else if threat_delta < 0 {
                            r += 512;
                        }
                        r -= qh / 4;
                    } else {
                        // Captures: losing (SEE < 0) captures take full LMR;
                        // good/equal captures take half rate.
                        if !bad_cap {
                            r /= 2;
                        }
                        if !tt_pv {
                            r += 512;
                        }
                        if self.params.cap_lmr_hist != 0 {
                            r -= cap_h / 16;
                        }
                    }
                    if cut_node {
                        r += self.params.cut_lmr;
                    }
                    if pv_node {
                        r -= 512;
                    }
                    if self.cutoff_cnt[ply + 1] > 3 {
                        r += 1024;
                    }
                    if corr_delta > 60 {
                        r -= 512;
                    }
                    if mate_threat {
                        r -= 1024;
                    }
                    r = r.clamp(0, (new_depth - self.params.lmr_floor).max(0) * 1024);
                }
                let reduced_depth = (new_depth - r / 1024).max(0);
                self.red_stack[ply + 1] = r / 1024;
                score = -self.search_child(
                    pos,
                    -alpha - 1,
                    -alpha,
                    reduced_depth,
                    ply + 1,
                    if r > 0 { true } else { !cut_node },
                    gives_check,
                );
                if score > alpha && r > 0 {
                    let do_deeper = score > best + 45 + 2 * new_depth;
                    let do_shallower = score < best + new_depth;
                    let re_depth = (new_depth + do_deeper as i32 - do_shallower as i32).max(1);
                    self.red_stack[ply + 1] = 0;
                    score = -self.search_child(pos, -alpha - 1, -alpha, re_depth, ply + 1, !cut_node, gives_check);
                    if self.params.hist_v2 != 0 && is_quiet && score <= alpha && !self.stopped && ply >= 1 {
                        let (pp, pt) = self.move_stack[ply - 1];
                        if pp < 6 {
                            let mal = (140 * re_depth - 70).clamp(32, 1600) / 2;
                            update_history_entry(&mut self.cont_hist[pp][pt][piece_before][m.to() as usize], -mal);
                        }
                    }
                }
                if score > alpha && score < beta {
                    self.red_stack[ply + 1] = 0;
                    score = -self.search_child(pos, -beta, -alpha, new_depth, ply + 1, false, gives_check);
                }
            }
            pos.unmake_move(m);
            self.ext_used[ply + 1] = saved_ext;
            if root {
                let idx = ((m.from() as usize) << 6) | (m.to() as usize);
                self.root_nodes[idx] += self.nodes.saturating_sub(root_nodes_before);
            }

            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                best_move = m;
                if ply == 0 {
                    self.root_partial_best = m;
                }
                if score > alpha {
                    alpha = score;
                    if pv_node {
                        self.pv[ply][ply] = m;
                        let end = self.pv_len[ply + 1].max(ply + 1);
                        for i in ply + 1..end {
                            self.pv[ply][i] = self.pv[ply + 1][i];
                        }
                        self.pv_len[ply] = end;
                    }
                    if score >= beta {
                        self.cutoff_cnt[ply] = self.cutoff_cnt[ply].saturating_add(1);
                        let hist_depth = depth + (score > beta + 80) as i32;
                        if is_quiet {
                            let all_threats = picker.get_threats(pos).2;
                            self.update_quiet_stats(
                                pos,
                                m,
                                &quiets_tried[..quiets_len],
                                ply,
                                hist_depth,
                                all_threats,
                            );
                            if self.params.cap_malus != 0 {
                                self.penalize_captures(pos, &caps_tried[..caps_len], hist_depth);
                            }
                        } else {
                            self.update_capture_stats(pos, m, hist_depth, &caps_tried[..caps_len]);
                        }
                        break;
                    }
                }
            }

            if is_quiet && quiets_len < quiets_tried.len() {
                quiets_tried[quiets_len] = m;
                quiets_len += 1;
            }
            if !is_quiet && self.params.cap_malus != 0 && caps_len < caps_tried.len() {
                caps_tried[caps_len] = m;
                caps_len += 1;
            }
        }

        if legal == 0 {
            if excluded != Move::NULL {
                // Only the excluded move was legal: the real node has a reply,
                // so report "no alternative" for the singular test.
                return -INF;
            }
            return if in_check {
                -MATE + ply as i32
            } else {
                0
            };
        }

        let bound = if best >= beta {
            BOUND_LOWER
        } else if best > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        let stored_score = if best >= MATE_IN_MAX {
            best + ply as i32
        } else if best <= -MATE_IN_MAX {
            best - ply as i32
        } else {
            best
        };
        if excluded == Move::NULL {
            self.tt.store(
                key,
                best_move,
                stored_score,
                tt_store_eval,
                depth,
                bound,
                tt_pv,
            );
        }

        // Stockfish 16/17 fail-low parent quiet bonus: if every reply here
        // failed low (`BOUND_UPPER`), the opponent's prior quiet move refuted us.
        if self.params.fail_low_bonus != 0
            && bound == BOUND_UPPER
            && excluded == Move::NULL
            && ply >= 1
        {
            let hidx = self.quiet_hidx_stack[ply - 1];
            if hidx != usize::MAX {
                let (pp, pt) = self.move_stack[ply - 1];
                if pp < 6 {
                    let bonus = (80 * depth).clamp(32, 1024);
                    update_history_entry(&mut self.history[hidx], bonus);
                    if ply >= 2 {
                        let (gp, gt) = self.move_stack[ply - 2];
                        if gp < 6 {
                            update_history_entry(&mut self.cont_hist[gp][gt][pp][pt], bonus);
                        }
                    }
                }
            }
        }

        // Learn correction: residual gravity update against `corrected_eval`
        // across all 5 orthogonal tables so they cooperate without overshooting.
        let quiet_best = best_move == Move::NULL
            || (!best_move.is_ep()
                && !best_move.is_promo()
                && pos.board[best_move.to() as usize] == EMPTY);
        let corr_bound_ok = bound == BOUND_EXACT
            || (bound == BOUND_LOWER && best > corrected_eval)
            || (bound == BOUND_UPPER && best < corrected_eval);
        if !in_check
            && excluded == Move::NULL
            && quiet_best
            && corr_bound_ok
            && best.abs() < MATE_IN_MAX
        {
            let diff = (best - corrected_eval).clamp(-256, 256);
            let w = (depth + 1).clamp(1, 16);
            let bonus = (diff * w).clamp(-2048, 2048);
            let c = pos.stm.idx();
            let pi = (pos.pawn_key as usize) & CORR_MASK;
            let nw = (pos.nonpawn_key[0] as usize) & CORR_MASK;
            let nb = (pos.nonpawn_key[1] as usize) & CORR_MASK;
            update_corr_entry(&mut self.pawn_corr[c][pi], bonus);
            update_corr_entry(&mut self.nonpawn_corr[c][0][nw], bonus);
            update_corr_entry(&mut self.nonpawn_corr[c][1][nb], bonus);
            if ply >= 1 {
                let (pp, pt) = self.move_stack[ply - 1];
                if pp < 6 {
                    update_corr_entry(&mut self.cont_corr[c][pp][pt], bonus);
                }
            }
            if ply >= 2 {
                let (pp, pt) = self.move_stack[ply - 2];
                if pp < 6 {
                    update_corr_entry(&mut self.cont2_corr[c][pp][pt], bonus);
                }
            }
        }

        best
    }

    fn aspiration(&mut self, pos: &mut Position, depth: i32) -> i32 {
        let mut delta = if self.params.asp_v2 != 0 {
            let ps = self.prev_score.clamp(-4000, 4000);
            self.params.asp_delta + (ps * ps) / 16384
        } else {
            self.params.asp_delta
        };
        let (mut alpha, mut beta) = if depth >= 4 {
            (self.prev_score - delta, self.prev_score + delta)
        } else {
            (-INF, INF)
        };

        let root_ic = pos.in_check(pos.stm);
        let mut failed_high_cnt = 0i32;
        loop {
            let search_d = if self.params.asp_v2 != 0 && depth >= 6 {
                (depth - failed_high_cnt).max(1)
            } else {
                depth
            };
            let score = self.negamax(pos, alpha, beta, search_d, 0, Move::NULL, false, root_ic);
            if self.stopped {
                return self.prev_score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INF);
                delta += delta / 3 + 5;
                failed_high_cnt = 0;
                if alpha <= -MATE_IN_MAX {
                    alpha = -INF;
                    beta = INF;
                }
            } else if score >= beta {
                beta = (score + delta).min(INF);
                delta += delta / 3 + 5;
                if self.params.asp_v2 != 0 && score.abs() < 1000 {
                    failed_high_cnt = (failed_high_cnt + 1).min(1);
                } else {
                    failed_high_cnt = 0;
                }
                if beta >= MATE_IN_MAX {
                    alpha = -INF;
                    beta = INF;
                }
            } else {
                self.prev_score = score;
                return score;
            }
        }
    }

    pub fn pv_line(&self) -> Vec<Move> {
        let end = self.pv_len[0];
        let mut v = Vec::new();
        for i in 0..end {
            let m = self.pv[0][i];
            if m == Move::NULL {
                break;
            }
            v.push(m);
        }
        v
    }

    /// Truncate a PV at the first move that is not legal in sequence.
    /// SMP helpers share the TT but search different depths, so a PV row
    /// copied from a sibling line can contain a stale continuation. The
    /// best root move remains valid; GUIs (lichess-bot/python-chess) reject
    /// the whole info line on an illegal PV move, losing score/wdl too.
    fn sanitize_pv(pos: &Position, pv: &[Move]) -> Vec<Move> {
        let mut board = pos.clone();
        let mut out = Vec::with_capacity(pv.len());
        for &m in pv {
            if !board.is_pseudo_legal(m) {
                break;
            }
            board.make_move(m);
            // After make_move the side to move flipped; if the mover's own
            // king is now attacked, the move was pseudo-legal only.
            if board.in_check(board.stm.flip()) {
                break;
            }
            out.push(m);
        }
        out
    }

    pub fn best_ponder_move(&self) -> Option<Move> {
        self.best_pv.get(1).copied().filter(|&m| m != Move::NULL)
    }

    fn print_info(
        &self,
        pos: &Position,
        depth: i32,
        seldepth: usize,
        score: i32,
        total_nodes: u64,
        pv: &[Move],
        multipv: Option<usize>,
    ) {
        let elapsed = self.start.elapsed();
        let ms = elapsed.as_millis().max(1) as u64;
        let nps = total_nodes * 1000 / ms;
        let score_str = if score.abs() >= MATE_IN_MAX {
            let plies = MATE - score.abs();
            let moves = (plies + 1) / 2;
            format!(
                "mate {}",
                if score > 0 { moves } else { -moves }
            )
        } else {
            format!("cp {}", score)
        };
        let pv_str: Vec<String> = pv.iter().map(|&m| pos.format_uci_move(m)).collect();
        let mpv_prefix = match multipv {
            Some(idx) => format!(" multipv {}", idx),
            None => String::new(),
        };
        if SHOW_WDL.load(Ordering::Relaxed) {
            let (w, d, l) = wdl_from_score(score, pos.wdl_material());
            println!(
                "info depth {} seldepth {}{} score {} wdl {} {} {} nodes {} nps {} hashfull {} time {} pv {}",
                depth,
                seldepth,
                mpv_prefix,
                score_str,
                w,
                d,
                l,
                total_nodes,
                nps,
                self.tt.hashfull(),
                ms,
                pv_str.join(" ")
            );
        } else {
            println!(
                "info depth {} seldepth {}{} score {} nodes {} nps {} hashfull {} time {} pv {}",
                depth,
                seldepth,
                mpv_prefix,
                score_str,
                total_nodes,
                nps,
                self.tt.hashfull(),
                ms,
                pv_str.join(" ")
            );
        }
    }

    fn search_helper(&mut self, pos: &mut Position, max_depth: u32, tid: usize) {
        set_high_qos();
        for i in 0..MAX_PLY {
            self.pv_len[i] = i;
        }
        let skip_mod = (tid as u32 % 3) + 2;
        for depth in 1..=max_depth {
            if depth > 2 && (depth + tid as u32) % skip_mod == 0 {
                continue;
            }
            let score = self.aspiration(pos, depth as i32);
            if self.stopped {
                break;
            }
            let pv = Self::sanitize_pv(pos, &self.pv_line());
            if !pv.is_empty() {
                self.best_move = pv[0];
                self.best_score = score;
                self.finished_depth = depth as i32;
                self.best_pv = pv;
            }
        }
        if let Some(ref shared) = self.shared_nodes {
            let delta = self.nodes - self.last_reported_nodes;
            if delta > 0 {
                shared.fetch_add(delta, Ordering::Relaxed);
                self.last_reported_nodes = self.nodes;
            }
        }
    }

    pub fn search(&mut self, pos: &mut Position, limits: Limits) -> (Move, i32) {
        set_high_qos();
        STOP_REQUESTED.store(false, Ordering::Relaxed);
        self.reset(&limits, pos);
        let max_depth = limits.depth.unwrap_or(MAX_PLY as u32).min(MAX_PLY as u32 - 8);
        let threads = self.threads.clamp(1, 64);

        if threads == 1 {
            return self.search_main(pos, max_depth);
        }

        let smp_stop = Arc::new(AtomicBool::new(false));
        let shared_nodes = Arc::new(AtomicU64::new(0));
        self.smp_stop = Some(Arc::clone(&smp_stop));
        self.shared_nodes = Some(Arc::clone(&shared_nodes));
        self.last_reported_nodes = 0;

        // Persistent helpers: take them out of the pool, decay histories,
        // run, and put them back so learning survives across moves.
        let mut helpers = std::mem::take(&mut self.helpers);
        while helpers.len() < threads - 1 {
            helpers.push(Searcher::new_helper(
                Arc::clone(&self.tt),
                Arc::clone(&smp_stop),
                Arc::clone(&shared_nodes),
                self.net.clone(),
            ));
        }
        helpers.truncate(threads - 1);
        for (i, h) in helpers.iter_mut().enumerate() {
            let tid = i + 1;
            h.tt = Arc::clone(&self.tt);
            h.params = self.params;
            if tid % 2 == 1 {
                h.params.lmr_base = (self.params.lmr_base - 8).max(50);
                h.params.asp_delta = self.params.asp_delta + 4;
            } else {
                h.params.lmr_base = self.params.lmr_base + 8;
                h.params.rfp_mult = (self.params.rfp_mult - 4).max(40);
            }
            h.params.fill_lmr_table(&mut h.lmr_table);
            h.net = self.net.clone();
            h.smp_stop = Some(Arc::clone(&smp_stop));
            h.shared_nodes = Some(Arc::clone(&shared_nodes));
            h.decay_histories();
            h.nodes = 0;
            h.seldepth = 0;
            h.last_reported_nodes = 0;
            h.stopped = false;
            h.prev_score = 0;
            h.finished_depth = 0;
            h.best_move = Move::NULL;
            h.best_score = -INF;
            h.best_pv.clear();
            h.root_nodes.fill(0);
            h.ext_used = [0; MAX_PLY];
            h.cutoff_cnt = [0; MAX_PLY];
            h.null_ply = 0;
            h.min_nmp_ply = 0;
            h.killers = [[Move::NULL; 2]; MAX_PLY];
            h.move_stack = [(6, 0); MAX_PLY];
            h.quiet_hidx_stack = [usize::MAX; MAX_PLY];
            h.red_stack = [0; MAX_PLY];
            h.root_searchmoves = self.root_searchmoves.clone();
            for i in 0..MAX_PLY {
                h.pv_len[i] = i;
            }
        }

        let (main_move, main_score) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(helpers.len());
            for (i, h) in helpers.iter_mut().enumerate() {
                let tid = i + 1;
                let mut hpos = pos.clone();
                handles.push(
                    std::thread::Builder::new()
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(s, move || {
                            h.search_helper(&mut hpos, max_depth, tid);
                        })
                        .expect("spawn helper thread"),
                );
            }
            let out = self.search_main(pos, max_depth);
            smp_stop.store(true, Ordering::Relaxed);
            for handle in handles {
                let _ = handle.join();
            }
            out
        });

        self.smp_stop = None;
        let total_nodes = shared_nodes.load(Ordering::Relaxed).max(self.nodes);
        self.nodes = total_nodes;
        self.shared_nodes = None;
        self.last_reported_nodes = 0;

        // Stockfish-style Lazy SMP best-thread voting across main + helpers.
        let mut res = (main_move, main_score);
        {
            struct Cand<'a> {
                tid: usize,
                mv: Move,
                score: i32,
                depth: i32,
                seldepth: usize,
                pv: &'a [Move],
            }
            let mut cands: Vec<Cand<'_>> = Vec::with_capacity(helpers.len() + 1);
            if self.finished_depth > 0 && self.best_move != Move::NULL {
                cands.push(Cand {
                    tid: 0,
                    mv: self.best_move,
                    score: self.best_score,
                    depth: self.finished_depth,
                    seldepth: self.seldepth,
                    pv: &self.best_pv,
                });
            }
            for (i, h) in helpers.iter().enumerate() {
                if h.finished_depth > 0 && h.best_move != Move::NULL {
                    cands.push(Cand {
                        tid: i + 1,
                        mv: h.best_move,
                        score: h.best_score,
                        depth: h.finished_depth,
                        seldepth: h.seldepth,
                        pv: &h.best_pv,
                    });
                }
            }

            if self.multi_pv <= 1 && cands.len() >= 2 {
                let winner_idx = if let Some((idx, _)) = cands
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.score >= MATE_IN_MAX)
                    .max_by_key(|(_, c)| (c.score, c.depth, usize::MAX - c.tid))
                {
                    idx
                } else {
                    let any_not_mated = cands.iter().any(|c| c.score > -MATE_IN_MAX);
                    let pool: Vec<usize> = cands
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| !any_not_mated || c.score > -MATE_IN_MAX)
                        .map(|(i, _)| i)
                        .collect();
                    let min_score = pool.iter().map(|&i| cands[i].score).min().unwrap_or(0);
                    let mut votes: Vec<(Move, i64)> = Vec::with_capacity(pool.len());
                    for &i in &pool {
                        let c = &cands[i];
                        let w = ((c.score - min_score + 14).max(1) as i64)
                            * (c.depth.max(1) as i64);
                        if let Some(entry) = votes.iter_mut().find(|(m, _)| *m == c.mv) {
                            entry.1 += w;
                        } else {
                            votes.push((c.mv, w));
                        }
                    }
                    let win_move = votes
                        .iter()
                        .max_by_key(|&&(mv, v)| {
                            let best_d = pool
                                .iter()
                                .filter(|&&i| cands[i].mv == mv)
                                .map(|&i| (cands[i].depth, cands[i].tid == 0, cands[i].score))
                                .max()
                                .unwrap_or((0, false, -INF));
                            (v, best_d)
                        })
                        .map(|&(mv, _)| mv)
                        .unwrap_or(main_move);
                    *pool
                        .iter()
                        .filter(|&&i| cands[i].mv == win_move)
                        .max_by_key(|&&i| (cands[i].depth, cands[i].tid == 0, cands[i].score))
                        .unwrap_or(&0)
                };

                let w = &cands[winner_idx];
                let winning_pv = if w.tid != 0 && (w.mv != main_move || w.depth > self.finished_depth) {
                    self.print_info(pos, w.depth, w.seldepth, w.score, total_nodes, w.pv, None);
                    Some(w.pv.to_vec())
                } else {
                    None
                };
                res = (w.mv, w.score);
                drop(cands);
                if let Some(pv) = winning_pv {
                    self.best_pv = pv;
                }
            }
        }
        self.helpers = helpers;
        res
    }

    fn search_main(&mut self, pos: &mut Position, max_depth: u32) -> (Move, i32) {
        let mut best = Move::NULL;
        let mut best_score = -INF;
        let mut prev_iter_score = 0;
        let mut stable_iters: i32 = 0;
        self.root_partial_best = Move::NULL;

        // Count legal root moves once (for single-legal fast exit and MultiPV cap).
        let root_legal_count = {
            let ic = pos.in_check(pos.stm);
            let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
            let mut ml = MoveList::new();
            if ic {
                pos.generate_evasions(&mut ml);
            } else {
                pos.generate_pseudo(&mut ml);
            }
            let mut count = 0usize;
            for i in 0..ml.len {
                let m = ml.get(i);
                if !self.root_searchmoves.is_empty() && !self.root_searchmoves.contains(&m) {
                    continue;
                }
                if pos.is_legal_fast(m, pinned, ic) {
                    count += 1;
                }
            }
            count
        };
        let single_legal = self.time_managed && self.multi_pv <= 1 && root_legal_count == 1;
        let mpv_k = self.multi_pv.clamp(1, 64).min(root_legal_count.max(1));

        for depth in 1..=max_depth {
            let prev_best = best;
            let (score, pv) = if mpv_k <= 1 {
                self.root_excluded_len = 0;
                let sc = self.aspiration(pos, depth as i32);
                if self.stopped {
                    best = if self.root_partial_best != Move::NULL {
                        self.root_partial_best
                    } else {
                        prev_best
                    };
                    break;
                }
                let p = Self::sanitize_pv(pos, &self.pv_line());
                if p.is_empty() {
                    break;
                }
                (sc, p)
            } else {
                // MultiPV iteration: extract top `mpv_k` distinct root lines, sorted by score.
                let root_ic = pos.in_check(pos.stm);
                let mut lines: Vec<(i32, usize, Vec<Move>)> = Vec::with_capacity(mpv_k);
                self.root_excluded_len = 0;
                for _ in 0..mpv_k {
                    self.seldepth = 0;
                    let sc = self.negamax(pos, -INF, INF, depth as i32, 0, Move::NULL, false, root_ic);
                    if self.stopped {
                        break;
                    }
                    let p = Self::sanitize_pv(pos, &self.pv_line());
                    if p.is_empty() {
                        break;
                    }
                    let root_mv = p[0];
                    lines.push((sc, self.seldepth, p));
                    if self.root_excluded_len < self.root_excluded.len() {
                        self.root_excluded[self.root_excluded_len] = root_mv;
                        self.root_excluded_len += 1;
                    }
                }
                self.root_excluded_len = 0;
                if self.stopped || lines.is_empty() {
                    if best == Move::NULL && !lines.is_empty() {
                        lines.sort_by(|a, b| b.0.cmp(&a.0));
                        best = lines[0].2[0];
                        best_score = lines[0].0;
                        self.best_pv = lines[0].2.clone();
                    }
                    break;
                }
                lines.sort_by(|a, b| b.0.cmp(&a.0));
                let total_nodes = self
                    .shared_nodes
                    .as_ref()
                    .map_or(self.nodes, |s| {
                        let delta = self.nodes - self.last_reported_nodes;
                        if delta > 0 {
                            self.last_reported_nodes = self.nodes;
                            s.fetch_add(delta, Ordering::Relaxed) + delta
                        } else {
                            s.load(Ordering::Relaxed)
                        }
                    });
                for (i, (lsc, lsd, lpv)) in lines.iter().enumerate() {
                    self.print_info(pos, depth as i32, *lsd, *lsc, total_nodes, lpv, Some(i + 1));
                }
                self.prev_score = lines[0].0;
                (lines[0].0, lines[0].2.clone())
            };

            best = pv[0];
            best_score = score;
            self.finished_depth = depth as i32;
            self.best_move = best;
            self.best_score = best_score;
            self.best_pv = pv.clone();
            if depth > 1 && best == prev_best {
                stable_iters += 1;
            } else {
                stable_iters = 0;
            }

            let total_nodes = self
                .shared_nodes
                .as_ref()
                .map_or(self.nodes, |s| {
                    let delta = self.nodes - self.last_reported_nodes;
                    if delta > 0 {
                        self.last_reported_nodes = self.nodes;
                        s.fetch_add(delta, Ordering::Relaxed) + delta
                    } else {
                        s.load(Ordering::Relaxed)
                    }
                });

            if mpv_k <= 1 {
                self.print_info(pos, depth as i32, self.seldepth, score, total_nodes, &pv, None);
            }

            self.poll_ponder();
            if !self.pondering {
                if single_legal && depth >= 4 {
                    break;
                }
                if let Some(mate_moves) = self.mate_limit {
                    if score >= MATE_IN_MAX {
                        let moves_to_mate = ((MATE - score + 1) / 2) as u32;
                        if moves_to_mate <= mate_moves {
                            break;
                        }
                    }
                }
                if mpv_k <= 1 && score.abs() >= MATE_IN_MAX && (MATE - score.abs()) <= depth as i32 + 2 {
                    break;
                }
                if let Some(soft) = self.soft {
                    let elapsed_ms = self.start.elapsed().as_millis();
                    if self.time_managed {
                        let mut scale = 1.0_f64;
                        if depth >= 5 {
                            if stable_iters >= 6 {
                                scale *= 0.72;
                            } else if stable_iters >= 4 {
                                scale *= 0.85;
                            } else if stable_iters == 0 && depth >= 6 {
                                scale *= 1.35;
                            }
                            let best_idx = ((best.from() as usize) << 6) | (best.to() as usize);
                            let best_nodes = self.root_nodes[best_idx];
                            let frac = (best_nodes as f64 / self.nodes.max(1) as f64).clamp(0.0, 1.0);
                            let node_tm = ((1.52 - frac) * 1.15).clamp(0.55, 1.50);
                            scale *= node_tm;

                            let drop = prev_iter_score - score;
                            if drop > 25 {
                                scale *= 1.0 + (drop.min(150) as f64) / 200.0;
                            } else if drop < -25 {
                                scale *= 0.92;
                            }
                            scale = scale.clamp(0.45, 2.00);
                        }
                        let hard_ms = self.hard.map_or(u128::MAX, |h| h.as_millis());
                        let adj_soft_ms = (((soft.as_millis() as f64) * scale) as u128).min(hard_ms);
                        if elapsed_ms * 100 >= adj_soft_ms * 85 {
                            break;
                        }
                    } else if elapsed_ms >= soft.as_millis() {
                        break;
                    }
                }
            }
            prev_iter_score = score;
            if !self.pondering {
                if let Some(n) = self.node_limit {
                    if total_nodes >= n {
                        break;
                    }
                }
            }
        }

        // Per UCI spec, never emit `bestmove` during `go ponder` until either
        // `ponderhit` or `stop` arrives.
        while self.pondering && !STOP_REQUESTED.load(Ordering::Relaxed) {
            self.poll_ponder();
            if !self.pondering {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        if best == Move::NULL {
            // never return nothing: fall back to the first legal move
            let mut ml = MoveList::new();
            pos.generate_pseudo(&mut ml);
            for i in 0..ml.len {
                let m = ml.get(i);
                pos.make_move(m);
                let ok = !pos.in_check(pos.stm.flip());
                pos.unmake_move(m);
                if ok {
                    best = m;
                    break;
                }
            }
        }

        (best, best_score)
    }
}
