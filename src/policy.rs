//! Sparse move-prior head, distilled from an lc0 network teacher (feature set
//! v6).
//!
//! Layout mirrors `tools/policy_train6.py::Ctx::features` exactly (which itself
//! extends `policy_train4.py::featurise4`); `tests/policy_parity.rs` asserts
//! the port reproduces Python's weight sums for every legal move of four
//! positions. A mismatch means the weights are being applied to the wrong
//! features, so the test is a hard gate on every retrain.
//!
//! Why a per-node context: v4 (move-local features only) saturated at 20%
//! top-1 against Stockfish's best move and could not fit its own training data.
//! The v6 context blocks below encode *what the position makes dangerous*
//! (king rings, pins, pawn attacks, files, passed pawns) once per node, and
//! each move then costs only a few bitboard `and`s. Nothing needs
//! make/unmake, so this stays inside the ordering budget.
//!
//! Semantics: `raw_score` is a weight sum at SCALE=1000 and is *not* an
//! evaluation; callers convert it to an ordering bonus (see `Searcher`'s quiet
//! stage, gated by `policy_active` at depth >= 6).

use crate::bitboard::*;
use crate::position::Position;
use crate::types::*;

#[path = "policy_weights.rs"]
mod weights;
pub use weights::NFEAT;
use weights::{SCALE, WEIGHTS};

// ------------------------------------------------------------------ v4 blocks
const OFF_A: usize = 0; // 384 piece x from
const OFF_B: usize = 384; // 384 piece x to
const OFF_C: usize = 768; // 448 victim x to
const OFF_D: usize = 1216; // 320 promo x to
const OFF_E: usize = 1536; // 12 capture/pawn/castle x phase
const OFF_F: usize = 1552; // 14 geometry
const OFF_SEE: usize = 1566; // 12 see sign x phase
const OFF_DEF: usize = 1578; // 4 destination defended (pre-move)
const OFF_ESC: usize = 1582; // 4 origin attacked (escape)

// ------------------------------------------------------------------ v6 blocks
// NOTE: these offsets mirror tools/policy_train6.py exactly, including a
// 4-slot hole at 1594..1597 (the trainer reserves a separate block for the own
// king ring there but emits it inside the enemy block). Do not "tidy" them:
// the weights were fitted against that layout.
const OFF_RING_ENEMY: usize = 1586; // 8: to in enemy ring (pb), own ring (4+pb)
const OFF_PINNED: usize = 1598; // 4 from pinned x phase
const OFF_FROM_PAWN: usize = 1602; // 4 from attacked by enemy pawn x phase
const OFF_TO_PAWN: usize = 1606; // 4 to attacked by enemy pawn x phase
const OFF_TO_OWN_PAWN: usize = 1610; // 4 to supported by own pawn x phase
const OFF_TO_FILE: usize = 1614; // 8 to on open / half-open file x phase
const OFF_PASSED: usize = 1622; // 2 passed-pawn push (quiet / capture)
const OFF_AV: usize = 1624; // 36 attacker x victim
const OFF_VICTIM_PAWN_DEF: usize = 1660; // 6 victim defended by enemy pawn
const OFF_DELTA: usize = 1666; // 48 knight/king (piece, delta class)

const SEE_VAL: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

/// (block name, offset, size) — used by parity debugging; keep in sync with the
/// constants above and with tools/policy_train6.py.
pub const BLOCKS: &[(&str, usize, usize)] = &[
    ("A", OFF_A, 384),
    ("B", OFF_B, 384),
    ("C", OFF_C, 448),
    ("D", OFF_D, 320),
    ("E", OFF_E, 16),
    ("F", OFF_F, 14),
    ("SEE", OFF_SEE, 12),
    ("DEF", OFF_DEF, 4),
    ("ESC", OFF_ESC, 4),
    ("RING", OFF_RING_ENEMY, 8),
    ("PIN", OFF_PINNED, 4),
    ("FPAWN", OFF_FROM_PAWN, 4),
    ("TPAWN", OFF_TO_PAWN, 4),
    ("TOWN", OFF_TO_OWN_PAWN, 4),
    ("FILE", OFF_TO_FILE, 8),
    ("PASS", OFF_PASSED, 2),
    ("AV", OFF_AV, 36),
    ("VPD", OFF_VICTIM_PAWN_DEF, 6),
    ("DELTA", OFF_DELTA, 48),
];

/// Describe a feature index as "BLOCK+offset" (parity debugging aid).
pub fn describe(i: usize) -> String {
    for (name, off, size) in BLOCKS {
        if *off <= i && i < off + size {
            return format!("{}+{}", name, i - off);
        }
    }
    format!("?{}", i)
}

/// Ring around a square: chebyshev distance <= 2 (matches `_ring_2`).
const fn build_ring2() -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut s = 0usize;
    while s < 64 {
        let (f, r) = ((s % 8) as i32, (s / 8) as i32);
        let mut df = -2i32;
        while df <= 2 {
            let mut dr = -2i32;
            while dr <= 2 {
                let (nf, nr) = (f + df, r + dr);
                if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                    t[s] |= 1u64 << ((nr * 8 + nf) as usize);
                }
                dr += 1;
            }
            df += 1;
        }
        s += 1;
    }
    t
}
static RING2: [u64; 64] = build_ring2();

/// Squares on the own and adjacent files strictly ahead of `s`, from the
/// perspective of a pawn of colour `c` (direction matters: black pawns "ahead"
/// means smaller ranks).
const fn build_passed_masks(c: usize) -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut s = 0usize;
    while s < 64 {
        let (f, r) = ((s % 8) as i32, (s / 8) as i32);
        let mut df = -1i32;
        while df <= 1 {
            let nf = f + df;
            if nf >= 0 && nf < 8 {
                if c == 0 {
                    let mut rr = r + 1;
                    while rr < 8 {
                        t[s] |= 1u64 << ((rr * 8 + nf) as usize);
                        rr += 1;
                    }
                } else {
                    let mut rr = r - 1;
                    while rr >= 0 {
                        t[s] |= 1u64 << ((rr * 8 + nf) as usize);
                        rr -= 1;
                    }
                }
            }
            df += 1;
        }
        s += 1;
    }
    t
}
static PASSED_MASK: [[u64; 64]; 2] = [build_passed_masks(0), build_passed_masks(1)];

#[inline]
fn phase_bucket(pos: &Position) -> usize {
    let n = pos.occ[2].count_ones() as usize;
    if n >= 28 {
        3
    } else if n >= 20 {
        2
    } else if n >= 12 {
        1
    } else {
        0
    }
}

#[inline]
fn is_capture(pos: &Position, m: Move) -> bool {
    m.is_ep() || pos.board[m.to() as usize] != EMPTY
}

/// Approximate SEE sign, matching `see_sign` in the Python trainer.
fn see_sign(pos: &Position, m: Move) -> i32 {
    if !is_capture(pos, m) {
        return 0;
    }
    let victim = if m.is_ep() {
        SEE_VAL[PAWN]
    } else {
        SEE_VAL[piece_type(pos.board[m.to() as usize])]
    };
    let mover = SEE_VAL[piece_type(pos.board[m.from() as usize])];
    let opp = pos.stm.flip();
    let defenders = pos.attackers_to(m.to(), pos.occ[2]) & pos.occ[opp.idx()];
    if defenders == 0 {
        return 1;
    }
    let mut cheapest = i32::MAX;
    let mut b = defenders;
    while b != 0 {
        let s = pop_lsb(&mut b);
        let v = SEE_VAL[piece_type(pos.board[s as usize])];
        if v < cheapest {
            cheapest = v;
        }
    }
    if cheapest < mover && victim <= cheapest {
        -1
    } else if victim > cheapest {
        1
    } else {
        0
    }
}

/// Squares attacked by pawns of colour `c`.
fn pawn_attacks_of(pos: &Position, c: Color) -> u64 {
    let mut m = 0u64;
    let mut b = pos.bb[piece_index(c, PAWN) as usize];
    while b != 0 {
        let s = pop_lsb(&mut b);
        m |= tables().pawn[c.idx()][s as usize];
    }
    m
}

/// Own pieces pinned against their own king (matches python-chess `pin`).
fn pinned_mask(pos: &Position, king: u8) -> u64 {
    const ORTHO: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    let me = pos.stm;
    let enemy = me.flip();
    let occ = pos.occ[2];
    let own = pos.occ[me.idx()];
    let mut pinned = 0u64;

    let mut scan = |dirs: &[(i32, i32)], ortho: bool| {
        for (df, dr) in dirs.iter() {
            let (mut f, mut r) = ((file_of(king) as i32) + df, (rank_of(king) as i32) + dr);
            let mut blocker: Option<u8> = None;
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let s = make_sq(f as u8, r as u8);
                if occ & bb(s) != 0 {
                    match blocker {
                        None => {
                            if own & bb(s) == 0 {
                                break; // enemy piece first: no pin on this ray
                            }
                            blocker = Some(s);
                        }
                        Some(b) => {
                            let pc = pos.board[s as usize];
                            if piece_color(pc) == enemy {
                                let pt = piece_type(pc);
                                let slider = if ortho {
                                    pt == ROOK || pt == QUEEN
                                } else {
                                    pt == BISHOP || pt == QUEEN
                                };
                                if slider {
                                    pinned |= bb(b);
                                }
                            }
                            break;
                        }
                    }
                }
                f += df;
                r += dr;
            }
        }
    };
    scan(&ORTHO, true);
    scan(&DIAG, false);
    pinned
}

/// Everything the v6 features need that depends on the position, not the move.
/// Build once per node; each move then costs a few `and`s.
pub struct Ctx {
    pb: usize,
    enemy_ring: u64,
    own_ring: u64,
    pinned: u64,
    enemy_pawn_atk: u64,
    own_pawn_atk: u64,
    open_files: u64,
    half_open: u64,
    passed_push: u64,
}

impl Ctx {
    pub fn new(pos: &Position) -> Ctx {
        let me = pos.stm;
        let them = me.flip();
        let own_pawns = pos.bb[piece_index(me, PAWN) as usize];
        let enemy_pawns = pos.bb[piece_index(them, PAWN) as usize];
        let mut open_files = 0u64;
        let mut half_open = 0u64;
        for f in 0..8u8 {
            let file = file_bb(f);
            if own_pawns & file == 0 {
                if enemy_pawns & file != 0 {
                    half_open |= file;
                } else {
                    open_files |= file;
                }
            }
        }
        let mut passed_push = 0u64;
        let fwd: i32 = if me == Color::White { 1 } else { -1 };
        let passed_mask = &PASSED_MASK[me.idx()];
        let mut b = own_pawns;
        while b != 0 {
            let s = pop_lsb(&mut b);
            if enemy_pawns & passed_mask[s as usize] == 0 {
                let r = rank_of(s) as i32 + fwd;
                if (0..8).contains(&r) {
                    passed_push |= bb(make_sq(file_of(s), r as u8));
                }
            }
        }
        Ctx {
            pb: phase_bucket(pos),
            enemy_ring: RING2[pos.king_sq[them.idx()] as usize],
            own_ring: RING2[pos.king_sq[me.idx()] as usize],
            pinned: pinned_mask(pos, pos.king_sq[me.idx()]),
            enemy_pawn_atk: pawn_attacks_of(pos, them),
            own_pawn_atk: pawn_attacks_of(pos, me),
            open_files,
            half_open,
            passed_push,
        }
    }

    #[inline]
    fn push(&self, out: &mut [usize; 22], n: &mut usize, v: usize) {
        if *n < out.len() {
            out[*n] = v;
            *n += 1;
        }
    }

    /// Feature indices for `m` (same set as the Python trainer; the trainer's
    /// order is irrelevant here because scores are sums).
    pub fn features(&self, pos: &Position, m: Move) -> ([usize; 22], usize) {
        let mut idx = [0usize; 22];
        let mut n = 0usize;

        let from = m.from() as usize;
        let to = m.to() as usize;
        let pt = piece_type(pos.board[from]);
        let pb = self.pb;

        // ---- v4 blocks -----------------------------------------------------
        self.push(&mut idx, &mut n, OFF_A + pt * 64 + from);
        self.push(&mut idx, &mut n, OFF_B + pt * 64 + to);

        let promo = m.is_promo();
        let victim_type = if m.is_ep() {
            PAWN
        } else {
            let pc = pos.board[to];
            if pc == EMPTY {
                12
            } else {
                piece_type(pc)
            }
        };
        if promo {
            self.push(&mut idx, &mut n, OFF_D + m.promo_pt() * 64 + to);
        }
        let vic = if promo || victim_type == 12 {
            6
        } else {
            victim_type.min(5)
        };
        self.push(&mut idx, &mut n, OFF_C + vic * 64 + to);

        let e = OFF_E + pb * 4;
        if victim_type != 12 || m.is_ep() {
            self.push(&mut idx, &mut n, e);
        }
        if pt == PAWN {
            self.push(&mut idx, &mut n, e + 1);
        }
        if m.is_castle() {
            self.push(&mut idx, &mut n, e + 2);
        }

        let ff = from & 7;
        let fr = from >> 3;
        let tf = to & 7;
        let tr = to >> 3;
        let cheb = ff.abs_diff(tf).max(fr.abs_diff(tr));
        self.push(&mut idx, &mut n, OFF_F + cheb);
        self.push(
            &mut idx,
            &mut n,
            OFF_F + 8 + if tf > ff { 1 } else if tf < ff { 0 } else { 2 },
        );
        self.push(
            &mut idx,
            &mut n,
            OFF_F + 11 + if tr > fr { 1 } else if tr < fr { 0 } else { 2 },
        );

        let s = see_sign(pos, m);
        if s != 0 {
            self.push(&mut idx, &mut n, OFF_SEE + pb * 3 + (s + 1) as usize);
        }

        let opp = pos.stm.flip();
        if pos.is_attacked(to as u8, opp) {
            self.push(&mut idx, &mut n, OFF_DEF + pb);
        }
        if pos.is_attacked(from as u8, opp) {
            self.push(&mut idx, &mut n, OFF_ESC + pb);
        }

        // ---- v6 blocks -----------------------------------------------------
        let to_bit = bb(to as u8);
        let from_bit = bb(from as u8);
        if self.enemy_ring & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_RING_ENEMY + pb);
        }
        if self.own_ring & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_RING_ENEMY + 4 + pb);
        }
        if self.pinned & from_bit != 0 {
            self.push(&mut idx, &mut n, OFF_PINNED + pb);
        }
        if self.enemy_pawn_atk & from_bit != 0 {
            self.push(&mut idx, &mut n, OFF_FROM_PAWN + pb);
        }
        if self.enemy_pawn_atk & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_TO_PAWN + pb);
        }
        if self.own_pawn_atk & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_TO_OWN_PAWN + pb);
        }
        if self.open_files & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_TO_FILE + pb);
        } else if self.half_open & to_bit != 0 {
            self.push(&mut idx, &mut n, OFF_TO_FILE + 4 + pb);
        }
        if self.passed_push & to_bit != 0 && pt == PAWN {
            self.push(&mut idx, &mut n, OFF_PASSED + is_capture(pos, m) as usize);
        }
        if victim_type != 12 || m.is_ep() {
            let vic_av = if victim_type == 12 { PAWN } else { victim_type };
            self.push(&mut idx, &mut n, OFF_AV + pt * 6 + vic_av.min(5));
            if self.enemy_pawn_atk & to_bit != 0 {
                self.push(
                    &mut idx,
                    &mut n,
                    OFF_VICTIM_PAWN_DEF + vic_av.min(5),
                );
            }
        }
        if pt == KNIGHT || pt == KING {
            let df = tf as i32 - ff as i32;
            let dr = tr as i32 - fr as i32;
            // Python indexes this block by `piece_type - 1` = our pt for
            // knight..king, i.e. offset pt*8 (knight=8, king=40).
            self.push(&mut idx, &mut n, OFF_DELTA + pt * 8 + delta_class(df, dr));
        }

        (idx, n)
    }

    /// Raw weight sum for `m` in `pos` (same units as the Python trainer).
    #[inline]
    pub fn raw_score(&self, pos: &Position, m: Move) -> i32 {
        let (idx, n) = self.features(pos, m);
        let mut total = 0i32;
        for i in 0..n {
            total += WEIGHTS[idx[i]];
        }
        total
    }

    /// Ordering bonus in centipawn-ish units, clamped so the head can reorder
    /// quiets within their tier but never override TT moves, good captures or
    /// killers (the caller keeps the tier bases far apart).
    ///
    /// `scale` is a percentage of the raw logit sum (100 = the distilled
    /// logit, 0 = disabled). It exists so the prior's contribution can be
    /// isolated in-engine without rebuilding; the default lives in
    /// `SearchParams::pol_scale`.
    #[inline]
    pub fn bonus(&self, pos: &Position, m: Move, scale: i32) -> i32 {
        (self.raw_score(pos, m) * scale / 100).clamp(-12_000, 12_000)
    }
}

#[inline]
fn delta_class(df: i32, dr: i32) -> usize {
    if df == 0 && dr == 0 {
        return 0;
    }
    let (adx, ady) = (df.abs(), dr.abs());
    if adx == ady {
        return if df > 0 { 1 } else { 2 };
    }
    if adx == 0 {
        return if dr > 0 { 3 } else { 4 };
    }
    if ady == 0 {
        return if df > 0 { 5 } else { 6 };
    }
    if adx > ady {
        return if df > 0 { 5 } else { 6 };
    }
    if dr > 0 {
        3
    } else {
        4
    }
}

pub const _SCALE: i32 = SCALE;
