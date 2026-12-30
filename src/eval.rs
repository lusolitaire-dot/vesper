//! Hand-crafted evaluation, tapered between middlegame and endgame.
//!
//! Piece-square tables are *generated* from positional rules rather than copied
//! from a tuning run, so every term has a meaning you can reason about and adjust.
//! The whole thing is meant to be replaced by NNUE at M3; its job until then is to
//! be strong enough (~2200) to generate useful distillation and search data.

use crate::bitboard::*;
use crate::magics;
use crate::position::Position;
use crate::types::*;
use std::sync::{Arc, OnceLock};

pub const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
pub const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const PHASE_MAX: i32 = 24;

const PASSED_MG: [i32; 8] = [0, 4, 8, 16, 30, 55, 90, 0];
const PASSED_EG: [i32; 8] = [0, 8, 16, 30, 55, 95, 150, 0];

// mobility per piece type, mg / eg
const MOBILITY_MG: [i32; 6] = [0, 4, 3, 2, 1, 0];
const MOBILITY_EG: [i32; 6] = [0, 4, 3, 4, 2, 0];

pub struct Tables {
    pub mg: [[i32; 64]; 6],
    pub eg: [[i32; 64]; 6],
    /// Squares on files f-1..f+1 strictly ahead of a pawn of colour c on sq.
    pub forward: [[Bitboard; 64]; 2],
    /// Squares on the three files centred on f, two ranks ahead (king shield).
    pub shield: [[Bitboard; 64]; 2],
    pub adjacent_files: [Bitboard; 8],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let mut t = Tables {
            mg: [[0; 64]; 6],
            eg: [[0; 64]; 6],
            forward: [[0; 64]; 2],
            shield: [[0; 64]; 2],
            adjacent_files: [0; 8],
        };

        for f in 0..8u8 {
            let mut m = 0u64;
            if f > 0 {
                m |= file_bb(f - 1);
            }
            m |= file_bb(f);
            if f < 7 {
                m |= file_bb(f + 1);
            }
            t.adjacent_files[f as usize] = m;
        }

        for s in 0..64u8 {
            let (f, r) = (file_of(s) as i32, rank_of(s) as i32);
            let cf = (f - 3).abs().min((f - 4).abs());
            let cr = (r - 3).abs().min((r - 4).abs());
            let center = (3 - cf) + (3 - cr); // 0..6, 6 = most central
            let rim = f == 0 || f == 7 || r == 0 || r == 7;

            // pawn
            let adv_mg = [0, 0, 4, 10, 20, 35, 60, 0][r as usize];
            let adv_eg = [0, 0, 6, 14, 28, 48, 85, 0][r as usize];
            t.mg[PAWN][s as usize] = adv_mg + (3 - cf) * 2;
            t.eg[PAWN][s as usize] = adv_eg + (3 - cf);

            // knight
            t.mg[KNIGHT][s as usize] = center * 5 - 12 - if rim { 15 } else { 0 };
            t.eg[KNIGHT][s as usize] = center * 3 - 8 - if rim { 10 } else { 0 };

            // bishop
            t.mg[BISHOP][s as usize] = center * 3;
            t.eg[BISHOP][s as usize] = center * 2;

            // rook
            t.mg[ROOK][s as usize] = center + if r == 6 { 22 } else { 0 };
            t.eg[ROOK][s as usize] = center + if r == 6 { 12 } else { 0 };

            // queen
            t.mg[QUEEN][s as usize] = center * 2;
            t.eg[QUEEN][s as usize] = center;

            // king: tucked on the back rank in the middlegame, centralised in the endgame
            t.mg[KING][s as usize] = 20 - center * 6 - r * 6;
            t.eg[KING][s as usize] = center * 8 - 5;

            // forward / shield masks
            for c in 0..2 {
                let mut fwd = 0u64;
                let mut shd = 0u64;
                for df in -1..=1i32 {
                    let nf = f + df;
                    if !(0..8).contains(&nf) {
                        continue;
                    }
                    for dr in 1..=7i32 {
                        let nr = if c == 0 { r + dr } else { r - dr };
                        if !(0..8).contains(&nr) {
                            break;
                        }
                        fwd |= bb(make_sq(nf as u8, nr as u8));
                        if dr <= 2 {
                            shd |= bb(make_sq(nf as u8, nr as u8));
                        }
                    }
                }
                t.forward[c][s as usize] = fwd;
                t.shield[c][s as usize] = shd;
            }
        }
        t
    })
}

// ---------------------------------------------------------------------------
// Tunable parameters (Texel tuning, see `tune.rs`)
// ---------------------------------------------------------------------------
// Every evaluator term is a coefficient on a position-dependent count. Storing
// them in one flat array lets the tuner treat the whole evaluation as a linear
// model: `eval = sum(param[i] * count[i])`, tapered by game phase.

pub const IDX_MAT_MG: usize = 0; // [0, 6)
pub const IDX_MAT_EG: usize = 6; // [6, 12)
pub const IDX_PST_MG: usize = 12; // [12, 396)
pub const IDX_PST_EG: usize = 396; // [396, 780)
pub const IDX_MOB_MG: usize = 780; // [780, 786)
pub const IDX_MOB_EG: usize = 786; // [786, 792)
pub const IDX_PASSED_MG: usize = 792; // [792, 800)
pub const IDX_PASSED_EG: usize = 800; // [800, 808)
pub const IDX_BISHOP_MG: usize = 808;
pub const IDX_BISHOP_EG: usize = 809;
pub const IDX_ISO_MG: usize = 810;
pub const IDX_ISO_EG: usize = 811;
pub const IDX_DBL_MG: usize = 812;
pub const IDX_DBL_EG: usize = 813;
pub const IDX_SHIELD_MG: usize = 814;
pub const IDX_ATTACKER_MG: usize = 815;
pub const IDX_TEMPO: usize = 816;
pub const NPARAM: usize = 817;

#[derive(Clone, PartialEq, Eq)]
pub struct Params {
    pub v: [i32; NPARAM],
}

impl Params {
    /// Defaults generated from the positional rules above.
    pub fn rules() -> Params {
        let t = tables();
        let mut p = Params { v: [0; NPARAM] };
        p.v[IDX_MAT_MG..IDX_MAT_MG + 6].copy_from_slice(&MG_VALUE);
        p.v[IDX_MAT_EG..IDX_MAT_EG + 6].copy_from_slice(&EG_VALUE);
        for pt in 0..6 {
            for sq in 0..64 {
                p.v[IDX_PST_MG + pt * 64 + sq] = t.mg[pt][sq];
                p.v[IDX_PST_EG + pt * 64 + sq] = t.eg[pt][sq];
            }
        }
        p.v[IDX_MOB_MG..IDX_MOB_MG + 6].copy_from_slice(&MOBILITY_MG);
        p.v[IDX_MOB_EG..IDX_MOB_EG + 6].copy_from_slice(&MOBILITY_EG);
        p.v[IDX_PASSED_MG..IDX_PASSED_MG + 8].copy_from_slice(&PASSED_MG);
        p.v[IDX_PASSED_EG..IDX_PASSED_EG + 8].copy_from_slice(&PASSED_EG);
        p.v[IDX_BISHOP_MG] = 25;
        p.v[IDX_BISHOP_EG] = 40;
        p.v[IDX_ISO_MG] = -12;
        p.v[IDX_ISO_EG] = -8;
        p.v[IDX_DBL_MG] = -10;
        p.v[IDX_DBL_EG] = -14;
        p.v[IDX_SHIELD_MG] = 12;
        p.v[IDX_ATTACKER_MG] = -4;
        p.v[IDX_TEMPO] = 12;
        p
    }
}

// BEGIN TUNED (tools/tune.py rewrites this block after a tuning run)
const TUNED: [i32; 817] = [
    130, 513, 525, 685, 1345, 0, 110, 381, 397, 672, 1096, 0, 0, 2, 4, 6,
    6, 4, 2, 0, -28, -2, -24, -10, -6, 52, 66, -8, -16, -10, 16, -2,
    22, 36, 46, 4, -26, -8, 14, 48, 60, 46, 16, -18, -4, 30, 36, 70,
    66, 52, 50, -4, 31, -3, 87, 57, 145, 147, 37, 23, 100, 222, 36, 142,
    34, 40, -50, -80, 0, 2, 4, 6, 6, 4, 2, 0, -103, -6, -25, -8,
    20, -13, -2, 37, -62, -18, -17, 24, 36, 35, 10, 2, -29, 15, 16, 33,
    37, 36, 51, -9, -8, 16, 9, 18, 50, 25, 64, 0, 32, 40, -35, 58,
    30, 97, 24, 36, -29, 63, 28, 65, 153, 168, 163, 143, -110, -54, 71, 76,
    44, 159, 66, -74, -167, -130, -37, 112, 60, -145, -162, -187, -28, 3, -2, -23,
    -7, 2, -57, -4, 103, 30, 9, 8, 24, -3, 74, 23, 6, 17, 16, -1,
    15, 52, 13, 26, 1, 0, -1, 42, 46, -9, 24, -3, -19, 8, 11, 70,
    42, 23, -4, -23, -86, -7, -8, 11, 23, 100, 89, -26, -41, 34, -63, -64,
    -24, -11, 38, -109, -56, 3, -154, -151, -63, 18, -157, 16, 24, 37, 70, 67,
    79, 58, 13, 36, -27, 46, 19, 32, 60, 75, 86, -35, -62, 15, 12, 33,
    41, 72, 79, -10, -29, -76, 21, -22, 18, -27, 112, -13, -17, 4, 1, 38,
    74, 121, 8, 15, 78, 27, 64, 69, 69, 120, 155, 34, 35, 84, 89, 98,
    86, 185, 72, 95, 32, 37, -18, 135, 67, -2, 45, -12, 132, 86, 100, 118,
    86, 56, 22, -4, 62, 88, 110, 108, 132, 102, 124, 106, 44, 98, 72, 86,
    106, 96, 142, 84, 66, 28, 90, 60, 100, 98, 72, 82, 34, 48, 26, 16,
    100, 110, 96, 86, 48, 50, 48, 102, 38, 148, 110, 152, 94, 8, 86, 48,
    4, 78, 40, 158, -8, 6, -4, 22, 94, 164, 162, 116, 0, 74, 60, -106,
    26, -24, 82, 68, -8, 30, -12, -102, -74, -24, 38, 52, 24, -6, -24, -118,
    -106, -52, -42, -56, -176, 46, -92, -194, -102, -36, -58, -140, 138, 48, 22, -48,
    -112, 46, -104, -178, -2, 16, 126, 16, 60, 110, 132, 66, 138, 88, 114, 120,
    -72, 126, -124, -162, -14, 132, 126, 96, -200, -190, 132, 6, 0, 1, 2, 3,
    3, 2, 1, 0, 40, 25, 46, 31, 39, 22, 9, 12, 30, 31, 16, 29,
    29, 16, 11, 14, 50, 39, 20, 5, 5, 8, 27, 26, 64, 49, 30, -5,
    7, 18, 37, 48, 100, 105, 42, 11, -37, 6, 73, 72, 193, 126, 163, 68,
    108, 99, 194, 217, 0, 1, 2, 3, 3, 2, 1, 0, 10, 1, 40, 55,
    47, 28, -23, -42, 1, 14, 53, 48, 36, 41, 30, -15, 32, 53, 40, 71,
    59, 44, 21, 48, 43, 64, 87, 94, 74, 87, 64, 35, 47, 68, 123, 82,
    90, 71, 80, 35, 32, 25, 76, 75, 27, 48, 9, -32, 57, 58, 33, 48,
    20, 5, -6, 17, -34, 45, 52, -17, 23, 32, -19, -22, 44, 66, 52, 74,
    74, 56, 74, 72, 22, 52, 70, 76, 76, 66, 32, 6, 64, 78, 80, 90,
    86, 60, 58, 24, 82, 80, 86, 92, 64, 90, 36, 58, 78, 88, 78, 84,
    76, 94, 76, 82, 100, 70, 100, 82, 54, 56, 74, 96, 70, 48, 90, 60,
    80, 98, 88, 106, 92, 22, 64, 82, 82, 52, 66, 20, 100, 105, 90, 95,
    91, 98, 109, 72, 121, 106, 107, 108, 100, 87, 58, 109, 134, 99, 108, 101,
    97, 76, 71, 106, 131, 148, 129, 134, 118, 121, 84, 111, 127, 124, 141, 118,
    106, 97, 116, 131, 114, 123, 116, 117, 109, 92, 87, 118, 129, 114, 119, 108,
    104, 95, 130, 113, 128, 125, 138, 91, 115, 130, 133, 136, 8, 41, 62, 55,
    115, 134, 137, 56, 93, 58, 55, 52, 48, 123, 54, 141, 154, 47, 96, 45,
    61, 108, 115, 162, 111, 148, 49, 118, 74, 85, 164, 163, 155, 132, 137, 102,
    78, 117, 164, 163, 134, 115, 68, 89, 141, 116, 143, 162, 69, 106, 135, 160,
    164, 163, 162, 161, 160, 141, 150, 119, 159, 118, 149, 160, -93, -65, -41, 19,
    -29, -5, -57, -85, -37, 7, 23, 47, 47, 27, -1, -33, -29, 15, 39, 63,
    67, 55, 35, -1, 7, -5, 67, 83, 71, 51, 35, 23, -21, 35, 55, 67,
    79, 51, 71, 43, -5, 47, 31, 35, 35, 91, 67, 11, 35, 19, 15, 35,
    67, 59, 75, 63, -21, -53, 3, -69, 59, 63, -61, 19, 0, 10, 9, 8,
    1, 0, 0, 4, 3, 8, 26, 0, 0, 16, -8, -16, 6, 19, 66, 0,
    0, 4, 16, 50, 91, 187, 214, 0, 57, 68, -28, -12, -6, -18, 20, 96,
    32,
];
// END TUNED

static PARAMS: OnceLock<Params> = OnceLock::new();

/// The parameters the engine evaluates with. Rule defaults unless a tuned block
/// has been pasted in above.
pub fn params() -> &'static Params {
    PARAMS.get_or_init(|| {
        let mut p = Params::rules();
        if TUNED.len() == NPARAM {
            p.v.copy_from_slice(&TUNED);
        }
        p
    })
}

/// Game phase in [0, 24]: 24 is the opening/middlegame, 0 a bare endgame.
#[inline]
pub fn phase(pos: &Position) -> i32 {
    material_phase(pos).min(PHASE_MAX)
}

#[inline]
fn material_phase(pos: &Position) -> i32 {
    let mut p = 0;
    for pt in 1..5 {
        p += PHASE[pt] * (pos.bb[piece_index(Color::White, pt) as usize].count_ones() as i32
            + pos.bb[piece_index(Color::Black, pt) as usize].count_ones() as i32);
    }
    p
}

fn side_terms_params(pos: &Position, c: Color, p: &Params, mg: &mut i32, eg: &mut i32) {
    let t = tables();
    let us = c.idx();
    let occ_us = pos.occ[us];
    let occ_all = pos.occ[2];
    let our_pawns = pos.bb[piece_index(c, PAWN) as usize];
    let their_pawns = pos.bb[piece_index(c.flip(), PAWN) as usize];

    // ---- mobility ----
    let mut b = pos.bb[piece_index(c, KNIGHT) as usize];
    while b != 0 {
        let s = pop_lsb(&mut b);
        let mob = (crate::bitboard::tables().knight[s as usize] & !occ_us).count_ones() as i32;
        *mg += p.v[IDX_MOB_MG + KNIGHT] * mob;
        *eg += p.v[IDX_MOB_EG + KNIGHT] * mob;
    }
    let mut b = pos.bb[piece_index(c, BISHOP) as usize];
    while b != 0 {
        let s = pop_lsb(&mut b);
        let mob = (magics::bishop_attacks(s, occ_all) & !occ_us).count_ones() as i32;
        *mg += p.v[IDX_MOB_MG + BISHOP] * mob;
        *eg += p.v[IDX_MOB_EG + BISHOP] * mob;
    }
    let mut b = pos.bb[piece_index(c, ROOK) as usize];
    while b != 0 {
        let s = pop_lsb(&mut b);
        let mob = (magics::rook_attacks(s, occ_all) & !occ_us).count_ones() as i32;
        *mg += p.v[IDX_MOB_MG + ROOK] * mob;
        *eg += p.v[IDX_MOB_EG + ROOK] * mob;
    }
    let mut b = pos.bb[piece_index(c, QUEEN) as usize];
    while b != 0 {
        let s = pop_lsb(&mut b);
        let mob = (magics::queen_attacks(s, occ_all) & !occ_us).count_ones() as i32;
        *mg += p.v[IDX_MOB_MG + QUEEN] * mob;
        *eg += p.v[IDX_MOB_EG + QUEEN] * mob;
    }

    // ---- bishop pair ----
    if pos.bb[piece_index(c, BISHOP) as usize].count_ones() >= 2 {
        *mg += p.v[IDX_BISHOP_MG];
        *eg += p.v[IDX_BISHOP_EG];
    }

    // ---- pawn structure ----
    let mut per_file = [0i32; 8];
    let mut b = our_pawns;
    while b != 0 {
        let s = pop_lsb(&mut b);
        per_file[file_of(s) as usize] += 1;

        // isolated: no friendly pawn on an adjacent file
        if t.adjacent_files[file_of(s) as usize] & !file_bb(file_of(s)) & our_pawns == 0 {
            *mg += p.v[IDX_ISO_MG];
            *eg += p.v[IDX_ISO_EG];
        }

        // passed: no enemy pawn ahead on this or adjacent files
        if t.forward[us][s as usize] & their_pawns == 0 {
            let r = rank_of(s) as usize;
            let rr = if c == Color::White { r } else { 7 - r };
            *mg += p.v[IDX_PASSED_MG + rr];
            *eg += p.v[IDX_PASSED_EG + rr];
        }
    }
    for f in 0..8 {
        if per_file[f] > 1 {
            let extra = per_file[f] - 1;
            *mg += p.v[IDX_DBL_MG] * extra;
            *eg += p.v[IDX_DBL_EG] * extra;
        }
    }

    // ---- king safety (pawn shield + enemy pieces near the king, mg only) ----
    let ksq = pos.king_sq[us];
    let area = t.shield[us][ksq as usize];
    let shield = (area & our_pawns).count_ones() as i32;
    *mg += p.v[IDX_SHIELD_MG] * shield;
    let near = crate::bitboard::tables().king[ksq as usize];
    let attackers = (near & pos.occ[us ^ 1]).count_ones() as i32;
    *mg += p.v[IDX_ATTACKER_MG] * attackers;
}

/// Handcrafted evaluation with explicit parameters (used by the tuner).
/// Returns centipawns relative to the side to move, pawn ≈ 82–94 as tuned.
pub fn evaluate_hce(pos: &Position, p: &Params) -> i32 {
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];

    for c in [Color::White, Color::Black] {
        let ci = c.idx();
        for pt in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let mut b = pos.bb[piece_index(c, pt) as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                let idx = if c == Color::White {
                    s as usize
                } else {
                    (s ^ 56) as usize
                };
                mg[ci] += p.v[IDX_MAT_MG + pt] + p.v[IDX_PST_MG + pt * 64 + idx];
                eg[ci] += p.v[IDX_MAT_EG + pt] + p.v[IDX_PST_EG + pt * 64 + idx];
            }
        }
        side_terms_params(pos, c, p, &mut mg[ci], &mut eg[ci]);
    }

    let ph = phase(pos);
    let base = ((mg[0] - mg[1]) * ph + (eg[0] - eg[1]) * (PHASE_MAX - ph)) / PHASE_MAX;
    let signed = if pos.stm == Color::White { base } else { -base };
    signed + p.v[IDX_TEMPO]
}

/// The evaluation backend selected for one search.  Version A uses SF18
/// (SF15 stays as the control); Version B uses Patricia.
#[derive(Clone)]
pub enum EvalCore {
    Sf15(Arc<crate::nnue::Nnue>),
    Screlu(Arc<crate::screlu::ScreluNet>),
    V5(Arc<crate::v5::V5Net>),
    Chromat(Arc<crate::chromatique::ChromatNet>),
    #[cfg(feature = "eval-sf18")]
    Sf18(Arc<nnue_rs::Network>),
    Patricia(Arc<crate::patricia::PatriciaNets>),
}

/// Snapshot the active backend once per search.  Patricia takes precedence
/// when both are loaded so the Version B binary can embed its nets and be
/// self-contained without changing the default SF15 build.
pub fn snapshot() -> Option<EvalCore> {
    if let Some(p) = crate::patricia::snapshot() {
        return Some(EvalCore::Patricia(p));
    }
    if let Some(n) = crate::v5::snapshot() {
        return Some(EvalCore::V5(n));
    }
    #[cfg(feature = "eval-sf18")]
    if let Some(n) = crate::sf18::snapshot() {
        return Some(EvalCore::Sf18(n));
    }
    if let Some(n) = crate::screlu::snapshot() {
        return Some(EvalCore::Screlu(n));
    }
    #[cfg(feature = "embed-net")]
    if let Some(n) = crate::chromatique::snapshot() {
        return Some(EvalCore::Chromat(n));
    }
    crate::nnue::snapshot().map(EvalCore::Sf15)
}

pub fn evaluate(pos: &mut Position) -> i32 {
    // M3: once a net is loaded, it replaces the handcrafted evaluation. The
    // handcrafted path stays as the fallback (and as a control for A/B matches).
    if let Some(v) = crate::patricia::try_evaluate(pos) {
        return v;
    }
    if let Some(v) = crate::v5::try_evaluate(pos) {
        return v;
    }
    #[cfg(feature = "eval-sf18")]
    if let Some(v) = crate::sf18::try_evaluate(pos) {
        return v;
    }
    if let Some(v) = crate::screlu::try_evaluate(pos) {
        return v;
    }
    #[cfg(feature = "embed-net")]
    if let Some(v) = crate::chromatique::try_evaluate(pos) {
        return v;
    }
    if let Some(v) = crate::nnue::try_evaluate(pos) {
        return v;
    }
    evaluate_hce(pos, params())
}

#[inline]
pub fn evaluate_with(pos: &mut Position, net: Option<&EvalCore>) -> i32 {
    evaluate_with_finny(pos, net, None, None)
}

#[inline]
pub fn evaluate_with_finny(
    pos: &mut Position,
    net: Option<&EvalCore>,
    finny: Option<&mut crate::nnue::FinnyTable>,
    screlu_finny: Option<&mut crate::screlu::ScreluFinny>,
) -> i32 {
    match net {
        Some(EvalCore::V5(n)) => {
            if let Some(ft) = screlu_finny {
                let v5f = ft.v5.get_or_insert_with(|| Box::new(crate::v5::V5Finny::new()));
                n.evaluate_with_finny(pos, v5f)
            } else {
                let mut tmp = crate::v5::V5Finny::new();
                n.evaluate_with_finny(pos, &mut tmp)
            }
        }
        Some(EvalCore::Screlu(n)) => crate::screlu::try_evaluate_with_finny(pos, n, screlu_finny),
        Some(EvalCore::Sf15(n)) => crate::nnue::try_evaluate_with_finny(pos, n, finny),
        #[cfg(feature = "eval-sf18")]
        Some(EvalCore::Sf18(n)) => crate::sf18::try_evaluate_with(pos, n),
        Some(EvalCore::Patricia(n)) => crate::patricia::try_evaluate_with(pos, n),
        Some(EvalCore::Chromat(n)) => crate::chromatique::try_evaluate_with(pos, n),
        None => evaluate_hce(pos, params()),
    }
}
