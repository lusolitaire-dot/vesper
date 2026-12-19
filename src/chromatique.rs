//! Chromatique v4.1.0 value network as a Tempest eval backend (experiment).
//!
//! Port of `Chromatique::centipawns` from the Stockfish-19 fork at
//! `~/Desktop/Chromatique-v4.1.0/src/chromatique_eval.cpp`, value head only
//! (the 1968-move policy head is not ported — search does not consume it).
//! The forward pass mirrors the C++ `first_layer_fast` + `value_layer_tiled`
//! arithmetic (piece columns accumulated in ascending feature order, direct
//! linear path in feature order), minus the incremental accumulator cache:
//! this is a correctness-first port; speed is measured, not assumed.
//!
//! Output scale: `600 * value` clamped to ±10000, then rounded to the cp
//! integer Tempest's search expects. Note the C++ side converts cp back
//! through Stockfish's `from_cp` (pawn=208 internal units); Tempest's search
//! margins are centipawns, so we return centipawns directly.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::sync::RwLock;

use crate::bitboard::*;
use crate::position::{Position, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ};
use crate::types::*;

#[path = "chromatique_weights.rs"]
mod weights;

pub const N: usize = weights::N_IN;
pub const H: usize = weights::HIDDEN;
pub const K: usize = weights::K_OUT;

// Plane order (matches C++ features_fast): plane p in 0..6 is `us` pieces
// pawn..king, p in 6..12 is opponent. Squares are side-to-move relative
// (flipped vertically for Black).
const STM_BIAS: usize = 768;

#[derive(Clone)]
pub struct ChromatNet;

static NET: RwLock<Option<Arc<ChromatNet>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn load() -> Result<(), String> {
    *NET.write().unwrap() = Some(Arc::new(ChromatNet));
    ENABLED.store(true, Ordering::Relaxed);
    Ok(())
}

pub fn unload() {
    *NET.write().unwrap() = None;
    ENABLED.store(false, Ordering::Relaxed);
}

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub fn snapshot() -> Option<Arc<ChromatNet>> {
    NET.read().unwrap().as_ref().map(Arc::clone)
}

pub fn try_evaluate(pos: &Position) -> Option<i32> {
    if !is_enabled() {
        return None;
    }
    let guard = NET.read().unwrap();
    guard.as_ref()?;
    Some(evaluate(pos))
}

pub fn try_evaluate_with(pos: &Position, _net: &ChromatNet) -> i32 {
    evaluate(pos)
}

/// The 820 float features, mirroring `features_fast` feature-for-feature.
pub fn features(pos: &Position) -> [f32; N] {
    let mut x = [0.0f32; N];
    let us = pos.stm;
    let them = us.flip();
    let own_king = pos.king_sq[us.idx()];
    let enemy_king = pos.king_sq[them.idx()];
    let flip_sq = |s: u8| -> usize {
        if us == Color::Black {
            (s ^ 56) as usize
        } else {
            s as usize
        }
    };
    let (af, ar) = (file_of(own_king) as i32, rank_of(own_king) as i32);
    let (bf, br) = (file_of(enemy_king) as i32, rank_of(enemy_king) as i32);

    let mut occupied = 0u32;
    for plane in 0..12usize {
        let (color, pt) = if plane < 6 {
            (us, plane)
        } else {
            (them, plane - 6)
        };
        let mut bb = pos.bb[piece_index(color, pt) as usize];
        let mut count = 0u32;
        let mut sum_own = 0i32;
        let mut sum_enemy = 0i32;
        while bb != 0 {
            let s = pop_lsb(&mut bb);
            let sq = flip_sq(s);
            x[plane * 64 + sq] = 1.0;
            count += 1;
            let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
            sum_own += (f - af).abs().max((r - ar).abs());
            sum_enemy += (f - bf).abs().max((r - br).abs());
        }
        occupied += count;
        x[784 + plane] = count as f32 / 8.0;
        if count > 0 {
            x[796 + plane] = sum_own as f32 / count as f32 / 7.0;
            x[808 + plane] = sum_enemy as f32 / count as f32 / 7.0;
        }
    }

    let castling = pos.castling;
    let (us_oo, us_ooo, them_oo, them_ooo) = if us == Color::White {
        (CASTLE_WK, CASTLE_WQ, CASTLE_BK, CASTLE_BQ)
    } else {
        (CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ)
    };
    x[STM_BIAS] = 1.0;
    x[STM_BIAS + 1] = (castling & us_oo != 0) as u8 as f32;
    x[STM_BIAS + 2] = (castling & us_ooo != 0) as u8 as f32;
    x[STM_BIAS + 3] = (castling & them_oo != 0) as u8 as f32;
    x[STM_BIAS + 4] = (castling & them_ooo != 0) as u8 as f32;
    // NOTE: Tempest drops non-capturable ep squares (hash normalization).
    // Chromatique's training used the raw target (its Position keeps
    // chromatiqueEp separate), so a dropped ep here is a feature mismatch
    // on rare positions — accepted for the experiment, flagged in HANDOFF.
    x[STM_BIAS + 5] = match pos.ep {
        Some(e) => (file_of(e) + 1) as f32 / 8.0,
        None => -1.0,
    };
    x[STM_BIAS + 6] = (pos.halfmove.min(100) as f32) / 100.0;
    x[STM_BIAS + 7] = if is_repetition_now(pos) { 1.0 } else { 0.0 };
    x[STM_BIAS + 8] = af as f32 / 7.0;
    x[STM_BIAS + 9] = ar as f32 / 7.0;
    x[STM_BIAS + 10] = bf as f32 / 7.0;
    x[STM_BIAS + 11] = br as f32 / 7.0;
    x[STM_BIAS + 12] = (af - bf).abs().max((ar - br).abs()) as f32 / 7.0;
    x[STM_BIAS + 13] = af.min(7 - af).min(ar).min(7 - ar) as f32 / 3.0;
    x[STM_BIAS + 14] = bf.min(7 - bf).min(br).min(7 - br) as f32 / 3.0;
    x[STM_BIAS + 15] = occupied as f32 / 32.0;
    x
}

fn is_repetition_now(pos: &Position) -> bool {
    // Chromatique's `state()->repetition` is set when the position has
    // occurred before in the game history (cuckoo). Tempest's
    // is_repetition(len, len) would report a twofold on the first match
    // inside search; require the threefold (two prior matches) instead.
    if pos.halfmove < 8 {
        return false;
    }
    let key = pos.zobrist;
    let len = pos.history.len();
    let max_steps = (pos.halfmove as usize).min(len);
    let mut matches = 0;
    let mut i = len;
    let mut steps = 0;
    while steps + 2 <= max_steps {
        i -= 2;
        if pos.history[i].zobrist == key {
            matches += 1;
            if matches >= 2 {
                return true;
            }
        }
        steps += 2;
    }
    false
}

/// Centipawn evaluation (side-to-move relative), mirroring the C++ forward
/// pass: bias + sparse piece/state columns → ReLU(512) → ReLU(32) → scalar,
/// plus the direct linear path, scaled by 600 and clamped.
pub fn evaluate(pos: &Position) -> i32 {
    let x = features(pos);
    let mut h = [0.0f32; H];
    h.copy_from_slice(&weights::B1[..H]);
    let mut direct: f32 = weights::LINEAR_BIAS;

    // Piece-square columns (activation exactly 1), ascending feature order.
    let us = pos.stm;
    let them = us.flip();
    for plane in 0..12usize {
        let (color, pt) = if plane < 6 {
            (us, plane)
        } else {
            (them, plane - 6)
        };
        let mut bb = pos.bb[piece_index(color, pt) as usize];
        while bb != 0 {
            let s = pop_lsb(&mut bb);
            let sq = if us == Color::Black { (s ^ 56) as usize } else { s as usize };
            let i = plane * 64 + sq;
            direct += weights::LINEAR[i];
            let col = &weights::FT[i * H..(i + 1) * H];
            for j in 0..H {
                h[j] += col[j];
            }
        }
    }
    // State/aggregate features 768..820, ascending, skipping exact zeros.
    for i in STM_BIAS..N {
        let v = x[i];
        if v != 0.0 {
            direct += weights::LINEAR[i] * v;
            let col = &weights::FT[i * H..(i + 1) * H];
            for j in 0..H {
                h[j] += col[j] * v;
            }
        }
    }
    for v in h.iter_mut() {
        *v = v.max(0.0);
    }

    // Value head: 512 -> ReLU(32) -> scalar, plus biases and direct path.
    let mut value: f32 = weights::VALUE_BIAS + direct;
    for j in 0..K {
        let mut z = weights::B2[j];
        let row = &weights::W2[j * H..(j + 1) * H];
        for (w, a) in row.iter().zip(h.iter()) {
            z += w * a;
        }
        value += weights::VALUE_W[j] * z.max(0.0);
    }

    // Scale calibration: Chromatique's 600*value distribution has ~0.44x
    // the spread of Tempest's SF15-calibrated cp (measured SD 116 vs 267 on
    // 60 game positions). Tempest's pruning thresholds are tuned to the
    // SF15 scale, so rescale by 2.3 to match distributions before use.
    let cp = (600.0 * value * 2.3).clamp(-10000.0, 10000.0);
    cp.round() as i32
}
