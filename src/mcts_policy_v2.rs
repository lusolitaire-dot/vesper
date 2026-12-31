//! Alnitak `Pairwise -> SelectAffine` direct per-move policy network (`AlnitakPolV2`).
//!
//! Format (`ALNP0002`, parameterized by `hl` — e.g. `512`, `1024`, `2048`):
//!   - Header (32 bytes): `ALNP0002`, `hl: u32`, `num_moves: u32` (1858), `qa: u32` (255),
//!     `qb: u32` (64), `0: u32`, `0: u32`.
//!   - `l0_w`: `[768 * hl]` `i16` LE (scaled by `QA = 255`)
//!   - `l0_b`: `[hl]` `i16` LE (scaled by `QA = 255`)
//!   - `l1_w`: `[1858 * (hl / 2)]` `i8` (scaled by `QB = 64`)
//!   - `l1_b`: `[1858]` `f32` LE
//!
//! Features (768): STM-perspective, vertically flipped when Black to move (`flip = 0x38`).
//! No horizontal flip so canonical Lc0 1858 move indices map 1:1, with castling read as
//! king-takes-rook (`e1h1`/`e1a1`). Evaluated via ARM64 NEON `vdotq_s32` (`sdot`) over legal moves only.

use crate::mcts_policy_v2_map::{MOVE_TO_IDX, NUM_POLICY_MOVES, UNDERPROMO_TO_IDX};
use crate::position::Position;
use crate::types::*;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"ALNP0002";
pub const INPUT_SIZE: usize = 768;
pub const HEADER_BYTES: usize = 32;
pub const MAX_PAIR: usize = 1024; // supports up to hl = 2048

pub struct MctsPolicyV2 {
    pub hl: usize,
    pub pair_len: usize, // hl / 2
    pub qa: i32,
    pub qb: i32,
    pub l1_inv: f32,
    pub l0_w: Box<[i16]>,
    pub l0_b: Box<[i16]>,
    pub l1_w: Box<[i8]>,
    pub l1_b: Box<[f32]>,
}

impl MctsPolicyV2 {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if raw.len() < HEADER_BYTES || &raw[0..8] != MAGIC {
            return Err(format!("{}: invalid ALNP0002 magic/header", path.display()));
        }
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let hl = u32_at(8) as usize;
        let num_moves = u32_at(12) as usize;
        let qa = u32_at(16) as i32;
        let qb = u32_at(20) as i32;
        if hl == 0 || hl % 32 != 0 || hl / 2 > MAX_PAIR {
            return Err(format!("{}: unsupported hl={hl} (must be multiple of 32, <= 2048)", path.display()));
        }
        if num_moves != NUM_POLICY_MOVES {
            return Err(format!("{}: expected num_moves={NUM_POLICY_MOVES}, got {num_moves}", path.display()));
        }
        let pair_len = hl / 2;
        let expected = HEADER_BYTES
            + (INPUT_SIZE * hl + hl) * 2
            + NUM_POLICY_MOVES * pair_len
            + NUM_POLICY_MOVES * 4;
        if raw.len() != expected {
            return Err(format!("{}: size mismatch {} != {expected}", path.display(), raw.len()));
        }

        let mut off = HEADER_BYTES;
        let mut l0_w = Vec::with_capacity(INPUT_SIZE * hl);
        for _ in 0..(INPUT_SIZE * hl) {
            l0_w.push(i16::from_le_bytes([raw[off], raw[off + 1]]));
            off += 2;
        }
        let mut l0_b = Vec::with_capacity(hl);
        for _ in 0..hl {
            l0_b.push(i16::from_le_bytes([raw[off], raw[off + 1]]));
            off += 2;
        }
        let mut l1_w = Vec::with_capacity(NUM_POLICY_MOVES * pair_len);
        for _ in 0..(NUM_POLICY_MOVES * pair_len) {
            l1_w.push(raw[off] as i8);
            off += 1;
        }
        let mut l1_b = Vec::with_capacity(NUM_POLICY_MOVES);
        for _ in 0..NUM_POLICY_MOVES {
            l1_b.push(f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
            off += 4;
        }

        Ok(MctsPolicyV2 {
            hl,
            pair_len,
            qa,
            qb,
            l1_inv: 1.0 / (127.0 * qb as f32),
            l0_w: l0_w.into_boxed_slice(),
            l0_b: l0_b.into_boxed_slice(),
            l1_w: l1_w.into_boxed_slice(),
            l1_b: l1_b.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn move_to_idx(m: Move, flip: u8) -> usize {
        let from_sq = (m.from() ^ flip) as usize;
        let mut to_sq = (m.to() ^ flip) as usize;
        // Lc0 training data stores castling as king-takes-rook (e1h1 / e1a1).
        if m.is_castle() {
            let rook_file = if (to_sq & 7) > (from_sq & 7) { 7 } else { 0 };
            to_sq = (to_sq & !7) | rook_file;
        }
        if m.is_promo() {
            let p = m.promo_pt();
            // Lc0 1858 map: knight promotions use the plain from-to index (code 0);
            // the 1792..1857 block holds rook (code 1), bishop (code 2), queen (code 3).
            if p == QUEEN || p == BISHOP || p == ROOK {
                let pr = match p {
                    ROOK => 0,
                    BISHOP => 1,
                    _ => 2, // QUEEN
                };
                let idx = UNDERPROMO_TO_IDX[(from_sq & 7) * 24 + (to_sq & 7) * 3 + pr];
                if idx != 0xFFFF {
                    return idx as usize;
                }
            }
        }
        let idx = MOVE_TO_IDX[from_sq * 64 + to_sq];
        debug_assert!(idx != 0xFFFF, "unmapped move {from_sq}->{to_sq}");
        idx as usize
    }

    /// Compute quantized pairwise hidden vector `pw[0..self.pair_len]` for `pos`.
    pub fn encode_hidden(&self, pos: &Position, pw_out: &mut [i8; MAX_PAIR]) {
        let stm = pos.stm;
        let flip: u8 = if stm == Color::Black { 0x38 } else { 0 };
        let hl = self.hl;
        let pair_len = self.pair_len;

        let mut acc = [0i16; MAX_PAIR * 2];
        acc[..hl].copy_from_slice(&self.l0_b);

        let mut occ = pos.occ[2];
        while occ != 0 {
            let sq = occ.trailing_zeros() as u8;
            occ &= occ - 1;
            let pc = pos.board[sq as usize];
            let pt = piece_type(pc);
            let is_opp = usize::from(piece_color(pc) != stm);
            let feat = is_opp * 384 + pt * 64 + (sq ^ flip) as usize;
            let row = &self.l0_w[feat * hl..(feat + 1) * hl];
            add_i16_slice(&mut acc[..hl], row);
        }

        pairwise_quant(&acc[..pair_len], &acc[pair_len..hl], &mut pw_out[..pair_len], self.qa);
    }

    /// Score all `moves` in one pass, writing raw logits to `out[..moves.len()]`.
    pub fn eval_moves(&self, pos: &Position, moves: &[Move], out: &mut [f32]) {
        let flip: u8 = if pos.stm == Color::Black { 0x38 } else { 0 };
        let mut pw = [0i8; MAX_PAIR];
        self.encode_hidden(pos, &mut pw);
        let pair_len = self.pair_len;
        let pw_sl = &pw[..pair_len];
        let l1_inv = self.l1_inv;

        for (i, &m) in moves.iter().enumerate() {
            let idx = Self::move_to_idx(m, flip);
            let w = &self.l1_w[idx * pair_len..(idx + 1) * pair_len];
            let dot = dot_i8(pw_sl, w);
            out[i] = (dot as f32) * l1_inv + self.l1_b[idx];
        }
    }
}

#[inline]
fn add_i16_slice(acc: &mut [i16], row: &[i16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let n = acc.len();
        let mut j = 0usize;
        while j + 16 <= n {
            let a0 = vld1q_s16(ap.add(j));
            let a1 = vld1q_s16(ap.add(j + 8));
            vst1q_s16(ap.add(j), vaddq_s16(a0, vld1q_s16(rp.add(j))));
            vst1q_s16(ap.add(j + 8), vaddq_s16(a1, vld1q_s16(rp.add(j + 8))));
            j += 16;
        }
        while j < n {
            *ap.add(j) = (*ap.add(j)).wrapping_add(*rp.add(j));
            j += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (a, &r) in acc.iter_mut().zip(row.iter()) {
        *a = a.wrapping_add(r);
    }
}

#[inline]
fn pairwise_quant(a: &[i16], b: &[i16], out: &mut [i8], qa: i32) {
    let n = a.len();
    for i in 0..n {
        let va = (a[i] as i32).clamp(0, qa);
        let vb = (b[i] as i32).clamp(0, qa);
        // (255 * 255) >> 9 = 127
        out[i] = ((va * vb) >> 9).min(127) as i8;
    }
}

#[inline]
fn dot_i8(x: &[i8], w: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let n = x.len();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut j = 0usize;
        while j + 32 <= n {
            acc0 = vdotq_s32(acc0, vld1q_s8(xp.add(j)), vld1q_s8(wp.add(j)));
            acc1 = vdotq_s32(acc1, vld1q_s8(xp.add(j + 16)), vld1q_s8(wp.add(j + 16)));
            j += 32;
        }
        let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
        while j < n {
            sum += (*xp.add(j) as i32) * (*wp.add(j) as i32);
            j += 1;
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    x.iter().zip(w.iter()).map(|(&a, &b)| (a as i32) * (b as i32)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::MoveList;

    #[test]
    fn alnitak_pol_v2_parity_if_configured() {
        let Ok(path) = std::env::var("ALNITAK_POL_V2_PARITY_BIN") else {
            return;
        };
        let net = MctsPolicyV2::load(Path::new(&path)).unwrap();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "2kr1b1r/ppp1pppp/2n2n2/3pP3/3P4/2N2N2/PPP2PPP/R1BQKB1R b KQ - 0 6",
            "3r2k1/2P2ppp/1K6/8/8/8/5PPP/3R4 w - - 0 1",
        ];
        for (fi, fen) in fens.iter().enumerate() {
            let pos = Position::from_fen(fen);
            let mut ml = MoveList::new();
            let in_chk = pos.in_check(pos.stm);
            if in_chk {
                pos.generate_evasions(&mut ml);
            } else {
                pos.generate_pseudo(&mut ml);
            }
            let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
            let mut moves = Vec::new();
            for i in 0..ml.len {
                let m = ml.get(i);
                if pos.is_legal_fast(m, pinned, in_chk) {
                    moves.push(m);
                }
            }
            let mut logits = vec![0.0f32; moves.len()];
            net.eval_moves(&pos, &moves, &mut logits);
            for (m, &lg) in moves.iter().zip(logits.iter()) {
                println!("POL_V2_PARITY {fi} {} {lg:.6}", m.to_uci());
            }
        }
    }
}
