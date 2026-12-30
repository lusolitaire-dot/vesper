//! Alnitak MCTS-Native WDL Value Network (`AlnitakValV1`).
//!
//! Architecture:
//!   `(768 * 10hm -> 512) x 2 -> Pairwise (512 i8) -> 8 buckets x (32 SCReLU -> 32 SCReLU -> 3 WDL)`
//!
//! Designed specifically for CPU PUCT-MCTS leaf evaluation:
//! - Trained on *unfiltered* positions (captures, checks, promotions, sacrifices, and quiet
//!   positions) so 0-ply leaves handle hanging pieces & mid-exchange tactics without QSearch.
//! - Direct 3-head WDL `[Loss, Draw, Win]` output eliminates arbitrary `cp -> sigmoid` scaling
//!   and enables calibrated draw-contempt / dynamic play.
//! - 512-wide pairwise FT (~7.66 MB total) refreshes ~2x faster than `v6-1024` at MCTS leaves
//!   via a compact per-thread Finny king-bucket cache + ARM64 NEON `sdot` L1 kernel.

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const MAGIC: &[u8; 8] = b"ALNV0001";
pub const INPUT_BUCKETS: usize = 10;
pub const INPUT_SIZE: usize = 768 * INPUT_BUCKETS; // 7680
pub const HL: usize = 512;
pub const PAIR_HALF: usize = HL / 2; // 256
pub const L1_IN: usize = HL; // 256 stm + 256 ntm = 512
pub const L1_OUT: usize = 32;
pub const L2_OUT: usize = 32;
pub const L3_OUT: usize = 3; // [Loss, Draw, Win]
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
/// Pairwise output is `(clamp(a,0,255) * clamp(b,0,255)) >> 9` in `[0..127]`.
/// `L1_INV` maps `sum(w_i8 * x_i8)` back to real units (`(a/255)*(b/255)*w`).
pub const L1_INV: f32 = 1.0 / (127.0 * (QB as f32));

pub const HEADER_BYTES: usize = 32;
pub const FT_BYTES: usize = (INPUT_SIZE * HL + HL) * 2;
pub const HEAD_BUCKET_BYTES: usize =
    L1_OUT * L1_IN + L1_OUT * 4 + L2_OUT * L1_OUT * 4 + L2_OUT * 4 + L3_OUT * L2_OUT * 4 + L3_OUT * 4;
pub const TOTAL_BYTES: usize = HEADER_BYTES + FT_BYTES + OUTPUT_BUCKETS * HEAD_BUCKET_BYTES;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

const fn make_bucket_table() -> [usize; 64] {
    let file_map = [0usize, 1, 2, 3, 3, 2, 1, 0];
    let mut t = [0usize; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = BUCKET_LAYOUT[(sq / 8) * 4 + file_map[sq % 8]];
        sq += 1;
    }
    t
}

const BUCKET_TABLE: [usize; 64] = make_bucket_table();

static GENERATION: AtomicU64 = AtomicU64::new(1);
static ACTIVE_NET: RwLock<Option<Arc<MctsValueNet>>> = RwLock::new(None);

#[repr(C, align(64))]
#[derive(Clone)]
struct HeadBucket {
    l1_w: [[i8; L1_IN]; L1_OUT],
    l1_b: [f32; L1_OUT],
    l2_w: [[f32; L1_OUT]; L2_OUT],
    l2_b: [f32; L2_OUT],
    l3_w: [[f32; L2_OUT]; L3_OUT],
    l3_b: [f32; L3_OUT],
}

pub struct MctsValueNet {
    ft_w: Box<[i16]>, // [INPUT_SIZE * HL]
    ft_b: [i16; HL],
    heads: Box<[HeadBucket; OUTPUT_BUCKETS]>,
    generation: u64,
}

#[repr(C, align(64))]
#[derive(Clone)]
struct FinnySlot {
    acc: [i16; HL],
    bb: [Bitboard; 12],
    generation: u64,
}

impl FinnySlot {
    fn empty() -> Self {
        Self {
            acc: [0; HL],
            bb: [0; 12],
            generation: u64::MAX,
        }
    }
}

/// Persistent per-thread Finny king-bucket cache for `MctsValueNet` (~40 KB).
pub struct MctsValFinny {
    entries: Box<[[FinnySlot; INPUT_BUCKETS * 2]; 2]>,
}

impl MctsValFinny {
    pub fn new() -> Self {
        let mut persps: Vec<[FinnySlot; INPUT_BUCKETS * 2]> = Vec::with_capacity(2);
        for _ in 0..2 {
            let slot_vec: Vec<FinnySlot> =
                (0..INPUT_BUCKETS * 2).map(|_| FinnySlot::empty()).collect();
            let arr: [FinnySlot; INPUT_BUCKETS * 2] =
                slot_vec.try_into().unwrap_or_else(|_| unreachable!());
            persps.push(arr);
        }
        let boxed: Box<[[FinnySlot; INPUT_BUCKETS * 2]; 2]> =
            persps.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!());
        Self { entries: boxed }
    }

    pub fn clear(&mut self) {
        for p in 0..2 {
            for s in 0..(INPUT_BUCKETS * 2) {
                self.entries[p][s].generation = u64::MAX;
            }
        }
    }
}

impl Default for MctsValFinny {
    fn default() -> Self {
        Self::new()
    }
}

impl MctsValueNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != TOTAL_BYTES {
            return Err(format!(
                "alnitak value net size mismatch: got {}, expected {}",
                bytes.len(),
                TOTAL_BYTES
            ));
        }
        if &bytes[0..8] != MAGIC {
            return Err("alnitak value net bad magic (expected ALNV0001)".into());
        }
        let r_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        let hl = r_u32(8) as usize;
        let l1 = r_u32(12) as usize;
        let l2 = r_u32(16) as usize;
        let buckets = r_u32(20) as usize;
        let qa = r_u32(24) as i32;
        let qb = r_u32(28) as i32;
        if hl != HL || l1 != L1_OUT || l2 != L2_OUT || buckets != OUTPUT_BUCKETS || qa != QA || qb != QB {
            return Err(format!(
                "alnitak value net header mismatch: hl={hl} l1={l1} l2={l2} buckets={buckets} qa={qa} qb={qb}"
            ));
        }

        let mut off = HEADER_BYTES;
        let ft_n = INPUT_SIZE * HL;
        let mut ft_w = vec![0i16; ft_n].into_boxed_slice();
        for x in ft_w.iter_mut() {
            *x = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }
        let mut ft_b = [0i16; HL];
        for x in ft_b.iter_mut() {
            *x = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
            off += 2;
        }

        let r_f32 = |o: &mut usize| -> f32 {
            let v = f32::from_le_bytes(bytes[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };

        let mut heads_vec = Vec::with_capacity(OUTPUT_BUCKETS);
        for _ in 0..OUTPUT_BUCKETS {
            let mut h = HeadBucket {
                l1_w: [[0i8; L1_IN]; L1_OUT],
                l1_b: [0.0; L1_OUT],
                l2_w: [[0.0; L1_OUT]; L2_OUT],
                l2_b: [0.0; L2_OUT],
                l3_w: [[0.0; L2_OUT]; L3_OUT],
                l3_b: [0.0; L3_OUT],
            };
            for o in 0..L1_OUT {
                for i in 0..L1_IN {
                    h.l1_w[o][i] = bytes[off] as i8;
                    off += 1;
                }
            }
            for o in 0..L1_OUT {
                h.l1_b[o] = r_f32(&mut off);
            }
            for o in 0..L2_OUT {
                for i in 0..L1_OUT {
                    h.l2_w[o][i] = r_f32(&mut off);
                }
            }
            for o in 0..L2_OUT {
                h.l2_b[o] = r_f32(&mut off);
            }
            for o in 0..L3_OUT {
                for i in 0..L2_OUT {
                    h.l3_w[o][i] = r_f32(&mut off);
                }
            }
            for o in 0..L3_OUT {
                h.l3_b[o] = r_f32(&mut off);
            }
            heads_vec.push(h);
        }
        debug_assert_eq!(off, TOTAL_BYTES);
        let heads: Box<[HeadBucket; OUTPUT_BUCKETS]> = heads_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());

        let generation = GENERATION.fetch_add(1, Ordering::Relaxed);
        Ok(MctsValueNet {
            ft_w,
            ft_b,
            heads,
            generation,
        })
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    #[inline]
    fn refresh_perspective<'a>(
        &self,
        pos: &Position,
        persp: usize,
        finny: &'a mut MctsValFinny,
    ) -> &'a [i16; HL] {
        let ksq = pos.king_sq[persp] as usize;
        let ok = ksq ^ (persp * 56);
        let flip = if (ok & 7) > 3 { 7usize } else { 0usize };
        let bkt = BUCKET_TABLE[ok];
        let slot_idx = bkt * 2 + usize::from(flip != 0);
        let entry = &mut finny.entries[persp][slot_idx];
        let p_xor = (persp * 56) ^ flip;
        let bkt_base = bkt * 768;

        let mut add_idx = [0usize; 32];
        let mut sub_idx = [0usize; 32];
        let mut n_add = 0usize;
        let mut n_sub = 0usize;

        if entry.generation != self.generation {
            entry.acc.copy_from_slice(&self.ft_b);
            entry.bb = [0; 12];
            entry.generation = self.generation;
        }

        for pc in 0..12usize {
            let new_bb = pos.bb[pc];
            let old_bb = entry.bb[pc];
            if new_bb == old_bb {
                continue;
            }
            let c_idx = pc / 6;
            let pt = pc % 6;
            let them = usize::from(c_idx != persp);
            let base = bkt_base + them * 384 + pt * 64;

            let mut added = new_bb & !old_bb;
            while added != 0 {
                let sq = pop_lsb(&mut added) as usize;
                add_idx[n_add] = base + (sq ^ p_xor);
                n_add += 1;
            }
            let mut removed = old_bb & !new_bb;
            while removed != 0 {
                let sq = pop_lsb(&mut removed) as usize;
                sub_idx[n_sub] = base + (sq ^ p_xor);
                n_sub += 1;
            }
            entry.bb[pc] = new_bb;
        }

        if n_add > 0 || n_sub > 0 {
            apply_ft_deltas(&mut entry.acc, &self.ft_w, &add_idx[..n_add], &sub_idx[..n_sub]);
        }
        &entry.acc
    }

    /// Evaluate position from STM perspective, returning raw WDL logits `[Loss, Draw, Win]`.
    pub fn evaluate_logits(&self, pos: &Position, finny: &mut MctsValFinny) -> [f32; 3] {
        let stm = pos.stm.idx();
        let ntm = stm ^ 1;
        let pieces = pos.occ[2].count_ones() as usize;
        let bkt = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);

        let mut x = [0i8; L1_IN];
        {
            let acc_stm = self.refresh_perspective(pos, stm, finny);
            pairwise_quant_256(acc_stm, &mut x[0..PAIR_HALF]);
        }
        {
            let acc_ntm = self.refresh_perspective(pos, ntm, finny);
            pairwise_quant_256(acc_ntm, &mut x[PAIR_HALF..L1_IN]);
        }

        let head = &self.heads[bkt];
        eval_head(head, &x)
    }

    /// Evaluate position from STM perspective, returning `(p_win, p_draw, p_loss)` probabilities.
    #[inline]
    pub fn evaluate_wdl(&self, pos: &Position, finny: &mut MctsValFinny) -> (f32, f32, f32) {
        let logits = self.evaluate_logits(pos, finny);
        let m = logits[0].max(logits[1]).max(logits[2]);
        let el = (logits[0] - m).exp();
        let ed = (logits[1] - m).exp();
        let ew = (logits[2] - m).exp();
        let inv = 1.0 / (el + ed + ew);
        (ew * inv, ed * inv, el * inv)
    }

    /// Expected score in `[0.0, 1.0]` with optional draw contempt (`draw_val = 0.5` neutral),
    /// plus 50-move damping matching Vesper's static eval damping.
    #[inline]
    pub fn evaluate_q(&self, pos: &Position, finny: &mut MctsValFinny, draw_val: f32) -> f32 {
        let (pw, pd, _pl) = self.evaluate_wdl(pos, finny);
        let mut q = pw + draw_val * pd;
        if pos.halfmove > 20 {
            let factor = (200 - pos.halfmove.min(200) as i32) as f32 * (1.0 / 200.0);
            q = 0.5 + (q - 0.5) * factor;
        }
        q.clamp(0.0, 1.0)
    }
}

#[inline]
fn apply_ft_deltas(acc: &mut [i16; HL], ft_w: &[i16], add_idx: &[usize], sub_idx: &[usize]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ap = acc.as_mut_ptr();
        let wp = ft_w.as_ptr();
        let mut j = 0usize;
        while j < HL {
            let mut v0 = vld1q_s16(ap.add(j));
            let mut v1 = vld1q_s16(ap.add(j + 8));
            let mut v2 = vld1q_s16(ap.add(j + 16));
            let mut v3 = vld1q_s16(ap.add(j + 24));
            for &f in add_idx {
                let rp = wp.add(f * HL + j);
                v0 = vaddq_s16(v0, vld1q_s16(rp));
                v1 = vaddq_s16(v1, vld1q_s16(rp.add(8)));
                v2 = vaddq_s16(v2, vld1q_s16(rp.add(16)));
                v3 = vaddq_s16(v3, vld1q_s16(rp.add(24)));
            }
            for &f in sub_idx {
                let rp = wp.add(f * HL + j);
                v0 = vsubq_s16(v0, vld1q_s16(rp));
                v1 = vsubq_s16(v1, vld1q_s16(rp.add(8)));
                v2 = vsubq_s16(v2, vld1q_s16(rp.add(16)));
                v3 = vsubq_s16(v3, vld1q_s16(rp.add(24)));
            }
            vst1q_s16(ap.add(j), v0);
            vst1q_s16(ap.add(j + 8), v1);
            vst1q_s16(ap.add(j + 16), v2);
            vst1q_s16(ap.add(j + 24), v3);
            j += 32;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for &f in add_idx {
            let row = &ft_w[f * HL..(f + 1) * HL];
            for j in 0..HL {
                acc[j] = acc[j].wrapping_add(row[j]);
            }
        }
        for &f in sub_idx {
            let row = &ft_w[f * HL..(f + 1) * HL];
            for j in 0..HL {
                acc[j] = acc[j].wrapping_sub(row[j]);
            }
        }
    }
}

#[inline]
fn pairwise_quant_256(acc: &[i16; HL], out: &mut [i8]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ap = acc.as_ptr();
        let bp = acc.as_ptr().add(PAIR_HALF);
        let op = out.as_mut_ptr();
        let zero = vdupq_n_s16(0);
        let max_v = vdupq_n_s16(QA as i16);
        let mut i = 0usize;
        while i < PAIR_HALF {
            let a0 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i)), zero), max_v);
            let b0 = vminq_s16(vmaxq_s16(vld1q_s16(bp.add(i)), zero), max_v);
            let a1 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i + 8)), zero), max_v);
            let b1 = vminq_s16(vmaxq_s16(vld1q_s16(bp.add(i + 8)), zero), max_v);
            // (a * b) >> 9 in unsigned u16 -> [0..127] -> narrow to u8 -> store as i8
            let p0 = vshrq_n_u16(vmulq_u16(vreinterpretq_u16_s16(a0), vreinterpretq_u16_s16(b0)), 9);
            let p1 = vshrq_n_u16(vmulq_u16(vreinterpretq_u16_s16(a1), vreinterpretq_u16_s16(b1)), 9);
            let packed = vcombine_u8(vmovn_u16(p0), vmovn_u16(p1));
            vst1q_s8(op.add(i), vreinterpretq_s8_u8(packed));
            i += 16;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..PAIR_HALF {
            let a = (acc[i] as i32).clamp(0, QA) as u32;
            let b = (acc[i + PAIR_HALF] as i32).clamp(0, QA) as u32;
            out[i] = ((a * b) >> 9) as i8;
        }
    }
}

#[inline]
fn eval_head(head: &HeadBucket, x: &[i8; L1_IN]) -> [f32; 3] {
    let mut h1 = [0.0f32; L1_OUT];
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    unsafe {
        use std::arch::aarch64::*;
        let xp = x.as_ptr();
        let mut o = 0usize;
        while o < L1_OUT {
            let wp0 = head.l1_w[o].as_ptr();
            let wp1 = head.l1_w[o + 1].as_ptr();
            let wp2 = head.l1_w[o + 2].as_ptr();
            let wp3 = head.l1_w[o + 3].as_ptr();
            let mut s0 = vdupq_n_s32(0);
            let mut s1 = vdupq_n_s32(0);
            let mut s2 = vdupq_n_s32(0);
            let mut s3 = vdupq_n_s32(0);
            let mut i = 0usize;
            while i < L1_IN {
                let xv = vld1q_s8(xp.add(i));
                s0 = vdotq_s32(s0, xv, vld1q_s8(wp0.add(i)));
                s1 = vdotq_s32(s1, xv, vld1q_s8(wp1.add(i)));
                s2 = vdotq_s32(s2, xv, vld1q_s8(wp2.add(i)));
                s3 = vdotq_s32(s3, xv, vld1q_s8(wp3.add(i)));
                i += 16;
            }
            let sums = [vaddvq_s32(s0), vaddvq_s32(s1), vaddvq_s32(s2), vaddvq_s32(s3)];
            for k in 0..4 {
                let c = ((sums[k] as f32) * L1_INV + head.l1_b[o + k]).clamp(0.0, 1.0);
                h1[o + k] = c * c;
            }
            o += 4;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    {
        for o in 0..L1_OUT {
            let mut sum = 0i32;
            let row = &head.l1_w[o];
            for i in 0..L1_IN {
                sum += (row[i] as i32) * (x[i] as i32);
            }
            let c = ((sum as f32) * L1_INV + head.l1_b[o]).clamp(0.0, 1.0);
            h1[o] = c * c;
        }
    }

    let mut h2 = [0.0f32; L2_OUT];
    for o in 0..L2_OUT {
        let mut s = head.l2_b[o];
        let row = &head.l2_w[o];
        for i in 0..L1_OUT {
            s += row[i] * h1[i];
        }
        let c = s.clamp(0.0, 1.0);
        h2[o] = c * c;
    }

    let mut out = [0.0f32; L3_OUT];
    for o in 0..L3_OUT {
        let mut s = head.l3_b[o];
        let row = &head.l3_w[o];
        for i in 0..L2_OUT {
            s += row[i] * h2[i];
        }
        out[o] = s;
    }
    out
}

pub fn load_mcts_value_file(path: &str) -> Result<(), String> {
    if path.is_empty() || path == "<empty>" || path.eq_ignore_ascii_case("none") {
        *ACTIVE_NET.write().unwrap() = None;
        return Ok(());
    }
    let net = MctsValueNet::load(std::path::Path::new(path))?;
    *ACTIVE_NET.write().unwrap() = Some(Arc::new(net));
    Ok(())
}

pub fn snapshot() -> Option<Arc<MctsValueNet>> {
    ACTIVE_NET.read().ok().and_then(|g| g.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bytes() -> Vec<u8> {
        let mut buf = Vec::with_capacity(TOTAL_BYTES);
        buf.extend_from_slice(MAGIC);
        for v in [HL as u32, L1_OUT as u32, L2_OUT as u32, OUTPUT_BUCKETS as u32, QA as u32, QB as u32] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        // Deterministic pseudo-random FT weights and biases
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..(INPUT_SIZE * HL + HL) {
            let v = ((next() % 121) as i16) - 60;
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..OUTPUT_BUCKETS {
            for _ in 0..(L1_OUT * L1_IN) {
                let v = ((next() % 65) as i8) - 32;
                buf.push(v as u8);
            }
            for _ in 0..L1_OUT {
                buf.extend_from_slice(&0.1f32.to_le_bytes());
            }
            for _ in 0..(L2_OUT * L1_OUT) {
                let v = (((next() % 100) as f32) - 50.0) * 0.01;
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for _ in 0..L2_OUT {
                buf.extend_from_slice(&0.05f32.to_le_bytes());
            }
            for _ in 0..(L3_OUT * L2_OUT) {
                let v = (((next() % 100) as f32) - 50.0) * 0.02;
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for v in [-0.2f32, 0.3, 0.1] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(buf.len(), TOTAL_BYTES);
        buf
    }

    #[test]
    fn finny_matches_fresh_and_wdl_sums_to_one() {
        let bytes = synthetic_bytes();
        let net = MctsValueNet::from_bytes(&bytes).unwrap();
        let mut finny_inc = MctsValFinny::new();
        let mut pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        );
        let l1 = net.evaluate_logits(&pos, &mut finny_inc);
        let (w, d, l) = net.evaluate_wdl(&pos, &mut finny_inc);
        assert!(((w + d + l) - 1.0).abs() < 1e-5);

        // Make several moves and verify Finny incremental diff matches a fresh Finny!
        let mut ml = crate::movegen::MoveList::new();
        pos.generate_pseudo(&mut ml);
        let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
        let ic = pos.in_check(pos.stm);
        for i in 0..ml.len.min(12) {
            let m = ml.get(i);
            if !pos.is_legal_fast(m, pinned, ic) {
                continue;
            }
            pos.make_move(m);
            let inc = net.evaluate_logits(&pos, &mut finny_inc);
            let mut fresh = MctsValFinny::new();
            let ref_l = net.evaluate_logits(&pos, &mut fresh);
            for k in 0..3 {
                assert!((inc[k] - ref_l[k]).abs() < 1e-5, "Finny mismatch: {inc:?} vs {ref_l:?}");
            }
            pos.unmake_move(m);
        }
        // Check return to root matches exact initial logits
        let back = net.evaluate_logits(&pos, &mut finny_inc);
        for k in 0..3 {
            assert!((back[k] - l1[k]).abs() < 1e-5);
        }
    }

    #[test]
    fn alnitak_val_parity_if_configured() {
        let Ok(path) = std::env::var("ALNITAK_VAL_PARITY_BIN") else {
            return;
        };
        let net = MctsValueNet::load(std::path::Path::new(&path)).unwrap();
        let mut finny = MctsValFinny::new();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "2kr1b1r/ppp1pppp/2n2n2/3pP3/3P4/2N2N2/PPP2PPP/R1BQKB1R b KQ - 0 6",
            "3r2k1/2P2ppp/1K6/8/8/8/5PPP/3R4 w - - 0 1",
        ];
        for (i, fen) in fens.iter().enumerate() {
            let pos = Position::from_fen(fen);
            let logits = net.evaluate_logits(&pos, &mut finny);
            let (pw, pd, pl) = net.evaluate_wdl(&pos, &mut finny);
            println!(
                "VAL_PARITY {} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}",
                i, logits[0], logits[1], logits[2], pl, pd, pw
            );
        }
    }
}
