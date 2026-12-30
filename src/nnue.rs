//! NNUE (M3/M4): Stockfish 15 network format (`HalfKAv2_hm`).
//!
//! Feature set (`HalfKAv2_hm`), from the perspective of one colour:
//!   * the king is mirrored so that it always sits on files e–h and the
//!     board is rotated 180° for the Black perspective;
//!   * every piece (kings included) contributes one feature
//!         king_bucket * 704 + piece_square_slot + oriented_square
//!     where the king bucket is 0–31 from the a1-ish quadrant outwards and
//!     the piece slot is 0–9 for the perspective's own/opponent men, 10 for
//!     a king;
//!   * 64 * 704 / 2 = 22528 features per perspective; both perspectives
//!     share the same feature-transformer weights.
//!
//! Network: 2 × 1024 (feature transformer + PSQT skip)
//!          -> 16 -> clipped ReLU -> 32 -> clipped ReLU -> 1,
//!          repeated as 8 "layer stacks" selected by material bucket.
//!
//! Integer arithmetic follows Stockfish 15 exactly, so the same net file
//! evaluates to the same number here as in Stockfish itself
//! (`tools/sf_nnue.py` is the Python reference used to verify this).

use crate::bitboard::{file_of, pop_lsb, rank_of};
use crate::position::Position;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const FT_HALF: usize = 1024; // feature transformer half dimensions
/// Shared per-ply accumulator capacity (supports SF15 1024 and SCReLU up to 2048).
pub const ACC_MAX: usize = 2048;
pub const FT_IN: usize = 22528; // 64 squares * 704 piece slots / 2
pub const PSQT_BUCKETS: usize = 8;
pub const LAYER_STACKS: usize = 8;
const PS_NB: usize = 704;
const VERSION: u32 = 0x7AF3_2F20;
const PAWN_VALUE_EG: i32 = 208; // Stockfish's PawnValueEg, for UCI cp conversion

// ---------------------------------------------------------------- SIMD kernels
//
// The feature transformer is 1024 `i16` wide, so every move touches 1024 (or
// 2048) elements per perspective on make *and* unmake. On AArch64 these kernels
// process 8 `i16` lanes at a time with NEON; the scalar versions are exact
// equivalents (wrapping add/sub matches Stockfish's accumulator semantics).

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn ft_add(dst: &mut [i16], src: &[i16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len(), FT_HALF);
    debug_assert_eq!(src.len(), FT_HALF);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let d0 = d.add(i);
            let d1 = d.add(i + 8);
            let d2 = d.add(i + 16);
            let d3 = d.add(i + 24);
            let s0 = s.add(i);
            let s1 = s.add(i + 8);
            let s2 = s.add(i + 16);
            let s3 = s.add(i + 24);
            let a0 = vld1q_s16(d0);
            let a1 = vld1q_s16(d1);
            let a2 = vld1q_s16(d2);
            let a3 = vld1q_s16(d3);
            let b0 = vld1q_s16(s0);
            let b1 = vld1q_s16(s1);
            let b2 = vld1q_s16(s2);
            let b3 = vld1q_s16(s3);
            vst1q_s16(d0, vaddq_s16(a0, b0));
            vst1q_s16(d1, vaddq_s16(a1, b1));
            vst1q_s16(d2, vaddq_s16(a2, b2));
            vst1q_s16(d3, vaddq_s16(a3, b3));
        }
        i += 32;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn ft_sub(dst: &mut [i16], src: &[i16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len(), FT_HALF);
    debug_assert_eq!(src.len(), FT_HALF);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let d0 = d.add(i);
            let d1 = d.add(i + 8);
            let d2 = d.add(i + 16);
            let d3 = d.add(i + 24);
            let s0 = s.add(i);
            let s1 = s.add(i + 8);
            let s2 = s.add(i + 16);
            let s3 = s.add(i + 24);
            let a0 = vld1q_s16(d0);
            let a1 = vld1q_s16(d1);
            let a2 = vld1q_s16(d2);
            let a3 = vld1q_s16(d3);
            let b0 = vld1q_s16(s0);
            let b1 = vld1q_s16(s1);
            let b2 = vld1q_s16(s2);
            let b3 = vld1q_s16(s3);
            vst1q_s16(d0, vsubq_s16(a0, b0));
            vst1q_s16(d1, vsubq_s16(a1, b1));
            vst1q_s16(d2, vsubq_s16(a2, b2));
            vst1q_s16(d3, vsubq_s16(a3, b3));
        }
        i += 32;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ft_add(dst: &mut [i16], src: &[i16]) {
    for (a, w) in dst.iter_mut().zip(src) {
        *a = a.wrapping_add(*w);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ft_sub(dst: &mut [i16], src: &[i16]) {
    for (a, w) in dst.iter_mut().zip(src) {
        *a = a.wrapping_sub(*w);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn ft_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len(), FT_HALF);
    debug_assert_eq!(src.len(), FT_HALF);
    debug_assert_eq!(sub.len(), FT_HALF);
    debug_assert_eq!(add.len(), FT_HALF);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let d0 = d.add(i);
            let d1 = d.add(i + 8);
            let d2 = d.add(i + 16);
            let d3 = d.add(i + 24);
            let v0 = vld1q_s16(s.add(i));
            let v1 = vld1q_s16(s.add(i + 8));
            let v2 = vld1q_s16(s.add(i + 16));
            let v3 = vld1q_s16(s.add(i + 24));
            let x0 = vld1q_s16(p_sub.add(i));
            let x1 = vld1q_s16(p_sub.add(i + 8));
            let x2 = vld1q_s16(p_sub.add(i + 16));
            let x3 = vld1q_s16(p_sub.add(i + 24));
            let y0 = vld1q_s16(p_add.add(i));
            let y1 = vld1q_s16(p_add.add(i + 8));
            let y2 = vld1q_s16(p_add.add(i + 16));
            let y3 = vld1q_s16(p_add.add(i + 24));
            vst1q_s16(d0, vaddq_s16(vsubq_s16(v0, x0), y0));
            vst1q_s16(d1, vaddq_s16(vsubq_s16(v1, x1), y1));
            vst1q_s16(d2, vaddq_s16(vsubq_s16(v2, x2), y2));
            vst1q_s16(d3, vaddq_s16(vsubq_s16(v3, x3), y3));
        }
        i += 32;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ft_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    for i in 0..FT_HALF {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn ft_copy_sub2_add(dst: &mut [i16], src: &[i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len(), FT_HALF);
    debug_assert_eq!(src.len(), FT_HALF);
    debug_assert_eq!(sub1.len(), FT_HALF);
    debug_assert_eq!(sub2.len(), FT_HALF);
    debug_assert_eq!(add.len(), FT_HALF);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub1 = sub1.as_ptr();
    let p_sub2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let d0 = d.add(i);
            let d1 = d.add(i + 8);
            let d2 = d.add(i + 16);
            let d3 = d.add(i + 24);
            let v0 = vld1q_s16(s.add(i));
            let v1 = vld1q_s16(s.add(i + 8));
            let v2 = vld1q_s16(s.add(i + 16));
            let v3 = vld1q_s16(s.add(i + 24));
            let x0 = vld1q_s16(p_sub1.add(i));
            let x1 = vld1q_s16(p_sub1.add(i + 8));
            let x2 = vld1q_s16(p_sub1.add(i + 16));
            let x3 = vld1q_s16(p_sub1.add(i + 24));
            let y0 = vld1q_s16(p_sub2.add(i));
            let y1 = vld1q_s16(p_sub2.add(i + 8));
            let y2 = vld1q_s16(p_sub2.add(i + 16));
            let y3 = vld1q_s16(p_sub2.add(i + 24));
            let z0 = vld1q_s16(p_add.add(i));
            let z1 = vld1q_s16(p_add.add(i + 8));
            let z2 = vld1q_s16(p_add.add(i + 16));
            let z3 = vld1q_s16(p_add.add(i + 24));
            let r0 = vsubq_s16(vsubq_s16(v0, x0), y0);
            let r1 = vsubq_s16(vsubq_s16(v1, x1), y1);
            let r2 = vsubq_s16(vsubq_s16(v2, x2), y2);
            let r3 = vsubq_s16(vsubq_s16(v3, x3), y3);
            vst1q_s16(d0, vaddq_s16(r0, z0));
            vst1q_s16(d1, vaddq_s16(r1, z1));
            vst1q_s16(d2, vaddq_s16(r2, z2));
            vst1q_s16(d3, vaddq_s16(r3, z3));
        }
        i += 32;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ft_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
) {
    for i in 0..FT_HALF {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

/// Fused multi-feature register-blocked update: computes
/// `dst = src - sum(subs) + sum(adds)` in a single pass over `FT_HALF` (2 KB).
#[cfg(target_arch = "aarch64")]
#[inline]
fn ft_apply_multi(
    dst: &mut [i16; FT_HALF],
    src: &[i16; FT_HALF],
    ft_weight: &[i16],
    subs: &[usize],
    adds: &[usize],
) {
    use std::arch::aarch64::*;
    let base = ft_weight.as_ptr();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let mut a0 = vld1q_s16(s.add(i));
            let mut a1 = vld1q_s16(s.add(i + 8));
            let mut a2 = vld1q_s16(s.add(i + 16));
            let mut a3 = vld1q_s16(s.add(i + 24));
            for &idx in subs {
                let r = base.add(idx * FT_HALF);
                a0 = vsubq_s16(a0, vld1q_s16(r.add(i)));
                a1 = vsubq_s16(a1, vld1q_s16(r.add(i + 8)));
                a2 = vsubq_s16(a2, vld1q_s16(r.add(i + 16)));
                a3 = vsubq_s16(a3, vld1q_s16(r.add(i + 24)));
            }
            for &idx in adds {
                let r = base.add(idx * FT_HALF);
                a0 = vaddq_s16(a0, vld1q_s16(r.add(i)));
                a1 = vaddq_s16(a1, vld1q_s16(r.add(i + 8)));
                a2 = vaddq_s16(a2, vld1q_s16(r.add(i + 16)));
                a3 = vaddq_s16(a3, vld1q_s16(r.add(i + 24)));
            }
            vst1q_s16(d.add(i), a0);
            vst1q_s16(d.add(i + 8), a1);
            vst1q_s16(d.add(i + 16), a2);
            vst1q_s16(d.add(i + 24), a3);
        }
        i += 32;
    }
}

/// Fused in-place update + copy for Finny cache entries: updates `acc` in-place
/// and writes the identical result into disjoint `out` in one pass.
#[cfg(target_arch = "aarch64")]
#[inline]
fn ft_update_inplace_and_copy(
    acc: &mut [i16; FT_HALF],
    out: &mut [i16; FT_HALF],
    ft_weight: &[i16],
    subs: &[usize],
    adds: &[usize],
) {
    use std::arch::aarch64::*;
    let base = ft_weight.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let mut i = 0usize;
    while i < FT_HALF {
        unsafe {
            let mut a0 = vld1q_s16(d1.add(i));
            let mut a1 = vld1q_s16(d1.add(i + 8));
            let mut a2 = vld1q_s16(d1.add(i + 16));
            let mut a3 = vld1q_s16(d1.add(i + 24));
            for &idx in subs {
                let r = base.add(idx * FT_HALF);
                a0 = vsubq_s16(a0, vld1q_s16(r.add(i)));
                a1 = vsubq_s16(a1, vld1q_s16(r.add(i + 8)));
                a2 = vsubq_s16(a2, vld1q_s16(r.add(i + 16)));
                a3 = vsubq_s16(a3, vld1q_s16(r.add(i + 24)));
            }
            for &idx in adds {
                let r = base.add(idx * FT_HALF);
                a0 = vaddq_s16(a0, vld1q_s16(r.add(i)));
                a1 = vaddq_s16(a1, vld1q_s16(r.add(i + 8)));
                a2 = vaddq_s16(a2, vld1q_s16(r.add(i + 16)));
                a3 = vaddq_s16(a3, vld1q_s16(r.add(i + 24)));
            }
            vst1q_s16(d1.add(i), a0);
            vst1q_s16(d1.add(i + 8), a1);
            vst1q_s16(d1.add(i + 16), a2);
            vst1q_s16(d1.add(i + 24), a3);
            vst1q_s16(d2.add(i), a0);
            vst1q_s16(d2.add(i + 8), a1);
            vst1q_s16(d2.add(i + 16), a2);
            vst1q_s16(d2.add(i + 24), a3);
        }
        i += 32;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn ft_apply_multi(
    dst: &mut [i16; FT_HALF],
    src: &[i16; FT_HALF],
    ft_weight: &[i16],
    subs: &[usize],
    adds: &[usize],
) {
    dst.copy_from_slice(src);
    for &idx in subs {
        ft_sub(dst, &ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF]);
    }
    for &idx in adds {
        ft_add(dst, &ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn ft_update_inplace_and_copy(
    acc: &mut [i16; FT_HALF],
    out: &mut [i16; FT_HALF],
    ft_weight: &[i16],
    subs: &[usize],
    adds: &[usize],
) {
    for &idx in subs {
        ft_sub(acc, &ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF]);
    }
    for &idx in adds {
        ft_add(acc, &ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF]);
    }
    out.copy_from_slice(acc);
}

struct Stack {
    fc0_b: [i32; 16],
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    fc0_w: Vec<i8>, // 16 x 1024 (row-major, fallback)
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    fc0_w_t: Vec<i8>, // 256 x 16 x 4 (transposed for sparse NEON SDOT)
    fc1_b: [i32; 32],
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    fc1_w: Vec<i8>, // 32 x 32 (row-major, fallback)
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    fc1_w_t: [i8; 4 * 32 * 4], // 4 active chunks x 32 rows x 4 lanes
    fc2_b: i32,
    fc2_w: [i8; 32],
}

pub struct Nnue {
    ft_bias: Vec<i16>,   // 1024
    ft_weight: Vec<i16>, // 22528 x 1024, feature-major
    psqt: Vec<i32>,      // 22528 x 8
    stacks: Vec<Stack>,
}

/// Per-searcher Finny cache: one cached accumulator + board bitboards per
/// (perspective, king_square).  On any king move to a new square, only the
/// diff against the cached board is applied instead of a full ~30-piece refresh.
#[derive(Clone, Copy)]
pub struct FinnyEntry {
    acc: [i16; FT_HALF],
    psqt: [i32; PSQT_BUCKETS],
    bb: [Bitboard; 12],
    generation: u64,
}

impl FinnyEntry {
    const fn empty() -> FinnyEntry {
        FinnyEntry {
            acc: [0; FT_HALF],
            psqt: [0; PSQT_BUCKETS],
            bb: [0; 12],
            generation: u64::MAX,
        }
    }
}

pub struct FinnyTable {
    entries: Box<[FinnyEntry]>, // 2 * 64 entries, heap-allocated directly
}

impl FinnyTable {
    pub fn new() -> FinnyTable {
        FinnyTable {
            entries: vec![FinnyEntry::empty(); 2 * 64].into_boxed_slice(),
        }
    }

    pub fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.generation = u64::MAX;
        }
    }
}

/// Little-endian cursor with bounds checking.
struct Reader<'a> {
    bytes: &'a [u8],
    off: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader { bytes, off: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .off
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| {
                format!(
                    "nnue: truncated net (want {} more bytes at offset {})",
                    n, self.off
                )
            })?;
        let s = &self.bytes[self.off..end];
        self.off = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, String> {
        let b = self.take(2 * n)?;
        Ok(b.chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect())
    }

    fn i32s(&mut self, n: usize) -> Result<Vec<i32>, String> {
        let b = self.take(4 * n)?;
        Ok(b.chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn i8s(&mut self, n: usize) -> Result<Vec<i8>, String> {
        let b = self.take(n)?;
        Ok(b.iter().map(|&x| x as i8).collect())
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.off
    }
}

impl Nnue {
    fn from_bytes(bytes: &[u8]) -> Result<Nnue, String> {
        let mut r = Reader::new(bytes);
        let version = r.u32()?;
        if version != VERSION {
            return Err(format!("nnue: unsupported net version {version:#010x}"));
        }
        let _hash = r.u32()?;
        let desc_len = r.u32()? as usize;
        let _desc = r.take(desc_len)?;

        let _ft_hash = r.u32()?;
        let ft_bias = r.i16s(FT_HALF)?;
        let ft_weight = r.i16s(FT_IN * FT_HALF)?;
        let psqt = r.i32s(FT_IN * PSQT_BUCKETS)?;

        let mut stacks = Vec::with_capacity(LAYER_STACKS);
        for _ in 0..LAYER_STACKS {
            let _hash = r.u32()?;
            let fc0_b: [i32; 16] = r.i32s(16)?.try_into().unwrap();
            let fc0_w = r.i8s(16 * FT_HALF)?;
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            let fc0_w_t = {
                let mut t = vec![0i8; 16 * FT_HALF];
                for k in 0..(FT_HALF / 4) {
                    for row in 0..16 {
                        for lane in 0..4 {
                            t[k * 64 + row * 4 + lane] = fc0_w[row * FT_HALF + k * 4 + lane];
                        }
                    }
                }
                t
            };
            let fc1_b: [i32; 32] = r.i32s(32)?.try_into().unwrap();
            let fc1_w = r.i8s(32 * 32)?;
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            let fc1_w_t = {
                let mut t = [0i8; 4 * 32 * 4];
                for k in 0..4 {
                    for row in 0..32 {
                        for lane in 0..4 {
                            t[k * 128 + row * 4 + lane] = fc1_w[row * 32 + k * 4 + lane];
                        }
                    }
                }
                t
            };
            let fc2_b = r.i32s(1)?[0];
            let fc2_w: [i8; 32] = r.i8s(32)?.try_into().unwrap();
            stacks.push(Stack {
                fc0_b,
                #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
                fc0_w,
                #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                fc0_w_t,
                fc1_b,
                #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
                fc1_w,
                #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                fc1_w_t,
                fc2_b,
                fc2_w,
            });
        }
        if r.remaining() != 0 {
            return Err(format!("nnue: {} trailing bytes in net", r.remaining()));
        }
        Ok(Nnue {
            ft_bias,
            ft_weight,
            psqt,
            stacks,
        })
    }

    /// Mirror `s` into the perspective's frame: Black's board is rotated 180°
    /// and the king's half is flipped to files e–h.
    #[inline]
    fn orient(persp: usize, s: u8, ksq: u8) -> usize {
        (s as usize) ^ (persp * 56) ^ (if file_of(ksq) < 4 { 7 } else { 0 })
    }

    /// Piece-square slot for `pc` viewed by `persp` (0–10, see module docs).
    #[inline]
    fn piece_base(pc: u8, persp: usize) -> usize {
        let pt = piece_type(pc);
        if pt == KING {
            return 10 * 64;
        }
        let them = (piece_color(pc).idx() != persp) as usize;
        pt * 128 + them * 64
    }

    #[inline]
    fn king_bucket(oriented_ksq: usize) -> usize {
        let sq = oriented_ksq as u8;
        (7 - rank_of(sq) as usize) * 4 + (7 - file_of(sq) as usize)
    }

    #[inline]
    fn feature(pc: u8, s: u8, ksq: u8, persp: usize) -> usize {
        let ok = Self::orient(persp, ksq, ksq);
        Self::orient(persp, s, ksq) + Self::piece_base(pc, persp) + PS_NB * Self::king_bucket(ok)
    }

    /// King bucket (0..32) for `persp` at its current king square.
    #[inline]
    fn bucket_of(persp: usize, ksq: u8) -> usize {
        Self::king_bucket(Self::orient(persp, ksq, ksq))
    }

    /// Full refresh of one perspective's accumulator and PSQT, written
    /// straight into the caller's storage so no multi-kilobyte array is
    /// initialised, returned, and copied again.
    fn accumulate_into(
        &self,
        bb: &[Bitboard; 12],
        king_sq: [u8; 2],
        persp: usize,
        acc: &mut [i16; FT_HALF],
        ps: &mut [i32; PSQT_BUCKETS],
    ) {
        let ksq = king_sq[persp];
        let mut idxs = [0usize; 64];
        let mut n = 0usize;
        ps.fill(0);
        for pc in 0..12u8 {
            let mut b = bb[pc as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                let idx = Self::feature(pc, s, ksq, persp);
                idxs[n] = idx;
                n += 1;
                let prow = &self.psqt[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
                for (p, w) in ps.iter_mut().zip(prow) {
                    *p = p.wrapping_add(*w);
                }
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let base = self.ft_weight.as_ptr();
            let bias = self.ft_bias.as_ptr();
            let d = acc.as_mut_ptr();
            let mut k = 0usize;
            let mut first = true;
            while first || k < n {
                let end = (k + 32).min(n);
                let mut i = 0usize;
                while i < FT_HALF {
                    unsafe {
                        let mut a0 = if first {
                            vld1q_s16(bias.add(i))
                        } else {
                            vld1q_s16(d.add(i))
                        };
                        let mut a1 = if first {
                            vld1q_s16(bias.add(i + 8))
                        } else {
                            vld1q_s16(d.add(i + 8))
                        };
                        let mut a2 = if first {
                            vld1q_s16(bias.add(i + 16))
                        } else {
                            vld1q_s16(d.add(i + 16))
                        };
                        let mut a3 = if first {
                            vld1q_s16(bias.add(i + 24))
                        } else {
                            vld1q_s16(d.add(i + 24))
                        };
                        let mut t = k;
                        while t < end {
                            let r = base.add(idxs[t] * FT_HALF);
                            a0 = vaddq_s16(a0, vld1q_s16(r.add(i)));
                            a1 = vaddq_s16(a1, vld1q_s16(r.add(i + 8)));
                            a2 = vaddq_s16(a2, vld1q_s16(r.add(i + 16)));
                            a3 = vaddq_s16(a3, vld1q_s16(r.add(i + 24)));
                            t += 1;
                        }
                        vst1q_s16(d.add(i), a0);
                        vst1q_s16(d.add(i + 8), a1);
                        vst1q_s16(d.add(i + 16), a2);
                        vst1q_s16(d.add(i + 24), a3);
                    }
                    i += 32;
                }
                k = end;
                first = false;
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            acc.copy_from_slice(&self.ft_bias);
            for &idx in &idxs[..n] {
                let row = &self.ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF];
                ft_add(acc, row);
            }
        }
    }

    #[cfg(test)]
    fn accumulate(
        &self,
        pos: &Position,
        persp: usize,
    ) -> ([i16; FT_HALF], [i32; PSQT_BUCKETS]) {
        let mut acc = [0i16; FT_HALF];
        let mut ps = [0i32; PSQT_BUCKETS];
        self.accumulate_into(&pos.bb, pos.king_sq, persp, &mut acc, &mut ps);
        (acc, ps)
    }

    /// Add or remove one active feature in a local accumulator.
    #[inline]
    fn apply_feature(&self, acc: &mut [i16], ps: &mut [i32], idx: usize, add: bool) {
        let row = &self.ft_weight[idx * FT_HALF..(idx + 1) * FT_HALF];
        let prow = &self.psqt[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
        if add {
            ft_add(acc, row);
            for (p, w) in ps.iter_mut().zip(prow) {
                *p = p.wrapping_add(*w);
            }
        } else {
            ft_sub(acc, row);
            for (p, w) in ps.iter_mut().zip(prow) {
                *p = p.wrapping_sub(*w);
            }
        }
    }

    /// Materialise `pos.nnue_stack[ply]` if it is missing or was built for
    /// another net. It starts from the nearest computed ancestor and applies the
    /// recorded move deltas.
    ///
    /// Finny-style king refresh: a perspective whose own king moved since the
    /// ancestor would normally need a full `accumulate` (every feature index
    /// depends on the king bucket).  But when the king stayed in the same
    /// bucket, all non-king features are unchanged, so the ancestor
    /// accumulator only needs the king's own feature swapped plus the
    /// intervening deltas -- exactly like the no-king-move path.  Only a
    /// bucket change forces a full refresh.
    /// Refresh one perspective using a per-searcher Finny cache: diffs `pos.bb`
    /// against the cached board for `(persp, ksq)` and applies only the changed
    /// features in a single fused NEON pass.
    fn refresh_finny(
        &self,
        bb: &[Bitboard; 12],
        ksq: u8,
        persp: usize,
        gen: u64,
        finny: &mut FinnyTable,
        acc_out: &mut [i16; FT_HALF],
        ps_out: &mut [i32; PSQT_BUCKETS],
    ) {
        let fe = &mut finny.entries[persp * 64 + ksq as usize];
        if fe.generation != gen {
            fe.acc.copy_from_slice(&self.ft_bias);
            fe.psqt = [0; PSQT_BUCKETS];
            fe.bb = [0; 12];
            fe.generation = gen;
        }
        let mut subs = [0usize; 64];
        let mut n_sub = 0usize;
        let mut adds = [0usize; 64];
        let mut n_add = 0usize;

        for pc in 0..12u8 {
            let old = fe.bb[pc as usize];
            let cur = bb[pc as usize];
            if old == cur {
                continue;
            }
            let mut rem = old & !cur;
            while rem != 0 {
                let s = pop_lsb(&mut rem);
                let idx = Self::feature(pc, s, ksq, persp);
                subs[n_sub] = idx;
                n_sub += 1;
                let prow = &self.psqt[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
                for b in 0..PSQT_BUCKETS {
                    fe.psqt[b] = fe.psqt[b].wrapping_sub(prow[b]);
                }
            }
            let mut add = cur & !old;
            while add != 0 {
                let s = pop_lsb(&mut add);
                let idx = Self::feature(pc, s, ksq, persp);
                adds[n_add] = idx;
                n_add += 1;
                let prow = &self.psqt[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
                for b in 0..PSQT_BUCKETS {
                    fe.psqt[b] = fe.psqt[b].wrapping_add(prow[b]);
                }
            }
            fe.bb[pc as usize] = cur;
        }

        if n_sub == 0 && n_add == 0 {
            acc_out.copy_from_slice(&fe.acc);
        } else {
            ft_update_inplace_and_copy(
                &mut fe.acc,
                acc_out,
                &self.ft_weight,
                &subs[..n_sub],
                &adds[..n_add],
            );
        }
        *ps_out = fe.psqt;
    }

    #[cfg(test)]
    fn ensure(&self, pos: &mut Position) {
        self.ensure_with_finny(pos, None);
    }

    fn ensure_with_finny(&self, pos: &mut Position, mut finny: Option<&mut FinnyTable>) {
        let ply = pos.history.len();
        let gen = GENERATION.load(Ordering::Relaxed);
        if pos.nnue_stack[ply].valid(gen) {
            return;
        }

        let mut base = None;
        let mut j = ply;
        while j > 0 {
            j -= 1;
            if pos.nnue_stack[j].valid(gen) {
                base = Some(j);
                break;
            }
        }
        let lo = base.map_or(0, |b| b + 1);
        let Some(base_idx) = base else {
            return self.ensure_from_scratch(pos, ply, gen, finny);
        };

        // Read the per-perspective king squares before borrowing the stack.
        let king_sq = pos.king_sq;
        let ancestor_king_sq = pos.nnue_stack[base_idx].king_sq;

        let mut reuse = [false; 2];
        for persp in 0..2 {
            let moved = (lo..=ply).any(|k| pos.nnue_dirty[k].king_moved[persp]);
            let same_frame = (file_of(ancestor_king_sq[persp]) < 4) == (file_of(king_sq[persp]) < 4)
                && Self::bucket_of(persp, ancestor_king_sq[persp]) == Self::bucket_of(persp, king_sq[persp]);
            reuse[persp] = !moved || same_frame;
        }

        if reuse[0] || reuse[1] {
            let (head, tail) = pos.nnue_stack.split_at_mut(ply);
            let src = &head[base_idx];
            let entry = &mut tail[0];
            let dirty = &pos.nnue_dirty;

            for persp in 0..2 {
                if !reuse[persp] {
                    continue;
                }
                let ksq = king_sq[persp];
                if lo == ply {
                    let d = dirty[ply];
                    if d.n == 2 && !d.changes[0].2 && d.changes[1].2 {
                        let i0 = Self::feature(d.changes[0].0, d.changes[0].1, ksq, persp);
                        let i1 = Self::feature(d.changes[1].0, d.changes[1].1, ksq, persp);
                        ft_copy_sub_add(
                            (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                            (&src.acc[persp][..FT_HALF]).try_into().unwrap(),
                            &self.ft_weight[i0 * FT_HALF..(i0 + 1) * FT_HALF],
                            &self.ft_weight[i1 * FT_HALF..(i1 + 1) * FT_HALF],
                        );
                        let p0 = &self.psqt[i0 * PSQT_BUCKETS..(i0 + 1) * PSQT_BUCKETS];
                        let p1 = &self.psqt[i1 * PSQT_BUCKETS..(i1 + 1) * PSQT_BUCKETS];
                        for b in 0..PSQT_BUCKETS {
                            entry.psqt[persp][b] = src.psqt[persp][b]
                                .wrapping_sub(p0[b])
                                .wrapping_add(p1[b]);
                        }
                        entry.king_sq[persp] = ksq;
                        continue;
                    }
                    if d.n == 3 && !d.changes[0].2 && !d.changes[1].2 && d.changes[2].2 {
                        let i0 = Self::feature(d.changes[0].0, d.changes[0].1, ksq, persp);
                        let i1 = Self::feature(d.changes[1].0, d.changes[1].1, ksq, persp);
                        let i2 = Self::feature(d.changes[2].0, d.changes[2].1, ksq, persp);
                        ft_copy_sub2_add(
                            (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                            (&src.acc[persp][..FT_HALF]).try_into().unwrap(),
                            &self.ft_weight[i0 * FT_HALF..(i0 + 1) * FT_HALF],
                            &self.ft_weight[i1 * FT_HALF..(i1 + 1) * FT_HALF],
                            &self.ft_weight[i2 * FT_HALF..(i2 + 1) * FT_HALF],
                        );
                        let p0 = &self.psqt[i0 * PSQT_BUCKETS..(i0 + 1) * PSQT_BUCKETS];
                        let p1 = &self.psqt[i1 * PSQT_BUCKETS..(i1 + 1) * PSQT_BUCKETS];
                        let p2 = &self.psqt[i2 * PSQT_BUCKETS..(i2 + 1) * PSQT_BUCKETS];
                        for b in 0..PSQT_BUCKETS {
                            entry.psqt[persp][b] = src.psqt[persp][b]
                                .wrapping_sub(p0[b])
                                .wrapping_sub(p1[b])
                                .wrapping_add(p2[b]);
                        }
                        entry.king_sq[persp] = ksq;
                        continue;
                    }
                }

                // Multi-ply lazy descent or castling (4 changes): collect all
                // feature deltas and apply in a single fused pass over 2 KB.
                let mut subs = [0usize; 32];
                let mut n_sub = 0usize;
                let mut adds = [0usize; 32];
                let mut n_add = 0usize;
                let mut overflow = false;
                entry.psqt[persp] = src.psqt[persp];
                for k in lo..=ply {
                    let d = dirty[k];
                    for &(pc, sq, add) in &d.changes[..d.n as usize] {
                        let idx = Self::feature(pc, sq, ksq, persp);
                        let prow = &self.psqt[idx * PSQT_BUCKETS..(idx + 1) * PSQT_BUCKETS];
                        if add {
                            for b in 0..PSQT_BUCKETS {
                                entry.psqt[persp][b] = entry.psqt[persp][b].wrapping_add(prow[b]);
                            }
                            if n_add < adds.len() {
                                adds[n_add] = idx;
                                n_add += 1;
                            } else {
                                overflow = true;
                            }
                        } else {
                            for b in 0..PSQT_BUCKETS {
                                entry.psqt[persp][b] = entry.psqt[persp][b].wrapping_sub(prow[b]);
                            }
                            if n_sub < subs.len() {
                                subs[n_sub] = idx;
                                n_sub += 1;
                            } else {
                                overflow = true;
                            }
                        }
                    }
                }
                if !overflow {
                    ft_apply_multi(
                        (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                        (&src.acc[persp][..FT_HALF]).try_into().unwrap(),
                        &self.ft_weight,
                        &subs[..n_sub],
                        &adds[..n_add],
                    );
                } else {
                    entry.acc[persp][..FT_HALF].copy_from_slice(&src.acc[persp][..FT_HALF]);
                    entry.psqt[persp] = src.psqt[persp];
                    for k in lo..=ply {
                        let d = dirty[k];
                        for &(pc, sq, add) in &d.changes[..d.n as usize] {
                            let idx = Self::feature(pc, sq, ksq, persp);
                            self.apply_feature(&mut entry.acc[persp][..FT_HALF], &mut entry.psqt[persp], idx, add);
                        }
                    }
                }
                entry.king_sq[persp] = ksq;
            }
        }

        // Fresh perspectives (king changed bucket): Finny diff if available, else full refresh.
        if !reuse[0] || !reuse[1] {
            let bb = pos.bb;
            for persp in 0..2 {
                if !reuse[persp] {
                    let entry = &mut pos.nnue_stack[ply];
                    if let Some(ft) = finny.as_deref_mut() {
                        self.refresh_finny(
                            &bb,
                            king_sq[persp],
                            persp,
                            gen,
                            ft,
                            (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                            &mut entry.psqt[persp],
                        );
                    } else {
                        self.accumulate_into(
                            &bb,
                            king_sq,
                            persp,
                            (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                            &mut entry.psqt[persp],
                        );
                    }
                    entry.king_sq[persp] = king_sq[persp];
                }
            }
        }
        pos.nnue_stack[ply].generation = gen;
        pos.nnue_stack[ply].computed = true;
        pos.nnue_stack[ply].tag = 0;
        pos.nnue_stack[ply].net_idx = 0;
    }

    fn ensure_from_scratch(
        &self,
        pos: &mut Position,
        ply: usize,
        gen: u64,
        mut finny: Option<&mut FinnyTable>,
    ) {
        let bb = pos.bb;
        let king_sq = pos.king_sq;
        for persp in 0..2 {
            let entry = &mut pos.nnue_stack[ply];
            if let Some(ft) = finny.as_deref_mut() {
                self.refresh_finny(
                    &bb,
                    king_sq[persp],
                    persp,
                    gen,
                    ft,
                    (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                    &mut entry.psqt[persp],
                );
            } else {
                self.accumulate_into(
                    &bb,
                    king_sq,
                    persp,
                    (&mut entry.acc[persp][..FT_HALF]).try_into().unwrap(),
                    &mut entry.psqt[persp],
                );
            }
            entry.king_sq[persp] = king_sq[persp];
        }
        pos.nnue_stack[ply].generation = gen;
        pos.nnue_stack[ply].computed = true;
        pos.nnue_stack[ply].tag = 0;
        pos.nnue_stack[ply].net_idx = 0;
    }

    /// Raw Stockfish-15 network value (internal units, pawn = 208).
    /// Requires `pos.nnue_stack[pos.history.len()]` to be materialised.
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    fn value(&self, pos: &Position) -> i32 {
        use std::arch::aarch64::*;
        let pieces = pos.occ[2].count_ones() as usize;
        let bucket = (pieces - 1) / 4;
        let stm = pos.stm.idx();

        let cur = &pos.nnue_stack[pos.history.len()];
        let acc_us = &cur.acc[stm];
        let acc_them = &cur.acc[stm ^ 1];
        let psqt = (cur.psqt[stm][bucket] - cur.psqt[stm ^ 1][bucket]) / 2;
        let st = &self.stacks[bucket];

        // SAFETY: all slices have fixed sizes matching FT_HALF=1024, 16, 32.
        unsafe {
            // 1. Pairwise clipped-ReLU + branchless NNZ extraction (256 u32 chunks).
            let mut nnz_idx: [std::mem::MaybeUninit<u16>; 257] =
                std::mem::MaybeUninit::uninit().assume_init();
            let mut nnz_val: [std::mem::MaybeUninit<u32>; 257] =
                std::mem::MaybeUninit::uninit().assume_init();
            let mut nnz = 0usize;
            let v127 = vdupq_n_s16(127);

            for (half_i, acc) in [acc_us, acc_them].iter().enumerate() {
                let p_lo = acc.as_ptr();
                let p_hi = p_lo.add(FT_HALF / 2);
                let chunk_base = half_i * (FT_HALF / 8); // 0 or 128
                let mut j = 0usize;
                while j < FT_HALF / 2 {
                    let a0 = vqmovun_s16(vminq_s16(vld1q_s16(p_lo.add(j)), v127));
                    let b0 = vqmovun_s16(vminq_s16(vld1q_s16(p_hi.add(j)), v127));
                    let out0 = vshrn_n_u16::<7>(vmull_u8(a0, b0));

                    let a1 = vqmovun_s16(vminq_s16(vld1q_s16(p_lo.add(j + 8)), v127));
                    let b1 = vqmovun_s16(vminq_s16(vld1q_s16(p_hi.add(j + 8)), v127));
                    let out1 = vshrn_n_u16::<7>(vmull_u8(a1, b1));

                    let packed = vreinterpretq_u64_u8(vcombine_u8(out0, out1));
                    let k = chunk_base + (j >> 2);
                    let lo64 = vgetq_lane_u64::<0>(packed);
                    let hi64 = vgetq_lane_u64::<1>(packed);

                    let c0 = lo64 as u32;
                    nnz_idx.get_unchecked_mut(nnz).write(k as u16);
                    nnz_val.get_unchecked_mut(nnz).write(c0);
                    nnz += (c0 != 0) as usize;

                    let c1 = (lo64 >> 32) as u32;
                    nnz_idx.get_unchecked_mut(nnz).write((k + 1) as u16);
                    nnz_val.get_unchecked_mut(nnz).write(c1);
                    nnz += (c1 != 0) as usize;

                    let c2 = hi64 as u32;
                    nnz_idx.get_unchecked_mut(nnz).write((k + 2) as u16);
                    nnz_val.get_unchecked_mut(nnz).write(c2);
                    nnz += (c2 != 0) as usize;

                    let c3 = (hi64 >> 32) as u32;
                    nnz_idx.get_unchecked_mut(nnz).write((k + 3) as u16);
                    nnz_val.get_unchecked_mut(nnz).write(c3);
                    nnz += (c3 != 0) as usize;

                    j += 16;
                }
            }

            // 2. Sparse transposed fc0 (16 x 1024) via ARM SDOT (4 accs = 16 outputs).
            let mut acc0 = vld1q_s32(st.fc0_b.as_ptr());
            let mut acc1 = vld1q_s32(st.fc0_b.as_ptr().add(4));
            let mut acc2 = vld1q_s32(st.fc0_b.as_ptr().add(8));
            let mut acc3 = vld1q_s32(st.fc0_b.as_ptr().add(12));
            let w0_base = st.fc0_w_t.as_ptr();

            let mut idx = 0usize;
            while idx + 1 < nnz {
                let k0 = nnz_idx.get_unchecked(idx).assume_init() as usize;
                let k1 = nnz_idx.get_unchecked(idx + 1).assume_init() as usize;
                let a0 = vreinterpretq_s8_u32(vdupq_n_u32(nnz_val.get_unchecked(idx).assume_init()));
                let a1 = vreinterpretq_s8_u32(vdupq_n_u32(nnz_val.get_unchecked(idx + 1).assume_init()));
                let wp0 = w0_base.add(k0 * 64);
                let wp1 = w0_base.add(k1 * 64);
                acc0 = vdotq_s32(acc0, a0, vld1q_s8(wp0));
                acc1 = vdotq_s32(acc1, a0, vld1q_s8(wp0.add(16)));
                acc2 = vdotq_s32(acc2, a0, vld1q_s8(wp0.add(32)));
                acc3 = vdotq_s32(acc3, a0, vld1q_s8(wp0.add(48)));
                acc0 = vdotq_s32(acc0, a1, vld1q_s8(wp1));
                acc1 = vdotq_s32(acc1, a1, vld1q_s8(wp1.add(16)));
                acc2 = vdotq_s32(acc2, a1, vld1q_s8(wp1.add(32)));
                acc3 = vdotq_s32(acc3, a1, vld1q_s8(wp1.add(48)));
                idx += 2;
            }
            if idx < nnz {
                let k0 = nnz_idx.get_unchecked(idx).assume_init() as usize;
                let a0 = vreinterpretq_s8_u32(vdupq_n_u32(nnz_val.get_unchecked(idx).assume_init()));
                let wp0 = w0_base.add(k0 * 64);
                acc0 = vdotq_s32(acc0, a0, vld1q_s8(wp0));
                acc1 = vdotq_s32(acc1, a0, vld1q_s8(wp0.add(16)));
                acc2 = vdotq_s32(acc2, a0, vld1q_s8(wp0.add(32)));
                acc3 = vdotq_s32(acc3, a0, vld1q_s8(wp0.add(48)));
            }

            let fc0_15 = vgetq_lane_s32::<3>(acc3);

            // 3. Clipped ReLU on fc0 -> 16 x i8 packed into act0_u32 (4 u32 lanes).
            let p01 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(acc0)),
                    vqmovn_s32(vshrq_n_s32::<6>(acc1)),
                ),
                v127,
            );
            let p23 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(acc2)),
                    vqmovn_s32(vshrq_n_s32::<6>(acc3)),
                ),
                v127,
            );
            let act0_u32 = vreinterpretq_u32_u8(vcombine_u8(vqmovun_s16(p01), vqmovun_s16(p23)));

            // 4. Transposed fc1 (32 outputs x 16 active inputs) via ARM SDOT.
            let b_ptr = st.fc1_b.as_ptr();
            let mut f0 = vld1q_s32(b_ptr);
            let mut f1 = vld1q_s32(b_ptr.add(4));
            let mut f2 = vld1q_s32(b_ptr.add(8));
            let mut f3 = vld1q_s32(b_ptr.add(12));
            let mut f4 = vld1q_s32(b_ptr.add(16));
            let mut f5 = vld1q_s32(b_ptr.add(20));
            let mut f6 = vld1q_s32(b_ptr.add(24));
            let mut f7 = vld1q_s32(b_ptr.add(28));
            let w1_base = st.fc1_w_t.as_ptr();

            macro_rules! fc1_chunk {
                ($lane:literal, $off:expr) => {{
                    let a = vreinterpretq_s8_u32(vdupq_laneq_u32::<$lane>(act0_u32));
                    let wp = w1_base.add($off);
                    f0 = vdotq_s32(f0, a, vld1q_s8(wp));
                    f1 = vdotq_s32(f1, a, vld1q_s8(wp.add(16)));
                    f2 = vdotq_s32(f2, a, vld1q_s8(wp.add(32)));
                    f3 = vdotq_s32(f3, a, vld1q_s8(wp.add(48)));
                    f4 = vdotq_s32(f4, a, vld1q_s8(wp.add(64)));
                    f5 = vdotq_s32(f5, a, vld1q_s8(wp.add(80)));
                    f6 = vdotq_s32(f6, a, vld1q_s8(wp.add(96)));
                    f7 = vdotq_s32(f7, a, vld1q_s8(wp.add(112)));
                }};
            }
            fc1_chunk!(0, 0);
            fc1_chunk!(1, 128);
            fc1_chunk!(2, 256);
            fc1_chunk!(3, 384);

            // 5. Clipped ReLU on fc1 -> 32 x i8, then fc2 (1 x 32) via 2 SDOTs.
            let q01 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(f0)),
                    vqmovn_s32(vshrq_n_s32::<6>(f1)),
                ),
                v127,
            );
            let q23 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(f2)),
                    vqmovn_s32(vshrq_n_s32::<6>(f3)),
                ),
                v127,
            );
            let q45 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(f4)),
                    vqmovn_s32(vshrq_n_s32::<6>(f5)),
                ),
                v127,
            );
            let q67 = vminq_s16(
                vcombine_s16(
                    vqmovn_s32(vshrq_n_s32::<6>(f6)),
                    vqmovn_s32(vshrq_n_s32::<6>(f7)),
                ),
                v127,
            );
            let act1_lo = vreinterpretq_s8_u8(vcombine_u8(vqmovun_s16(q01), vqmovun_s16(q23)));
            let act1_hi = vreinterpretq_s8_u8(vcombine_u8(vqmovun_s16(q45), vqmovun_s16(q67)));

            let w2 = st.fc2_w.as_ptr();
            let d2 = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), act1_lo, vld1q_s8(w2)),
                act1_hi,
                vld1q_s8(w2.add(16)),
            );
            let out = st.fc2_b + vaddvq_s32(d2);
            let fwd = fc0_15 * (600 * 16) / (127 * (1 << 6));
            (psqt + out + fwd) / 16
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    fn value(&self, pos: &Position) -> i32 {
        let pieces = pos.occ[2].count_ones() as usize;
        let bucket = (pieces - 1) / 4;
        let stm = pos.stm.idx();

        let cur = &pos.nnue_stack[pos.history.len()];
        let acc_us = &cur.acc[stm];
        let acc_them = &cur.acc[stm ^ 1];
        let psqt = (cur.psqt[stm][bucket] - cur.psqt[stm ^ 1][bucket]) / 2;

        // feature transformer output: u8[1024]
        let mut act = [0i8; FT_HALF];
        for j in 0..FT_HALF / 2 {
            let s0 = acc_us[j].clamp(0, 127) as i32;
            let s1 = acc_us[j + FT_HALF / 2].clamp(0, 127) as i32;
            act[j] = ((s0 * s1) >> 7) as i8;
        }
        for j in 0..FT_HALF / 2 {
            let s0 = acc_them[j].clamp(0, 127) as i32;
            let s1 = acc_them[j + FT_HALF / 2].clamp(0, 127) as i32;
            act[FT_HALF / 2 + j] = ((s0 * s1) >> 7) as i8;
        }

        let st = &self.stacks[bucket];

        let mut fc0 = [0i32; 16];
        for (i, out) in fc0.iter_mut().enumerate() {
            let row = &st.fc0_w[i * FT_HALF..(i + 1) * FT_HALF];
            let mut sum = st.fc0_b[i];
            for (w, a) in row.iter().zip(act.iter()) {
                sum += *w as i32 * *a as i32;
            }
            *out = sum;
        }

        let mut act0 = [0i8; 32];
        for (i, a) in act0.iter_mut().take(16).enumerate() {
            *a = (fc0[i] >> 6).clamp(0, 127) as i8;
        }

        let mut fc1 = [0i32; 32];
        for (i, out) in fc1.iter_mut().enumerate() {
            let row = &st.fc1_w[i * 32..(i + 1) * 32];
            let mut sum = st.fc1_b[i];
            for (w, a) in row.iter().zip(act0.iter()) {
                sum += *w as i32 * *a as i32;
            }
            *out = sum;
        }

        let mut act1 = [0i8; 32];
        for (i, a) in act1.iter_mut().enumerate() {
            *a = (fc1[i] >> 6).clamp(0, 127) as i8;
        }

        let mut out = st.fc2_b;
        for (w, a) in st.fc2_w.iter().zip(act1.iter()) {
            out += *w as i32 * *a as i32;
        }

        // fc0[15] is a learned "material" output rescaled to centipawns.
        let fwd = fc0[15] * (600 * 16) / (127 * (1 << 6));
        (psqt + out + fwd) / 16
    }

    /// Evaluation in centipawns (pawn = 100), side to move relative.
    pub fn evaluate(&self, pos: &Position) -> i32 {
        self.value(pos) * 100 / PAWN_VALUE_EG
    }
}

static NET: RwLock<Option<Arc<Nnue>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Bumped whenever the loaded net changes, so accumulators built for one net
/// are never reused with another.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// The piece changes of one ply (recorded at `make_move`) together with which
/// perspectives' own king moved. They are applied lazily, at evaluation time.
#[derive(Clone, Copy)]
pub struct Dirty {
    pub(crate) changes: [(u8, u8, bool); 6],
    pub(crate) n: u8,
    pub(crate) king_moved: [bool; 2],
    /// Non-zero token matching the `V5Finny` whose compact accumulator stack
    /// currently holds the evaluated V5 accumulator for this ply (`0` = dirty).
    pub(crate) v5_valid: u64,
}

impl Dirty {
    pub const fn empty() -> Dirty {
        Dirty {
            changes: [(EMPTY, 0u8, false); 6],
            n: 0,
            king_moved: [false, false],
            v5_valid: 0,
        }
    }
}

/// One ply's feature-transformer state. It is filled lazily at evaluation time
/// from the nearest computed ancestor plus the recorded move deltas, and is
/// never modified again afterwards, so `unmake_move` costs nothing. `generation`
/// guards against reusing state built for a different net.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Accumulator {
    pub(crate) acc: [[i16; ACC_MAX]; 2],
    pub(crate) psqt: [[i32; PSQT_BUCKETS]; 2],
    /// King square each perspective was accumulated for.  Needed by the
    /// Finny-style cache below to decide whether an ancestor's perspective
    /// can be reused after a king move (same king bucket => same features,
    /// only the king's own feature and any intervening deltas differ).
    pub(crate) king_sq: [u8; 2],
    pub(crate) computed: bool,
    pub(crate) generation: u64,
    /// 0 = Stockfish-15 HalfKAv2_hm, 1 = Patricia perspective core.  The two
    /// backends share this per-ply storage but their accumulators are not
    /// interchangeable.
    pub(crate) tag: u8,
    /// Patricia phase net index (0 = middlegame, 1 = endgame, 2 = sacrifice).
    /// Zero for the Stockfish-15 backend.
    pub(crate) net_idx: u8,
}

impl Accumulator {
    pub const fn new() -> Accumulator {
        Accumulator {
            acc: [[0; ACC_MAX]; 2],
            psqt: [[0; PSQT_BUCKETS]; 2],
            king_sq: [0; 2],
            computed: false,
            generation: 0,
            tag: 0,
            net_idx: 0,
        }
    }

    #[inline]
    fn valid(&self, gen: u64) -> bool {
        self.computed && self.generation == gen && self.tag == 0
    }
}

fn install(bytes: &[u8]) -> Result<(), String> {
    let net = Nnue::from_bytes(bytes)?;
    *NET.write().unwrap() = Some(Arc::new(net));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn load(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("nnue: read {path}: {e}"))?;
    install(&bytes)
}

/// Install the net that was compiled into the binary (`embed-net` feature).
#[cfg(feature = "embed-net")]
pub fn load_embedded() -> Result<(), String> {
    install(include_bytes!("../tools/nets/nn-6877cd24400e.nnue"))
}

pub fn unload() {
    ENABLED.store(false, Ordering::Relaxed);
    *NET.write().unwrap() = None;
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

#[cold]
fn grow_nnue_stacks(pos: &mut Position, ply: usize) {
    let target = (ply + 16).max(136);
    pos.nnue_stack.resize(target, Accumulator::new());
    pos.nnue_dirty.resize(target, Dirty::empty());
}

#[cold]
fn grow_dirty_only(pos: &mut Position, ply: usize) {
    let target = (ply + 16).max(136);
    pos.nnue_dirty.resize(target, Dirty::empty());
}

/// Record the piece changes of the move that just reached the current ply.
/// `king_moved` is the perspective whose own king moved (if any): every one of
/// that side's features changes king bucket, so it must be refreshed in full
/// rather than updated incrementally.
#[inline]
pub fn record_move(pos: &mut Position, changes: &[(u8, u8, bool)], king_moved: Option<usize>) {
    // Fast V5/V6 path: invalidate `v5_valid` in the same 32-byte `Dirty` cache line
    // without touching the 8 KB/ply `pos.nnue_stack` (eliminates write-allocate misses!).
    if crate::v5::is_enabled() {
        let ply = pos.history.len();
        if pos.nnue_dirty.len() <= ply {
            grow_dirty_only(pos, ply);
        }
        let d = &mut pos.nnue_dirty[ply];
        let n = changes.len();
        d.n = n as u8;
        d.changes[..n].copy_from_slice(changes);
        d.king_moved = [false, false];
        if let Some(p) = king_moved {
            d.king_moved[p] = true;
        }
        d.v5_valid = 0;
        return;
    }
    // Check SCReLU next (Vesper's v3/v4 backend): 1 atomic load on the hot path.
    if !crate::screlu::is_enabled()
        && !is_enabled()
        && !crate::patricia::is_enabled()
    {
        return;
    }
    let ply = pos.history.len();
    if pos.nnue_stack.len() <= ply {
        grow_nnue_stacks(pos, ply);
    }
    // Write directly in place without zero-initializing unused change slots.
    let d = &mut pos.nnue_dirty[ply];
    let n = changes.len();
    d.n = n as u8;
    d.changes[..n].copy_from_slice(changes);
    d.king_moved = [false, false];
    if let Some(p) = king_moved {
        d.king_moved[p] = true;
    }
    d.v5_valid = 0;
    pos.nnue_stack[ply].computed = false;
}

/// Snapshot the currently loaded net once before a search so hot-path
/// evaluations never acquire the `RwLock`.
pub fn snapshot() -> Option<Arc<Nnue>> {
    if !is_enabled() {
        return None;
    }
    NET.read().unwrap().as_ref().map(Arc::clone)
}

/// Evaluate using a pre-snapshotted net reference (no lock acquisition).
#[inline]
pub fn try_evaluate_with(pos: &mut Position, net: &Nnue) -> i32 {
    try_evaluate_with_finny(pos, net, None)
}

/// Evaluate using a pre-snapshotted net reference and optional per-searcher
/// Finny cache for fast incremental king-move refreshes.
#[inline]
pub fn try_evaluate_with_finny(
    pos: &mut Position,
    net: &Nnue,
    finny: Option<&mut FinnyTable>,
) -> i32 {
    let ply = pos.history.len();
    while pos.nnue_stack.len() <= ply {
        pos.nnue_stack.push(Accumulator::new());
        pos.nnue_dirty.push(Dirty::empty());
    }
    net.ensure_with_finny(pos, finny);
    net.evaluate(pos)
}

/// Side-to-move-relative evaluation, or `None` when no net is loaded.
#[inline]
pub fn try_evaluate(pos: &mut Position) -> Option<i32> {
    if !is_enabled() {
        return None;
    }
    let guard = NET.read().unwrap();
    let net = guard.as_ref()?;
    Some(try_evaluate_with(pos, net))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    #[test]
    fn rejects_short_blob() {
        assert!(Nnue::from_bytes(&[0u8; 8]).is_err());
    }

    #[test]
    fn rejects_bad_version() {
        let mut bytes = vec![0u8; 64];
        bytes[..4].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
        assert!(Nnue::from_bytes(&bytes).is_err());
    }

    /// The net is a 47 MB artifact under tools/nets/, so this regression test
    /// only runs where it has been downloaded. Expected values were produced
    /// by `tools/sf_nnue.py` and cross-checked against Stockfish 15 itself.
    #[test]
    fn matches_stockfish_reference() {
        const PATH: &str = "tools/nets/nn-6877cd24400e.nnue";
        // (fen, Stockfish-15 NNUE value in internal units, pawn = 208)
        const REFERENCE: &[(&str, i32)] = &[
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 47),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 193),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", -145),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 205),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 473),
            ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 2381),
            ("1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1", -1352),
            ("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", 508),
            ("k7/8/8/8/8/8/R7/R6K w - - 0 1", 2731),
            ("8/8/8/8/8/8/8/K6k w - - 0 1", 92),
            ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", 1738),
            ("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", -1328),
            ("4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1", -2890),
            ("8/8/4k3/8/2p5/8/4P3/4K3 w - - 0 1", -17),
            ("2r3k1/ppp2ppp/8/3p4/3P4/8/PPP2PPP/2R3K1 w - - 0 1", 54),
            ("8/5k2/8/8/8/8/5K2/8 w - - 0 1", 16),
            ("Q7/8/8/8/8/8/8/k6K w - - 0 1", 3022),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 43),
            ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 52),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1", -112),
        ];
        let Ok(bytes) = std::fs::read(PATH) else {
            eprintln!("skipping: {PATH} not present");
            return;
        };
        let net = Nnue::from_bytes(&bytes).expect("net parses");
        for &(fen, want) in REFERENCE {
            let mut pos = Position::from_fen(fen);
            net.ensure(&mut pos);
            assert_eq!(net.value(&pos), want, "value mismatch for {fen}");
        }
    }

    /// Walking a game with make/unmake must leave each ply's lazily built
    /// accumulator bit-identical to a from-scratch refresh of that position.
    #[test]
    fn accumulator_matches_refresh() {
        const PATH: &str = "tools/nets/nn-6877cd24400e.nnue";
        let Ok(bytes) = std::fs::read(PATH) else {
            eprintln!("skipping: {PATH} not present");
            return;
        };
        *NET.write().unwrap() = Some(Arc::new(Nnue::from_bytes(&bytes).expect("net parses")));
        ENABLED.store(true, Ordering::Relaxed);
        GENERATION.fetch_add(1, Ordering::Relaxed);
        let net = Nnue::from_bytes(&bytes).unwrap();

        let check = |pos: &Position, what: &str| {
            let ply = pos.history.len();
            let cur = &pos.nnue_stack[ply];
            assert!(cur.computed, "ply {ply} not computed: {what}");
            for persp in 0..2 {
                let (acc, psqt) = net.accumulate(pos, persp);
                assert_eq!(&cur.acc[persp][..FT_HALF], &acc[..], "acc[{persp}] {what}");
                assert_eq!(cur.psqt[persp], psqt, "psqt[{persp}] {what}");
            }
        };

        let mut pos = Position::startpos();
        let ucis = [
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1", "f8e7",
            "d2d4", "e5d4", "f3d4", "g8f6", "b1c3", "e8g8", "c1g5", "c6c5", "d4f3", "c8e6",
        ];
        let mut played = Vec::new();
        for uci in ucis {
            let m = pos.parse_uci_move(uci).unwrap_or_else(|| panic!("illegal {uci}"));
            pos.make_move(m);
            played.push(m);
            let _ = try_evaluate(&mut pos);
            check(&pos, uci);
        }
        for m in played.into_iter().rev() {
            pos.unmake_move(m);
            let _ = try_evaluate(&mut pos);
            check(&pos, &format!("unmake {}", m.to_uci()));
        }

        // Several moves made without evaluating in between: the lazy update must
        // still land on the right accumulator when finally forced.
        {
            let mut pos = Position::startpos();
            for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"] {
                let m = pos.parse_uci_move(uci).unwrap_or_else(|| panic!("illegal {uci}"));
                pos.make_move(m);
            }
            let _ = try_evaluate(&mut pos);
            check(&pos, "uninterrupted 6-ply descent");
        }

        // Tricky deltas: en passant, promotion, castling and a king capture.
        for (fen, moves) in [
            ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", &["e5f6"][..]),
            ("8/P6k/8/8/8/8/6K1/8 w - - 0 1", &["a7a8q"][..]),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &["e1g1", "e8c8"][..]),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &["e2e4", "d7d5", "e4d5"][..]),
        ] {
            let mut pos = Position::from_fen(fen);
            let mut ms = Vec::new();
            for uci in moves {
                let m = pos.parse_uci_move(uci).unwrap_or_else(|| panic!("illegal {uci}"));
                pos.make_move(m);
                ms.push(m);
                let _ = try_evaluate(&mut pos);
                check(&pos, &format!("{uci} ({fen})"));
            }
            for m in ms.into_iter().rev() {
                pos.unmake_move(m);
            }
        }
        unload();
    }

    /// Finny-cached king refreshes (including castling and mirror flips) must
    /// produce bit-identical accumulators and evaluations to from-scratch refreshes.
    #[test]
    fn finny_matches_refresh() {
        const PATH: &str = "tools/nets/nn-6877cd24400e.nnue";
        let Ok(bytes) = std::fs::read(PATH) else {
            eprintln!("skipping: {PATH} not present");
            return;
        };
        let net = Nnue::from_bytes(&bytes).expect("net parses");
        let mut finny = FinnyTable::new();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        ];
        // Note: construct a fresh Position from each resulting FEN so we do not
        // rely on global `ENABLED` (which runs concurrently with other tests)
        // and every call exercises `refresh_finny` directly.
        for fen in fens {
            let mut pos = Position::from_fen(fen);
            let mut pos_ref = pos.clone();
            let v_f = try_evaluate_with_finny(&mut pos, &net, Some(&mut finny));
            let v_r = try_evaluate_with(&mut pos_ref, &net);
            assert_eq!(v_f, v_r, "root mismatch for {fen}");
            let mut ml = crate::movegen::MoveList::new();
            pos.generate_pseudo(&mut ml);
            for i in 0..ml.len {
                let m = ml.get(i);
                pos.make_move(m);
                if !pos.in_check(pos.stm.flip()) {
                    let child_fen = pos.fen();
                    let mut p_finny = Position::from_fen(&child_fen);
                    let mut p_ref = Position::from_fen(&child_fen);
                    let vf = try_evaluate_with_finny(&mut p_finny, &net, Some(&mut finny));
                    let vr = try_evaluate_with(&mut p_ref, &net);
                    assert_eq!(vf, vr, "finny mismatch after {} in {fen}", m.to_uci());
                }
                pos.unmake_move(m);
            }
        }
    }
}
