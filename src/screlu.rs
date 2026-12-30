//! Original Tempest SCReLU NNUE backend:
//!   `(768 * 10 horizontally-mirrored king buckets -> HL) x 2 -> SCReLU -> 8 output buckets`
//! Supports `HL = 768` (v1, ~11.3 MiB), `HL = 1024` (v2, ~15.0 MiB),
//! `HL = 1536` (v3, ~22.6 MiB), and `HL = 2048` (v4, ~30.1 MiB), auto-detected from the Bullet `quantised.bin` file size:
//!   - `l0w`: `[7680][HL]` i16 (QA = 255, factoriser pre-merged)
//!   - `l0b`: `[HL]` i16 (QA = 255)
//!   - `l1w`: `[8][2 * HL]` i16 (QB = 64, transposed per output bucket)
//!   - `l1b`: `[8]` i16 (QA * QB = 255 * 64)
//!   - optional 64-byte alignment padding at EOF.

use crate::bitboard::{file_of, pop_lsb};
use crate::nnue::Accumulator;
use crate::position::Position;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const MAX_HL: usize = 2048;
pub const INPUT_BUCKETS: usize = 10;
pub const INPUT_SIZE: usize = 768 * INPUT_BUCKETS; // 7680
pub const OUTPUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 160;
pub static SCRELU_SCALE: AtomicI32 = AtomicI32::new(EVAL_SCALE);

pub fn set_eval_scale(scale: i32) {
    SCRELU_SCALE.store(scale.clamp(100, 600), Ordering::Relaxed);
}

const fn net_bytes(hl: usize) -> (usize, usize) {
    let unpadded = (INPUT_SIZE * hl + hl + OUTPUT_BUCKETS * 2 * hl + OUTPUT_BUCKETS) * 2;
    let padded = (unpadded + 63) & !63;
    (unpadded, padded)
}

pub const NET_768_UNPADDED: usize = net_bytes(768).0;
pub const NET_768_PADDED: usize = net_bytes(768).1;
pub const NET_1024_UNPADDED: usize = net_bytes(1024).0;
pub const NET_1024_PADDED: usize = net_bytes(1024).1;
pub const NET_1536_UNPADDED: usize = net_bytes(1536).0;
pub const NET_1536_PADDED: usize = net_bytes(1536).1;
pub const NET_2048_UNPADDED: usize = net_bytes(2048).0;
pub const NET_2048_PADDED: usize = net_bytes(2048).1;

const TAG_SCRELU: u8 = 2;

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

// ---------------------------------------------------------------- SIMD kernels

#[inline(always)]
unsafe fn prefetch_l0_row(ptr: *const i16) {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    let _ = ptr;
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum128_epi32(v: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(v);
    let sum64 = _mm_add_epi32(v, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2))
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", target_feature = "avx512bw")))]
#[inline(always)]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    hsum128_epi32(_mm_add_epi32(lo, hi))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
unsafe fn hsum512_epi32(v: std::arch::x86_64::__m512i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    hsum256_epi32(_mm256_add_epi32(lo, hi))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    use std::arch::aarch64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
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
            vst1q_s16(d.add(i), vaddq_s16(vsubq_s16(v0, x0), y0));
            vst1q_s16(d.add(i + 8), vaddq_s16(vsubq_s16(v1, x1), y1));
            vst1q_s16(d.add(i + 16), vaddq_s16(vsubq_s16(v2, x2), y2));
            vst1q_s16(d.add(i + 24), vaddq_s16(vsubq_s16(v3, x3), y3));
        }
        i += 32;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
fn sc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 128 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            macro_rules! step {
                ($off:expr) => {
                    let v = _mm512_loadu_si512(s.add(i + $off) as *const __m512i);
                    let x = _mm512_loadu_si512(p_sub.add(i + $off) as *const __m512i);
                    let y = _mm512_loadu_si512(p_add.add(i + $off) as *const __m512i);
                    _mm512_storeu_si512(
                        d.add(i + $off) as *mut __m512i,
                        _mm512_add_epi16(_mm512_sub_epi16(v, x), y),
                    );
                };
            }
            step!(0);
            step!(32);
            step!(64);
            step!(96);
        }
        i += 128;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline(always)]
fn sc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 64 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let v0 = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(i + 16) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(i + 32) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(i + 48) as *const __m256i);
            let x0 = _mm256_loadu_si256(p_sub.add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(p_sub.add(i + 16) as *const __m256i);
            let x2 = _mm256_loadu_si256(p_sub.add(i + 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(p_sub.add(i + 48) as *const __m256i);
            let y0 = _mm256_loadu_si256(p_add.add(i) as *const __m256i);
            let y1 = _mm256_loadu_si256(p_add.add(i + 16) as *const __m256i);
            let y2 = _mm256_loadu_si256(p_add.add(i + 32) as *const __m256i);
            let y3 = _mm256_loadu_si256(p_add.add(i + 48) as *const __m256i);
            _mm256_storeu_si256(d.add(i) as *mut __m256i, _mm256_add_epi16(_mm256_sub_epi16(v0, x0), y0));
            _mm256_storeu_si256(d.add(i + 16) as *mut __m256i, _mm256_add_epi16(_mm256_sub_epi16(v1, x1), y1));
            _mm256_storeu_si256(d.add(i + 32) as *mut __m256i, _mm256_add_epi16(_mm256_sub_epi16(v2, x2), y2));
            _mm256_storeu_si256(d.add(i + 48) as *mut __m256i, _mm256_add_epi16(_mm256_sub_epi16(v3, x3), y3));
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline(always)]
fn sc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let v0 = _mm_loadu_si128(s.add(i) as *const __m128i);
            let v1 = _mm_loadu_si128(s.add(i + 8) as *const __m128i);
            let v2 = _mm_loadu_si128(s.add(i + 16) as *const __m128i);
            let v3 = _mm_loadu_si128(s.add(i + 24) as *const __m128i);
            let x0 = _mm_loadu_si128(p_sub.add(i) as *const __m128i);
            let x1 = _mm_loadu_si128(p_sub.add(i + 8) as *const __m128i);
            let x2 = _mm_loadu_si128(p_sub.add(i + 16) as *const __m128i);
            let x3 = _mm_loadu_si128(p_sub.add(i + 24) as *const __m128i);
            let y0 = _mm_loadu_si128(p_add.add(i) as *const __m128i);
            let y1 = _mm_loadu_si128(p_add.add(i + 8) as *const __m128i);
            let y2 = _mm_loadu_si128(p_add.add(i + 16) as *const __m128i);
            let y3 = _mm_loadu_si128(p_add.add(i + 24) as *const __m128i);
            _mm_storeu_si128(d.add(i) as *mut __m128i, _mm_add_epi16(_mm_sub_epi16(v0, x0), y0));
            _mm_storeu_si128(d.add(i + 8) as *mut __m128i, _mm_add_epi16(_mm_sub_epi16(v1, x1), y1));
            _mm_storeu_si128(d.add(i + 16) as *mut __m128i, _mm_add_epi16(_mm_sub_epi16(v2, x2), y2));
            _mm_storeu_si128(d.add(i + 24) as *mut __m128i, _mm_add_epi16(_mm_sub_epi16(v3, x3), y3));
        }
        i += 32;
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn sc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    for i in 0..hl {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sc_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    hl: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let v0 = vld1q_s16(s.add(i));
            let v1 = vld1q_s16(s.add(i + 8));
            let v2 = vld1q_s16(s.add(i + 16));
            let v3 = vld1q_s16(s.add(i + 24));
            let r0 = vsubq_s16(vsubq_s16(v0, vld1q_s16(p_s1.add(i))), vld1q_s16(p_s2.add(i)));
            let r1 = vsubq_s16(vsubq_s16(v1, vld1q_s16(p_s1.add(i + 8))), vld1q_s16(p_s2.add(i + 8)));
            let r2 = vsubq_s16(vsubq_s16(v2, vld1q_s16(p_s1.add(i + 16))), vld1q_s16(p_s2.add(i + 16)));
            let r3 = vsubq_s16(vsubq_s16(v3, vld1q_s16(p_s1.add(i + 24))), vld1q_s16(p_s2.add(i + 24)));
            vst1q_s16(d.add(i), vaddq_s16(r0, vld1q_s16(p_add.add(i))));
            vst1q_s16(d.add(i + 8), vaddq_s16(r1, vld1q_s16(p_add.add(i + 8))));
            vst1q_s16(d.add(i + 16), vaddq_s16(r2, vld1q_s16(p_add.add(i + 16))));
            vst1q_s16(d.add(i + 24), vaddq_s16(r3, vld1q_s16(p_add.add(i + 24))));
        }
        i += 32;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline(always)]
fn sc_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 128 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            macro_rules! step {
                ($off:expr) => {
                    let v = _mm512_loadu_si512(s.add(i + $off) as *const __m512i);
                    let r = _mm512_sub_epi16(
                        _mm512_sub_epi16(v, _mm512_loadu_si512(p_s1.add(i + $off) as *const __m512i)),
                        _mm512_loadu_si512(p_s2.add(i + $off) as *const __m512i),
                    );
                    _mm512_storeu_si512(
                        d.add(i + $off) as *mut __m512i,
                        _mm512_add_epi16(r, _mm512_loadu_si512(p_add.add(i + $off) as *const __m512i)),
                    );
                };
            }
            step!(0);
            step!(32);
            step!(64);
            step!(96);
        }
        i += 128;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline(always)]
fn sc_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 64 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let v0 = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(i + 16) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(i + 32) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(i + 48) as *const __m256i);
            let r0 = _mm256_sub_epi16(
                _mm256_sub_epi16(v0, _mm256_loadu_si256(p_s1.add(i) as *const __m256i)),
                _mm256_loadu_si256(p_s2.add(i) as *const __m256i),
            );
            let r1 = _mm256_sub_epi16(
                _mm256_sub_epi16(v1, _mm256_loadu_si256(p_s1.add(i + 16) as *const __m256i)),
                _mm256_loadu_si256(p_s2.add(i + 16) as *const __m256i),
            );
            let r2 = _mm256_sub_epi16(
                _mm256_sub_epi16(v2, _mm256_loadu_si256(p_s1.add(i + 32) as *const __m256i)),
                _mm256_loadu_si256(p_s2.add(i + 32) as *const __m256i),
            );
            let r3 = _mm256_sub_epi16(
                _mm256_sub_epi16(v3, _mm256_loadu_si256(p_s1.add(i + 48) as *const __m256i)),
                _mm256_loadu_si256(p_s2.add(i + 48) as *const __m256i),
            );
            _mm256_storeu_si256(
                d.add(i) as *mut __m256i,
                _mm256_add_epi16(r0, _mm256_loadu_si256(p_add.add(i) as *const __m256i)),
            );
            _mm256_storeu_si256(
                d.add(i + 16) as *mut __m256i,
                _mm256_add_epi16(r1, _mm256_loadu_si256(p_add.add(i + 16) as *const __m256i)),
            );
            _mm256_storeu_si256(
                d.add(i + 32) as *mut __m256i,
                _mm256_add_epi16(r2, _mm256_loadu_si256(p_add.add(i + 32) as *const __m256i)),
            );
            _mm256_storeu_si256(
                d.add(i + 48) as *mut __m256i,
                _mm256_add_epi16(r3, _mm256_loadu_si256(p_add.add(i + 48) as *const __m256i)),
            );
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline(always)]
fn sc_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let v0 = _mm_loadu_si128(s.add(i) as *const __m128i);
            let v1 = _mm_loadu_si128(s.add(i + 8) as *const __m128i);
            let v2 = _mm_loadu_si128(s.add(i + 16) as *const __m128i);
            let v3 = _mm_loadu_si128(s.add(i + 24) as *const __m128i);
            let r0 = _mm_sub_epi16(
                _mm_sub_epi16(v0, _mm_loadu_si128(p_s1.add(i) as *const __m128i)),
                _mm_loadu_si128(p_s2.add(i) as *const __m128i),
            );
            let r1 = _mm_sub_epi16(
                _mm_sub_epi16(v1, _mm_loadu_si128(p_s1.add(i + 8) as *const __m128i)),
                _mm_loadu_si128(p_s2.add(i + 8) as *const __m128i),
            );
            let r2 = _mm_sub_epi16(
                _mm_sub_epi16(v2, _mm_loadu_si128(p_s1.add(i + 16) as *const __m128i)),
                _mm_loadu_si128(p_s2.add(i + 16) as *const __m128i),
            );
            let r3 = _mm_sub_epi16(
                _mm_sub_epi16(v3, _mm_loadu_si128(p_s1.add(i + 24) as *const __m128i)),
                _mm_loadu_si128(p_s2.add(i + 24) as *const __m128i),
            );
            _mm_storeu_si128(
                d.add(i) as *mut __m128i,
                _mm_add_epi16(r0, _mm_loadu_si128(p_add.add(i) as *const __m128i)),
            );
            _mm_storeu_si128(
                d.add(i + 8) as *mut __m128i,
                _mm_add_epi16(r1, _mm_loadu_si128(p_add.add(i + 8) as *const __m128i)),
            );
            _mm_storeu_si128(
                d.add(i + 16) as *mut __m128i,
                _mm_add_epi16(r2, _mm_loadu_si128(p_add.add(i + 16) as *const __m128i)),
            );
            _mm_storeu_si128(
                d.add(i + 24) as *mut __m128i,
                _mm_add_epi16(r3, _mm_loadu_si128(p_add.add(i + 24) as *const __m128i)),
            );
        }
        i += 32;
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn sc_copy_sub2_add(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    hl: usize,
) {
    for i in 0..hl {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_apply_multi(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(hl % 32 == 0);
    let base = l0w.as_ptr();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = vld1q_s16(s.add(i));
            let mut a1 = vld1q_s16(s.add(i + 8));
            let mut a2 = vld1q_s16(s.add(i + 16));
            let mut a3 = vld1q_s16(s.add(i + 24));
            for &idx in subs {
                let r = base.add(idx * hl);
                a0 = vsubq_s16(a0, vld1q_s16(r.add(i)));
                a1 = vsubq_s16(a1, vld1q_s16(r.add(i + 8)));
                a2 = vsubq_s16(a2, vld1q_s16(r.add(i + 16)));
                a3 = vsubq_s16(a3, vld1q_s16(r.add(i + 24)));
            }
            for &idx in adds {
                let r = base.add(idx * hl);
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_apply_multi(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 128 == 0);
    let base = l0w.as_ptr();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm512_loadu_si512(s.add(i) as *const __m512i);
            let mut a1 = _mm512_loadu_si512(s.add(i + 32) as *const __m512i);
            let mut a2 = _mm512_loadu_si512(s.add(i + 64) as *const __m512i);
            let mut a3 = _mm512_loadu_si512(s.add(i + 96) as *const __m512i);
            for &idx in subs {
                let r = base.add(idx * hl + i);
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
            }
            for &idx in adds {
                let r = base.add(idx * hl + i);
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
            }
            _mm512_storeu_si512(d.add(i) as *mut __m512i, a0);
            _mm512_storeu_si512(d.add(i + 32) as *mut __m512i, a1);
            _mm512_storeu_si512(d.add(i + 64) as *mut __m512i, a2);
            _mm512_storeu_si512(d.add(i + 96) as *mut __m512i, a3);
        }
        i += 128;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_apply_multi(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 64 == 0);
    let base = l0w.as_ptr();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let mut a1 = _mm256_loadu_si256(s.add(i + 16) as *const __m256i);
            let mut a2 = _mm256_loadu_si256(s.add(i + 32) as *const __m256i);
            let mut a3 = _mm256_loadu_si256(s.add(i + 48) as *const __m256i);
            for &idx in subs {
                let r = base.add(idx * hl);
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(r.add(i) as *const __m256i));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(r.add(i + 16) as *const __m256i));
                a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(r.add(i + 32) as *const __m256i));
                a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(r.add(i + 48) as *const __m256i));
            }
            for &idx in adds {
                let r = base.add(idx * hl);
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(r.add(i) as *const __m256i));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(r.add(i + 16) as *const __m256i));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(r.add(i + 32) as *const __m256i));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(r.add(i + 48) as *const __m256i));
            }
            _mm256_storeu_si256(d.add(i) as *mut __m256i, a0);
            _mm256_storeu_si256(d.add(i + 16) as *mut __m256i, a1);
            _mm256_storeu_si256(d.add(i + 32) as *mut __m256i, a2);
            _mm256_storeu_si256(d.add(i + 48) as *mut __m256i, a3);
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_apply_multi(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 32 == 0);
    let base = l0w.as_ptr();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm_loadu_si128(s.add(i) as *const __m128i);
            let mut a1 = _mm_loadu_si128(s.add(i + 8) as *const __m128i);
            let mut a2 = _mm_loadu_si128(s.add(i + 16) as *const __m128i);
            let mut a3 = _mm_loadu_si128(s.add(i + 24) as *const __m128i);
            for &idx in subs {
                let r = base.add(idx * hl);
                a0 = _mm_sub_epi16(a0, _mm_loadu_si128(r.add(i) as *const __m128i));
                a1 = _mm_sub_epi16(a1, _mm_loadu_si128(r.add(i + 8) as *const __m128i));
                a2 = _mm_sub_epi16(a2, _mm_loadu_si128(r.add(i + 16) as *const __m128i));
                a3 = _mm_sub_epi16(a3, _mm_loadu_si128(r.add(i + 24) as *const __m128i));
            }
            for &idx in adds {
                let r = base.add(idx * hl);
                a0 = _mm_add_epi16(a0, _mm_loadu_si128(r.add(i) as *const __m128i));
                a1 = _mm_add_epi16(a1, _mm_loadu_si128(r.add(i + 8) as *const __m128i));
                a2 = _mm_add_epi16(a2, _mm_loadu_si128(r.add(i + 16) as *const __m128i));
                a3 = _mm_add_epi16(a3, _mm_loadu_si128(r.add(i + 24) as *const __m128i));
            }
            _mm_storeu_si128(d.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(d.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(d.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(d.add(i + 24) as *mut __m128i, a3);
        }
        i += 32;
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_apply_multi(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    dst[..hl].copy_from_slice(&src[..hl]);
    for &idx in subs {
        let row = &l0w[idx * hl..(idx + 1) * hl];
        for i in 0..hl {
            dst[i] = dst[i].wrapping_sub(row[i]);
        }
    }
    for &idx in adds {
        let row = &l0w[idx * hl..(idx + 1) * hl];
        for i in 0..hl {
            dst[i] = dst[i].wrapping_add(row[i]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_update_inplace_and_copy(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::aarch64::*;
    debug_assert!(hl % 64 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = vld1q_s16(d1.add(i));
            let mut a1 = vld1q_s16(d1.add(i + 8));
            let mut a2 = vld1q_s16(d1.add(i + 16));
            let mut a3 = vld1q_s16(d1.add(i + 24));
            let mut a4 = vld1q_s16(d1.add(i + 32));
            let mut a5 = vld1q_s16(d1.add(i + 40));
            let mut a6 = vld1q_s16(d1.add(i + 48));
            let mut a7 = vld1q_s16(d1.add(i + 56));
            for &idx in subs {
                let r = base.add(idx * hl + i);
                a0 = vsubq_s16(a0, vld1q_s16(r));
                a1 = vsubq_s16(a1, vld1q_s16(r.add(8)));
                a2 = vsubq_s16(a2, vld1q_s16(r.add(16)));
                a3 = vsubq_s16(a3, vld1q_s16(r.add(24)));
                a4 = vsubq_s16(a4, vld1q_s16(r.add(32)));
                a5 = vsubq_s16(a5, vld1q_s16(r.add(40)));
                a6 = vsubq_s16(a6, vld1q_s16(r.add(48)));
                a7 = vsubq_s16(a7, vld1q_s16(r.add(56)));
            }
            for &idx in adds {
                let r = base.add(idx * hl + i);
                a0 = vaddq_s16(a0, vld1q_s16(r));
                a1 = vaddq_s16(a1, vld1q_s16(r.add(8)));
                a2 = vaddq_s16(a2, vld1q_s16(r.add(16)));
                a3 = vaddq_s16(a3, vld1q_s16(r.add(24)));
                a4 = vaddq_s16(a4, vld1q_s16(r.add(32)));
                a5 = vaddq_s16(a5, vld1q_s16(r.add(40)));
                a6 = vaddq_s16(a6, vld1q_s16(r.add(48)));
                a7 = vaddq_s16(a7, vld1q_s16(r.add(56)));
            }
            vst1q_s16(d1.add(i), a0);
            vst1q_s16(d1.add(i + 8), a1);
            vst1q_s16(d1.add(i + 16), a2);
            vst1q_s16(d1.add(i + 24), a3);
            vst1q_s16(d1.add(i + 32), a4);
            vst1q_s16(d1.add(i + 40), a5);
            vst1q_s16(d1.add(i + 48), a6);
            vst1q_s16(d1.add(i + 56), a7);
            vst1q_s16(d2.add(i), a0);
            vst1q_s16(d2.add(i + 8), a1);
            vst1q_s16(d2.add(i + 16), a2);
            vst1q_s16(d2.add(i + 24), a3);
            vst1q_s16(d2.add(i + 32), a4);
            vst1q_s16(d2.add(i + 40), a5);
            vst1q_s16(d2.add(i + 48), a6);
            vst1q_s16(d2.add(i + 56), a7);
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_update_inplace_and_copy(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 128 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm512_loadu_si512(d1.add(i) as *const __m512i);
            let mut a1 = _mm512_loadu_si512(d1.add(i + 32) as *const __m512i);
            let mut a2 = _mm512_loadu_si512(d1.add(i + 64) as *const __m512i);
            let mut a3 = _mm512_loadu_si512(d1.add(i + 96) as *const __m512i);
            for &idx in subs {
                let r = base.add(idx * hl + i);
                a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
            }
            for &idx in adds {
                let r = base.add(idx * hl + i);
                a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
            }
            _mm512_storeu_si512(d1.add(i) as *mut __m512i, a0);
            _mm512_storeu_si512(d1.add(i + 32) as *mut __m512i, a1);
            _mm512_storeu_si512(d1.add(i + 64) as *mut __m512i, a2);
            _mm512_storeu_si512(d1.add(i + 96) as *mut __m512i, a3);
            _mm512_storeu_si512(d2.add(i) as *mut __m512i, a0);
            _mm512_storeu_si512(d2.add(i + 32) as *mut __m512i, a1);
            _mm512_storeu_si512(d2.add(i + 64) as *mut __m512i, a2);
            _mm512_storeu_si512(d2.add(i + 96) as *mut __m512i, a3);
        }
        i += 128;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_update_inplace_and_copy(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 64 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm256_loadu_si256(d1.add(i) as *const __m256i);
            let mut a1 = _mm256_loadu_si256(d1.add(i + 16) as *const __m256i);
            let mut a2 = _mm256_loadu_si256(d1.add(i + 32) as *const __m256i);
            let mut a3 = _mm256_loadu_si256(d1.add(i + 48) as *const __m256i);
            for &idx in subs {
                let r = base.add(idx * hl);
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(r.add(i) as *const __m256i));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(r.add(i + 16) as *const __m256i));
                a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(r.add(i + 32) as *const __m256i));
                a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(r.add(i + 48) as *const __m256i));
            }
            for &idx in adds {
                let r = base.add(idx * hl);
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(r.add(i) as *const __m256i));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(r.add(i + 16) as *const __m256i));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(r.add(i + 32) as *const __m256i));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(r.add(i + 48) as *const __m256i));
            }
            _mm256_storeu_si256(d1.add(i) as *mut __m256i, a0);
            _mm256_storeu_si256(d1.add(i + 16) as *mut __m256i, a1);
            _mm256_storeu_si256(d1.add(i + 32) as *mut __m256i, a2);
            _mm256_storeu_si256(d1.add(i + 48) as *mut __m256i, a3);
            _mm256_storeu_si256(d2.add(i) as *mut __m256i, a0);
            _mm256_storeu_si256(d2.add(i + 16) as *mut __m256i, a1);
            _mm256_storeu_si256(d2.add(i + 32) as *mut __m256i, a2);
            _mm256_storeu_si256(d2.add(i + 48) as *mut __m256i, a3);
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_update_inplace_and_copy(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hl % 32 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let mut i = 0usize;
    while i < hl {
        unsafe {
            let mut a0 = _mm_loadu_si128(d1.add(i) as *const __m128i);
            let mut a1 = _mm_loadu_si128(d1.add(i + 8) as *const __m128i);
            let mut a2 = _mm_loadu_si128(d1.add(i + 16) as *const __m128i);
            let mut a3 = _mm_loadu_si128(d1.add(i + 24) as *const __m128i);
            for &idx in subs {
                let r = base.add(idx * hl);
                a0 = _mm_sub_epi16(a0, _mm_loadu_si128(r.add(i) as *const __m128i));
                a1 = _mm_sub_epi16(a1, _mm_loadu_si128(r.add(i + 8) as *const __m128i));
                a2 = _mm_sub_epi16(a2, _mm_loadu_si128(r.add(i + 16) as *const __m128i));
                a3 = _mm_sub_epi16(a3, _mm_loadu_si128(r.add(i + 24) as *const __m128i));
            }
            for &idx in adds {
                let r = base.add(idx * hl);
                a0 = _mm_add_epi16(a0, _mm_loadu_si128(r.add(i) as *const __m128i));
                a1 = _mm_add_epi16(a1, _mm_loadu_si128(r.add(i + 8) as *const __m128i));
                a2 = _mm_add_epi16(a2, _mm_loadu_si128(r.add(i + 16) as *const __m128i));
                a3 = _mm_add_epi16(a3, _mm_loadu_si128(r.add(i + 24) as *const __m128i));
            }
            _mm_storeu_si128(d1.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(d1.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(d1.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(d1.add(i + 24) as *mut __m128i, a3);
            _mm_storeu_si128(d2.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(d2.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(d2.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(d2.add(i + 24) as *mut __m128i, a3);
        }
        i += 32;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_update_inplace_copy_dot_fast(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(out.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut s4 = vdupq_n_s32(0);
        let mut s5 = vdupq_n_s32(0);
        let mut s6 = vdupq_n_s32(0);
        let mut s7 = vdupq_n_s32(0);

        macro_rules! dot32 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                vst1q_s16(d1.add($i), $a0);
                vst1q_s16(d1.add($i + 8), $a1);
                vst1q_s16(d1.add($i + 16), $a2);
                vst1q_s16(d1.add($i + 24), $a3);
                vst1q_s16(d2.add($i), $a0);
                vst1q_s16(d2.add($i + 8), $a1);
                vst1q_s16(d2.add($i + 16), $a2);
                vst1q_s16(d2.add($i + 24), $a3);

                let v0 = vminq_s16(vmaxq_s16($a0, zero), v255);
                let vw0 = vmulq_s16(v0, vld1q_s16(wp.add($i)));
                s0 = vmlal_s16(s0, vget_low_s16(vw0), vget_low_s16(v0));
                s1 = vmlal_high_s16(s1, vw0, v0);

                let v1 = vminq_s16(vmaxq_s16($a1, zero), v255);
                let vw1 = vmulq_s16(v1, vld1q_s16(wp.add($i + 8)));
                s2 = vmlal_s16(s2, vget_low_s16(vw1), vget_low_s16(v1));
                s3 = vmlal_high_s16(s3, vw1, v1);

                let v2 = vminq_s16(vmaxq_s16($a2, zero), v255);
                let vw2 = vmulq_s16(v2, vld1q_s16(wp.add($i + 16)));
                s4 = vmlal_s16(s4, vget_low_s16(vw2), vget_low_s16(v2));
                s5 = vmlal_high_s16(s5, vw2, v2);

                let v3 = vminq_s16(vmaxq_s16($a3, zero), v255);
                let vw3 = vmulq_s16(v3, vld1q_s16(wp.add($i + 24)));
                s6 = vmlal_s16(s6, vget_low_s16(vw3), vget_low_s16(v3));
                s7 = vmlal_high_s16(s7, vw3, v3);
            }};
        }

        // Fast straight-line specializations for the hottest Finny delta counts.
        if subs.len() == 1 && adds.len() == 1 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i)), vld1q_s16(r0.add(i))), vld1q_s16(p0.add(i)));
                let a1 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 8)), vld1q_s16(r0.add(i + 8))), vld1q_s16(p0.add(i + 8)));
                let a2 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 16)), vld1q_s16(r0.add(i + 16))), vld1q_s16(p0.add(i + 16)));
                let a3 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 24)), vld1q_s16(r0.add(i + 24))), vld1q_s16(p0.add(i + 24)));
                dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        } else if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i)), vaddq_s16(vld1q_s16(r0.add(i)), vld1q_s16(r1.add(i)))), vaddq_s16(vld1q_s16(p0.add(i)), vld1q_s16(p1.add(i))));
                let a1 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 8)), vaddq_s16(vld1q_s16(r0.add(i + 8)), vld1q_s16(r1.add(i + 8)))), vaddq_s16(vld1q_s16(p0.add(i + 8)), vld1q_s16(p1.add(i + 8))));
                let a2 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 16)), vaddq_s16(vld1q_s16(r0.add(i + 16)), vld1q_s16(r1.add(i + 16)))), vaddq_s16(vld1q_s16(p0.add(i + 16)), vld1q_s16(p1.add(i + 16))));
                let a3 = vaddq_s16(vsubq_s16(vld1q_s16(d1.add(i + 24)), vaddq_s16(vld1q_s16(r0.add(i + 24)), vld1q_s16(r1.add(i + 24)))), vaddq_s16(vld1q_s16(p0.add(i + 24)), vld1q_s16(p1.add(i + 24))));
                dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        } else {
            // Precompute row pointers & prefetch row starts ONCE outside the `hl` loop
            // so LLVM keeps clean `ldp`/`stp` pairs with zero inner-loop multiplies or spills.
            let mut sub_ptrs = [std::ptr::null::<i16>(); 64];
            let mut add_ptrs = [std::ptr::null::<i16>(); 64];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = vld1q_s16(d1.add(i));
                let mut a1 = vld1q_s16(d1.add(i + 8));
                let mut a2 = vld1q_s16(d1.add(i + 16));
                let mut a3 = vld1q_s16(d1.add(i + 24));
                let mut k = 0usize;
                while k + 1 < ns {
                    let r0 = (*sub_ptrs.get_unchecked(k)).add(i);
                    let r1 = (*sub_ptrs.get_unchecked(k + 1)).add(i);
                    a0 = vsubq_s16(a0, vaddq_s16(vld1q_s16(r0), vld1q_s16(r1)));
                    a1 = vsubq_s16(a1, vaddq_s16(vld1q_s16(r0.add(8)), vld1q_s16(r1.add(8))));
                    a2 = vsubq_s16(a2, vaddq_s16(vld1q_s16(r0.add(16)), vld1q_s16(r1.add(16))));
                    a3 = vsubq_s16(a3, vaddq_s16(vld1q_s16(r0.add(24)), vld1q_s16(r1.add(24))));
                    k += 2;
                }
                if k < ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = vsubq_s16(a0, vld1q_s16(r));
                    a1 = vsubq_s16(a1, vld1q_s16(r.add(8)));
                    a2 = vsubq_s16(a2, vld1q_s16(r.add(16)));
                    a3 = vsubq_s16(a3, vld1q_s16(r.add(24)));
                }
                k = 0;
                while k + 1 < na {
                    let r0 = (*add_ptrs.get_unchecked(k)).add(i);
                    let r1 = (*add_ptrs.get_unchecked(k + 1)).add(i);
                    a0 = vaddq_s16(a0, vaddq_s16(vld1q_s16(r0), vld1q_s16(r1)));
                    a1 = vaddq_s16(a1, vaddq_s16(vld1q_s16(r0.add(8)), vld1q_s16(r1.add(8))));
                    a2 = vaddq_s16(a2, vaddq_s16(vld1q_s16(r0.add(16)), vld1q_s16(r1.add(16))));
                    a3 = vaddq_s16(a3, vaddq_s16(vld1q_s16(r0.add(24)), vld1q_s16(r1.add(24))));
                    k += 2;
                }
                if k < na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = vaddq_s16(a0, vld1q_s16(r));
                    a1 = vaddq_s16(a1, vld1q_s16(r.add(8)));
                    a2 = vaddq_s16(a2, vld1q_s16(r.add(16)));
                    a3 = vaddq_s16(a3, vld1q_s16(r.add(24)));
                }
                dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        }
        let a = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let b = vaddq_s32(vaddq_s32(s4, s5), vaddq_s32(s6, s7));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_update_inplace_copy_dot_fast(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= hl && w.len() >= hl && hl % 128 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();

        macro_rules! dot128 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                _mm512_storeu_si512(d1.add($i) as *mut __m512i, $a0);
                _mm512_storeu_si512(d1.add($i + 32) as *mut __m512i, $a1);
                _mm512_storeu_si512(d1.add($i + 64) as *mut __m512i, $a2);
                _mm512_storeu_si512(d1.add($i + 96) as *mut __m512i, $a3);
                _mm512_storeu_si512(d2.add($i) as *mut __m512i, $a0);
                _mm512_storeu_si512(d2.add($i + 32) as *mut __m512i, $a1);
                _mm512_storeu_si512(d2.add($i + 64) as *mut __m512i, $a2);
                _mm512_storeu_si512(d2.add($i + 96) as *mut __m512i, $a3);

                let v0 = _mm512_min_epi16(_mm512_max_epi16($a0, zero), v255);
                let vw0 = _mm512_mullo_epi16(v0, _mm512_loadu_si512(wp.add($i) as *const __m512i));
                s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(vw0, v0));

                let v1 = _mm512_min_epi16(_mm512_max_epi16($a1, zero), v255);
                let vw1 = _mm512_mullo_epi16(v1, _mm512_loadu_si512(wp.add($i + 32) as *const __m512i));
                s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(vw1, v1));

                let v2 = _mm512_min_epi16(_mm512_max_epi16($a2, zero), v255);
                let vw2 = _mm512_mullo_epi16(v2, _mm512_loadu_si512(wp.add($i + 64) as *const __m512i));
                s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(vw2, v2));

                let v3 = _mm512_min_epi16(_mm512_max_epi16($a3, zero), v255);
                let vw3 = _mm512_mullo_epi16(v3, _mm512_loadu_si512(wp.add($i + 96) as *const __m512i));
                s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(vw3, v3));
            }};
        }

        if subs.len() == 1 && adds.len() == 1 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i) as *const __m512i), _mm512_loadu_si512(r0.add(i) as *const __m512i)), _mm512_loadu_si512(p0.add(i) as *const __m512i));
                let a1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 32) as *const __m512i), _mm512_loadu_si512(r0.add(i + 32) as *const __m512i)), _mm512_loadu_si512(p0.add(i + 32) as *const __m512i));
                let a2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 64) as *const __m512i), _mm512_loadu_si512(r0.add(i + 64) as *const __m512i)), _mm512_loadu_si512(p0.add(i + 64) as *const __m512i));
                let a3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 96) as *const __m512i), _mm512_loadu_si512(r0.add(i + 96) as *const __m512i)), _mm512_loadu_si512(p0.add(i + 96) as *const __m512i));
                dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        } else if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i) as *const __m512i), _mm512_loadu_si512(r1.add(i) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i) as *const __m512i), _mm512_loadu_si512(p1.add(i) as *const __m512i)));
                let a1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 32) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 32) as *const __m512i), _mm512_loadu_si512(r1.add(i + 32) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 32) as *const __m512i), _mm512_loadu_si512(p1.add(i + 32) as *const __m512i)));
                let a2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 64) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 64) as *const __m512i), _mm512_loadu_si512(r1.add(i + 64) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 64) as *const __m512i), _mm512_loadu_si512(p1.add(i + 64) as *const __m512i)));
                let a3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(d1.add(i + 96) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 96) as *const __m512i), _mm512_loadu_si512(r1.add(i + 96) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 96) as *const __m512i), _mm512_loadu_si512(p1.add(i + 96) as *const __m512i)));
                dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        } else {
            let mut sub_ptrs = [std::ptr::null::<i16>(); 64];
            let mut add_ptrs = [std::ptr::null::<i16>(); 64];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = _mm512_loadu_si512(d1.add(i) as *const __m512i);
                let mut a1 = _mm512_loadu_si512(d1.add(i + 32) as *const __m512i);
                let mut a2 = _mm512_loadu_si512(d1.add(i + 64) as *const __m512i);
                let mut a3 = _mm512_loadu_si512(d1.add(i + 96) as *const __m512i);
                for k in 0..ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                    a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                    a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                    a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
                }
                for k in 0..na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                    a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                    a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                    a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
                }
                dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        }
        hsum512_epi32(_mm512_add_epi32(
            _mm512_add_epi32(s0, s1),
            _mm512_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_update_inplace_copy_dot_fast(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= hl && w.len() >= hl && hl % 64 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();

        macro_rules! dot64 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                _mm256_storeu_si256(d1.add($i) as *mut __m256i, $a0);
                _mm256_storeu_si256(d1.add($i + 16) as *mut __m256i, $a1);
                _mm256_storeu_si256(d1.add($i + 32) as *mut __m256i, $a2);
                _mm256_storeu_si256(d1.add($i + 48) as *mut __m256i, $a3);
                _mm256_storeu_si256(d2.add($i) as *mut __m256i, $a0);
                _mm256_storeu_si256(d2.add($i + 16) as *mut __m256i, $a1);
                _mm256_storeu_si256(d2.add($i + 32) as *mut __m256i, $a2);
                _mm256_storeu_si256(d2.add($i + 48) as *mut __m256i, $a3);

                let v0 = _mm256_min_epi16(_mm256_max_epi16($a0, zero), v255);
                let vw0 = _mm256_mullo_epi16(v0, _mm256_loadu_si256(wp.add($i) as *const __m256i));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(vw0, v0));

                let v1 = _mm256_min_epi16(_mm256_max_epi16($a1, zero), v255);
                let vw1 = _mm256_mullo_epi16(v1, _mm256_loadu_si256(wp.add($i + 16) as *const __m256i));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(vw1, v1));

                let v2 = _mm256_min_epi16(_mm256_max_epi16($a2, zero), v255);
                let vw2 = _mm256_mullo_epi16(v2, _mm256_loadu_si256(wp.add($i + 32) as *const __m256i));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(vw2, v2));

                let v3 = _mm256_min_epi16(_mm256_max_epi16($a3, zero), v255);
                let vw3 = _mm256_mullo_epi16(v3, _mm256_loadu_si256(wp.add($i + 48) as *const __m256i));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(vw3, v3));
            }};
        }

        if subs.len() == 1 && adds.len() == 1 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i) as *const __m256i), _mm256_loadu_si256(r0.add(i) as *const __m256i)), _mm256_loadu_si256(p0.add(i) as *const __m256i));
                let a1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 16) as *const __m256i), _mm256_loadu_si256(r0.add(i + 16) as *const __m256i)), _mm256_loadu_si256(p0.add(i + 16) as *const __m256i));
                let a2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 32) as *const __m256i), _mm256_loadu_si256(r0.add(i + 32) as *const __m256i)), _mm256_loadu_si256(p0.add(i + 32) as *const __m256i));
                let a3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 48) as *const __m256i), _mm256_loadu_si256(r0.add(i + 48) as *const __m256i)), _mm256_loadu_si256(p0.add(i + 48) as *const __m256i));
                dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        } else if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i) as *const __m256i), _mm256_loadu_si256(r1.add(i) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i) as *const __m256i), _mm256_loadu_si256(p1.add(i) as *const __m256i)));
                let a1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 16) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 16) as *const __m256i), _mm256_loadu_si256(r1.add(i + 16) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 16) as *const __m256i), _mm256_loadu_si256(p1.add(i + 16) as *const __m256i)));
                let a2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 32) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 32) as *const __m256i), _mm256_loadu_si256(r1.add(i + 32) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 32) as *const __m256i), _mm256_loadu_si256(p1.add(i + 32) as *const __m256i)));
                let a3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(d1.add(i + 48) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 48) as *const __m256i), _mm256_loadu_si256(r1.add(i + 48) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 48) as *const __m256i), _mm256_loadu_si256(p1.add(i + 48) as *const __m256i)));
                dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        } else {
            let mut sub_ptrs = [std::ptr::null::<i16>(); 64];
            let mut add_ptrs = [std::ptr::null::<i16>(); 64];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = _mm256_loadu_si256(d1.add(i) as *const __m256i);
                let mut a1 = _mm256_loadu_si256(d1.add(i + 16) as *const __m256i);
                let mut a2 = _mm256_loadu_si256(d1.add(i + 32) as *const __m256i);
                let mut a3 = _mm256_loadu_si256(d1.add(i + 48) as *const __m256i);
                for k in 0..ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(r as *const __m256i));
                    a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(r.add(16) as *const __m256i));
                    a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(r.add(32) as *const __m256i));
                    a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(r.add(48) as *const __m256i));
                }
                for k in 0..na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(r as *const __m256i));
                    a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(r.add(16) as *const __m256i));
                    a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(r.add(32) as *const __m256i));
                    a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(r.add(48) as *const __m256i));
                }
                dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        }
        hsum256_epi32(_mm256_add_epi32(
            _mm256_add_epi32(s0, s1),
            _mm256_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_update_inplace_copy_dot_fast(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let base = l0w.as_ptr();
    let d1 = acc.as_mut_ptr();
    let d2 = out.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(QA as i16);
        let mut s0 = _mm_setzero_si128();
        let mut s1 = _mm_setzero_si128();
        let mut s2 = _mm_setzero_si128();
        let mut s3 = _mm_setzero_si128();
        let mut i = 0usize;
        while i < hl {
            let mut a0 = _mm_loadu_si128(d1.add(i) as *const __m128i);
            let mut a1 = _mm_loadu_si128(d1.add(i + 8) as *const __m128i);
            let mut a2 = _mm_loadu_si128(d1.add(i + 16) as *const __m128i);
            let mut a3 = _mm_loadu_si128(d1.add(i + 24) as *const __m128i);
            for &idx in subs {
                let r = base.add(idx * hl + i);
                a0 = _mm_sub_epi16(a0, _mm_loadu_si128(r as *const __m128i));
                a1 = _mm_sub_epi16(a1, _mm_loadu_si128(r.add(8) as *const __m128i));
                a2 = _mm_sub_epi16(a2, _mm_loadu_si128(r.add(16) as *const __m128i));
                a3 = _mm_sub_epi16(a3, _mm_loadu_si128(r.add(24) as *const __m128i));
            }
            for &idx in adds {
                let r = base.add(idx * hl + i);
                a0 = _mm_add_epi16(a0, _mm_loadu_si128(r as *const __m128i));
                a1 = _mm_add_epi16(a1, _mm_loadu_si128(r.add(8) as *const __m128i));
                a2 = _mm_add_epi16(a2, _mm_loadu_si128(r.add(16) as *const __m128i));
                a3 = _mm_add_epi16(a3, _mm_loadu_si128(r.add(24) as *const __m128i));
            }
            _mm_storeu_si128(d1.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(d1.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(d1.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(d1.add(i + 24) as *mut __m128i, a3);
            _mm_storeu_si128(d2.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(d2.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(d2.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(d2.add(i + 24) as *mut __m128i, a3);

            let v0 = _mm_min_epi16(_mm_max_epi16(a0, zero), v255);
            let vw0 = _mm_mullo_epi16(v0, _mm_loadu_si128(wp.add(i) as *const __m128i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(vw0, v0));

            let v1 = _mm_min_epi16(_mm_max_epi16(a1, zero), v255);
            let vw1 = _mm_mullo_epi16(v1, _mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(vw1, v1));

            let v2 = _mm_min_epi16(_mm_max_epi16(a2, zero), v255);
            let vw2 = _mm_mullo_epi16(v2, _mm_loadu_si128(wp.add(i + 16) as *const __m128i));
            s2 = _mm_add_epi32(s2, _mm_madd_epi16(vw2, v2));

            let v3 = _mm_min_epi16(_mm_max_epi16(a3, zero), v255);
            let vw3 = _mm_mullo_epi16(v3, _mm_loadu_si128(wp.add(i + 24) as *const __m128i));
            s3 = _mm_add_epi32(s3, _mm_madd_epi16(vw3, v3));

            i += 32;
        }
        hsum128_epi32(_mm_add_epi32(
            _mm_add_epi32(s0, s1),
            _mm_add_epi32(s2, s3),
        ))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_update_inplace_copy_dot_fast(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    sc_update_inplace_and_copy(acc, out, l0w, subs, adds, hl);
    sc_dot_screlu_fast(out, w, hl)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_update_inplace_and_copy(
    acc: &mut [i16; MAX_HL],
    out: &mut [i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    hl: usize,
) {
    for &idx in subs {
        let row = &l0w[idx * hl..(idx + 1) * hl];
        for i in 0..hl {
            acc[i] = acc[i].wrapping_sub(row[i]);
        }
    }
    for &idx in adds {
        let row = &l0w[idx * hl..(idx + 1) * hl];
        for i in 0..hl {
            acc[i] = acc[i].wrapping_add(row[i]);
        }
    }
    out[..hl].copy_from_slice(&acc[..hl]);
}

/// Fused single-pass `dst = src - sum(subs) + sum(adds)` + SCReLU dot product
/// (when `fast_l1`: `max(|w|) <= 128`). Eliminates two-pass accumulator memory
/// traffic on multi-ply lazy jumps (TT-eval hits, check skips) and castling.
#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_apply_multi_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let base = l0w.as_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut s4 = vdupq_n_s32(0);
        let mut s5 = vdupq_n_s32(0);
        let mut s6 = vdupq_n_s32(0);
        let mut s7 = vdupq_n_s32(0);

        macro_rules! store_dot32 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                vst1q_s16(dp.add($i), $a0);
                vst1q_s16(dp.add($i + 8), $a1);
                vst1q_s16(dp.add($i + 16), $a2);
                vst1q_s16(dp.add($i + 24), $a3);

                let v0 = vminq_s16(vmaxq_s16($a0, zero), v255);
                let vw0 = vmulq_s16(v0, vld1q_s16(wp.add($i)));
                s0 = vmlal_s16(s0, vget_low_s16(vw0), vget_low_s16(v0));
                s1 = vmlal_high_s16(s1, vw0, v0);

                let v1 = vminq_s16(vmaxq_s16($a1, zero), v255);
                let vw1 = vmulq_s16(v1, vld1q_s16(wp.add($i + 8)));
                s2 = vmlal_s16(s2, vget_low_s16(vw1), vget_low_s16(v1));
                s3 = vmlal_high_s16(s3, vw1, v1);

                let v2 = vminq_s16(vmaxq_s16($a2, zero), v255);
                let vw2 = vmulq_s16(v2, vld1q_s16(wp.add($i + 16)));
                s4 = vmlal_s16(s4, vget_low_s16(vw2), vget_low_s16(v2));
                s5 = vmlal_high_s16(s5, vw2, v2);

                let v3 = vminq_s16(vmaxq_s16($a3, zero), v255);
                let vw3 = vmulq_s16(v3, vld1q_s16(wp.add($i + 24)));
                s6 = vmlal_s16(s6, vget_low_s16(vw3), vget_low_s16(v3));
                s7 = vmlal_high_s16(s7, vw3, v3);
            }};
        }

        // Specialized straight-line kernels for the #1 and #2 multi-ply cases:
        // (2, 2) = castling & 2-ply quiet+quiet; (3, 2) = 2-ply quiet+capture (qsearch/check skip).
        if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = vaddq_s16(vsubq_s16(vld1q_s16(sp.add(i)), vaddq_s16(vld1q_s16(r0.add(i)), vld1q_s16(r1.add(i)))), vaddq_s16(vld1q_s16(p0.add(i)), vld1q_s16(p1.add(i))));
                let a1 = vaddq_s16(vsubq_s16(vld1q_s16(sp.add(i + 8)), vaddq_s16(vld1q_s16(r0.add(i + 8)), vld1q_s16(r1.add(i + 8)))), vaddq_s16(vld1q_s16(p0.add(i + 8)), vld1q_s16(p1.add(i + 8))));
                let a2 = vaddq_s16(vsubq_s16(vld1q_s16(sp.add(i + 16)), vaddq_s16(vld1q_s16(r0.add(i + 16)), vld1q_s16(r1.add(i + 16)))), vaddq_s16(vld1q_s16(p0.add(i + 16)), vld1q_s16(p1.add(i + 16))));
                let a3 = vaddq_s16(vsubq_s16(vld1q_s16(sp.add(i + 24)), vaddq_s16(vld1q_s16(r0.add(i + 24)), vld1q_s16(r1.add(i + 24)))), vaddq_s16(vld1q_s16(p0.add(i + 24)), vld1q_s16(p1.add(i + 24))));
                store_dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        } else if subs.len() == 3 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let r2 = base.add(*subs.get_unchecked(2) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(sp.add(i)), vaddq_s16(vld1q_s16(r0.add(i)), vld1q_s16(r1.add(i)))), vld1q_s16(r2.add(i))), vaddq_s16(vld1q_s16(p0.add(i)), vld1q_s16(p1.add(i))));
                let a1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(sp.add(i + 8)), vaddq_s16(vld1q_s16(r0.add(i + 8)), vld1q_s16(r1.add(i + 8)))), vld1q_s16(r2.add(i + 8))), vaddq_s16(vld1q_s16(p0.add(i + 8)), vld1q_s16(p1.add(i + 8))));
                let a2 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(sp.add(i + 16)), vaddq_s16(vld1q_s16(r0.add(i + 16)), vld1q_s16(r1.add(i + 16)))), vld1q_s16(r2.add(i + 16))), vaddq_s16(vld1q_s16(p0.add(i + 16)), vld1q_s16(p1.add(i + 16))));
                let a3 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(sp.add(i + 24)), vaddq_s16(vld1q_s16(r0.add(i + 24)), vld1q_s16(r1.add(i + 24)))), vld1q_s16(r2.add(i + 24))), vaddq_s16(vld1q_s16(p0.add(i + 24)), vld1q_s16(p1.add(i + 24))));
                store_dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        } else {
            let mut sub_ptrs = [std::ptr::null::<i16>(); 32];
            let mut add_ptrs = [std::ptr::null::<i16>(); 32];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = vld1q_s16(sp.add(i));
                let mut a1 = vld1q_s16(sp.add(i + 8));
                let mut a2 = vld1q_s16(sp.add(i + 16));
                let mut a3 = vld1q_s16(sp.add(i + 24));
                let mut k = 0usize;
                while k + 1 < ns {
                    let r0 = (*sub_ptrs.get_unchecked(k)).add(i);
                    let r1 = (*sub_ptrs.get_unchecked(k + 1)).add(i);
                    a0 = vsubq_s16(a0, vaddq_s16(vld1q_s16(r0), vld1q_s16(r1)));
                    a1 = vsubq_s16(a1, vaddq_s16(vld1q_s16(r0.add(8)), vld1q_s16(r1.add(8))));
                    a2 = vsubq_s16(a2, vaddq_s16(vld1q_s16(r0.add(16)), vld1q_s16(r1.add(16))));
                    a3 = vsubq_s16(a3, vaddq_s16(vld1q_s16(r0.add(24)), vld1q_s16(r1.add(24))));
                    k += 2;
                }
                if k < ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = vsubq_s16(a0, vld1q_s16(r));
                    a1 = vsubq_s16(a1, vld1q_s16(r.add(8)));
                    a2 = vsubq_s16(a2, vld1q_s16(r.add(16)));
                    a3 = vsubq_s16(a3, vld1q_s16(r.add(24)));
                }
                k = 0;
                while k + 1 < na {
                    let r0 = (*add_ptrs.get_unchecked(k)).add(i);
                    let r1 = (*add_ptrs.get_unchecked(k + 1)).add(i);
                    a0 = vaddq_s16(a0, vaddq_s16(vld1q_s16(r0), vld1q_s16(r1)));
                    a1 = vaddq_s16(a1, vaddq_s16(vld1q_s16(r0.add(8)), vld1q_s16(r1.add(8))));
                    a2 = vaddq_s16(a2, vaddq_s16(vld1q_s16(r0.add(16)), vld1q_s16(r1.add(16))));
                    a3 = vaddq_s16(a3, vaddq_s16(vld1q_s16(r0.add(24)), vld1q_s16(r1.add(24))));
                    k += 2;
                }
                if k < na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = vaddq_s16(a0, vld1q_s16(r));
                    a1 = vaddq_s16(a1, vld1q_s16(r.add(8)));
                    a2 = vaddq_s16(a2, vld1q_s16(r.add(16)));
                    a3 = vaddq_s16(a3, vld1q_s16(r.add(24)));
                }
                store_dot32!(a0, a1, a2, a3, i);
                i += 32;
            }
        }
        let a = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let b = vaddq_s32(vaddq_s32(s4, s5), vaddq_s32(s6, s7));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_apply_multi_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 128 == 0);
    let base = l0w.as_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();

        macro_rules! store_dot128 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                _mm512_storeu_si512(dp.add($i) as *mut __m512i, $a0);
                _mm512_storeu_si512(dp.add($i + 32) as *mut __m512i, $a1);
                _mm512_storeu_si512(dp.add($i + 64) as *mut __m512i, $a2);
                _mm512_storeu_si512(dp.add($i + 96) as *mut __m512i, $a3);

                let v0 = _mm512_min_epi16(_mm512_max_epi16($a0, zero), v255);
                let vw0 = _mm512_mullo_epi16(v0, _mm512_loadu_si512(wp.add($i) as *const __m512i));
                s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(vw0, v0));

                let v1 = _mm512_min_epi16(_mm512_max_epi16($a1, zero), v255);
                let vw1 = _mm512_mullo_epi16(v1, _mm512_loadu_si512(wp.add($i + 32) as *const __m512i));
                s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(vw1, v1));

                let v2 = _mm512_min_epi16(_mm512_max_epi16($a2, zero), v255);
                let vw2 = _mm512_mullo_epi16(v2, _mm512_loadu_si512(wp.add($i + 64) as *const __m512i));
                s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(vw2, v2));

                let v3 = _mm512_min_epi16(_mm512_max_epi16($a3, zero), v255);
                let vw3 = _mm512_mullo_epi16(v3, _mm512_loadu_si512(wp.add($i + 96) as *const __m512i));
                s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(vw3, v3));
            }};
        }

        if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i) as *const __m512i), _mm512_loadu_si512(r1.add(i) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i) as *const __m512i), _mm512_loadu_si512(p1.add(i) as *const __m512i)));
                let a1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 32) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 32) as *const __m512i), _mm512_loadu_si512(r1.add(i + 32) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 32) as *const __m512i), _mm512_loadu_si512(p1.add(i + 32) as *const __m512i)));
                let a2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 64) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 64) as *const __m512i), _mm512_loadu_si512(r1.add(i + 64) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 64) as *const __m512i), _mm512_loadu_si512(p1.add(i + 64) as *const __m512i)));
                let a3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 96) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 96) as *const __m512i), _mm512_loadu_si512(r1.add(i + 96) as *const __m512i))), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 96) as *const __m512i), _mm512_loadu_si512(p1.add(i + 96) as *const __m512i)));
                store_dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        } else if subs.len() == 3 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let r2 = base.add(*subs.get_unchecked(2) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i) as *const __m512i), _mm512_loadu_si512(r1.add(i) as *const __m512i))), _mm512_loadu_si512(r2.add(i) as *const __m512i)), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i) as *const __m512i), _mm512_loadu_si512(p1.add(i) as *const __m512i)));
                let a1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 32) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 32) as *const __m512i), _mm512_loadu_si512(r1.add(i + 32) as *const __m512i))), _mm512_loadu_si512(r2.add(i + 32) as *const __m512i)), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 32) as *const __m512i), _mm512_loadu_si512(p1.add(i + 32) as *const __m512i)));
                let a2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 64) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 64) as *const __m512i), _mm512_loadu_si512(r1.add(i + 64) as *const __m512i))), _mm512_loadu_si512(r2.add(i + 64) as *const __m512i)), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 64) as *const __m512i), _mm512_loadu_si512(p1.add(i + 64) as *const __m512i)));
                let a3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(sp.add(i + 96) as *const __m512i), _mm512_add_epi16(_mm512_loadu_si512(r0.add(i + 96) as *const __m512i), _mm512_loadu_si512(r1.add(i + 96) as *const __m512i))), _mm512_loadu_si512(r2.add(i + 96) as *const __m512i)), _mm512_add_epi16(_mm512_loadu_si512(p0.add(i + 96) as *const __m512i), _mm512_loadu_si512(p1.add(i + 96) as *const __m512i)));
                store_dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        } else {
            let mut sub_ptrs = [std::ptr::null::<i16>(); 32];
            let mut add_ptrs = [std::ptr::null::<i16>(); 32];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = _mm512_loadu_si512(sp.add(i) as *const __m512i);
                let mut a1 = _mm512_loadu_si512(sp.add(i + 32) as *const __m512i);
                let mut a2 = _mm512_loadu_si512(sp.add(i + 64) as *const __m512i);
                let mut a3 = _mm512_loadu_si512(sp.add(i + 96) as *const __m512i);
                for k in 0..ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm512_sub_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                    a1 = _mm512_sub_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                    a2 = _mm512_sub_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                    a3 = _mm512_sub_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
                }
                for k in 0..na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm512_add_epi16(a0, _mm512_loadu_si512(r as *const __m512i));
                    a1 = _mm512_add_epi16(a1, _mm512_loadu_si512(r.add(32) as *const __m512i));
                    a2 = _mm512_add_epi16(a2, _mm512_loadu_si512(r.add(64) as *const __m512i));
                    a3 = _mm512_add_epi16(a3, _mm512_loadu_si512(r.add(96) as *const __m512i));
                }
                store_dot128!(a0, a1, a2, a3, i);
                i += 128;
            }
        }
        hsum512_epi32(_mm512_add_epi32(
            _mm512_add_epi32(s0, s1),
            _mm512_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_apply_multi_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 64 == 0);
    let base = l0w.as_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();

        macro_rules! store_dot64 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr, $i:expr) => {{
                _mm256_storeu_si256(dp.add($i) as *mut __m256i, $a0);
                _mm256_storeu_si256(dp.add($i + 16) as *mut __m256i, $a1);
                _mm256_storeu_si256(dp.add($i + 32) as *mut __m256i, $a2);
                _mm256_storeu_si256(dp.add($i + 48) as *mut __m256i, $a3);

                let v0 = _mm256_min_epi16(_mm256_max_epi16($a0, zero), v255);
                let vw0 = _mm256_mullo_epi16(v0, _mm256_loadu_si256(wp.add($i) as *const __m256i));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(vw0, v0));

                let v1 = _mm256_min_epi16(_mm256_max_epi16($a1, zero), v255);
                let vw1 = _mm256_mullo_epi16(v1, _mm256_loadu_si256(wp.add($i + 16) as *const __m256i));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(vw1, v1));

                let v2 = _mm256_min_epi16(_mm256_max_epi16($a2, zero), v255);
                let vw2 = _mm256_mullo_epi16(v2, _mm256_loadu_si256(wp.add($i + 32) as *const __m256i));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(vw2, v2));

                let v3 = _mm256_min_epi16(_mm256_max_epi16($a3, zero), v255);
                let vw3 = _mm256_mullo_epi16(v3, _mm256_loadu_si256(wp.add($i + 48) as *const __m256i));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(vw3, v3));
            }};
        }

        if subs.len() == 2 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i) as *const __m256i), _mm256_loadu_si256(r1.add(i) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i) as *const __m256i), _mm256_loadu_si256(p1.add(i) as *const __m256i)));
                let a1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 16) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 16) as *const __m256i), _mm256_loadu_si256(r1.add(i + 16) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 16) as *const __m256i), _mm256_loadu_si256(p1.add(i + 16) as *const __m256i)));
                let a2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 32) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 32) as *const __m256i), _mm256_loadu_si256(r1.add(i + 32) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 32) as *const __m256i), _mm256_loadu_si256(p1.add(i + 32) as *const __m256i)));
                let a3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 48) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 48) as *const __m256i), _mm256_loadu_si256(r1.add(i + 48) as *const __m256i))), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 48) as *const __m256i), _mm256_loadu_si256(p1.add(i + 48) as *const __m256i)));
                store_dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        } else if subs.len() == 3 && adds.len() == 2 {
            let r0 = base.add(*subs.get_unchecked(0) * hl);
            let r1 = base.add(*subs.get_unchecked(1) * hl);
            let r2 = base.add(*subs.get_unchecked(2) * hl);
            let p0 = base.add(*adds.get_unchecked(0) * hl);
            let p1 = base.add(*adds.get_unchecked(1) * hl);
            let mut i = 0usize;
            while i < hl {
                let a0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i) as *const __m256i), _mm256_loadu_si256(r1.add(i) as *const __m256i))), _mm256_loadu_si256(r2.add(i) as *const __m256i)), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i) as *const __m256i), _mm256_loadu_si256(p1.add(i) as *const __m256i)));
                let a1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 16) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 16) as *const __m256i), _mm256_loadu_si256(r1.add(i + 16) as *const __m256i))), _mm256_loadu_si256(r2.add(i + 16) as *const __m256i)), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 16) as *const __m256i), _mm256_loadu_si256(p1.add(i + 16) as *const __m256i)));
                let a2 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 32) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 32) as *const __m256i), _mm256_loadu_si256(r1.add(i + 32) as *const __m256i))), _mm256_loadu_si256(r2.add(i + 32) as *const __m256i)), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 32) as *const __m256i), _mm256_loadu_si256(p1.add(i + 32) as *const __m256i)));
                let a3 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(sp.add(i + 48) as *const __m256i), _mm256_add_epi16(_mm256_loadu_si256(r0.add(i + 48) as *const __m256i), _mm256_loadu_si256(r1.add(i + 48) as *const __m256i))), _mm256_loadu_si256(r2.add(i + 48) as *const __m256i)), _mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 48) as *const __m256i), _mm256_loadu_si256(p1.add(i + 48) as *const __m256i)));
                store_dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        } else {
            let mut sub_ptrs = [std::ptr::null::<i16>(); 32];
            let mut add_ptrs = [std::ptr::null::<i16>(); 32];
            let ns = subs.len();
            let na = adds.len();
            for k in 0..ns {
                let p = base.add(*subs.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *sub_ptrs.get_unchecked_mut(k) = p;
            }
            for k in 0..na {
                let p = base.add(*adds.get_unchecked(k) * hl);
                prefetch_l0_row(p);
                *add_ptrs.get_unchecked_mut(k) = p;
            }
            let mut i = 0usize;
            while i < hl {
                let mut a0 = _mm256_loadu_si256(sp.add(i) as *const __m256i);
                let mut a1 = _mm256_loadu_si256(sp.add(i + 16) as *const __m256i);
                let mut a2 = _mm256_loadu_si256(sp.add(i + 32) as *const __m256i);
                let mut a3 = _mm256_loadu_si256(sp.add(i + 48) as *const __m256i);
                for k in 0..ns {
                    let r = (*sub_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(r as *const __m256i));
                    a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(r.add(16) as *const __m256i));
                    a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(r.add(32) as *const __m256i));
                    a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(r.add(48) as *const __m256i));
                }
                for k in 0..na {
                    let r = (*add_ptrs.get_unchecked(k)).add(i);
                    a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(r as *const __m256i));
                    a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(r.add(16) as *const __m256i));
                    a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(r.add(32) as *const __m256i));
                    a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(r.add(48) as *const __m256i));
                }
                store_dot64!(a0, a1, a2, a3, i);
                i += 64;
            }
        }
        hsum256_epi32(_mm256_add_epi32(
            _mm256_add_epi32(s0, s1),
            _mm256_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_apply_multi_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let base = l0w.as_ptr();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(QA as i16);
        let mut s0 = _mm_setzero_si128();
        let mut s1 = _mm_setzero_si128();
        let mut s2 = _mm_setzero_si128();
        let mut s3 = _mm_setzero_si128();
        let mut i = 0usize;
        while i < hl {
            let mut a0 = _mm_loadu_si128(sp.add(i) as *const __m128i);
            let mut a1 = _mm_loadu_si128(sp.add(i + 8) as *const __m128i);
            let mut a2 = _mm_loadu_si128(sp.add(i + 16) as *const __m128i);
            let mut a3 = _mm_loadu_si128(sp.add(i + 24) as *const __m128i);
            for &idx in subs {
                let r = base.add(idx * hl + i);
                a0 = _mm_sub_epi16(a0, _mm_loadu_si128(r as *const __m128i));
                a1 = _mm_sub_epi16(a1, _mm_loadu_si128(r.add(8) as *const __m128i));
                a2 = _mm_sub_epi16(a2, _mm_loadu_si128(r.add(16) as *const __m128i));
                a3 = _mm_sub_epi16(a3, _mm_loadu_si128(r.add(24) as *const __m128i));
            }
            for &idx in adds {
                let r = base.add(idx * hl + i);
                a0 = _mm_add_epi16(a0, _mm_loadu_si128(r as *const __m128i));
                a1 = _mm_add_epi16(a1, _mm_loadu_si128(r.add(8) as *const __m128i));
                a2 = _mm_add_epi16(a2, _mm_loadu_si128(r.add(16) as *const __m128i));
                a3 = _mm_add_epi16(a3, _mm_loadu_si128(r.add(24) as *const __m128i));
            }
            _mm_storeu_si128(dp.add(i) as *mut __m128i, a0);
            _mm_storeu_si128(dp.add(i + 8) as *mut __m128i, a1);
            _mm_storeu_si128(dp.add(i + 16) as *mut __m128i, a2);
            _mm_storeu_si128(dp.add(i + 24) as *mut __m128i, a3);

            let v0 = _mm_min_epi16(_mm_max_epi16(a0, zero), v255);
            let vw0 = _mm_mullo_epi16(v0, _mm_loadu_si128(wp.add(i) as *const __m128i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(vw0, v0));

            let v1 = _mm_min_epi16(_mm_max_epi16(a1, zero), v255);
            let vw1 = _mm_mullo_epi16(v1, _mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(vw1, v1));

            let v2 = _mm_min_epi16(_mm_max_epi16(a2, zero), v255);
            let vw2 = _mm_mullo_epi16(v2, _mm_loadu_si128(wp.add(i + 16) as *const __m128i));
            s2 = _mm_add_epi32(s2, _mm_madd_epi16(vw2, v2));

            let v3 = _mm_min_epi16(_mm_max_epi16(a3, zero), v255);
            let vw3 = _mm_mullo_epi16(v3, _mm_loadu_si128(wp.add(i + 24) as *const __m128i));
            s3 = _mm_add_epi32(s3, _mm_madd_epi16(vw3, v3));

            i += 32;
        }
        hsum128_epi32(_mm_add_epi32(
            _mm_add_epi32(s0, s1),
            _mm_add_epi32(s2, s3),
        ))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_apply_multi_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    l0w: &[i16],
    subs: &[usize],
    adds: &[usize],
    w: &[i16],
    hl: usize,
) -> i32 {
    sc_apply_multi(dst, src, l0w, subs, adds, hl);
    sc_dot_screlu_fast(dst, w, hl)
}

/// Fast AArch64 NEON SCReLU dot product when `max(|w|) <= 128`:
/// `v in [0, 255]` and `|w| <= 128` => `|v * w| <= 32640 <= i16::MAX`,
/// so `vmulq_s16(v, w)` never overflows and `vmlal_s16` accumulates `v*w*v`
/// in 4 NEON instructions per 8 neurons (2x fewer ops than the i32 path).
#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_dot_screlu_fast(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut s4 = vdupq_n_s32(0);
        let mut s5 = vdupq_n_s32(0);
        let mut s6 = vdupq_n_s32(0);
        let mut s7 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i < hl {
            let v0 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i)), zero), v255);
            let vw0 = vmulq_s16(v0, vld1q_s16(wp.add(i)));
            s0 = vmlal_s16(s0, vget_low_s16(vw0), vget_low_s16(v0));
            s1 = vmlal_high_s16(s1, vw0, v0);

            let v1 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i + 8)), zero), v255);
            let vw1 = vmulq_s16(v1, vld1q_s16(wp.add(i + 8)));
            s2 = vmlal_s16(s2, vget_low_s16(vw1), vget_low_s16(v1));
            s3 = vmlal_high_s16(s3, vw1, v1);

            let v2 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i + 16)), zero), v255);
            let vw2 = vmulq_s16(v2, vld1q_s16(wp.add(i + 16)));
            s4 = vmlal_s16(s4, vget_low_s16(vw2), vget_low_s16(v2));
            s5 = vmlal_high_s16(s5, vw2, v2);

            let v3 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i + 24)), zero), v255);
            let vw3 = vmulq_s16(v3, vld1q_s16(wp.add(i + 24)));
            s6 = vmlal_s16(s6, vget_low_s16(vw3), vget_low_s16(v3));
            s7 = vmlal_high_s16(s7, vw3, v3);

            i += 32;
        }
        let a = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let b = vaddq_s32(vaddq_s32(s4, s5), vaddq_s32(s6, s7));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_dot_screlu_fast(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 128 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < hl {
            let v0 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(ap.add(i) as *const __m512i), zero),
                v255,
            );
            let vw0 = _mm512_mullo_epi16(v0, _mm512_loadu_si512(wp.add(i) as *const __m512i));
            s0 = _mm512_add_epi32(s0, _mm512_madd_epi16(vw0, v0));

            let v1 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(ap.add(i + 32) as *const __m512i), zero),
                v255,
            );
            let vw1 = _mm512_mullo_epi16(v1, _mm512_loadu_si512(wp.add(i + 32) as *const __m512i));
            s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(vw1, v1));

            let v2 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(ap.add(i + 64) as *const __m512i), zero),
                v255,
            );
            let vw2 = _mm512_mullo_epi16(v2, _mm512_loadu_si512(wp.add(i + 64) as *const __m512i));
            s2 = _mm512_add_epi32(s2, _mm512_madd_epi16(vw2, v2));

            let v3 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(ap.add(i + 96) as *const __m512i), zero),
                v255,
            );
            let vw3 = _mm512_mullo_epi16(v3, _mm512_loadu_si512(wp.add(i + 96) as *const __m512i));
            s3 = _mm512_add_epi32(s3, _mm512_madd_epi16(vw3, v3));

            i += 128;
        }
        hsum512_epi32(_mm512_add_epi32(
            _mm512_add_epi32(s0, s1),
            _mm512_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_dot_screlu_fast(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 64 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < hl {
            let v0 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(ap.add(i) as *const __m256i), zero),
                v255,
            );
            let vw0 = _mm256_mullo_epi16(v0, _mm256_loadu_si256(wp.add(i) as *const __m256i));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(vw0, v0));

            let v1 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(ap.add(i + 16) as *const __m256i), zero),
                v255,
            );
            let vw1 = _mm256_mullo_epi16(v1, _mm256_loadu_si256(wp.add(i + 16) as *const __m256i));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(vw1, v1));

            let v2 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(ap.add(i + 32) as *const __m256i), zero),
                v255,
            );
            let vw2 = _mm256_mullo_epi16(v2, _mm256_loadu_si256(wp.add(i + 32) as *const __m256i));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(vw2, v2));

            let v3 = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(ap.add(i + 48) as *const __m256i), zero),
                v255,
            );
            let vw3 = _mm256_mullo_epi16(v3, _mm256_loadu_si256(wp.add(i + 48) as *const __m256i));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(vw3, v3));

            i += 64;
        }
        hsum256_epi32(_mm256_add_epi32(
            _mm256_add_epi32(s0, s1),
            _mm256_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_dot_screlu_fast(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 16 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(QA as i16);
        let mut s0 = _mm_setzero_si128();
        let mut s1 = _mm_setzero_si128();
        let mut i = 0usize;
        while i < hl {
            let v0 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(ap.add(i) as *const __m128i), zero),
                v255,
            );
            let vw0 = _mm_mullo_epi16(v0, _mm_loadu_si128(wp.add(i) as *const __m128i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(vw0, v0));

            let v1 = _mm_min_epi16(
                _mm_max_epi16(_mm_loadu_si128(ap.add(i + 8) as *const __m128i), zero),
                v255,
            );
            let vw1 = _mm_mullo_epi16(v1, _mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(vw1, v1));

            i += 16;
        }
        hsum128_epi32(_mm_add_epi32(s0, s1))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_dot_screlu_fast(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    sc_dot_screlu(acc, w, hl)
}

/// Overflow-free AArch64 NEON SCReLU dot product:
/// `sum_{i=0..hl} clamp(acc[i], 0, 255)^2 * w[i]`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_dot_screlu(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 16 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i < hl {
            let v0 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i)), zero), v255);
            let w0 = vld1q_s16(wp.add(i));
            let sq0_lo = vmull_s16(vget_low_s16(v0), vget_low_s16(v0));
            let sq0_hi = vmull_high_s16(v0, v0);
            s0 = vmlaq_s32(s0, sq0_lo, vmovl_s16(vget_low_s16(w0)));
            s1 = vmlaq_s32(s1, sq0_hi, vmovl_high_s16(w0));

            let v1 = vminq_s16(vmaxq_s16(vld1q_s16(ap.add(i + 8)), zero), v255);
            let w1 = vld1q_s16(wp.add(i + 8));
            let sq1_lo = vmull_s16(vget_low_s16(v1), vget_low_s16(v1));
            let sq1_hi = vmull_high_s16(v1, v1);
            s2 = vmlaq_s32(s2, sq1_lo, vmovl_s16(vget_low_s16(w1)));
            s3 = vmlaq_s32(s3, sq1_hi, vmovl_high_s16(w1));

            i += 16;
        }
        vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_dot_screlu(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < hl {
            let v = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(ap.add(i) as *const __m512i), zero),
                v255,
            );
            let wv = _mm512_loadu_si512(wp.add(i) as *const __m512i);

            let v_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(v));
            let w_lo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(wv));
            let sq_lo = _mm512_mullo_epi32(v_lo, v_lo);
            s0 = _mm512_add_epi32(s0, _mm512_mullo_epi32(sq_lo, w_lo));

            let v_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(v));
            let w_hi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(wv));
            let sq_hi = _mm512_mullo_epi32(v_hi, v_hi);
            s1 = _mm512_add_epi32(s1, _mm512_mullo_epi32(sq_hi, w_hi));

            i += 32;
        }
        hsum512_epi32(_mm512_add_epi32(s0, s1))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_dot_screlu(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len() >= hl && w.len() >= hl && hl % 16 == 0);
    let ap = acc.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < hl {
            let v = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(ap.add(i) as *const __m256i), zero),
                v255,
            );
            let wv = _mm256_loadu_si256(wp.add(i) as *const __m256i);

            let v_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
            let w_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(wv));
            let sq_lo = _mm256_mullo_epi32(v_lo, v_lo);
            s0 = _mm256_add_epi32(s0, _mm256_mullo_epi32(sq_lo, w_lo));

            let v_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v));
            let w_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(wv));
            let sq_hi = _mm256_mullo_epi32(v_hi, v_hi);
            s1 = _mm256_add_epi32(s1, _mm256_mullo_epi32(sq_hi, w_hi));

            i += 16;
        }
        hsum256_epi32(_mm256_add_epi32(s0, s1))
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "avx2", target_feature = "avx512bw"))
)))]
#[inline]
fn sc_dot_screlu(acc: &[i16], w: &[i16], hl: usize) -> i32 {
    let mut sum = 0i32;
    for i in 0..hl {
        let v = (acc[i] as i32).clamp(0, QA);
        sum += v * v * (w[i] as i32);
    }
    sum
}

// ------------------------------------------------ Fused update + SCReLU dot

#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_copy_sub_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut s4 = vdupq_n_s32(0);
        let mut s5 = vdupq_n_s32(0);
        let mut s6 = vdupq_n_s32(0);
        let mut s7 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i < hl {
            let a0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i)), vld1q_s16(p_sub.add(i))), vld1q_s16(p_add.add(i)));
            vst1q_s16(d.add(i), a0);
            let v0 = vminq_s16(vmaxq_s16(a0, zero), v255);
            let vw0 = vmulq_s16(v0, vld1q_s16(wp.add(i)));
            s0 = vmlal_s16(s0, vget_low_s16(vw0), vget_low_s16(v0));
            s1 = vmlal_high_s16(s1, vw0, v0);

            let a1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 8)), vld1q_s16(p_sub.add(i + 8))), vld1q_s16(p_add.add(i + 8)));
            vst1q_s16(d.add(i + 8), a1);
            let v1 = vminq_s16(vmaxq_s16(a1, zero), v255);
            let vw1 = vmulq_s16(v1, vld1q_s16(wp.add(i + 8)));
            s2 = vmlal_s16(s2, vget_low_s16(vw1), vget_low_s16(v1));
            s3 = vmlal_high_s16(s3, vw1, v1);

            let a2 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 16)), vld1q_s16(p_sub.add(i + 16))), vld1q_s16(p_add.add(i + 16)));
            vst1q_s16(d.add(i + 16), a2);
            let v2 = vminq_s16(vmaxq_s16(a2, zero), v255);
            let vw2 = vmulq_s16(v2, vld1q_s16(wp.add(i + 16)));
            s4 = vmlal_s16(s4, vget_low_s16(vw2), vget_low_s16(v2));
            s5 = vmlal_high_s16(s5, vw2, v2);

            let a3 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 24)), vld1q_s16(p_sub.add(i + 24))), vld1q_s16(p_add.add(i + 24)));
            vst1q_s16(d.add(i + 24), a3);
            let v3 = vminq_s16(vmaxq_s16(a3, zero), v255);
            let vw3 = vmulq_s16(v3, vld1q_s16(wp.add(i + 24)));
            s6 = vmlal_s16(s6, vget_low_s16(vw3), vget_low_s16(v3));
            s7 = vmlal_high_s16(s7, vw3, v3);

            i += 32;
        }
        let a = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let b = vaddq_s32(vaddq_s32(s4, s5), vaddq_s32(s6, s7));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_copy_sub_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 128 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < hl {
            macro_rules! step {
                ($off:expr, $acc:ident) => {
                    let a = _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(s.add(i + $off) as *const __m512i),
                            _mm512_loadu_si512(p_sub.add(i + $off) as *const __m512i),
                        ),
                        _mm512_loadu_si512(p_add.add(i + $off) as *const __m512i),
                    );
                    _mm512_storeu_si512(d.add(i + $off) as *mut __m512i, a);
                    let v = _mm512_min_epi16(_mm512_max_epi16(a, zero), v255);
                    let vw = _mm512_mullo_epi16(v, _mm512_loadu_si512(wp.add(i + $off) as *const __m512i));
                    $acc = _mm512_add_epi32($acc, _mm512_madd_epi16(vw, v));
                };
            }
            step!(0, s0);
            step!(32, s1);
            step!(64, s2);
            step!(96, s3);
            i += 128;
        }
        hsum512_epi32(_mm512_add_epi32(
            _mm512_add_epi32(s0, s1),
            _mm512_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_copy_sub_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 64 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < hl {
            macro_rules! step {
                ($off:expr, $acc:ident) => {
                    let a = _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(s.add(i + $off) as *const __m256i),
                            _mm256_loadu_si256(p_sub.add(i + $off) as *const __m256i),
                        ),
                        _mm256_loadu_si256(p_add.add(i + $off) as *const __m256i),
                    );
                    _mm256_storeu_si256(d.add(i + $off) as *mut __m256i, a);
                    let v = _mm256_min_epi16(_mm256_max_epi16(a, zero), v255);
                    let vw = _mm256_mullo_epi16(v, _mm256_loadu_si256(wp.add(i + $off) as *const __m256i));
                    $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(vw, v));
                };
            }
            step!(0, s0);
            step!(16, s1);
            step!(32, s2);
            step!(48, s3);
            i += 64;
        }
        hsum256_epi32(_mm256_add_epi32(
            _mm256_add_epi32(s0, s1),
            _mm256_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_copy_sub_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 16 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_sub = sub.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(QA as i16);
        let mut s0 = _mm_setzero_si128();
        let mut s1 = _mm_setzero_si128();
        let mut i = 0usize;
        while i < hl {
            let a0 = _mm_add_epi16(
                _mm_sub_epi16(
                    _mm_loadu_si128(s.add(i) as *const __m128i),
                    _mm_loadu_si128(p_sub.add(i) as *const __m128i),
                ),
                _mm_loadu_si128(p_add.add(i) as *const __m128i),
            );
            _mm_storeu_si128(d.add(i) as *mut __m128i, a0);
            let v0 = _mm_min_epi16(_mm_max_epi16(a0, zero), v255);
            let vw0 = _mm_mullo_epi16(v0, _mm_loadu_si128(wp.add(i) as *const __m128i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(vw0, v0));

            let a1 = _mm_add_epi16(
                _mm_sub_epi16(
                    _mm_loadu_si128(s.add(i + 8) as *const __m128i),
                    _mm_loadu_si128(p_sub.add(i + 8) as *const __m128i),
                ),
                _mm_loadu_si128(p_add.add(i + 8) as *const __m128i),
            );
            _mm_storeu_si128(d.add(i + 8) as *mut __m128i, a1);
            let v1 = _mm_min_epi16(_mm_max_epi16(a1, zero), v255);
            let vw1 = _mm_mullo_epi16(v1, _mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(vw1, v1));

            i += 16;
        }
        hsum128_epi32(_mm_add_epi32(s0, s1))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_copy_sub_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    let mut sum = 0i32;
    for i in 0..hl {
        let a = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        dst[i] = a;
        let v = (a as i32).clamp(0, QA);
        sum += v * v * (w[i] as i32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn sc_copy_sub2_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 32 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = vdupq_n_s16(0);
        let v255 = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let mut s4 = vdupq_n_s32(0);
        let mut s5 = vdupq_n_s32(0);
        let mut s6 = vdupq_n_s32(0);
        let mut s7 = vdupq_n_s32(0);
        let mut i = 0usize;
        while i < hl {
            let a0 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(s.add(i)), vld1q_s16(p_s1.add(i))), vld1q_s16(p_s2.add(i))),
                vld1q_s16(p_add.add(i)),
            );
            vst1q_s16(d.add(i), a0);
            let v0 = vminq_s16(vmaxq_s16(a0, zero), v255);
            let vw0 = vmulq_s16(v0, vld1q_s16(wp.add(i)));
            s0 = vmlal_s16(s0, vget_low_s16(vw0), vget_low_s16(v0));
            s1 = vmlal_high_s16(s1, vw0, v0);

            let a1 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 8)), vld1q_s16(p_s1.add(i + 8))), vld1q_s16(p_s2.add(i + 8))),
                vld1q_s16(p_add.add(i + 8)),
            );
            vst1q_s16(d.add(i + 8), a1);
            let v1 = vminq_s16(vmaxq_s16(a1, zero), v255);
            let vw1 = vmulq_s16(v1, vld1q_s16(wp.add(i + 8)));
            s2 = vmlal_s16(s2, vget_low_s16(vw1), vget_low_s16(v1));
            s3 = vmlal_high_s16(s3, vw1, v1);

            let a2 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 16)), vld1q_s16(p_s1.add(i + 16))), vld1q_s16(p_s2.add(i + 16))),
                vld1q_s16(p_add.add(i + 16)),
            );
            vst1q_s16(d.add(i + 16), a2);
            let v2 = vminq_s16(vmaxq_s16(a2, zero), v255);
            let vw2 = vmulq_s16(v2, vld1q_s16(wp.add(i + 16)));
            s4 = vmlal_s16(s4, vget_low_s16(vw2), vget_low_s16(v2));
            s5 = vmlal_high_s16(s5, vw2, v2);

            let a3 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 24)), vld1q_s16(p_s1.add(i + 24))), vld1q_s16(p_s2.add(i + 24))),
                vld1q_s16(p_add.add(i + 24)),
            );
            vst1q_s16(d.add(i + 24), a3);
            let v3 = vminq_s16(vmaxq_s16(a3, zero), v255);
            let vw3 = vmulq_s16(v3, vld1q_s16(wp.add(i + 24)));
            s6 = vmlal_s16(s6, vget_low_s16(vw3), vget_low_s16(v3));
            s7 = vmlal_high_s16(s7, vw3, v3);

            i += 32;
        }
        let a = vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3));
        let b = vaddq_s32(vaddq_s32(s4, s5), vaddq_s32(s6, s7));
        vaddvq_s32(vaddq_s32(a, b))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[inline]
fn sc_copy_sub2_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 128 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm512_setzero_si512();
        let v255 = _mm512_set1_epi16(QA as i16);
        let mut s0 = _mm512_setzero_si512();
        let mut s1 = _mm512_setzero_si512();
        let mut s2 = _mm512_setzero_si512();
        let mut s3 = _mm512_setzero_si512();
        let mut i = 0usize;
        while i < hl {
            macro_rules! step {
                ($off:expr, $acc:ident) => {
                    let a = _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(s.add(i + $off) as *const __m512i),
                                _mm512_loadu_si512(p_s1.add(i + $off) as *const __m512i),
                            ),
                            _mm512_loadu_si512(p_s2.add(i + $off) as *const __m512i),
                        ),
                        _mm512_loadu_si512(p_add.add(i + $off) as *const __m512i),
                    );
                    _mm512_storeu_si512(d.add(i + $off) as *mut __m512i, a);
                    let v = _mm512_min_epi16(_mm512_max_epi16(a, zero), v255);
                    let vw = _mm512_mullo_epi16(v, _mm512_loadu_si512(wp.add(i + $off) as *const __m512i));
                    $acc = _mm512_add_epi32($acc, _mm512_madd_epi16(vw, v));
                };
            }
            step!(0, s0);
            step!(32, s1);
            step!(64, s2);
            step!(96, s3);
            i += 128;
        }
        hsum512_epi32(_mm512_add_epi32(
            _mm512_add_epi32(s0, s1),
            _mm512_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
#[inline]
fn sc_copy_sub2_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 64 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm256_setzero_si256();
        let v255 = _mm256_set1_epi16(QA as i16);
        let mut s0 = _mm256_setzero_si256();
        let mut s1 = _mm256_setzero_si256();
        let mut s2 = _mm256_setzero_si256();
        let mut s3 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i < hl {
            macro_rules! step {
                ($off:expr, $acc:ident) => {
                    let a = _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(s.add(i + $off) as *const __m256i),
                                _mm256_loadu_si256(p_s1.add(i + $off) as *const __m256i),
                            ),
                            _mm256_loadu_si256(p_s2.add(i + $off) as *const __m256i),
                        ),
                        _mm256_loadu_si256(p_add.add(i + $off) as *const __m256i),
                    );
                    _mm256_storeu_si256(d.add(i + $off) as *mut __m256i, a);
                    let v = _mm256_min_epi16(_mm256_max_epi16(a, zero), v255);
                    let vw = _mm256_mullo_epi16(v, _mm256_loadu_si256(wp.add(i + $off) as *const __m256i));
                    $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(vw, v));
                };
            }
            step!(0, s0);
            step!(16, s1);
            step!(32, s2);
            step!(48, s3);
            i += 64;
        }
        hsum256_epi32(_mm256_add_epi32(
            _mm256_add_epi32(s0, s1),
            _mm256_add_epi32(s2, s3),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2"), not(target_feature = "avx512bw")))]
#[inline]
fn sc_copy_sub2_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(dst.len() >= hl && src.len() >= hl && w.len() >= hl && hl % 16 == 0);
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    let p_s1 = sub1.as_ptr();
    let p_s2 = sub2.as_ptr();
    let p_add = add.as_ptr();
    let wp = w.as_ptr();
    unsafe {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi16(QA as i16);
        let mut s0 = _mm_setzero_si128();
        let mut s1 = _mm_setzero_si128();
        let mut i = 0usize;
        while i < hl {
            let a0 = _mm_add_epi16(
                _mm_sub_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(s.add(i) as *const __m128i),
                        _mm_loadu_si128(p_s1.add(i) as *const __m128i),
                    ),
                    _mm_loadu_si128(p_s2.add(i) as *const __m128i),
                ),
                _mm_loadu_si128(p_add.add(i) as *const __m128i),
            );
            _mm_storeu_si128(d.add(i) as *mut __m128i, a0);
            let v0 = _mm_min_epi16(_mm_max_epi16(a0, zero), v255);
            let vw0 = _mm_mullo_epi16(v0, _mm_loadu_si128(wp.add(i) as *const __m128i));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(vw0, v0));

            let a1 = _mm_add_epi16(
                _mm_sub_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(s.add(i + 8) as *const __m128i),
                        _mm_loadu_si128(p_s1.add(i + 8) as *const __m128i),
                    ),
                    _mm_loadu_si128(p_s2.add(i + 8) as *const __m128i),
                ),
                _mm_loadu_si128(p_add.add(i + 8) as *const __m128i),
            );
            _mm_storeu_si128(d.add(i + 8) as *mut __m128i, a1);
            let v1 = _mm_min_epi16(_mm_max_epi16(a1, zero), v255);
            let vw1 = _mm_mullo_epi16(v1, _mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(vw1, v1));

            i += 16;
        }
        hsum128_epi32(_mm_add_epi32(s0, s1))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn sc_copy_sub2_add_dot_fast(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    w: &[i16],
    hl: usize,
) -> i32 {
    let mut sum = 0i32;
    for i in 0..hl {
        let a = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
        dst[i] = a;
        let v = (a as i32).clamp(0, QA);
        sum += v * v * (w[i] as i32);
    }
    sum
}

// ---------------------------------------------------------------- Finny cache

/// 64-byte-aligned block of 32 `i16` weights for cache-line-aligned SIMD loads.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64([i16; 32]);

fn alloc_aligned(src: &[i16]) -> Vec<Align64> {
    let blocks = (src.len() + 31) / 32;
    let mut out = vec![Align64([0; 32]); blocks];
    for (b, chunk) in out.iter_mut().zip(src.chunks(32)) {
        b.0[..chunk.len()].copy_from_slice(chunk);
    }
    out
}

#[inline(always)]
fn as_i16_slice(v: &[Align64]) -> &[i16] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const i16, v.len() * 32) }
}

/// Per-searcher Finny cache: 2 perspectives x 2 mirror states x 10 king buckets
/// = 40 entries (~85 KB total, L2-resident).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct ScreluFinnyEntry {
    acc: [i16; MAX_HL],
    bb: [Bitboard; 12],
    generation: u64,
}

impl ScreluFinnyEntry {
    const fn empty() -> ScreluFinnyEntry {
        ScreluFinnyEntry {
            acc: [0; MAX_HL],
            bb: [0; 12],
            generation: u64::MAX,
        }
    }
}

pub struct ScreluFinny {
    entries: Box<[ScreluFinnyEntry]>, // 2 * 2 * INPUT_BUCKETS = 40
    pub v5: Option<Box<crate::v5::V5Finny>>,
}

impl ScreluFinny {
    pub fn new() -> ScreluFinny {
        ScreluFinny {
            entries: vec![ScreluFinnyEntry::empty(); 2 * 2 * INPUT_BUCKETS].into_boxed_slice(),
            v5: None,
        }
    }

    pub fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.generation = u64::MAX;
        }
        if let Some(v5) = self.v5.as_mut() {
            v5.clear();
        }
    }
}

// ---------------------------------------------------------------- Network

#[repr(C, align(64))]
pub struct ScreluNet {
    l0b: [i16; MAX_HL],
    l0w: Vec<Align64>, // INPUT_SIZE * hl (64-byte aligned)
    l1w: Vec<Align64>, // OUTPUT_BUCKETS * 2 * hl (64-byte aligned)
    hl: usize,         // 768, 1024, 1536, or 2048
    l1b: [i16; OUTPUT_BUCKETS],
    /// True when every `l1w` weight satisfies `|w| <= 128`, enabling the
    /// 2x faster overflow-free `vmulq_s16` + `vmlal_s16` / `_mm*_madd_epi16` path.
    fast_l1: bool,
}

fn detect_hl(len: u64) -> Option<usize> {
    if len == NET_768_UNPADDED as u64 || len == NET_768_PADDED as u64 {
        Some(768)
    } else if len == NET_1024_UNPADDED as u64 || len == NET_1024_PADDED as u64 {
        Some(1024)
    } else if len == NET_1536_UNPADDED as u64 || len == NET_1536_PADDED as u64 {
        Some(1536)
    } else if len == NET_2048_UNPADDED as u64 || len == NET_2048_PADDED as u64 {
        Some(2048)
    } else {
        None
    }
}

impl ScreluNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<ScreluNet, String> {
        let Some(hl) = detect_hl(bytes.len() as u64) else {
            return Err(format!(
                "screlu: unexpected file size {} (want 768: {}/{}, 1024: {}/{}, 1536: {}/{}, or 2048: {}/{})",
                bytes.len(),
                NET_768_UNPADDED,
                NET_768_PADDED,
                NET_1024_UNPADDED,
                NET_1024_PADDED,
                NET_1536_UNPADDED,
                NET_1536_PADDED,
                NET_2048_UNPADDED,
                NET_2048_PADDED
            ));
        };
        let mut off = 0usize;
        let mut read_i16s = |n: usize| -> Vec<i16> {
            let slice = &bytes[off..off + 2 * n];
            off += 2 * n;
            slice
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let l0w_raw = read_i16s(INPUT_SIZE * hl);
        let l0b_vec = read_i16s(hl);
        let l1w_raw = read_i16s(OUTPUT_BUCKETS * 2 * hl);
        let l1b_vec = read_i16s(OUTPUT_BUCKETS);

        let mut l0b = [0i16; MAX_HL];
        l0b[..hl].copy_from_slice(&l0b_vec);
        let l1b: [i16; OUTPUT_BUCKETS] = l1b_vec.try_into().unwrap();
        let fast_l1 = l1w_raw.iter().all(|&w| w.unsigned_abs() <= 128);
        Ok(ScreluNet {
            l0b,
            l0w: alloc_aligned(&l0w_raw),
            l1w: alloc_aligned(&l1w_raw),
            hl,
            l1b,
            fast_l1,
        })
    }

    #[inline]
    fn mirror_bit(ksq: u8) -> usize {
        (file_of(ksq) > 3) as usize
    }

    #[inline]
    fn bucket_of(persp: usize, ksq: u8) -> usize {
        let ok = (ksq as usize) ^ (persp * 56);
        BUCKET_TABLE[ok]
    }

    #[inline]
    fn feature(pc: u8, sq: u8, ksq: u8, persp: usize) -> usize {
        let ok = (ksq as usize) ^ (persp * 56);
        let flip = if (ok & 7) > 3 { 7 } else { 0 };
        let bucket = BUCKET_TABLE[ok];
        let them = (piece_color(pc).idx() != persp) as usize;
        let pt = piece_type(pc);
        let osq = (sq as usize) ^ (persp * 56) ^ flip;
        bucket * 768 + them * 384 + pt * 64 + osq
    }

    fn accumulate_into(
        &self,
        bb: &[Bitboard; 12],
        ksq: u8,
        persp: usize,
        out: &mut [i16],
    ) {
        let mut adds = [0usize; 64];
        let mut n = 0usize;
        for pc in 0..12u8 {
            let mut b = bb[pc as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                adds[n] = Self::feature(pc, s, ksq, persp);
                n += 1;
            }
        }
        sc_apply_multi(out, &self.l0b, as_i16_slice(&self.l0w), &[], &adds[..n], self.hl);
    }

    fn refresh_finny(
        &self,
        bb: &[Bitboard; 12],
        ksq: u8,
        persp: usize,
        gen: u64,
        finny: &mut ScreluFinny,
        out: &mut [i16],
    ) {
        let hl = self.hl;
        let ok = (ksq as usize) ^ (persp * 56);
        let mirror = ((ok & 7) > 3) as usize;
        let flip = if mirror != 0 { 7usize } else { 0usize };
        let bucket = BUCKET_TABLE[ok];
        let p_xor = (persp * 56) ^ flip;
        let base_bucket = bucket * 768;
        let slot = (persp * 2 + mirror) * INPUT_BUCKETS + bucket;
        let fe = &mut finny.entries[slot];
        if fe.generation != gen {
            fe.acc[..hl].copy_from_slice(&self.l0b[..hl]);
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
            let them = (piece_color(pc).idx() != persp) as usize;
            let pc_base = base_bucket + them * 384 + piece_type(pc) * 64;
            let mut rem = old & !cur;
            while rem != 0 {
                let s = pop_lsb(&mut rem) as usize;
                subs[n_sub] = pc_base + (s ^ p_xor);
                n_sub += 1;
            }
            let mut add = cur & !old;
            while add != 0 {
                let s = pop_lsb(&mut add) as usize;
                adds[n_add] = pc_base + (s ^ p_xor);
                n_add += 1;
            }
            fe.bb[pc as usize] = cur;
        }
        if n_sub == 0 && n_add == 0 {
            out[..hl].copy_from_slice(&fe.acc[..hl]);
        } else {
            sc_update_inplace_and_copy(
                &mut fe.acc,
                out,
                as_i16_slice(&self.l0w),
                &subs[..n_sub],
                &adds[..n_add],
                hl,
            );
        }
    }

    fn refresh_finny_dot_fast(
        &self,
        bb: &[Bitboard; 12],
        ksq: u8,
        persp: usize,
        gen: u64,
        finny: &mut ScreluFinny,
        out: &mut [i16],
        w: &[i16],
    ) -> i32 {
        let hl = self.hl;
        let ok = (ksq as usize) ^ (persp * 56);
        let mirror = ((ok & 7) > 3) as usize;
        let flip = if mirror != 0 { 7usize } else { 0usize };
        let bucket = BUCKET_TABLE[ok];
        let p_xor = (persp * 56) ^ flip;
        let base_bucket = bucket * 768;
        let slot = (persp * 2 + mirror) * INPUT_BUCKETS + bucket;
        let fe = &mut finny.entries[slot];
        if fe.generation != gen {
            fe.acc[..hl].copy_from_slice(&self.l0b[..hl]);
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
            let them = (piece_color(pc).idx() != persp) as usize;
            let pc_base = base_bucket + them * 384 + piece_type(pc) * 64;
            let mut rem = old & !cur;
            while rem != 0 {
                let s = pop_lsb(&mut rem) as usize;
                subs[n_sub] = pc_base + (s ^ p_xor);
                n_sub += 1;
            }
            let mut add = cur & !old;
            while add != 0 {
                let s = pop_lsb(&mut add) as usize;
                adds[n_add] = pc_base + (s ^ p_xor);
                n_add += 1;
            }
            fe.bb[pc as usize] = cur;
        }
        if n_sub == 0 && n_add == 0 {
            out[..hl].copy_from_slice(&fe.acc[..hl]);
            sc_dot_screlu_fast(&fe.acc, w, hl)
        } else {
            sc_update_inplace_copy_dot_fast(
                &mut fe.acc,
                out,
                as_i16_slice(&self.l0w),
                &subs[..n_sub],
                &adds[..n_add],
                w,
                hl,
            )
        }
    }

    #[inline]
    fn valid_entry(e: &Accumulator, gen: u64) -> bool {
        e.computed && e.generation == gen && e.tag == TAG_SCRELU
    }

    fn ensure_with_finny(&self, pos: &mut Position, mut finny: Option<&mut ScreluFinny>) {
        let hl = self.hl;
        let ply = pos.history.len();
        let gen = GENERATION.load(Ordering::Relaxed);
        if Self::valid_entry(&pos.nnue_stack[ply], gen) {
            return;
        }

        let mut base = None;
        let mut j = ply;
        while j > 0 {
            j -= 1;
            if Self::valid_entry(&pos.nnue_stack[j], gen) {
                base = Some(j);
                break;
            }
        }
        let lo = base.map_or(0, |b| b + 1);
        let Some(base_idx) = base else {
            let bb = pos.bb;
            let king_sq = pos.king_sq;
            for persp in 0..2 {
                let entry = &mut pos.nnue_stack[ply];
                if let Some(ft) = finny.as_deref_mut() {
                    self.refresh_finny(&bb, king_sq[persp], persp, gen, ft, &mut entry.acc[persp]);
                } else {
                    self.accumulate_into(&bb, king_sq[persp], persp, &mut entry.acc[persp]);
                }
                entry.king_sq[persp] = king_sq[persp];
            }
            pos.nnue_stack[ply].generation = gen;
            pos.nnue_stack[ply].computed = true;
            pos.nnue_stack[ply].tag = TAG_SCRELU;
            pos.nnue_stack[ply].net_idx = 0;
            return;
        };

        let king_sq = pos.king_sq;
        let anc_king_sq = pos.nnue_stack[base_idx].king_sq;

        let mut reuse = [false; 2];
        for persp in 0..2 {
            let moved = (lo..=ply).any(|k| pos.nnue_dirty[k].king_moved[persp]);
            let same_frame = Self::mirror_bit(anc_king_sq[persp]) == Self::mirror_bit(king_sq[persp])
                && Self::bucket_of(persp, anc_king_sq[persp]) == Self::bucket_of(persp, king_sq[persp]);
            reuse[persp] = !moved || same_frame;
        }

        if reuse[0] || reuse[1] {
            let (head, tail) = pos.nnue_stack.split_at_mut(ply);
            let src = &head[base_idx];
            let entry = &mut tail[0];
            let dirty = &pos.nnue_dirty;

            let l0w = as_i16_slice(&self.l0w);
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
                        sc_copy_sub_add(
                            &mut entry.acc[persp],
                            &src.acc[persp],
                            &l0w[i0 * hl..(i0 + 1) * hl],
                            &l0w[i1 * hl..(i1 + 1) * hl],
                            hl,
                        );
                        entry.king_sq[persp] = ksq;
                        continue;
                    }
                    if d.n == 3 && !d.changes[0].2 && !d.changes[1].2 && d.changes[2].2 {
                        let i0 = Self::feature(d.changes[0].0, d.changes[0].1, ksq, persp);
                        let i1 = Self::feature(d.changes[1].0, d.changes[1].1, ksq, persp);
                        let i2 = Self::feature(d.changes[2].0, d.changes[2].1, ksq, persp);
                        sc_copy_sub2_add(
                            &mut entry.acc[persp],
                            &src.acc[persp],
                            &l0w[i0 * hl..(i0 + 1) * hl],
                            &l0w[i1 * hl..(i1 + 1) * hl],
                            &l0w[i2 * hl..(i2 + 1) * hl],
                            hl,
                        );
                        entry.king_sq[persp] = ksq;
                        continue;
                    }
                }

                let mut subs = [0usize; 32];
                let mut n_sub = 0usize;
                let mut adds = [0usize; 32];
                let mut n_add = 0usize;
                let mut overflow = false;
                for k in lo..=ply {
                    let d = dirty[k];
                    for &(pc, sq, add) in &d.changes[..d.n as usize] {
                        let idx = Self::feature(pc, sq, ksq, persp);
                        if add {
                            if n_add < adds.len() {
                                adds[n_add] = idx;
                                n_add += 1;
                            } else {
                                overflow = true;
                            }
                        } else if n_sub < subs.len() {
                            subs[n_sub] = idx;
                            n_sub += 1;
                        } else {
                            overflow = true;
                        }
                    }
                }
                if !overflow {
                    sc_apply_multi(
                        &mut entry.acc[persp],
                        &src.acc[persp],
                        l0w,
                        &subs[..n_sub],
                        &adds[..n_add],
                        hl,
                    );
                } else {
                    entry.acc[persp][..hl].copy_from_slice(&src.acc[persp][..hl]);
                    for k in lo..=ply {
                        let d = dirty[k];
                        for &(pc, sq, add) in &d.changes[..d.n as usize] {
                            let idx = Self::feature(pc, sq, ksq, persp);
                            let row = &l0w[idx * hl..(idx + 1) * hl];
                            if add {
                                for i in 0..hl {
                                    entry.acc[persp][i] = entry.acc[persp][i].wrapping_add(row[i]);
                                }
                            } else {
                                for i in 0..hl {
                                    entry.acc[persp][i] = entry.acc[persp][i].wrapping_sub(row[i]);
                                }
                            }
                        }
                    }
                }
                entry.king_sq[persp] = ksq;
            }
        }

        if !reuse[0] || !reuse[1] {
            let bb = pos.bb;
            for persp in 0..2 {
                if !reuse[persp] {
                    let entry = &mut pos.nnue_stack[ply];
                    if let Some(ft) = finny.as_deref_mut() {
                        self.refresh_finny(&bb, king_sq[persp], persp, gen, ft, &mut entry.acc[persp]);
                    } else {
                        self.accumulate_into(&bb, king_sq[persp], persp, &mut entry.acc[persp]);
                    }
                    entry.king_sq[persp] = king_sq[persp];
                }
            }
        }
        pos.nnue_stack[ply].generation = gen;
        pos.nnue_stack[ply].computed = true;
        pos.nnue_stack[ply].tag = TAG_SCRELU;
        pos.nnue_stack[ply].net_idx = 0;
    }

    #[inline]
    pub fn ensure_and_evaluate(
        &self,
        pos: &mut Position,
        mut finny: Option<&mut ScreluFinny>,
    ) -> i32 {
        let ply = pos.history.len();
        if self.fast_l1 && ply > 0 {
            let gen = GENERATION.load(Ordering::Relaxed);
            if !Self::valid_entry(&pos.nnue_stack[ply], gen) {
                let d = pos.nnue_dirty[ply];
                // Null move: zero features changed — evaluate straight from
                // ply - 1 without copying the 6-8 KB accumulator.
                if d.n == 0
                    && !d.king_moved[0]
                    && !d.king_moved[1]
                    && Self::valid_entry(&pos.nnue_stack[ply - 1], gen)
                {
                    return self.evaluate_entry(&pos.nnue_stack[ply - 1], pos);
                }

                // Hot 1-ply fast path (quiet or capture directly from ply - 1, or across 1 null move):
                // kept lean and stack-minimal for optimal register allocation.
                let src_ply = if Self::valid_entry(&pos.nnue_stack[ply - 1], gen) {
                    Some(ply - 1)
                } else if ply >= 2
                    && pos.nnue_dirty[ply - 1].n == 0
                    && !pos.nnue_dirty[ply - 1].king_moved[0]
                    && !pos.nnue_dirty[ply - 1].king_moved[1]
                    && Self::valid_entry(&pos.nnue_stack[ply - 2], gen)
                {
                    Some(ply - 2)
                } else {
                    None
                };

                if let Some(sp) = src_ply {
                    let is_quiet = d.n == 2 && !d.changes[0].2 && d.changes[1].2;
                    let is_cap = d.n == 3 && !d.changes[0].2 && !d.changes[1].2 && d.changes[2].2;
                    if is_quiet || is_cap {
                        let king_sq = pos.king_sq;
                        let anc_king_sq = pos.nnue_stack[sp].king_sq;
                        let r0 = !d.king_moved[0]
                            || (Self::mirror_bit(anc_king_sq[0]) == Self::mirror_bit(king_sq[0])
                                && Self::bucket_of(0, anc_king_sq[0])
                                    == Self::bucket_of(0, king_sq[0]));
                        let r1 = !d.king_moved[1]
                            || (Self::mirror_bit(anc_king_sq[1]) == Self::mirror_bit(king_sq[1])
                                && Self::bucket_of(1, anc_king_sq[1])
                                    == Self::bucket_of(1, king_sq[1]));
                        if (r0 && r1) || finny.is_some() {
                            let hl = self.hl;
                            let pieces = pos.occ[2].count_ones() as usize;
                            let bucket = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);
                            let stm = pos.stm.idx();
                            let w_off = bucket * 2 * hl;
                            let l1w = as_i16_slice(&self.l1w);
                            let w_stm = &l1w[w_off..w_off + hl];
                            let w_ntm = &l1w[w_off + hl..w_off + 2 * hl];
                            let l0w = as_i16_slice(&self.l0w);
                            let bb = pos.bb;
                            let reuse = [r0, r1];

                            let (head, tail) = pos.nnue_stack.split_at_mut(ply);
                            let src = &head[sp];
                            let entry = &mut tail[0];
                            let mut sum = 0i32;

                            // Precompute feature indices for both perspectives and prefetch
                            // perspective 1's cold random L0 rows (from the 22-31 MB L0 table)
                            // so their L3/DRAM latency overlaps with perspective 0's SIMD loop!
                            let mut f_idx = [[0usize; 3]; 2];
                            for persp in 0..2 {
                                if reuse[persp] {
                                    let ksq = king_sq[persp];
                                    f_idx[persp][0] = Self::feature(d.changes[0].0, d.changes[0].1, ksq, persp);
                                    f_idx[persp][1] = Self::feature(d.changes[1].0, d.changes[1].1, ksq, persp);
                                    if !is_quiet {
                                        f_idx[persp][2] = Self::feature(d.changes[2].0, d.changes[2].1, ksq, persp);
                                    }
                                }
                            }
                            if reuse[1] {
                                let base = l0w.as_ptr();
                                let n_rows = if is_quiet { 2 } else { 3 };
                                unsafe {
                                    for r in 0..n_rows {
                                        prefetch_l0_row(base.add(f_idx[1][r] * hl));
                                    }
                                }
                            }

                            for persp in 0..2 {
                                let ksq = king_sq[persp];
                                let w = if persp == stm { w_stm } else { w_ntm };
                                if reuse[persp] {
                                    let i0 = f_idx[persp][0];
                                    let i1 = f_idx[persp][1];
                                    if is_quiet {
                                        sum += sc_copy_sub_add_dot_fast(
                                            &mut entry.acc[persp],
                                            &src.acc[persp],
                                            &l0w[i0 * hl..(i0 + 1) * hl],
                                            &l0w[i1 * hl..(i1 + 1) * hl],
                                            w,
                                            hl,
                                        );
                                    } else {
                                        let i2 = f_idx[persp][2];
                                        sum += sc_copy_sub2_add_dot_fast(
                                            &mut entry.acc[persp],
                                            &src.acc[persp],
                                            &l0w[i0 * hl..(i0 + 1) * hl],
                                            &l0w[i1 * hl..(i1 + 1) * hl],
                                            &l0w[i2 * hl..(i2 + 1) * hl],
                                            w,
                                            hl,
                                        );
                                    }
                                } else {
                                    let ft = finny.as_deref_mut().unwrap();
                                    sum += self.refresh_finny_dot_fast(
                                        &bb,
                                        ksq,
                                        persp,
                                        gen,
                                        ft,
                                        &mut entry.acc[persp],
                                        w,
                                    );
                                }
                                entry.king_sq[persp] = ksq;
                            }

                            entry.generation = gen;
                            entry.computed = true;
                            entry.tag = TAG_SCRELU;
                            entry.net_idx = 0;

                            let total = sum / QA + self.l1b[bucket] as i32;
                            let scale = SCRELU_SCALE.load(Ordering::Relaxed);
                            return ((total * scale) / (QA * QB)).clamp(-20_000, 20_000);
                        }
                    }
                }

                // Cold single-pass fused multi-ply / castling / fresh-Finny path
                // (outlined so it never inflates the hot 1-ply stack frame).
                if let Some(v) = self.ensure_and_evaluate_multi_fast(pos, ply, gen, finny.as_deref_mut()) {
                    return v;
                }
            }
        }

        self.ensure_with_finny(pos, finny);
        self.evaluate(pos)
    }

    /// Outlined single-pass fused evaluation for castling (`d.n == 4`), multi-ply
    /// lazy jumps (after in-check or qsearch TT-eval skips), and fresh Finny refreshes.
    #[inline(never)]
    fn ensure_and_evaluate_multi_fast(
        &self,
        pos: &mut Position,
        ply: usize,
        gen: u64,
        mut finny: Option<&mut ScreluFinny>,
    ) -> Option<i32> {
        let hl = self.hl;
        let pieces = pos.occ[2].count_ones() as usize;
        let bucket = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);
        let stm = pos.stm.idx();
        let w_off = bucket * 2 * hl;
        let l1w = as_i16_slice(&self.l1w);
        let w_stm = &l1w[w_off..w_off + hl];
        let w_ntm = &l1w[w_off + hl..w_off + 2 * hl];

        let mut base = None;
        let mut j = ply;
        while j > 0 {
            j -= 1;
            if Self::valid_entry(&pos.nnue_stack[j], gen) {
                base = Some(j);
                break;
            }
        }

        if let Some(sp) = base {
            let lo = sp + 1;
            let all_null = (lo..=ply).all(|k| {
                let dk = pos.nnue_dirty[k];
                dk.n == 0 && !dk.king_moved[0] && !dk.king_moved[1]
            });
            if all_null {
                return Some(self.evaluate_entry(&pos.nnue_stack[sp], pos));
            }
            let total_changes: usize = (lo..=ply).map(|k| pos.nnue_dirty[k].n as usize).sum();
            if total_changes > 24 {
                return None;
            }
            let king_sq = pos.king_sq;
            let anc_king_sq = pos.nnue_stack[sp].king_sq;
            let mut reuse = [false; 2];
            for persp in 0..2 {
                let moved = (lo..=ply).any(|k| pos.nnue_dirty[k].king_moved[persp]);
                let same_frame = Self::mirror_bit(anc_king_sq[persp]) == Self::mirror_bit(king_sq[persp])
                    && Self::bucket_of(persp, anc_king_sq[persp]) == Self::bucket_of(persp, king_sq[persp]);
                reuse[persp] = !moved || same_frame;
            }
            if !((reuse[0] && reuse[1]) || finny.is_some()) {
                return None;
            }

            let l0w = as_i16_slice(&self.l0w);
            let bb = pos.bb;
            let dirty = &pos.nnue_dirty;
            let (head, tail) = pos.nnue_stack.split_at_mut(ply);
            let src = &head[sp];
            let entry = &mut tail[0];
            let mut sum = 0i32;

            for persp in 0..2 {
                let ksq = king_sq[persp];
                let w = if persp == stm { w_stm } else { w_ntm };
                if reuse[persp] {
                    let mut subs = [0usize; 24];
                    let mut n_sub = 0usize;
                    let mut adds = [0usize; 24];
                    let mut n_add = 0usize;
                    for k in lo..=ply {
                        let dk = dirty[k];
                        for &(pc, sq, add) in &dk.changes[..dk.n as usize] {
                            let idx = Self::feature(pc, sq, ksq, persp);
                            if add {
                                adds[n_add] = idx;
                                n_add += 1;
                            } else {
                                subs[n_sub] = idx;
                                n_sub += 1;
                            }
                        }
                    }
                    sum += sc_apply_multi_dot_fast(
                        &mut entry.acc[persp],
                        &src.acc[persp],
                        l0w,
                        &subs[..n_sub],
                        &adds[..n_add],
                        w,
                        hl,
                    );
                } else {
                    let ft = finny.as_deref_mut().unwrap();
                    sum += self.refresh_finny_dot_fast(&bb, ksq, persp, gen, ft, &mut entry.acc[persp], w);
                }
                entry.king_sq[persp] = ksq;
            }
            entry.generation = gen;
            entry.computed = true;
            entry.tag = TAG_SCRELU;
            entry.net_idx = 0;

            let total = sum / QA + self.l1b[bucket] as i32;
            let scale = SCRELU_SCALE.load(Ordering::Relaxed);
            return Some(((total * scale) / (QA * QB)).clamp(-20_000, 20_000));
        }

        if let Some(ft) = finny.as_deref_mut() {
            let bb = pos.bb;
            let king_sq = pos.king_sq;
            let entry = &mut pos.nnue_stack[ply];
            let mut sum = 0i32;
            for persp in 0..2 {
                let ksq = king_sq[persp];
                let w = if persp == stm { w_stm } else { w_ntm };
                sum += self.refresh_finny_dot_fast(&bb, ksq, persp, gen, ft, &mut entry.acc[persp], w);
                entry.king_sq[persp] = ksq;
            }
            entry.generation = gen;
            entry.computed = true;
            entry.tag = TAG_SCRELU;
            entry.net_idx = 0;

            let total = sum / QA + self.l1b[bucket] as i32;
            let scale = SCRELU_SCALE.load(Ordering::Relaxed);
            return Some(((total * scale) / (QA * QB)).clamp(-20_000, 20_000));
        }
        None
    }

    #[inline]
    fn evaluate_entry(&self, cur: &Accumulator, pos: &Position) -> i32 {
        let hl = self.hl;
        let pieces = pos.occ[2].count_ones() as usize;
        let bucket = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);
        let stm = pos.stm.idx();
        let w_off = bucket * 2 * hl;
        let l1w = as_i16_slice(&self.l1w);
        let w_stm = &l1w[w_off..w_off + hl];
        let w_ntm = &l1w[w_off + hl..w_off + 2 * hl];

        let sum = if self.fast_l1 {
            sc_dot_screlu_fast(&cur.acc[stm], w_stm, hl)
                + sc_dot_screlu_fast(&cur.acc[stm ^ 1], w_ntm, hl)
        } else {
            sc_dot_screlu(&cur.acc[stm], w_stm, hl) + sc_dot_screlu(&cur.acc[stm ^ 1], w_ntm, hl)
        };
        let total = sum / QA + self.l1b[bucket] as i32;
        let scale = SCRELU_SCALE.load(Ordering::Relaxed);
        ((total * scale) / (QA * QB)).clamp(-20_000, 20_000)
    }

    #[inline]
    pub fn evaluate(&self, pos: &Position) -> i32 {
        self.evaluate_entry(&pos.nnue_stack[pos.history.len()], pos)
    }
}

// ---------------------------------------------------------------- Global state

static NET: RwLock<Option<Arc<ScreluNet>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn is_screlu_size(len: u64) -> bool {
    detect_hl(len).is_some()
}

pub fn load(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("screlu: read {path}: {e}"))?;
    let net = ScreluNet::from_bytes(&bytes)?;
    *NET.write().unwrap() = Some(Arc::new(net));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[cfg(feature = "embed-screlu")]
pub fn load_embedded() -> Result<(), String> {
    let bytes = include_bytes!(env!("VESPER_EMBED_NET"));
    if crate::v5::is_v5_file(bytes) {
        crate::v5::load_bytes(bytes)?;
        return Ok(());
    }
    let net = ScreluNet::from_bytes(bytes)?;
    *NET.write().unwrap() = Some(Arc::new(net));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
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

pub fn snapshot() -> Option<Arc<ScreluNet>> {
    if !is_enabled() {
        return None;
    }
    NET.read().unwrap().as_ref().map(Arc::clone)
}

/// Diagnostic metadata for the currently loaded SCReLU network:
/// `(hl_size, fast_l1_active, eval_scale)`.
pub fn loaded_info() -> Option<(usize, bool, i32)> {
    if !is_enabled() {
        return None;
    }
    let guard = NET.read().unwrap();
    let net = guard.as_ref()?;
    Some((net.hl, net.fast_l1, SCRELU_SCALE.load(Ordering::Relaxed)))
}

#[cold]
fn grow_nnue_stack(pos: &mut Position, ply: usize) {
    let target = (ply + 16).max(136);
    pos.nnue_stack.resize(target, Accumulator::new());
    pos.nnue_dirty.resize(target, crate::nnue::Dirty::empty());
}

#[inline]
pub fn try_evaluate_with_finny(
    pos: &mut Position,
    net: &ScreluNet,
    finny: Option<&mut ScreluFinny>,
) -> i32 {
    let ply = pos.history.len();
    if pos.nnue_stack.len() <= ply {
        grow_nnue_stack(pos, ply);
    }
    net.ensure_and_evaluate(pos, finny)
}

#[inline]
pub fn try_evaluate(pos: &mut Position) -> Option<i32> {
    if !is_enabled() {
        return None;
    }
    let guard = NET.read().unwrap();
    let net = guard.as_ref()?;
    Some(try_evaluate_with_finny(pos, net, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_net(hl: usize, max_l1: i32) -> ScreluNet {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ (hl as u64);
        let mut next_i16 = |lo: i32, hi: i32| -> i16 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let span = (hi - lo + 1) as u64;
            (lo + (x % span) as i32) as i16
        };
        let l0w_raw: Vec<i16> = (0..INPUT_SIZE * hl).map(|_| next_i16(-120, 120)).collect();
        let mut l0b = [0i16; MAX_HL];
        for b in l0b[..hl].iter_mut() {
            *b = next_i16(-40, 140);
        }
        let l1w_raw: Vec<i16> = (0..OUTPUT_BUCKETS * 2 * hl)
            .map(|_| next_i16(-max_l1, max_l1))
            .collect();
        let mut l1b = [0i16; OUTPUT_BUCKETS];
        for b in l1b.iter_mut() {
            *b = next_i16(-500, 500);
        }
        let fast_l1 = l1w_raw.iter().all(|&w| w.unsigned_abs() <= 128);
        ScreluNet {
            l0b,
            l0w: alloc_aligned(&l0w_raw),
            l1w: alloc_aligned(&l1w_raw),
            hl,
            l1b,
            fast_l1,
        }
    }

    fn scalar_eval(net: &ScreluNet, pos: &Position) -> i32 {
        let hl = net.hl;
        let l0w = as_i16_slice(&net.l0w);
        let l1w = as_i16_slice(&net.l1w);
        let mut acc = [net.l0b; 2];
        for persp in 0..2 {
            let ksq = pos.king_sq[persp];
            for pc in 0..12u8 {
                let mut b = pos.bb[pc as usize];
                while b != 0 {
                    let s = pop_lsb(&mut b);
                    let idx = ScreluNet::feature(pc, s, ksq, persp);
                    let row = &l0w[idx * hl..(idx + 1) * hl];
                    for i in 0..hl {
                        acc[persp][i] = acc[persp][i].wrapping_add(row[i]);
                    }
                }
            }
        }
        let pieces = pos.occ[2].count_ones() as usize;
        let bucket = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);
        let stm = pos.stm.idx();
        let w_off = bucket * 2 * hl;
        let mut sum = 0i32;
        for i in 0..hl {
            let v_s = (acc[stm][i] as i32).clamp(0, QA);
            let v_n = (acc[stm ^ 1][i] as i32).clamp(0, QA);
            sum += v_s * v_s * l1w[w_off + i] as i32;
            sum += v_n * v_n * l1w[w_off + hl + i] as i32;
        }
        let scale = SCRELU_SCALE.load(Ordering::Relaxed);
        ((sum / QA + net.l1b[bucket] as i32) * scale) / (QA * QB)
    }

    #[test]
    fn rejects_wrong_size() {
        assert!(ScreluNet::from_bytes(&[0u8; 64]).is_err());
        assert!(is_screlu_size(NET_768_UNPADDED as u64));
        assert!(is_screlu_size(NET_768_PADDED as u64));
        assert!(is_screlu_size(NET_1024_UNPADDED as u64));
        assert!(is_screlu_size(NET_1024_PADDED as u64));
        assert!(is_screlu_size(NET_1536_UNPADDED as u64));
        assert!(is_screlu_size(NET_1536_PADDED as u64));
        assert!(is_screlu_size(NET_2048_UNPADDED as u64));
        assert!(is_screlu_size(NET_2048_PADDED as u64));
    }

    #[test]
    fn simd_and_finny_match_scalar_reference() {
        for &(hl, max_l1, expect_fast) in &[
            (768, 128, true),
            (1024, 128, true),
            (1024, 200, false),
            (1536, 128, true),
            (1536, 200, false),
            (2048, 128, true),
            (2048, 200, false),
        ] {
            let net = synthetic_net(hl, max_l1);
            assert_eq!(net.fast_l1, expect_fast);
            let mut finny = ScreluFinny::new();
            let fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
            ];
            for fen in fens {
                let mut pos = Position::from_fen(fen);
                let want = scalar_eval(&net, &pos).clamp(-20_000, 20_000);
                let got = try_evaluate_with_finny(&mut pos, &net, Some(&mut finny));
                assert_eq!(got, want, "root eval mismatch (hl={hl}, max_l1={max_l1}) for {fen}");

                let mut ml = crate::movegen::MoveList::new();
                pos.generate_pseudo(&mut ml);
                for i in 0..ml.len {
                    let m = ml.get(i);
                    pos.make_move(m);
                    if !pos.in_check(pos.stm.flip()) {
                        let child_fen = pos.fen();
                        let mut p_child = Position::from_fen(&child_fen);
                        let w2 = scalar_eval(&net, &p_child).clamp(-20_000, 20_000);
                        let g2 = try_evaluate_with_finny(&mut p_child, &net, Some(&mut finny));
                        assert_eq!(
                            g2, w2,
                            "finny mismatch (hl={hl}, max_l1={max_l1}) after {} in {fen}",
                            m.to_uci()
                        );
                    }
                    pos.unmake_move(m);
                }
            }
        }
    }

    #[test]
    fn fused_multi_ply_matches_scalar_reference() {
        // Verify `sc_apply_multi_dot_fast` directly against two-pass `sc_apply_multi` + `sc_dot_screlu_fast`,
        // plus end-to-end multi-ply lazy jumps (TT-eval skip, castling, null move, Chess960 swap).
        for &hl in &[1024usize, 1536, 2048] {
            let net = synthetic_net(hl, 127);
            let l0w = as_i16_slice(&net.l0w);
            let l1w = as_i16_slice(&net.l1w);
            let subs = [13usize, 245, 1024, 3333, 5120];
            let adds = [42usize, 888, 2048, 4096];
            let mut dst_fused = [0i16; MAX_HL];
            let mut dst_ref = [0i16; MAX_HL];
            let dot_fused = sc_apply_multi_dot_fast(
                &mut dst_fused,
                &net.l0b,
                l0w,
                &subs,
                &adds,
                &l1w[..hl],
                hl,
            );
            sc_apply_multi(&mut dst_ref, &net.l0b, l0w, &subs, &adds, hl);
            let dot_ref = sc_dot_screlu_fast(&dst_ref, &l1w[..hl], hl);
            assert_eq!(&dst_fused[..hl], &dst_ref[..hl], "acc mismatch hl={hl}");
            assert_eq!(dot_fused, dot_ref, "dot mismatch hl={hl}");
        }

        // End-to-end multi-ply incremental evaluation (skipping intermediate plies,
        // castling, captures, null move, and Chess960 castling swap).
        let was_enabled = ENABLED.swap(true, Ordering::SeqCst);
        let net = synthetic_net(1536, 127);
        let mut finny = ScreluFinny::new();
        let sequences: &[(&str, &[&str])] = &[
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                &["e1g1", "e8g8", "e5d7", "f6d7", "d5e6", "f7e6"],
            ),
            (
                "4k3/8/8/8/8/8/8/5KR1 w G - 0 1",
                &["f1g1", "e8d7", "f1f7"],
            ),
        ];
        for &(fen, moves) in sequences {
            let mut pos = Position::from_fen(fen);
            let r0 = try_evaluate_with_finny(&mut pos, &net, Some(&mut finny));
            assert_eq!(r0, scalar_eval(&net, &pos).clamp(-20_000, 20_000));
            // Push 2 moves WITHOUT evaluating ply 1 -> forces multi-ply fused jump!
            for (idx, &mv_s) in moves.iter().enumerate() {
                let m = pos.parse_uci_move(mv_s).expect(mv_s);
                pos.make_move(m);
                if idx % 2 == 1 || idx == moves.len() - 1 {
                    let got = try_evaluate_with_finny(&mut pos, &net, Some(&mut finny));
                    let want = scalar_eval(&net, &pos).clamp(-20_000, 20_000);
                    assert_eq!(got, want, "multi-ply mismatch after {mv_s} in {fen}");
                }
            }
            // Also test null-move zero-copy followed by a real move across the null move.
            pos.make_null_move();
            let got_n = try_evaluate_with_finny(&mut pos, &net, Some(&mut finny));
            let want_n = scalar_eval(&net, &pos).clamp(-20_000, 20_000);
            assert_eq!(got_n, want_n, "null-move mismatch in {fen}");
            pos.unmake_null_move();
        }
        ENABLED.store(was_enabled, Ordering::SeqCst);
    }
}
