//! Vesper v5 Deep-Head NNUE backend:
//!   `(768 * 10hm -> HL) x 2 -> Pairwise (HL) -> 16 -> 32 -> 1` (8 output buckets)
//!
//! File format (`VESPER5\0` magic):
//!   - magic: `[u8; 8]` = `b"VESPER5\0"`
//!   - header: `hl: u32, l1: u32, l2: u32, out_buckets: u32` (little-endian)
//!   - `l0w`: `[7680 * hl]` i16 (QA = 255, virtual factoriser pre-merged)
//!   - `l0b`: `[hl]` i16 (QA = 255)
//!   - `fc1_w`: `[8][hl][l1]` f32 (quantized at load to `i8` `[8][l1][hl]` + per-row scale)
//!   - `fc1_b`: `[8][l1]` f32
//!   - `fc2_w`: `[8][l1][l2]` f32 (transposed to `[8][l2][l1]` at load)
//!   - `fc2_b`: `[8][l2]` f32
//!   - `fc3_w`: `[8][l2]` f32
//!   - `fc3_b`: `[8]` f32

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const MAGIC: &[u8; 8] = b"VESPER5\0";
pub const MAGIC_RES: &[u8; 8] = b"VESP5R\0\0";
pub const MAGIC_V7: &[u8; 8] = b"VESPER7\0";
/// Exact unpadded byte size of Bullet `vesper-v5/v6` Deep-Head+PSQT (`quantised.bin`):
/// l0w(7680*hl*i16) + l0b(hl*i16) + psqtw(7680*8*f32) + l1w(8*16*hl*f32) + l1b(8*16*f32)
/// + l2w(8*32*32*f32) + l2b(8*32*f32) + l3w(8*32*f32) + l3b(8*f32).
pub const fn bullet_deep_psqt_bytes(hl: usize) -> usize {
    (INPUT_SIZE * hl + hl) * 2
        + (INPUT_SIZE * OUTPUT_BUCKETS
            + OUTPUT_BUCKETS * 16 * hl
            + OUTPUT_BUCKETS * 16
            + OUTPUT_BUCKETS * 32 * 32
            + OUTPUT_BUCKETS * 32
            + OUTPUT_BUCKETS * 32
            + OUTPUT_BUCKETS)
            * 4
}
pub const BULLET_V5_PSQT_BYTES: usize = bullet_deep_psqt_bytes(768);
pub const BULLET_V6_1024_PSQT_BYTES: usize = bullet_deep_psqt_bytes(1024);
pub const INPUT_BUCKETS: usize = 10;
pub const MAX_INPUT_BUCKETS: usize = 16;
pub const INPUT_SIZE: usize = 768 * INPUT_BUCKETS; // 7680
pub const OUTPUT_BUCKETS: usize = 8;
pub const MAX_V5_HL: usize = 2048;
pub const MAX_L1: usize = 32;
pub const MAX_L2: usize = 64;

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

/// Vesper v7 16-bucket HalfKAv2-style mirrored king layout:
/// Ranks 1-2 have exact per-square resolution (8 buckets for castled/fianchetto king safety),
/// Ranks 3-8 split flank (a-b) vs center (c-d) across 4 vertical bands (8 endgame/king-walk buckets).
#[rustfmt::skip]
const BUCKET_LAYOUT_16: [usize; 32] = [
    0,  1,  2,  3,
    4,  5,  6,  7,
    8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

const fn make_bucket_table(layout: &[usize; 32]) -> [usize; 64] {
    let file_map = [0usize, 1, 2, 3, 3, 2, 1, 0];
    let mut t = [0usize; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = layout[(sq / 8) * 4 + file_map[sq % 8]];
        sq += 1;
    }
    t
}

const BUCKET_TABLE: [usize; 64] = make_bucket_table(&BUCKET_LAYOUT);
const BUCKET_TABLE_16: [usize; 64] = make_bucket_table(&BUCKET_LAYOUT_16);

/// Stockfish-style 8-bit bitmask -> compacted non-zero chunk index lookup table
/// for branchless sparse 4-byte SDOT L1 inference.
#[allow(dead_code)]
const fn make_nnz_table() -> [[u16; 8]; 256] {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut k = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (mask & (1 << bit)) != 0 {
                table[mask][k] = bit as u16;
                k += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
}

#[allow(dead_code)]
static NNZ_TABLE: [[u16; 8]; 256] = make_nnz_table();

#[allow(dead_code)]
const fn make_popcnt8() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        table[mask] = mask.count_ones() as u8;
        mask += 1;
    }
    table
}

#[allow(dead_code)]
static POPCNT8: [u8; 256] = make_popcnt8();

const PSQT_Q: f32 = 65536.0;
const INV_PSQT_Q: f32 = 1.0 / PSQT_Q;

#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Tile128([i16; 64]);

#[repr(C)]
#[derive(Clone, Copy)]
struct V5FinnyMeta {
    psqt: [i32; OUTPUT_BUCKETS],
    bb: [Bitboard; 12],
    generation: u64,
}

impl V5FinnyMeta {
    const fn empty() -> Self {
        Self {
            psqt: [0; OUTPUT_BUCKETS],
            bb: [0; 12],
            generation: u64::MAX,
        }
    }
}

static NEXT_FINNY_TOKEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_finny_token() -> u64 {
    let t = NEXT_FINNY_TOKEN.fetch_add(1, Ordering::Relaxed);
    if t == 0 {
        NEXT_FINNY_TOKEN.fetch_add(1, Ordering::Relaxed)
    } else {
        t
    }
}

#[repr(C, align(64))]
struct V5Scratch {
    x_u32: [u32; MAX_V5_HL / 4],
    masks: [u64; MAX_V5_HL / 256],
    nnz: [u16; MAX_V5_HL / 4 + 8],
}

/// Compact contiguous `V5Finny`:
/// - `stack_acc`: single 128B-aligned allocation with odd-skew stride `2*hl + 128B` per ply
///   (`4224B = 33*128B` for v6-1024 vs 8320B; `6272B = 49*128B` for v7-1536 vs 8320B).
///   Each ply packs `[acc[0] (hl*i16), acc[1] (hl*i16), psqt (64B), king_sq (2B)]` so one
///   pointer reaches everything and avoids power-of-2 L1D set aliasing.
/// - `finny_acc` + `finny_meta`: sized to `4 * input_buckets` and `hl` (`85 KB` for v6-1024,
///   `201 KB` for v7-1536, vs `270 KB`).
pub struct V5Finny {
    finny_acc: Vec<Tile128>,
    finny_meta: Vec<V5FinnyMeta>,
    stack_acc: Vec<Tile128>,
    stack_cap: usize,
    stride: usize,        // exact multiple of 64 (== hl for all v5/v6/v7 deep+psqt)
    ply_i16_stride: usize,// 2 * stride + 64 (odd number of 128B tiles)
    #[allow(dead_code)]
    scratch: Box<V5Scratch>,
    token: u64,
    cfg_key: u64,
}

impl V5Finny {
    pub fn new() -> Self {
        Self {
            finny_acc: Vec::new(),
            finny_meta: Vec::new(),
            stack_acc: Vec::new(),
            stack_cap: 0,
            stride: 0,
            ply_i16_stride: 0,
            scratch: Box::new(V5Scratch {
                x_u32: [0; MAX_V5_HL / 4],
                masks: [0; MAX_V5_HL / 256],
                nnz: [0; MAX_V5_HL / 4 + 8],
            }),
            token: next_finny_token(),
            cfg_key: u64::MAX,
        }
    }

    pub fn clear(&mut self) {
        for m in self.finny_meta.iter_mut() {
            m.generation = u64::MAX;
        }
        self.token = next_finny_token();
        self.cfg_key = u64::MAX;
    }

    #[cold]
    #[inline(never)]
    fn configure(&mut self, input_buckets: usize, hl: usize, cfg_key: u64) {
        let stride = (hl + 63) & !63;
        let tiles_per_persp = stride / 64;
        let tiles_per_ply = tiles_per_persp * 2 + 1;
        let n_entries = 4 * input_buckets;
        let need_finny_acc = n_entries * tiles_per_persp;
        if self.stride != stride || self.finny_meta.len() != n_entries || self.finny_acc.len() != need_finny_acc {
            self.stride = stride;
            self.ply_i16_stride = tiles_per_ply * 64;
            self.finny_meta = vec![V5FinnyMeta::empty(); n_entries];
            self.finny_acc = vec![Tile128([0; 64]); need_finny_acc];
            let target_cap = self.stack_cap.max(136);
            self.stack_cap = target_cap;
            self.stack_acc = vec![Tile128([0; 64]); target_cap * tiles_per_ply];
        }
        self.token = next_finny_token();
        self.cfg_key = cfg_key;
    }
}

#[cold]
#[inline(never)]
fn grow_v5_stacks(pos: &mut Position, finny: &mut V5Finny, ply: usize) {
    let target = (ply + 16).max(136);
    if pos.nnue_dirty.len() <= ply {
        pos.nnue_dirty.resize(target, crate::nnue::Dirty::empty());
    }
    if finny.stack_cap <= ply {
        let tiles_per_ply = finny.ply_i16_stride / 64;
        finny.stack_acc.resize(target * tiles_per_ply, Tile128([0; 64]));
        finny.stack_cap = target;
    }
}

#[inline(always)]
unsafe fn ply_psqt_ptr(ply_base: *mut i16, stride: usize) -> *mut [i32; OUTPUT_BUCKETS] {
    ply_base.add(stride * 2) as *mut [i32; OUTPUT_BUCKETS]
}

#[inline(always)]
unsafe fn ply_king_ptr(ply_base: *mut i16, stride: usize) -> *mut [u8; 2] {
    (ply_base.add(stride * 2) as *mut u8).add(64) as *mut [u8; 2]
}

// ---------------------------------------------------------------- SIMD helpers

#[allow(dead_code)]
#[inline(always)]
unsafe fn prefetch_line(p: *const i16) {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) (p as *const u8),
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        _mm_prefetch(p as *const i8, _MM_HINT_T0);
        _mm_prefetch((p as *const i8).add(64), _MM_HINT_T0);
    }
    let _ = p;
}

#[allow(dead_code)]
#[inline(always)]
unsafe fn prefetch_l0_tiled(row: *const i16) {
    #[cfg(target_arch = "aarch64")]
    {
        // Prefetch opening 1024B (8 x 128B cache lines) to hide SLC/DRAM latency on
        // 15 MB (v6-1024) and 36 MB (v7-1536) L0 weight tables on Apple Silicon.
        let p0 = row as *const u8;
        std::arch::asm!(
            "prfm pldl1keep, [{p0}]",
            "prfm pldl1keep, [{p0}, #128]",
            "prfm pldl1keep, [{p0}, #256]",
            "prfm pldl1keep, [{p0}, #384]",
            "prfm pldl1keep, [{p0}, #512]",
            "prfm pldl1keep, [{p0}, #640]",
            "prfm pldl1keep, [{p0}, #768]",
            "prfm pldl1keep, [{p0}, #896]",
            p0 = in(reg) p0,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let p0 = row as *const i8;
        _mm_prefetch(p0, _MM_HINT_T0);
        _mm_prefetch(p0.add(64), _MM_HINT_T0);
        _mm_prefetch(p0.add(128), _MM_HINT_T0);
        _mm_prefetch(p0.add(X86_512), _MM_HINT_T0);
    }
    let _ = row;
}

#[inline(always)]
fn acc_sub_inplace(acc: &mut [i16], row: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr();
        let r = row.as_ptr();
        while i < hl {
            let v0 = vsubq_s16(vld1q_s16(a.add(i)), vld1q_s16(r.add(i)));
            let v1 = vsubq_s16(vld1q_s16(a.add(i + 8)), vld1q_s16(r.add(i + 8)));
            let v2 = vsubq_s16(vld1q_s16(a.add(i + 16)), vld1q_s16(r.add(i + 16)));
            let v3 = vsubq_s16(vld1q_s16(a.add(i + 24)), vld1q_s16(r.add(i + 24)));
            vst1q_s16(a.add(i), v0);
            vst1q_s16(a.add(i + 8), v1);
            vst1q_s16(a.add(i + 16), v2);
            vst1q_s16(a.add(i + 24), v3);
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr() as *mut __m256i;
        let r = row.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let v0 = _mm256_sub_epi16(_mm256_loadu_si256(a.add(i)), _mm256_loadu_si256(r.add(i)));
            let v1 = _mm256_sub_epi16(_mm256_loadu_si256(a.add(i + 1)), _mm256_loadu_si256(r.add(i + 1)));
            _mm256_storeu_si256(a.add(i), v0);
            _mm256_storeu_si256(a.add(i + 1), v1);
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        acc[i] = acc[i].wrapping_sub(row[i]);
    }
}

#[inline(always)]
fn acc_add_inplace(acc: &mut [i16], row: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr();
        let r = row.as_ptr();
        while i < hl {
            let v0 = vaddq_s16(vld1q_s16(a.add(i)), vld1q_s16(r.add(i)));
            let v1 = vaddq_s16(vld1q_s16(a.add(i + 8)), vld1q_s16(r.add(i + 8)));
            let v2 = vaddq_s16(vld1q_s16(a.add(i + 16)), vld1q_s16(r.add(i + 16)));
            let v3 = vaddq_s16(vld1q_s16(a.add(i + 24)), vld1q_s16(r.add(i + 24)));
            vst1q_s16(a.add(i), v0);
            vst1q_s16(a.add(i + 8), v1);
            vst1q_s16(a.add(i + 16), v2);
            vst1q_s16(a.add(i + 24), v3);
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr() as *mut __m256i;
        let r = row.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let v0 = _mm256_add_epi16(_mm256_loadu_si256(a.add(i)), _mm256_loadu_si256(r.add(i)));
            let v1 = _mm256_add_epi16(_mm256_loadu_si256(a.add(i + 1)), _mm256_loadu_si256(r.add(i + 1)));
            _mm256_storeu_si256(a.add(i), v0);
            _mm256_storeu_si256(a.add(i + 1), v1);
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        acc[i] = acc[i].wrapping_add(row[i]);
    }
}

#[inline(always)]
fn acc_sub_add_inplace(acc: &mut [i16], sub: &[i16], add: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr();
        let r = sub.as_ptr();
        let p = add.as_ptr();
        while i < hl {
            let v0 = vaddq_s16(vsubq_s16(vld1q_s16(a.add(i)), vld1q_s16(r.add(i))), vld1q_s16(p.add(i)));
            let v1 = vaddq_s16(vsubq_s16(vld1q_s16(a.add(i + 8)), vld1q_s16(r.add(i + 8))), vld1q_s16(p.add(i + 8)));
            let v2 = vaddq_s16(vsubq_s16(vld1q_s16(a.add(i + 16)), vld1q_s16(r.add(i + 16))), vld1q_s16(p.add(i + 16)));
            let v3 = vaddq_s16(vsubq_s16(vld1q_s16(a.add(i + 24)), vld1q_s16(r.add(i + 24))), vld1q_s16(p.add(i + 24)));
            vst1q_s16(a.add(i), v0);
            vst1q_s16(a.add(i + 8), v1);
            vst1q_s16(a.add(i + 16), v2);
            vst1q_s16(a.add(i + 24), v3);
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let a = acc.as_mut_ptr() as *mut __m256i;
        let r = sub.as_ptr() as *const __m256i;
        let p = add.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(a.add(i)), _mm256_loadu_si256(r.add(i))), _mm256_loadu_si256(p.add(i)));
            let v1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(a.add(i + 1)), _mm256_loadu_si256(r.add(i + 1))), _mm256_loadu_si256(p.add(i + 1)));
            _mm256_storeu_si256(a.add(i), v0);
            _mm256_storeu_si256(a.add(i + 1), v1);
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        acc[i] = acc[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
fn acc_add4_inplace(acc: &mut [i16], a0: &[i16], a1: &[i16], a2: &[i16], a3: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let d = acc.as_mut_ptr();
        let p0 = a0.as_ptr();
        let p1 = a1.as_ptr();
        let p2 = a2.as_ptr();
        let p3 = a3.as_ptr();
        while i < hl {
            let s0 = vaddq_s16(vaddq_s16(vld1q_s16(p0.add(i)), vld1q_s16(p1.add(i))), vaddq_s16(vld1q_s16(p2.add(i)), vld1q_s16(p3.add(i))));
            let s1 = vaddq_s16(vaddq_s16(vld1q_s16(p0.add(i + 8)), vld1q_s16(p1.add(i + 8))), vaddq_s16(vld1q_s16(p2.add(i + 8)), vld1q_s16(p3.add(i + 8))));
            let s2 = vaddq_s16(vaddq_s16(vld1q_s16(p0.add(i + 16)), vld1q_s16(p1.add(i + 16))), vaddq_s16(vld1q_s16(p2.add(i + 16)), vld1q_s16(p3.add(i + 16))));
            let s3 = vaddq_s16(vaddq_s16(vld1q_s16(p0.add(i + 24)), vld1q_s16(p1.add(i + 24))), vaddq_s16(vld1q_s16(p2.add(i + 24)), vld1q_s16(p3.add(i + 24))));
            vst1q_s16(d.add(i), vaddq_s16(vld1q_s16(d.add(i)), s0));
            vst1q_s16(d.add(i + 8), vaddq_s16(vld1q_s16(d.add(i + 8)), s1));
            vst1q_s16(d.add(i + 16), vaddq_s16(vld1q_s16(d.add(i + 16)), s2));
            vst1q_s16(d.add(i + 24), vaddq_s16(vld1q_s16(d.add(i + 24)), s3));
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let d = acc.as_mut_ptr() as *mut __m256i;
        let p0 = a0.as_ptr() as *const __m256i;
        let p1 = a1.as_ptr() as *const __m256i;
        let p2 = a2.as_ptr() as *const __m256i;
        let p3 = a3.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let s0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256(p0.add(i)), _mm256_loadu_si256(p1.add(i))), _mm256_add_epi16(_mm256_loadu_si256(p2.add(i)), _mm256_loadu_si256(p3.add(i))));
            let s1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 1)), _mm256_loadu_si256(p1.add(i + 1))), _mm256_add_epi16(_mm256_loadu_si256(p2.add(i + 1)), _mm256_loadu_si256(p3.add(i + 1))));
            _mm256_storeu_si256(d.add(i), _mm256_add_epi16(_mm256_loadu_si256(d.add(i)), s0));
            _mm256_storeu_si256(d.add(i + 1), _mm256_add_epi16(_mm256_loadu_si256(d.add(i + 1)), s1));
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        acc[i] = acc[i].wrapping_add(a0[i]).wrapping_add(a1[i]).wrapping_add(a2[i]).wrapping_add(a3[i]);
    }
}

#[inline(always)]
fn acc_sub2_add2_inplace(acc: &mut [i16], r0: &[i16], r1: &[i16], a0: &[i16], a1: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let d = acc.as_mut_ptr();
        let s0 = r0.as_ptr();
        let s1 = r1.as_ptr();
        let p0 = a0.as_ptr();
        let p1 = a1.as_ptr();
        while i < hl {
            let d0 = vsubq_s16(vaddq_s16(vld1q_s16(p0.add(i)), vld1q_s16(p1.add(i))), vaddq_s16(vld1q_s16(s0.add(i)), vld1q_s16(s1.add(i))));
            let d1 = vsubq_s16(vaddq_s16(vld1q_s16(p0.add(i + 8)), vld1q_s16(p1.add(i + 8))), vaddq_s16(vld1q_s16(s0.add(i + 8)), vld1q_s16(s1.add(i + 8))));
            let d2 = vsubq_s16(vaddq_s16(vld1q_s16(p0.add(i + 16)), vld1q_s16(p1.add(i + 16))), vaddq_s16(vld1q_s16(s0.add(i + 16)), vld1q_s16(s1.add(i + 16))));
            let d3 = vsubq_s16(vaddq_s16(vld1q_s16(p0.add(i + 24)), vld1q_s16(p1.add(i + 24))), vaddq_s16(vld1q_s16(s0.add(i + 24)), vld1q_s16(s1.add(i + 24))));
            vst1q_s16(d.add(i), vaddq_s16(vld1q_s16(d.add(i)), d0));
            vst1q_s16(d.add(i + 8), vaddq_s16(vld1q_s16(d.add(i + 8)), d1));
            vst1q_s16(d.add(i + 16), vaddq_s16(vld1q_s16(d.add(i + 16)), d2));
            vst1q_s16(d.add(i + 24), vaddq_s16(vld1q_s16(d.add(i + 24)), d3));
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let d = acc.as_mut_ptr() as *mut __m256i;
        let s0 = r0.as_ptr() as *const __m256i;
        let s1 = r1.as_ptr() as *const __m256i;
        let p0 = a0.as_ptr() as *const __m256i;
        let p1 = a1.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let d0 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256(p0.add(i)), _mm256_loadu_si256(p1.add(i))), _mm256_add_epi16(_mm256_loadu_si256(s0.add(i)), _mm256_loadu_si256(s1.add(i))));
            let d1 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_loadu_si256(p0.add(i + 1)), _mm256_loadu_si256(p1.add(i + 1))), _mm256_add_epi16(_mm256_loadu_si256(s0.add(i + 1)), _mm256_loadu_si256(s1.add(i + 1))));
            _mm256_storeu_si256(d.add(i), _mm256_add_epi16(_mm256_loadu_si256(d.add(i)), d0));
            _mm256_storeu_si256(d.add(i + 1), _mm256_add_epi16(_mm256_loadu_si256(d.add(i + 1)), d1));
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        acc[i] = acc[i].wrapping_sub(r0[i]).wrapping_sub(r1[i]).wrapping_add(a0[i]).wrapping_add(a1[i]);
    }
}

#[inline(always)]
fn acc_copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        let r = sub.as_ptr();
        let a = add.as_ptr();
        while i < hl {
            let v0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i)), vld1q_s16(r.add(i))), vld1q_s16(a.add(i)));
            let v1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 8)), vld1q_s16(r.add(i + 8))), vld1q_s16(a.add(i + 8)));
            let v2 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 16)), vld1q_s16(r.add(i + 16))), vld1q_s16(a.add(i + 16)));
            let v3 = vaddq_s16(vsubq_s16(vld1q_s16(s.add(i + 24)), vld1q_s16(r.add(i + 24))), vld1q_s16(a.add(i + 24)));
            vst1q_s16(d.add(i), v0);
            vst1q_s16(d.add(i + 8), v1);
            vst1q_s16(d.add(i + 16), v2);
            vst1q_s16(d.add(i + 24), v3);
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let d = dst.as_mut_ptr() as *mut __m256i;
        let s = src.as_ptr() as *const __m256i;
        let r = sub.as_ptr() as *const __m256i;
        let a = add.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(s.add(i)), _mm256_loadu_si256(r.add(i))), _mm256_loadu_si256(a.add(i)));
            let v1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_loadu_si256(s.add(i + 1)), _mm256_loadu_si256(r.add(i + 1))), _mm256_loadu_si256(a.add(i + 1)));
            _mm256_storeu_si256(d.add(i), v0);
            _mm256_storeu_si256(d.add(i + 1), v1);
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
fn acc_copy_sub2_add(dst: &mut [i16], src: &[i16], sub0: &[i16], sub1: &[i16], add: &[i16], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        let r0 = sub0.as_ptr();
        let r1 = sub1.as_ptr();
        let a = add.as_ptr();
        while i < hl {
            let v0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add(i)), vld1q_s16(r0.add(i))), vld1q_s16(r1.add(i))), vld1q_s16(a.add(i)));
            let v1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 8)), vld1q_s16(r0.add(i + 8))), vld1q_s16(r1.add(i + 8))), vld1q_s16(a.add(i + 8)));
            let v2 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 16)), vld1q_s16(r0.add(i + 16))), vld1q_s16(r1.add(i + 16))), vld1q_s16(a.add(i + 16)));
            let v3 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add(i + 24)), vld1q_s16(r0.add(i + 24))), vld1q_s16(r1.add(i + 24))), vld1q_s16(a.add(i + 24)));
            vst1q_s16(d.add(i), v0);
            vst1q_s16(d.add(i + 8), v1);
            vst1q_s16(d.add(i + 16), v2);
            vst1q_s16(d.add(i + 24), v3);
            i += 32;
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let d = dst.as_mut_ptr() as *mut __m256i;
        let s = src.as_ptr() as *const __m256i;
        let r0 = sub0.as_ptr() as *const __m256i;
        let r1 = sub1.as_ptr() as *const __m256i;
        let a = add.as_ptr() as *const __m256i;
        while i < hl / 16 {
            let v0 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(s.add(i)), _mm256_loadu_si256(r0.add(i))), _mm256_loadu_si256(r1.add(i))), _mm256_loadu_si256(a.add(i)));
            let v1 = _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(_mm256_loadu_si256(s.add(i + 1)), _mm256_loadu_si256(r0.add(i + 1))), _mm256_loadu_si256(r1.add(i + 1))), _mm256_loadu_si256(a.add(i + 1)));
            _mm256_storeu_si256(d.add(i), v0);
            _mm256_storeu_si256(d.add(i + 1), v1);
            i += 2;
        }
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for i in 0..hl {
        dst[i] = src[i].wrapping_sub(sub0[i]).wrapping_sub(sub1[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
fn psqt_copy_sub_add(dst: &mut [i32; OUTPUT_BUCKETS], src: &[i32; OUTPUT_BUCKETS], sub: &[i32], add: &[i32]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        let r = sub.as_ptr();
        let a = add.as_ptr();
        vst1q_s32(d, vaddq_s32(vsubq_s32(vld1q_s32(s), vld1q_s32(r)), vld1q_s32(a)));
        vst1q_s32(d.add(4), vaddq_s32(vsubq_s32(vld1q_s32(s.add(4)), vld1q_s32(r.add(4))), vld1q_s32(a.add(4))));
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let v = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_loadu_si256(src.as_ptr() as *const __m256i), _mm256_loadu_si256(sub.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(add.as_ptr() as *const __m256i),
        );
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, v);
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for b in 0..OUTPUT_BUCKETS {
        dst[b] = src[b].wrapping_sub(sub[b]).wrapping_add(add[b]);
    }
}

#[inline(always)]
fn psqt_copy_sub2_add(
    dst: &mut [i32; OUTPUT_BUCKETS],
    src: &[i32; OUTPUT_BUCKETS],
    sub0: &[i32],
    sub1: &[i32],
    add: &[i32],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        let r0 = sub0.as_ptr();
        let r1 = sub1.as_ptr();
        let a = add.as_ptr();
        let v0 = vaddq_s32(vsubq_s32(vsubq_s32(vld1q_s32(s), vld1q_s32(r0)), vld1q_s32(r1)), vld1q_s32(a));
        let v1 = vaddq_s32(
            vsubq_s32(vsubq_s32(vld1q_s32(s.add(4)), vld1q_s32(r0.add(4))), vld1q_s32(r1.add(4))),
            vld1q_s32(a.add(4)),
        );
        vst1q_s32(d, v0);
        vst1q_s32(d.add(4), v1);
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::*;
        let v = _mm256_add_epi32(
            _mm256_sub_epi32(
                _mm256_sub_epi32(_mm256_loadu_si256(src.as_ptr() as *const __m256i), _mm256_loadu_si256(sub0.as_ptr() as *const __m256i)),
                _mm256_loadu_si256(sub1.as_ptr() as *const __m256i),
            ),
            _mm256_loadu_si256(add.as_ptr() as *const __m256i),
        );
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, v);
        return;
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    for b in 0..OUTPUT_BUCKETS {
        dst[b] = src[b].wrapping_sub(sub0[b]).wrapping_sub(sub1[b]).wrapping_add(add[b]);
    }
}

/// Extract 8-bit non-zero chunk mask for 8 adjacent `u32` chunks (`xv0`, `xv1`)
/// without cross-lane `addv` or GPR<->NEON popcount round-trips.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_mask8(xv0: std::arch::aarch64::int8x16_t, xv1: std::arch::aarch64::int8x16_t) -> u64 {
    use std::arch::aarch64::*;
    let z0 = vceqzq_u32(vreinterpretq_u32_s8(xv0));
    let z1 = vceqzq_u32(vreinterpretq_u32_s8(xv1));
    let u16m = vuzp1q_u16(vreinterpretq_u16_u32(z0), vreinterpretq_u16_u32(z1));
    let raw = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(u16m)), 0);
    let nz_bytes = (!raw) & 0x0101_0101_0101_0101u64;
    nz_bytes.wrapping_mul(0x0102_0408_1020_4080u64) >> 56
}

/// NEON fused single-pass helpers for 128-byte cache-line tiled `BulletDeepPsqt` layout:
/// each 64-i16 (128B) tile stores `[lo[0..32], hi[0..32]]` back-to-back in a single Apple M6
/// cache line, halving cold memory streams, halving `prfm` traffic, and freeing `hi` base regs.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_pairwise_nnz_slice(
    acc: *const i16,
    half: usize,
    base: usize,
    x_bytes: *mut i8,
    mask_u64: *mut u64,
) {
    use std::arch::aarch64::*;
    let mut x_ptr = x_bytes.add(base * 4);
    let hl = half * 2;
    let base_tile = base >> 3;
    let n_tiles = hl >> 6;
    let mut m_acc = if (base_tile & 7) != 0 { *mask_u64.add(base_tile >> 3) } else { 0u64 };
    let mut off = 0usize;
    let mut t_abs = base_tile;
    let end_t = base_tile + n_tiles;
    while t_abs < end_t {
        let lp = acc.add(off);
        let hp = lp.add(32);
        let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
            vqmovun_s16(vld1q_s16(lp)),
            vqmovun_s16(vld1q_s16(hp)),
        )));
        let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
            vqmovun_s16(vld1q_s16(lp.add(8))),
            vqmovun_s16(vld1q_s16(hp.add(8))),
        )));
        let xv0 = vreinterpretq_s8_u8(vcombine_u8(p0, p1));
        vst1q_s8(x_ptr, xv0);

        let p2 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
            vqmovun_s16(vld1q_s16(lp.add(16))),
            vqmovun_s16(vld1q_s16(hp.add(16))),
        )));
        let p3 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
            vqmovun_s16(vld1q_s16(lp.add(24))),
            vqmovun_s16(vld1q_s16(hp.add(24))),
        )));
        let xv1 = vreinterpretq_s8_u8(vcombine_u8(p2, p3));
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    if (end_t & 7) != 0 {
        *mask_u64.add(end_t >> 3) = m_acc;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_copy_pairwise_nnz(
    dst: *mut i16,
    src: *const i16,
    half: usize,
    base: usize,
    x_bytes: *mut i8,
    mask_u64: *mut u64,
) {
    use std::arch::aarch64::*;
    let mut x_ptr = x_bytes.add(base * 4);
    let hl = half * 2;
    let base_tile = base >> 3;
    let n_tiles = hl >> 6;
    let mut m_acc = if (base_tile & 7) != 0 { *mask_u64.add(base_tile >> 3) } else { 0u64 };
    let mut off = 0usize;
    let mut t_abs = base_tile;
    let end_t = base_tile + n_tiles;
    while t_abs < end_t {
        let s = src.add(off);
        let d = dst.add(off);
        macro_rules! pair8 {
            ($k:expr) => {{
                let dl = vld1q_s16(s.add($k));
                let dh = vld1q_s16(s.add($k + 32));
                vst1q_s16(d.add($k), dl);
                vst1q_s16(d.add($k + 32), dh);
                vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl), vqmovun_s16(dh))))
            }};
        }
        let xv0 = vreinterpretq_s8_u8(vcombine_u8(pair8!(0), pair8!(8)));
        vst1q_s8(x_ptr, xv0);
        let xv1 = vreinterpretq_s8_u8(vcombine_u8(pair8!(16), pair8!(24)));
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    if (end_t & 7) != 0 {
        *mask_u64.add(end_t >> 3) = m_acc;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_copy_sub_add_pairwise_nnz(
    dst: *mut i16,
    src: *const i16,
    sub: *const i16,
    add: *const i16,
    half: usize,
    base: usize,
    x_bytes: *mut i8,
    mask_u64: *mut u64,
) {
    use std::arch::aarch64::*;
    let mut x_ptr = x_bytes.add(base * 4);
    let hl = half * 2;
    let base_tile = base >> 3;
    let n_tiles = hl >> 6;
    let mut m_acc = if (base_tile & 7) != 0 { *mask_u64.add(base_tile >> 3) } else { 0u64 };
    let mut off = 0usize;
    let mut t_abs = base_tile;
    let end_t = base_tile + n_tiles;
    let pf_end = hl.saturating_sub(512);
    while off < pf_end {
        prefetch_line(sub.add(off + 512));
        prefetch_line(add.add(off + 512));
        let s = src.add(off);
        let r = sub.add(off);
        let a = add.add(off);
        let d = dst.add(off);
        macro_rules! block16 {
            ($k:expr) => {{
                let dl0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k)), vld1q_s16(r.add($k))), vld1q_s16(a.add($k)));
                let dl1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 8)), vld1q_s16(r.add($k + 8))), vld1q_s16(a.add($k + 8)));
                vst1q_s16(d.add($k), dl0);
                vst1q_s16(d.add($k + 8), dl1);

                let dh0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 32)), vld1q_s16(r.add($k + 32))), vld1q_s16(a.add($k + 32)));
                let dh1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 40)), vld1q_s16(r.add($k + 40))), vld1q_s16(a.add($k + 40)));
                vst1q_s16(d.add($k + 32), dh0);
                vst1q_s16(d.add($k + 40), dh1);

                let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl0), vqmovun_s16(dh0))));
                let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl1), vqmovun_s16(dh1))));
                vreinterpretq_s8_u8(vcombine_u8(p0, p1))
            }};
        }
        let xv0 = block16!(0);
        vst1q_s8(x_ptr, xv0);
        let xv1 = block16!(16);
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    while t_abs < end_t {
        let s = src.add(off);
        let r = sub.add(off);
        let a = add.add(off);
        let d = dst.add(off);
        macro_rules! block16 {
            ($k:expr) => {{
                let dl0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k)), vld1q_s16(r.add($k))), vld1q_s16(a.add($k)));
                let dl1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 8)), vld1q_s16(r.add($k + 8))), vld1q_s16(a.add($k + 8)));
                vst1q_s16(d.add($k), dl0);
                vst1q_s16(d.add($k + 8), dl1);

                let dh0 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 32)), vld1q_s16(r.add($k + 32))), vld1q_s16(a.add($k + 32)));
                let dh1 = vaddq_s16(vsubq_s16(vld1q_s16(s.add($k + 40)), vld1q_s16(r.add($k + 40))), vld1q_s16(a.add($k + 40)));
                vst1q_s16(d.add($k + 32), dh0);
                vst1q_s16(d.add($k + 40), dh1);

                let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl0), vqmovun_s16(dh0))));
                let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl1), vqmovun_s16(dh1))));
                vreinterpretq_s8_u8(vcombine_u8(p0, p1))
            }};
        }
        let xv0 = block16!(0);
        vst1q_s8(x_ptr, xv0);
        let xv1 = block16!(16);
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    if (end_t & 7) != 0 {
        *mask_u64.add(end_t >> 3) = m_acc;
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_copy_sub2_add_pairwise_nnz(
    dst: *mut i16,
    src: *const i16,
    sub0: *const i16,
    sub1: *const i16,
    add: *const i16,
    half: usize,
    base: usize,
    x_bytes: *mut i8,
    mask_u64: *mut u64,
) {
    use std::arch::aarch64::*;
    let mut x_ptr = x_bytes.add(base * 4);
    let hl = half * 2;
    let base_tile = base >> 3;
    let n_tiles = hl >> 6;
    let mut m_acc = if (base_tile & 7) != 0 { *mask_u64.add(base_tile >> 3) } else { 0u64 };
    let mut off = 0usize;
    let mut t_abs = base_tile;
    let end_t = base_tile + n_tiles;
    let pf_end = hl.saturating_sub(512);
    while off < pf_end {
        prefetch_line(sub0.add(off + 512));
        prefetch_line(sub1.add(off + 512));
        prefetch_line(add.add(off + 512));
        let s = src.add(off);
        let r0 = sub0.add(off);
        let r1 = sub1.add(off);
        let a = add.add(off);
        let d = dst.add(off);
        macro_rules! block16 {
            ($k:expr) => {{
                let dl0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k)), vld1q_s16(r0.add($k))), vld1q_s16(r1.add($k))), vld1q_s16(a.add($k)));
                let dl1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 8)), vld1q_s16(r0.add($k + 8))), vld1q_s16(r1.add($k + 8))), vld1q_s16(a.add($k + 8)));
                vst1q_s16(d.add($k), dl0);
                vst1q_s16(d.add($k + 8), dl1);

                let dh0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 32)), vld1q_s16(r0.add($k + 32))), vld1q_s16(r1.add($k + 32))), vld1q_s16(a.add($k + 32)));
                let dh1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 40)), vld1q_s16(r0.add($k + 40))), vld1q_s16(r1.add($k + 40))), vld1q_s16(a.add($k + 40)));
                vst1q_s16(d.add($k + 32), dh0);
                vst1q_s16(d.add($k + 40), dh1);

                let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl0), vqmovun_s16(dh0))));
                let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl1), vqmovun_s16(dh1))));
                vreinterpretq_s8_u8(vcombine_u8(p0, p1))
            }};
        }
        let xv0 = block16!(0);
        vst1q_s8(x_ptr, xv0);
        let xv1 = block16!(16);
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    while t_abs < end_t {
        let s = src.add(off);
        let r0 = sub0.add(off);
        let r1 = sub1.add(off);
        let a = add.add(off);
        let d = dst.add(off);
        macro_rules! block16 {
            ($k:expr) => {{
                let dl0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k)), vld1q_s16(r0.add($k))), vld1q_s16(r1.add($k))), vld1q_s16(a.add($k)));
                let dl1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 8)), vld1q_s16(r0.add($k + 8))), vld1q_s16(r1.add($k + 8))), vld1q_s16(a.add($k + 8)));
                vst1q_s16(d.add($k), dl0);
                vst1q_s16(d.add($k + 8), dl1);

                let dh0 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 32)), vld1q_s16(r0.add($k + 32))), vld1q_s16(r1.add($k + 32))), vld1q_s16(a.add($k + 32)));
                let dh1 = vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(s.add($k + 40)), vld1q_s16(r0.add($k + 40))), vld1q_s16(r1.add($k + 40))), vld1q_s16(a.add($k + 40)));
                vst1q_s16(d.add($k + 32), dh0);
                vst1q_s16(d.add($k + 40), dh1);

                let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl0), vqmovun_s16(dh0))));
                let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(dl1), vqmovun_s16(dh1))));
                vreinterpretq_s8_u8(vcombine_u8(p0, p1))
            }};
        }
        let xv0 = block16!(0);
        vst1q_s8(x_ptr, xv0);
        let xv1 = block16!(16);
        vst1q_s8(x_ptr.add(16), xv1);

        let mask = neon_mask8(xv0, xv1);
        m_acc |= mask << ((t_abs & 7) * 8);
        if (t_abs & 7) == 7 {
            *mask_u64.add(t_abs >> 3) = m_acc;
            m_acc = 0;
        }
        x_ptr = x_ptr.add(32);
        off += 64;
        t_abs += 1;
    }
    if (end_t & 7) != 0 {
        *mask_u64.add(end_t >> 3) = m_acc;
    }
}

/// NEON fused single-pass register-tiled kernel for multi-ply walkback and Finny refreshes:
/// reads `src_acc` ONCE per 128-byte tile (`lo[0..32]` + `hi[0..32]`), applies `rem_ptrs`
/// and `add_ptrs` 2 rows at a time in 8 NEON registers (doubling cold L0 MLP and halving
/// dependency chain depth), writes `dst_acc` (and `fe_acc` when `WRITE_FE`) ONCE, and
/// immediately emits pairwise activations + u64 bitmask from registers.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
unsafe fn neon_tiled_apply_pairwise_nnz<const WRITE_FE: bool, const PREFETCH_HEAD: bool>(
    dst: *mut i16,
    fe_dst: *mut i16,
    src: *const i16,
    rem_ptrs: &[*const i16],
    add_ptrs: &[*const i16],
    half: usize,
    base: usize,
    x_bytes: *mut i8,
    mask_u64: *mut u64,
) {
    use std::arch::aarch64::*;
    let mut x_ptr = x_bytes.add(base * 4);
    let hl = half * 2;
    let base_tile = base >> 3;
    let n_tiles = hl >> 6;
    let mut m_acc = if (base_tile & 7) != 0 { *mask_u64.add(base_tile >> 3) } else { 0u64 };

    if PREFETCH_HEAD {
        let mut pf = 0usize;
        for &rp in rem_ptrs {
            if pf >= 8 { break; }
            prefetch_l0_tiled(rp);
            pf += 1;
        }
        for &ap in add_ptrs {
            if pf >= 8 { break; }
            prefetch_l0_tiled(ap);
            pf += 1;
        }
    }

    let n_rem = rem_ptrs.len();
    let n_add = add_ptrs.len();
    let rp_base = rem_ptrs.as_ptr();
    let ap_base = add_ptrs.as_ptr();
    let pf_end = hl.saturating_sub(512);
    let mut off = 0usize;
    let mut t_abs = base_tile;
    let end_t = base_tile + n_tiles;

    macro_rules! tile_body {
        ($do_pf:expr) => {{
            let s = src.add(off);
            let mut lo0 = vld1q_s16(s);
            let mut lo1 = vld1q_s16(s.add(8));
            let mut lo2 = vld1q_s16(s.add(16));
            let mut lo3 = vld1q_s16(s.add(24));
            let mut hi0 = vld1q_s16(s.add(32));
            let mut hi1 = vld1q_s16(s.add(40));
            let mut hi2 = vld1q_s16(s.add(48));
            let mut hi3 = vld1q_s16(s.add(56));

            let mut ri = 0usize;
            while ri + 1 < n_rem {
                let r0 = (*rp_base.add(ri)).add(off);
                let r1 = (*rp_base.add(ri + 1)).add(off);
                if $do_pf {
                    prefetch_line(r0.add(512));
                    prefetch_line(r1.add(512));
                }
                lo0 = vsubq_s16(lo0, vaddq_s16(vld1q_s16(r0), vld1q_s16(r1)));
                lo1 = vsubq_s16(lo1, vaddq_s16(vld1q_s16(r0.add(8)), vld1q_s16(r1.add(8))));
                lo2 = vsubq_s16(lo2, vaddq_s16(vld1q_s16(r0.add(16)), vld1q_s16(r1.add(16))));
                lo3 = vsubq_s16(lo3, vaddq_s16(vld1q_s16(r0.add(24)), vld1q_s16(r1.add(24))));
                hi0 = vsubq_s16(hi0, vaddq_s16(vld1q_s16(r0.add(32)), vld1q_s16(r1.add(32))));
                hi1 = vsubq_s16(hi1, vaddq_s16(vld1q_s16(r0.add(40)), vld1q_s16(r1.add(40))));
                hi2 = vsubq_s16(hi2, vaddq_s16(vld1q_s16(r0.add(48)), vld1q_s16(r1.add(48))));
                hi3 = vsubq_s16(hi3, vaddq_s16(vld1q_s16(r0.add(56)), vld1q_s16(r1.add(56))));
                ri += 2;
            }
            if ri < n_rem {
                let r = (*rp_base.add(ri)).add(off);
                if $do_pf {
                    prefetch_line(r.add(512));
                }
                lo0 = vsubq_s16(lo0, vld1q_s16(r));
                lo1 = vsubq_s16(lo1, vld1q_s16(r.add(8)));
                lo2 = vsubq_s16(lo2, vld1q_s16(r.add(16)));
                lo3 = vsubq_s16(lo3, vld1q_s16(r.add(24)));
                hi0 = vsubq_s16(hi0, vld1q_s16(r.add(32)));
                hi1 = vsubq_s16(hi1, vld1q_s16(r.add(40)));
                hi2 = vsubq_s16(hi2, vld1q_s16(r.add(48)));
                hi3 = vsubq_s16(hi3, vld1q_s16(r.add(56)));
            }

            let mut ai = 0usize;
            while ai + 1 < n_add {
                let a0 = (*ap_base.add(ai)).add(off);
                let a1 = (*ap_base.add(ai + 1)).add(off);
                if $do_pf {
                    prefetch_line(a0.add(512));
                    prefetch_line(a1.add(512));
                }
                lo0 = vaddq_s16(lo0, vaddq_s16(vld1q_s16(a0), vld1q_s16(a1)));
                lo1 = vaddq_s16(lo1, vaddq_s16(vld1q_s16(a0.add(8)), vld1q_s16(a1.add(8))));
                lo2 = vaddq_s16(lo2, vaddq_s16(vld1q_s16(a0.add(16)), vld1q_s16(a1.add(16))));
                lo3 = vaddq_s16(lo3, vaddq_s16(vld1q_s16(a0.add(24)), vld1q_s16(a1.add(24))));
                hi0 = vaddq_s16(hi0, vaddq_s16(vld1q_s16(a0.add(32)), vld1q_s16(a1.add(32))));
                hi1 = vaddq_s16(hi1, vaddq_s16(vld1q_s16(a0.add(40)), vld1q_s16(a1.add(40))));
                hi2 = vaddq_s16(hi2, vaddq_s16(vld1q_s16(a0.add(48)), vld1q_s16(a1.add(48))));
                hi3 = vaddq_s16(hi3, vaddq_s16(vld1q_s16(a0.add(56)), vld1q_s16(a1.add(56))));
                ai += 2;
            }
            if ai < n_add {
                let a = (*ap_base.add(ai)).add(off);
                if $do_pf {
                    prefetch_line(a.add(512));
                }
                lo0 = vaddq_s16(lo0, vld1q_s16(a));
                lo1 = vaddq_s16(lo1, vld1q_s16(a.add(8)));
                lo2 = vaddq_s16(lo2, vld1q_s16(a.add(16)));
                lo3 = vaddq_s16(lo3, vld1q_s16(a.add(24)));
                hi0 = vaddq_s16(hi0, vld1q_s16(a.add(32)));
                hi1 = vaddq_s16(hi1, vld1q_s16(a.add(40)));
                hi2 = vaddq_s16(hi2, vld1q_s16(a.add(48)));
                hi3 = vaddq_s16(hi3, vld1q_s16(a.add(56)));
            }

            if WRITE_FE {
                let f = fe_dst.add(off);
                vst1q_s16(f, lo0);
                vst1q_s16(f.add(8), lo1);
                vst1q_s16(f.add(16), lo2);
                vst1q_s16(f.add(24), lo3);
                vst1q_s16(f.add(32), hi0);
                vst1q_s16(f.add(40), hi1);
                vst1q_s16(f.add(48), hi2);
                vst1q_s16(f.add(56), hi3);
            }
            let d = dst.add(off);
            vst1q_s16(d, lo0);
            vst1q_s16(d.add(8), lo1);
            vst1q_s16(d.add(16), lo2);
            vst1q_s16(d.add(24), lo3);
            vst1q_s16(d.add(32), hi0);
            vst1q_s16(d.add(40), hi1);
            vst1q_s16(d.add(48), hi2);
            vst1q_s16(d.add(56), hi3);

            let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(lo0), vqmovun_s16(hi0))));
            let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(lo1), vqmovun_s16(hi1))));
            let xv0 = vreinterpretq_s8_u8(vcombine_u8(p0, p1));
            vst1q_s8(x_ptr, xv0);

            let p2 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(lo2), vqmovun_s16(hi2))));
            let p3 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(vqmovun_s16(lo3), vqmovun_s16(hi3))));
            let xv1 = vreinterpretq_s8_u8(vcombine_u8(p2, p3));
            vst1q_s8(x_ptr.add(16), xv1);

            let mask = neon_mask8(xv0, xv1);
            m_acc |= mask << ((t_abs & 7) * 8);
            if (t_abs & 7) == 7 {
                *mask_u64.add(t_abs >> 3) = m_acc;
                m_acc = 0;
            }
            x_ptr = x_ptr.add(32);
            off += 64;
            t_abs += 1;
        }};
    }

    while off < pf_end {
        tile_body!(true);
    }
    while t_abs < end_t {
        tile_body!(false);
    }
    if (end_t & 7) != 0 {
        *mask_u64.add(end_t >> 3) = m_acc;
    }
}

/// Pairwise activate 128B-tiled `[hl]` i16 accumulator (`[lo_32, hi_32, ...]`) into `[hl/2]` i8.
#[inline(always)]
fn pairwise_quantize_tiled(acc: &[i16], out: &mut [i8], half: usize) {
    let mut t = 0usize;
    while t < half {
        let off = t * 2;
        for j in 0..32 {
            let a = acc[off + j].clamp(0, 255) as u32;
            let b = acc[off + 32 + j].clamp(0, 255) as u32;
            out[t + j] = ((((a * b) >> 1) + 128) >> 8) as i8;
        }
        t += 32;
    }
}

/// Pairwise activate `[hl]` i16 accumulator into `[hl/2]` i8 values in `0..=127`:
/// `((clamp(a, 0, 255) * clamp(b, 0, 255)) >> 9) as i8`.
#[inline(always)]
fn pairwise_quantize(acc: &[i16], out: &mut [i8], half: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        let a_ptr = acc.as_ptr();
        let b_ptr = acc.as_ptr().add(half);
        let o_ptr = out.as_mut_ptr() as *mut u8;
        while i < half {
            let p0 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
                vqmovun_s16(vld1q_s16(a_ptr.add(i))),
                vqmovun_s16(vld1q_s16(b_ptr.add(i))),
            )));
            let p1 = vrshrn_n_u16::<8>(vshrq_n_u16::<1>(vmull_u8(
                vqmovun_s16(vld1q_s16(a_ptr.add(i + 8))),
                vqmovun_s16(vld1q_s16(b_ptr.add(i + 8))),
            )));
            vst1q_u8(o_ptr.add(i), vcombine_u8(p0, p1));
            i += 16;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..half {
        let a = acc[i].clamp(0, 255) as u32;
        let b = acc[i + half].clamp(0, 255) as u32;
        out[i] = ((((a * b) >> 1) + 128) >> 8) as i8;
    }
}

/// SCReLU-activate `[hl]` i16 accumulator into `[hl]` i8 values in `0..=127`:
/// `((clamp(a, 0, 255)^2) >> 9) as i8`.
#[inline(always)]
fn screlu_quantize(acc: &[i16], out: &mut [i8], hl: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let zero = vdupq_n_s16(0);
        let vmax = vdupq_n_s16(255);
        let mut i = 0usize;
        let a_ptr = acc.as_ptr();
        let o_ptr = out.as_mut_ptr() as *mut u8;
        while i < hl {
            let a0 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(a_ptr.add(i)), zero), vmax));
            let p0 = vshrn_n_u16::<8>(vshrq_n_u16::<1>(vmulq_u16(a0, a0)));
            let a1 = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(vld1q_s16(a_ptr.add(i + 8)), zero), vmax));
            let p1 = vshrn_n_u16::<8>(vshrq_n_u16::<1>(vmulq_u16(a1, a1)));
            vst1q_u8(o_ptr.add(i), vcombine_u8(p0, p1));
            i += 16;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..hl {
        let a = acc[i].clamp(0, 255) as u32;
        out[i] = ((a * a) >> 9) as i8;
    }
}

/// Single `i8` dot product `x . w` of length `len` (multiple of 32) using NEON `sdot`.
#[inline(always)]
fn dot1_i8(x: &[i8], w: &[i8], len: usize) -> i32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    unsafe {
        use std::arch::aarch64::*;
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let mut i = 0usize;
        while i < len {
            s0 = vdotq_s32(s0, vld1q_s8(xp.add(i)), vld1q_s8(wp.add(i)));
            s1 = vdotq_s32(s1, vld1q_s8(xp.add(i + 16)), vld1q_s8(wp.add(i + 16)));
            i += 32;
        }
        return vaddvq_s32(vaddq_s32(s0, s1));
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    {
        let mut s = 0i32;
        for i in 0..len {
            s += (x[i] as i32) * (w[i] as i32);
        }
        s
    }
}

/// Compute 4 simultaneous `i8` dot products `(x . w0, x . w1, x . w2, x . w3)`
/// of length `hl` (multiple of 32) using ARMv8.2 NEON `sdot` (16 MACs/inst).
#[inline(always)]
fn dot4_i8(x: &[i8], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], hl: usize) -> [i32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    unsafe {
        use std::arch::aarch64::*;
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let mut i = 0usize;
        while i < hl {
            let xv0 = vld1q_s8(xp.add(i));
            s0 = vdotq_s32(s0, xv0, vld1q_s8(p0.add(i)));
            s1 = vdotq_s32(s1, xv0, vld1q_s8(p1.add(i)));
            s2 = vdotq_s32(s2, xv0, vld1q_s8(p2.add(i)));
            s3 = vdotq_s32(s3, xv0, vld1q_s8(p3.add(i)));

            let xv1 = vld1q_s8(xp.add(i + 16));
            s0 = vdotq_s32(s0, xv1, vld1q_s8(p0.add(i + 16)));
            s1 = vdotq_s32(s1, xv1, vld1q_s8(p1.add(i + 16)));
            s2 = vdotq_s32(s2, xv1, vld1q_s8(p2.add(i + 16)));
            s3 = vdotq_s32(s3, xv1, vld1q_s8(p3.add(i + 16)));
            i += 32;
        }
        return [vaddvq_s32(s0), vaddvq_s32(s1), vaddvq_s32(s2), vaddvq_s32(s3)];
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
    {
        let mut r = [0i32; 4];
        for i in 0..hl {
            let xv = x[i] as i32;
            r[0] += xv * w0[i] as i32;
            r[1] += xv * w1[i] as i32;
            r[2] += xv * w2[i] as i32;
            r[3] += xv * w3[i] as i32;
        }
        r
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub enum V5Kind {
    Pairwise,
    ResidualScrelu,
    BulletDeepPsqt,
}

pub struct V5Net {
    pub hl: usize,
    pub l1: usize,
    pub l2: usize,
    pub input_buckets: usize,
    bucket_table: &'static [usize; 64],
    pub kind: V5Kind,
    /// When true (v6-1024 / v7), L1's second half uses symmetric `min(x^2, 1.0)` instead of `screlu(x)`
    /// so negative L1 pre-activations keep live gradients during training.
    pub sym_l1_sq: bool,
    /// When true (v7), L2 outputs dual `crelu(r2) || min(r2^2, 1.0)` (64 features -> L3),
    /// eliminating L2 neuron death while doubling L3 expressivity at negligible cost.
    pub dual_l2: bool,
    /// When true (v7), L1 raw pre-activations add a learned linear skip `dot(r1, fc1_skip[bkt])`
    /// directly to the final output (generalizing Stockfish's `fc0[15]` skip across all 16 lanes).
    pub has_l1_skip: bool,
    l0w: Vec<i16>,      // [input_size * hl]
    l0b: [i16; MAX_V5_HL],
    psqt_w: Vec<i32>,   // [input_size * OUTPUT_BUCKETS] fixed-point (PSQT_Q = 65536) for BulletDeepPsqt
    lin_w_q: Vec<i8>,   // [OUTPUT_BUCKETS * 2 * hl] (only for ResidualScrelu)
    lin_scale: [f32; OUTPUT_BUCKETS],
    fc1_w_q: Vec<i8>,   // [OUTPUT_BUCKETS * l1 * feat_dim] quantized i8
    #[allow(dead_code)]
    fc1_w_col: Vec<i8>, // [OUTPUT_BUCKETS * (hl / 4) * 16 * 4] 4-byte column-packed for BulletDeepPsqt sparse SDOT
    fc1_scale: Vec<f32>,// [OUTPUT_BUCKETS * l1] dequant scale
    fc1_b: Vec<f32>,    // [OUTPUT_BUCKETS * l1]
    fc1_skip: Vec<f32>, // [OUTPUT_BUCKETS * l1] linear skip weights (v7)
    fc2_w_t: Vec<f32>,  // [OUTPUT_BUCKETS * l2 * fc2_in]
    #[allow(dead_code)]
    fc2_w_q_col: Vec<i8>, // [OUTPUT_BUCKETS * 8 * 32 * 4] 4-byte column-packed i8 for BulletDeepPsqt SDOT L2
    #[allow(dead_code)]
    fc2_scale: Vec<f32>,  // [OUTPUT_BUCKETS * 32] per-output dequant scale for SDOT L2
    fc2_b: Vec<f32>,    // [OUTPUT_BUCKETS * l2]
    fc3_w: Vec<f32>,    // [OUTPUT_BUCKETS * (l2 or 2*l2)]
    fc3_b: [f32; OUTPUT_BUCKETS],
}

impl V5Net {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let read_i16s = |n: usize, off: &mut usize| -> Result<Vec<i16>, String> {
            let need = n * 2;
            if *off + need > bytes.len() {
                return Err("v5: truncated i16 section".into());
            }
            let out: Vec<i16> = bytes[*off..*off + need]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            *off += need;
            Ok(out)
        };
        let read_f32s = |n: usize, off: &mut usize| -> Result<Vec<f32>, String> {
            let need = n * 4;
            if *off + need > bytes.len() {
                return Err("v5: truncated f32 section".into());
            }
            let out: Vec<f32> = bytes[*off..*off + need]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            *off += need;
            Ok(out)
        };
        const X_REAL_PER_UNIT: f32 = 512.0 / (255.0 * 255.0);

        // Auto-detect Bullet `vesper-v5-768` / `vesper-v6-1024` Deep+PSQT by byte size,
        // or self-describing `VESPER7\0` Deep+PSQT (16hm / dual-L2 / L1-skip).
        let deep_psqt_spec = if bytes.len() >= 32 && &bytes[0..8] == MAGIC_V7 {
            let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
            let hl = u32_at(8);
            let l1 = u32_at(12);
            let l2 = u32_at(16);
            let ib = u32_at(20);
            let ob = u32_at(24);
            let flags = u32_at(28);
            if hl == 0 || hl > MAX_V5_HL || hl % 64 != 0 {
                return Err(format!("v7: unsupported hl={hl} (max {MAX_V5_HL}, multiple of 64)"));
            }
            if l1 != 16 || l2 != 32 || ob != OUTPUT_BUCKETS || (ib != 10 && ib != 16) {
                return Err(format!("v7: unsupported shape (l1={l1}, l2={l2}, ib={ib}, ob={ob})"));
            }
            Some((32usize, hl, ib, (flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0))
        } else if bytes.len() == BULLET_V5_PSQT_BYTES
            || bytes.len() == ((BULLET_V5_PSQT_BYTES + 63) & !63)
        {
            Some((0usize, 768usize, 10usize, false, false, false))
        } else if bytes.len() == BULLET_V6_1024_PSQT_BYTES
            || bytes.len() == ((BULLET_V6_1024_PSQT_BYTES + 63) & !63)
        {
            Some((0usize, 1024usize, 10usize, true, false, false))
        } else {
            None
        };
        if let Some((start_off, hl, input_buckets, sym_l1_sq, dual_l2, has_l1_skip)) = deep_psqt_spec {
            let l1 = 16usize;
            let l2 = 32usize;
            let ob = OUTPUT_BUCKETS;
            let inp_size = 768 * input_buckets;
            let bucket_table = if input_buckets == 16 { &BUCKET_TABLE_16 } else { &BUCKET_TABLE };
            let mut off = start_off;
            let l0w_raw = read_i16s(inp_size * hl, &mut off)?;
            let l0b_v = read_i16s(hl, &mut off)?;
            // Interleave each L0 row and bias into 128-byte (64-i16) `[lo_32, hi_32]` tiles
            // so pairwise activation fetches both halves in a single Apple M6 cache line!
            let half = hl / 2;
            let mut l0w = vec![0i16; inp_size * hl];
            for r in 0..inp_size {
                let src = &l0w_raw[r * hl..(r + 1) * hl];
                let dst = &mut l0w[r * hl..(r + 1) * hl];
                let mut t = 0usize;
                while t < half {
                    dst[t * 2..t * 2 + 32].copy_from_slice(&src[t..t + 32]);
                    dst[t * 2 + 32..t * 2 + 64].copy_from_slice(&src[half + t..half + t + 32]);
                    t += 32;
                }
            }
            let mut l0b = [0i16; MAX_V5_HL];
            {
                let mut t = 0usize;
                while t < half {
                    l0b[t * 2..t * 2 + 32].copy_from_slice(&l0b_v[t..t + 32]);
                    l0b[t * 2 + 32..t * 2 + 64].copy_from_slice(&l0b_v[half + t..half + t + 32]);
                    t += 32;
                }
            }
            let psqt_raw = read_f32s(inp_size * ob, &mut off)?;
            let psqt_w: Vec<i32> = psqt_raw.into_iter().map(|v| (v * PSQT_Q).round() as i32).collect();
            // Row-major l1w [ob * l1][hl], l2w [ob * l2][2 * l1], l3w [ob][l2 or 2*l2].
            let l1w_raw = read_f32s(ob * l1 * hl, &mut off)?;
            let fc1_b = read_f32s(ob * l1, &mut off)?;
            let fc1_skip = if has_l1_skip {
                read_f32s(ob * l1, &mut off)?
            } else {
                Vec::new()
            };
            let fc2_w_t = read_f32s(ob * l2 * (2 * l1), &mut off)?;
            let fc2_b = read_f32s(ob * l2, &mut off)?;
            let fc3_in = if dual_l2 { 2 * l2 } else { l2 };
            let fc3_w = read_f32s(ob * fc3_in, &mut off)?;
            let fc3_b_v = read_f32s(ob, &mut off)?;
            let fc3_b: [f32; OUTPUT_BUCKETS] = fc3_b_v.try_into().unwrap();

            let mut fc1_w_q = vec![0i8; ob * l1 * hl];
            let mut fc1_scale = vec![0.0f32; ob * l1];
            for r in 0..(ob * l1) {
                let row = &l1w_raw[r * hl..(r + 1) * hl];
                let mut max_abs = 1e-6f32;
                for &v in row {
                    max_abs = max_abs.max(v.abs());
                }
                let inv = 127.0 / max_abs;
                fc1_scale[r] = (max_abs / 127.0) * X_REAL_PER_UNIT;
                let dst = &mut fc1_w_q[r * hl..(r + 1) * hl];
                for i in 0..hl {
                    dst[i] = (row[i] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
            // Pack fc1_w_q into 64-byte cache-line blocks [bkt][c in 0..hl/4][j in 0..16][k in 0..4]
            // for Stockfish-style sparse 4-byte SDOT L1.
            let chunks = hl / 4;
            let mut fc1_w_col = vec![0i8; ob * chunks * l1 * 4];
            for b in 0..ob {
                for c in 0..chunks {
                    let dst_base = (b * chunks + c) * l1 * 4;
                    for j in 0..l1 {
                        let src_base = (b * l1 + j) * hl + c * 4;
                        fc1_w_col[dst_base + j * 4] = fc1_w_q[src_base];
                        fc1_w_col[dst_base + j * 4 + 1] = fc1_w_q[src_base + 1];
                        fc1_w_col[dst_base + j * 4 + 2] = fc1_w_q[src_base + 2];
                        fc1_w_col[dst_base + j * 4 + 3] = fc1_w_q[src_base + 3];
                    }
                }
            }
            // Quantize fc2_w_t [ob][l2=32][fc2_in=32] to i8 per output neuron and pack into
            // two 16-output halves of 4-byte input-group blocks:
            //   [bkt][half in 0..2][g in 0..8][k in 0..16][t in 0..4] (1 KB/bucket)
            let fc2_in = 2 * l1;
            let mut fc2_w_q_col = vec![0i8; ob * 2 * 8 * 16 * 4];
            let mut fc2_scale = vec![0.0f32; ob * l2];
            for b in 0..ob {
                for k in 0..l2 {
                    let row = &fc2_w_t[(b * l2 + k) * fc2_in..(b * l2 + k + 1) * fc2_in];
                    let mut max_abs = 1e-6f32;
                    for &v in row {
                        max_abs = max_abs.max(v.abs());
                    }
                    let inv = 127.0 / max_abs;
                    fc2_scale[b * l2 + k] = (max_abs / 127.0) / 127.0;
                    let half_k = k / 16;
                    let k_in = k % 16;
                    for g in 0..8 {
                        let dst = (((b * 2 + half_k) * 8 + g) * 16 + k_in) * 4;
                        for t in 0..4 {
                            fc2_w_q_col[dst + t] =
                                (row[g * 4 + t] * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
            return Ok(Self {
                hl,
                l1,
                l2,
                input_buckets,
                bucket_table,
                kind: V5Kind::BulletDeepPsqt,
                sym_l1_sq,
                dual_l2,
                has_l1_skip,
                l0w,
                l0b,
                psqt_w,
                lin_w_q: Vec::new(),
                lin_scale: [0.0; OUTPUT_BUCKETS],
                fc1_w_q,
                fc1_w_col,
                fc1_scale,
                fc1_b,
                fc1_skip,
                fc2_w_t,
                fc2_w_q_col,
                fc2_scale,
                fc2_b,
                fc3_w,
                fc3_b,
            });
        }

        if bytes.len() < 24 {
            return Err("v5: file too short".into());
        }
        let kind = if &bytes[0..8] == MAGIC_RES {
            V5Kind::ResidualScrelu
        } else if &bytes[0..8] == MAGIC {
            V5Kind::Pairwise
        } else {
            return Err("v5: invalid magic header".into());
        };
        let is_residual = kind == V5Kind::ResidualScrelu;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let hl = u32_at(8);
        let l1 = u32_at(12);
        let l2 = u32_at(16);
        let ob = u32_at(20);
        if hl == 0 || hl > MAX_V5_HL || hl % 32 != 0 {
            return Err(format!("v5: unsupported hl={hl} (max {MAX_V5_HL}, multiple of 32)"));
        }
        if l1 == 0 || l1 > MAX_L1 || l1 % 4 != 0 || l2 == 0 || l2 > MAX_L2 || ob != OUTPUT_BUCKETS {
            return Err(format!("v5: unsupported head ({l1}, {l2}, buckets={ob})"));
        }

        let mut off = 24usize;
        let l0w = read_i16s(INPUT_SIZE * hl, &mut off)?;
        let l0b_v = read_i16s(hl, &mut off)?;
        let mut l0b = [0i16; MAX_V5_HL];
        l0b[..hl].copy_from_slice(&l0b_v);

        let feat_dim = if is_residual { 2 * hl } else { hl };

        let mut lin_w_q = Vec::new();
        let mut lin_scale = [0.0f32; OUTPUT_BUCKETS];
        if is_residual {
            let lin_raw = read_f32s(ob * feat_dim, &mut off)?;
            lin_w_q = vec![0i8; ob * feat_dim];
            for b in 0..ob {
                let mut max_abs = 1e-6f32;
                for i in 0..feat_dim {
                    max_abs = max_abs.max(lin_raw[b * feat_dim + i].abs());
                }
                let inv = 127.0 / max_abs;
                lin_scale[b] = (max_abs / 127.0) * X_REAL_PER_UNIT;
                for i in 0..feat_dim {
                    lin_w_q[b * feat_dim + i] = (lin_raw[b * feat_dim + i] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }

        let fc1_w_raw = read_f32s(ob * feat_dim * l1, &mut off)?;
        let fc1_b = read_f32s(ob * l1, &mut off)?;
        let fc2_w_raw = read_f32s(ob * l1 * l2, &mut off)?;
        let fc2_b = read_f32s(ob * l2, &mut off)?;
        let fc3_w = read_f32s(ob * l2, &mut off)?;
        let fc3_b_v = read_f32s(ob, &mut off)?;
        let fc3_b: [f32; OUTPUT_BUCKETS] = fc3_b_v.try_into().unwrap();

        let mut fc1_w_q = vec![0i8; ob * l1 * feat_dim];
        let mut fc1_scale = vec![0.0f32; ob * l1];
        for b in 0..ob {
            for j in 0..l1 {
                let mut max_abs = 1e-6f32;
                for i in 0..feat_dim {
                    max_abs = max_abs.max(fc1_w_raw[(b * feat_dim + i) * l1 + j].abs());
                }
                let inv = 127.0 / max_abs;
                fc1_scale[b * l1 + j] = (max_abs / 127.0) * X_REAL_PER_UNIT;
                let dst_off = (b * l1 + j) * feat_dim;
                for i in 0..feat_dim {
                    let w = fc1_w_raw[(b * feat_dim + i) * l1 + j];
                    fc1_w_q[dst_off + i] = (w * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        // Transpose fc2_w [ob][l1][l2] -> [ob][l2][l1].
        let mut fc2_w_t = vec![0.0f32; ob * l2 * l1];
        for b in 0..ob {
            for i in 0..l1 {
                for j in 0..l2 {
                    fc2_w_t[(b * l2 + j) * l1 + i] = fc2_w_raw[(b * l1 + i) * l2 + j];
                }
            }
        }

        Ok(Self {
            hl,
            l1,
            l2,
            input_buckets: INPUT_BUCKETS,
            bucket_table: &BUCKET_TABLE,
            kind,
            sym_l1_sq: false,
            dual_l2: false,
            has_l1_skip: false,
            l0w,
            l0b,
            psqt_w: Vec::new(),
            lin_w_q,
            lin_scale,
            fc1_w_q,
            fc1_w_col: Vec::new(),
            fc1_scale,
            fc1_b,
            fc1_skip: Vec::new(),
            fc2_w_t,
            fc2_w_q_col: Vec::new(),
            fc2_scale: Vec::new(),
            fc2_b,
            fc3_w,
            fc3_b,
        })
    }

    #[inline]
    fn refresh_persp(
        &self,
        pos: &Position,
        persp: usize,
        gen: u64,
        stride: usize,
        finny_acc: &mut [Tile128],
        finny_meta: &mut [V5FinnyMeta],
    ) -> usize {
        let hl = self.hl;
        let ksq = pos.king_sq[persp];
        let ok = (ksq as usize) ^ (persp * 56);
        let mirror = ((ok & 7) > 3) as usize;
        let flip = if mirror != 0 { 7usize } else { 0usize };
        let bucket = self.bucket_table[ok];
        let p_xor = (persp * 56) ^ flip;
        let base_bucket = bucket * 768;
        let slot = (persp * 2 + mirror) * self.input_buckets + bucket;
        let fe = &mut finny_meta[slot];
        let acc_slice = unsafe {
            std::slice::from_raw_parts_mut((finny_acc.as_mut_ptr() as *mut i16).add(slot * stride), hl)
        };
        if fe.generation != gen {
            acc_slice.copy_from_slice(&self.l0b[..hl]);
            fe.psqt = [0; OUTPUT_BUCKETS];
            fe.bb = [0; 12];
            fe.generation = gen;
        }
        let has_psqt = self.kind == V5Kind::BulletDeepPsqt;
        let mut rems = [0usize; 32];
        let mut adds = [0usize; 32];
        let mut n_rem = 0usize;
        let mut n_add = 0usize;
        for pc in 0..12u8 {
            let old = fe.bb[pc as usize];
            let cur = pos.bb[pc as usize];
            if old == cur {
                continue;
            }
            let them = (piece_color(pc).idx() != persp) as usize;
            let pc_base = base_bucket + them * 384 + piece_type(pc) * 64;
            let mut rem = old & !cur;
            while rem != 0 {
                let s = pop_lsb(&mut rem) as usize;
                let feat = pc_base + (s ^ p_xor);
                rems[n_rem] = feat;
                n_rem += 1;
                if has_psqt {
                    let pw = &self.psqt_w[feat * OUTPUT_BUCKETS..];
                    for b in 0..OUTPUT_BUCKETS {
                        fe.psqt[b] = fe.psqt[b].wrapping_sub(pw[b]);
                    }
                }
            }
            let mut add = cur & !old;
            while add != 0 {
                let s = pop_lsb(&mut add) as usize;
                let feat = pc_base + (s ^ p_xor);
                adds[n_add] = feat;
                n_add += 1;
                if has_psqt {
                    let pw = &self.psqt_w[feat * OUTPUT_BUCKETS..];
                    for b in 0..OUTPUT_BUCKETS {
                        fe.psqt[b] = fe.psqt[b].wrapping_add(pw[b]);
                    }
                }
            }
            fe.bb[pc as usize] = cur;
        }
        let mut ri = 0usize;
        let mut ai = 0usize;
        while ri + 1 < n_rem && ai + 1 < n_add {
            acc_sub2_add2_inplace(
                acc_slice,
                &self.l0w[rems[ri] * hl..],
                &self.l0w[rems[ri + 1] * hl..],
                &self.l0w[adds[ai] * hl..],
                &self.l0w[adds[ai + 1] * hl..],
                hl,
            );
            ri += 2;
            ai += 2;
        }
        while ri < n_rem && ai < n_add {
            acc_sub_add_inplace(acc_slice, &self.l0w[rems[ri] * hl..], &self.l0w[adds[ai] * hl..], hl);
            ri += 1;
            ai += 1;
        }
        while ai + 3 < n_add {
            acc_add4_inplace(
                acc_slice,
                &self.l0w[adds[ai] * hl..],
                &self.l0w[adds[ai + 1] * hl..],
                &self.l0w[adds[ai + 2] * hl..],
                &self.l0w[adds[ai + 3] * hl..],
                hl,
            );
            ai += 4;
        }
        while ri < n_rem {
            acc_sub_inplace(acc_slice, &self.l0w[rems[ri] * hl..], hl);
            ri += 1;
        }
        while ai < n_add {
            acc_add_inplace(acc_slice, &self.l0w[adds[ai] * hl..], hl);
            ai += 1;
        }
        slot
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    #[inline]
    unsafe fn neon_refresh_copy_pairwise_nnz(
        &self,
        bb: &[Bitboard; 12],
        ksq: u8,
        persp: usize,
        gen: u64,
        finny_acc: *mut i16,
        finny_meta: &mut [V5FinnyMeta],
        dst_acc: *mut i16,
        dst_psqt: *mut [i32; OUTPUT_BUCKETS],
        base_chunk: usize,
        x_bytes: *mut i8,
        mask_u64: *mut u64,
    ) {
        use std::arch::aarch64::*;
        let hl = self.hl;
        let half = hl / 2;
        let ok = (ksq as usize) ^ (persp * 56);
        let mirror = ((ok & 7) > 3) as usize;
        let flip = if mirror != 0 { 7usize } else { 0usize };
        let bucket = self.bucket_table[ok];
        let p_xor = (persp * 56) ^ flip;
        let base_bucket = bucket * 768;
        let slot = (persp * 2 + mirror) * self.input_buckets + bucket;
        let fe = finny_meta.get_unchecked_mut(slot);
        let fe_acc = finny_acc.add(slot * hl);
        let cold = fe.generation != gen;
        if !cold {
            prefetch_l0_tiled(fe_acc);
        }
        let (mut pq0, mut pq1) = if cold {
            fe.bb = [0; 12];
            fe.generation = gen;
            (vdupq_n_s32(0), vdupq_n_s32(0))
        } else {
            (vld1q_s32(fe.psqt.as_ptr()), vld1q_s32(fe.psqt.as_ptr().add(4)))
        };

        let l0_base = self.l0w.as_ptr();
        let psqt_base = self.psqt_w.as_ptr();
        let mut rem_ptrs = [std::ptr::null::<i16>(); 32];
        let mut add_ptrs = [std::ptr::null::<i16>(); 32];
        let mut n_rem = 0usize;
        let mut n_add = 0usize;
        let mut pf = 0usize;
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
                let feat = pc_base + (s ^ p_xor);
                let rp = l0_base.add(feat * hl);
                if pf < 8 {
                    prefetch_l0_tiled(rp);
                    pf += 1;
                }
                *rem_ptrs.get_unchecked_mut(n_rem) = rp;
                n_rem += 1;
                let pw = psqt_base.add(feat * OUTPUT_BUCKETS);
                pq0 = vsubq_s32(pq0, vld1q_s32(pw));
                pq1 = vsubq_s32(pq1, vld1q_s32(pw.add(4)));
            }
            let mut add = cur & !old;
            while add != 0 {
                let s = pop_lsb(&mut add) as usize;
                let feat = pc_base + (s ^ p_xor);
                let ap = l0_base.add(feat * hl);
                if pf < 8 {
                    prefetch_l0_tiled(ap);
                    pf += 1;
                }
                *add_ptrs.get_unchecked_mut(n_add) = ap;
                n_add += 1;
                let pw = psqt_base.add(feat * OUTPUT_BUCKETS);
                pq0 = vaddq_s32(pq0, vld1q_s32(pw));
                pq1 = vaddq_s32(pq1, vld1q_s32(pw.add(4)));
            }
            fe.bb[pc as usize] = cur;
        }
        vst1q_s32(fe.psqt.as_mut_ptr(), pq0);
        vst1q_s32(fe.psqt.as_mut_ptr().add(4), pq1);
        vst1q_s32(dst_psqt as *mut i32, pq0);
        vst1q_s32((dst_psqt as *mut i32).add(4), pq1);

        if !cold && n_rem == 0 && n_add == 0 {
            neon_copy_pairwise_nnz(
                dst_acc,
                fe_acc,
                half,
                base_chunk,
                x_bytes,
                mask_u64,
            );
            return;
        }
        let src_acc = if cold { self.l0b.as_ptr() } else { fe_acc };
        neon_tiled_apply_pairwise_nnz::<true, false>(
            dst_acc,
            fe_acc,
            src_acc,
            &rem_ptrs[..n_rem],
            &add_ptrs[..n_add],
            half,
            base_chunk,
            x_bytes,
            mask_u64,
        );
    }

    #[inline]
    fn feature(&self, pc: u8, sq: u8, ksq: u8, persp: usize) -> usize {
        let ok = (ksq as usize) ^ (persp * 56);
        let flip = if (ok & 7) > 3 { 7 } else { 0 };
        let bucket = self.bucket_table[ok];
        let them = (piece_color(pc).idx() != persp) as usize;
        let pt = piece_type(pc);
        let osq = (sq as usize) ^ (persp * 56) ^ flip;
        bucket * 768 + them * 384 + pt * 64 + osq
    }

    #[inline]
    pub fn evaluate_with_finny(&self, pos: &mut Position, finny: &mut V5Finny) -> i32 {
        let hl = self.hl;
        let gen = GENERATION.load(Ordering::Relaxed);
        let cfg_key = (gen << 24) | ((self.input_buckets as u64) << 16) | (hl as u64);
        if finny.cfg_key != cfg_key {
            finny.configure(self.input_buckets, hl, cfg_key);
        }
        let tok = finny.token;
        let stride = finny.stride;
        let ply_stride = finny.ply_i16_stride;
        let ply = pos.history.len();
        if pos.nnue_dirty.len() <= ply || finny.stack_cap <= ply {
            grow_v5_stacks(pos, finny, ply);
        }
        let stm = pos.stm.idx();
        let pieces = pos.occ[2].count_ones() as usize;
        let bkt = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);
        let has_psqt = self.kind == V5Kind::BulletDeepPsqt;
        let stack_base = finny.stack_acc.as_mut_ptr() as *mut i16;

        let dirty_ptr = pos.nnue_dirty.as_mut_ptr();
        let d_cur = unsafe { *dirty_ptr.add(ply) };
        if d_cur.v5_valid == tok {
            unsafe {
                let cur_p = stack_base.add(ply * ply_stride);
                let cur_psqt = ply_psqt_ptr(cur_p, stride);
                let pd = if has_psqt {
                    ((*cur_psqt.add(stm))[bkt].wrapping_sub((*cur_psqt.add(stm ^ 1))[bkt]) as f32) * INV_PSQT_Q
                } else {
                    0.0
                };
                #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                if has_psqt {
                    let half = hl / 2;
                    let x_u32 = finny.scratch.x_u32.as_mut_ptr();
                    let x_bytes = x_u32 as *mut i8;
                    let mask_u64 = finny.scratch.masks.as_mut_ptr();
                    let nnz_ptr = finny.scratch.nnz.as_mut_ptr();
                    neon_pairwise_nnz_slice(cur_p.add(stm * hl), half, 0, x_bytes, mask_u64);
                    neon_pairwise_nnz_slice(cur_p.add((stm ^ 1) * hl), half, half / 4, x_bytes, mask_u64);
                    return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, pd, bkt);
                }
                let us = std::slice::from_raw_parts(cur_p.add(stm * stride), hl);
                let th = std::slice::from_raw_parts(cur_p.add((stm ^ 1) * stride), hl);
                return self.evaluate_pair(us, th, pd, pieces);
            }
        }

        // Fast 1-ply incremental path (including walking back over null moves).
        let mut src_ply = ply;
        let mut anc_valid = false;
        while src_ply > 0 {
            let dp = unsafe { *dirty_ptr.add(src_ply - 1) };
            if dp.v5_valid == tok {
                anc_valid = true;
                break;
            }
            if dp.n == 0 && !dp.king_moved[0] && !dp.king_moved[1] {
                src_ply -= 1;
            } else {
                break;
            }
        }
        if anc_valid {
            let anc_idx = src_ply - 1;
            let d = d_cur;
            if d.n == 0 && !d.king_moved[0] && !d.king_moved[1] {
                unsafe {
                    let prev_p = stack_base.add(anc_idx * ply_stride);
                    let prev_psqt = ply_psqt_ptr(prev_p, stride);
                    let pd = if has_psqt {
                        ((*prev_psqt.add(stm))[bkt].wrapping_sub((*prev_psqt.add(stm ^ 1))[bkt]) as f32) * INV_PSQT_Q
                    } else {
                        0.0
                    };
                    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                    if has_psqt {
                        let half = hl / 2;
                        let x_u32 = finny.scratch.x_u32.as_mut_ptr();
                        let x_bytes = x_u32 as *mut i8;
                        let mask_u64 = finny.scratch.masks.as_mut_ptr();
                        let nnz_ptr = finny.scratch.nnz.as_mut_ptr();
                        neon_pairwise_nnz_slice(prev_p.add(stm * hl), half, 0, x_bytes, mask_u64);
                        neon_pairwise_nnz_slice(prev_p.add((stm ^ 1) * hl), half, half / 4, x_bytes, mask_u64);
                        return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, pd, bkt);
                    }
                    let us = std::slice::from_raw_parts(prev_p.add(stm * stride), hl);
                    let th = std::slice::from_raw_parts(prev_p.add((stm ^ 1) * stride), hl);
                    return self.evaluate_pair(us, th, pd, pieces);
                }
            }
            let is_quiet = d.n == 2 && !d.changes[0].2 && d.changes[1].2;
            let is_cap = d.n == 3 && !d.changes[0].2 && !d.changes[1].2 && d.changes[2].2;
            if is_quiet || is_cap {
                let king_sq = pos.king_sq;
                let src_base = unsafe { stack_base.add(anc_idx * ply_stride) };
                let dst_base = unsafe { stack_base.add(ply * ply_stride) };
                let anc_ksq = unsafe { *ply_king_ptr(src_base, stride) };
                let can_inc = |p: usize| -> bool {
                    if !d.king_moved[p] {
                        return true;
                    }
                    let ok_old = (anc_ksq[p] as usize) ^ (p * 56);
                    let ok_new = (king_sq[p] as usize) ^ (p * 56);
                    self.bucket_table[ok_old] == self.bucket_table[ok_new]
                        && ((ok_old & 7) > 3) == ((ok_new & 7) > 3)
                };
                let reuse = [can_inc(0), can_inc(1)];
                if reuse[0] || reuse[1] {
                    // Precompute bucket/mirror/feature indices once per perspective (saves 4 table lookups).
                    let mut f_idx = [[0usize; 3]; 2];
                    let (c0, c1, c2) = (d.changes[0], d.changes[1], d.changes[2]);
                    for persp in 0..2 {
                        if reuse[persp] {
                            let ok = (king_sq[persp] as usize) ^ (persp * 56);
                            let flip = if (ok & 7) > 3 { 7usize } else { 0usize };
                            let p_xor = (persp * 56) ^ flip;
                            let base_bucket = self.bucket_table[ok] * 768;
                            let t0 = (piece_color(c0.0).idx() != persp) as usize;
                            let t1 = (piece_color(c1.0).idx() != persp) as usize;
                            f_idx[persp][0] = base_bucket + t0 * 384 + piece_type(c0.0) * 64 + ((c0.1 as usize) ^ p_xor);
                            f_idx[persp][1] = base_bucket + t1 * 384 + piece_type(c1.0) * 64 + ((c1.1 as usize) ^ p_xor);
                            if !is_quiet {
                                let t2 = (piece_color(c2.0).idx() != persp) as usize;
                                f_idx[persp][2] = base_bucket + t2 * 384 + piece_type(c2.0) * 64 + ((c2.1 as usize) ^ p_xor);
                            }
                        }
                    }
                    let ntm = stm ^ 1;
                    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                    let half = hl / 2;
                    let base_ptr = self.l0w.as_ptr();
                    let n_rows = if is_quiet { 2 } else { 3 };
                    if has_psqt {
                        unsafe {
                            if reuse[stm] {
                                for r in 0..n_rows {
                                    prefetch_l0_tiled(base_ptr.add(f_idx[stm][r] * hl));
                                }
                            }
                            if reuse[ntm] {
                                for r in 0..n_rows {
                                    prefetch_l0_tiled(base_ptr.add(f_idx[ntm][r] * hl));
                                }
                            }
                        }
                    }

                    // Fused single-pass NEON path: update dst_acc (or refresh Finny directly)
                    // AND compute pairwise+NNZ in registers without ever re-reading dst_acc!
                    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                    if has_psqt {
                        let bb_ref = &pos.bb;
                        let finny_acc_ptr = finny.finny_acc.as_mut_ptr() as *mut i16;
                        let finny_meta = &mut finny.finny_meta;
                        let x_u32 = finny.scratch.x_u32.as_mut_ptr();
                        let x_bytes = x_u32 as *mut i8;
                        let mask_u64 = finny.scratch.masks.as_mut_ptr();
                        let nnz_ptr = finny.scratch.nnz.as_mut_ptr();

                        unsafe {
                            let src_psqt = ply_psqt_ptr(src_base, hl);
                            let dst_psqt = ply_psqt_ptr(dst_base, hl);
                            let l0_base = self.l0w.as_ptr();
                            for (ord, persp) in [stm, ntm].into_iter().enumerate() {
                                let base_chunk = ord * (half / 4);
                                let dst_p = dst_base.add(persp * hl);
                                let dpq = dst_psqt.add(persp);
                                if reuse[persp] {
                                    let src_p = src_base.add(persp * hl);
                                    let spq = src_psqt.add(persp);
                                    let f0 = f_idx[persp][0];
                                    let f1 = f_idx[persp][1];
                                    if is_quiet {
                                        neon_copy_sub_add_pairwise_nnz(
                                            dst_p,
                                            src_p,
                                            l0_base.add(f0 * hl),
                                            l0_base.add(f1 * hl),
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                        psqt_copy_sub_add(
                                            &mut *dpq,
                                            &*spq,
                                            &self.psqt_w[f0 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f1 * OUTPUT_BUCKETS..],
                                        );
                                    } else {
                                        let f2 = f_idx[persp][2];
                                        neon_copy_sub2_add_pairwise_nnz(
                                            dst_p,
                                            src_p,
                                            l0_base.add(f0 * hl),
                                            l0_base.add(f1 * hl),
                                            l0_base.add(f2 * hl),
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                        psqt_copy_sub2_add(
                                            &mut *dpq,
                                            &*spq,
                                            &self.psqt_w[f0 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f1 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f2 * OUTPUT_BUCKETS..],
                                        );
                                    }
                                } else {
                                    self.neon_refresh_copy_pairwise_nnz(
                                        bb_ref,
                                        king_sq[persp],
                                        persp,
                                        gen,
                                        finny_acc_ptr,
                                        finny_meta,
                                        dst_p,
                                        dpq,
                                        base_chunk,
                                        x_bytes,
                                        mask_u64,
                                    );
                                }
                            }
                            *ply_king_ptr(dst_base, hl) = king_sq;
                            pos.nnue_dirty[ply].v5_valid = tok;
                            let pd = ((*dst_psqt.add(stm))[bkt].wrapping_sub((*dst_psqt.add(ntm))[bkt]) as f32) * INV_PSQT_Q;
                            return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, pd, bkt);
                        }
                    }

                    // Refresh any perspective whose king crossed bucket/mirror via Finny first.
                    let mut refreshed_slot = [usize::MAX; 2];
                    for persp in 0..2 {
                        if !reuse[persp] {
                            refreshed_slot[persp] = self.refresh_persp(
                                pos,
                                persp,
                                gen,
                                stride,
                                &mut finny.finny_acc,
                                &mut finny.finny_meta,
                            );
                        }
                    }
                    unsafe {
                        let src_psqt = ply_psqt_ptr(src_base, stride);
                        let dst_psqt = ply_psqt_ptr(dst_base, stride);
                        let finny_acc_ptr = finny.finny_acc.as_ptr() as *const i16;
                        for persp in 0..2 {
                            let dst_slice = std::slice::from_raw_parts_mut(dst_base.add(persp * stride), hl);
                            if reuse[persp] {
                                let src_slice = std::slice::from_raw_parts(src_base.add(persp * stride), hl);
                                let f0 = f_idx[persp][0];
                                let f1 = f_idx[persp][1];
                                if is_quiet {
                                    acc_copy_sub_add(
                                        dst_slice,
                                        src_slice,
                                        &self.l0w[f0 * hl..],
                                        &self.l0w[f1 * hl..],
                                        hl,
                                    );
                                    if has_psqt {
                                        psqt_copy_sub_add(
                                            &mut *dst_psqt.add(persp),
                                            &*src_psqt.add(persp),
                                            &self.psqt_w[f0 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f1 * OUTPUT_BUCKETS..],
                                        );
                                    }
                                } else {
                                    let f2 = f_idx[persp][2];
                                    acc_copy_sub2_add(
                                        dst_slice,
                                        src_slice,
                                        &self.l0w[f0 * hl..],
                                        &self.l0w[f1 * hl..],
                                        &self.l0w[f2 * hl..],
                                        hl,
                                    );
                                    if has_psqt {
                                        psqt_copy_sub2_add(
                                            &mut *dst_psqt.add(persp),
                                            &*src_psqt.add(persp),
                                            &self.psqt_w[f0 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f1 * OUTPUT_BUCKETS..],
                                            &self.psqt_w[f2 * OUTPUT_BUCKETS..],
                                        );
                                    }
                                }
                            } else {
                                let slot = refreshed_slot[persp];
                                let fe_slice = std::slice::from_raw_parts(finny_acc_ptr.add(slot * stride), hl);
                                dst_slice.copy_from_slice(fe_slice);
                                if has_psqt {
                                    *dst_psqt.add(persp) = finny.finny_meta[slot].psqt;
                                }
                            }
                        }
                        *ply_king_ptr(dst_base, stride) = king_sq;
                        pos.nnue_dirty[ply].v5_valid = tok;
                        let pd = if has_psqt {
                            ((*dst_psqt.add(stm))[bkt].wrapping_sub((*dst_psqt.add(stm ^ 1))[bkt]) as f32) * INV_PSQT_Q
                        } else {
                            0.0
                        };
                        let us = std::slice::from_raw_parts(dst_base.add(stm * stride), hl);
                        let th = std::slice::from_raw_parts(dst_base.add((stm ^ 1) * stride), hl);
                        return self.evaluate_pair(us, th, pd, pieces);
                    }
                }
            }
        }

        // Multi-ply incremental walkback (up to 6 plies back, e.g. across in-check
        // nodes, qsearch TT-eval gaps, or castling d.n==4) with opposite-feature
        // cancellation so recaptures and double-moves skip cancelled L0 weight loads.
        if ply > 0 {
            let min_anc = ply.saturating_sub(6);
            let mut found_anc: Option<usize> = None;
            let mut total_ops = 0usize;
            let mut k = ply;
            while k > min_anc {
                total_ops += pos.nnue_dirty[k].n as usize;
                if total_ops > 12 {
                    break;
                }
                if pos.nnue_dirty[k - 1].v5_valid == tok {
                    found_anc = Some(k - 1);
                    break;
                }
                k -= 1;
            }
            if let Some(anc_idx) = found_anc {
                let king_sq = pos.king_sq;
                let src_base = unsafe { stack_base.add(anc_idx * ply_stride) };
                let dst_base = unsafe { stack_base.add(ply * ply_stride) };
                let anc_ksq = unsafe { *ply_king_ptr(src_base, stride) };
                let can_inc_multi = |p: usize| -> bool {
                    let moved = ((anc_idx + 1)..=ply).any(|m| pos.nnue_dirty[m].king_moved[p]);
                    if !moved {
                        return true;
                    }
                    let ok_old = (anc_ksq[p] as usize) ^ (p * 56);
                    let ok_new = (king_sq[p] as usize) ^ (p * 56);
                    self.bucket_table[ok_old] == self.bucket_table[ok_new]
                        && ((ok_old & 7) > 3) == ((ok_new & 7) > 3)
                };
                let reuse = [can_inc_multi(0), can_inc_multi(1)];
                if reuse[0] || reuse[1] {
                    // Cancel opposite `(pc, sq, add)` and `(pc, sq, rem)` ops once across both
                    // perspectives (bit-exact in modular i16/i32 arithmetic).
                    let mut raw_rem = [(0u8, 0u8); 12];
                    let mut raw_add = [(0u8, 0u8); 12];
                    let mut raw_nr = 0usize;
                    let mut raw_na = 0usize;
                    for m in (anc_idx + 1)..=ply {
                        let dm = pos.nnue_dirty[m];
                        for j in 0..dm.n as usize {
                            let (pc, sq, is_add) = dm.changes[j];
                            if is_add {
                                let mut cancelled = false;
                                for r in 0..raw_nr {
                                    if raw_rem[r] == (pc, sq) {
                                        raw_nr -= 1;
                                        raw_rem[r] = raw_rem[raw_nr];
                                        cancelled = true;
                                        break;
                                    }
                                }
                                if !cancelled {
                                    raw_add[raw_na] = (pc, sq);
                                    raw_na += 1;
                                }
                            } else {
                                let mut cancelled = false;
                                for a in 0..raw_na {
                                    if raw_add[a] == (pc, sq) {
                                        raw_na -= 1;
                                        raw_add[a] = raw_add[raw_na];
                                        cancelled = true;
                                        break;
                                    }
                                }
                                if !cancelled {
                                    raw_rem[raw_nr] = (pc, sq);
                                    raw_nr += 1;
                                }
                            }
                        }
                    }

                    // Fused single-pass NEON path for multi-ply walkback: avoids all intermediate
                    // accumulator passes AND eliminates the subsequent `evaluate_pair` re-read!
                    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                    if has_psqt {
                        use std::arch::aarch64::*;
                        let half = hl / 2;
                        let ntm = stm ^ 1;
                        let bb_ref = &pos.bb;
                        let finny_acc_ptr = finny.finny_acc.as_mut_ptr() as *mut i16;
                        let finny_meta = &mut finny.finny_meta;
                        let x_u32 = finny.scratch.x_u32.as_mut_ptr();
                        let x_bytes = x_u32 as *mut i8;
                        let mask_u64 = finny.scratch.masks.as_mut_ptr();
                        let nnz_ptr = finny.scratch.nnz.as_mut_ptr();

                        unsafe {
                            let src_psqt = ply_psqt_ptr(src_base, hl);
                            let dst_psqt = ply_psqt_ptr(dst_base, hl);
                            let l0_base = self.l0w.as_ptr();
                            let psqt_base = self.psqt_w.as_ptr();
                            for (ord, persp) in [stm, ntm].into_iter().enumerate() {
                                let base_chunk = ord * (half / 4);
                                let dst_p = dst_base.add(persp * hl);
                                let dpq = dst_psqt.add(persp);
                                if reuse[persp] {
                                    let src_p = src_base.add(persp * hl);
                                    let spq = src_psqt.add(persp);
                                    let mut rem_ptrs = [std::ptr::null::<i16>(); 12];
                                    let mut add_ptrs = [std::ptr::null::<i16>(); 12];
                                    let ksq = king_sq[persp];
                                    let ok = (ksq as usize) ^ (persp * 56);
                                    let flip = if (ok & 7) > 3 { 7usize } else { 0usize };
                                    let p_xor = (persp * 56) ^ flip;
                                    let base_bucket = self.bucket_table[ok] * 768;
                                    let mut pq0 = vld1q_s32(spq as *const i32);
                                    let mut pq1 = vld1q_s32((spq as *const i32).add(4));
                                    for r in 0..raw_nr {
                                        let (pc, sq) = raw_rem[r];
                                        let them = (piece_color(pc).idx() != persp) as usize;
                                        let feat = base_bucket + them * 384 + piece_type(pc) * 64 + ((sq as usize) ^ p_xor);
                                        *rem_ptrs.get_unchecked_mut(r) = l0_base.add(feat * hl);
                                        let pw = psqt_base.add(feat * OUTPUT_BUCKETS);
                                        pq0 = vsubq_s32(pq0, vld1q_s32(pw));
                                        pq1 = vsubq_s32(pq1, vld1q_s32(pw.add(4)));
                                    }
                                    for a in 0..raw_na {
                                        let (pc, sq) = raw_add[a];
                                        let them = (piece_color(pc).idx() != persp) as usize;
                                        let feat = base_bucket + them * 384 + piece_type(pc) * 64 + ((sq as usize) ^ p_xor);
                                        *add_ptrs.get_unchecked_mut(a) = l0_base.add(feat * hl);
                                        let pw = psqt_base.add(feat * OUTPUT_BUCKETS);
                                        pq0 = vaddq_s32(pq0, vld1q_s32(pw));
                                        pq1 = vaddq_s32(pq1, vld1q_s32(pw.add(4)));
                                    }
                                    vst1q_s32(dpq as *mut i32, pq0);
                                    vst1q_s32((dpq as *mut i32).add(4), pq1);
                                    if raw_nr == 0 && raw_na == 0 {
                                        neon_copy_pairwise_nnz(
                                            dst_p,
                                            src_p,
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                    } else if raw_nr == 1 && raw_na == 1 {
                                        prefetch_l0_tiled(rem_ptrs[0]);
                                        prefetch_l0_tiled(add_ptrs[0]);
                                        neon_copy_sub_add_pairwise_nnz(
                                            dst_p,
                                            src_p,
                                            rem_ptrs[0],
                                            add_ptrs[0],
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                    } else if raw_nr == 2 && raw_na == 1 {
                                        prefetch_l0_tiled(rem_ptrs[0]);
                                        prefetch_l0_tiled(rem_ptrs[1]);
                                        prefetch_l0_tiled(add_ptrs[0]);
                                        neon_copy_sub2_add_pairwise_nnz(
                                            dst_p,
                                            src_p,
                                            rem_ptrs[0],
                                            rem_ptrs[1],
                                            add_ptrs[0],
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                    } else {
                                        neon_tiled_apply_pairwise_nnz::<false, true>(
                                            dst_p,
                                            std::ptr::null_mut(),
                                            src_p,
                                            &rem_ptrs[..raw_nr],
                                            &add_ptrs[..raw_na],
                                            half,
                                            base_chunk,
                                            x_bytes,
                                            mask_u64,
                                        );
                                    }
                                } else {
                                    self.neon_refresh_copy_pairwise_nnz(
                                        bb_ref,
                                        king_sq[persp],
                                        persp,
                                        gen,
                                        finny_acc_ptr,
                                        finny_meta,
                                        dst_p,
                                        dpq,
                                        base_chunk,
                                        x_bytes,
                                        mask_u64,
                                    );
                                }
                            }
                            *ply_king_ptr(dst_base, hl) = king_sq;
                            pos.nnue_dirty[ply].v5_valid = tok;
                            let pd = ((*dst_psqt.add(stm))[bkt].wrapping_sub((*dst_psqt.add(ntm))[bkt]) as f32) * INV_PSQT_Q;
                            return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, pd, bkt);
                        }
                    }

                    let mut refreshed_slot = [usize::MAX; 2];
                    for persp in 0..2 {
                        if !reuse[persp] {
                            refreshed_slot[persp] = self.refresh_persp(
                                pos,
                                persp,
                                gen,
                                stride,
                                &mut finny.finny_acc,
                                &mut finny.finny_meta,
                            );
                        }
                    }
                    unsafe {
                        let src_psqt = ply_psqt_ptr(src_base, stride);
                        let dst_psqt = ply_psqt_ptr(dst_base, stride);
                        let finny_acc_ptr = finny.finny_acc.as_ptr() as *const i16;
                        for persp in 0..2 {
                            let dst_slice = std::slice::from_raw_parts_mut(dst_base.add(persp * stride), hl);
                            if reuse[persp] {
                                let src_slice = std::slice::from_raw_parts(src_base.add(persp * stride), hl);
                                let mut rems = [0usize; 12];
                                let mut adds = [0usize; 12];
                                let nr = raw_nr;
                                let na = raw_na;
                                let ksq = king_sq[persp];
                                for r in 0..nr {
                                    let (pc, sq) = raw_rem[r];
                                    rems[r] = self.feature(pc, sq, ksq, persp);
                                }
                                for a in 0..na {
                                    let (pc, sq) = raw_add[a];
                                    adds[a] = self.feature(pc, sq, ksq, persp);
                                }
                                let mut ri = 0usize;
                                let mut ai = 0usize;
                                if nr >= 2 && na >= 1 {
                                    acc_copy_sub2_add(
                                        dst_slice,
                                        src_slice,
                                        &self.l0w[rems[0] * hl..],
                                        &self.l0w[rems[1] * hl..],
                                        &self.l0w[adds[0] * hl..],
                                        hl,
                                    );
                                    ri = 2;
                                    ai = 1;
                                } else if nr >= 1 && na >= 1 {
                                    acc_copy_sub_add(
                                        dst_slice,
                                        src_slice,
                                        &self.l0w[rems[0] * hl..],
                                        &self.l0w[adds[0] * hl..],
                                        hl,
                                    );
                                    ri = 1;
                                    ai = 1;
                                } else {
                                    dst_slice.copy_from_slice(src_slice);
                                }
                                while ri + 1 < nr && ai + 1 < na {
                                    acc_sub2_add2_inplace(
                                        dst_slice,
                                        &self.l0w[rems[ri] * hl..],
                                        &self.l0w[rems[ri + 1] * hl..],
                                        &self.l0w[adds[ai] * hl..],
                                        &self.l0w[adds[ai + 1] * hl..],
                                        hl,
                                    );
                                    ri += 2;
                                    ai += 2;
                                }
                                while ri < nr && ai < na {
                                    acc_sub_add_inplace(
                                        dst_slice,
                                        &self.l0w[rems[ri] * hl..],
                                        &self.l0w[adds[ai] * hl..],
                                        hl,
                                    );
                                    ri += 1;
                                    ai += 1;
                                }
                                while ri < nr {
                                    acc_sub_inplace(dst_slice, &self.l0w[rems[ri] * hl..], hl);
                                    ri += 1;
                                }
                                while ai < na {
                                    acc_add_inplace(dst_slice, &self.l0w[adds[ai] * hl..], hl);
                                    ai += 1;
                                }
                                if has_psqt {
                                    let mut pq = *src_psqt.add(persp);
                                    for r in 0..nr {
                                        let pw = &self.psqt_w[rems[r] * OUTPUT_BUCKETS..];
                                        for b in 0..OUTPUT_BUCKETS {
                                            pq[b] = pq[b].wrapping_sub(pw[b]);
                                        }
                                    }
                                    for a in 0..na {
                                        let pw = &self.psqt_w[adds[a] * OUTPUT_BUCKETS..];
                                        for b in 0..OUTPUT_BUCKETS {
                                            pq[b] = pq[b].wrapping_add(pw[b]);
                                        }
                                    }
                                    *dst_psqt.add(persp) = pq;
                                }
                            } else {
                                let slot = refreshed_slot[persp];
                                let fe_slice = std::slice::from_raw_parts(finny_acc_ptr.add(slot * stride), hl);
                                dst_slice.copy_from_slice(fe_slice);
                                if has_psqt {
                                    *dst_psqt.add(persp) = finny.finny_meta[slot].psqt;
                                }
                            }
                        }
                        *ply_king_ptr(dst_base, stride) = king_sq;
                        pos.nnue_dirty[ply].v5_valid = tok;
                        let pd = if has_psqt {
                            ((*dst_psqt.add(stm))[bkt].wrapping_sub((*dst_psqt.add(stm ^ 1))[bkt]) as f32) * INV_PSQT_Q
                        } else {
                            0.0
                        };
                        let us = std::slice::from_raw_parts(dst_base.add(stm * stride), hl);
                        let th = std::slice::from_raw_parts(dst_base.add((stm ^ 1) * stride), hl);
                        return self.evaluate_pair(us, th, pd, pieces);
                    }
                }
            }
        }

        // Fallback: refresh from V5Finny and cache in finny.stack[ply].
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        if has_psqt {
            let half = hl / 2;
            let ntm = stm ^ 1;
            let king_sq = pos.king_sq;
            let bb_ref = &pos.bb;
            let finny_acc_ptr = finny.finny_acc.as_mut_ptr() as *mut i16;
            let finny_meta = &mut finny.finny_meta;
            let x_u32 = finny.scratch.x_u32.as_mut_ptr();
            let x_bytes = x_u32 as *mut i8;
            let mask_u64 = finny.scratch.masks.as_mut_ptr();
            let nnz_ptr = finny.scratch.nnz.as_mut_ptr();
            unsafe {
                let cur_p = stack_base.add(ply * ply_stride);
                let cur_psqt = ply_psqt_ptr(cur_p, hl);
                self.neon_refresh_copy_pairwise_nnz(
                    bb_ref,
                    king_sq[stm],
                    stm,
                    gen,
                    finny_acc_ptr,
                    finny_meta,
                    cur_p.add(stm * hl),
                    cur_psqt.add(stm),
                    0,
                    x_bytes,
                    mask_u64,
                );
                self.neon_refresh_copy_pairwise_nnz(
                    bb_ref,
                    king_sq[ntm],
                    ntm,
                    gen,
                    finny_acc_ptr,
                    finny_meta,
                    cur_p.add(ntm * hl),
                    cur_psqt.add(ntm),
                    half / 4,
                    x_bytes,
                    mask_u64,
                );
                *ply_king_ptr(cur_p, hl) = king_sq;
                pos.nnue_dirty[ply].v5_valid = tok;
                let pd = ((*cur_psqt.add(stm))[bkt].wrapping_sub((*cur_psqt.add(ntm))[bkt]) as f32) * INV_PSQT_Q;
                return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, pd, bkt);
            }
        }
        let slot_stm = self.refresh_persp(pos, stm, gen, stride, &mut finny.finny_acc, &mut finny.finny_meta);
        let slot_ntm = self.refresh_persp(pos, stm ^ 1, gen, stride, &mut finny.finny_acc, &mut finny.finny_meta);
        unsafe {
            let cur_p = stack_base.add(ply * ply_stride);
            let cur_psqt = ply_psqt_ptr(cur_p, stride);
            let finny_acc_ptr = finny.finny_acc.as_ptr() as *const i16;
            let us_dst = std::slice::from_raw_parts_mut(cur_p.add(stm * stride), hl);
            let th_dst = std::slice::from_raw_parts_mut(cur_p.add((stm ^ 1) * stride), hl);
            us_dst.copy_from_slice(std::slice::from_raw_parts(finny_acc_ptr.add(slot_stm * stride), hl));
            th_dst.copy_from_slice(std::slice::from_raw_parts(finny_acc_ptr.add(slot_ntm * stride), hl));
            if has_psqt {
                *cur_psqt.add(stm) = finny.finny_meta[slot_stm].psqt;
                *cur_psqt.add(stm ^ 1) = finny.finny_meta[slot_ntm].psqt;
            }
            *ply_king_ptr(cur_p, stride) = pos.king_sq;
            pos.nnue_dirty[ply].v5_valid = tok;
            let pd = if has_psqt {
                ((*cur_psqt.add(stm))[bkt].wrapping_sub((*cur_psqt.add(stm ^ 1))[bkt]) as f32) * INV_PSQT_Q
            } else {
                0.0
            };
            self.evaluate_pair(us_dst, th_dst, pd, pieces)
        }
    }

    /// Single shared NEON L1->L2->L3 kernel (not force-inlined into 4 callers, cutting
    /// `evaluate_with_finny` code size by ~50% for L1I locality).
    /// Dispatch to monomorphized NEON L1->L2->L3 kernel (zero runtime head-shape branches).
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    #[inline(always)]
    unsafe fn evaluate_from_nnz_neon(
        &self,
        x_u32: *const u32,
        masks: *const u64,
        nnz_ptr: *mut u16,
        psqt_diff: f32,
        bkt: usize,
    ) -> i32 {
        match (self.sym_l1_sq, self.dual_l2, self.has_l1_skip) {
            (true, false, false) => self.evaluate_from_nnz_spec::<true, false, false>(x_u32, masks, nnz_ptr, psqt_diff, bkt),
            (true, true, true) => self.evaluate_from_nnz_spec::<true, true, true>(x_u32, masks, nnz_ptr, psqt_diff, bkt),
            (false, false, false) => self.evaluate_from_nnz_spec::<false, false, false>(x_u32, masks, nnz_ptr, psqt_diff, bkt),
            _ => self.evaluate_from_nnz_spec::<true, true, false>(x_u32, masks, nnz_ptr, psqt_diff, bkt),
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    #[inline(never)]
    unsafe fn evaluate_from_nnz_spec<const SYM_L1_SQ: bool, const DUAL_L2: bool, const HAS_L1_SKIP: bool>(
        &self,
        x_u32: *const u32,
        masks: *const u64,
        nnz_ptr: *mut u16,
        psqt_diff: f32,
        bkt: usize,
    ) -> i32 {
        use std::arch::aarch64::*;
        let chunks = self.hl / 4;
        let n_words = (chunks + 63) / 64;
        let w1_base = self.fc1_w_col.as_ptr().add(bkt * chunks * 64);

        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let mut b0 = vdupq_n_s32(0);
        let mut b1 = vdupq_n_s32(0);
        let mut b2 = vdupq_n_s32(0);
        let mut b3 = vdupq_n_s32(0);

        let z64 = vdup_n_s32(0);
        // Branchlessly expand u64 bitmasks into flat u16 chunk indices via NNZ_TABLE + POPCNT8
        // (keeps L0 streaming loops free of NNZ_TABLE loads & loop-carried nnz_count stalls,
        // while avoiding per-bit branch mispredictions on sparse nets like v7-1536).
        let mut base_v = vdupq_n_u16(0);
        let step_v = vdupq_n_u16(8);
        let mut nnz_count = 0usize;
        for wi in 0..n_words {
            let mut m = *masks.add(wi);
            for _ in 0..8 {
                let b = (m & 0xFF) as usize;
                m >>= 8;
                let idx_v = vaddq_u16(vld1q_u16(NNZ_TABLE.get_unchecked(b).as_ptr()), base_v);
                vst1q_u16(nnz_ptr.add(nnz_count), idx_v);
                nnz_count += *POPCNT8.get_unchecked(b) as usize;
                base_v = vaddq_u16(base_v, step_v);
            }
        }
        let mut k = 0usize;
        while k + 1 < nnz_count {
            let c0 = *nnz_ptr.add(k) as usize;
            let c1 = *nnz_ptr.add(k + 1) as usize;
            let xv0 = vreinterpret_s8_s32(vld1_lane_s32::<0>(x_u32.add(c0) as *const i32, z64));
            let xv1 = vreinterpret_s8_s32(vld1_lane_s32::<0>(x_u32.add(c1) as *const i32, z64));
            let wp0 = w1_base.add(c0 * 64);
            let wp1 = w1_base.add(c1 * 64);
            a0 = vdotq_lane_s32::<0>(a0, vld1q_s8(wp0), xv0);
            a1 = vdotq_lane_s32::<0>(a1, vld1q_s8(wp0.add(16)), xv0);
            a2 = vdotq_lane_s32::<0>(a2, vld1q_s8(wp0.add(32)), xv0);
            a3 = vdotq_lane_s32::<0>(a3, vld1q_s8(wp0.add(48)), xv0);
            b0 = vdotq_lane_s32::<0>(b0, vld1q_s8(wp1), xv1);
            b1 = vdotq_lane_s32::<0>(b1, vld1q_s8(wp1.add(16)), xv1);
            b2 = vdotq_lane_s32::<0>(b2, vld1q_s8(wp1.add(32)), xv1);
            b3 = vdotq_lane_s32::<0>(b3, vld1q_s8(wp1.add(48)), xv1);
            k += 2;
        }
        if k < nnz_count {
            let c0 = *nnz_ptr.add(k) as usize;
            let xv0 = vreinterpret_s8_s32(vld1_lane_s32::<0>(x_u32.add(c0) as *const i32, z64));
            let wp0 = w1_base.add(c0 * 64);
            a0 = vdotq_lane_s32::<0>(a0, vld1q_s8(wp0), xv0);
            a1 = vdotq_lane_s32::<0>(a1, vld1q_s8(wp0.add(16)), xv0);
            a2 = vdotq_lane_s32::<0>(a2, vld1q_s8(wp0.add(32)), xv0);
            a3 = vdotq_lane_s32::<0>(a3, vld1q_s8(wp0.add(48)), xv0);
        }
        a0 = vaddq_s32(a0, b0);
        a1 = vaddq_s32(a1, b1);
        a2 = vaddq_s32(a2, b2);
        a3 = vaddq_s32(a3, b3);

        // Dequantize + add bias + CReLU [0, 1] + (symmetric or clamped) square in NEON
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let s1 = self.fc1_scale.as_ptr().add(bkt * 16);
        let b1 = self.fc1_b.as_ptr().add(bkt * 16);

        let raw_0 = vfmaq_f32(vld1q_f32(b1), vcvtq_f32_s32(a0), vld1q_f32(s1));
        let raw_1 = vfmaq_f32(vld1q_f32(b1.add(4)), vcvtq_f32_s32(a1), vld1q_f32(s1.add(4)));
        let raw_2 = vfmaq_f32(vld1q_f32(b1.add(8)), vcvtq_f32_s32(a2), vld1q_f32(s1.add(8)));
        let raw_3 = vfmaq_f32(vld1q_f32(b1.add(12)), vcvtq_f32_s32(a3), vld1q_f32(s1.add(12)));

        let l1_skip_val = if HAS_L1_SKIP {
            let sk = self.fc1_skip.as_ptr().add(bkt * 16);
            let s0 = vfmaq_f32(vmulq_f32(raw_0, vld1q_f32(sk)), raw_2, vld1q_f32(sk.add(8)));
            let s1 = vfmaq_f32(vmulq_f32(raw_1, vld1q_f32(sk.add(4))), raw_3, vld1q_f32(sk.add(12)));
            vaddvq_f32(vaddq_f32(s0, s1))
        } else {
            0.0
        };

        let h1_0 = vminq_f32(vmaxq_f32(raw_0, zero), one);
        let h1_1 = vminq_f32(vmaxq_f32(raw_1, zero), one);
        let h1_2 = vminq_f32(vmaxq_f32(raw_2, zero), one);
        let h1_3 = vminq_f32(vmaxq_f32(raw_3, zero), one);

        let (sq_0, sq_1, sq_2, sq_3) = if SYM_L1_SQ {
            (
                vminq_f32(vmulq_f32(raw_0, raw_0), one),
                vminq_f32(vmulq_f32(raw_1, raw_1), one),
                vminq_f32(vmulq_f32(raw_2, raw_2), one),
                vminq_f32(vmulq_f32(raw_3, raw_3), one),
            )
        } else {
            (
                vmulq_f32(h1_0, h1_0),
                vmulq_f32(h1_1, h1_1),
                vmulq_f32(h1_2, h1_2),
                vmulq_f32(h1_3, h1_3),
            )
        };

        // Layer 2: Stockfish-style i8 SDOT 32 -> 32 split into two 16-output halves
        // (4 accumulators at a time => zero register spills, zero callee-saved FP regs!).
        let q127 = vdupq_n_f32(127.0);
        let in_a = vcombine_s8(
            vmovn_s16(vcombine_s16(
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(h1_0, q127))),
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(h1_1, q127))),
            )),
            vmovn_s16(vcombine_s16(
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(h1_2, q127))),
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(h1_3, q127))),
            )),
        );
        let in_b = vcombine_s8(
            vmovn_s16(vcombine_s16(
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(sq_0, q127))),
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(sq_1, q127))),
            )),
            vmovn_s16(vcombine_s16(
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(sq_2, q127))),
                vmovn_s32(vcvtnq_s32_f32(vmulq_f32(sq_3, q127))),
            )),
        );

        let w2_base = self.fc2_w_q_col.as_ptr().add(bkt * 1024);
        let b2 = self.fc2_b.as_ptr().add(bkt * 32);
        let s2 = self.fc2_scale.as_ptr().add(bkt * 32);

        macro_rules! l2_l3_half {
            ($w2_ptr:expr, $off:expr) => {{
                let w2p = $w2_ptr;
                let mut i0 = vdupq_n_s32(0);
                let mut i1 = vdupq_n_s32(0);
                let mut i2 = vdupq_n_s32(0);
                let mut i3 = vdupq_n_s32(0);
                let mut j0 = vdupq_n_s32(0);
                let mut j1 = vdupq_n_s32(0);
                let mut j2 = vdupq_n_s32(0);
                let mut j3 = vdupq_n_s32(0);
                macro_rules! step_half {
                    ($lane:literal, $ga:expr, $gb:expr) => {{
                        let pa = w2p.add(($ga) * 64);
                        let pb = w2p.add(($gb) * 64);
                        i0 = vdotq_laneq_s32::<$lane>(i0, vld1q_s8(pa), in_a);
                        i1 = vdotq_laneq_s32::<$lane>(i1, vld1q_s8(pa.add(16)), in_a);
                        i2 = vdotq_laneq_s32::<$lane>(i2, vld1q_s8(pa.add(32)), in_a);
                        i3 = vdotq_laneq_s32::<$lane>(i3, vld1q_s8(pa.add(48)), in_a);
                        j0 = vdotq_laneq_s32::<$lane>(j0, vld1q_s8(pb), in_b);
                        j1 = vdotq_laneq_s32::<$lane>(j1, vld1q_s8(pb.add(16)), in_b);
                        j2 = vdotq_laneq_s32::<$lane>(j2, vld1q_s8(pb.add(32)), in_b);
                        j3 = vdotq_laneq_s32::<$lane>(j3, vld1q_s8(pb.add(48)), in_b);
                    }};
                }
                step_half!(0, 0, 4);
                step_half!(1, 1, 5);
                step_half!(2, 2, 6);
                step_half!(3, 3, 7);
                i0 = vaddq_s32(i0, j0);
                i1 = vaddq_s32(i1, j1);
                i2 = vaddq_s32(i2, j2);
                i3 = vaddq_s32(i3, j3);
                let r0 = vfmaq_f32(vld1q_f32(b2.add($off)), vcvtq_f32_s32(i0), vld1q_f32(s2.add($off)));
                let r1 = vfmaq_f32(vld1q_f32(b2.add($off + 4)), vcvtq_f32_s32(i1), vld1q_f32(s2.add($off + 4)));
                let r2 = vfmaq_f32(vld1q_f32(b2.add($off + 8)), vcvtq_f32_s32(i2), vld1q_f32(s2.add($off + 8)));
                let r3 = vfmaq_f32(vld1q_f32(b2.add($off + 12)), vcvtq_f32_s32(i3), vld1q_f32(s2.add($off + 12)));
                let o0 = vminq_f32(vmaxq_f32(r0, zero), one);
                let o1 = vminq_f32(vmaxq_f32(r1, zero), one);
                let o2 = vminq_f32(vmaxq_f32(r2, zero), one);
                let o3 = vminq_f32(vmaxq_f32(r3, zero), one);
                if DUAL_L2 {
                    let w3_c = self.fc3_w.as_ptr().add(bkt * 64 + $off);
                    let w3_s = w3_c.add(32);
                    let q0 = vminq_f32(vmulq_f32(r0, r0), one);
                    let q1 = vminq_f32(vmulq_f32(r1, r1), one);
                    let q2 = vminq_f32(vmulq_f32(r2, r2), one);
                    let q3 = vminq_f32(vmulq_f32(r3, r3), one);
                    let a = vfmaq_f32(vmulq_f32(o0, vld1q_f32(w3_c)), o2, vld1q_f32(w3_c.add(8)));
                    let b = vfmaq_f32(vmulq_f32(o1, vld1q_f32(w3_c.add(4))), o3, vld1q_f32(w3_c.add(12)));
                    let c = vfmaq_f32(vmulq_f32(q0, vld1q_f32(w3_s)), q2, vld1q_f32(w3_s.add(8)));
                    let d = vfmaq_f32(vmulq_f32(q1, vld1q_f32(w3_s.add(4))), q3, vld1q_f32(w3_s.add(12)));
                    vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d))
                } else {
                    let w3 = self.fc3_w.as_ptr().add(bkt * 32 + $off);
                    let a = vfmaq_f32(vmulq_f32(vmulq_f32(o0, o0), vld1q_f32(w3)), vmulq_f32(o2, o2), vld1q_f32(w3.add(8)));
                    let b = vfmaq_f32(vmulq_f32(vmulq_f32(o1, o1), vld1q_f32(w3.add(4))), vmulq_f32(o3, o3), vld1q_f32(w3.add(12)));
                    vaddq_f32(a, b)
                }
            }};
        }

        let acc0 = l2_l3_half!(w2_base, 0);
        let acc1 = l2_l3_half!(w2_base.add(512), 16);

        let out = self.fc3_b[bkt] + psqt_diff + l1_skip_val + vaddvq_f32(vaddq_f32(acc0, acc1));
        let scale = crate::screlu::SCRELU_SCALE.load(Ordering::Relaxed) as f32;
        (out * scale).round().clamp(-20_000.0, 20_000.0) as i32
    }

    #[inline(never)]
    fn evaluate_pair(&self, us: &[i16], th: &[i16], psqt_diff: f32, pieces: usize) -> i32 {
        let hl = self.hl;
        let bkt = (pieces.saturating_sub(2) / 4).min(OUTPUT_BUCKETS - 1);

        // Ultra-fast NEON Stockfish-style branchless NNZ_TABLE[256] sparse SDOT L1 + FMA L2/L3
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        if self.kind == V5Kind::BulletDeepPsqt {
            let half = hl / 2;
            unsafe {
                #[repr(C, align(64))]
                struct AlignedU32([u32; MAX_V5_HL / 4]);
                #[repr(C, align(64))]
                struct AlignedMasks([u64; MAX_V5_HL / 256]);
                #[repr(C, align(64))]
                struct AlignedNnz([u16; MAX_V5_HL / 4 + 8]);

                let mut x_buf = std::mem::MaybeUninit::<AlignedU32>::uninit();
                let mut mask_buf = std::mem::MaybeUninit::<AlignedMasks>::uninit();
                let mut nnz_buf = std::mem::MaybeUninit::<AlignedNnz>::uninit();
                let x_u32 = x_buf.as_mut_ptr() as *mut u32;
                let x_bytes = x_u32 as *mut i8;
                let mask_u64 = mask_buf.as_mut_ptr() as *mut u64;
                let nnz_ptr = nnz_buf.as_mut_ptr() as *mut u16;
                neon_pairwise_nnz_slice(us.as_ptr(), half, 0, x_bytes, mask_u64);
                neon_pairwise_nnz_slice(th.as_ptr(), half, half / 4, x_bytes, mask_u64);
                return self.evaluate_from_nnz_neon(x_u32, mask_u64, nnz_ptr, psqt_diff, bkt);
            }
        }

        // Ultra-fast x86_64 AVX2+FMA branchless NNZ_TABLE[256] sparse L1 + FMA L2/L3
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        if self.kind == V5Kind::BulletDeepPsqt {
            use std::arch::x86_64::*;
            unsafe {
                #[repr(C, align(64))]
                struct AlignedU32([u32; MAX_V5_HL / 4]);
                #[repr(C, align(64))]
                struct AlignedU16([u16; MAX_V5_HL / 4 + 8]);

                let mut x_buf = std::mem::MaybeUninit::<AlignedU32>::uninit();
                let mut nnz_buf = std::mem::MaybeUninit::<AlignedU16>::uninit();
                let x_u32 = x_buf.as_mut_ptr() as *mut u32;
                let x_bytes = x_u32 as *mut i8;
                let nnz_ptr = nnz_buf.as_mut_ptr() as *mut u16;
                let mut nnz_count = 0usize;
                let mut base = 0usize;

                let z16 = _mm256_setzero_si256();
                let max16 = _mm256_set1_epi16(255);
                let round16 = _mm256_set1_epi16(128);
                for persp_acc in [us.as_ptr(), th.as_ptr()] {
                    let mut off = 0usize;
                    while off < hl {
                        let lp = persp_acc.add(off);
                        let hp = lp.add(32);
                        let u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(lp as *const __m256i), z16), max16);
                        let v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(hp as *const __m256i), z16), max16);
                        let p0 = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_srli_epi16::<1>(_mm256_mullo_epi16(u0, v0)), round16));

                        let u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(lp.add(16) as *const __m256i), z16), max16);
                        let v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(hp.add(16) as *const __m256i), z16), max16);
                        let p1 = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_srli_epi16::<1>(_mm256_mullo_epi16(u1, v1)), round16));

                        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p1));
                        _mm256_storeu_si256(x_bytes.add(base * 4) as *mut __m256i, packed);

                        let nz = _mm256_cmpgt_epi32(packed, z16);
                        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(nz)) as usize;
                        let idx_v = _mm_add_epi16(_mm_loadu_si128(NNZ_TABLE.get_unchecked(mask).as_ptr() as *const __m128i), _mm_set1_epi16(base as i16));
                        _mm_storeu_si128(nnz_ptr.add(nnz_count) as *mut __m128i, idx_v);
                        nnz_count += mask.count_ones() as usize;

                        base += 8;
                        off += 64;
                    }
                }

                let chunks = hl / 4;
                let w1_base = self.fc1_w_col.as_ptr().add(bkt * chunks * 64);
                let ones16 = _mm256_set1_epi16(1);
                let mut acc_lo = _mm256_setzero_si256();
                let mut acc_hi = _mm256_setzero_si256();
                for k in 0..nnz_count {
                    let c = *nnz_ptr.add(k) as usize;
                    let xv = _mm256_set1_epi32(*x_u32.add(c) as i32);
                    let wp = w1_base.add(c * 64);
                    let p_lo = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp as *const __m256i));
                    let p_hi = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.add(32) as *const __m256i));
                    acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(p_lo, ones16));
                    acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(p_hi, ones16));
                }

                let zero = _mm256_setzero_ps();
                let one = _mm256_set1_ps(1.0);
                let s1 = self.fc1_scale.as_ptr().add(bkt * 16);
                let b1 = self.fc1_b.as_ptr().add(bkt * 16);
                let raw_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_lo), _mm256_loadu_ps(s1), _mm256_loadu_ps(b1));
                let raw_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc_hi), _mm256_loadu_ps(s1.add(8)), _mm256_loadu_ps(b1.add(8)));
                let l1_skip_val = if self.has_l1_skip {
                    let sk = self.fc1_skip.as_ptr().add(bkt * 16);
                    let sk_sum = _mm256_fmadd_ps(raw_lo, _mm256_loadu_ps(sk), _mm256_mul_ps(raw_hi, _mm256_loadu_ps(sk.add(8))));
                    let s4 = _mm_add_ps(_mm256_castps256_ps128(sk_sum), _mm256_extractf128_ps::<1>(sk_sum));
                    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                    _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2)))
                } else {
                    0.0
                };
                let h1_lo = _mm256_min_ps(_mm256_max_ps(raw_lo, zero), one);
                let h1_hi = _mm256_min_ps(_mm256_max_ps(raw_hi, zero), one);
                let (sq_lo, sq_hi) = if self.sym_l1_sq {
                    (_mm256_min_ps(_mm256_mul_ps(raw_lo, raw_lo), one), _mm256_min_ps(_mm256_mul_ps(raw_hi, raw_hi), one))
                } else {
                    (_mm256_mul_ps(h1_lo, h1_lo), _mm256_mul_ps(h1_hi, h1_hi))
                };

                let q127 = _mm256_set1_ps(127.0);
                let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_mul_ps(h1_lo, q127)),
                    _mm256_cvtps_epi32(_mm256_mul_ps(h1_hi, q127)),
                ));
                let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_mul_ps(sq_lo, q127)),
                    _mm256_cvtps_epi32(_mm256_mul_ps(sq_hi, q127)),
                ));
                let q_packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p01, p23));
                let mut q_u32 = [0u32; 8];
                _mm256_storeu_si256(q_u32.as_mut_ptr() as *mut __m256i, q_packed);

                let mut o0_i = _mm256_setzero_si256();
                let mut o1_i = _mm256_setzero_si256();
                let mut o2_i = _mm256_setzero_si256();
                let mut o3_i = _mm256_setzero_si256();
                let w2_base = self.fc2_w_q_col.as_ptr().add(bkt * 1024);
                for g in 0..8 {
                    let xv = _mm256_set1_epi32(q_u32[g] as i32);
                    let wp_lo = w2_base.add(g * 64);
                    let wp_hi = w2_base.add(512 + g * 64);
                    o0_i = _mm256_add_epi32(o0_i, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp_lo as *const __m256i)), ones16));
                    o1_i = _mm256_add_epi32(o1_i, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp_lo.add(32) as *const __m256i)), ones16));
                    o2_i = _mm256_add_epi32(o2_i, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp_hi as *const __m256i)), ones16));
                    o3_i = _mm256_add_epi32(o3_i, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp_hi.add(32) as *const __m256i)), ones16));
                }

                let b2 = self.fc2_b.as_ptr().add(bkt * 32);
                let s2 = self.fc2_scale.as_ptr().add(bkt * 32);
                let r0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o0_i), _mm256_loadu_ps(s2), _mm256_loadu_ps(b2));
                let r1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o1_i), _mm256_loadu_ps(s2.add(8)), _mm256_loadu_ps(b2.add(8)));
                let r2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o2_i), _mm256_loadu_ps(s2.add(16)), _mm256_loadu_ps(b2.add(16)));
                let r3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o3_i), _mm256_loadu_ps(s2.add(24)), _mm256_loadu_ps(b2.add(24)));

                let o0 = _mm256_min_ps(_mm256_max_ps(r0, zero), one);
                let o1 = _mm256_min_ps(_mm256_max_ps(r1, zero), one);
                let o2 = _mm256_min_ps(_mm256_max_ps(r2, zero), one);
                let o3 = _mm256_min_ps(_mm256_max_ps(r3, zero), one);
                let sum = if self.dual_l2 {
                    let w3c = self.fc3_w.as_ptr().add(bkt * 64);
                    let w3s = w3c.add(32);
                    let q0 = _mm256_min_ps(_mm256_mul_ps(r0, r0), one);
                    let q1 = _mm256_min_ps(_mm256_mul_ps(r1, r1), one);
                    let q2 = _mm256_min_ps(_mm256_mul_ps(r2, r2), one);
                    let q3 = _mm256_min_ps(_mm256_mul_ps(r3, r3), one);
                    let mut s = _mm256_mul_ps(o0, _mm256_loadu_ps(w3c));
                    s = _mm256_fmadd_ps(o1, _mm256_loadu_ps(w3c.add(8)), s);
                    s = _mm256_fmadd_ps(o2, _mm256_loadu_ps(w3c.add(16)), s);
                    s = _mm256_fmadd_ps(o3, _mm256_loadu_ps(w3c.add(24)), s);
                    s = _mm256_fmadd_ps(q0, _mm256_loadu_ps(w3s), s);
                    s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(w3s.add(8)), s);
                    s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(w3s.add(16)), s);
                    _mm256_fmadd_ps(q3, _mm256_loadu_ps(w3s.add(24)), s)
                } else {
                    let w3 = self.fc3_w.as_ptr().add(bkt * 32);
                    let mut s = _mm256_mul_ps(_mm256_mul_ps(o0, o0), _mm256_loadu_ps(w3));
                    s = _mm256_fmadd_ps(_mm256_mul_ps(o1, o1), _mm256_loadu_ps(w3.add(8)), s);
                    s = _mm256_fmadd_ps(_mm256_mul_ps(o2, o2), _mm256_loadu_ps(w3.add(16)), s);
                    _mm256_fmadd_ps(_mm256_mul_ps(o3, o3), _mm256_loadu_ps(w3.add(24)), s)
                };
                let hi128 = _mm256_extractf128_ps::<1>(sum);
                let lo128 = _mm256_castps256_ps128(sum);
                let s4 = _mm_add_ps(lo128, hi128);
                let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
                let out = self.fc3_b[bkt] + psqt_diff + l1_skip_val + _mm_cvtss_f32(s1);
                let scale = crate::screlu::SCRELU_SCALE.load(Ordering::Relaxed) as f32;
                return (out * scale).round().clamp(-20_000.0, 20_000.0) as i32;
            }
        }

        let l1 = self.l1;
        let l2 = self.l2;

        let mut x = [0i8; 2 * MAX_V5_HL];
        let feat_dim = if self.kind == V5Kind::ResidualScrelu {
            screlu_quantize(us, &mut x[..hl], hl);
            screlu_quantize(th, &mut x[hl..2 * hl], hl);
            2 * hl
        } else if self.kind == V5Kind::BulletDeepPsqt {
            let half = hl / 2;
            pairwise_quantize_tiled(us, &mut x[..half], half);
            pairwise_quantize_tiled(th, &mut x[half..hl], half);
            hl
        } else {
            let half = hl / 2;
            pairwise_quantize(us, &mut x[..half], half);
            pairwise_quantize(th, &mut x[half..hl], half);
            hl
        };

        let mut skip = match self.kind {
            V5Kind::ResidualScrelu => {
                let loff = bkt * feat_dim;
                let ldot = dot1_i8(&x[..feat_dim], &self.lin_w_q[loff..loff + feat_dim], feat_dim);
                (ldot as f32) * self.lin_scale[bkt]
            }
            V5Kind::BulletDeepPsqt => psqt_diff,
            V5Kind::Pairwise => 0.0f32,
        };

        // Layer 1: [feat_dim] i8 -> [l1] f32 via 4-way NEON SDOT
        let mut h1 = [0.0f32; 2 * MAX_L1];
        let fc2_in = if self.kind == V5Kind::BulletDeepPsqt { 2 * l1 } else { l1 };
        let b1_off = bkt * l1;
        let mut j = 0usize;
        while j < l1 {
            let o0 = (b1_off + j) * feat_dim;
            let o1 = (b1_off + j + 1) * feat_dim;
            let o2 = (b1_off + j + 2) * feat_dim;
            let o3 = (b1_off + j + 3) * feat_dim;
            let dots = dot4_i8(
                &x[..feat_dim],
                &self.fc1_w_q[o0..o0 + feat_dim],
                &self.fc1_w_q[o1..o1 + feat_dim],
                &self.fc1_w_q[o2..o2 + feat_dim],
                &self.fc1_w_q[o3..o3 + feat_dim],
                feat_dim,
            );
            for d in 0..4 {
                let idx = j + d;
                let acc = (dots[d] as f32) * self.fc1_scale[b1_off + idx] + self.fc1_b[b1_off + idx];
                let c = acc.clamp(0.0, 1.0);
                if self.kind == V5Kind::BulletDeepPsqt {
                    if self.has_l1_skip {
                        skip += acc * self.fc1_skip[b1_off + idx];
                    }
                    h1[idx] = c;
                    h1[l1 + idx] = if self.sym_l1_sq { (acc * acc).min(1.0) } else { c * c };
                } else {
                    if self.kind == V5Kind::Pairwise && idx == 0 {
                        skip = acc;
                    }
                    h1[idx] = c * c;
                }
            }
            j += 4;
        }

        // Layer 2: [fc2_in] -> [l2] + SCReLU (or dual crelu||sym_sq for v7)
        let mut h2 = [0.0f32; 2 * MAX_L2];
        let b2_off = bkt * l2;
        for k in 0..l2 {
            let w = &self.fc2_w_t[(b2_off + k) * fc2_in..(b2_off + k + 1) * fc2_in];
            let mut acc = self.fc2_b[b2_off + k];
            for jj in 0..fc2_in {
                acc += h1[jj] * w[jj];
            }
            let c = acc.clamp(0.0, 1.0);
            if self.dual_l2 {
                h2[k] = c;
                h2[l2 + k] = (acc * acc).min(1.0);
            } else {
                h2[k] = c * c;
            }
        }

        // Output layer: [l2 or 2*l2] -> 1 + skip
        let fc3_in = if self.dual_l2 { 2 * l2 } else { l2 };
        let w3 = &self.fc3_w[bkt * fc3_in..(bkt + 1) * fc3_in];
        let mut out = self.fc3_b[bkt] + skip;
        for k in 0..fc3_in {
            out += h2[k] * w3[k];
        }
        let scale = crate::screlu::SCRELU_SCALE.load(Ordering::Relaxed) as f32;
        (out * scale).round().clamp(-20_000.0, 20_000.0) as i32
    }

}

// ---------------------------------------------------------------- Global state

static NET: RwLock<Option<Arc<V5Net>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn is_v5_size(len: u64) -> bool {
    len == BULLET_V5_PSQT_BYTES as u64
        || len == ((BULLET_V5_PSQT_BYTES + 63) & !63) as u64
        || len == BULLET_V6_1024_PSQT_BYTES as u64
        || len == ((BULLET_V6_1024_PSQT_BYTES + 63) & !63) as u64
}

pub fn is_v5_file(bytes: &[u8]) -> bool {
    is_v5_size(bytes.len() as u64)
        || (bytes.len() >= 24
            && (&bytes[0..8] == MAGIC || &bytes[0..8] == MAGIC_RES || &bytes[0..8] == MAGIC_V7))
}

pub fn load_bytes(bytes: &[u8]) -> Result<(usize, usize, usize), String> {
    let net = V5Net::from_bytes(bytes)?;
    let info = (net.hl, net.l1, net.l2);
    *NET.write().unwrap() = Some(Arc::new(net));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(info)
}

pub fn load(path: &str) -> Result<(usize, usize, usize), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("v5: read {path}: {e}"))?;
    load_bytes(&bytes)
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

pub fn snapshot() -> Option<Arc<V5Net>> {
    if !is_enabled() {
        return None;
    }
    NET.read().unwrap().as_ref().map(Arc::clone)
}

pub fn try_evaluate(pos: &mut Position) -> Option<i32> {
    if !is_enabled() {
        return None;
    }
    let guard = NET.read().unwrap();
    let net = guard.as_ref()?;
    let mut tmp = V5Finny::new();
    Some(net.evaluate_with_finny(pos, &mut tmp))
}
