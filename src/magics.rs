//! Compact offset-indexed magic bitboards (and hardware BMI2 PEXT on x86-64).
//!
//! Each square reserves only `2^popcount(mask)` entries instead of a fixed
//! 4096/512 stride:
//!   - Rook table:   102,400 entries (800 KB, down from 2.0 MB — 2.56x smaller)
//!   - Bishop table:   5,248 entries ( 41 KB, down from 256 KB — 6.24x smaller)
//!
//! Generated once at startup with a fixed seed, so tables are identical on
//! every run (important for reproducible perft/bench results).

use crate::bitboard::*;
use crate::types::*;
use std::sync::OnceLock;

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

#[repr(C, align(32))]
#[derive(Copy, Clone)]
struct MagicEntry {
    mask: Bitboard,
    magic: u64,
    ptr: *const Bitboard,
    shift: u32,
}

impl Default for MagicEntry {
    fn default() -> Self {
        Self {
            mask: 0,
            magic: 0,
            ptr: std::ptr::null(),
            shift: 0,
        }
    }
}

pub struct Magics {
    rook: [MagicEntry; 64],
    bishop: [MagicEntry; 64],
    _rook_table: Box<[Bitboard]>,
    _bishop_table: Box<[Bitboard]>,
}

// SAFETY: Magics tables are immutable once constructed inside `OnceLock<Magics>`
// and the boxed slices stay pinned at fixed heap addresses for `'static`.
unsafe impl Send for Magics {}
unsafe impl Sync for Magics {}

static MAGICS: OnceLock<Magics> = OnceLock::new();

#[inline(always)]
pub fn magics() -> &'static Magics {
    MAGICS.get_or_init(build)
}

#[inline]
fn slider_attacks(s: u8, occ: Bitboard, deltas: &[(i32, i32)]) -> Bitboard {
    let mut a = 0u64;
    let (f0, r0) = (file_of(s) as i32, rank_of(s) as i32);
    for &(df, dr) in deltas {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let t = make_sq(f as u8, r as u8);
            a |= bb(t);
            if occ & bb(t) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    a
}

/// Relevant-occupancy mask: everything except the board edge in each ray.
fn mask_for(s: u8, deltas: &[(i32, i32)]) -> Bitboard {
    let mut m = 0u64;
    let (f0, r0) = (file_of(s) as i32, rank_of(s) as i32);
    for &(df, dr) in deltas {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            m |= bb(make_sq(f as u8, r as u8));
            f += df;
            r += dr;
        }
    }
    m
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn subsets(mask: Bitboard) -> Vec<Bitboard> {
    let mut v = Vec::with_capacity(1usize << mask.count_ones());
    let mut sub = 0u64;
    loop {
        v.push(sub);
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    v
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn find_magic(
    s: u8,
    deltas: &[(i32, i32)],
    rng: &mut u64,
) -> (u64, u32, Bitboard, Vec<Bitboard>) {
    let mask = mask_for(s, deltas);
    let bits = mask.count_ones();
    debug_assert!(bits > 0 && bits <= 12);
    let shift = 64 - bits;
    let size = 1usize << bits;
    let occs = subsets(mask);
    let refs: Vec<Bitboard> = occs
        .iter()
        .map(|&o| slider_attacks(s, o, deltas))
        .collect();

    let mut table = vec![0u64; size];
    let mut stamp = vec![0u32; size];
    let mut attempt: u32 = 0;

    loop {
        attempt = attempt.wrapping_add(1);
        let magic = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);
        if ((mask.wrapping_mul(magic)) >> 56).count_ones() < 6 {
            continue;
        }
        let mut ok = true;
        for i in 0..occs.len() {
            let idx = ((occs[i].wrapping_mul(magic)) >> shift) as usize;
            if stamp[idx] != attempt {
                stamp[idx] = attempt;
                table[idx] = refs[i];
            } else if table[idx] != refs[i] {
                ok = false;
                break;
            }
        }
        if ok {
            return (magic, shift, mask, table);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
fn build_pext_square(s: u8, deltas: &[(i32, i32)]) -> (Bitboard, Vec<Bitboard>) {
    let mask = mask_for(s, deltas);
    let bits = mask.count_ones();
    let size = 1usize << bits;
    let mut table = vec![0u64; size];
    for occ in subsets(mask) {
        let idx = unsafe { std::arch::x86_64::_pext_u64(occ, mask) } as usize;
        table[idx] = slider_attacks(s, occ, deltas);
    }
    (mask, table)
}

fn build() -> Magics {
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    let mut rng = 0x1234_5678_9ABC_DEF0u64;

    let mut rook = [MagicEntry::default(); 64];
    let mut bishop = [MagicEntry::default(); 64];
    let mut rook_offsets = [0usize; 64];
    let mut bishop_offsets = [0usize; 64];
    let mut rook_table = Vec::with_capacity(102_400);
    let mut bishop_table = Vec::with_capacity(5_248);

    for s in 0..64u8 {
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        {
            let (mask, table) = build_pext_square(s, &ROOK_DIRS);
            rook_offsets[s as usize] = rook_table.len();
            rook[s as usize] = MagicEntry {
                mask,
                magic: 0,
                ptr: std::ptr::null(),
                shift: 0,
            };
            rook_table.extend_from_slice(&table);

            let (mask, table) = build_pext_square(s, &BISHOP_DIRS);
            bishop_offsets[s as usize] = bishop_table.len();
            bishop[s as usize] = MagicEntry {
                mask,
                magic: 0,
                ptr: std::ptr::null(),
                shift: 0,
            };
            bishop_table.extend_from_slice(&table);
        }

        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        {
            let (magic, shift, mask, table) = find_magic(s, &ROOK_DIRS, &mut rng);
            rook_offsets[s as usize] = rook_table.len();
            rook[s as usize] = MagicEntry {
                mask,
                magic,
                ptr: std::ptr::null(),
                shift,
            };
            rook_table.extend_from_slice(&table);

            let (magic, shift, mask, table) = find_magic(s, &BISHOP_DIRS, &mut rng);
            bishop_offsets[s as usize] = bishop_table.len();
            bishop[s as usize] = MagicEntry {
                mask,
                magic,
                ptr: std::ptr::null(),
                shift,
            };
            bishop_table.extend_from_slice(&table);
        }
    }

    debug_assert_eq!(rook_table.len(), 102_400);
    debug_assert_eq!(bishop_table.len(), 5_248);

    let rook_box = rook_table.into_boxed_slice();
    let bishop_box = bishop_table.into_boxed_slice();
    let rbase = rook_box.as_ptr();
    let bbase = bishop_box.as_ptr();
    for s in 0..64 {
        rook[s].ptr = unsafe { rbase.add(rook_offsets[s]) };
        bishop[s].ptr = unsafe { bbase.add(bishop_offsets[s]) };
    }

    Magics {
        rook,
        bishop,
        _rook_table: rook_box,
        _bishop_table: bishop_box,
    }
}

#[inline(always)]
pub fn rook_attacks(s: u8, occ: Bitboard) -> Bitboard {
    magics().rook_attacks(s, occ)
}

#[inline(always)]
pub fn bishop_attacks(s: u8, occ: Bitboard) -> Bitboard {
    magics().bishop_attacks(s, occ)
}

#[inline(always)]
pub fn queen_attacks(s: u8, occ: Bitboard) -> Bitboard {
    let m = magics();
    m.rook_attacks(s, occ) | m.bishop_attacks(s, occ)
}

impl Magics {
    #[inline(always)]
    pub fn rook_attacks(&self, s: u8, occ: Bitboard) -> Bitboard {
        debug_assert!(s < 64);
        unsafe {
            let e = self.rook.get_unchecked(s as usize);
            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
            let idx = std::arch::x86_64::_pext_u64(occ, e.mask) as usize;
            #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
            let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
            *e.ptr.add(idx)
        }
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, s: u8, occ: Bitboard) -> Bitboard {
        debug_assert!(s < 64);
        unsafe {
            let e = self.bishop.get_unchecked(s as usize);
            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
            let idx = std::arch::x86_64::_pext_u64(occ, e.mask) as usize;
            #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
            let idx = ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
            *e.ptr.add(idx)
        }
    }

    #[inline(always)]
    pub fn queen_attacks(&self, s: u8, occ: Bitboard) -> Bitboard {
        self.rook_attacks(s, occ) | self.bishop_attacks(s, occ)
    }
}

/// Reference (slow) implementations, used to verify the magic tables.
pub fn rook_attacks_ref(s: u8, occ: Bitboard) -> Bitboard {
    slider_attacks(s, occ, &ROOK_DIRS)
}
pub fn bishop_attacks_ref(s: u8, occ: Bitboard) -> Bitboard {
    slider_attacks(s, occ, &BISHOP_DIRS)
}
