//! Runtime-generated magic bitboards for sliding pieces.
//!
//! Generated once at startup with a fixed seed, so tables are identical on
//! every run (important for reproducible perft/bench results).

use crate::bitboard::*;
use crate::types::*;
use std::sync::OnceLock;

const ROOK_STRIDE: usize = 4096; // 2^12
const BISHOP_STRIDE: usize = 512; // 2^9

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

pub struct Magics {
    rook_mask: [Bitboard; 64],
    rook_magic: [u64; 64],
    rook_shift: [u8; 64],
    rook_table: Vec<Bitboard>,
    bishop_mask: [Bitboard; 64],
    bishop_magic: [u64; 64],
    bishop_shift: [u8; 64],
    bishop_table: Vec<Bitboard>,
}

static MAGICS: OnceLock<Magics> = OnceLock::new();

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

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn subsets(mask: Bitboard) -> Vec<Bitboard> {
    let mut v = Vec::with_capacity(4096);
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

fn find_magic(
    s: u8,
    deltas: &[(i32, i32)],
    stride: usize,
    rng: &mut u64,
) -> (u64, u8, Bitboard, Vec<Bitboard>) {
    let mask = mask_for(s, deltas);
    let bits = mask.count_ones() as u8;
    let shift = 64 - bits;
    let occs = subsets(mask);
    let refs: Vec<Bitboard> = occs
        .iter()
        .map(|&o| slider_attacks(s, o, deltas))
        .collect();

    // Buffers are hoisted out of the retry loop: allocating 32 KB per attempt
    // made startup take most of a second.
    let mut table = vec![0u64; stride];
    let mut stamp = vec![0u32; stride];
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

fn build() -> Magics {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut m = Magics {
        rook_mask: [0; 64],
        rook_magic: [0; 64],
        rook_shift: [0; 64],
        rook_table: vec![0; 64 * ROOK_STRIDE],
        bishop_mask: [0; 64],
        bishop_magic: [0; 64],
        bishop_shift: [0; 64],
        bishop_table: vec![0; 64 * BISHOP_STRIDE],
    };
    for s in 0..64u8 {
        let (magic, shift, mask, table) = find_magic(s, &ROOK_DIRS, ROOK_STRIDE, &mut rng);
        m.rook_mask[s as usize] = mask;
        m.rook_magic[s as usize] = magic;
        m.rook_shift[s as usize] = shift;
        m.rook_table[s as usize * ROOK_STRIDE..(s as usize + 1) * ROOK_STRIDE]
            .copy_from_slice(&table);

        let (magic, shift, mask, table) = find_magic(s, &BISHOP_DIRS, BISHOP_STRIDE, &mut rng);
        m.bishop_mask[s as usize] = mask;
        m.bishop_magic[s as usize] = magic;
        m.bishop_shift[s as usize] = shift;
        m.bishop_table[s as usize * BISHOP_STRIDE..(s as usize + 1) * BISHOP_STRIDE]
            .copy_from_slice(&table);
    }
    m
}

#[inline]
pub fn rook_attacks(s: u8, occ: Bitboard) -> Bitboard {
    magics().rook_attacks(s, occ)
}

#[inline]
pub fn bishop_attacks(s: u8, occ: Bitboard) -> Bitboard {
    magics().bishop_attacks(s, occ)
}

#[inline]
pub fn queen_attacks(s: u8, occ: Bitboard) -> Bitboard {
    let m = magics();
    m.rook_attacks(s, occ) | m.bishop_attacks(s, occ)
}

impl Magics {
    #[inline(always)]
    pub fn rook_attacks(&self, s: u8, occ: Bitboard) -> Bitboard {
        let i = s as usize;
        let idx = ((occ & self.rook_mask[i]).wrapping_mul(self.rook_magic[i])
            >> self.rook_shift[i]) as usize;
        self.rook_table[i * ROOK_STRIDE + idx]
    }

    #[inline(always)]
    pub fn bishop_attacks(&self, s: u8, occ: Bitboard) -> Bitboard {
        let i = s as usize;
        let idx = ((occ & self.bishop_mask[i]).wrapping_mul(self.bishop_magic[i])
            >> self.bishop_shift[i]) as usize;
        self.bishop_table[i * BISHOP_STRIDE + idx]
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
