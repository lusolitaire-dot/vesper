//! Magic tables must match the slow reference implementation on arbitrary
//! occupancies, otherwise move generation silently drops attacks.

use tempest::magics::{bishop_attacks, bishop_attacks_ref, rook_attacks, rook_attacks_ref};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn magics_match_reference() {
    let mut rng = 0xDEAD_BEEF_CAFE_F00Du64;
    for s in 0..64u8 {
        for _ in 0..256 {
            let occ = splitmix(&mut rng) & splitmix(&mut rng);
            assert_eq!(rook_attacks(s, occ), rook_attacks_ref(s, occ), "rook sq {}", s);
            assert_eq!(
                bishop_attacks(s, occ),
                bishop_attacks_ref(s, occ),
                "bishop sq {}",
                s
            );
        }
    }
}

#[test]
fn magics_exhaustive_masks() {
    // Every subset of the relevant-occupancy mask for every square.
    for s in 0..64u8 {
        let mut occ = 0u64;
        loop {
            assert_eq!(rook_attacks(s, occ), rook_attacks_ref(s, occ));
            assert_eq!(bishop_attacks(s, occ), bishop_attacks_ref(s, occ));
            occ = occ.wrapping_sub(mask_of(s)) & mask_of(s);
            if occ == 0 {
                break;
            }
        }
    }
}

/// Rebuild the same mask the generator uses, without exposing it publicly.
fn mask_of(s: u8) -> u64 {
    const DIRS: [(i32, i32); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let f0 = (s & 7) as i32;
    let r0 = (s >> 3) as i32;
    let mut m = 0u64;
    for (df, dr) in DIRS {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            m |= 1u64 << (r * 8 + f);
            f += df;
            r += dr;
        }
    }
    m
}
