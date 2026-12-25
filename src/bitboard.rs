//! Bitboard constants and precomputed leaper attack tables.

use crate::types::*;
use std::sync::OnceLock;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = 0x8080_8080_8080_8080;
pub const RANK_1: Bitboard = 0x0000_0000_0000_00FF;
pub const RANK_3: Bitboard = 0x0000_0000_00FF_0000;
pub const RANK_6: Bitboard = 0x0000_FF00_0000_0000;
pub const RANK_8: Bitboard = 0xFF00_0000_0000_0000;

#[inline]
pub const fn bb(s: u8) -> Bitboard {
    1u64 << s
}
#[inline]
pub const fn file_of(s: u8) -> u8 {
    s & 7
}
#[inline]
pub const fn rank_of(s: u8) -> u8 {
    s >> 3
}
#[inline]
pub const fn make_sq(f: u8, r: u8) -> u8 {
    r * 8 + f
}
#[inline]
pub fn pop_lsb(b: &mut Bitboard) -> u8 {
    let s = b.trailing_zeros() as u8;
    *b &= *b - 1;
    s
}
pub const fn file_bb(f: u8) -> Bitboard {
    FILE_A << f
}
pub const fn rank_bb(r: u8) -> Bitboard {
    RANK_1 << (8 * r)
}

pub fn square_name(s: u8) -> String {
    format!("{}{}", (b'a' + file_of(s)) as char, (b'1' + rank_of(s)) as char)
}

pub fn piece_char(pc: u8) -> char {
    const W: [char; 6] = ['P', 'N', 'B', 'R', 'Q', 'K'];
    const B: [char; 6] = ['p', 'n', 'b', 'r', 'q', 'k'];
    if pc == EMPTY {
        '.'
    } else if piece_color(pc) == Color::White {
        W[piece_type(pc)]
    } else {
        B[piece_type(pc)]
    }
}

pub struct Tables {
    pub knight: [Bitboard; 64],
    pub king: [Bitboard; 64],
    /// pawn[c][s] = squares attacked by a `c` pawn standing on `s`.
    pub pawn: [[Bitboard; 64]; 2],
    /// Squares strictly between `a` and `b` on a rank, file, or diagonal.
    pub between: [[Bitboard; 64]; 64],
    /// Full rank/file/diagonal passing through `a` and `b` (0 if not collinear or a == b).
    pub line: [[Bitboard; 64]; 64],
    /// Empty-board bishop/rook ray masks (0 magic lookups for sniper detection).
    pub bishop_rays: [Bitboard; 64],
    pub rook_rays: [Bitboard; 64],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        const KN: [(i32, i32); 8] = [
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ];
        const KG: [(i32, i32); 8] = [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ];
        let mut t = Tables {
            knight: [0; 64],
            king: [0; 64],
            pawn: [[0; 64]; 2],
            between: [[0; 64]; 64],
            line: [[0; 64]; 64],
            bishop_rays: [0; 64],
            rook_rays: [0; 64],
        };
        for s in 0..64u8 {
            let (f, r) = (file_of(s) as i32, rank_of(s) as i32);
            for (df, dr) in KN {
                let (nf, nr) = (f + df, r + dr);
                if (0..8).contains(&nf) && (0..8).contains(&nr) {
                    t.knight[s as usize] |= bb(make_sq(nf as u8, nr as u8));
                }
            }
            for (df, dr) in KG {
                let (nf, nr) = (f + df, r + dr);
                if (0..8).contains(&nf) && (0..8).contains(&nr) {
                    t.king[s as usize] |= bb(make_sq(nf as u8, nr as u8));
                }
            }
            if r < 7 {
                if f < 7 {
                    t.pawn[0][s as usize] |= bb(make_sq((f + 1) as u8, (r + 1) as u8));
                }
                if f > 0 {
                    t.pawn[0][s as usize] |= bb(make_sq((f - 1) as u8, (r + 1) as u8));
                }
            }
            if r > 0 {
                if f < 7 {
                    t.pawn[1][s as usize] |= bb(make_sq((f + 1) as u8, (r - 1) as u8));
                }
                if f > 0 {
                    t.pawn[1][s as usize] |= bb(make_sq((f - 1) as u8, (r - 1) as u8));
                }
            }
        }
        for a in 0..64u8 {
            let (fa, ra) = (file_of(a) as i32, rank_of(a) as i32);
            for b in 0..64u8 {
                if a == b {
                    continue;
                }
                let (fb, rb) = (file_of(b) as i32, rank_of(b) as i32);
                let (df, dr) = (fb - fa, rb - ra);
                if df == 0 || dr == 0 || df.abs() == dr.abs() {
                    if df == 0 || dr == 0 {
                        t.rook_rays[a as usize] |= bb(b);
                    } else {
                        t.bishop_rays[a as usize] |= bb(b);
                    }
                    let sf = df.signum();
                    let sr = dr.signum();
                    let mut f = fa + sf;
                    let mut r = ra + sr;
                    let mut btw = 0u64;
                    while f != fb || r != rb {
                        btw |= bb(make_sq(f as u8, r as u8));
                        f += sf;
                        r += sr;
                    }
                    t.between[a as usize][b as usize] = btw;

                    let mut ln = bb(a);
                    let mut f = fa + sf;
                    let mut r = ra + sr;
                    while (0..8).contains(&f) && (0..8).contains(&r) {
                        ln |= bb(make_sq(f as u8, r as u8));
                        f += sf;
                        r += sr;
                    }
                    let mut f = fa - sf;
                    let mut r = ra - sr;
                    while (0..8).contains(&f) && (0..8).contains(&r) {
                        ln |= bb(make_sq(f as u8, r as u8));
                        f -= sf;
                        r -= sr;
                    }
                    t.line[a as usize][b as usize] = ln;
                }
            }
        }
        t
    })
}
