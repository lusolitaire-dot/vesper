//! Bitboard constants and precomputed leaper attack tables.

use crate::types::*;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_H: Bitboard = 0x8080_8080_8080_8080;
pub const RANK_1: Bitboard = 0x0000_0000_0000_00FF;
pub const RANK_2: Bitboard = 0x0000_0000_0000_FF00;
pub const RANK_3: Bitboard = 0x0000_0000_00FF_0000;
pub const RANK_6: Bitboard = 0x0000_FF00_0000_0000;
pub const RANK_7: Bitboard = 0x00FF_0000_0000_0000;
pub const RANK_8: Bitboard = 0xFF00_0000_0000_0000;

#[inline(always)]
pub const fn bb(s: u8) -> Bitboard {
    1u64 << s
}
#[inline(always)]
pub const fn file_of(s: u8) -> u8 {
    s & 7
}
#[inline(always)]
pub const fn rank_of(s: u8) -> u8 {
    s >> 3
}
#[inline(always)]
pub const fn make_sq(f: u8, r: u8) -> u8 {
    r * 8 + f
}
#[inline(always)]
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

const fn build_tables() -> Tables {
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
    let mut s = 0u8;
    while s < 64 {
        let f = file_of(s) as i32;
        let r = rank_of(s) as i32;
        let mut i = 0;
        while i < 8 {
            let (df, dr) = KN[i];
            let (nf, nr) = (f + df, r + dr);
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                t.knight[s as usize] |= bb(make_sq(nf as u8, nr as u8));
            }
            let (kdf, kdr) = KG[i];
            let (knf, knr) = (f + kdf, r + kdr);
            if knf >= 0 && knf < 8 && knr >= 0 && knr < 8 {
                t.king[s as usize] |= bb(make_sq(knf as u8, knr as u8));
            }
            i += 1;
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
        s += 1;
    }
    let mut a = 0u8;
    while a < 64 {
        let fa = file_of(a) as i32;
        let ra = rank_of(a) as i32;
        let mut b = 0u8;
        while b < 64 {
            if a != b {
                let fb = file_of(b) as i32;
                let rb = rank_of(b) as i32;
                let df = fb - fa;
                let dr = rb - ra;
                let adf = if df < 0 { -df } else { df };
                let adr = if dr < 0 { -dr } else { dr };
                if df == 0 || dr == 0 || adf == adr {
                    if df == 0 || dr == 0 {
                        t.rook_rays[a as usize] |= bb(b);
                    } else {
                        t.bishop_rays[a as usize] |= bb(b);
                    }
                    let sf = if df > 0 { 1 } else if df < 0 { -1 } else { 0 };
                    let sr = if dr > 0 { 1 } else if dr < 0 { -1 } else { 0 };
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
                    while f >= 0 && f < 8 && r >= 0 && r < 8 {
                        ln |= bb(make_sq(f as u8, r as u8));
                        f += sf;
                        r += sr;
                    }
                    let mut f = fa - sf;
                    let mut r = ra - sr;
                    while f >= 0 && f < 8 && r >= 0 && r < 8 {
                        ln |= bb(make_sq(f as u8, r as u8));
                        f -= sf;
                        r -= sr;
                    }
                    t.line[a as usize][b as usize] = ln;
                }
            }
            b += 1;
        }
        a += 1;
    }
    t
}

static TABLES: Tables = build_tables();

#[inline(always)]
pub fn tables() -> &'static Tables {
    &TABLES
}
