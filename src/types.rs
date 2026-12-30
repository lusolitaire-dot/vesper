//! Fundamental types: colours, piece encoding, squares, packed moves.

pub type Bitboard = u64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Color {
    White,
    Black,
}

impl Color {
    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
    #[inline]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

/// Sentinel for "no piece" in the mailbox.
pub const EMPTY: u8 = 12;
pub const PIECE_NB: usize = 12;

#[inline]
pub const fn piece_index(color: Color, pt: usize) -> u8 {
    (color as u8) * 6 + pt as u8
}
#[inline]
pub const fn piece_color(pc: u8) -> Color {
    if pc < 6 {
        Color::White
    } else {
        Color::Black
    }
}
#[inline(always)]
pub const fn piece_type(pc: u8) -> usize {
    let p = pc as usize;
    if p >= 6 {
        p - 6
    } else {
        p
    }
}

// ---------------------------------------------------------------------------
// Move: 16 bits
//   bits  0-5  from square
//   bits  6-11 to square
//   bits 12-13 promotion piece type - 1  (only when flag == PROMO)
//   bits 14-15 flag
// ---------------------------------------------------------------------------

pub const FLAG_NORMAL: u16 = 0;
pub const FLAG_PROMO: u16 = 1;
pub const FLAG_EP: u16 = 2;
pub const FLAG_CASTLE: u16 = 3;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub const fn new(from: u8, to: u8) -> Move {
        Move((from as u16) | ((to as u16) << 6))
    }
    #[inline]
    pub const fn with_flag(from: u8, to: u8, flag: u16) -> Move {
        Move((from as u16) | ((to as u16) << 6) | (flag << 14))
    }
    #[inline]
    pub const fn with_promo(from: u8, to: u8, pt: usize) -> Move {
        Move((from as u16) | ((to as u16) << 6) | ((((pt - 1) as u16) & 3) << 12) | (FLAG_PROMO << 14))
    }

    #[inline]
    pub const fn from(self) -> u8 {
        (self.0 & 63) as u8
    }
    #[inline]
    pub const fn to(self) -> u8 {
        ((self.0 >> 6) & 63) as u8
    }
    #[inline]
    pub const fn flag(self) -> u16 {
        (self.0 >> 14) & 3
    }
    #[inline]
    pub const fn promo_pt(self) -> usize {
        (((self.0 >> 12) & 3) as usize) + 1
    }
    #[inline]
    pub const fn is_promo(self) -> bool {
        self.flag() == FLAG_PROMO
    }
    #[inline]
    pub const fn is_ep(self) -> bool {
        self.flag() == FLAG_EP
    }
    #[inline]
    pub const fn is_castle(self) -> bool {
        self.flag() == FLAG_CASTLE
    }

    pub fn to_uci(self) -> String {
        let mut s = format!(
            "{}{}",
            crate::bitboard::square_name(self.from()),
            crate::bitboard::square_name(self.to())
        );
        if self.is_promo() {
            s.push(match self.promo_pt() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                _ => 'q',
            });
        }
        s
    }
}
