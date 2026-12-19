//! Pseudo-legal move generation.
//!
//! Legality (king safety, en-passant discovered checks, castling through
//! check) is resolved by the make/unmake filter in `perft`, and later by the
//! staged legality check in search. Castling is validated during generation
//! because the filter alone cannot catch castling out of / through check.

use crate::bitboard::*;
use crate::magics;
use crate::position::*;
use crate::types::*;

pub struct MoveList {
    moves: [std::mem::MaybeUninit<Move>; 256],
    pub len: usize,
}

impl MoveList {
    #[inline]
    pub fn new() -> MoveList {
        MoveList {
            // SAFETY: An uninitialized `[MaybeUninit<Move>; 256]` is valid.
            moves: unsafe { std::mem::MaybeUninit::uninit().assume_init() },
            len: 0,
        }
    }
    #[inline]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len].write(m);
        self.len += 1;
    }
    #[inline]
    pub fn get(&self, i: usize) -> Move {
        debug_assert!(i < self.len);
        // SAFETY: all indices `< self.len` were initialized via `push`.
        unsafe { self.moves[i].assume_init() }
    }
    #[inline]
    pub fn swap(&mut self, a: usize, b: usize) {
        debug_assert!(a < self.len && b < self.len);
        self.moves.swap(a, b);
    }
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList::new()
    }
}

#[inline]
fn push_promos(ml: &mut MoveList, from: u8, to: u8) {
    ml.push(Move::with_promo(from, to, QUEEN));
    ml.push(Move::with_promo(from, to, ROOK));
    ml.push(Move::with_promo(from, to, BISHOP));
    ml.push(Move::with_promo(from, to, KNIGHT));
}

impl Position {
    pub fn generate_pseudo(&self, ml: &mut MoveList) {
        let us = self.stm;
        let them = us.flip();
        let occ_all = self.occ[2];
        let occ_us = self.occ[us.idx()];
        let occ_them = self.occ[them.idx()];
        let empty = !occ_all;
        let t = tables();
        let m = magics::magics();

        // ---- pawns -----------------------------------------------------
        let pawns = self.bb[piece_index(us, PAWN) as usize];
        if us == Color::White {
            let single = (pawns << 8) & empty;
            let dbl = ((single & RANK_3) << 8) & empty;
            let cap_a = ((pawns & !FILE_A) << 7) & occ_them;
            let cap_h = ((pawns & !FILE_H) << 9) & occ_them;

            let mut b = single & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 8, to));
            }
            let mut b = single & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 8, to);
            }
            let mut b = dbl;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 16, to));
            }
            let mut b = cap_a & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 7, to));
            }
            let mut b = cap_h & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 9, to));
            }
            let mut b = cap_a & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 7, to);
            }
            let mut b = cap_h & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 9, to);
            }
        } else {
            let single = (pawns >> 8) & empty;
            let dbl = ((single & RANK_6) >> 8) & empty;
            let cap_h = ((pawns & !FILE_H) >> 7) & occ_them;
            let cap_a = ((pawns & !FILE_A) >> 9) & occ_them;

            let mut b = single & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 8, to));
            }
            let mut b = single & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 8, to);
            }
            let mut b = dbl;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 16, to));
            }
            let mut b = cap_h & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 7, to));
            }
            let mut b = cap_a & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 9, to));
            }
            let mut b = cap_h & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 7, to);
            }
            let mut b = cap_a & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 9, to);
            }
        }

        // ---- en passant -------------------------------------------------
        if let Some(eps) = self.ep {
            let mut b = pawns & t.pawn[them.idx()][eps as usize];
            while b != 0 {
                let from = pop_lsb(&mut b);
                ml.push(Move::with_flag(from, eps, FLAG_EP));
            }
        }

        // ---- knights ----------------------------------------------------
        let mut b = self.bb[piece_index(us, KNIGHT) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = t.knight[s as usize] & !occ_us;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }

        // ---- bishops / rooks / queens -----------------------------------
        let mut b = self.bb[piece_index(us, BISHOP) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.bishop_attacks(s, occ_all) & !occ_us;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, ROOK) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.rook_attacks(s, occ_all) & !occ_us;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, QUEEN) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.queen_attacks(s, occ_all) & !occ_us;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }

        // ---- king -------------------------------------------------------
        let ksq = self.king_sq[us.idx()];
        let mut a = t.king[ksq as usize] & !occ_us;
        while a != 0 {
            let t = pop_lsb(&mut a);
            ml.push(Move::new(ksq, t));
        }

        // ---- castling ---------------------------------------------------
        // The filter cannot detect castling out of or through check, so all
        // three squares are verified here.
        if us == Color::White {
            if self.castling & CASTLE_WK != 0
                && occ_all & (bb(5) | bb(6)) == 0
                && !self.is_attacked(4, them)
                && !self.is_attacked(5, them)
                && !self.is_attacked(6, them)
            {
                ml.push(Move::with_flag(4, 6, FLAG_CASTLE));
            }
            if self.castling & CASTLE_WQ != 0
                && occ_all & (bb(1) | bb(2) | bb(3)) == 0
                && !self.is_attacked(4, them)
                && !self.is_attacked(3, them)
                && !self.is_attacked(2, them)
            {
                ml.push(Move::with_flag(4, 2, FLAG_CASTLE));
            }
        } else {
            if self.castling & CASTLE_BK != 0
                && occ_all & (bb(61) | bb(62)) == 0
                && !self.is_attacked(60, them)
                && !self.is_attacked(61, them)
                && !self.is_attacked(62, them)
            {
                ml.push(Move::with_flag(60, 62, FLAG_CASTLE));
            }
            if self.castling & CASTLE_BQ != 0
                && occ_all & (bb(57) | bb(58) | bb(59)) == 0
                && !self.is_attacked(60, them)
                && !self.is_attacked(59, them)
                && !self.is_attacked(58, them)
            {
                ml.push(Move::with_flag(60, 58, FLAG_CASTLE));
            }
        }
    }

    /// Pseudo-legal captures, promotions, and en-passant moves (for quiescence search).
    pub fn generate_captures(&self, ml: &mut MoveList) {
        let us = self.stm;
        let them = us.flip();
        let occ_all = self.occ[2];
        let occ_them = self.occ[them.idx()];
        let empty = !occ_all;
        let t = tables();
        let m = magics::magics();

        // ---- pawns: promotions, captures, en passant ------------------
        let pawns = self.bb[piece_index(us, PAWN) as usize];
        if us == Color::White {
            let mut b = ((pawns << 8) & empty) & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 8, to);
            }
            let cap_a = ((pawns & !FILE_A) << 7) & occ_them;
            let cap_h = ((pawns & !FILE_H) << 9) & occ_them;
            let mut b = cap_a & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 7, to));
            }
            let mut b = cap_h & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 9, to));
            }
            let mut b = cap_a & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 7, to);
            }
            let mut b = cap_h & RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to - 9, to);
            }
        } else {
            let mut b = ((pawns >> 8) & empty) & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 8, to);
            }
            let cap_h = ((pawns & !FILE_H) >> 7) & occ_them;
            let cap_a = ((pawns & !FILE_A) >> 9) & occ_them;
            let mut b = cap_h & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 7, to));
            }
            let mut b = cap_a & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 9, to));
            }
            let mut b = cap_h & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 7, to);
            }
            let mut b = cap_a & RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                push_promos(ml, to + 9, to);
            }
        }

        if let Some(eps) = self.ep {
            let mut b = pawns & t.pawn[them.idx()][eps as usize];
            while b != 0 {
                let from = pop_lsb(&mut b);
                ml.push(Move::with_flag(from, eps, FLAG_EP));
            }
        }

        // ---- knights / bishops / rooks / queens / king ----------------
        let mut b = self.bb[piece_index(us, KNIGHT) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = t.knight[s as usize] & occ_them;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, BISHOP) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.bishop_attacks(s, occ_all) & occ_them;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, ROOK) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.rook_attacks(s, occ_all) & occ_them;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, QUEEN) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.queen_attacks(s, occ_all) & occ_them;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let ksq = self.king_sq[us.idx()];
        let mut a = t.king[ksq as usize] & occ_them;
        while a != 0 {
            let t = pop_lsb(&mut a);
            ml.push(Move::new(ksq, t));
        }
    }

    /// Fast pseudo-legality check for a TT move without generating the full move list.
    /// Matches `generate_pseudo` exactly so TT-move bypass is behaviour-identical.
    pub fn is_pseudo_legal(&self, m: Move) -> bool {
        if m == Move::NULL {
            return false;
        }
        let from = m.from();
        let to = m.to();
        let pc = self.board[from as usize];
        if pc == EMPTY || piece_color(pc) != self.stm {
            return false;
        }
        let us = self.stm;
        let them = us.flip();
        let dst = self.board[to as usize];
        if dst != EMPTY && piece_color(dst) == us {
            return false;
        }
        let pt = piece_type(pc);
        let occ_all = self.occ[2];
        let tabs = tables();

        if m.is_castle() {
            if pt != KING || dst != EMPTY {
                return false;
            }
            return match (us, from, to) {
                (Color::White, 4, 6) => {
                    self.castling & CASTLE_WK != 0
                        && occ_all & (bb(5) | bb(6)) == 0
                        && !self.is_attacked(4, them)
                        && !self.is_attacked(5, them)
                        && !self.is_attacked(6, them)
                }
                (Color::White, 4, 2) => {
                    self.castling & CASTLE_WQ != 0
                        && occ_all & (bb(1) | bb(2) | bb(3)) == 0
                        && !self.is_attacked(4, them)
                        && !self.is_attacked(3, them)
                        && !self.is_attacked(2, them)
                }
                (Color::Black, 60, 62) => {
                    self.castling & CASTLE_BK != 0
                        && occ_all & (bb(61) | bb(62)) == 0
                        && !self.is_attacked(60, them)
                        && !self.is_attacked(61, them)
                        && !self.is_attacked(62, them)
                }
                (Color::Black, 60, 58) => {
                    self.castling & CASTLE_BQ != 0
                        && occ_all & (bb(57) | bb(58) | bb(59)) == 0
                        && !self.is_attacked(60, them)
                        && !self.is_attacked(59, them)
                        && !self.is_attacked(58, them)
                }
                _ => false,
            };
        }

        if m.is_ep() {
            return pt == PAWN
                && self.ep == Some(to)
                && dst == EMPTY
                && (tabs.pawn[them.idx()][to as usize] & bb(from)) != 0;
        }

        if m.is_promo() {
            if pt != PAWN {
                return false;
            }
            let promo_rank = if us == Color::White { 7 } else { 0 };
            if rank_of(to) != promo_rank {
                return false;
            }
            return if dst == EMPTY {
                if us == Color::White {
                    to == from + 8
                } else {
                    from == to + 8
                }
            } else {
                (tabs.pawn[us.idx()][from as usize] & bb(to)) != 0
            };
        }

        match pt {
            PAWN => {
                let promo_rank = if us == Color::White { 7 } else { 0 };
                if rank_of(to) == promo_rank {
                    return false;
                }
                if dst != EMPTY {
                    (tabs.pawn[us.idx()][from as usize] & bb(to)) != 0
                } else if us == Color::White {
                    to == from + 8
                        || (rank_of(from) == 1
                            && to == from + 16
                            && self.board[(from + 8) as usize] == EMPTY)
                } else {
                    from == to + 8
                        || (rank_of(from) == 6
                            && from == to + 16
                            && self.board[(from - 8) as usize] == EMPTY)
                }
            }
            KNIGHT => (tabs.knight[from as usize] & bb(to)) != 0,
            KING => (tabs.king[from as usize] & bb(to)) != 0,
            BISHOP => (magics::magics().bishop_attacks(from, occ_all) & bb(to)) != 0,
            ROOK => (magics::magics().rook_attacks(from, occ_all) & bb(to)) != 0,
            QUEEN => (magics::magics().queen_attacks(from, occ_all) & bb(to)) != 0,
            _ => false,
        }
    }

    /// True if the move leaves our own king safe. Assumes pseudo-legal input.
    #[inline]
    pub fn is_legal(&mut self, m: Move) -> bool {
        let us = self.stm;
        self.make_move(m);
        let ok = !self.in_check(us);
        self.unmake_move(m);
        ok
    }
}
