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

    /// Pseudo-legal quiet (non-capture, non-promotion, non-ep) moves, exact
    /// complement of `generate_captures` relative to `generate_pseudo`.
    pub fn generate_quiets(&self, ml: &mut MoveList) {
        let us = self.stm;
        let them = us.flip();
        let occ_all = self.occ[2];
        let empty = !occ_all;
        let t = tables();
        let m = magics::magics();

        // ---- pawns: non-promoting pushes ------------------------------
        let pawns = self.bb[piece_index(us, PAWN) as usize];
        if us == Color::White {
            let single = (pawns << 8) & empty;
            let dbl = ((single & RANK_3) << 8) & empty;
            let mut b = single & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 8, to));
            }
            let mut b = dbl;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 16, to));
            }
        } else {
            let single = (pawns >> 8) & empty;
            let dbl = ((single & RANK_6) >> 8) & empty;
            let mut b = single & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 8, to));
            }
            let mut b = dbl;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 16, to));
            }
        }

        // ---- knights / bishops / rooks / queens / king ----------------
        let mut b = self.bb[piece_index(us, KNIGHT) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = t.knight[s as usize] & empty;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, BISHOP) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.bishop_attacks(s, occ_all) & empty;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, ROOK) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.rook_attacks(s, occ_all) & empty;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let mut b = self.bb[piece_index(us, QUEEN) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.queen_attacks(s, occ_all) & empty;
            while a != 0 {
                let t = pop_lsb(&mut a);
                ml.push(Move::new(s, t));
            }
        }
        let ksq = self.king_sq[us.idx()];
        let mut a = t.king[ksq as usize] & empty;
        while a != 0 {
            let t = pop_lsb(&mut a);
            ml.push(Move::new(ksq, t));
        }

        // ---- castling -------------------------------------------------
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

    /// Dedicated check-evasion move generator (assumes `self.in_check(self.stm)`).
    /// Generates all legal king evasions; on single check also generates all
    /// pseudo-legal captures/blocks of the checker (including en-passant).
    /// Non-king moves still need pin/EP validation via `is_legal_fast`.
    pub fn generate_evasions(&self, ml: &mut MoveList) {
        let us = self.stm;
        let them = us.flip();
        let occ_all = self.occ[2];
        let occ_us = self.occ[us.idx()];
        let ksq = self.king_sq[us.idx()];
        let t = tables();
        let m = magics::magics();

        // 1. King evasions: only destinations not attacked after king vacates `ksq`.
        let occ_no_king = occ_all ^ bb(ksq);
        let mut ka = t.king[ksq as usize] & !occ_us;
        while ka != 0 {
            let to = pop_lsb(&mut ka);
            if !self.is_attacked_occ(to, them, occ_no_king) {
                ml.push(Move::new(ksq, to));
            }
        }

        // 2. Checkers: in double check only king moves can be legal.
        let checkers = self.attackers_to_color(ksq, them, occ_all);
        debug_assert!(checkers != 0, "generate_evasions called when not in check");
        if (checkers & (checkers - 1)) != 0 {
            return;
        }
        let ck = checkers.trailing_zeros() as u8;
        let block_mask = t.between[ksq as usize][ck as usize];
        let cap_mask = bb(ck);
        let target = block_mask | cap_mask;
        let empty = !occ_all;

        // 3. Pawns: pushes into `block_mask`, captures onto `cap_mask`, and EP.
        let pawns = self.bb[piece_index(us, PAWN) as usize];
        if us == Color::White {
            let single = (pawns << 8) & empty;
            let dbl = ((single & RANK_3) << 8) & empty & block_mask;
            let single_blk = single & block_mask;
            let cap_a = ((pawns & !FILE_A) << 7) & cap_mask;
            let cap_h = ((pawns & !FILE_H) << 9) & cap_mask;

            let mut b = single_blk & !RANK_8;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to - 8, to));
            }
            let mut b = single_blk & RANK_8;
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
            let dbl = ((single & RANK_6) >> 8) & empty & block_mask;
            let single_blk = single & block_mask;
            let cap_h = ((pawns & !FILE_H) >> 7) & cap_mask;
            let cap_a = ((pawns & !FILE_A) >> 9) & cap_mask;

            let mut b = single_blk & !RANK_1;
            while b != 0 {
                let to = pop_lsb(&mut b);
                ml.push(Move::new(to + 8, to));
            }
            let mut b = single_blk & RANK_1;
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

        if let Some(eps) = self.ep {
            let cap_sq = if us == Color::White { eps - 8 } else { eps + 8 };
            if cap_sq == ck || (block_mask & bb(eps)) != 0 {
                let mut b = pawns & t.pawn[them.idx()][eps as usize];
                while b != 0 {
                    let from = pop_lsb(&mut b);
                    ml.push(Move::with_flag(from, eps, FLAG_EP));
                }
            }
        }

        // 4. Knights / Bishops / Rooks / Queens targeting `block_mask | cap_mask`.
        let mut b = self.bb[piece_index(us, KNIGHT) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = t.knight[s as usize] & target;
            while a != 0 {
                let to = pop_lsb(&mut a);
                ml.push(Move::new(s, to));
            }
        }
        let mut b = self.bb[piece_index(us, BISHOP) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.bishop_attacks(s, occ_all) & target;
            while a != 0 {
                let to = pop_lsb(&mut a);
                ml.push(Move::new(s, to));
            }
        }
        let mut b = self.bb[piece_index(us, ROOK) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.rook_attacks(s, occ_all) & target;
            while a != 0 {
                let to = pop_lsb(&mut a);
                ml.push(Move::new(s, to));
            }
        }
        let mut b = self.bb[piece_index(us, QUEEN) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mut a = m.queen_attacks(s, occ_all) & target;
            while a != 0 {
                let to = pop_lsb(&mut a);
                ml.push(Move::new(s, to));
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_plus_quiets_match_pseudo() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen);
            let mut all = MoveList::new();
            pos.generate_pseudo(&mut all);
            let mut split = MoveList::new();
            pos.generate_captures(&mut split);
            pos.generate_quiets(&mut split);

            let mut a: Vec<u16> = (0..all.len).map(|i| all.get(i).0).collect();
            let mut b: Vec<u16> = (0..split.len).map(|i| split.get(i).0).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "generate_captures + generate_quiets mismatch on {fen}");
        }
    }

    #[test]
    fn fast_legality_evasions_and_gives_check_match_reference() {
        let fens = [
            // Standard, Kiwipete, pinned, double-check, EP-check, promo-evasion, discovered checks
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - c6 0 2", // EP horizontal pin!
            "8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", // EP captures checking pawn!
            "8/8/k7/8/3Pp3/8/8/5B1K b - d3 0 1", // EP blocks bishop check!
            "4k3/8/8/1b6/2N5/8/4R3/4K3 b - - 0 1", // single rook check with block & capture
            "4k3/8/3N4/8/8/8/4R3/4K3 b - - 0 1", // double check (knight + rook)!
            "K2r4/2P5/8/8/8/8/8/7k w - - 0 1", // promo capture & block while in check
            "4k3/8/8/8/8/8/3r1P2/3K2Rr w - - 0 1", // pinned rook while in check
            "r1bqk2r/pppp1Qpp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4", // checkmate
        ];
        fn verify_node(pos: &mut Position, depth: u32, fen: &str) {
            let in_check = pos.in_check(pos.stm);
            let pinned = pos.blockers_for_king(pos.stm) & pos.occ[pos.stm.idx()];
            let check_sq = pos.check_squares();
            let dc = pos.blockers_for_king(pos.stm.flip()) & pos.occ[pos.stm.idx()];

            let mut pseudo = MoveList::new();
            pos.generate_pseudo(&mut pseudo);
            let mut ref_legal = Vec::new();
            for i in 0..pseudo.len {
                let m = pseudo.get(i);
                let fast_ok = pos.is_legal_fast(m, pinned, in_check);
                let fast_gc = pos.gives_check_fast(m, &check_sq, dc);
                pos.make_move(m);
                let real_ok = !pos.in_check(pos.stm.flip());
                let real_gc = pos.in_check(pos.stm);
                if real_ok && depth > 1 {
                    verify_node(pos, depth - 1, fen);
                }
                pos.unmake_move(m);
                assert_eq!(fast_ok, real_ok, "is_legal_fast mismatch on {} in {}", m.to_uci(), fen);
                if real_ok {
                    ref_legal.push(m.0);
                    assert_eq!(fast_gc, real_gc, "gives_check_fast mismatch on {} in {}", m.to_uci(), fen);
                }
            }
            if in_check {
                let mut ev = MoveList::new();
                pos.generate_evasions(&mut ev);
                let mut ev_legal = Vec::new();
                for i in 0..ev.len {
                    let m = ev.get(i);
                    assert!(pos.is_pseudo_legal(m), "evasion {} not pseudo-legal in {}", m.to_uci(), fen);
                    if pos.is_legal_fast(m, pinned, true) {
                        ev_legal.push(m.0);
                    }
                }
                ref_legal.sort_unstable();
                ev_legal.sort_unstable();
                assert_eq!(ev_legal, ref_legal, "generate_evasions legal set mismatch on {fen}");
            }
        }
        for fen in fens {
            let mut pos = Position::from_fen(fen);
            verify_node(&mut pos, 1, fen);
        }
        // Exhaustive recursive validation across ~50k+ reachable positions (pins, checks, EP, promos, castling)
        for (fen, d) in [
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3),
        ] {
            let mut pos = Position::from_fen(fen);
            verify_node(&mut pos, d, fen);
        }
    }
}
