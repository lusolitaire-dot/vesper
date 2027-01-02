//! Board state, FEN, incremental Zobrist hashing, make/unmake.

use crate::bitboard::*;
use crate::magics;
use crate::movegen::MoveList;
use crate::nnue::{Accumulator, Dirty};
use crate::types::*;

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

const fn default_castling_mask_table() -> [u8; 64] {
    let mut t = [15u8; 64];
    t[0] = 13; // a1 -> lose white queenside
    t[7] = 14; // h1 -> lose white kingside
    t[4] = 12; // e1 -> lose both white
    t[56] = 7; // a8 -> lose black queenside
    t[63] = 11; // h8 -> lose black kingside
    t[60] = 3; // e8 -> lose both black
    t
}
const DEFAULT_CASTLING_MASK: [u8; 64] = default_castling_mask_table();

pub struct Zobrist {
    pub psq: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep: [u64; 8],
    pub side: u64,
    /// Pawn-only keys (for pawn correction history): pawn piece-squares.
    pub pawn_psq: [[u64; 64]; 2],
    /// Non-pawn keys: non-pawn piece-squares plus both kings.
    pub nonpawn_psq: [[u64; 64]; 12],
}

const fn splitmix64(state: u64) -> (u64, u64) {
    let next = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = next;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (next, z ^ (z >> 31))
}

const fn build_zobrist() -> Zobrist {
    let mut s = 0x00C0_FFEE_1234_5678u64;
    let mut z = Zobrist {
        psq: [[0; 64]; 12],
        castling: [0; 16],
        ep: [0; 8],
        side: 0,
        pawn_psq: [[0; 64]; 2],
        nonpawn_psq: [[0; 64]; 12],
    };
    let mut pc = 0;
    while pc < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (ns, v) = splitmix64(s);
            s = ns;
            z.psq[pc][sq] = v;
            sq += 1;
        }
        pc += 1;
    }
    let mut c = 0;
    while c < 2 {
        let mut sq = 0;
        while sq < 64 {
            let (ns, v) = splitmix64(s);
            s = ns;
            z.pawn_psq[c][sq] = v;
            sq += 1;
        }
        c += 1;
    }
    let mut pc = 0;
    while pc < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (ns, v) = splitmix64(s);
            s = ns;
            z.nonpawn_psq[pc][sq] = v;
            sq += 1;
        }
        pc += 1;
    }
    let mut i = 0;
    while i < 16 {
        let (ns, v) = splitmix64(s);
        s = ns;
        z.castling[i] = v;
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        let (ns, v) = splitmix64(s);
        s = ns;
        z.ep[i] = v;
        i += 1;
    }
    let (_, v) = splitmix64(s);
    z.side = v;
    z
}

static ZOBRIST: Zobrist = build_zobrist();

#[inline(always)]
pub fn zobrist() -> &'static Zobrist {
    &ZOBRIST
}

#[derive(Copy, Clone)]
pub struct State {
    pub castling: u8,
    pub ep: Option<u8>,
    pub halfmove: u16,
    pub zobrist: u64,
    pub pawn_key: u64,
    pub nonpawn_key: [u64; 2],
    pub minor_key: u64,
    pub major_key: u64,
    pub captured: u8,
}

#[derive(Clone)]
pub struct Position {
    pub bb: [Bitboard; 12],
    /// [white, black, all]
    pub occ: [Bitboard; 3],
    pub board: [u8; 64],
    pub stm: Color,
    pub castling: u8,
    pub ep: Option<u8>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub zobrist: u64,
    /// Incremental pawn-structure key (correction-history index).
    pub pawn_key: u64,
    /// Incremental per-colour non-pawn keys `[white, black]` (correction-history index).
    pub nonpawn_key: [u64; 2],
    /// Incremental minor-piece + king key (N, B, K) for correction history.
    pub minor_key: u64,
    /// Incremental major-piece + king key (R, Q, K) for correction history.
    pub major_key: u64,
    pub king_sq: [u8; 2],
    /// Starting castling rook square `[color][0 = KS, 1 = QS]`, or `64` if unavailable.
    pub castle_rook: [[u8; 2]; 2],
    /// Per-square castling-right loss mask (supports both standard chess and Chess960).
    pub castling_mask: [u8; 64],
    /// True when using Chess960 / Fischer Random castling rules & UCI notation.
    pub chess960: bool,
    pub history: Vec<State>,
    /// Lazily computed NNUE state, one entry per ply from the root (see `nnue`).
    pub nnue_stack: Vec<Accumulator>,
    /// Per-ply move deltas feeding the lazy NNUE accumulator.
    pub nnue_dirty: Vec<Dirty>,
    /// Per-ply SF18 snapshots/accumulators (Version A backend).  Empty for
    /// builds without `eval-sf18`.
    #[cfg(feature = "eval-sf18")]
    pub sf18_stack: Vec<crate::sf18::Node>,
    /// Cached `'static` magic bitboard reference (eliminates `OnceLock` acquire
    /// fences on every inlined attack/movegen/SEE lookup).
    pub magics: &'static magics::Magics,
}

impl Position {
    pub fn empty() -> Position {
        Position {
            bb: [0; 12],
            occ: [0; 3],
            board: [EMPTY; 64],
            stm: Color::White,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            zobrist: 0,
            pawn_key: 0,
            nonpawn_key: [0; 2],
            minor_key: 0,
            major_key: 0,
            king_sq: [0; 2],
            castle_rook: [[7, 0], [63, 56]],
            castling_mask: DEFAULT_CASTLING_MASK,
            chess960: false,
            history: Vec::with_capacity(512),
            nnue_stack: vec![Accumulator::new()],
            nnue_dirty: vec![Dirty::empty()],
            #[cfg(feature = "eval-sf18")]
            sf18_stack: Vec::new(),
            magics: magics::magics(),
        }
    }

    pub fn startpos() -> Position {
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    }

    pub fn from_fen(fen: &str) -> Position {
        let mut pos = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for c in parts[0].chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let (color, pt) = match c {
                        'P' => (Color::White, PAWN),
                        'N' => (Color::White, KNIGHT),
                        'B' => (Color::White, BISHOP),
                        'R' => (Color::White, ROOK),
                        'Q' => (Color::White, QUEEN),
                        'K' => (Color::White, KING),
                        'p' => (Color::Black, PAWN),
                        'n' => (Color::Black, KNIGHT),
                        'b' => (Color::Black, BISHOP),
                        'r' => (Color::Black, ROOK),
                        'q' => (Color::Black, QUEEN),
                        'k' => (Color::Black, KING),
                        _ => panic!("bad fen piece {}", c),
                    };
                    pos.put_piece(piece_index(color, pt), make_sq(file as u8, rank as u8));
                    file += 1;
                }
            }
        }
        pos.stm = if parts.get(1).copied() == Some("b") {
            Color::Black
        } else {
            Color::White
        };
        pos.castle_rook = [[64, 64], [64, 64]];
        pos.castling_mask = [15u8; 64];
        pos.chess960 = false;
        let wk = pos.king_sq[0];
        let bk = pos.king_sq[1];
        if let Some(cs) = parts.get(2) {
            for c in cs.chars() {
                match c {
                    'K' => {
                        if rank_of(wk) == 0 {
                            let wr = piece_index(Color::White, ROOK);
                            for f in ((file_of(wk) + 1)..8).rev() {
                                let sq = make_sq(f, 0);
                                if pos.board[sq as usize] == wr {
                                    pos.castling |= CASTLE_WK;
                                    pos.castle_rook[0][0] = sq;
                                    if wk != 4 || sq != 7 {
                                        pos.chess960 = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    'Q' => {
                        if rank_of(wk) == 0 {
                            let wr = piece_index(Color::White, ROOK);
                            for f in 0..file_of(wk) {
                                let sq = make_sq(f, 0);
                                if pos.board[sq as usize] == wr {
                                    pos.castling |= CASTLE_WQ;
                                    pos.castle_rook[0][1] = sq;
                                    if wk != 4 || sq != 0 {
                                        pos.chess960 = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    'k' => {
                        if rank_of(bk) == 7 {
                            let br = piece_index(Color::Black, ROOK);
                            for f in ((file_of(bk) + 1)..8).rev() {
                                let sq = make_sq(f, 7);
                                if pos.board[sq as usize] == br {
                                    pos.castling |= CASTLE_BK;
                                    pos.castle_rook[1][0] = sq;
                                    if bk != 60 || sq != 63 {
                                        pos.chess960 = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    'q' => {
                        if rank_of(bk) == 7 {
                            let br = piece_index(Color::Black, ROOK);
                            for f in 0..file_of(bk) {
                                let sq = make_sq(f, 7);
                                if pos.board[sq as usize] == br {
                                    pos.castling |= CASTLE_BQ;
                                    pos.castle_rook[1][1] = sq;
                                    if bk != 60 || sq != 56 {
                                        pos.chess960 = true;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    'A'..='H' => {
                        let f = (c as u8) - b'A';
                        let sq = make_sq(f, 0);
                        if rank_of(wk) == 0 && pos.board[sq as usize] == piece_index(Color::White, ROOK)
                        {
                            if f > file_of(wk) {
                                pos.castling |= CASTLE_WK;
                                pos.castle_rook[0][0] = sq;
                                pos.chess960 = true;
                            } else if f < file_of(wk) {
                                pos.castling |= CASTLE_WQ;
                                pos.castle_rook[0][1] = sq;
                                pos.chess960 = true;
                            }
                        }
                    }
                    'a'..='h' => {
                        let f = (c as u8) - b'a';
                        let sq = make_sq(f, 7);
                        if rank_of(bk) == 7 && pos.board[sq as usize] == piece_index(Color::Black, ROOK)
                        {
                            if f > file_of(bk) {
                                pos.castling |= CASTLE_BK;
                                pos.castle_rook[1][0] = sq;
                                pos.chess960 = true;
                            } else if f < file_of(bk) {
                                pos.castling |= CASTLE_BQ;
                                pos.castle_rook[1][1] = sq;
                                pos.chess960 = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if pos.castling & (CASTLE_WK | CASTLE_WQ) != 0 {
            pos.castling_mask[wk as usize] &= !(CASTLE_WK | CASTLE_WQ);
        }
        if pos.castling & CASTLE_WK != 0 {
            pos.castling_mask[pos.castle_rook[0][0] as usize] &= !CASTLE_WK;
        }
        if pos.castling & CASTLE_WQ != 0 {
            pos.castling_mask[pos.castle_rook[0][1] as usize] &= !CASTLE_WQ;
        }
        if pos.castling & (CASTLE_BK | CASTLE_BQ) != 0 {
            pos.castling_mask[bk as usize] &= !(CASTLE_BK | CASTLE_BQ);
        }
        if pos.castling & CASTLE_BK != 0 {
            pos.castling_mask[pos.castle_rook[1][0] as usize] &= !CASTLE_BK;
        }
        if pos.castling & CASTLE_BQ != 0 {
            pos.castling_mask[pos.castle_rook[1][1] as usize] &= !CASTLE_BQ;
        }
        let ep_sq = match parts.get(3).copied() {
            Some("-") | None => None,
            Some(s) => {
                let b = s.as_bytes();
                Some(make_sq(b[0] - b'a', b[1] - b'1'))
            }
        };
        // Drop non-capturable ep squares so FEN-set roots hash identically
        // to incrementally reached ones (make_move only sets capturable ep).
        pos.ep = ep_sq.filter(|&e| {
            // Capturing pawns belong to the side to move and stand beside the
            // pawn that just double-pushed: one rank behind the ep square
            // from that side's perspective.
            let capturers = pos.bb[piece_index(pos.stm, PAWN) as usize];
            let f = file_of(e) as i32;
            let r = rank_of(e) as i32 + if pos.stm == Color::White { -1 } else { 1 };
            (0..8).contains(&r)
                && [-1i32, 1].iter().any(|&df| {
                    let nf = f + df;
                    (0..8).contains(&nf) && capturers & bb(make_sq(nf as u8, r as u8)) != 0
                })
        });
        pos.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        pos.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        pos.zobrist = pos.compute_zobrist();
        pos.pawn_key = pos.compute_pawn_key();
        pos.nonpawn_key = pos.compute_nonpawn_key();
        let (min_k, maj_k) = pos.compute_minor_major_keys();
        pos.minor_key = min_k;
        pos.major_key = maj_k;
        pos
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut run = 0;
            for f in 0..8 {
                let pc = self.board[make_sq(f, r) as usize];
                if pc == EMPTY {
                    run += 1;
                } else {
                    if run > 0 {
                        s.push_str(&run.to_string());
                        run = 0;
                    }
                    s.push(piece_char(pc));
                }
            }
            if run > 0 {
                s.push_str(&run.to_string());
            }
            if r > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(if self.stm == Color::White { 'w' } else { 'b' });
        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else if self.chess960 {
            if self.castling & CASTLE_WK != 0 {
                s.push((b'A' + file_of(self.castle_rook[0][0])) as char);
            }
            if self.castling & CASTLE_WQ != 0 {
                s.push((b'A' + file_of(self.castle_rook[0][1])) as char);
            }
            if self.castling & CASTLE_BK != 0 {
                s.push((b'a' + file_of(self.castle_rook[1][0])) as char);
            }
            if self.castling & CASTLE_BQ != 0 {
                s.push((b'a' + file_of(self.castle_rook[1][1])) as char);
            }
        } else {
            if self.castling & CASTLE_WK != 0 {
                s.push('K');
            }
            if self.castling & CASTLE_WQ != 0 {
                s.push('Q');
            }
            if self.castling & CASTLE_BK != 0 {
                s.push('k');
            }
            if self.castling & CASTLE_BQ != 0 {
                s.push('q');
            }
        }
        s.push(' ');
        match self.ep {
            Some(e) => s.push_str(&square_name(e)),
            None => s.push('-'),
        }
        s.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        s
    }

    #[inline(always)]
    fn move_piece_z(&mut self, pc: u8, from: u8, to: u8, z: &Zobrist) {
        const MINOR_MASK: [u64; 6] = [0, !0, !0, 0, 0, !0];
        const MAJOR_MASK: [u64; 6] = [0, 0, 0, !0, !0, !0];
        let fb = bb(from) | bb(to);
        let c = piece_color(pc).idx();
        self.bb[pc as usize] ^= fb;
        self.occ[c] ^= fb;
        self.occ[2] ^= fb;
        self.board[from as usize] = EMPTY;
        self.board[to as usize] = pc;
        let pt = piece_type(pc);
        if pt == KING {
            self.king_sq[c] = to;
        }
        let fi = from as usize;
        let ti = to as usize;
        self.zobrist ^= z.psq[pc as usize][fi] ^ z.psq[pc as usize][ti];
        if pt == PAWN {
            self.pawn_key ^= z.pawn_psq[c][fi] ^ z.pawn_psq[c][ti];
        } else {
            let dk = z.nonpawn_psq[pc as usize][fi] ^ z.nonpawn_psq[pc as usize][ti];
            self.nonpawn_key[c] ^= dk;
            self.minor_key ^= dk & MINOR_MASK[pt];
            self.major_key ^= dk & MAJOR_MASK[pt];
        }
    }

    #[inline(always)]
    fn move_piece_nohash(&mut self, pc: u8, from: u8, to: u8) {
        let fb = bb(from) | bb(to);
        let c = piece_color(pc).idx();
        self.bb[pc as usize] ^= fb;
        self.occ[c] ^= fb;
        self.occ[2] ^= fb;
        self.board[from as usize] = EMPTY;
        self.board[to as usize] = pc;
        if piece_type(pc) == KING {
            self.king_sq[c] = to;
        }
    }

    #[inline]
    pub fn put_piece(&mut self, pc: u8, s: u8) {
        self.put_piece_z(pc, s, zobrist());
    }

    #[inline(always)]
    fn put_piece_z(&mut self, pc: u8, s: u8, z: &Zobrist) {
        const MINOR_MASK: [u64; 6] = [0, !0, !0, 0, 0, !0];
        const MAJOR_MASK: [u64; 6] = [0, 0, 0, !0, !0, !0];
        let b = bb(s);
        self.bb[pc as usize] |= b;
        self.board[s as usize] = pc;
        let c = piece_color(pc).idx();
        self.occ[c] |= b;
        self.occ[2] |= b;
        let pt = piece_type(pc);
        if pt == KING {
            self.king_sq[c] = s;
        }
        self.zobrist ^= z.psq[pc as usize][s as usize];
        if pt == PAWN {
            self.pawn_key ^= z.pawn_psq[c][s as usize];
        } else {
            let dk = z.nonpawn_psq[pc as usize][s as usize];
            self.nonpawn_key[c] ^= dk;
            self.minor_key ^= dk & MINOR_MASK[pt];
            self.major_key ^= dk & MAJOR_MASK[pt];
        }
    }

    #[inline(always)]
    fn put_piece_nohash(&mut self, pc: u8, s: u8) {
        let b = bb(s);
        self.bb[pc as usize] |= b;
        self.board[s as usize] = pc;
        let c = piece_color(pc).idx();
        self.occ[c] |= b;
        self.occ[2] |= b;
        if piece_type(pc) == KING {
            self.king_sq[c] = s;
        }
    }

    #[inline]
    pub fn remove_piece(&mut self, pc: u8, s: u8) {
        self.remove_piece_z(pc, s, zobrist());
    }

    #[inline(always)]
    fn remove_piece_z(&mut self, pc: u8, s: u8, z: &Zobrist) {
        const MINOR_MASK: [u64; 6] = [0, !0, !0, 0, 0, !0];
        const MAJOR_MASK: [u64; 6] = [0, 0, 0, !0, !0, !0];
        let b = bb(s);
        self.bb[pc as usize] &= !b;
        self.board[s as usize] = EMPTY;
        let c = piece_color(pc).idx();
        self.occ[c] &= !b;
        self.occ[2] &= !b;
        self.zobrist ^= z.psq[pc as usize][s as usize];
        let pt = piece_type(pc);
        if pt == PAWN {
            self.pawn_key ^= z.pawn_psq[c][s as usize];
        } else {
            let dk = z.nonpawn_psq[pc as usize][s as usize];
            self.nonpawn_key[c] ^= dk;
            self.minor_key ^= dk & MINOR_MASK[pt];
            self.major_key ^= dk & MAJOR_MASK[pt];
        }
    }

    #[inline(always)]
    fn remove_piece_nohash(&mut self, pc: u8, s: u8) {
        let b = bb(s);
        self.bb[pc as usize] &= !b;
        self.board[s as usize] = EMPTY;
        let c = piece_color(pc).idx();
        self.occ[c] &= !b;
        self.occ[2] &= !b;
    }

    pub fn compute_zobrist(&self) -> u64 {
        let mut k = 0u64;
        for pc in 0..12 {
            let mut b = self.bb[pc];
            while b != 0 {
                let s = pop_lsb(&mut b);
                k ^= zobrist().psq[pc][s as usize];
            }
        }
        k ^= zobrist().castling[self.castling as usize];
        if let Some(e) = self.ep {
            k ^= zobrist().ep[file_of(e) as usize];
        }
        if self.stm == Color::Black {
            k ^= zobrist().side;
        }
        k
    }

    pub fn compute_pawn_key(&self) -> u64 {
        let mut k = 0u64;
        for c in 0..2 {
            let mut b = self.bb[piece_index(if c == 0 { Color::White } else { Color::Black }, PAWN) as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                k ^= zobrist().pawn_psq[c][s as usize];
            }
        }
        k
    }

    pub fn compute_nonpawn_key(&self) -> [u64; 2] {
        let mut k = [0u64; 2];
        for pc in 0..12u8 {
            if piece_type(pc) == PAWN {
                continue;
            }
            let c = piece_color(pc).idx();
            let mut b = self.bb[pc as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                k[c] ^= zobrist().nonpawn_psq[pc as usize][s as usize];
            }
        }
        k
    }

    pub fn compute_minor_major_keys(&self) -> (u64, u64) {
        let mut min_k = 0u64;
        let mut maj_k = 0u64;
        for pc in 0..12u8 {
            let pt = piece_type(pc);
            if pt == PAWN {
                continue;
            }
            let mut b = self.bb[pc as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                let dk = zobrist().nonpawn_psq[pc as usize][s as usize];
                if pt == KNIGHT || pt == BISHOP || pt == KING {
                    min_k ^= dk;
                }
                if pt == ROOK || pt == QUEEN || pt == KING {
                    maj_k ^= dk;
                }
            }
        }
        (min_k, maj_k)
    }
    #[inline]
    pub fn is_attacked_occ(&self, s: u8, by: Color, occ: Bitboard) -> bool {
        let b = by.idx();
        let t = tables();
        let m = self.magics;
        if t.pawn[b ^ 1][s as usize] & self.bb[piece_index(by, PAWN) as usize] != 0 {
            return true;
        }
        if t.knight[s as usize] & self.bb[piece_index(by, KNIGHT) as usize] != 0 {
            return true;
        }
        if t.king[s as usize] & self.bb[piece_index(by, KING) as usize] != 0 {
            return true;
        }
        let diag = (self.bb[piece_index(by, BISHOP) as usize]
            | self.bb[piece_index(by, QUEEN) as usize])
            & t.bishop_rays[s as usize];
        if diag != 0 && m.bishop_attacks(s, occ) & diag != 0 {
            return true;
        }
        let line = (self.bb[piece_index(by, ROOK) as usize]
            | self.bb[piece_index(by, QUEEN) as usize])
            & t.rook_rays[s as usize];
        if line != 0 && m.rook_attacks(s, occ) & line != 0 {
            return true;
        }
        false
    }

    /// Is `s` attacked by any piece of colour `by`?
    #[inline]
    pub fn is_attacked(&self, s: u8, by: Color) -> bool {
        self.is_attacked_occ(s, by, self.occ[2])
    }

    /// Bitboard of pieces of colour `by` attacking square `s` under occupancy `occ`.
    #[inline]
    pub fn attackers_to_color(&self, s: u8, by: Color, occ: Bitboard) -> Bitboard {
        let b = by.idx();
        let t = tables();
        let m = self.magics;
        let diag = (self.bb[piece_index(by, BISHOP) as usize]
            | self.bb[piece_index(by, QUEEN) as usize])
            & t.bishop_rays[s as usize];
        let line = (self.bb[piece_index(by, ROOK) as usize]
            | self.bb[piece_index(by, QUEEN) as usize])
            & t.rook_rays[s as usize];
        (t.pawn[b ^ 1][s as usize] & self.bb[piece_index(by, PAWN) as usize])
            | (t.knight[s as usize] & self.bb[piece_index(by, KNIGHT) as usize])
            | (t.king[s as usize] & self.bb[piece_index(by, KING) as usize])
            | (if diag != 0 { m.bishop_attacks(s, occ) & diag } else { 0 })
            | (if line != 0 { m.rook_attacks(s, occ) & line } else { 0 })
    }

    /// All pieces (of either colour) that are the sole blocker between
    /// `king_sq[c]` and an enemy slider. Mask with `occ[c]` for pinned pieces,
    /// or call on `stm.flip()` and mask with `occ[stm]` for discovered-check
    /// candidates.
    #[inline]
    pub fn blockers_for_king(&self, c: Color) -> Bitboard {
        let ksq = self.king_sq[c.idx()] as usize;
        debug_assert!(ksq < 64);
        let them = c.flip();
        let t = tables();
        let diag = self.bb[piece_index(them, BISHOP) as usize]
            | self.bb[piece_index(them, QUEEN) as usize];
        let line = self.bb[piece_index(them, ROOK) as usize]
            | self.bb[piece_index(them, QUEEN) as usize];
        let (br, rr, btw_row) = unsafe {
            (
                *t.bishop_rays.get_unchecked(ksq),
                *t.rook_rays.get_unchecked(ksq),
                t.between.get_unchecked(ksq),
            )
        };
        let mut snipers = (br & diag) | (rr & line);
        let occ = self.occ[2];
        let mut blockers = 0u64;
        while snipers != 0 {
            let s = pop_lsb(&mut snipers) as usize;
            let b = unsafe { *btw_row.get_unchecked(s) } & occ;
            if b != 0 && (b & (b - 1)) == 0 {
                blockers |= b;
            }
        }
        blockers
    }

    #[cold]
    fn is_legal_ep(&self, from: u8, to: u8, in_check: bool) -> bool {
        let us = self.stm;
        let them = us.flip();
        let ksq = self.king_sq[us.idx()];
        debug_assert!(ksq < 64);
        let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
        let occ = (self.occ[2] ^ bb(from) ^ bb(cap_sq)) | bb(to);
        let mag = self.magics;
        let diag = self.bb[piece_index(them, BISHOP) as usize]
            | self.bb[piece_index(them, QUEEN) as usize];
        let line = self.bb[piece_index(them, ROOK) as usize]
            | self.bb[piece_index(them, QUEEN) as usize];
        if (diag != 0 && (mag.bishop_attacks(ksq, occ) & diag) != 0)
            || (line != 0 && (mag.rook_attacks(ksq, occ) & line) != 0)
        {
            return false;
        }
        if !in_check {
            return true;
        }
        let t = tables();
        let pawns = self.bb[piece_index(them, PAWN) as usize] ^ bb(cap_sq);
        if (unsafe { *t.pawn[us.idx()].get_unchecked(ksq as usize) } & pawns) != 0 {
            return false;
        }
        (unsafe { *t.knight.get_unchecked(ksq as usize) }
            & self.bb[piece_index(them, KNIGHT) as usize])
            == 0
    }

    #[inline(never)]
    fn is_legal_slow(&self, pinned: Bitboard, in_check: bool, from: u8, to: u8, flag: u16, ksq: u8) -> bool {
        if flag == FLAG_EP {
            return self.is_legal_ep(from, to, in_check);
        }
        if flag == FLAG_CASTLE {
            return true;
        }
        let them = self.stm.flip();
        if from == ksq {
            return !self.is_attacked_occ(to, them, self.occ[2] ^ bb(ksq));
        }
        // Must be `in_check` here.
        if (pinned & bb(from)) != 0 {
            return false;
        }
        let checkers = self.attackers_to_color(ksq, them, self.occ[2]);
        if (checkers & (checkers - 1)) != 0 {
            return false;
        }
        let ck = checkers.trailing_zeros() as usize;
        debug_assert!(ksq < 64 && ck < 64);
        unsafe {
            ((*tables().between.get_unchecked(ksq as usize).get_unchecked(ck) | bb(ck as u8))
                & bb(to))
                != 0
        }
    }

    /// Fast O(1) legality check for a pseudo-legal move `m` before `make_move`,
    /// using precomputed `pinned = self.blockers_for_king(self.stm) & self.occ[self.stm.idx()]`.
    #[inline(always)]
    pub fn is_legal_fast(&self, m: Move, pinned: Bitboard, in_check: bool) -> bool {
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let ksq = self.king_sq[self.stm.idx()];
        debug_assert!(ksq < 64);

        if !in_check && from != ksq && flag < FLAG_EP {
            return (pinned & bb(from)) == 0
                || unsafe {
                    (*tables()
                        .line
                        .get_unchecked(ksq as usize)
                        .get_unchecked(from as usize)
                        & bb(to))
                        != 0
                };
        }
        self.is_legal_slow(pinned, in_check, from, to, flag, ksq)
    }

    /// Fast check detection using precomputed `check_sq = self.check_squares()`
    /// and `dc = self.blockers_for_king(self.stm.flip()) & self.occ[self.stm.idx()]`.
    #[inline(always)]
    pub fn gives_check_fast(&self, m: Move, check_sq: &[Bitboard; 6], dc: Bitboard) -> bool {
        if m.flag() != FLAG_NORMAL {
            return self.gives_check(m);
        }
        let from = m.from();
        let to = m.to();
        let pc = self.board[from as usize];
        debug_assert!(pc < EMPTY);
        let pt = piece_type(pc);
        if (unsafe { *check_sq.get_unchecked(pt) } & bb(to)) != 0 {
            return true;
        }
        if (dc & bb(from)) != 0 {
            let ek = self.king_sq[self.stm.flip().idx()] as usize;
            debug_assert!(ek < 64);
            return unsafe {
                (*tables().line.get_unchecked(ek).get_unchecked(from as usize) & bb(to)) == 0
            };
        }
        false
    }

    #[inline]
    pub fn in_check(&self, c: Color) -> bool {
        self.is_attacked(self.king_sq[c.idx()], c.flip())
    }

    /// Exact bitboard check-detection for a pseudo-legal move `m` without
    /// calling `make_move`/`unmake_move`. Handles direct checks, discovered
    /// checks, promotions, en-passant discovered checks, and castling rook checks.
    pub fn gives_check(&self, m: Move) -> bool {
        let us = self.stm;
        let them = us.flip();
        let enemy_king = self.king_sq[them.idx()];
        let from = m.from();
        let to = m.to();
        let pc = self.board[from as usize];
        let pt = if m.is_promo() {
            m.promo_pt()
        } else {
            piece_type(pc)
        };
        let tabs = tables();
        let mag = self.magics;

        let (occ, r_from_mask) = if m.is_castle() {
            let (rf, rt) = self.castle_rooks_for(us, to);
            let occ_after = (self.occ[2] ^ bb(from) ^ bb(rf)) | bb(to) | bb(rt);
            if mag.rook_attacks(enemy_king, occ_after) & bb(rt) != 0 {
                return true;
            }
            (occ_after, bb(rf))
        } else {
            let mut o = (self.occ[2] ^ bb(from)) | bb(to);
            if m.is_ep() {
                o ^= bb(to ^ 8);
            }
            (o, 0u64)
        };

        // 1. Direct check by the moved / promoted piece on `to`.
        let direct = match pt {
            PAWN => (tabs.pawn[them.idx()][enemy_king as usize] & bb(to)) != 0,
            KNIGHT => (tabs.knight[enemy_king as usize] & bb(to)) != 0,
            BISHOP => (mag.bishop_attacks(enemy_king, occ) & bb(to)) != 0,
            ROOK => (mag.rook_attacks(enemy_king, occ) & bb(to)) != 0,
            QUEEN => (mag.queen_attacks(enemy_king, occ) & bb(to)) != 0,
            _ => false,
        };
        if direct {
            return true;
        }

        // 2. Discovered check from our sliders after `from` (and ep pawn) vacated.
        let excl = !(bb(from) | r_from_mask);
        let diag = (self.bb[piece_index(us, BISHOP) as usize]
            | self.bb[piece_index(us, QUEEN) as usize])
            & excl;
        if diag != 0 && (mag.bishop_attacks(enemy_king, occ) & diag) != 0 {
            return true;
        }
        let line = (self.bb[piece_index(us, ROOK) as usize]
            | self.bb[piece_index(us, QUEEN) as usize])
            & excl;
        line != 0 && (mag.rook_attacks(enemy_king, occ) & line) != 0
    }

    /// Opponent attack bitboards tiered by attacker value:
    /// `(by_pawn, by_minor_or_less, by_rook_or_less)` for threat-aware
    /// quiet move ordering and LMR.
    #[inline]
    pub fn opponent_threats(&self) -> (Bitboard, Bitboard, Bitboard) {
        let them = self.stm.flip();
        let pawns = self.bb[piece_index(them, PAWN) as usize];
        let by_pawn = if them == Color::White {
            ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9)
        } else {
            ((pawns & !FILE_H) >> 7) | ((pawns & !FILE_A) >> 9)
        };
        let tabs = tables();
        let mag = self.magics;
        let occ = self.occ[2];

        let mut by_minor = by_pawn;
        let mut knights = self.bb[piece_index(them, KNIGHT) as usize];
        while knights != 0 {
            by_minor |= tabs.knight[pop_lsb(&mut knights) as usize];
        }
        let mut bishops = self.bb[piece_index(them, BISHOP) as usize];
        while bishops != 0 {
            by_minor |= mag.bishop_attacks(pop_lsb(&mut bishops), occ);
        }

        let mut by_rook = by_minor;
        let mut rooks = self.bb[piece_index(them, ROOK) as usize];
        while rooks != 0 {
            by_rook |= mag.rook_attacks(pop_lsb(&mut rooks), occ);
        }

        (by_pawn, by_minor, by_rook)
    }

    /// Direct-check destination squares for each piece type of `self.stm`
    /// against the opponent king.
    #[inline]
    pub fn check_squares(&self) -> [Bitboard; 6] {
        let us = self.stm;
        let them = us.flip();
        let ksq = self.king_sq[them.idx()];
        let tabs = tables();
        let p = tabs.pawn[them.idx()][ksq as usize];
        let n = tabs.knight[ksq as usize];
        let q = self.bb[piece_index(us, QUEEN) as usize];
        let has_diag = (self.bb[piece_index(us, BISHOP) as usize] | q) != 0;
        let has_line = (self.bb[piece_index(us, ROOK) as usize] | q) != 0;
        let (b, r) = if has_diag || has_line {
            let mag = self.magics;
            let occ = self.occ[2];
            (
                if has_diag { mag.bishop_attacks(ksq, occ) } else { 0 },
                if has_line { mag.rook_attacks(ksq, occ) } else { 0 },
            )
        } else {
            (0, 0)
        };
        [p, n, b, r, b | r, 0]
    }

    /// Bitboard of all pieces (both colours) attacking `s` under occupancy `occ`.
    #[inline]
    pub fn attackers_to(&self, s: u8, occ: Bitboard) -> Bitboard {
        let wp = self.bb[piece_index(Color::White, PAWN) as usize];
        let bp = self.bb[piece_index(Color::Black, PAWN) as usize];
        let knights = self.bb[piece_index(Color::White, KNIGHT) as usize]
            | self.bb[piece_index(Color::Black, KNIGHT) as usize];
        let kings = self.bb[piece_index(Color::White, KING) as usize]
            | self.bb[piece_index(Color::Black, KING) as usize];
        let bq = self.bb[piece_index(Color::White, BISHOP) as usize]
            | self.bb[piece_index(Color::Black, BISHOP) as usize]
            | self.bb[piece_index(Color::White, QUEEN) as usize]
            | self.bb[piece_index(Color::Black, QUEEN) as usize];
        let rq = self.bb[piece_index(Color::White, ROOK) as usize]
            | self.bb[piece_index(Color::Black, ROOK) as usize]
            | self.bb[piece_index(Color::White, QUEEN) as usize]
            | self.bb[piece_index(Color::Black, QUEEN) as usize];
        let t = tables();
        let m = self.magics;
        let bq_r = bq & t.bishop_rays[s as usize];
        let rq_r = rq & t.rook_rays[s as usize];

        (t.pawn[Color::Black.idx()][s as usize] & wp)
            | (t.pawn[Color::White.idx()][s as usize] & bp)
            | (t.knight[s as usize] & knights)
            | (t.king[s as usize] & kings)
            | (if bq_r != 0 { m.bishop_attacks(s, occ) & bq_r } else { 0 })
            | (if rq_r != 0 { m.rook_attacks(s, occ) & rq_r } else { 0 })
    }

    /// Static Exchange Evaluation: returns true if the exchange on `m.to()` has
    /// net material gain >= `threshold` (in centipawns).
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const PIECE_VAL: [i32; 16] = [
            100, 320, 330, 500, 900, 20_000, 100, 320, 330, 500, 900, 20_000, 0, 0, 0, 0,
        ];

        let from = m.from() as usize;
        let to = m.to() as usize;
        let flag = m.flag();

        let (victim_val, is_ep) = if flag == FLAG_EP {
            (100, true)
        } else {
            (PIECE_VAL[(self.board[to] & 15) as usize], false)
        };

        let mut swap = victim_val - threshold;
        let next_val = if flag == FLAG_PROMO {
            let pval = PIECE_VAL[m.promo_pt()];
            swap += pval - 100;
            if swap < 0 {
                return false;
            }
            pval
        } else {
            if swap < 0 {
                return false;
            }
            PIECE_VAL[(self.board[from] & 15) as usize]
        };
        swap = next_val - swap;
        if swap <= 0 {
            return true;
        }

        let mut occ = (self.occ[2] ^ bb(from as u8)) & !bb(to as u8);
        if is_ep {
            occ ^= bb((to ^ 8) as u8);
        }

        let us = self.stm;
        let opp = us.flip();
        let opp_base = opp.idx() * 6;
        let t = tables();

        // Lazy early exits: check opponent attackers cheapest-first before
        // touching any of `us`'s bitboards or computing unnecessary magic lookups.
        let opp_pawns = t.pawn[us.idx()][to] & self.bb[opp_base + PAWN] & occ;
        if opp_pawns != 0 && swap > 100 {
            return false;
        }
        let opp_knights = t.knight[to] & self.bb[opp_base + KNIGHT] & occ;
        if opp_pawns == 0 && opp_knights != 0 && swap > 320 {
            return false;
        }

        let mag = self.magics;
        let opp_b = self.bb[opp_base + BISHOP] & occ;
        let opp_r = self.bb[opp_base + ROOK] & occ;
        let opp_q = self.bb[opp_base + QUEEN] & occ;
        let opp_bq_rays = (opp_b | opp_q) & t.bishop_rays[to];
        let opp_rq_rays = (opp_r | opp_q) & t.rook_rays[to];

        let mut b_computed = false;
        let mut b_att = 0u64;
        let mut opp_diag_att = 0u64;
        if opp_bq_rays != 0 {
            b_att = mag.bishop_attacks(to as u8, occ);
            b_computed = true;
            opp_diag_att = b_att & opp_bq_rays;
            if opp_pawns == 0 && opp_knights == 0 && (opp_diag_att & opp_b) != 0 && swap > 330 {
                return false;
            }
        }
        let mut r_computed = false;
        let mut r_att = 0u64;
        let mut opp_line_att = 0u64;
        if opp_rq_rays != 0 {
            r_att = mag.rook_attacks(to as u8, occ);
            r_computed = true;
            opp_line_att = r_att & opp_rq_rays;
            if opp_pawns == 0
                && opp_knights == 0
                && (opp_diag_att & opp_b) == 0
                && (opp_line_att & opp_r) != 0
                && swap > 500
            {
                return false;
            }
        }
        let opp_king_att = t.king[to] & self.bb[opp_base + KING] & occ;
        let opp_att = opp_pawns | opp_knights | opp_diag_att | opp_line_att | opp_king_att;
        if opp_att == 0 {
            return true;
        }
        if opp_pawns == 0
            && opp_knights == 0
            && (opp_diag_att & opp_b) == 0
            && (opp_line_att & opp_r) == 0
            && ((opp_diag_att | opp_line_att) & opp_q) != 0
            && swap > 900
        {
            return false;
        }

        // Opponent has at least one viable recapture: now add `us`'s attackers,
        // reusing any bishop/rook magic lookups already computed above.
        let us_base = us.idx() * 6;
        let us_q = self.bb[us_base + QUEEN] & occ;
        let us_bq_rays = ((self.bb[us_base + BISHOP] & occ) | us_q) & t.bishop_rays[to];
        let us_rq_rays = ((self.bb[us_base + ROOK] & occ) | us_q) & t.rook_rays[to];
        let bq_rays = opp_bq_rays | us_bq_rays;
        let rq_rays = opp_rq_rays | us_rq_rays;
        let us_diag_att = if us_bq_rays != 0 {
            if !b_computed {
                b_att = mag.bishop_attacks(to as u8, occ);
            }
            b_att & us_bq_rays
        } else {
            0
        };
        let us_line_att = if us_rq_rays != 0 {
            if !r_computed {
                r_att = mag.rook_attacks(to as u8, occ);
            }
            r_att & us_rq_rays
        } else {
            0
        };
        let us_att = ((t.pawn[opp.idx()][to] & self.bb[us_base + PAWN])
            | (t.knight[to] & self.bb[us_base + KNIGHT])
            | (t.king[to] & self.bb[us_base + KING]))
            & occ;
        let mut attackers = opp_att | us_att | us_diag_att | us_line_att;

        let mut stm = us;
        let mut res = 1i32;

        loop {
            stm = stm.flip();
            let occ_stm = self.occ[stm.idx()];
            let stm_att = attackers & occ_stm;
            if stm_att == 0 {
                break;
            }

            let base_pc = stm.idx() * 6;
            let p = stm_att & self.bb[base_pc + PAWN];
            if p != 0 {
                res ^= 1;
                swap = 100 - swap;
                if swap < res {
                    break;
                }
                let sq_bb = p & p.wrapping_neg();
                occ ^= sq_bb;
                attackers ^= sq_bb;
                let rem = bq_rays & occ & !attackers;
                if rem != 0 {
                    attackers |= mag.bishop_attacks(to as u8, occ) & rem;
                }
                continue;
            }
            let n = stm_att & self.bb[base_pc + KNIGHT];
            if n != 0 {
                res ^= 1;
                swap = 320 - swap;
                if swap < res {
                    break;
                }
                let sq_bb = n & n.wrapping_neg();
                occ ^= sq_bb;
                attackers ^= sq_bb;
                continue;
            }
            let b = stm_att & self.bb[base_pc + BISHOP];
            if b != 0 {
                res ^= 1;
                swap = 330 - swap;
                if swap < res {
                    break;
                }
                let sq_bb = b & b.wrapping_neg();
                occ ^= sq_bb;
                attackers ^= sq_bb;
                let rem = bq_rays & occ & !attackers;
                if rem != 0 {
                    attackers |= mag.bishop_attacks(to as u8, occ) & rem;
                }
                continue;
            }
            let r = stm_att & self.bb[base_pc + ROOK];
            if r != 0 {
                res ^= 1;
                swap = 500 - swap;
                if swap < res {
                    break;
                }
                let sq_bb = r & r.wrapping_neg();
                occ ^= sq_bb;
                attackers ^= sq_bb;
                let rem = rq_rays & occ & !attackers;
                if rem != 0 {
                    attackers |= mag.rook_attacks(to as u8, occ) & rem;
                }
                continue;
            }
            let q = stm_att & self.bb[base_pc + QUEEN];
            if q != 0 {
                res ^= 1;
                swap = 900 - swap;
                if swap < res {
                    break;
                }
                let sq_bb = q & q.wrapping_neg();
                occ ^= sq_bb;
                attackers ^= sq_bb;
                let rem_b = bq_rays & occ & !attackers;
                if rem_b != 0 {
                    attackers |= mag.bishop_attacks(to as u8, occ) & rem_b;
                }
                let rem_r = rq_rays & occ & !attackers;
                if rem_r != 0 {
                    attackers |= mag.rook_attacks(to as u8, occ) & rem_r;
                }
                continue;
            }
            // Only king left: if opponent still has an attacker,
            // capturing with the king is illegal, so flip back.
            if (attackers & !occ_stm) != 0 {
                return res != 0;
            }
            return (res ^ 1) != 0;
        }

        res != 0
    }

    #[inline]
    pub fn castle_rook_sq(&self, us: Color, kingside: bool) -> u8 {
        self.castle_rook[us.idx()][if kingside { 0 } else { 1 }]
    }

    #[inline]
    pub fn castle_dests(us: Color, kingside: bool) -> (u8, u8) {
        match (us, kingside) {
            (Color::White, true) => (6, 5),    // g1, f1
            (Color::White, false) => (2, 3),   // c1, d1
            (Color::Black, true) => (62, 61),  // g8, f8
            (Color::Black, false) => (58, 59), // c8, d8
        }
    }

    #[inline]
    fn castle_rooks_for(&self, us: Color, to: u8) -> (u8, u8) {
        let kingside = to == 6 || to == 62;
        let rf = self.castle_rook_sq(us, kingside);
        let (_, rt) = Self::castle_dests(us, kingside);
        (rf, rt)
    }

    /// Full castling legality check for both standard chess and Chess960
    /// (including empty king/rook paths, no check on king transit squares,
    /// and Chess960 pinned-castling-rook check on the final king square).
    #[inline]
    pub fn can_castle(&self, us: Color, kingside: bool) -> bool {
        let right = match (us, kingside) {
            (Color::White, true) => CASTLE_WK,
            (Color::White, false) => CASTLE_WQ,
            (Color::Black, true) => CASTLE_BK,
            (Color::Black, false) => CASTLE_BQ,
        };
        if self.castling & right == 0 {
            return false;
        }
        let k_from = self.king_sq[us.idx()];
        let r_from = self.castle_rook_sq(us, kingside);
        if r_from >= 64 {
            return false;
        }
        let (k_to, r_to) = Self::castle_dests(us, kingside);
        let t = tables();

        let path = unsafe {
            *t.between
                .get_unchecked(k_from as usize)
                .get_unchecked(k_to as usize)
                | *t.between
                    .get_unchecked(r_from as usize)
                    .get_unchecked(r_to as usize)
        } | bb(k_to)
            | bb(r_to);
        let occ_without_kr = self.occ[2] ^ bb(k_from) ^ bb(r_from);
        if (path & occ_without_kr) != 0 {
            return false;
        }

        let them = us.flip();
        let lo = k_from.min(k_to);
        let hi = k_from.max(k_to);
        for sq in lo..=hi {
            if self.is_attacked(sq, them) {
                return false;
            }
        }
        // Final king safety after king vacates `k_from` and rook moves `r_from -> r_to`
        // (catches Chess960 pinned castling rook, e.g. `rR1K4`).
        let occ_after = occ_without_kr | bb(r_to);
        !self.is_attacked_occ(k_to, them, occ_after)
    }

    /// Fast speculative child Zobrist key for early TT prefetching before
    /// `gives_check_fast` / `make_move` (exact for ~98% of moves; rare castling /
    /// EP / promo / castling-rights transitions remain harmless prefetch hints).
    #[inline(always)]
    pub fn key_after(&self, m: Move) -> u64 {
        let z = zobrist();
        let from = m.from() as usize;
        let to = m.to() as usize;
        let pc = self.board[from] as usize;
        let cap = self.board[to] as usize;
        let mut k = self.zobrist ^ z.side;
        if pc < PIECE_NB {
            unsafe {
                let row = z.psq.get_unchecked(pc);
                k ^= *row.get_unchecked(from) ^ *row.get_unchecked(to);
            }
        }
        if cap < PIECE_NB {
            unsafe {
                k ^= *z.psq.get_unchecked(cap).get_unchecked(to);
            }
        }
        if let Some(ep) = self.ep {
            k ^= z.ep[file_of(ep) as usize];
        }
        k
    }

    #[inline(always)]
    pub fn key_after_null(&self) -> u64 {
        let z = zobrist();
        let mut k = self.zobrist ^ z.side;
        if let Some(ep) = self.ep {
            k ^= z.ep[file_of(ep) as usize];
        }
        k
    }

    #[cold]
    fn make_move_special(&mut self, m: Move) {
        let us = self.stm;
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let pc = self.board[from as usize];
        debug_assert!(
            pc != EMPTY,
            "move {} starts on an empty square; fen={}",
            m.to_uci(),
            self.fen()
        );
        let cap_sq = if flag == FLAG_EP {
            if us == Color::White {
                to - 8
            } else {
                to + 8
            }
        } else {
            to
        };
        let captured = if flag == FLAG_CASTLE {
            EMPTY
        } else {
            self.board[cap_sq as usize]
        };

        let king_moved = piece_type(pc) == KING && from != to;

        self.history.push(State {
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            zobrist: self.zobrist,
            pawn_key: self.pawn_key,
            nonpawn_key: self.nonpawn_key,
            minor_key: self.minor_key,
            major_key: self.major_key,
            captured,
        });

        let z = zobrist();
        if let Some(e) = self.ep {
            self.zobrist ^= z.ep[file_of(e) as usize];
        }
        self.ep = None;

        let mut changes = [(EMPTY, 0u8, false); 4];
        let mut nch = 0usize;
        if flag == FLAG_CASTLE {
            let (rf, rt) = self.castle_rooks_for(us, to);
            let rook = piece_index(us, ROOK);
            // Remove both king and rook before placing both (handles Chess960 overlaps).
            self.remove_piece_z(pc, from, z);
            self.remove_piece_z(rook, rf, z);
            self.put_piece_z(pc, to, z);
            self.put_piece_z(rook, rt, z);
            if from != to {
                changes[nch] = (pc, from, false);
                nch += 1;
                changes[nch] = (pc, to, true);
                nch += 1;
            }
            if rf != rt {
                changes[nch] = (rook, rf, false);
                nch += 1;
                changes[nch] = (rook, rt, true);
                nch += 1;
            }
        } else {
            if captured != EMPTY {
                self.remove_piece_z(captured, cap_sq, z);
                changes[nch] = (captured, cap_sq, false);
                nch += 1;
            }
            changes[nch] = (pc, from, false);
            nch += 1;
            if flag == FLAG_PROMO {
                let placed = piece_index(us, m.promo_pt());
                self.remove_piece_z(pc, from, z);
                self.put_piece_z(placed, to, z);
                changes[nch] = (placed, to, true);
            } else {
                self.move_piece_z(pc, from, to, z);
                changes[nch] = (pc, to, true);
            }
            nch += 1;
        }

        if self.castling != 0 {
            let new_c = self.castling
                & self.castling_mask[from as usize]
                & self.castling_mask[to as usize];
            if new_c != self.castling {
                self.zobrist ^= z.castling[self.castling as usize] ^ z.castling[new_c as usize];
                self.castling = new_c;
            }
        }

        if piece_type(pc) == PAWN || captured != EMPTY {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }
        if us == Color::Black {
            self.fullmove += 1;
        }
        self.stm = us.flip();
        self.zobrist ^= z.side;

        crate::nnue::record_move(
            self,
            &changes[..nch],
            if king_moved {
                Some(piece_color(pc).idx())
            } else {
                None
            },
        );
        #[cfg(feature = "eval-sf18")]
        if crate::sf18::is_enabled() {
            crate::sf18::record_move(self, &changes[..nch]);
        }

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                self.zobrist,
                self.compute_zobrist(),
                "zobrist desync after make {}",
                m.to_uci()
            );
            self.verify_pieces(m.to_uci(), "make");
        }
    }

    #[cold]
    fn make_move_normal_slow(&mut self, m: Move) {
        self.make_move_normal_impl::<false>(m);
    }

    pub fn make_move(&mut self, m: Move) {
        if m.flag() != FLAG_NORMAL {
            self.make_move_special(m);
            return;
        }
        let len = self.history.len();
        #[cfg(not(feature = "eval-sf18"))]
        let fast = len < self.history.capacity()
            && crate::v5::is_enabled()
            && len + 1 < self.nnue_dirty.len();
        #[cfg(feature = "eval-sf18")]
        let fast = false;
        if !fast {
            self.make_move_normal_slow(m);
            return;
        }
        self.make_move_normal_impl::<true>(m);
    }

    #[inline(always)]
    fn make_move_normal_impl<const FAST: bool>(&mut self, m: Move) {
        const MINOR_BITS: u32 = (1 << KNIGHT) | (1 << BISHOP) | (1 << KING);
        const MAJOR_BITS: u32 = (1 << ROOK) | (1 << QUEEN) | (1 << KING);

        let us = self.stm;
        let us_idx = us.idx();
        let opp_idx = us_idx ^ 1;
        let from = m.from() as usize;
        let to = m.to() as usize;
        let pc = self.board[from];
        debug_assert!(
            pc < EMPTY,
            "move {} starts on an empty square; fen={}",
            m.to_uci(),
            self.fen()
        );
        let captured = self.board[to];
        debug_assert!(captured <= EMPTY);

        let old_castling = self.castling;
        let old_ep = self.ep;
        let old_halfmove = self.halfmove;
        let mut zk = self.zobrist;
        let mut pk = self.pawn_key;
        let mut npk = self.nonpawn_key;
        let mut mink = self.minor_key;
        let mut majk = self.major_key;

        let st = State {
            castling: old_castling,
            ep: old_ep,
            halfmove: old_halfmove,
            zobrist: zk,
            pawn_key: pk,
            nonpawn_key: npk,
            minor_key: mink,
            major_key: majk,
            captured,
        };
        let ply = if FAST {
            let old_len = self.history.len();
            debug_assert!(old_len < self.history.capacity());
            // SAFETY: `FAST` verified `old_len < self.history.capacity()`.
            unsafe {
                self.history.as_mut_ptr().add(old_len).write(st);
                self.history.set_len(old_len + 1);
            }
            old_len + 1
        } else {
            self.history.push(st);
            self.history.len()
        };

        let z = zobrist();
        if let Some(e) = old_ep {
            zk ^= z.ep[file_of(e) as usize];
            self.ep = None;
        }

        let from_b = bb(from as u8);
        let to_b = bb(to as u8);
        let fb = from_b | to_b;
        let pc_i = pc as usize;
        let pt = piece_type(pc);

        // SAFETY: `pc < 12`, `captured < 12` when `!= EMPTY`, and `from/to < 64`.
        unsafe {
            if captured != EMPTY {
                let cap_i = captured as usize;
                *self.bb.get_unchecked_mut(cap_i) &= !to_b;
                *self.occ.get_unchecked_mut(opp_idx) &= !to_b;
                self.occ[2] ^= from_b;
                zk ^= *z.psq.get_unchecked(cap_i).get_unchecked(to);
                let cap_pt = piece_type(captured);
                if cap_pt == PAWN {
                    pk ^= *z.pawn_psq.get_unchecked(opp_idx).get_unchecked(to);
                } else {
                    let dk = *z.nonpawn_psq.get_unchecked(cap_i).get_unchecked(to);
                    *npk.get_unchecked_mut(opp_idx) ^= dk;
                    mink ^= dk & (((MINOR_BITS >> cap_pt) & 1) as u64).wrapping_neg();
                    majk ^= dk & (((MAJOR_BITS >> cap_pt) & 1) as u64).wrapping_neg();
                }
            } else {
                self.occ[2] ^= fb;
            }

            *self.bb.get_unchecked_mut(pc_i) ^= fb;
            *self.occ.get_unchecked_mut(us_idx) ^= fb;
            *self.board.get_unchecked_mut(from) = EMPTY;
            *self.board.get_unchecked_mut(to) = pc;

            let psq_row = z.psq.get_unchecked(pc_i);
            zk ^= *psq_row.get_unchecked(from) ^ *psq_row.get_unchecked(to);
            if pt == PAWN {
                let prow = z.pawn_psq.get_unchecked(us_idx);
                pk ^= *prow.get_unchecked(from) ^ *prow.get_unchecked(to);
            } else {
                let nrow = z.nonpawn_psq.get_unchecked(pc_i);
                let dk = *nrow.get_unchecked(from) ^ *nrow.get_unchecked(to);
                *npk.get_unchecked_mut(us_idx) ^= dk;
                mink ^= dk & (((MINOR_BITS >> pt) & 1) as u64).wrapping_neg();
                majk ^= dk & (((MAJOR_BITS >> pt) & 1) as u64).wrapping_neg();
                if pt == KING {
                    *self.king_sq.get_unchecked_mut(us_idx) = to as u8;
                }
            }
        }

        if old_castling != 0 {
            let new_c =
                old_castling & self.castling_mask[from] & self.castling_mask[to];
            if new_c != old_castling {
                debug_assert!(old_castling < 16 && new_c < 16);
                unsafe {
                    zk ^= *z.castling.get_unchecked(old_castling as usize)
                        ^ *z.castling.get_unchecked(new_c as usize);
                }
                self.castling = new_c;
            }
        }

        if captured == EMPTY {
            if pt == PAWN {
                self.halfmove = 0;
                if (to ^ from) == 16 {
                    let eps = ((from + to) >> 1) as usize;
                    debug_assert!(eps < 64);
                    let opp_pawns = self.bb[piece_index(us.flip(), PAWN) as usize];
                    if (unsafe { *tables().pawn[us_idx].get_unchecked(eps) } & opp_pawns) != 0 {
                        self.ep = Some(eps as u8);
                        zk ^= z.ep[file_of(eps as u8) as usize];
                    }
                }
            } else {
                self.halfmove = old_halfmove + 1;
            }
        } else {
            self.halfmove = 0;
        }

        if us == Color::Black {
            self.fullmove += 1;
        }
        self.stm = us.flip();
        self.zobrist = zk ^ z.side;
        self.pawn_key = pk;
        self.nonpawn_key = npk;
        self.minor_key = mink;
        self.major_key = majk;

        if FAST {
            // SAFETY: `FAST` verified `ply < self.nnue_dirty.len()`.
            let d = unsafe { self.nnue_dirty.get_unchecked_mut(ply) };
            if captured != EMPTY {
                d.n = 3;
                d.changes[0] = (captured, to as u8, false);
                d.changes[1] = (pc, from as u8, false);
                d.changes[2] = (pc, to as u8, true);
            } else {
                d.n = 2;
                d.changes[0] = (pc, from as u8, false);
                d.changes[1] = (pc, to as u8, true);
            }
            d.king_moved = [false, false];
            if pt == KING {
                d.king_moved[us_idx] = true;
            }
            d.v5_valid = 0;
        } else {
            self.record_move_fallback(pc, captured, from as u8, to as u8, pt == KING, us_idx);
        }

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                self.zobrist,
                self.compute_zobrist(),
                "zobrist desync after make {}",
                m.to_uci()
            );
            self.verify_pieces(m.to_uci(), "make");
        }
    }

    #[cold]
    fn record_move_fallback(
        &mut self,
        pc: u8,
        captured: u8,
        from: u8,
        to: u8,
        king_moved: bool,
        us_idx: usize,
    ) {
        let km = if king_moved { Some(us_idx) } else { None };
        if captured != EMPTY {
            let changes = [(captured, to, false), (pc, from, false), (pc, to, true)];
            crate::nnue::record_move(self, &changes, km);
            #[cfg(feature = "eval-sf18")]
            if crate::sf18::is_enabled() {
                crate::sf18::record_move(self, &changes);
            }
        } else {
            let changes = [(pc, from, false), (pc, to, true)];
            crate::nnue::record_move(self, &changes, km);
            #[cfg(feature = "eval-sf18")]
            if crate::sf18::is_enabled() {
                crate::sf18::record_move(self, &changes);
            }
        }
    }

    #[cfg(debug_assertions)]
    pub fn verify_pieces(&self, mv: String, phase: &str) {
        for pc in 0..12u8 {
            let mut b = self.bb[pc as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                debug_assert_eq!(
                    self.board[s as usize],
                    pc,
                    "{} {}: bb[{}] has a piece on {} but mailbox holds {}",
                    phase,
                    mv,
                    piece_char(pc),
                    square_name(s),
                    piece_char(self.board[s as usize])
                );
            }
        }
        for s in 0..64u8 {
            let pc = self.board[s as usize];
            if pc != EMPTY {
                debug_assert!(
                    self.bb[pc as usize] & bb(s) != 0,
                    "{} {}: mailbox has {} on {} but bitboard does not",
                    phase,
                    mv,
                    piece_char(pc),
                    square_name(s)
                );
            }
        }
    }

    #[cold]
    fn unmake_move_special(&mut self, m: Move) {
        self.stm = self.stm.flip();
        let us = self.stm;
        let st = self.history.pop().expect("unmake without history");
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        if us == Color::Black {
            self.fullmove -= 1;
        }
        if flag == FLAG_CASTLE {
            let (rf, rt) = self.castle_rooks_for(us, to);
            let king = piece_index(us, KING);
            let rook = piece_index(us, ROOK);
            self.remove_piece_nohash(king, to);
            self.remove_piece_nohash(rook, rt);
            self.put_piece_nohash(king, from);
            self.put_piece_nohash(rook, rf);
        } else if flag == FLAG_PROMO {
            self.remove_piece_nohash(piece_index(us, m.promo_pt()), to);
            self.put_piece_nohash(piece_index(us, PAWN), from);
        } else {
            let pc = self.board[to as usize];
            self.move_piece_nohash(pc, to, from);
        }

        if st.captured != EMPTY {
            let cap_sq = if flag == FLAG_EP {
                if us == Color::White {
                    to - 8
                } else {
                    to + 8
                }
            } else {
                to
            };
            self.put_piece_nohash(st.captured, cap_sq);
        }

        self.castling = st.castling;
        self.ep = st.ep;
        self.halfmove = st.halfmove;
        self.zobrist = st.zobrist;
        self.pawn_key = st.pawn_key;
        self.nonpawn_key = st.nonpawn_key;
        self.minor_key = st.minor_key;
        self.major_key = st.major_key;
        #[cfg(feature = "eval-sf18")]
        crate::sf18::pop(self);

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                self.zobrist,
                self.compute_zobrist(),
                "unmake desync after {}",
                m.to_uci()
            );
            self.verify_pieces(m.to_uci(), "unmake");
        }
    }

    pub fn unmake_move(&mut self, m: Move) {
        if m.flag() != FLAG_NORMAL {
            self.unmake_move_special(m);
            return;
        }
        self.stm = self.stm.flip();
        let us = self.stm;
        let st = self.history.pop().expect("unmake without history");
        if us == Color::Black {
            self.fullmove -= 1;
        }

        let us_idx = us.idx();
        let opp_idx = us_idx ^ 1;
        let from = m.from() as usize;
        let to = m.to() as usize;
        let from_b = bb(from as u8);
        let to_b = bb(to as u8);
        let fb = from_b | to_b;

        // SAFETY: `from/to < 64`, `pc < 12`, and `st.captured < 12` when `!= EMPTY`.
        unsafe {
            let pc = *self.board.get_unchecked(to);
            debug_assert!(pc < EMPTY);
            let pc_i = pc as usize;
            *self.bb.get_unchecked_mut(pc_i) ^= fb;
            *self.occ.get_unchecked_mut(us_idx) ^= fb;
            *self.board.get_unchecked_mut(from) = pc;
            if piece_type(pc) == KING {
                *self.king_sq.get_unchecked_mut(us_idx) = from as u8;
            }
            if st.captured == EMPTY {
                *self.board.get_unchecked_mut(to) = EMPTY;
                self.occ[2] ^= fb;
            } else {
                let cap = st.captured;
                debug_assert!(cap < EMPTY);
                *self.board.get_unchecked_mut(to) = cap;
                *self.bb.get_unchecked_mut(cap as usize) |= to_b;
                *self.occ.get_unchecked_mut(opp_idx) |= to_b;
                self.occ[2] ^= from_b;
            }
        }

        self.castling = st.castling;
        self.ep = st.ep;
        self.halfmove = st.halfmove;
        self.zobrist = st.zobrist;
        self.pawn_key = st.pawn_key;
        self.nonpawn_key = st.nonpawn_key;
        self.minor_key = st.minor_key;
        self.major_key = st.major_key;
        #[cfg(feature = "eval-sf18")]
        crate::sf18::pop(self);

        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                self.zobrist,
                self.compute_zobrist(),
                "unmake desync after {}",
                m.to_uci()
            );
            self.verify_pieces(m.to_uci(), "unmake");
        }
    }

    pub fn pretty(&self) -> String {
        let mut out = String::new();
        for r in (0..8).rev() {
            out.push_str(&format!("{}  ", r + 1));
            for f in 0..8 {
                out.push(piece_char(self.board[make_sq(f, r) as usize]));
                out.push(' ');
            }
            out.push('\n');
        }
        out.push_str("   a b c d e f g h\n");
        out.push_str(&format!("fen: {}\n", self.fen()));
        out.push_str(&format!("key: {:016x}\n", self.zobrist));
        out
    }

    /// Format a move in UCI notation. In Chess960 mode, castling uses
    /// king-from to rook-from (`e1h1`, `b1a1`, etc.); in standard chess,
    /// castling uses king-from to king-to (`e1g1`).
    pub fn format_uci_move(&self, m: Move) -> String {
        if self.chess960 && m.is_castle() {
            let us = if m.to() < 8 {
                Color::White
            } else {
                Color::Black
            };
            let ks = m.to() == 6 || m.to() == 62;
            let rf = self.castle_rook_sq(us, ks);
            if rf < 64 {
                return format!("{}{}", square_name(m.from()), square_name(rf));
            }
        }
        m.to_uci()
    }

    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let mut ml = MoveList::new();
        self.generate_pseudo(&mut ml);
        // Primary match in the active mode's canonical UCI formatting.
        for i in 0..ml.len {
            let m = ml.get(i);
            if self.format_uci_move(m) == s {
                return Some(m);
            }
        }
        // Fallback: accept alternate castling notation (standard `e1g1` in 960
        // or king-to-rook `e1h1` in standard chess).
        for i in 0..ml.len {
            let m = ml.get(i);
            if m.is_castle() {
                if m.to_uci() == s {
                    return Some(m);
                }
                let us = if m.to() < 8 {
                    Color::White
                } else {
                    Color::Black
                };
                let ks = m.to() == 6 || m.to() == 62;
                let rf = self.castle_rook_sq(us, ks);
                if rf < 64 && format!("{}{}", square_name(m.from()), square_name(rf)) == s {
                    return Some(m);
                }
            }
        }
        None
    }

    /// Stockfish-style total material count for WDL calibration:
    /// `pawns + 3*knights + 3*bishops + 5*rooks + 9*queens` (max 78 at startpos).
    #[inline]
    pub fn wdl_material(&self) -> i32 {
        let p = (self.bb[piece_index(Color::White, PAWN) as usize]
            | self.bb[piece_index(Color::Black, PAWN) as usize])
            .count_ones() as i32;
        let n = (self.bb[piece_index(Color::White, KNIGHT) as usize]
            | self.bb[piece_index(Color::Black, KNIGHT) as usize])
            .count_ones() as i32;
        let b = (self.bb[piece_index(Color::White, BISHOP) as usize]
            | self.bb[piece_index(Color::Black, BISHOP) as usize])
            .count_ones() as i32;
        let r = (self.bb[piece_index(Color::White, ROOK) as usize]
            | self.bb[piece_index(Color::Black, ROOK) as usize])
            .count_ones() as i32;
        let q = (self.bb[piece_index(Color::White, QUEEN) as usize]
            | self.bb[piece_index(Color::Black, QUEEN) as usize])
            .count_ones() as i32;
        p + 3 * n + 3 * b + 5 * r + 9 * q
    }

    // ---------------------------------------------------------------- search support

    /// Null move: flip the side to move without touching the pieces.
    pub fn make_null_move(&mut self) {
        self.history.push(State {
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            zobrist: self.zobrist,
            pawn_key: self.pawn_key,
            nonpawn_key: self.nonpawn_key,
            minor_key: self.minor_key,
            major_key: self.major_key,
            captured: EMPTY,
        });
        // A null move moves no pieces: record an empty delta so the lazy
        // accumulator for this ply is a plain copy of its parent's.
        crate::nnue::record_move(self, &[], None);
        if let Some(e) = self.ep {
            self.zobrist ^= zobrist().ep[file_of(e) as usize];
        }
        self.ep = None;
        // The fifty-move clock is a property of the pieces, not the side to
        // move, so a null move must not advance it.
        self.stm = self.stm.flip();
        self.zobrist ^= zobrist().side;
        // A null move changes no pieces, but the SF18 stack is keyed by ply
        // and zobrist. Record an empty delta with the final zobrist so the
        // lazy accumulator for this ply is a plain copy of its parent's.
        #[cfg(feature = "eval-sf18")]
        if crate::sf18::is_enabled() {
            crate::sf18::record_move(self, &[]);
        }
    }

    pub fn unmake_null_move(&mut self) {
        self.stm = self.stm.flip();
        let st = self.history.pop().expect("unmake_null without history");
        self.castling = st.castling;
        self.ep = st.ep;
        self.halfmove = st.halfmove;
        self.zobrist = st.zobrist;
        self.pawn_key = st.pawn_key;
        self.nonpawn_key = st.nonpawn_key;
        self.minor_key = st.minor_key;
        self.major_key = st.major_key;
        #[cfg(feature = "eval-sf18")]
        crate::sf18::pop(self);
    }

    /// Has this position occurred before?
    ///
    /// `limit` is the plies since the last null move (repetitions must not be
    /// detected across a null-move boundary); `ply` is the current search ply.
    /// An in-tree twofold (match within `ply` plies) counts as a draw. A
    /// pre-root occurrence counts only as a threefold: two matches are
    /// required, scanning back to the halfmove clock.
    pub fn is_repetition(&self, limit: usize, ply: usize) -> bool {
        if self.halfmove < 4 {
            return false;
        }
        let key = self.zobrist;
        let len = self.history.len();
        // If a null move intervened (limit < ply), stay inside the boundary.
        let max_steps = if limit < ply {
            limit.min(len)
        } else {
            (self.halfmove as usize).min(len)
        };
        let mut matches = 0;
        let mut i = len;
        let mut steps = 0;
        while steps + 2 <= max_steps {
            i -= 2;
            if self.history[i].zobrist == key {
                if steps + 2 <= ply {
                    return true; // in-tree twofold
                }
                matches += 1;
                if matches >= 2 {
                    return true; // pre-root threefold
                }
            }
            steps += 2;
        }
        false
    }

    #[inline]
    pub fn has_non_pawn_material(&self, c: Color) -> bool {
        let idx = c.idx();
        self.occ[idx]
            != (self.bb[piece_index(c, PAWN) as usize] | self.bb[piece_index(c, KING) as usize])
    }

    /// K vs K, a single minor piece, or bishops-only with every bishop on the
    /// same square colour (mate is impossible in all of these).
    #[inline]
    pub fn is_insufficient_material(&self) -> bool {
        let major_or_pawn = self.bb[piece_index(Color::White, PAWN) as usize]
            | self.bb[piece_index(Color::Black, PAWN) as usize]
            | self.bb[piece_index(Color::White, ROOK) as usize]
            | self.bb[piece_index(Color::Black, ROOK) as usize]
            | self.bb[piece_index(Color::White, QUEEN) as usize]
            | self.bb[piece_index(Color::Black, QUEEN) as usize];
        if major_or_pawn != 0 {
            return false;
        }
        let wn = self.bb[piece_index(Color::White, KNIGHT) as usize].count_ones();
        let bn = self.bb[piece_index(Color::Black, KNIGHT) as usize].count_ones();
        let wb = self.bb[piece_index(Color::White, BISHOP) as usize];
        let bb = self.bb[piece_index(Color::Black, BISHOP) as usize];
        if wn + bn == 0 {
            if wb.count_ones() + bb.count_ones() <= 1 {
                return true;
            }
            // Any number of bishops all on one square colour: mate is
            // impossible (covers K+B vs K+B same-coloured bishops).
            const PARITY_MASK: u64 = 0xAA55_AA55_AA55_AA55;
            let all = wb | bb;
            let on_mask = all & PARITY_MASK;
            return on_mask == 0 || on_mask == all;
        }
        // With a knight present, only a lone minor (K+N vs K) is dead.
        // K+N vs K+N has helpmates, so it is not covered here.
        wn + bn + wb.count_ones() + bb.count_ones() <= 1
    }

    /// Endgame drawishness scale factor in 1/64 units (`64` = unscaled):
    /// damps opposite-colored bishop endgames and zero-pawn lone-minor/NN sides
    /// that NNUE tends to overestimate.
    #[inline]
    pub fn endgame_scale_factor(&self, score: i32) -> i32 {
        let winner = if score >= 0 { self.stm } else { self.stm.flip() };
        let w_pawns = self.bb[piece_index(winner, PAWN) as usize];
        if w_pawns == 0 {
            let wn = self.bb[piece_index(winner, KNIGHT) as usize].count_ones() as i32;
            let wb = self.bb[piece_index(winner, BISHOP) as usize].count_ones() as i32;
            let wr = self.bb[piece_index(winner, ROOK) as usize].count_ones() as i32;
            let wq = self.bb[piece_index(winner, QUEEN) as usize].count_ones() as i32;
            let npm = 3 * (wn + wb) + 5 * wr + 9 * wq;
            if npm <= 3 {
                return 16; // 0.25x: bare K / K+B / K+N without pawns
            }
            if wn == 2 && wb == 0 && wr == 0 && wq == 0 {
                return 24; // 0.375x: K+N+N cannot force mate against bare king
            }
        }
        // Opposite-colored bishops (pure bishop + pawns endgame).
        let heavy_and_knights = self.bb[piece_index(Color::White, QUEEN) as usize]
            | self.bb[piece_index(Color::Black, QUEEN) as usize]
            | self.bb[piece_index(Color::White, ROOK) as usize]
            | self.bb[piece_index(Color::Black, ROOK) as usize]
            | self.bb[piece_index(Color::White, KNIGHT) as usize]
            | self.bb[piece_index(Color::Black, KNIGHT) as usize];
        if heavy_and_knights == 0 {
            let wb = self.bb[piece_index(Color::White, BISHOP) as usize];
            let bb = self.bb[piece_index(Color::Black, BISHOP) as usize];
            if wb.count_ones() == 1 && bb.count_ones() == 1 {
                const PARITY_MASK: u64 = 0xAA55_AA55_AA55_AA55;
                if ((wb | bb) & PARITY_MASK).count_ones() == 1 {
                    let wp = self.bb[piece_index(Color::White, PAWN) as usize].count_ones() as i32;
                    let bp = self.bb[piece_index(Color::Black, PAWN) as usize].count_ones() as i32;
                    return if (wp - bp).abs() <= 2 { 38 } else { 48 };
                }
            }
        }
        64
    }
}

#[cfg(test)]
mod tests {
    use super::Position;

    fn insufficient(fen: &str) -> bool {
        Position::from_fen(fen).is_insufficient_material()
    }

    #[test]
    fn insufficient_material_cases() {
        // Dead positions.
        assert!(insufficient("8/8/8/8/8/8/8/K6k w - - 0 1"));
        assert!(insufficient("8/8/8/8/8/8/8/KN5k w - - 0 1"));
        assert!(insufficient("8/8/8/8/8/8/8/KB5k w - - 0 1"));
        // K+B vs K+B bishops on the same square colour (b1/b5 are both odd).
        assert!(insufficient("8/8/8/1b6/8/8/8/KB5k w - - 0 1"));
        // Same for K+B+B vs K+B all on one colour (a2/b1/b5 are all odd).
        assert!(insufficient("8/8/8/1b6/8/8/B7/KB5k w - - 0 1"));

        // Not dead: opposite-coloured bishops, knights on both sides,
        // bishop vs knight, and any pawns/rooks/queens.
        assert!(!insufficient("8/8/8/2b5/8/8/8/KB5k w - - 0 1"));
        assert!(!insufficient("6n1/8/8/8/8/8/8/KN5k w - - 0 1"));
        assert!(!insufficient("8/8/8/8/8/8/8/KB4nk w - - 0 1"));
        assert!(!insufficient("8/8/8/8/8/8/P7/K6k w - - 0 1"));
    }

    #[test]
    fn endgame_scale_factor_cases() {
        // Normal middlegame / startpos -> unscaled (64).
        assert_eq!(Position::startpos().endgame_scale_factor(150), 64);
        assert_eq!(Position::startpos().endgame_scale_factor(-150), 64);

        // Opposite-colored bishops: c1 (dark) vs c8 (light), pawn diff <= 2 -> 38.
        let ocb_close = Position::from_fen("2b3k1/5pp1/8/8/8/8/4PPP1/2B3K1 w - - 0 1");
        assert_eq!(ocb_close.endgame_scale_factor(120), 38);
        assert_eq!(ocb_close.endgame_scale_factor(-120), 38);

        // Opposite-colored bishops with pawn diff > 2 -> 48.
        let ocb_wide = Position::from_fen("2b3k1/8/8/8/8/8/2PPPP2/2B3K1 w - - 0 1");
        assert_eq!(ocb_wide.endgame_scale_factor(300), 48);

        // Same-colored bishops (c1 dark vs f8 dark) -> unscaled (64).
        let scb = Position::from_fen("5bk1/5pp1/8/8/8/8/4PPP1/2B3K1 w - - 0 1");
        assert_eq!(scb.endgame_scale_factor(120), 64);

        // Zero-pawn lone minor for winning side -> 16; losing side with pawns -> 64.
        let lone_minor = Position::from_fen("6k1/5p2/8/8/8/8/8/2B3K1 w - - 0 1");
        assert_eq!(lone_minor.endgame_scale_factor(200), 16);
        assert_eq!(lone_minor.endgame_scale_factor(-200), 64);

        // K+N+N vs K+P -> winning white side has 2 knights and 0 pawns -> 24.
        let knn = Position::from_fen("6k1/5p2/8/8/8/8/8/2NN2K1 w - - 0 1");
        assert_eq!(knn.endgame_scale_factor(250), 24);
        assert_eq!(knn.endgame_scale_factor(-250), 64);
    }

    #[test]
    fn gives_check_and_is_pseudo_legal_match_reference() {
        use crate::movegen::MoveList;
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/2pP4/8/8/8/4R2K w - c6 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen);
            let mut ml = MoveList::new();
            pos.generate_pseudo(&mut ml);
            for i in 0..ml.len {
                let m = ml.get(i);
                assert!(
                    pos.is_pseudo_legal(m),
                    "is_pseudo_legal false for generated move {} in {}",
                    m.to_uci(),
                    fen
                );
                let gc = pos.gives_check(m);
                pos.make_move(m);
                let legal = !pos.in_check(pos.stm.flip());
                let actual_check = pos.in_check(pos.stm);
                pos.unmake_move(m);
                if legal {
                    assert_eq!(
                        gc,
                        actual_check,
                        "gives_check mismatch for {} in {}",
                        m.to_uci(),
                        fen
                    );
                }
            }
        }
    }
}
