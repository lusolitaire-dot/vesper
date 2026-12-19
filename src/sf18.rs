//! Version A evaluation backend: Stockfish 18's SFNNv10 network.
//!
//! The heavy lifting lives in the vendored `nnue-rs` crate, which parses the
//! SFNNv10 file format, handles the threat inputs, and implements the
//! incremental feature transformer.  This module only bridges Tempest's
//! `Position` to that crate:
//!
//! * [`Snapshot`] is a small board copy that implements `nnue_rs::Board`.
//! * [`Node`] stores one ply's snapshot, accumulator and move deltas.
//! * [`record_move`]/[`pop`] keep the stack aligned with `Position::history`.
//!
//! Accumulators are materialised lazily from the nearest computed ancestor, so
//! `unmake_move` costs nothing.  Unlike the SF15 backend the SF18 network has
//! threat inputs, and `nnue-rs` recomputes the threat pair list from the child
//! board on every update; that is the price of the stronger feature set.

use crate::bitboard::pop_lsb;
use crate::position::Position;
use crate::types::*;
use nnue_rs::{Board, Color as NetColor, Network, Piece, PieceKind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Stockfish 18 internal units per UCI centipawn at normal material.
const CP_SCALE: i32 = 384;

/// A board snapshot with exactly the information `nnue_rs::Board` needs.
/// Squares are Tempest's 0..64 (a1 = 0), which matches the network's layout.
#[derive(Clone, Copy)]
pub struct Snapshot {
    pub(crate) bb: [u64; 12],
    pub(crate) occ: u64,
    pub(crate) mailbox: [u8; 64],
    pub(crate) stm: u8,
    pub(crate) kings: [u8; 2],
}

impl Snapshot {
    pub fn from_position(pos: &Position) -> Snapshot {
        Snapshot {
            bb: pos.bb,
            occ: pos.occ[2],
            mailbox: pos.board,
            stm: pos.stm.idx() as u8,
            kings: pos.king_sq,
        }
    }
}

const SF_PIECE_CODE: [u8; 16] = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 0, 0, 0, 0];

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn map_piece_codes(mailbox: &[u8; 64], piece_on: &mut [u8; 64]) {
    use std::arch::aarch64::*;
    let table = vld1q_u8(SF_PIECE_CODE.as_ptr());
    let src = mailbox.as_ptr();
    let dst = piece_on.as_mut_ptr();
    let mut i = 0usize;
    while i < 64 {
        vst1q_u8(dst.add(i), vqtbl1q_u8(table, vld1q_u8(src.add(i))));
        i += 16;
    }
}

#[inline]
fn net_color(c: Color) -> NetColor {
    match c {
        Color::White => NetColor::White,
        Color::Black => NetColor::Black,
    }
}

#[inline]
fn net_kind(pt: usize) -> PieceKind {
    match pt {
        PAWN => PieceKind::Pawn,
        KNIGHT => PieceKind::Knight,
        BISHOP => PieceKind::Bishop,
        ROOK => PieceKind::Rook,
        QUEEN => PieceKind::Queen,
        KING => PieceKind::King,
        _ => unreachable!("invalid piece type {pt}"),
    }
}

#[inline]
fn net_piece(pc: u8) -> Piece {
    Piece::new(net_color(piece_color(pc)), net_kind(piece_type(pc)))
}

impl Board for Snapshot {
    fn side_to_move(&self) -> NetColor {
        if self.stm == 0 {
            NetColor::White
        } else {
            NetColor::Black
        }
    }

    fn king_square(&self, color: NetColor) -> u8 {
        self.kings[color as usize]
    }

    fn for_each_piece(&self, f: &mut dyn FnMut(u8, Piece)) {
        for pc in 0..12u8 {
            let piece = net_piece(pc);
            let mut b = self.bb[pc as usize];
            while b != 0 {
                let sq = pop_lsb(&mut b);
                f(sq, piece);
            }
        }
    }

    fn fill_piece_info(&self, piece_on: &mut [u8; 64], occ: &mut u64) {
        *occ = self.occ;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            map_piece_codes(&self.mailbox, piece_on);
        }
        #[cfg(not(target_arch = "aarch64"))]
        for i in 0..64 {
            piece_on[i] = SF_PIECE_CODE[self.mailbox[i] as usize];
        }
    }
}

/// One ply's SF18 state. `acc` is empty until the ply is first evaluated.
#[derive(Clone)]
pub struct Node {
    pub(crate) board: Snapshot,
    pub(crate) acc: Option<nnue_rs::Accumulator>,
    pub(crate) valid: bool,
    pub(crate) generation: u64,
    pub(crate) zobrist: u64,
    pub(crate) removed: [(u8, Piece); 4],
    pub(crate) added: [(u8, Piece); 4],
    pub(crate) nrem: u8,
    pub(crate) nadd: u8,
}

impl Node {
    fn empty() -> Node {
        Node {
            board: Snapshot {
                bb: [0; 12],
                occ: 0,
                mailbox: [EMPTY; 64],
                stm: 0,
                kings: [0; 2],
            },
            acc: None,
            valid: false,
            generation: 0,
            zobrist: 0,
            removed: [(0, Piece::new(NetColor::White, PieceKind::Pawn)); 4],
            added: [(0, Piece::new(NetColor::White, PieceKind::Pawn)); 4],
            nrem: 0,
            nadd: 0,
        }
    }

    /// Replace this node's contents with a board snapshot and no move deltas.
    /// Used for the root and for side-to-move-only transitions (null move),
    /// where the piece features are unchanged.
    fn reset_from(&mut self, board: Snapshot, zobrist: u64) {
        self.board = board;
        self.zobrist = zobrist;
        self.nrem = 0;
        self.nadd = 0;
        self.valid = false;
    }
}

fn ensure_slot(pos: &mut Position, ply: usize) {
    while pos.sf18_stack.len() <= ply {
        pos.sf18_stack.push(Node::empty());
    }
}

/// Record the piece deltas and resulting board for the move just made.
/// Called from `Position::make_move`, after `history` has been pushed.
pub fn record_move(pos: &mut Position, changes: &[(u8, u8, bool)]) {
    let ply = pos.history.len();
    let board = Snapshot::from_position(pos);
    let zobrist = pos.zobrist;
    ensure_slot(pos, ply);
    let node = &mut pos.sf18_stack[ply];
    node.board = board;
    node.zobrist = zobrist;
    node.valid = false;
    node.nrem = 0;
    node.nadd = 0;
    for &(pc, sq, add) in changes {
        let piece = net_piece(pc);
        if add {
            if (node.nadd as usize) < node.added.len() {
                node.added[node.nadd as usize] = (sq, piece);
                node.nadd += 1;
            }
        } else if (node.nrem as usize) < node.removed.len() {
            node.removed[node.nrem as usize] = (sq, piece);
            node.nrem += 1;
        }
    }
}

/// Drop nodes below the current search path so a transposition reached through
/// a different move can never reuse stale deltas.
pub fn pop(pos: &mut Position) {
    let keep = pos.history.len() + 1;
    if let Some(node) = pos.sf18_stack.get_mut(keep) {
        node.valid = false;
    }
}

/// Materialise the accumulator for the current position, replaying the move
/// deltas since the nearest computed ancestor.
fn ensure(net: &Network, pos: &mut Position) {
    let ply = pos.history.len();
    ensure_slot(pos, ply);
    let gen = GENERATION.load(Ordering::Relaxed);
    if pos.sf18_stack[ply].zobrist != pos.zobrist {
        let board = Snapshot::from_position(pos);
        pos.sf18_stack[ply].reset_from(board, pos.zobrist);
    }
    if pos.sf18_stack[ply].valid && pos.sf18_stack[ply].generation == gen {
        return;
    }

    let mut base = None;
    for j in (0..ply).rev() {
        if pos.sf18_stack[j].valid && pos.sf18_stack[j].generation == gen {
            base = Some(j);
            break;
        }
    }

    match base {
        Some(j) => {
            for k in j + 1..=ply {
                let (head, tail) = pos.sf18_stack.split_at_mut(k);
                let parent = &head[k - 1];
                let parent_acc = parent.acc.as_ref().expect("computed ancestor has an accumulator");
                let child = &mut tail[0];
                let Node {
                    board: child_board,
                    acc: child_acc,
                    removed,
                    added,
                    nrem,
                    nadd,
                    valid,
                    generation,
                    ..
                } = child;
                let acc = child_acc.get_or_insert_with(|| net.empty_accumulator());
                net.update_changes(
                    &parent.board,
                    child_board,
                    &removed[..*nrem as usize],
                    &added[..*nadd as usize],
                    parent_acc,
                    acc,
                );
                *valid = true;
                *generation = gen;
            }
        }
        None => {
            let node = &mut pos.sf18_stack[ply];
            node.acc = Some(net.accumulator(&node.board));
            node.valid = true;
            node.generation = gen;
        }
    }
}

static NET: RwLock<Option<Arc<Network>>> = RwLock::new(None);
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Bumped on every (un)load so no accumulator crosses networks.
static GENERATION: AtomicU64 = AtomicU64::new(1);

fn install(net: Network) -> Result<(), String> {
    *NET.write().unwrap() = Some(Arc::new(net));
    ENABLED.store(true, Ordering::Relaxed);
    GENERATION.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

pub fn load(path: &str) -> Result<(), String> {
    let net = Network::from_file(path).map_err(|e| format!("sf18: {path}: {e}"))?;
    install(net)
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

pub fn snapshot() -> Option<Arc<Network>> {
    if !is_enabled() {
        return None;
    }
    NET.read().unwrap().as_ref().map(Arc::clone)
}

pub fn try_evaluate_with(pos: &mut Position, net: &Network) -> i32 {
    ensure(net, pos);
    let ply = pos.history.len();
    let acc = pos.sf18_stack[ply]
        .acc
        .as_ref()
        .expect("ensure leaves an accumulator");
    let stm = if pos.stm == Color::White {
        NetColor::White
    } else {
        NetColor::Black
    };
    raw_to_cp(net.evaluate_accumulator(acc, stm))
}

/// Convert `nnue-rs` Stockfish-internal units to UCI centipawns.
///
/// Stockfish 18's UCI score maps internal units through a material-dependent
/// win-rate model whose denominator is ~384 at normal material; Tempest's
/// search margins are in centipawns, so use the fixed equivalent. (The raw
/// value is 3-4x too large for the tuned RFP/futility/aspiration constants.)
#[inline]
fn raw_to_cp(raw: i32) -> i32 {
    let scaled = raw * 100;
    if scaled >= 0 {
        (scaled + CP_SCALE / 2) / CP_SCALE
    } else {
        (scaled - CP_SCALE / 2) / CP_SCALE
    }
}

pub fn try_evaluate(pos: &mut Position) -> Option<i32> {
    let net = snapshot()?;
    Some(try_evaluate_with(pos, &net))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn net_path() -> Option<String> {
        if let Ok(p) = std::env::var("TEMPEST_SF18_NET") {
            return Some(p);
        }
        let p = "tools/nets/nn-c288c895ea92.nnue";
        std::path::Path::new(p).exists().then(|| p.to_string())
    }

    fn load_net() -> Option<Network> {
        let path = net_path()?;
        Some(Network::from_file(&path).expect("load SF18 net"))
    }

    fn mailbox(snap: &Snapshot) -> [u8; 64] {
        let mut m = [EMPTY; 64];
        for pc in 0..12u8 {
            let mut b = snap.bb[pc as usize];
            while b != 0 {
                let sq = pop_lsb(&mut b);
                m[sq as usize] = pc;
            }
        }
        m
    }

    /// Reproduce `Position::make_move`'s delta recording without touching the
    /// global enable flag (tests run in parallel with the Patricia backend).
    fn record_made(pos: &mut Position, before: &Snapshot) {
        let after = Snapshot::from_position(pos);
        let (a, b) = (mailbox(before), mailbox(&after));
        let mut changes = Vec::new();
        for sq in 0..64 {
            if a[sq] != b[sq] {
                if a[sq] != EMPTY {
                    changes.push((a[sq], sq as u8, false));
                }
                if b[sq] != EMPTY {
                    changes.push((b[sq], sq as u8, true));
                }
            }
        }
        record_move(pos, &changes);
    }

    fn check_sequence(net: &Network, fen: &str, ucis: &[&str]) {
        let mut pos = Position::from_fen(fen);
        let fresh = raw_to_cp(net.evaluate(&Snapshot::from_position(&pos)));
        assert_eq!(
            try_evaluate_with(&mut pos, net),
            fresh,
            "fresh eval mismatch at {fen}"
        );
        for uci in ucis {
            let m = pos
                .parse_uci_move(uci)
                .unwrap_or_else(|| panic!("illegal {uci} in {fen}"));
            let before = Snapshot::from_position(&pos);
            pos.make_move(m);
            record_made(&mut pos, &before);
            let incremental = try_evaluate_with(&mut pos, net);
            let fresh = raw_to_cp(net.evaluate(&Snapshot::from_position(&pos)));
            assert_eq!(incremental, fresh, "mismatch after {uci} in {fen}");
        }
    }

    #[test]
    fn incremental_matches_refresh() {
        let Some(net) = load_net() else {
            eprintln!("skipping: no SF18 net (set TEMPEST_SF18_NET)");
            return;
        };
        check_sequence(
            &net,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &[
                "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "e1g1",
                "f8e7", "d2d4", "e5d4", "f3d4", "g8f6",
            ],
        );
        check_sequence(
            &net,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &["e1g1", "e8g8", "a2a3", "e7d8"],
        );
        check_sequence(
            &net,
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &["b4b3", "h4g4", "b3b4", "g4h4", "b4b3"],
        );
        check_sequence(
            &net,
            "rnbq1k1r/ppp1bppp/4pn2/8/2B5/2N2Q2/PPPP1PPP/R1B1K2R w KQ - 4 7",
            &["e1g1", "f8g8", "f3f4"],
        );
    }

    #[test]
    fn handles_en_passant_and_promotion() {
        let Some(net) = load_net() else {
            return;
        };
        check_sequence(
            &net,
            "8/8/8/3pP3/8/8/8/4K2k w - d6 0 1",
            &["e5d6"],
        );
        check_sequence(
            &net,
            "8/P6k/8/8/8/8/8/4K3 w - - 0 1",
            &["a7a8q"],
        );
        check_sequence(
            &net,
            "8/8/8/8/8/7k/8/4K2R w K - 0 1",
            &["e1g1"],
        );
    }
}
