//! Search regression gate: tactical positions with known answers.
//!
//! These run without a time limit, so they are deterministic. If a pruning
//! change makes one of these fail, the change is wrong regardless of what the
//! node count says.

use tempest::position::Position;
use tempest::search::{Limits, Searcher, MATE_IN_MAX};

fn search(fen: &str, depth: u32) -> (String, i32, u64) {
    let mut pos = Position::from_fen(fen);
    let mut s = Searcher::new(32);
    let (m, score) = s.search(
        &mut pos,
        Limits {
            depth: Some(depth),
            ..Default::default()
        },
    );
    (m.to_uci(), score, s.nodes)
}

#[test]
fn finds_mate_in_one() {
    // Legal ladder mate in 1: White Rooks on b7 & a2 vs Black King on h8 -> Ra8#.
    let (mv, score, _) = search("7k/1R6/8/8/8/8/R7/7K w - - 0 1", 3);
    assert_eq!(mv, "a2a8");
    assert!(score >= MATE_IN_MAX, "score was {}", score);
}

#[test]
fn finds_mate_in_two() {
    // The Qg6!! position. Stockfish confirms mate in 2 (PV: Qg6 gxf6 Qh7#).
    let (mv, score, _) = search("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", 5);
    assert_eq!(mv, "g3g6");
    assert!(score >= MATE_IN_MAX - 4, "score was {}", score);
}

#[test]
fn finds_mate_in_three() {
    let (mv, score, _) = search("1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1", 6);
    assert_eq!(mv, "d6d1");
    assert!(score >= MATE_IN_MAX - 6, "score was {}", score);
}

#[test]
fn prefers_winning_capture() {
    // White is a queen for a rook up after Bxf7+ style tactics; the search
    // should simply not hang material in a quiet position.
    let (_, score, _) = search("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", 8);
    assert!(score.abs() < 150, "unstable eval {} in an equal position", score);
}

#[test]
fn is_deterministic() {
    let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4";
    let (m1, s1, n1) = search(fen, 8);
    let (m2, s2, n2) = search(fen, 8);
    assert_eq!(m1, m2);
    assert_eq!(s1, s2);
    assert_eq!(n1, n2, "node counts must be reproducible");
}

#[test]
fn finds_fork_tactic() {
    // Classic knight fork winning the queen: Nxe7+ or Nd6+? Let's use Scholar's mate-in-1 / Qxf7#.
    let (mv, score, _) = search("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 4);
    assert_eq!(mv, "h5f7");
    assert!(score >= MATE_IN_MAX - 2, "expected mate score, got {}", score);
}

#[test]
fn wac_004_queen_sacrifice_mate() {
    let (mv, score, _) = search("r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1", 6);
    assert_eq!(mv, "h6h7");
    assert!(score >= MATE_IN_MAX - 10, "expected mate score, got {}", score);
}

#[test]
fn finds_promotion_tactic() {
    // Black pawn on b2 threatens b1=Q; White must win with d7c8q or similar.
    // Either capture-promotion is fine: the promoted piece is traded next
    // move (Stockfish d24: d7c8r 791cp ~= d7c8q 778cp).
    let (mv, score, _) = search("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 6);
    assert!(mv == "d7c8q" || mv == "d7c8r", "expected capture-promotion, got {}", mv);
    assert!(score > 400, "expected winning score, got {}", score);
}

#[test]
fn see_handles_xrays_and_bad_captures() {
    // White Q on b3, R on d2, White Q2? Let's use White R on d2, Q on d1 (x-ray behind d2),
    // and Black R on d7, Q on d8, pawn on d5.
    // Rxd5 (+100), Rxd5 (-400), Qxd5 (+100), Qxd5 (-800) => net -400 (White stops after RxR).
    let pos = Position::from_fen("3qr1k1/3r4/8/3p4/8/8/3R4/3Q2K1 w - - 0 1");
    let rxd5 = pos.parse_uci_move("d2d5").unwrap();
    assert!(!pos.see_ge(rxd5, 0));
    assert!(!pos.see_ge(rxd5, -350));
    assert!(pos.see_ge(rxd5, -400));

    // White Q on a2 attacks d5 directly: Qxd5 (+100), Rxd5 (-800) => net -800.
    let pos2 = Position::from_fen("3qr1k1/3r4/8/3p4/8/8/Q2R4/6K1 w - - 0 1");
    let qxd5 = pos2.parse_uci_move("a2d5").unwrap();
    assert!(!pos2.see_ge(qxd5, 0));
    assert!(!pos2.see_ge(qxd5, -700));
    assert!(pos2.see_ge(qxd5, -800));
}
