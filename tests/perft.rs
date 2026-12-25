//! The correctness gate. Depth-6 numbers are in `perft_deep` because they are
//! slow in a debug build; run `cargo test --release -- --ignored` for those.

use tempest::perft::perft;
use tempest::position::Position;

struct Case {
    name: &'static str,
    fen: &'static str,
    /// Expected node counts for depth 1, 2, 3, ... (index 0 == depth 1)
    counts: &'static [u64],
}

const CASES: &[Case] = &[
    Case {
        name: "startpos",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        counts: &[20, 400, 8902, 197281, 4865609, 119060324],
    },
    Case {
        name: "kiwipete",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        counts: &[48, 2039, 97862, 4085603, 193690690],
    },
    Case {
        name: "pos3",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        counts: &[14, 191, 2812, 43238, 674624, 11030083],
    },
    Case {
        name: "pos4-promotions",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        counts: &[6, 264, 9467, 422333, 15833292],
    },
    Case {
        name: "pos5",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        counts: &[44, 1486, 62379, 2103487, 89941194],
    },
    Case {
        name: "pos6",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        counts: &[46, 2079, 89890, 3894594, 164075551],
    },
];

#[test]
fn perft_suite() {
    for case in CASES {
        let mut pos = Position::from_fen(case.fen);
        for (i, &expected) in case.counts.iter().enumerate() {
            let depth = (i + 1) as u32;
            // Cap the debug-build cost: depth 6 stays behind --ignored.
            if depth >= 6 {
                continue;
            }
            let got = perft(&mut pos, depth);
            assert_eq!(
                got, expected,
                "{} depth {}: got {} expected {}",
                case.name, depth, got, expected
            );
            assert_eq!(pos.fen(), case.fen, "position not restored after {}", case.name);
        }
    }
}

#[test]
#[ignore = "slow: run with --release -- --ignored"]
fn perft_deep() {
    for case in CASES {
        let mut pos = Position::from_fen(case.fen);
        for (i, &expected) in case.counts.iter().enumerate() {
            let depth = (i + 1) as u32;
            if depth < 6 {
                continue;
            }
            let got = perft(&mut pos, depth);
            assert_eq!(got, expected, "{} depth {}", case.name, depth);
        }
    }
}

#[test]
fn make_unmake_restores_state() {
    // Walk every legal move at every node to depth 3 and confirm the position
    // is bit-identical afterwards.
    fn walk(pos: &mut Position, depth: u32) {
        if depth == 0 {
            return;
        }
        let before = pos.fen();
        let hash = pos.zobrist;
        let mut ml = tempest::movegen::MoveList::new();
        pos.generate_pseudo(&mut ml);
        for i in 0..ml.len {
            let m = ml.get(i);
            pos.make_move(m);
            let legal = !pos.in_check(pos.stm.flip());
            if legal {
                walk(pos, depth - 1);
            }
            pos.unmake_move(m);
            assert_eq!(pos.fen(), before, "fen changed after {}", m.to_uci());
            assert_eq!(pos.zobrist, hash, "hash changed after {}", m.to_uci());
        }
    }
    for case in CASES {
        let mut pos = Position::from_fen(case.fen);
        walk(&mut pos, 3);
    }
}

/// Chess960 (Fischer Random) perft suite cross-verified against Stockfish 19.
/// Covers X-FEN, Shredder-FEN, king-already-on-destination (`k_from == k_to`),
/// pinned castling rook (`rR1K4`), and king-rook swap/overlap geometry.
#[test]
fn chess960_perft_suite() {
    let cases: &[(&str, &str, u32, u64)] = &[
        (
            "960-start-0",
            "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1",
            4,
            201_143,
        ),
        (
            "960-shredder",
            "rkbqnbnr/pppppppp/8/8/8/8/PPPPPPPP/RKBQNBNR w HAha - 0 1",
            4,
            199_341,
        ),
        (
            "960-k_eq_dest",
            "2r1k2r/8/8/8/8/8/8/5RKR w FKcf - 0 1",
            4,
            191_225,
        ),
        (
            "960-pin-rook",
            "4k3/8/8/8/8/8/8/rR1K4 w B - 0 1",
            4,
            18_483,
        ),
        (
            "960-swap-kr",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w HAha - 0 1",
            3,
            97_862,
        ),
        (
            "960-complex",
            "1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 1",
            4,
            287_739,
        ),
    ];

    for &(name, fen, depth, expected) in cases {
        let mut pos = Position::from_fen(fen);
        assert!(pos.chess960, "{} should auto-enable chess960", name);
        let before = pos.fen();
        let before_hash = pos.zobrist;
        let got = perft(&mut pos, depth);
        assert_eq!(
            got, expected,
            "{} depth {}: got {} expected {}",
            name, depth, got, expected
        );
        assert_eq!(pos.fen(), before, "{} fen not restored", name);
        assert_eq!(pos.zobrist, before_hash, "{} zobrist not restored", name);
    }

    // Verify Chess960 UCI king-to-rook formatting, `k_from == k_to`, and king-rook swap.
    let mut pos = Position::from_fen("4k3/8/8/8/8/8/8/R5KR w HA - 0 1");
    let oo = pos.parse_uci_move("g1h1").expect("960 O-O g1h1");
    assert!(oo.is_castle());
    assert_eq!(pos.format_uci_move(oo), "g1h1");
    let ooo = pos.parse_uci_move("g1a1").expect("960 O-O-O g1a1");
    assert!(ooo.is_castle());
    assert_eq!(pos.format_uci_move(ooo), "g1a1");
    pos.make_move(oo);
    assert_eq!(
        pos.board[6],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::KING)
    );
    assert_eq!(
        pos.board[5],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::ROOK)
    );
    pos.unmake_move(oo);
    assert_eq!(
        pos.board[6],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::KING)
    );
    assert_eq!(
        pos.board[7],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::ROOK)
    );

    // King-rook exact swap: K on f1, R on g1 -> O-O (`f1g1`) swaps them to R on f1, K on g1.
    let mut swap_pos = Position::from_fen("4k3/8/8/8/8/8/8/5KR1 w G - 0 1");
    let swap_oo = swap_pos.parse_uci_move("f1g1").expect("960 swap f1g1");
    assert!(swap_oo.is_castle());
    assert_eq!(swap_pos.format_uci_move(swap_oo), "f1g1");
    let before_fen = swap_pos.fen();
    swap_pos.make_move(swap_oo);
    assert_eq!(
        swap_pos.board[6],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::KING)
    );
    assert_eq!(
        swap_pos.board[5],
        tempest::types::piece_index(tempest::types::Color::White, tempest::types::ROOK)
    );
    swap_pos.unmake_move(swap_oo);
    assert_eq!(swap_pos.fen(), before_fen);
}
