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
