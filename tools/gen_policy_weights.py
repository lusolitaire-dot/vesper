#!/usr/bin/env python3
"""Regenerate src/policy_weights.rs and tests/policy_fixtures.rs from a trained
policy JSON (the file written by tools/policy_train5.py).

The Rust port is a hand-written mirror of the Python featuriser, so every
retrain must regenerate *both* files and then run:

    cargo test --release --test policy_parity

A parity failure means the port and the trainer disagree about the feature
layout; never ship weights without a green parity test.

Usage:
    .venv/bin/python tools/gen_policy_weights.py tools/data/policy_v6.json
"""

import argparse
import json
import os
import sys

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_train6 import Ctx, NFEAT6  # noqa: E402

# Positions chosen so the fixtures cover: ordinary quiet moves, pins, pawn
# promotions (all four pieces), castling both sides, en passant threat and a
# sharp middlegame with many captures.
FIXTURES = [
    "r1bqkb1r/pp1ppppp/2n2n2/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 4",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "1nbbk2r/1p3ppp/2p5/4N3/4p3/1PP5/P1P2PPP/R1B3K1 b k - 0 1",
    "8/2p2ppk/1p5p/p7/P1P5/1P3P1P/5PK1/3q4 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
]


def write_weights(src: str, weights: list[int]) -> None:
    assert len(weights) == NFEAT6, f"{src}: {len(weights)} weights, expected {NFEAT6}"
    rows = [
        "    " + ", ".join(str(x) for x in weights[i : i + 16]) + ","
        for i in range(0, len(weights), 16)
    ]
    out = (
        f"//! Auto-generated from {os.path.basename(src)} (lc0-distilled sparse\n"
        "//! policy prior, feature set v6). Regenerate with\n"
        "//! `tools/gen_policy_weights.py`. Do not edit by hand.\n\n"
        f"pub const NFEAT: usize = {NFEAT6};\n"
        "pub const SCALE: i32 = 1000;\n\n"
        "pub const WEIGHTS: [i32; NFEAT] = [\n" + "\n".join(rows) + "\n];\n"
    )
    with open("src/policy_weights.rs", "w") as fh:
        fh.write(out)
    print(f"wrote src/policy_weights.rs ({NFEAT6} weights)")


def write_fixtures(weights: list[int]) -> None:
    lines = [
        "// Auto-generated parity fixtures (Python v6 feature sums). Do not edit.\n",
        "pub const FIXTURES: &[(&str, &[(&str, i32)])] = &[",
    ]
    checked = 0
    for fen in FIXTURES:
        board = chess.Board(fen)
        ctx = Ctx(board)
        moves = [
            (m.uci(), sum(weights[i] for i in ctx.features(board, m)))
            for m in board.legal_moves
        ]
        checked += len(moves)
        assert all(0 <= i < NFEAT6 for m in board.legal_moves for i in ctx.features(board, m)), fen
        lines.append(f'    ("{fen}", &[')
        lines.extend(f'        ("{uci}", {score}),' for uci, score in moves)
        lines.append("    ]),")
    lines.append("];")
    with open("tests/policy_fixtures.rs", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote tests/policy_fixtures.rs ({len(FIXTURES)} positions, {checked} moves)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="trained policy JSON from tools/policy_train5.py")
    args = ap.parse_args()
    obj = json.load(open(args.weights))
    write_weights(args.weights, obj["weights"])
    write_fixtures(obj["weights"])


if __name__ == "__main__":
    main()
