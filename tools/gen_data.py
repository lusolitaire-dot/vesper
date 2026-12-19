#!/usr/bin/env python3
"""Generate Stockfish-labelled positions for NNUE distillation.

Positions come from random legal playouts seeded by the 18 opening lines used by
the match harness, so we get a broad mix of middlegames/endgames rather than only
quiet opening positions.  Stockfish then labels each position at a fixed depth
with a *side-to-move-relative* centipawn score (the NNUE target convention).

    .venv/bin/python tools/gen_data.py --positions 5000 --depth 10 --out tools/data.jsonl

Never pipe `go ... quit` into Stockfish directly; using python-chess's
SimpleEngine (as here) waits for `bestmove` correctly.
"""

import argparse
import json
import random

import chess
import chess.engine

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4",
    "e2e4 c7c5 b1c3 b8c6 g2g3",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5",
    "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5",
    "g1f3 d7d5 g2g3 g8f6 f1g2",
    "e2e4 e7e5 f2f4 e5f4 g1f3",
]


def opening_board(line, rng):
    board = chess.Board()
    moves = line.split()
    # Occasionally stop early so we also sample within the opening.
    cut = rng.randint(max(1, len(moves) - 3), len(moves))
    for mv in moves[:cut]:
        board.push_uci(mv)
    return board


def playout(rng, max_plies):
    """Random legal playout from a random opening; yield non-terminal boards."""
    board = opening_board(rng.choice(OPENINGS), rng)
    boards = []
    target = rng.randint(6, max_plies)
    for _ in range(target):
        if board.is_game_over(claim_draw=False):
            break
        boards.append(board.copy(stack=False))
        moves = list(board.legal_moves)
        # Bias towards captures/checks a little so tactics appear.
        tactical = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
        if tactical and rng.random() < 0.4:
            board.push(rng.choice(tactical))
        else:
            board.push(rng.choice(moves))
    return boards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=5000)
    ap.add_argument("--depth", type=int, default=10, help="Stockfish search depth per label")
    ap.add_argument("--max-plies", type=int, default=70)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--out", default="tools/data.jsonl")
    ap.add_argument("--max-cp", type=int, default=1500, help="drop labels outside ±max-cp")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen = set()
    positions = []

    # Keep sampling until we have enough distinct positions.
    attempts = 0
    while len(positions) < args.positions and attempts < args.positions * 20:
        attempts += 1
        gid = attempts
        for board in playout(rng, args.max_plies):
            key = board.epd()
            if key in seen:
                continue
            seen.add(key)
            positions.append((board.copy(stack=False), gid))
            if len(positions) >= args.positions:
                break

    print(f"sampled {len(positions)} positions ({attempts} playouts)")

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    engine.configure({"Threads": 1, "Hash": 64})
    written = 0
    try:
        with open(args.out, "w") as f:
            for i, (board, gid) in enumerate(positions):
                info = engine.analyse(board, chess.engine.Limit(depth=args.depth))
                score = info["score"].pov(board.turn)
                if score.is_mate():
                    continue
                cp = score.score()
                if cp is None or abs(cp) > args.max_cp:
                    continue
                f.write(json.dumps({"fen": board.fen(), "cp": cp, "game": gid}) + "\n")
                written += 1
                if (i + 1) % 500 == 0:
                    print(f"  labelled {i + 1}/{len(positions)}", flush=True)
    finally:
        engine.quit()

    print(f"wrote {written} labelled positions to {args.out}")


if __name__ == "__main__":
    main()
