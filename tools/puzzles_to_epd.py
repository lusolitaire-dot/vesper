#!/usr/bin/env python3
"""Turn the Lichess puzzle database into an EPD tactical suite.

Input is `lichess_db_puzzle.csv[.zst]` (header line first).  Each row's FEN is
the position *before* the opponent's setup move; `Moves` is a UCI line whose
first move is that setup move, so the solver's position is the board after it
and the solver's first move is `Moves[1]`.

We keep hard, popular puzzles — ones where a single inaccurate move loses — and
reservoir-sample a fixed number so the suite is deterministic for a given seed.

    zstd -dc /tmp/lichess_puzzles.csv.zst \
        | python tools/puzzles_to_epd.py --out tools/data/lichess_hard.epd \
              --min-rating 2350 --count 300 --seed 7
"""

import argparse
import csv
import io
import random
import sys

import chess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tools/data/lichess_hard.epd")
    ap.add_argument("--min-rating", type=int, default=2350)
    ap.add_argument("--max-rating", type=int, default=4000)
    ap.add_argument("--min-popularity", type=int, default=90)
    ap.add_argument("--min-plays", type=int, default=500)
    ap.add_argument("--min-solution-moves", type=int, default=2,
                    help="solver moves required (1 = one move wins)")
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    reader = csv.DictReader(io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8"))
    reservoir = []
    seen = 0
    kept = 0
    for row in reader:
        seen += 1
        try:
            rating = int(row["Rating"])
            pop = int(row["Popularity"])
            plays = int(row["NbPlays"])
        except (KeyError, ValueError):
            continue
        if not (args.min_rating <= rating <= args.max_rating):
            continue
        if pop < args.min_popularity or plays < args.min_plays:
            continue
        moves = row["Moves"].split()
        # moves[0] is the opponent's setup move, moves[1:] the solution.
        if len(moves) - 1 < args.min_solution_moves:
            continue
        try:
            board = chess.Board(row["FEN"])
            board.push_uci(moves[0])
            bm = chess.Move.from_uci(moves[1])
            if bm not in board.legal_moves:
                continue
            fen = board.fen()
        except ValueError:
            continue
        kept += 1
        item = (fen, bm.uci(), row["PuzzleId"], rating, row["Themes"])
        if len(reservoir) < args.count:
            reservoir.append(item)
        else:
            j = rng.randrange(kept)
            if j < args.count:
                reservoir[j] = item
        if seen % 250000 == 0:
            print(f"  scanned {seen:,} rows, {kept:,} qualify", file=sys.stderr)

    reservoir.sort(key=lambda x: -x[3])
    with open(args.out, "w") as f:
        for fen, bm, pid, rating, themes in reservoir:
            f.write(f'{fen} bm {bm}; id "Lichess.{pid} r{rating} {themes}";\n')
    print(
        f"scanned {seen:,} rows, {kept:,} qualified, wrote {len(reservoir)} "
        f"to {args.out}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
