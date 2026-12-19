#!/usr/bin/env python3
"""Turn PGN game files into a deduplicated position list.

    .venv/bin/python tools/pgn_to_positions.py tools/data/patricia/*.pgn \
        --out tools/data/patricia_positions.jsonl

Each output row is {"fen": ..., "game": <source group>}. Positions are deduped
by EPD (board + side to move + castling + ep), ignoring move counters.
Terminal positions and illegal FENs are skipped.
"""
import argparse
import glob
import json

import chess
import chess.pgn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgns", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-ply", type=int, default=8,
                    help="skip the opening moves (book-like positions)")
    ap.add_argument("--max-abs-cp", type=int, default=10_000)
    args = ap.parse_args()

    paths = []
    for p in args.pgns:
        paths.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])

    seen = set()
    written = 0
    games = 0
    with open(args.out, "w") as out:
        for path in paths:
            with open(path, encoding="latin-1") as fh:
                while True:
                    game = chess.pgn.read_game(fh)
                    if game is None:
                        break
                    games += 1
                    board = game.board()
                    for ply, move in enumerate(game.mainline_moves()):
                        if ply < args.min_ply:
                            board.push(move)
                            continue
                        if board.is_valid() and not board.is_game_over(claim_draw=False):
                            key = board.epd()
                            if key not in seen:
                                seen.add(key)
                                out.write(json.dumps(
                                    {"fen": board.fen(), "game": f"{path}:{games}"}) + "\n")
                                written += 1
                        board.push(move)
    print(f"{games} games -> {written} unique positions in {args.out}")


if __name__ == "__main__":
    main()
