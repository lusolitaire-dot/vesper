#!/usr/bin/env python3
"""Build a game-like tuning set from tools/lichess.jsonl.

The previous tuning/holdout sets are puzzle-derived (median ~21 pieces,
~40% under 20 pieces), which mis-ranks search changes for real play: puzzle
positions are single-move-critical and mate-swing heavy. This sampler takes
positions from actual games, filters out already-decided ones (|cp| > 800 in
the source file), stratifies by material, and hash-splits into a selection
set and a validation set with no position overlap.

Usage:
  .venv/bin/python tools/gen_game_positions.py [--n-selection 1000] [--n-validation 400]
"""
import argparse
import hashlib
import json
import random
import statistics
import sys

import chess


def pos_key(board):
    return board.board_fen() + " " + ("w" if board.turn == chess.WHITE else "b")


def load_exclusions():
    keys = set()
    for path in ("tools/data/policy_holdout.txt", "tools/data/tuning_set.txt"):
        try:
            for line in open(path):
                line = line.strip()
                if not line:
                    continue
                try:
                    keys.add(pos_key(chess.Board(line)))
                except Exception:
                    pass
        except FileNotFoundError:
            pass
    return keys


def stratum(npieces):
    if npieces >= 29:
        return 0  # opening / full middlegame
    if npieces >= 24:
        return 1  # middlegame
    if npieces >= 18:
        return 2  # late middlegame / early endgame
    return 3      # endgame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tools/lichess.jsonl")
    ap.add_argument("--n-selection", type=int, default=1000)
    ap.add_argument("--n-validation", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    excluded = load_exclusions()
    total = args.n_selection + args.n_validation
    # Material mix target: opening 15%, middlegame 35%, late 32%, endgame 18%.
    frac = [0.15, 0.35, 0.32, 0.18]
    quota = [max(1, round(total * f)) for f in frac]
    quota[0] += total - sum(quota)
    need = {i: quota[i] for i in range(4)}

    pools = {i: [] for i in range(4)}
    counts = {i: 0 for i in range(4)}
    rng = random.Random(args.seed)
    seen = set()
    read = kept = 0
    with open(args.source) as fh:
        for line in fh:
            read += 1
            try:
                row = json.loads(line)
                cp = row.get("cp")
                if cp is None or abs(cp) > 800:
                    continue
                board = chess.Board(row["fen"])
            except Exception:
                continue
            if not board.is_valid() or board.is_game_over():
                continue
            if sum(1 for _ in board.legal_moves) < 8:
                continue
            key = pos_key(board)
            if key in excluded or key in seen:
                continue
            seen.add(key)
            s = stratum(len(board.piece_map()))
            counts[s] += 1
            kept += 1
            cap = need[s] * 3
            pool = pools[s]
            # Reservoir sampling: the source file is sorted by FEN string,
            # so an early stop would only see a lexicographic slice.
            if len(pool) < cap:
                pool.append(board.fen())
            else:
                j = rng.randint(0, counts[s] - 1)
                if j < cap:
                    pool[j] = board.fen()
    print(f"read {read} rows, kept {kept} eligible positions: {counts}")

    selection, validation = [], []
    for s in range(4):
        pool = pools[s]
        rng.shuffle(pool)
        # Hash-split so the two sets are disjoint but drawn from the same pool.
        sel = [f for f in pool if int(hashlib.sha256(f.encode()).hexdigest(), 16) % 10 < 7]
        val = [f for f in pool if int(hashlib.sha256(f.encode()).hexdigest(), 16) % 10 >= 7]
        take_sel = min(len(sel), round(need[s] * args.n_selection / total))
        take_val = min(len(val), need[s] - take_sel)
        selection.extend(sel[:take_sel])
        validation.extend(val[:take_val])
        print(f"stratum {s}: pool {len(pool)} -> selection {take_sel}, validation {take_val}")

    rng.shuffle(selection)
    rng.shuffle(validation)
    with open("tools/data/game_selection.txt", "w") as fh:
        fh.write("\n".join(selection) + "\n")
    with open("tools/data/game_validation.txt", "w") as fh:
        fh.write("\n".join(validation) + "\n")

    def describe(name, fens):
        pcs = [len(chess.Board(f).piece_map()) for f in fens]
        print(f"{name}: n={len(fens)} pieces mean {statistics.mean(pcs):.1f} "
              f"median {statistics.median(pcs):.0f} "
              f"share>=29 {sum(p >= 29 for p in pcs) / len(pcs):.2f} "
              f"share<20 {sum(p < 20 for p in pcs) / len(pcs):.2f}")

    describe("selection", selection)
    describe("validation", validation)


if __name__ == "__main__":
    main()
