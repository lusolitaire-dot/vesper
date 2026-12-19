#!/usr/bin/env python3
"""Diagnostics for the linear policy prior: where does it actually beat MVV-LVA?

Aggregate top-1 accuracy hides the only regime that matters for search
ordering: positions with a clearly best move.  On quiet, near-equal
positions any ordering is fine.

Metrics are reported by "decisiveness" bucket = cp gap between the SF
best move and the SF second choice:
  * gap >= 0 (all), >= 30, >= 60, >= 120 cp
and by phase (piece count).

Usage:
  .venv/bin/python tools/policy_eval.py --data tools/data/policy_sf_partial.jsonl \
      --weights tools/data/policy_weights_4005.json
"""
import argparse
import json

import chess
import numpy as np

from policy_train import featurise, NFEAT

try:
    from policy_train2 import featurise2, NFEAT2
except Exception:  # pragma: no cover
    featurise2, NFEAT2 = None, -1

VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}


def heuristic_rank(board, best_uci):
    def h2(mv):
        s = 0
        if mv.promotion:
            s += 800_000 + VAL[mv.promotion]
        if board.is_capture(mv):
            vic = board.piece_at(mv.to_square)
            v = VAL[vic.piece_type] if vic else 100
            att = board.piece_at(mv.from_square)
            a = VAL[att.piece_type] if att else 0
            s += 100 * v - a
        return s

    legal = list(board.legal_moves)
    ucis = [m.uci() for m in sorted(legal, key=lambda mv: -h2(mv))]
    return ucis.index(best_uci) + 1 if best_uci in ucis else len(ucis)


def bucket(n_pieces):
    if n_pieces >= 28:
        return "opening"
    if n_pieces >= 20:
        return "middlegame"
    if n_pieces >= 12:
        return "late-mid"
    return "endgame"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()

    obj = json.load(open(args.weights))
    w = np.array(obj["weights"], dtype=np.float64) / obj.get("scale", 1000)
    if len(w) == NFEAT2 and featurise2 is not None:
        feat = featurise2
        print("features: v2 (tactical)")
    else:
        feat = featurise
        assert len(w) == NFEAT, (len(w), NFEAT)
        print("features: v1")

    rows = []
    for line in open(args.data):
        row = json.loads(line)
        moves = [m for m in row.get("moves", []) if m.get("uci")]
        if len(moves) < 2:
            continue
        rows.append(row)

    # Match policy_train's split exactly: seed-7 shuffle of all rows.
    import random
    rng = random.Random(7)
    order = list(range(len(rows)))
    rng.shuffle(order)
    n_hold = int(len(order) * args.holdout)
    hold_idx = set(order[:n_hold])

    stats = {}
    for i, row in enumerate(rows):
        if i not in hold_idx:
            continue
        board = chess.Board(row["fen"])
        if not board.is_valid():
            continue
        moves = row["moves"]
        best = moves[0]["uci"]
        # Mate scores are stored as cp=null; treat them as fully decisive.
        cps = [m.get("cp") for m in moves[:2]]
        gap = 10000 if any(c is None for c in cps) else cps[0] - cps[1]

        legal = list(board.legal_moves)
        ucis = [m.uci() for m in legal]
        if best not in ucis:
            continue
        scores = np.array([w[feat(board, m)].sum() for m in legal])
        pol_rank = int(np.argsort(-scores).tolist().index(ucis.index(best))) + 1
        heu_rank = heuristic_rank(board, best)
        ph = bucket(len(board.piece_map()))

        for tag, cond in (
            ("all", True),
            ("gap>=30", gap >= 30),
            ("gap>=60", gap >= 60),
            ("gap>=120", gap >= 120),
        ):
            if not cond:
                continue
            k = (tag, ph)
            d = stats.setdefault(k, {"n": 0, "p1": 0, "h1": 0, "pr": 0, "hr": 0})
            d["n"] += 1
            d["p1"] += pol_rank == 1
            d["h1"] += heu_rank == 1
            d["pr"] += pol_rank
            d["hr"] += heu_rank

    print(f"{'bucket':<10} {'phase':<11} {'n':>5} {'pol top1':>8} {'heu top1':>8} "
          f"{'pol rank':>8} {'heu rank':>8}")
    for (tag, ph), d in sorted(stats.items()):
        n = d["n"]
        print(f"{tag:<10} {ph:<11} {n:>5} {d['p1']/n:>8.3f} {d['h1']/n:>8.3f} "
              f"{d['pr']/n:>8.2f} {d['hr']/n:>8.2f}")

    # Aggregate over phases for the headline buckets.
    print()
    for tag in ("all", "gap>=30", "gap>=60", "gap>=120"):
        tot = {"n": 0, "p1": 0, "h1": 0, "pr": 0, "hr": 0}
        for (t, _), d in stats.items():
            if t == tag:
                for key in tot:
                    tot[key] += d[key]
        n = tot["n"]
        if n:
            print(f"{tag:<10} n={n:<5} policy top1 {tot['p1']/n:.3f} "
                  f"vs heuristic {tot['h1']/n:.3f} | mean rank "
                  f"{tot['pr']/n:.2f} vs {tot['hr']/n:.2f}")


if __name__ == "__main__":
    main()
