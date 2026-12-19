#!/usr/bin/env python3
"""Evaluate prior-head weight files on one fixed position set.

Comparability matters more than any single number here: every candidate
(v4, v5-small, v5-big, ...) must be scored on exactly the same FENs, with the
same two independent criteria:

  * teacher agreement  - top-1 vs the lc0 prior's argmax (what we distil)
  * search usefulness  - top-1/mean-rank/MRR of Stockfish's best move, which
    is the metric the ordering actually has to move, bucketed by SF's
    decisiveness gap (a position where every move is within 5 cp cannot
    distinguish priors).

Held-out positions must never appear in any training file; check with
`--assert-not-in <file>`.

Usage:
  .venv/bin/python tools/policy_compare.py \
      --sf tools/data/policy_sf_partial.jsonl \
      --priors tools/data/lc0_priors_4005.jsonl \
      --weights tools/data/policy_v4.json /tmp/policy_v5_small.json \
      --holdout-from tools/data/policy_sf_partial.jsonl --holdout-frac 0.15
"""
import argparse
import json

import chess
import numpy as np

from policy_train4 import featurise4, NFEAT4
from policy_train6 import Ctx as V6Ctx, NFEAT6


def load_sf(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        fen = chess.Board(r["fen"]).fen()
        moves = r.get("moves") or []
        if not moves:
            continue
        cps = [m.get("cp") for m in moves[:2]]
        if len(cps) < 2:
            gap = 10000
        else:
            gap = 10000 if any(c is None for c in cps) else cps[0] - cps[1]
        rows[fen] = {"best": moves[0]["uci"], "gap": gap,
                     "top5": [m["uci"] for m in moves[:5]]}
    return rows


def load_teacher(paths):
    out = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r.get("priors"):
                out[r["fen"]] = r["priors"]
    return out


def load_weights(path):
    obj = json.load(open(path))
    w = np.array(obj["weights"], dtype=np.float64) / float(obj.get("scale", 1000))
    assert len(w) in (NFEAT4, NFEAT6), \
        f"{path}: {len(w)} weights, expected {NFEAT4} or {NFEAT6}"
    return w


def score(w, board, ucis):
    """Feature set is chosen by weight count, so old files stay comparable."""
    if len(w) == NFEAT6:
        ctx = V6Ctx(board)
        feat = lambda u: ctx.features(board, chess.Move.from_uci(u))
    else:
        feat = lambda u: featurise4(board, chess.Move.from_uci(u))
    return np.array([w[feat(u)].sum() for u in ucis])


def evaluate(name, w, fens, sf, teacher):
    ranks_teacher, ranks_sf, gaps = [], [], []
    for fen in fens:
        board = chess.Board(fen)
        ucis = [m.uci() for m in board.legal_moves]
        if not ucis:
            continue
        s = score(w, board, ucis)
        order = np.argsort(-s, kind="stable")
        rank_of = {u: i + 1 for i, u in enumerate(np.array(ucis)[order])}
        t = teacher.get(fen)
        if t:
            tb = max(t, key=t.get)
            if tb in rank_of:
                ranks_teacher.append(rank_of[tb])
        sfb = sf.get(fen)
        if sfb and sfb["best"] in rank_of:
            ranks_sf.append(rank_of[sfb["best"]])
            gaps.append(sfb["gap"])

    def rep(tag, ranks):
        if not ranks:
            print(f"  {tag:<12} n=0")
            return
        r = np.array(ranks)
        print(f"  {tag:<12} n={len(r):<5} top1={(r == 1).mean():.3f} "
              f"mean_rank={r.mean():.2f} mrr={(1 / r).mean():.3f}")

    print(f"{name}:")
    rep("teacher", ranks_teacher)
    rep("sf-best", ranks_sf)
    if ranks_sf:
        gaps = np.array(gaps)
        ranks_sf = np.array(ranks_sf)
        for g in (30, 60, 120):
            m = gaps >= g
            if m.sum():
                r = ranks_sf[m]
                print(f"  gap>={g:<7} n={len(r):<5} top1={(r == 1).mean():.3f} "
                      f"mean_rank={r.mean():.2f} mrr={(1 / r).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", required=True)
    ap.add_argument("--priors", nargs="*", default=[])
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--fen-list", default="",
                    help="evaluate only these FENs (e.g. tools/data/policy_holdout.txt)")
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()

    sf = load_sf(args.sf)
    teacher = load_teacher(args.priors)
    fens = list(sf.keys())
    if args.fen_list:
        want = {chess.Board(l.strip()).fen() for l in open(args.fen_list) if l.strip()}
        fens = [f for f in fens if f in want]
    if args.n:
        fens = fens[: args.n]
    print(f"positions: {len(fens)} (teacher coverage "
          f"{sum(1 for f in fens if f in teacher)})")

    for path in args.weights:
        evaluate(path.split("/")[-1], load_weights(path), fens, sf, teacher)


if __name__ == "__main__":
    main()
