#!/usr/bin/env python3
"""Policy prior v2: tactical features + pairwise logistic objective.

v1 result (2026-12-14): linear prior on quiet-structure features ties
MVV-LVA overall but LOSES on decisive positions (top1 .289 vs .356 at
gap>=60 cp), because it has no way to see checks, SEE, or hanging pieces.

v2 adds only features Tempest can compute cheaply in Rust:
  * gives check                         x phase (4)
  * approximate SEE sign of captures    x phase (4*3)
  * destination attacked after the move x phase (4)   [hanging piece]
  * origin was attacked before the move x phase (4)   [escape]
and trains with a pairwise logistic objective (best vs each alternative)
instead of Plackett-Luce over 5 ranks, which dilutes decisive positions.

Usage:
  .venv/bin/python tools/policy_train2.py --data tools/data/policy_sf_partial.jsonl \
      --out tools/data/policy_v2.json --epochs 15
"""
import argparse
import json
import random

import chess
import numpy as np

from policy_train import NFEAT, featurise, phase_bucket

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# v2 extension, appended after v1 features.
OFF_CHECK = NFEAT                     # 4  (x phase)
OFF_SEE = NFEAT + 4                   # 12 (x phase, sign -1/0/+1)
OFF_HANG = NFEAT + 16                 # 4  (destination attacked)
OFF_ESCAPE = NFEAT + 20               # 4  (origin attacked)
NFEAT2 = NFEAT + 24


def see_sign(board, move):
    """Cheap SEE sign: -1/0/+1. Approximate but deterministic."""
    if not board.is_capture(move):
        return 0
    captured = board.piece_at(move.to_square)
    victim = VAL[captured.piece_type] if captured else VAL[chess.PAWN]  # ep
    mover = VAL[board.piece_at(move.from_square).piece_type]
    defenders = board.attackers(not board.turn, move.to_square)
    if not defenders:
        return 1
    cheapest = min(
        VAL[(board.piece_at(d).piece_type if board.piece_at(d) else chess.PAWN)]
        for d in defenders
    )
    if cheapest < mover and victim <= cheapest:
        return -1
    return 1 if victim > cheapest else 0


def featurise2(board, move):
    idx = featurise(board, move)
    pb = phase_bucket(board)
    gives_check = board.gives_check(move)
    if gives_check:
        idx.append(OFF_CHECK + pb)
    s = see_sign(board, move)
    if s:
        idx.append(OFF_SEE + pb * 3 + (s + 1))
    attacked_from = board.is_attacked_by(not board.turn, move.from_square)
    board.push(move)
    attacked_to = board.is_attacked_by(board.turn, move.to_square)
    board.pop()
    if attacked_to:
        idx.append(OFF_HANG + pb)
    if attacked_from:
        idx.append(OFF_ESCAPE + pb)
    return idx


def load(path):
    rows = []
    for line in open(path):
        row = json.loads(line)
        moves = [m for m in row.get("moves", []) if m.get("uci")]
        if len(moves) < 2:
            continue
        rows.append((row["fen"], [m["uci"] for m in moves]))
    return rows


def build(rows, seed=7):
    data = []
    for fen, ranked in rows:
        board = chess.Board(fen)
        if not board.is_valid():
            continue
        legal = list(board.legal_moves)
        if not legal:
            continue
        ucis = [m.uci() for m in legal]
        if ranked[0] not in ucis:
            continue
        feats = [featurise2(board, m) for m in legal]
        data.append((feats, ucis.index(ranked[0])))
    rng = random.Random(seed)
    rng.shuffle(data)
    return data


def train(data, epochs, lr, wd, seed=7):
    rng = np.random.default_rng(seed)
    w = np.zeros(NFEAT2, dtype=np.float64)
    n = len(data)
    order = list(range(n))
    for ep in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for i in order:
            feats, best = data[i]
            fb = np.zeros(NFEAT2)
            for f in feats[best]:
                fb[f] += 1.0
            grad = np.zeros(NFEAT2)
            for j, fj in enumerate(feats):
                if j == best:
                    continue
                diff = np.zeros(NFEAT2)
                for f in feats[best]:
                    diff[f] += 1
                for f in fj:
                    diff[f] -= 1
                margin = w @ diff
                # logistic loss on P(best beats j)
                p = 1.0 / (1.0 + np.exp(-margin))
                grad += (p - 1.0) * diff
            # average over alternatives, L2
            grad /= max(1, len(feats) - 1)
            grad += wd * w
            w -= lr * grad
            total += float(np.abs(grad).sum())
        print(f"epoch {ep + 1}: mean |grad| {total / max(1, n):.4f}")
    return w


def evaluate(w, data, label, gaps=None):
    ranks = []
    for idx, (feats, best) in enumerate(data):
        scores = np.array([w[f].sum() for f in feats])
        order = np.argsort(-scores).tolist()
        ranks.append(order.index(best) + 1)
    r = np.array(ranks)
    print(f"{label}: n={len(r)} top1={(r == 1).mean():.3f} mean_rank={r.mean():.2f} "
          f"median={int(np.median(r))} mrr={(1 / r).mean():.3f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="tools/data/policy_v2.json")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()

    rows = load(args.data)
    print(f"positions: {len(rows)}")
    data = build(rows)
    n_hold = int(len(data) * args.holdout)
    hold, tr = data[:n_hold], data[n_hold:]
    print(f"train {len(tr)} holdout {len(hold)}")

    w = train(tr, args.epochs, args.lr, args.wd)
    evaluate(w, hold, "v2 holdout")

    wi = np.clip(np.round(w * 1000), -32767, 32767).astype(int).tolist()
    json.dump({"nfeat": NFEAT2, "scale": 1000, "weights": wi}, open(args.out, "w"))
    print(f"wrote {args.out} ({len(wi)} weights)")


if __name__ == "__main__":
    main()
