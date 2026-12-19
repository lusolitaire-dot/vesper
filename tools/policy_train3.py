#!/usr/bin/env python3
"""Distil a borrowed policy head (lc0 priors) into Tempest's sparse features.

lc0's network prior ranks Stockfish's best move at 54.7% top-1 (77.7% on
decisive positions), but costs ~8 ms/eval — 6000x too slow to run inside
search.  This trains the same cheap sparse features Tempest can compute in
Rust (~1-2 us per position for all moves) to imitate lc0's full policy
distribution by cross-entropy (KL) instead of ranking SF's top-5.

Inputs:
  --priors tools/data/lc0_priors_4005.jsonl   (fen -> {uci: p})
  --sf     tools/data/policy_sf_partial.jsonl (SF best moves, for evaluation)

Usage:
  .venv/bin/python tools/policy_train3.py \
      --priors tools/data/lc0_priors_4005.jsonl \
      --sf tools/data/policy_sf_partial.jsonl \
      --out tools/data/policy_v3.json --epochs 20
"""
import argparse
import json
import random

import chess
import numpy as np

from policy_train2 import featurise2, NFEAT2


def load(priors_path, sf_path):
    sf_best = {}
    for line in open(sf_path):
        r = json.loads(line)
        fen = chess.Board(r["fen"]).fen()
        if r.get("moves"):
            sf_best[fen] = r["moves"][0]["uci"]
    rows = []
    for line in open(priors_path):
        r = json.loads(line)
        fen = r["fen"]
        pri = r.get("priors") or {}
        if not pri or fen not in sf_best:
            continue
        rows.append((fen, pri, sf_best[fen]))
    return rows


def build(rows, seed=7):
    data = []
    for fen, pri, best in rows:
        board = chess.Board(fen)
        if not board.is_valid():
            continue
        legal = list(board.legal_moves)
        if not legal or best not in [m.uci() for m in legal]:
            continue
        ucis = [m.uci() for m in legal]
        feats = [featurise2(board, m) for m in legal]
        p = np.array([pri.get(u, 0.0) for u in ucis], dtype=np.float64)
        s = p.sum()
        if s <= 0:
            continue
        p /= s
        data.append((feats, p, ucis.index(best)))
    rng = random.Random(seed)
    rng.shuffle(data)
    return data


def softmax(logits):
    m = logits.max()
    e = np.exp(logits - m)
    return e / e.sum()


def train(data, epochs, lr, seed=7, batch=16):
    rng = np.random.default_rng(seed)
    w = np.zeros(NFEAT2, dtype=np.float64)
    n = len(data)
    order = list(range(n))
    for ep in range(epochs):
        rng.shuffle(order)
        tot = 0.0
        for s in range(0, n, batch):
            grad = np.zeros(NFEAT2)
            idxs = order[s:s + batch]
            for i in idxs:
                feats, p, _ = data[i]
                logits = np.array([w[f].sum() for f in feats])
                q = softmax(logits)
                d = q - p
                for m, fi in enumerate(feats):
                    if d[m] != 0.0:
                        for f in fi:
                            grad[f] += d[m]
                tot += float(-np.sum(p * np.log(np.maximum(q, 1e-12))))
            grad /= len(idxs)
            w -= lr * grad
        print(f"epoch {ep + 1}: mean CE {tot / n:.4f}")
    return w


def evaluate(w, data, label):
    ranks, agree = [], 0
    for feats, p, best in data:
        scores = np.array([w[f].sum() for f in feats])
        order = np.argsort(-scores).tolist()
        ranks.append(order.index(best) + 1)
        if order[0] == int(np.argmax(p)):
            agree += 1
    r = np.array(ranks)
    print(f"{label}: n={len(r)} top1={(r == 1).mean():.3f} mean_rank={r.mean():.2f} "
          f"mrr={(1 / r).mean():.3f} matches_lc0_top={agree / len(r):.3f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--out", default="tools/data/policy_v3.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()

    rows = load(args.priors, args.sf)
    print(f"positions: {len(rows)}")
    data = build(rows)
    n_hold = int(len(data) * args.holdout)
    hold, tr = data[:n_hold], data[n_hold:]
    print(f"train {len(tr)} holdout {len(hold)}")

    w = train(tr, args.epochs, args.lr)
    evaluate(w, hold, "v3 holdout")

    wi = np.clip(np.round(w * 1000), -32767, 32767).astype(int).tolist()
    json.dump({"nfeat": NFEAT2, "scale": 1000, "weights": wi}, open(args.out, "w"))
    print(f"wrote {args.out} ({len(wi)} weights)")


if __name__ == "__main__":
    main()
