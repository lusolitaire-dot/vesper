#!/usr/bin/env python3
"""Policy prior v4: lc0 distillation with Rust-portable features only.

v2/v3 used `gives_check` and post-move `attacked_to`, both of which need a
make/unmake per candidate move in Rust (~30x per node) — too slow to run in
search.  v4 keeps only features Tempest can compute with bitboard tests:

  v1 base: piece x from, piece x to, victim x to, promo x to,
           capture/pawn/castle x phase, from-to geometry    (1566)
  + approximate SEE sign of the move x phase                (12)
  + destination defended by the opponent BEFORE the move x phase (4)
  + origin attacked by the opponent (escape) x phase        (4)

Total 1586, same training target as v3 (lc0 prior distribution, KL).

Usage:
  .venv/bin/python tools/policy_train4.py \
      --priors tools/data/lc0_priors_4005.jsonl \
      --sf tools/data/policy_sf_partial.jsonl \
      --out tools/data/policy_v4.json --epochs 20
"""
import argparse
import json
import random

import chess
import numpy as np

from policy_train import NFEAT, featurise, phase_bucket

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20_000}

OFF_SEE = NFEAT            # 12
OFF_DEF = NFEAT + 12       # 4
OFF_ESC = NFEAT + 16       # 4
NFEAT4 = NFEAT + 20


def see_sign(board, move):
    if not board.is_capture(move):
        return 0
    captured = board.piece_at(move.to_square)
    victim = VAL[captured.piece_type] if captured else VAL[chess.PAWN]
    mover = VAL[board.piece_at(move.from_square).piece_type]
    defenders = board.attackers(not board.turn, move.to_square)
    if not defenders:
        return 1
    cheapest = min(VAL[board.piece_at(d).piece_type] for d in defenders)
    if cheapest < mover and victim <= cheapest:
        return -1
    return 1 if victim > cheapest else 0


def featurise4(board, move):
    idx = featurise(board, move)
    pb = phase_bucket(board)
    s = see_sign(board, move)
    if s:
        idx.append(OFF_SEE + pb * 3 + (s + 1))
    opponent = not board.turn
    # Pre-move defenders of the destination (still ignores the captured piece,
    # which is exactly what the Rust side can compute without make/unmake).
    if board.is_attacked_by(opponent, move.to_square):
        idx.append(OFF_DEF + pb)
    if board.is_attacked_by(opponent, move.from_square):
        idx.append(OFF_ESC + pb)
    return idx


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
        if pri and fen in sf_best:
            rows.append((fen, pri, sf_best[fen]))
    return rows


def build(rows, seed=7):
    data = []
    for fen, pri, best in rows:
        board = chess.Board(fen)
        if not board.is_valid():
            continue
        legal = list(board.legal_moves)
        if not legal:
            continue
        ucis = [m.uci() for m in legal]
        if best not in ucis:
            continue
        feats = [featurise4(board, m) for m in legal]
        p = np.array([pri.get(u, 0.0) for u in ucis])
        s = p.sum()
        if s <= 0:
            continue
        p /= s
        data.append((feats, p, ucis.index(best)))
    rng = random.Random(seed)
    rng.shuffle(data)
    return data


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def train(data, epochs, lr, batch=16, seed=7):
    rng = np.random.default_rng(seed)
    w = np.zeros(NFEAT4)
    order = list(range(len(data)))
    for ep in range(epochs):
        rng.shuffle(order)
        tot = 0.0
        for s in range(0, len(data), batch):
            grad = np.zeros(NFEAT4)
            idxs = order[s:s + batch]
            for i in idxs:
                feats, p, _ = data[i]
                q = softmax(np.array([w[f].sum() for f in feats]))
                d = q - p
                for m, fi in enumerate(feats):
                    if d[m]:
                        for f in fi:
                            grad[f] += d[m]
                tot += float(-np.sum(p * np.log(np.maximum(q, 1e-12))))
            grad /= len(idxs)
            w -= lr * grad
        print(f"epoch {ep + 1}: mean CE {tot / len(data):.4f}")
    return w


def evaluate(w, data, label):
    ranks = []
    for feats, p, best in data:
        order = np.argsort(-np.array([w[f].sum() for f in feats])).tolist()
        ranks.append(order.index(best) + 1)
    r = np.array(ranks)
    print(f"{label}: n={len(r)} top1={(r == 1).mean():.3f} mean_rank={r.mean():.2f} "
          f"mrr={(1 / r).mean():.3f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--out", default="tools/data/policy_v4.json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()

    rows = load(args.priors, args.sf)
    data = build(rows)
    n_hold = int(len(data) * args.holdout)
    hold, tr = data[:n_hold], data[n_hold:]
    print(f"positions {len(data)} train {len(tr)} holdout {len(hold)}")
    w = train(tr, args.epochs, args.lr)
    evaluate(w, hold, "v4 holdout")
    wi = np.clip(np.round(w * 1000), -32767, 32767).astype(int).tolist()
    json.dump({"nfeat": NFEAT4, "scale": 1000, "weights": wi},
              open(args.out, "w"))
    print(f"wrote {args.out} ({len(wi)} weights)")


if __name__ == "__main__":
    main()
