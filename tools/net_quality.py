#!/usr/bin/env python3
"""Measure a Stockfish-15-format net against centipawn labels.

    .venv/bin/python tools/net_quality.py --net tools/nets/nn-6877cd24400e.nnue \
        --data tools/lichess_test.jsonl --limit 4000

Labels may be a top-level {"cp": ...} or an {"sf": {"cp": ...}} entry; both are
side-to-move centipawns with pawn = 100. Prints RMSE/MAE/correlation of the net
(in the same units) plus the RMSE of always predicting zero as a baseline.
"""
import argparse
import json

import chess
import numpy as np

from sf_nnue import SfNet

PAWN_VALUE_EG = 208


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--stride", type=int, default=1,
                    help="take every Nth row (spreads over sorted datasets)")
    args = ap.parse_args()

    net = SfNet(args.net)
    pred, target = [], []
    with open(args.data) as f:
        for i, line in enumerate(f):
            if len(pred) >= args.limit:
                break
            if i % args.stride:
                continue
            r = json.loads(line)
            entry = r.get("sf", r)
            if entry.get("mate") is not None or entry.get("cp") is None:
                continue
            board = chess.Board(r["fen"])
            pred.append(net.evaluate(board) * 100 / PAWN_VALUE_EG)
            target.append(entry["cp"])

    pred = np.array(pred, float)
    target = np.array(target, float)
    err = pred - target
    print(f"n {len(pred)}")
    print(f"rmse {np.sqrt((err ** 2).mean()):7.1f}   mae {np.abs(err).mean():7.1f}")
    print(f"bias {err.mean():+7.1f}   corr {np.corrcoef(pred, target)[0, 1]:+.3f}")
    print(f"predict-0 rmse {np.sqrt((target ** 2).mean()):7.1f}   target std {target.std():7.1f}")


if __name__ == "__main__":
    main()
