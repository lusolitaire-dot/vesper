#!/usr/bin/env python3
"""Bulk lc0 policy-prior labelling, sharded and resumable.

The distilled head is limited by data, not by features: 3,963 labelled
positions for 1,586 parameters. lc0 priors cost ~8 ms/position (metal), so
100k positions is ~15 minutes and needs no Stockfish at all.

Selection is deterministic: same seed -> same FEN list -> same shard split,
so shards can be generated in parallel and re-run after an interruption.

Usage (4 parallel shards, skip already-labelled FENs):
  for i in 0 1 2 3; do
    .venv/bin/python tools/policy_label_lc0.py --n 100000 --shard $i --nshards 4 \
        --out tools/data/lc0_big.$i.jsonl \
        --skip tools/data/lc0_priors_4005.jsonl &
  done
"""
import argparse
import json
import random
import sys
import time

import chess

from policy_lc0 import Lc0


def load_fens(path, seed, skip_epds):
    rng = random.Random(seed)
    with open(path) as f:
        lines = f.readlines()
    rng.shuffle(lines)
    seen = set(skip_epds)
    out = []
    for line in lines:
        try:
            fen = json.loads(line)["fen"]
        except Exception:
            continue
        epd = " ".join(fen.split()[:4])
        if epd in seen:
            continue
        seen.add(epd)
        out.append(fen)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/lichess.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100000,
                    help="total positions across all shards")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--skip", action="append", default=[],
                    help="jsonl files whose FENs must not be re-labelled")
    ap.add_argument("--lc0", default="/opt/homebrew/bin/lc0")
    ap.add_argument("--net", required=True)
    ap.add_argument("--backend", default="metal")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    skip_epds = set()
    for path in args.skip:
        for line in open(path):
            try:
                fen = json.loads(line)["fen"]
            except Exception:
                continue
            skip_epds.add(" ".join(fen.split()[:4]))

    fens = load_fens(args.data, args.seed, skip_epds)
    mine = fens[args.shard::args.nshards][: args.n // args.nshards]
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} of {len(fens)} "
          f"candidate positions (seed {args.seed})", file=sys.stderr, flush=True)

    eng = Lc0(args.lc0, args.net, args.backend, args.threads)
    t0 = time.time()
    written = 0
    with open(args.out, "a") as out:
        for i, fen in enumerate(mine):
            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue
            pri = eng.priors(board.fen())
            if not pri:
                continue
            out.write(json.dumps({"fen": board.fen(), "priors": pri}) + "\n")
            out.flush()
            written += 1
            if written % 200 == 0:
                dt = time.time() - t0
                rate = written / dt
                left = (len(mine) - i - 1) / max(rate, 1e-9)
                print(f"  {written} written  {rate:.1f}/s  ~{left / 60:.1f} min left",
                      file=sys.stderr, flush=True)
    eng.p.stdin.write("quit\n")
    eng.p.stdin.flush()
    try:
        eng.p.wait(timeout=15)
    except Exception:
        eng.p.kill()
    dt = time.time() - t0
    print(f"shard {args.shard}: wrote {written} rows in {dt / 60:.1f} min "
          f"({written / max(dt, 1e-9):.1f}/s)", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
