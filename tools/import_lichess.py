#!/usr/bin/env python3
"""Import a high-quality slice of the Lichess/Stockfish evaluation corpus.

Source: https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized
(316M deduplicated positions, Stockfish evaluations, CC BY 4.0; derived from
Lichess's CC0 evaluation database).  Parquet is sorted by FEN, so we read
shuffled row groups across all 10 parts for diversity instead of downloading
gigabytes of mostly-unused rows.

Output rows match the schema used by `tools/train_nnue.py`:
    {"fen": ..., "cp": <side-to-move POV centipawns>, "depth": ...}

Filters:
  * `mate` must be null (skip forced mates),
  * |cp| <= --max-cp (skip absurd/decided positions),
  * depth >= --min-depth (label quality),
  * FEN must parse and be a legal position,
  * de-duplicate by EPD (ignores move counters).

    .venv/bin/python tools/import_lichess.py --positions 800000 \
        --min-depth 16 --max-cp 1200 --out tools/lichess.jsonl
"""

import argparse
import json
import random
import sys

import chess
import fsspec
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized/resolve/main/"
COLS = ["fen", "cp", "mate", "depth"]


def read_row_group(fs, part, rg):
    url = BASE + f"train-{part:05d}.parquet"
    with fs.open(url, "rb", block_size=8 * 2**20) as f:
        pf = pq.ParquetFile(f)
        return pf.read_row_group(rg, columns=COLS)


def filter_table(t, min_depth, max_cp):
    cp, mate, depth = t["cp"], t["mate"], t["depth"]
    mask = pc.and_(
        pc.is_null(mate),
        pc.and_(
            pc.is_valid(cp),
            pc.and_(
                pc.greater_equal(depth, min_depth),
                pc.and_(pc.less_equal(cp, max_cp), pc.greater_equal(cp, -max_cp)),
            ),
        ),
    )
    return t.filter(mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=800_000)
    ap.add_argument("--min-depth", type=int, default=16)
    ap.add_argument("--max-cp", type=int, default=1200)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--per-row-group", type=int, default=30_000,
                    help="max candidates sampled from one row group")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="tools/lichess.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    fs = fsspec.filesystem("https")

    # Probe metadata once per part, then shuffle all row groups.
    groups = []
    for part in range(args.parts):
        url = BASE + f"train-{part:05d}.parquet"
        with fs.open(url, "rb", block_size=8 * 2**20) as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                groups.append((part, rg))
    rng.shuffle(groups)
    print(f"{len(groups)} row groups across {args.parts} parts", flush=True)

    seen = set()
    written = 0
    candidates = 0
    rejected = 0
    depth_hist = {}
    with open(args.out, "w") as out:
        for n, (part, rg) in enumerate(groups):
            if written >= args.positions:
                break
            try:
                t = read_row_group(fs, part, rg)
            except Exception as e:  # transient network hiccup
                print(f"  skip part {part} rg {rg}: {e}", flush=True)
                continue
            t = filter_table(t, args.min_depth, args.max_cp)
            if t.num_rows == 0:
                continue
            take = min(args.per_row_group, t.num_rows)
            idx = np_rng.choice(t.num_rows, take, replace=False)
            sel = t.take(idx)
            candidates += take
            for row in sel.to_pylist():
                if written >= args.positions:
                    break
                fen = row["fen"]
                try:
                    board = chess.Board(fen)
                except ValueError:
                    rejected += 1
                    continue
                if not board.is_valid() or board.is_game_over(claim_draw=False):
                    rejected += 1
                    continue
                key = board.epd()
                if key in seen:
                    rejected += 1
                    continue
                seen.add(key)
                cp = int(row["cp"])
                if board.turn == chess.BLACK:
                    cp = -cp
                depth = int(row["depth"])
                depth_hist[depth] = depth_hist.get(depth, 0) + 1
                out.write(json.dumps(
                    {"fen": fen, "cp": cp, "depth": depth, "game": f"{part}-{rg}"}
                ) + "\n")
                written += 1
            if (n + 1) % 5 == 0 or written >= args.positions:
                print(f"  groups {n + 1}/{len(groups)}  written {written}  "
                      f"rejected {rejected}", flush=True)

    print(f"wrote {written} positions to {args.out} "
          f"(candidates {candidates}, rejected {rejected})")
    if depth_hist:
        depths = sorted(depth_hist)
        print("depth range", depths[0], "-", depths[-1],
              "median", depths[len(depths) // 2])


if __name__ == "__main__":
    main()
