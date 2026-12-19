#!/usr/bin/env python3
"""Label a position JSONL by querying UCI engines, optionally in parallel.

    .venv/bin/python tools/label_engine.py --engine /tmp/patricia/engine/patricia \
        --data tools/data/patricia_positions.jsonl --depth 10 \
        --out tools/data/patricia_labels.jsonl --tag pat --workers 4 --resume

Reads rows with a "fen" field and writes them back with
{"cp": ..., "mate": ..., "depth": ...} from the engine's final search info
(side-to-move point of view). Mate scores are kept as `mate` (moves to mate,
positive = side to move mates) and `cp` is set to null.

With --workers N the pending positions are sharded across N engine processes
(each single-threaded); with --resume, positions already present in --out or
any leftover part file are skipped, so an interrupted run loses nothing.
"""
import argparse
import json
import os
import subprocess
import sys

from sf_eval import Engine

PART_SUFFIX = ".part{}.jsonl"


def parse_score(line):
    parts = line.split()
    if "score" not in parts:
        return None
    i = parts.index("score")
    kind, val = parts[i + 1], int(parts[i + 2])
    depth = None
    if "depth" in parts:
        depth = int(parts[parts.index("depth") + 1])
    if kind == "cp":
        return {"cp": val, "mate": None, "depth": depth}
    if kind == "mate":
        return {"cp": None, "mate": val, "depth": depth}
    return None


def done_fens(paths):
    seen = set()
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["fen"])
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut off by a killed process
    return seen


def label_one(eng, row, tag, depth, nodes):
    eng.send(f"position fen {row['fen']}")
    eng.send(f"go nodes {nodes}" if nodes is not None else f"go depth {depth}")
    last = {}

    def on_info(line):
        sc = parse_score(line)
        if sc is not None:
            last.clear()
            last.update(sc)

    eng.wait_bestmove(on_info)
    row[tag] = last if last else {"cp": None, "mate": None, "depth": None}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="cp")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--options", nargs="*", default=[],
                    help='UCI options as "name:value" pairs')
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    # internal: worker shard selection
    ap.add_argument("--_shard", type=int, default=None)
    ap.add_argument("--_shards", type=int, default=None)
    args = ap.parse_args()
    if args.depth is None and args.nodes is None:
        raise SystemExit("need --depth or --nodes")

    rows = [json.loads(line) for line in open(args.data)]
    if args.limit:
        rows = rows[: args.limit]

    # Worker mode: process one shard into its own part file.
    if args._shard is not None:
        part = args.out + PART_SUFFIX.format(args._shard)
        seen = done_fens([args.out, part]) if args.resume else set()
        mine = [r for i, r in enumerate(rows) if i % args._shards == args._shard]
        mine = [r for r in mine if r["fen"] not in seen]
        eng = Engine(args.engine, name=args.tag)
        for opt in args.options:
            name, value = opt.split(":", 1)
            eng.send(f"setoption name {name} value {value}")
        eng.send("isready")
        while eng.p.stdout.readline().strip() != "readyok":
            pass
        with open(part, "a") as out:
            for n, row in enumerate(mine):
                out.write(json.dumps(label_one(eng, row, args.tag, args.depth, args.nodes)) + "\n")
                out.flush()
                if (n + 1) % 2000 == 0:
                    print(f"  [shard {args._shard}] {n + 1}/{len(mine)}", flush=True)
        eng.close()
        return

    parts = [args.out + PART_SUFFIX.format(i) for i in range(args.workers)]
    seen = done_fens([args.out] + parts) if args.resume else set()
    pending = sum(1 for r in rows if r["fen"] not in seen)
    print(f"{len(rows)} rows, {pending} pending, {args.workers} worker(s)", flush=True)

    if args.workers <= 1:
        eng = Engine(args.engine, name=args.tag)
        for opt in args.options:
            name, value = opt.split(":", 1)
            eng.send(f"setoption name {name} value {value}")
        eng.send("isready")
        while eng.p.stdout.readline().strip() != "readyok":
            pass
        mode = "a" if args.resume else "w"
        with open(args.out, mode) as out:
            for n, row in enumerate(r for r in rows if r["fen"] not in seen):
                out.write(json.dumps(label_one(eng, row, args.tag, args.depth, args.nodes)) + "\n")
                out.flush()
                if (n + 1) % 2000 == 0:
                    print(f"  {n + 1}/{pending}", flush=True)
        eng.close()
        return

    procs = []
    for i in range(args.workers):
        cmd = [sys.executable, __file__, "--engine", args.engine, "--data", args.data,
               "--out", args.out, "--tag", args.tag, "--workers", "1",
               "--_shard", str(i), "--_shards", str(args.workers)]
        if args.depth is not None:
            cmd += ["--depth", str(args.depth)]
        if args.nodes is not None:
            cmd += ["--nodes", str(args.nodes)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.resume:
            cmd += ["--resume"]
        if args.options:
            cmd += ["--options", *args.options]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        p.wait()

    # Merge main file (if any) and parts, deduplicated by FEN, ordered like the input.
    order = {r["fen"]: i for i, r in enumerate(rows)}
    merged = {}
    for path in [args.out] + parts:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                merged[r["fen"]] = r
    with open(args.out, "w") as out:
        for fen in sorted(merged, key=lambda f: order.get(f, 0)):
            out.write(json.dumps(merged[fen]) + "\n")
    for part in parts:
        if os.path.exists(part):
            os.remove(part)
    print(f"merged {len(merged)} labeled positions -> {args.out}")


if __name__ == "__main__":
    main()
