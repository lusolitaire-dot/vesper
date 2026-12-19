#!/usr/bin/env python3
"""Compare static evaluations against Stockfish labels.

Reports RMSE / MAE / correlation for
  * the handcrafted eval (`eval`),
  * the NNUE net (`nnueeval`, if --net is given),
on a held-out slice of a `gen_data.py` jsonl file.

    .venv/bin/python tools/eval_quality.py --data tools/data.jsonl --net tools/nnue.bin --limit 2000
"""

import argparse
import json
import sys

import numpy as np


def query(engine_cmd, lines):
    """Send `lines` (list of (position_line, command)) and collect the values."""
    import subprocess

    p = subprocess.Popen(
        engine_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    out = []
    try:
        p.stdin.write("uci\n")
        while "uciok" not in p.stdout.readline():
            pass
        for opt in lines.get("options", []):
            p.stdin.write(opt + "\n")
        p.stdin.write("isready\n")
        while "readyok" not in p.stdout.readline():
            pass
        for pos_line, cmd in lines["queries"]:
            p.stdin.write(pos_line + "\n")
            p.stdin.write(cmd + "\n")
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("engine closed unexpectedly")
                if line.startswith("info string static eval") or line.startswith("info string nnue"):
                    out.append(int(line.split()[-1]))
                    break
        p.stdin.write("quit\n")
    finally:
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
    return out


def stats(name, pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    err = pred - target
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    corr = float(np.corrcoef(pred, target)[0, 1]) if len(pred) > 1 else 0.0
    print(f"{name:12s}  RMSE {rmse:7.1f}  MAE {mae:6.1f}  corr {corr:.3f}")
    return rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/data.jsonl")
    ap.add_argument("--net", default="")
    ap.add_argument("--engine", default="./target/release/tempest")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N rows (train set)")
    args = ap.parse_args()

    rows = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print("no data", file=sys.stderr)
        sys.exit(1)
    rows = rows[args.skip: args.skip + args.limit]
    fens = [r["fen"] for r in rows]
    target = [r["cp"] for r in rows]

    # Handcrafted baseline must run without a net loaded, because `eval`
    # delegates to NNUE whenever one is active.
    hand = query(args.engine, {"options": [],
                               "queries": [(f"position fen {f}", "eval") for f in fens]})
    stats("handcrafted", hand, target)

    if args.net:
        nn = query(args.engine, {"options": [f"setoption name EvalFile value {args.net}"],
                                 "queries": [(f"position fen {f}", "nnueeval") for f in fens]})
        stats("nnue", nn, target)


if __name__ == "__main__":
    main()
