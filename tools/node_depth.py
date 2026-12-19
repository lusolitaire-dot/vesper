#!/usr/bin/env python3
"""Equal-node search comparison: does build B reach more depth than build A
on the same node budget? Node counts from `bench` can fall for two very
different reasons -- a genuinely better-ordered search, or a search that is
smaller but weaker. Fixed nodes removes the throughput variable and depth is
the only thing that can improve, so this is the fair gate for ordering work.

Usage:
  .venv/bin/python tools/node_depth.py A B [--nodes N] [--positions K] [--threads T]
"""
import argparse
import statistics
import sys

sys.path.insert(0, "tools")
from sf_eval import Engine  # noqa: E402

NET = "tools/nets/nn-6877cd24400e.nnue"


def run(path, fens, nodes, threads, params=""):
    eng = Engine(path, "x")
    eng.send(f"setoption name Threads value {threads}")
    eng.send("setoption name Hash value 64")
    eng.send(f"setoption name EvalFile value {NET}")
    if params:
        eng.send(f"setoption name SearchParams value {params}")
    eng.send("isready")
    depths, moves, times = [], [], []
    import time

    for fen in fens:
        eng.send(f"position fen {fen}")
        seen = []

        def on_info(line):
            if line.startswith("info depth"):
                parts = line.split()
                seen.append(int(parts[parts.index("depth") + 1]))

        t0 = time.time()
        eng.send(f"go nodes {nodes}")
        moves.append(eng.wait_bestmove(on_info))
        times.append(time.time() - t0)
        depths.append(max(seen) if seen else 0)
    eng.close()
    return depths, moves, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--nodes", type=int, default=200_000)
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--a-params", default="")
    ap.add_argument("--b-params", default="")
    ap.add_argument("--fen-list", default="tools/data/policy_holdout.txt")
    args = ap.parse_args()

    fens = [ln.strip() for ln in open(args.fen_list) if ln.strip()][: args.positions]
    out = {}
    for name, path, params in (("A", args.a, args.a_params), ("B", args.b, args.b_params)):
        d, m, t = run(path, fens, args.nodes, args.threads, params)
        out[name] = (d, m)
        print(
            f"{name} {path}: mean depth {statistics.mean(d):.2f} "
            f"median {statistics.median(d):.0f} mean {statistics.mean(t) * 1000:.0f} ms",
            flush=True,
        )
    da, ma = out["A"]
    db, mb = out["B"]
    deltas = [y - x for x, y in zip(da, db)]
    same = sum(1 for x, y in zip(ma, mb) if x == y)
    print(f"identical moves: {same}/{len(ma)}")
    print(
        "depth delta (B-A): "
        f"mean {statistics.mean(deltas):+.2f}, "
        + ", ".join(
            f"{k:+d}:{deltas.count(k)}" for k in sorted(set(deltas))
        )
    )
    deeper = sum(1 for d in deltas if d > 0)
    shallower = sum(1 for d in deltas if d < 0)
    print(f"B deeper {deeper}, shallower {shallower}, equal {len(deltas) - deeper - shallower}")


if __name__ == "__main__":
    main()
