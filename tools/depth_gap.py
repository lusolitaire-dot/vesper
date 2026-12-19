#!/usr/bin/env python3
"""Depth-at-equal-nodes comparison: Tempest vs a Stockfish reference.

Runs each engine single-threaded on a fixed position set with `go nodes N`
and reports the last reported iterative-deepening depth (and seldepth).

Why fixed nodes: it removes time-management and NPS differences, isolating
search *efficiency* (nodes spent to reach a ply). Depth parity is a coarse
but stable proxy; pair it with time-to-depth for practical strength.

Usage:
  .venv/bin/python tools/depth_gap.py --engine tools/bin/tempest-m5-smp-2026-12-10 \
      --engine-opt "name EvalFile value tools/nets/nn-6877cd24400e.nnue" \
      --sf /path/to/stockfish19 --nodes 100000,300000,1000000
"""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sf_eval import Engine  # noqa: E402

POSITIONS = {
    "startpos": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "open-e4e5": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "sicilian": "r1bqkb1r/pp1ppppp/2n2n2/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 4",
    "qgd-mid": "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7",
    "ki-mid": "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/1PN1PN2/PB2BPPP/R2Q1RK1 w - - 0 10",
    # Deliberately NOT mate-in-N positions: once a mate is proven both
    # engines return immediately and their "depth" counter runs away
    # (SF reports depth 245 at 20k nodes), which is not comparable.
    "sharp-mid": "r4rk1/1bq1bppp/p1n1pn2/1p1p4/3P4/P1NBPN2/1PQ2PPP/R1B2RK1 w - - 0 1",
    "endgame": "8/2p2ppk/1p5p/p7/P1P5/1P3P1P/5PK1/3q4 w - - 0 1",
}


def run(path, fen, nodes, opts, threads=1):
    e = Engine(path, Path(path).name)
    e.send(f"setoption name Threads value {threads}")
    e.send("setoption name Hash value 256")
    for o in opts:
        e.send(f"setoption {o}")
    e.send(f"position fen {fen}")
    depths, seldepths = [], []
    best = None
    mate = False

    def on_info(line):
        nonlocal mate
        p = line.split()
        if "mate" in p:
            mate = True
        if "depth" in p:
            try:
                depths.append(int(p[p.index("depth") + 1]))
                if "seldepth" in p:
                    seldepths.append(int(p[p.index("seldepth") + 1]))
            except (ValueError, IndexError):
                pass

    e.send(f"go nodes {nodes}")
    best = e.wait_bestmove(on_info)
    e.close()
    if mate:
        return None, None, best
    depth = max(depths) if depths else 0
    seldepth = max(seldepths) if seldepths else 0
    return depth, seldepth, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Tempest binary")
    ap.add_argument("--engine-opt", action="append", default=[])
    ap.add_argument("--sf", required=True, help="Stockfish reference binary")
    ap.add_argument("--sf-opt", action="append", default=[])
    ap.add_argument("--nodes", default="100000,300000,1000000")
    ap.add_argument("--positions", default="", help="comma-separated names")
    ap.add_argument("--hash-tt", type=int, default=256)
    ap.add_argument("--csv", default="", help="write per-position rows to CSV")
    args = ap.parse_args()

    names = [n for n in args.positions.split(",") if n] or list(POSITIONS)
    budgets = [int(n) for n in args.nodes.split(",")]

    rows = []
    for budget in budgets:
        gaps = []
        print(f"\n=== nodes {budget:,} (1 thread) ===")
        print(f"{'position':<12} {'Tempest':>8} {'SF':>4} {'gap':>5}")
        for name in names:
            fen = POSITIONS[name]
            td, ts, _ = run(args.engine, fen, budget, args.engine_opt)
            sd, ss, _ = run(args.sf, fen, budget, args.sf_opt)
            if td is None or sd is None:
                print(f"{name:<12} {'mate':>8} {'mate':>4} {'n/a':>5}")
                rows.append((budget, name, "mate", "", "mate", "", ""))
                continue
            gap = td - sd
            gaps.append(gap)
            print(f"{name:<12} {td:>4} s{ts:<3} {sd:>4}  {gap:>+4}")
            rows.append((budget, name, td, ts, sd, ss, gap))
        print(f"mean gap: {statistics.mean(gaps):+.1f} ply "
              f"(min {min(gaps):+d}, max {max(gaps):+d})")

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("nodes,position,tempest_depth,tempest_seldepth,sf_depth,sf_seldepth,gap\n")
            for r in rows:
                f.write(",".join(str(x) for x in r) + "\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
