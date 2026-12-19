#!/usr/bin/env python3
"""Contention-free search-tuning fitness.

Why not `bench` or a match:
  * `bench` is 6 fixed tactical positions; it mis-rank builds (see HANDOFF).
  * Self-play matches need >1000 games to resolve ~15 Elo.
  * Wall-clock `movetime` measurements are ruined when several agents share
    the machine.

So this measures two deterministic, contention-free quantities on a fixed
position set:

  1. ACPL -- average centipawn loss of the engine's move at a *fixed node
     budget*, judged by Stockfish. Lower is better. Fixed nodes means every
     agent gets identical work regardless of CPU contention.
  2. depth -- mean depth reached at a fixed node budget. Higher is better.

Both use cached Stockfish reference evaluations (keyed by FEN), so repeated
candidate runs only pay for one SF evaluation per position.

Usage:
  .venv/bin/python tools/tune_eval.py --engine PATH [--params "k=v,k=v"] \
      --fen-list tools/data/tuning_set.txt --positions 120 --nodes 120000 \
      --label "lmr_base=80"
"""
import argparse
import json
import os
import statistics
import sys

import chess
import chess.engine

sys.path.insert(0, "tools")
from sf_eval import Engine  # noqa: E402

SF = "/opt/homebrew/bin/stockfish"
NET = "tools/nets/nn-6877cd24400e.nnue"


def ref_cache(fens, sf_nodes, cache_path):
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path))
    missing = [f for f in fens if f not in cache]
    if missing:
        sf = chess.engine.SimpleEngine.popen_uci(SF)
        sf.configure({"Threads": 1, "Hash": 128})
        for fen in missing:
            board = chess.Board(fen)
            info = sf.analyse(board, chess.engine.Limit(nodes=sf_nodes))
            score = info["score"].pov(chess.WHITE).score(mate_score=100_000)
            cache[fen] = {"best": info["pv"][0].uci() if info.get("pv") else None, "eval": score}
        sf.quit()
        json.dump(cache, open(cache_path, "w"))
    return cache


def eval_after(sf, board, sf_nodes):
    info = sf.analyse(board, chess.engine.Limit(nodes=sf_nodes))
    return info["score"].pov(chess.WHITE).score(mate_score=100_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="tools/bin/tempest-m5-smp-2026-12-14-policyoff")
    ap.add_argument("--params", default="")
    ap.add_argument("--fen-list", default="tools/data/tuning_set.txt")
    ap.add_argument("--positions", type=int, default=120)
    ap.add_argument("--nodes", type=int, default=120_000)
    ap.add_argument("--sf-nodes", type=int, default=150_000)
    ap.add_argument("--cache", default="")
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    fens = [ln.strip() for ln in open(args.fen_list) if ln.strip()][: args.positions]
    cache_path = args.cache or f"tools/data/sf_ref_{args.sf_nodes}.json"
    cache = ref_cache(fens, args.sf_nodes, cache_path)

    sf = chess.engine.SimpleEngine.popen_uci(SF)
    sf.configure({"Threads": 1, "Hash": 128})

    eng = Engine(args.engine, args.label)
    eng.send(f"setoption name Threads value {args.threads}")
    eng.send("setoption name Hash value 64")
    eng.send(f"setoption name EvalFile value {NET}")
    if args.params:
        eng.send(f"setoption name SearchParams value {args.params}")
    eng.send("isready")

    losses, depths, agree = [], [], 0
    for fen in fens:
        board = chess.Board(fen)
        mover = board.turn
        ref = cache[fen]
        eng.send(f"position fen {fen}")
        seen = []

        def on_info(line):
            if line.startswith("info depth"):
                parts = line.split()
                seen.append(int(parts[parts.index("depth") + 1]))

        eng.send(f"go nodes {args.nodes}")
        uci = eng.wait_bestmove(on_info)
        depths.append(max(seen) if seen else 0)
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if mv not in board.legal_moves:
            continue
        if ref["best"] == uci:
            agree += 1
        board.push(mv)
        ev = eval_after(sf, board, args.sf_nodes)
        delta = (ref["eval"] - ev) if mover == chess.WHITE else (ev - ref["eval"])
        losses.append(max(0, delta))
    eng.close()
    sf.quit()

    acpl = statistics.mean(losses) if losses else float("nan")
    print(
        f"{args.label:<24} ACPL {acpl:6.2f}  depth {statistics.mean(depths):5.2f}  "
        f"SF-best {agree}/{len(losses)}  n={len(losses)}  params='{args.params}'"
    )
    return {"label": args.label, "acpl": acpl, "depth": statistics.mean(depths),
            "agree": agree, "n": len(losses)}


if __name__ == "__main__":
    main()
