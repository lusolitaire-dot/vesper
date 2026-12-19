#!/usr/bin/env python3
"""Generate/cache Stockfish reference evals for a FEN list, in parallel.

Each worker owns one Stockfish process (1 thread, fixed nodes), so results
are identical regardless of machine load. The cache is written atomically
(temp file + rename) and can be shared read-only by concurrent evaluators.

Usage:
  .venv/bin/python tools/gen_sf_ref.py --fen-list tools/data/game_selection.txt \
      --cache tools/data/sf_ref_game_150000.json --nodes 150000 --workers 4
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine

SF = "/opt/homebrew/bin/stockfish"


def _work(job):
    # Engine created inside the worker (not via an initializer): spawning
    # Stockfish from a ProcessPoolExecutor initializer deadlocks under
    # macOS `spawn` (observed: workers idle at 0% CPU indefinitely).
    fens, nodes = job
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    eng.configure({"Threads": 1, "Hash": 128})
    out = {}
    try:
        for fen in fens:
            board = chess.Board(fen)
            info = eng.analyse(board, chess.engine.Limit(nodes=nodes))
            score = info["score"].pov(chess.WHITE).score(mate_score=100000)
            out[fen] = {"best": info["pv"][0].uci() if info.get("pv") else None, "eval": score}
    finally:
        eng.quit()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fen-list", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--nodes", type=int, default=150000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    fens = [ln.strip() for ln in open(args.fen_list) if ln.strip()]
    cache = {}
    if os.path.exists(args.cache):
        cache = json.load(open(args.cache))
    missing = [f for f in fens if f not in cache]
    print(f"{len(fens)} positions, {len(cache)} cached, {len(missing)} to generate")
    if missing:
        chunks = [(missing[i:: args.workers], args.nodes) for i in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for part in ex.map(_work, chunks):
                cache.update(part)
        tmp = args.cache + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(cache, fh)
        os.replace(tmp, args.cache)
    print(f"cache ready: {args.cache} ({len(cache)} entries)")


if __name__ == "__main__":
    main()
