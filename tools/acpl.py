#!/usr/bin/env python3
"""Move-quality test: average centipawn loss (ACPL) against Stockfish.

Self-play between two near-identical builds is a weak instrument: high draw
rate, shared blind spots, and +/-60 Elo noise at 128 games. Node counts are
only a *speed* proxy and can improve while play gets worse. This measures the
thing that actually matters at a fixed movetime: how much evaluation the
engine's chosen move gives up compared with Stockfish's own best move.

For each FEN:
  1. Stockfish picks its best move and we evaluate the position after it.
  2. Each candidate engine plays a move at a fixed movetime.
  3. We evaluate the position after that move.
  loss = (eval_after_best - eval_after_move), signed for the side that moved.

Lower mean ACPL is better. A build that is genuinely better-ordered should
lose fewer centipawns, even if its node counts look unremarkable.

Usage:
  .venv/bin/python tools/acpl.py A B [--positions 200] [--movetime 50]
"""
import argparse
import statistics
import sys

import chess
import chess.engine

sys.path.insert(0, "tools")
from sf_eval import Engine  # noqa: E402

NET = "tools/nets/nn-6877cd24400e.nnue"
SF = "/opt/homebrew/bin/stockfish"


def sf_eval(engine, board, nodes=200_000):
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
    score = info["score"].pov(chess.WHITE).score(mate_score=100_000)
    return score


def sf_best(engine, board, nodes=400_000):
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
    score = info["score"].pov(chess.WHITE).score(mate_score=100_000)
    move = info["pv"][0] if info.get("pv") else info["move"]
    return move, score


def engine_move(path, fens, movetime):
    eng = Engine(path, "x")
    eng.send("setoption name Threads value 1")
    eng.send("setoption name Hash value 64")
    eng.send(f"setoption name EvalFile value {NET}")
    eng.send("isready")
    moves = []
    for fen in fens:
        eng.send(f"position fen {fen}")
        eng.send(f"go movetime {movetime}")
        moves.append(eng.wait_bestmove())
    eng.close()
    return moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--movetime", type=int, default=50)
    ap.add_argument("--fen-list", default="tools/data/policy_holdout.txt")
    args = ap.parse_args()

    fens = [ln.strip() for ln in open(args.fen_list) if ln.strip()][: args.positions]
    sf = chess.engine.SimpleEngine.popen_uci(SF)
    sf.configure({"Threads": 2, "Hash": 256})

    ref = []
    for fen in fens:
        board = chess.Board(fen)
        best, ev_best = sf_best(sf, board)
        ref.append((board.turn, best, ev_best))

    losses = {}
    for name, path in (("A", args.a), ("B", args.b)):
        moves = engine_move(path, fens, args.movetime)
        loss = []
        for fen, (mover, best, ev_best), uci in zip(fens, ref, moves):
            board = chess.Board(fen)
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                loss.append(None)
                continue
            if mv not in board.legal_moves:
                loss.append(None)
                continue
            board.push(mv)
            ev = sf_eval(sf, board)
            delta = (ev_best - ev) if mover == chess.WHITE else (ev - ev_best)
            loss.append(max(0, delta))
        losses[name] = loss
        clean = [x for x in loss if x is not None]
        print(
            f"{name} {path}: ACPL {statistics.mean(clean):.1f} "
            f"median {statistics.median(clean):.0f} n={len(clean)}",
            flush=True,
        )
    sf.quit()

    a, b = losses["A"], losses["B"]
    diffs = [y - x for x, y in zip(a, b) if x is not None and y is not None]
    print(f"paired B-A ACPL: mean {statistics.mean(diffs):+.1f} median {statistics.median(diffs):+.0f}")
    print(f"B better (lower ACPL): {sum(1 for d in diffs if d < 0)}/{len(diffs)}, "
          f"worse: {sum(1 for d in diffs if d > 0)}, tied: {sum(1 for d in diffs if d == 0)}")


if __name__ == "__main__":
    main()
