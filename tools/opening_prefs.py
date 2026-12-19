#!/usr/bin/env python3
"""Rank opening moves by Tempest M5's own search.

Tempest has no opening book and no MultiPV, so "preference" has to be
measured.  For each candidate move in a root position we push the move and
ask the engine to search the resulting position; the score is negated into
the mover's point of view.  A move is preferred when the position it leaves
scores better for the mover.

usage:
    python tools/opening_prefs.py                 # all roots, depth 14
    python tools/opening_prefs.py --depth 18
    python tools/opening_prefs.py --json /tmp/prefs.json
"""

import argparse
import json

import chess
import chess.engine

ROOTS = [
    ("White to move (start)", []),
    ("Black vs 1.e4", ["e2e4"]),
    ("Black vs 1.d4", ["d2d4"]),
    ("Black vs 1.c4", ["c2c4"]),
    ("Black vs 1.Nf3", ["g1f3"]),
]


def cp_of(score, colour):
    """Score in centipawns from `colour`'s point of view."""
    s = score.pov(colour)
    if s.is_mate():
        mate = s.mate()
        # near-infinite score, encoding mate distance for ordering
        return (100000 - abs(mate) * 100) * (1 if mate > 0 else -1)
    return s.score()


def rank(engine, board, depth):
    mover = board.turn
    rows = []
    for move in board.legal_moves:
        san = board.san(move)
        board.push(move)
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        # `info["score"]` is from the side to move (the opponent); report
        # the mover's view by asking for the mover's colour directly.
        cp = cp_of(info["score"], mover)
        reply = info.get("pv", [None])[0]
        rows.append({
            "uci": move.uci(),
            "san": san,
            "cp": cp,
            "reply": reply.uci() if reply is not None else None,
        })
        board.pop()
    rows.sort(key=lambda r: -r["cp"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./target/release/tempest")
    ap.add_argument("--net", default="tools/nets/nn-6877cd24400e.nnue")
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--start-depth", type=int, default=18)
    ap.add_argument("--hash", type=int, default=128)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    engine.configure({"EvalFile": args.net, "Hash": args.hash})
    out = {}
    try:
        for name, prefix in ROOTS:
            board = chess.Board()
            for uci in prefix:
                board.push_uci(uci)
            depth = args.start_depth if not prefix else args.depth
            rows = rank(engine, board, depth)
            best = rows[0]
            direct = engine.analyse(board, chess.engine.Limit(depth=depth))
            direct_move = direct["pv"][0]
            out[name] = {
                "fen": board.fen(),
                "depth": depth,
                "direct_best": board.san(direct_move),
                "rows": rows,
            }
            print(f"\n## {name}  (depth {depth}, {len(rows)} legal moves)")
            print(f"direct search best: {board.san(direct_move)}")
            print(f"{'move':>6}  {'cp':>8}  reply")
            for r in rows[:6]:
                print(f"{r['san']:>6}  {r['cp']:>8}  {r['reply']}")
            if len(rows) > 9:
                print("  ...")
                for r in rows[-3:]:
                    print(f"{r['san']:>6}  {r['cp']:>8}  {r['reply']}")
    finally:
        engine.quit()

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
