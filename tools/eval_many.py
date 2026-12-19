#!/usr/bin/env python3
"""Parallel fixed-node candidate evaluator with paired robust ACPL stats.

Each candidate is evaluated in its own worker with a fresh Tempest process and
a fresh Stockfish process. Search budgets are fixed node counts, so CPU
contention changes wall time but not results. Losses are reported raw and
capped at 500 cp; mate-score swings are counted separately.
"""
import argparse
import json
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf_eval import Engine  # noqa: E402

SF = "/opt/homebrew/bin/stockfish"
NET = "tools/nets/nn-6877cd24400e.nnue"
CAP = 500


def terminal_white_score(board):
    if board.is_checkmate():
        return -100000 if board.turn == chess.WHITE else 100000
    if board.is_game_over(claim_draw=True):
        return 0
    return None


def eval_after(sf, board, sf_nodes):
    term = terminal_white_score(board)
    if term is not None:
        return term
    info = sf.analyse(board, chess.engine.Limit(nodes=sf_nodes))
    return info["score"].pov(chess.WHITE).score(mate_score=100000)


def eval_candidate(job):
    spec, fens, cache, nodes, sf_nodes = job
    label = spec["label"]
    sf = chess.engine.SimpleEngine.popen_uci(SF)
    sf.configure({"Threads": 1, "Hash": 128})
    eng = Engine(spec["engine"], label)
    rows = []
    try:
        eng.send("setoption name Threads value 1")
        eng.send("setoption name Hash value 64")
        eng.send(f"setoption name EvalFile value {NET}")
        if spec.get("params"):
            eng.send(f"setoption name SearchParams value {spec['params']}")
        eng.send("isready")
        for idx, fen in enumerate(fens):
            board = chess.Board(fen)
            mover = board.turn
            ref = cache[fen]
            eng.send(f"position fen {fen}")
            seen = []

            def on_info(line):
                if line.startswith("info depth"):
                    parts = line.split()
                    if "depth" in parts:
                        seen.append(int(parts[parts.index("depth") + 1]))

            eng.send(f"go nodes {nodes}")
            uci = eng.wait_bestmove(on_info)
            depth = max(seen) if seen else 0
            loss = None
            capped = None
            try:
                mv = chess.Move.from_uci(uci)
                legal = mv in board.legal_moves
            except Exception:
                legal = False
            if legal:
                board.push(mv)
                ev = eval_after(sf, board, sf_nodes)
                delta = (ref["eval"] - ev) if mover == chess.WHITE else (ev - ref["eval"])
                loss = max(0, int(delta))
                capped = min(loss, CAP)
            rows.append({
                "idx": idx,
                "fen": fen,
                "move": uci,
                "depth": depth,
                "loss": loss,
                "capped": capped,
                "sf_best": bool(ref.get("best") == uci),
            })
    finally:
        try:
            eng.close()
        finally:
            sf.quit()
    return {"label": label, "engine": spec["engine"], "params": spec.get("params", ""), "rows": rows}


def aggregate(rows):
    losses = [r["loss"] for r in rows if r["loss"] is not None]
    capped = [r["capped"] for r in rows if r["capped"] is not None]
    depths = [r["depth"] for r in rows]
    s = sorted(capped)
    trim = s[:max(1, int(len(s) * 0.95))] if s else []
    return {
        "cap_acpl": statistics.mean(capped) if capped else float("nan"),
        "raw_acpl": statistics.mean(losses) if losses else float("nan"),
        "median": statistics.median(capped) if capped else float("nan"),
        "trim95": statistics.mean(trim) if trim else float("nan"),
        "depth": statistics.mean(depths) if depths else float("nan"),
        "sf_best": sum(r["sf_best"] for r in rows),
        "blunders200": sum(1 for x in losses if x > 200),
        "mate_swings": sum(1 for x in losses if x >= 50000),
        "illegal": sum(1 for r in rows if r["loss"] is None),
        "n": len(losses),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--fen-list", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--nodes", type=int, default=120000)
    ap.add_argument("--sf-nodes", type=int, default=150000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-label", default="baseline")
    args = ap.parse_args()

    fens = [ln.strip() for ln in open(args.fen_list) if ln.strip()]
    cache = json.load(open(args.cache))
    missing = [f for f in fens if f not in cache]
    if missing:
        raise SystemExit(f"cache missing {len(missing)} positions; generate it first")
    specs = json.load(open(args.specs))
    jobs = [(spec, fens, cache, args.nodes, args.sf_nodes) for spec in specs]

    results = {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(eval_candidate, jobs):
            results[res["label"]] = res
            agg = aggregate(res["rows"])
            print(
                f"{res['label']:<28} capACPL {agg['cap_acpl']:6.2f} raw {agg['raw_acpl']:7.2f} "
                f"med {agg['median']:5.1f} trim95 {agg['trim95']:6.2f} depth {agg['depth']:5.2f} "
                f"SFbest {agg['sf_best']}/{agg['n']} >200cp {agg['blunders200']} mate {agg['mate_swings']} "
                f"params='{res['params']}'", flush=True,
            )

    paired = {}
    if args.baseline_label in results:
        base = {r["idx"]: r for r in results[args.baseline_label]["rows"]}
        for label, res in results.items():
            if label == args.baseline_label:
                continue
            diffs, raw_diffs = [], []
            for r in res["rows"]:
                b = base.get(r["idx"])
                if b and r["capped"] is not None and b["capped"] is not None:
                    diffs.append(r["capped"] - b["capped"])
                    raw_diffs.append(r["loss"] - b["loss"])
            if diffs:
                md = statistics.mean(diffs)
                sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
                se = sd / math.sqrt(len(diffs)) if diffs else 0.0
                paired[label] = {
                    "cap_delta": md,
                    "cap_se": se,
                    "raw_delta": statistics.mean(raw_diffs),
                    "better": sum(1 for d in diffs if d < 0),
                    "worse": sum(1 for d in diffs if d > 0),
                    "equal": sum(1 for d in diffs if d == 0),
                    "n": len(diffs),
                }
                print(
                    f"paired vs {args.baseline_label} {label:<24} capDelta {md:+.2f} +- {1.96*se:.2f} "
                    f"rawDelta {paired[label]['raw_delta']:+.2f} better/worse/equal "
                    f"{paired[label]['better']}/{paired[label]['worse']}/{paired[label]['equal']}",
                    flush=True,
                )

    summary = {
        label: {"engine": res["engine"], "params": res["params"], **aggregate(res["rows"])}
        for label, res in results.items()
    }
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "paired": paired, "results": results}, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
