#!/usr/bin/env python3
"""Fixed-node SPRT match runner with paired starts and pentanomial LLR.

Why this exists: fixed-node ACPL cannot resolve <~60 Elo effects (paired SD
~35cp vs ~0.02cp/Elo slope). Games at fixed nodes with a pentanomial SPRT
can. Each worker owns one Tempest process per side and plays its chunk of
paired starts (same start FEN, colors swapped) at 1 thread, so 4 workers =
4 games in flight on 4 cores with deterministic node budgets.

Pentanomial model: per-game outcome probabilities from Elo via a
Bradley-Terry-with-draws model (draw rate estimated from the games played
so far, clamped to [0.05, 0.95]); pair-score probabilities are the
convolution of two independent games. LLR bounds use alpha/beta = 0.05.

Usage (smoke):  .venv/bin/python tools/sprt.py --pairs 40 --nodes 25000 \
    --starts /tmp/sprt_starts_10k.txt --out /tmp/sprt_smoke.json
Usage (real):   .venv/bin/python tools/sprt.py --a-engine A --b-engine B \
    --b-params "nmp_div=3" --pairs 4000 --elo1 10 --out result.json
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf_eval import Engine  # noqa: E402

NET = "tools/nets/nn-6877cd24400e.nnue"


def make_engine(path, params, hash_mb, label, net=NET):
    eng = Engine(path, label)
    eng.send("setoption name Threads value 1")
    eng.send(f"setoption name Hash value {hash_mb}")
    if net:
        eng.send(f"setoption name EvalFile value {net}")
    if params:
        eng.send(f"setoption name SearchParams value {params}")
    eng.send("isready")
    return eng


def play_game(a_eng, b_eng, start_fen, a_is_white, nodes, max_plies, movetime=0, tc=None):
    for e in (a_eng, b_eng):
        e.send("ucinewgame")
        e.send("isready")
    board = chess.Board(start_fen)
    moves = []
    white_eng = a_eng if a_is_white else b_eng
    black_eng = b_eng if a_is_white else a_eng
    if tc is not None:
        base_ms, inc_ms = tc
        rem = {chess.WHITE: float(base_ms), chess.BLACK: float(base_ms)}
    else:
        rem = None
    while not board.is_game_over(claim_draw=False) and len(moves) < max_plies:
        turn = board.turn
        eng = white_eng if turn == chess.WHITE else black_eng
        pos = f"position fen {start_fen}"
        if moves:
            pos += " moves " + " ".join(moves)
        eng.send(pos)
        if rem is not None:
            wt = max(1, int(rem[chess.WHITE]))
            bt = max(1, int(rem[chess.BLACK]))
            t0 = time.monotonic()
            eng.send(f"go wtime {wt} btime {bt} winc {inc_ms} binc {inc_ms}")
            bm = eng.wait_bestmove()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            rem[turn] -= elapsed_ms
            if rem[turn] < -50.0:
                # Side on move flagged!
                a_flagged = (turn == chess.WHITE) == a_is_white
                return 0.0 if a_flagged else 1.0
            rem[turn] += inc_ms
        else:
            go_cmd = f"go movetime {movetime}" if movetime > 0 else f"go nodes {nodes}"
            eng.send(go_cmd)
            bm = eng.wait_bestmove()
        if bm is None or bm == "0000":
            raise RuntimeError(f"no bestmove from {eng.name} at {board.fen()}")
        mv = chess.Move.from_uci(bm)
        if mv not in board.legal_moves:
            raise RuntimeError(f"illegal move {bm} at {board.fen()}")
        board.push(mv)
        moves.append(bm)
    if board.is_checkmate():
        a_won = (board.turn == chess.BLACK) == a_is_white
        return 1.0 if a_won else 0.0
    return 0.5  # draw or ply cap


def worker(job):
    starts, cfg = job
    a_eng = make_engine(cfg["a_engine"], cfg["a_params"], cfg["hash"], "A", cfg["a_net"])
    b_eng = make_engine(cfg["b_engine"], cfg["b_params"], cfg["hash"], "B", cfg["b_net"])
    pairs, games = [], []
    try:
        for fen in starts:
            s1 = play_game(a_eng, b_eng, fen, True, cfg["nodes"], cfg["max_plies"], cfg["movetime"], cfg["tc"])
            s2 = play_game(a_eng, b_eng, fen, False, cfg["nodes"], cfg["max_plies"], cfg["movetime"], cfg["tc"])
            games.append(s1)
            games.append(s2)
            pairs.append(s1 + s2)
    finally:
        a_eng.close()
        b_eng.close()
    return pairs, games


def llr(counts, elo0, elo1, _draw_rate=None):
    """Pentanomial GSPRT log-likelihood ratio for logistic Elo [elo0, elo1].

    Uses the empirical pair-score mean and variance directly, avoiding the
    asymmetry bias of an unscaled Bradley-Terry-with-draws denominator.
    """
    n = sum(counts.values())
    if n < 2:
        return 0.0
    mu = sum((k / 2.0) * v for k, v in counts.items()) / n
    var = sum(((k / 2.0) - mu) ** 2 * v for k, v in counts.items()) / n
    if var <= 1e-12:
        return 0.0
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    return n * (s1 - s0) * (2.0 * mu - s1 - s0) / (2.0 * var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-engine", default="tools/bin/tempest-m5-smp-2026-12-14-rootpvs")
    ap.add_argument("--b-engine", default=None)
    ap.add_argument("--a-params", default="")
    ap.add_argument("--b-params", default="")
    ap.add_argument("--net", default=NET)
    ap.add_argument("--a-net", default=None, help="override EvalFile for engine A")
    ap.add_argument("--b-net", default=None, help="override EvalFile for engine B")
    ap.add_argument("--starts", default="/tmp/sprt_starts_10k.txt")
    ap.add_argument("--pairs", type=int, default=2000, help="max opening pairs (2 games each)")
    ap.add_argument("--round-pairs", type=int, default=250)
    ap.add_argument("--nodes", type=int, default=25000)
    ap.add_argument("--movetime", type=int, default=0, help="if >0, use go movetime MS instead of fixed nodes")
    ap.add_argument("--tc", default="", help="real clock TC in seconds as BASE+INC (e.g. 4+0.04)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--elo0", type=float, default=0.0)
    ap.add_argument("--elo1", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", default="/tmp/sprt_result.json")
    ap.add_argument("--resume", action="store_true", help="resume from existing --out JSON")
    args = ap.parse_args()
    args.b_engine = args.b_engine or args.a_engine

    starts = [ln.strip() for ln in open(args.starts) if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(starts)
    starts = starts[: args.pairs]
    tc = None
    if args.tc:
        b_s, i_s = args.tc.split("+")
        tc = (int(round(float(b_s) * 1000)), int(round(float(i_s) * 1000)))
    cfg = {
        "a_engine": args.a_engine,
        "b_engine": args.b_engine,
        "a_params": args.a_params,
        "b_params": args.b_params,
        "net": args.net,
        "a_net": args.a_net if args.a_net is not None else args.net,
        "b_net": args.b_net if args.b_net is not None else args.net,
        "hash": args.hash,
        "nodes": args.nodes,
        "movetime": args.movetime,
        "tc": tc,
        "max_plies": args.max_plies,
    }
    upper = math.log((1 - args.beta) / args.alpha)
    lower = math.log(args.beta / (1 - args.alpha))
    counts = Counter()
    total_games = 0
    total_score = 0.0
    total_draws = 0
    done = 0
    history = []
    if args.resume and os.path.exists(args.out):
        prev = json.load(open(args.out))
        for k, v in prev.get("counts", {}).items():
            counts[float(k)] = int(v)
        done = sum(counts.values())
        total_games = done * 2
        total_score = sum(k * v for k, v in counts.items())
        total_draws = int(round(prev.get("draw_rate", 0.35) * total_games))
        history = prev.get("history", [])
        print(
            f"resuming {args.out}: {done} pairs ({total_games} games), "
            f"LLR={prev.get('llr', 0.0):+.2f}",
            flush=True,
        )
    new_games = 0
    t0 = time.time()
    while done < len(starts):
        chunk = starts[done : done + args.round_pairs]
        jobs = [
            (chunk[i:: args.workers], cfg) for i in range(args.workers)
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for pairs, gs in ex.map(worker, jobs):
                counts.update(pairs)
                total_games += len(gs)
                new_games += len(gs)
                total_score += sum(gs)
                total_draws += sum(1 for g in gs if g == 0.5)
        done += len(chunk)
        draw_rate = min(0.95, max(0.05, total_draws / max(1, total_games)))
        value = llr(counts, args.elo0, args.elo1, draw_rate)
        p = total_score / total_games if total_games else 0.5
        elo_est = -400 * math.log10(1 / p - 1) if 0 < p < 1 else float("inf")
        elapsed = time.time() - t0
        rate = new_games / elapsed * 3600 if elapsed > 0 else 0
        print(
            f"pairs {done}/{len(starts)} games {total_games} scoreA {total_score:.1f} "
            f"({p * 100:.1f}%) elo~{elo_est:+.1f} LLR {value:+.2f} "
            f"[{lower:+.2f},{upper:+.2f}] draws {draw_rate:.2f} {rate:.0f} games/h",
            flush=True,
        )
        history.append(
            {"pairs": done, "games": total_games, "llr": value, "elo_est": elo_est}
        )
        state = {
            "counts": {str(k): v for k, v in counts.items()},
            "games": total_games,
            "llr": value,
            "elo_est": elo_est,
            "draw_rate": draw_rate,
            "history": history,
            "args": vars(args),
        }
        with open(args.out, "w") as fh:
            json.dump(state, fh, indent=2)
        if value >= upper:
            print(f"SPRT ACCEPT H1 (elo>={args.elo1}) at {done} pairs")
            break
        if value <= lower:
            print(f"SPRT ACCEPT H0 (elo<={args.elo0}) at {done} pairs")
            break
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
