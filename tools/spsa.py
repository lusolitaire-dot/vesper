#!/usr/bin/env python3
"""Fast persistent-worker SPSA tuner for Tempest search parameters.

Uses scale-invariant normalized SPSA updates (Spall 1998 / Fishtest style)
with persistent 1-thread UCI worker processes at fixed nodes per move, avoiding
process-spawn and 47 MB NNUE reload overhead across iterations.

Usage:
    .venv/bin/python -u tools/spsa.py --engine /tmp/tempest-nnue-spsa \
        --iterations 120 --pairs 8 --nodes 16000 --workers 4 \
        --starts /tmp/sprt_starts_10k.txt --log tools/data/spsa_v2_log.jsonl \
        --out tools/data/spsa_v2_params.json
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf_eval import Engine  # noqa: E402

NET = "tools/nets/nn-6877cd24400e.nnue"

# name -> (default, perturbation_scale, min, max)
# Starting from current defaults with anti-overpruning floors/ceilings.
PARAMS = {
    "rfp_mult":       (69,   12,  45,   180),
    "rfp_improving":  (39,   10,   0,   140),
    "razor_mult":     (451,  65, 220,   950),
    "probcut_margin": (215,  32, 110,   500),
    "qs_delta":       (195,  36,  80,   500),
    "futility_base":  (94,   20,  50,   320),
    "futility_mult":  (108,  16,  55,   240),
    "lmp_base":       (348,  40, 200,   700),
    "lmr_base":       (112,  14,  40,   180),
    "lmr_div":        (199,  20, 140,   360),
    "nmp_base":       (34,    4,  20,    45),
    "nmp_eval_div":   (156,  28,  80,   420),
    "asp_delta":      (21,    4,   8,    55),
    "corr_scale":     (86,   16,  20,   200),
    "cut_lmr":        (2204, 220, 768, 3072),
}
NAMES = list(PARAMS)


def kv(theta):
    return ",".join(f"{k}={int(round(theta[k]))}" for k in NAMES)


class WorkerPair:
    def __init__(self, engine_path, net_path, hash_mb, wid):
        self.a = Engine(engine_path, f"W{wid}-A")
        self.b = Engine(engine_path, f"W{wid}-B")
        for e in (self.a, self.b):
            e.send("setoption name Threads value 1")
            e.send(f"setoption name Hash value {hash_mb}")
            if net_path:
                e.send(f"setoption name EvalFile value {net_path}")
            e.send("isready")

    def set_params(self, plus_kv, minus_kv):
        self.a.send(f"setoption name SearchParams value {plus_kv}")
        self.b.send(f"setoption name SearchParams value {minus_kv}")
        self.a.send("isready")
        self.b.send("isready")

    def play_game(self, start_fen, a_is_white, nodes, max_plies, adjudicate=True):
        self.a.send("ucinewgame")
        self.b.send("ucinewgame")
        self.a.send("isready")
        self.b.send("isready")
        board = chess.Board(start_fen)
        moves = []
        w_eng = self.a if a_is_white else self.b
        b_eng = self.b if a_is_white else self.a
        win_w = 0
        win_b = 0
        draw_cnt = 0
        while not board.is_game_over(claim_draw=True) and len(moves) < max_plies:
            turn = board.turn
            eng = w_eng if turn == chess.WHITE else b_eng
            pos = f"position fen {start_fen}"
            if moves:
                pos += " moves " + " ".join(moves)
            eng.send(pos)
            eng.send(f"go nodes {nodes}")
            last_cp = [None]

            def on_info(line):
                idx = line.find(" score ")
                if idx == -1:
                    return
                parts = line[idx + 7 :].split()
                if len(parts) < 2:
                    return
                if parts[0] == "cp":
                    try:
                        last_cp[0] = int(parts[1])
                    except ValueError:
                        pass
                elif parts[0] == "mate":
                    try:
                        m = int(parts[1])
                        last_cp[0] = 20000 if m > 0 else -20000
                    except ValueError:
                        pass

            bm = eng.wait_bestmove(on_info if adjudicate else None)
            if bm is None or bm == "0000":
                raise RuntimeError(f"no bestmove from {eng.name} at {board.fen()}")
            mv = chess.Move.from_uci(bm)
            if mv not in board.legal_moves:
                raise RuntimeError(f"illegal move {bm} at {board.fen()}")
            board.push(mv)
            moves.append(bm)
            if adjudicate and last_cp[0] is not None:
                w_cp = last_cp[0] if turn == chess.WHITE else -last_cp[0]
                if w_cp >= 850:
                    win_w += 1
                    win_b = 0
                    draw_cnt = 0
                    if win_w >= 4:
                        return 1.0 if a_is_white else 0.0
                elif w_cp <= -850:
                    win_b += 1
                    win_w = 0
                    draw_cnt = 0
                    if win_b >= 4:
                        return 0.0 if a_is_white else 1.0
                else:
                    win_w = 0
                    win_b = 0
                    if len(moves) >= 60 and abs(w_cp) <= 12:
                        draw_cnt += 1
                        if draw_cnt >= 10:
                            return 0.5
                    else:
                        draw_cnt = 0
        if board.is_checkmate():
            a_won = (board.turn == chess.BLACK) == a_is_white
            return 1.0 if a_won else 0.0
        return 0.5

    def play_chunk(self, fens, plus_kv, minus_kv, nodes, max_plies, adjudicate=True):
        self.set_params(plus_kv, minus_kv)
        score = 0.0
        games = 0
        for fen in fens:
            score += self.play_game(fen, True, nodes, max_plies, adjudicate)
            score += self.play_game(fen, False, nodes, max_plies, adjudicate)
            games += 2
        return score, games

    def close(self):
        self.a.close()
        self.b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/tmp/tempest-nnue-spsa")
    ap.add_argument("--net", default=NET, help="EvalFile net path (SF15 or SCReLU .bin)")
    ap.add_argument("--iterations", type=int, default=120)
    ap.add_argument("--pairs", type=int, default=8, help="opening pairs (2 games each) per iter")
    ap.add_argument("--nodes", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--max-plies", type=int, default=260)
    ap.add_argument("--starts", default="/tmp/sprt_starts_10k.txt")
    ap.add_argument("--init", default=None, help="optional JSON to resume/init theta")
    ap.add_argument("--log", default="tools/data/spsa_v2_log.jsonl")
    ap.add_argument("--out", default="tools/data/spsa_v2_params.json")
    ap.add_argument("--a0", type=float, default=1.6, help="normalized SPSA step scale")
    ap.add_argument("--c0", type=float, default=1.0, help="normalized SPSA perturbation scale")
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--tune-scale", action="store_true", help="include screlu_scale (130..250) in SPSA")
    ap.add_argument("--scale-init", type=int, default=160, help="initial screlu_scale when --tune-scale is set")
    ap.add_argument("--no-adjudicate", action="store_true", help="disable score-based win/draw adjudication")
    args = ap.parse_args()

    params = dict(PARAMS)
    if args.tune_scale:
        params["screlu_scale"] = (args.scale_init, 14, 130, 250)
    names = list(params)

    def fmt_kv(th):
        return ",".join(f"{k}={int(round(th[k]))}" for k in names)

    starts = [ln.strip() for ln in open(args.starts) if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(starts)

    theta = {k: float(v[0]) for k, v in params.items()}
    if args.init and os.path.exists(args.init):
        saved = json.load(open(args.init))
        for k in names:
            if k in saved:
                theta[k] = float(saved[k])
        print(f"init from {args.init}: {fmt_kv(theta)}", flush=True)

    scales = {k: float(params[k][1]) for k in names}
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    done_iters = 0
    if os.path.exists(args.log):
        with open(args.log) as f:
            lines = [ln for ln in f if ln.strip()]
        done_iters = len(lines)
        if lines and not args.init:
            last = json.loads(lines[-1])
            for k in names:
                if k in last.get("theta", {}):
                    theta[k] = float(last["theta"][k])
            print(f"resumed iter {done_iters}: {fmt_kv(theta)}", flush=True)

    total_target = done_iters + args.iterations
    A = max(10.0, 0.1 * total_target)
    suffix_start = done_iters + int(args.iterations * 0.65)
    suffix_sum = {k: 0.0 for k in names}
    suffix_n = 0

    pool_workers = [WorkerPair(args.engine, args.net, args.hash, i) for i in range(args.workers)]
    start_cursor = (done_iters * args.pairs) % len(starts)
    t_all = time.monotonic()
    total_games_run = 0

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for it in range(done_iters, total_target):
                delta = {k: rng.choice((-1.0, 1.0)) for k in names}
                c_k = args.c0 / ((1.0 + it) ** 0.101)
                a_k = args.a0 / ((A + 1.0 + it) ** 0.602)

                plus, minus = {}, {}
                for k in names:
                    lo, hi = params[k][2], params[k][3]
                    step_c = c_k * scales[k] * delta[k]
                    plus[k] = min(hi, max(lo, theta[k] + step_c))
                    minus[k] = min(hi, max(lo, theta[k] - step_c))

                plus_kv = fmt_kv(plus)
                minus_kv = fmt_kv(minus)

                iter_fens = []
                for _ in range(args.pairs):
                    iter_fens.append(starts[start_cursor])
                    start_cursor = (start_cursor + 1) % len(starts)

                # Split pairs evenly across persistent workers
                chunks = [iter_fens[i::args.workers] for i in range(args.workers)]
                t0 = time.monotonic()
                futs = [
                    ex.submit(
                        pool_workers[i].play_chunk,
                        chunks[i],
                        plus_kv,
                        minus_kv,
                        args.nodes,
                        args.max_plies,
                        not args.no_adjudicate,
                    )
                    for i in range(args.workers)
                    if chunks[i]
                ]
                score_sum = 0.0
                games = 0
                for fut in futs:
                    s, g = fut.result()
                    score_sum += s
                    games += g
                total_games_run += games

                score_plus = score_sum / games
                y = 2.0 * (score_plus - 0.5)  # (W - L) / N in [-1, 1]
                for k in names:
                    lo, hi = params[k][2], params[k][3]
                    raw_step = a_k * scales[k] * (y / c_k) * delta[k]
                    capped = max(-0.6 * scales[k], min(0.6 * scales[k], raw_step))
                    theta[k] = min(hi, max(lo, theta[k] + capped))

                if it >= suffix_start:
                    for k in names:
                        suffix_sum[k] += theta[k]
                    suffix_n += 1

                theta_out = (
                    {k: suffix_sum[k] / suffix_n for k in names}
                    if suffix_n > 0
                    else theta
                )
                rec = {
                    "iter": it,
                    "games": games,
                    "score_plus": round(score_plus, 4),
                    "seconds": round(time.monotonic() - t0, 2),
                    "c_k": round(c_k, 4),
                    "a_k": round(a_k, 4),
                    "theta": {k: round(theta[k], 2) for k in names},
                    "theta_avg": {k: int(round(theta_out[k])) for k in names},
                }
                with open(args.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                with open(args.out, "w") as f:
                    json.dump(rec["theta_avg"], f, indent=2)

                if (it + 1) % 10 == 0 or it == done_iters or it + 1 == total_target:
                    gph = total_games_run * 3600.0 / max(1e-3, time.monotonic() - t_all)
                    print(
                        f"iter {it+1}/{total_target} (+={score_plus:.3f}, {rec['seconds']:.1f}s, {gph:.0f} g/h): {fmt_kv(theta_out)}",
                        flush=True,
                    )
    finally:
        for w in pool_workers:
            w.close()


if __name__ == "__main__":
    main()
