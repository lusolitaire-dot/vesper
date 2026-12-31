#!/usr/bin/env python3
"""Fast paired-opening SPSA tuner for Alnitak MCTS (`AlnitakValV1-320` + `alnitak_policy_v2`)."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/tmp")
from mcts_match_v05 import _worker

# (name, init, lo, hi, c_end, step_a)
PARAMS = [
    ("MctsCpuct",       115.0,  60.0, 220.0, 12.0,  8.0),
    ("MctsRootCpuct",   115.0,  60.0, 240.0, 14.0,  9.0),
    ("MctsCpuctFactor", 200.0,  50.0, 450.0, 25.0, 15.0),
    ("MctsFpu",          28.0,   5.0,  60.0,  5.0,  3.5),
    ("MctsRootFpu",      10.0,   0.0,  40.0,  4.0,  2.5),
    ("MctsPolicyTemp",   80.0,  50.0, 130.0,  8.0,  5.0),
    ("MctsDynamism",     50.0,   0.0, 100.0, 10.0,  6.0),
]


def main() -> None:
    bin_path = "/tmp/vesper_alnitak_spsa"
    val_bin = "tools/nets/alnitak-value-v1.bin"
    pol_dir = "tools/nets/alnitak_policy_v2"
    with open("/tmp/sprt_fens_400.txt") as f:
        fens = [line.strip() for line in f if line.strip()]

    iters = 100
    pairs_per_iter = 2  # 2 openings x 2 colors = 4 games/iter
    base_ms, inc_ms = 800, 8
    rng = random.Random(20261231)

    theta = [p[1] for p in PARAMS]
    log_path = Path("/tmp/mcts_spsa_log.jsonl")
    log_path.write_text("")
    t0 = time.time()

    alpha = 0.602
    gamma = 0.101
    A = 15.0

    with ProcessPoolExecutor(max_workers=4) as ex:
        for k in range(1, iters + 1):
            decay_c = (k ** -gamma)
            decay_a = ((A + 1.0) / (A + k)) ** alpha
            delta = [1.0 if rng.random() < 0.5 else -1.0 for _ in PARAMS]

            plus = {}
            minus = {}
            c_vals = []
            for i, (name, _, lo, hi, c_end, _) in enumerate(PARAMS):
                c_k = c_end * decay_c * (iters ** gamma)
                c_vals.append(c_k)
                plus[name] = str(int(round(max(lo, min(hi, theta[i] + c_k * delta[i])))))
                minus[name] = str(int(round(max(lo, min(hi, theta[i] - c_k * delta[i])))))

            common = {
                "UseMCTS": "true",
                "Threads": "1",
                "Hash": "128",
                "MctsValueFile": val_bin,
                "MctsPolicyDir": pol_dir,
            }
            chosen = rng.sample(fens, pairs_per_iter)
            jobs = [(bin_path, {**common, **plus}, bin_path, {**common, **minus}, [fen], base_ms, inc_ms) for fen in chosen]
            gs = []
            for r in ex.map(_worker, jobs):
                gs.extend(r)
            sc_plus = sum(gs)
            n_g = len(gs)
            diff = (sc_plus - 0.5 * n_g) / max(1.0, 0.5 * n_g)  # in [-1, +1]

            for i, (name, _, lo, hi, _, a_k0) in enumerate(PARAMS):
                step = a_k0 * decay_a * diff * delta[i]
                theta[i] = max(lo, min(hi, theta[i] + step))

            rec = {
                "iter": k,
                "score_plus": sc_plus,
                "n_games": n_g,
                "params": {PARAMS[i][0]: round(theta[i], 2) for i in range(len(PARAMS))},
                "elapsed_s": round(time.time() - t0, 1),
            }
            with log_path.open("a") as lf:
                lf.write(json.dumps(rec) + "\n")
            if k % 10 == 0 or k == 1:
                p_str = " ".join(f"{PARAMS[i][0].replace('Mcts','')}:{theta[i]:.1f}" for i in range(len(PARAMS)))
                print(f"iter {k:3d}/{iters} | sc+={sc_plus:.1f}/{n_g} | {p_str} | {time.time()-t0:.0f}s", flush=True)

    final = {PARAMS[i][0]: int(round(theta[i])) for i in range(len(PARAMS))}
    Path("/tmp/mcts_spsa_best.json").write_text(json.dumps(final, indent=2))
    print("SPSA_COMPLETE", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
