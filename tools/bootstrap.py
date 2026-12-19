#!/usr/bin/env python3
"""One iteration of the Version B bootstrap loop.

    1. current net self-plays and labels positions (search score + result)
    2. train Patricia-architecture nets, initialised from the current net
    3. gate the new nets against the current net at fixed nodes
    4. promote only on a positive match result

Usage:
  .venv/bin/python tools/bootstrap.py --iter 1 --prev tools/runs/seed \
      --games 600 --nodes 8000 --gate-games 400 --gate-nodes 8000

The loop is deliberately resumable: data, model and gate artefacts live under
--out, and --skip-data/--skip-train/--skip-gate reuse them.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from gen_selfplay_data import pick_opening  # noqa: E402


def log(msg: str):
    print(f"[bootstrap {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_logged(cmd, log_path):
    with open(log_path, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}); see {log_path}")


def make_openings(path, count, seed):
    if os.path.exists(path):
        lines = [ln.strip() for ln in open(path) if ln.strip()]
        if len(lines) >= count:
            return lines[:count]
    rng = random.Random(seed)
    seen = set()
    lines = []
    while len(lines) < count:
        line = " ".join(pick_opening(rng, 2))
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", type=int, default=1)
    ap.add_argument("--engine", default="tools/bin/tempest-b-bootstrap-2026-12-16")
    ap.add_argument("--prev", default="tools/runs/seed",
                    help="net dir to self-play with / gate against; 'best' reads "
                         "--best-file")
    ap.add_argument("--best-file", default="tools/runs/best.txt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--nodes", type=int, default=8000)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--extra-opening-plies", type=int, default=2,
                    help="random development plies added to each book line")
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mix", type=float, default=0.65)
    ap.add_argument("--anchor", type=float, default=1e-5)
    ap.add_argument("--mirror", action="store_true",
                    help="colour-mirror the training split")
    ap.add_argument("--ft-scale", type=int, default=4)
    ap.add_argument("--gate-games", type=int, default=400)
    ap.add_argument("--gate-nodes", type=int, default=8000)
    ap.add_argument("--gate-max-plies", type=int, default=240,
                    help="cap gate game length (long equal games are the main cost)")
    ap.add_argument("--promote", type=float, default=0.53)
    ap.add_argument("--replay", action="append", default=[],
                    help="extra earlier data dirs to mix into training (repeatable)")
    ap.add_argument("--openings", default="tools/runs/gate_openings.txt")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-gate", action="store_true")
    args = ap.parse_args()

    if args.prev == "best":
        if os.path.exists(args.best_file):
            args.prev = open(args.best_file).read().strip() or "tools/runs/seed"
        else:
            args.prev = "tools/runs/seed"
    out = args.out or f"tools/runs/it{args.iter}"
    data_dir = os.path.join(out, "data")
    net_dir = os.path.join(out, "nets")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(net_dir, exist_ok=True)
    log_path = os.path.join(out, "bootstrap.log")
    result = {"iter": args.iter, "prev": args.prev, "data": data_dir,
              "nets": net_dir, "engine": args.engine}

    if not args.skip_data:
        log(f"self-play: {args.games} games at {args.nodes} nodes")
        run_logged(
            [
                sys.executable, "tools/gen_selfplay_data.py",
                "--engine", args.engine,
                "--nets", args.prev,
                "--games", str(args.games),
                "--nodes", str(args.nodes),
                "--max-plies", str(args.max_plies),
                "--extra-opening-plies", str(args.extra_opening_plies),
                "--val-every", str(args.val_every),
                "--seed", str(args.seed),
                "--out", data_dir,
            ],
            log_path,
        )
    else:
        log("self-play: skipped")

    if not args.skip_train:
        log(f"train: {args.epochs} epochs from {args.prev}")
        run_logged(
            [
                sys.executable, "tools/train_patricia.py",
                "--data-dir", data_dir,
            ]
            + [x for r in args.replay for x in ("--data-dir", r)]
            + [
                "--init", args.prev,
                "--out", net_dir,
                "--epochs", str(args.epochs),
                "--batch", str(args.batch),
                "--mix", str(args.mix),
                "--anchor", str(args.anchor),
                "--ft-scale", str(args.ft_scale),
                "--seed", str(args.seed),
            ]
            + (["--mirror"] if args.mirror else []),
            log_path,
        )
    else:
        log("train: skipped")

    if args.skip_gate:
        log("gate: skipped")
        result["gate"] = None
        result["promoted"] = None
        with open(os.path.join(out, "result.json"), "w") as f:
            json.dump(result, f, indent=2)
        return

    openings = make_openings(os.path.join(ROOT, args.openings), max(2, args.gate_games // 4), args.seed)
    pgn = os.path.join(out, "gate.pgn")
    log(f"gate: {args.gate_games} games at {args.gate_nodes} nodes vs {args.prev}")
    cmd = [
        sys.executable, "tools/selfplay.py",
        "--white", args.engine,
        "--black", args.engine,
        # A (the white engine) is the *new* net; the PGN score is A - B.
        "--white-opt", f"name EvalFile value {net_dir}",
        "--black-opt", f"name EvalFile value {args.prev}",
        "--games", str(args.gate_games),
        "--nodes", str(args.gate_nodes),
        "--max-plies", str(args.gate_max_plies),
        "--hash", "64",
        "--openings", os.path.join(ROOT, args.openings),
        "--pgn", pgn,
        "--name", f"it{args.iter} gate",
        "--unfinished-draw",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with open(os.path.join(out, "gate.log"), "w") as f:
        f.write(proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        log("gate failed; see gate.log")
        sys.exit(1)

    m = re.search(r"A scored ([\d.]+)/(\d+)", proc.stdout)
    if not m:
        log("gate output did not contain a score")
        sys.exit(1)
    score, played = float(m.group(1)), int(m.group(2))
    pct = score / played
    elo = None
    em = re.search(r"Elo difference \(A - B\): ([+-]?\d+)", proc.stdout)
    if em:
        elo = int(em.group(1))
    promoted = pct >= args.promote
    result["gate"] = {
        "score": score,
        "games": played,
        "pct": pct,
        "elo": elo,
        "pgn": pgn,
        "promote_threshold": args.promote,
    }
    result["promoted"] = promoted
    log(f"gate: {score:.1f}/{played} ({pct:.1%}), elo {elo:+d}" if elo is not None
        else f"gate: {score:.1f}/{played} ({pct:.1%})")
    if promoted:
        with open(os.path.join(ROOT, args.best_file), "w") as f:
            f.write(net_dir + "\n")
        log(f"promoted: {net_dir} -> {args.best_file}")
        # A convenience symlink for later iterations.
        best_link = os.path.join(ROOT, "tools/runs/best")
        try:
            if os.path.islink(best_link) or os.path.exists(best_link):
                os.remove(best_link)
            os.symlink(os.path.abspath(os.path.join(ROOT, net_dir)), best_link)
        except OSError:
            pass
    else:
        log("rejected: current net stays")

    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
