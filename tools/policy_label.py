#!/usr/bin/env python3
"""Label positions with Stockfish MultiPV move rankings for policy distillation.

Reads FENs from a JSONL input ({"fen": ...}), queries Stockfish at a fixed
depth with MultiPV=5, and writes {"fen", "moves": [(uci, cp), ...], "depth"}.
Moves are ordered best-first; cp==null encodes a mate score.

usage:
    .venv/bin/python tools/policy_label.py --data tools/lichess.jsonl \
        --out tools/data/policy_sf.jsonl --n 20000 --depth 14 --workers 4
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class SF:
    def __init__(self, path, threads=1, hash_mb=256):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self.send("uci")
        while True:
            line = self.p.stdout.readline()
            if not line or line.strip() == "uciok":
                break
        self.send(f"setoption name Threads value {threads}")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("setoption name MultiPV value 5")
        self.send("isready")
        while True:
            line = self.p.stdout.readline()
            if not line or line.strip() == "readyok":
                break

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def analyse(self, fen, depth):
        self.send(f"position fen {fen}")
        self.send(f"go depth {depth}")
        rows = {}
        t0 = time.time()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("stockfish died")
            if line.startswith("bestmove"):
                break
            if not line.startswith("info depth"):
                continue
            parts = line.split()
            try:
                mpv = int(parts[parts.index("multipv") + 1])
                si = parts.index("score")
                kind, val = parts[si + 1], int(parts[si + 2])
                pv_i = parts.index("pv")
                move = parts[pv_i + 1]
            except (ValueError, IndexError):
                continue
            cp = val if kind == "cp" else None
            rows[mpv] = (move, cp)
            if time.time() - t0 > 30:
                break
        return [rows[k] for k in sorted(rows)]

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def load_fens(path, n, seed=7):
    import random
    rng = random.Random(seed)
    fens = []
    with open(path) as f:
        lines = f.readlines()
    rng.shuffle(lines)
    seen = set()
    for line in lines:
        try:
            fen = json.loads(line)["fen"]
        except Exception:
            continue
        epd = " ".join(fen.split()[:4])
        if epd in seen:
            continue
        seen.add(epd)
        fens.append(fen)
        if len(fens) >= n:
            break
    return fens


def worker(wid, fens, out_path, stockfish, depth, done):
    sf = SF(stockfish)
    try:
        with open(out_path, "w") as out:
            for i, fen in enumerate(fens):
                try:
                    moves = sf.analyse(fen, depth)
                except Exception as e:
                    print(f"[w{wid}] error {e}", flush=True)
                    continue
                if moves:
                    out.write(json.dumps(
                        {"fen": fen, "depth": depth,
                         "moves": [{"uci": u, "cp": c} for u, c in moves]}) + "\n")
                    out.flush()
                done[wid] += 1
                if i % 200 == 0:
                    print(f"[w{wid}] {i}/{len(fens)}", flush=True)
    finally:
        sf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/lichess.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=14)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stockfish", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    fens = load_fens(args.data, args.n, args.seed)
    print(f"positions: {len(fens)}", flush=True)
    shards = [fens[i::args.workers] for i in range(args.workers)]
    done = [0] * args.workers
    threads = []
    t0 = time.time()
    for wid in range(args.workers):
        out_path = args.out + f".part{wid}"
        t = threading.Thread(
            target=worker,
            args=(wid, shards[wid], out_path, args.stockfish, args.depth, done),
            daemon=True)
        t.start()
        threads.append(t)
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        tot = sum(done)
        print(f"done {tot}/{len(fens)} in {time.time()-t0:.0f}s "
              f"({tot/max(1,time.time()-t0):.1f}/s)", flush=True)
    for t in threads:
        t.join(timeout=30)
    with open(args.out, "w") as out:
        for wid in range(args.workers):
            p = args.out + f".part{wid}"
            if os.path.exists(p):
                with open(p) as f:
                    out.write(f.read())
                os.remove(p)
    print(f"wrote {args.out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
