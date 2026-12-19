#!/usr/bin/env python3
"""Score a borrowed policy head (lc0 network prior) against our own prior.

Runs lc0 at the root with VerboseMoveStats and `go nodes 1`, which prints the
network's policy prior P for every legal move without searching.  We then ask
the same question we ask of Tempest's sparse prior: how well does it rank
Stockfish's preferred move?

Reports top-1, mean rank, MRR, plus policy mass on SF's labelled top-5, split
by position decisiveness (cp gap between SF best and second choice).

Usage:
  .venv/bin/python tools/policy_lc0.py \
      --data tools/data/policy_sf_partial.jsonl \
      --lc0 /opt/homebrew/bin/lc0 \
      --net "/Users/.../t1-256x10-distilled-swa-2432500.pb.gz" \
      --n 400 --backend eigen
"""
import argparse
import json
import re
import subprocess

import chess

PRIOR_RE = re.compile(
    r"info string (\S+)\s+\(\s*\d+\s*\)\s+N:\s*\d+.*?\(P:\s*([0-9.]+)%\)")


class Lc0:
    def __init__(self, path, net, backend, threads=1):
        self.p = subprocess.Popen(
            [path, f"--weights={net}", f"--backend={backend}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.send("uci")
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 died during handshake")
            if line.strip() == "uciok":
                break
        self.send(f"setoption name Threads value {threads}")
        self.send("setoption name VerboseMoveStats value true")
        self.send("isready")
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 died during isready")
            if line.strip() == "readyok":
                break

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def priors(self, fen):
        self.send(f"position fen {fen}")
        self.send("go nodes 1")
        priors = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("lc0 died during search")
            if line.startswith("bestmove"):
                break
            m = PRIOR_RE.match(line.strip())
            if m:
                priors[m.group(1)] = float(m.group(2)) / 100.0
        return priors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lc0", default="/opt/homebrew/bin/lc0")
    ap.add_argument("--net", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--backend", default="eigen")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--csv", default="")
    ap.add_argument("--dump-priors", default="",
                    help="write fen + full prior distribution as JSONL")
    args = ap.parse_args()

    rows = []
    for line in open(args.data):
        r = json.loads(line)
        if len(r.get("moves", [])) >= 2:
            rows.append(r)
        if len(rows) >= args.n:
            break
    print(f"positions: {len(rows)}")

    e = Lc0(args.lc0, args.net, args.backend, args.threads)
    out = []
    dump = open(args.dump_priors, "w") if args.dump_priors else None
    for i, r in enumerate(rows):
        board = chess.Board(r["fen"])
        fen = board.fen()
        pri = e.priors(fen)
        if dump is not None:
            dump.write(json.dumps({"fen": fen, "priors": pri}) + "\n")
        moves = r["moves"]
        best = moves[0]["uci"]
        cps = [m.get("cp") for m in moves[:2]]
        gap = 10000 if any(c is None for c in cps) else cps[0] - cps[1]
        legal = [m.uci() for m in board.legal_moves]
        if best not in legal or not pri:
            continue
        ranked = sorted(legal, key=lambda u: -pri.get(u, 0.0))
        rank = ranked.index(best) + 1
        mass = sum(pri.get(m["uci"], 0.0) for m in moves)
        out.append((best, rank, mass, gap, len(legal)))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    e.p.stdin.write("quit\n")
    e.p.stdin.flush()
    e.p.wait(timeout=15)
    if dump is not None:
        dump.close()
        print(f"wrote {args.dump_priors}")

    def report(tag, subset):
        if not subset:
            return
        n = len(subset)
        ranks = [s[1] for s in subset]
        top1 = sum(1 for x in ranks if x == 1) / n
        mean_rank = sum(ranks) / n
        mrr = sum(1.0 / x for x in ranks) / n
        mass = sum(s[2] for s in subset) / n
        print(f"{tag:<10} n={n:<4} top1={top1:.3f} mean_rank={mean_rank:.2f} "
              f"mrr={mrr:.3f} top5_mass={mass:.2f}")

    report("all", out)
    for g in (30, 60, 120):
        report(f"gap>={g}", [s for s in out if s[3] >= g])

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("best,rank,mass,gap,nlegal\n")
            for s in out:
                f.write(f"{s[0]},{s[1]},{s[2]:.6f},{s[3]},{s[4]}\n")
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
