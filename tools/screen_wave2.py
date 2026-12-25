#!/usr/bin/env python3
"""Quiet 1-Thread Scientific Pre-Screener for Wave-2 Search/Eval Toggles.

Runs every candidate toggle against the default baseline on:
  1. 20 diverse opening/middlegame/endgame positions at fixed `depth 12` (measures
     exact geometric-mean nodes-to-depth and % branching-factor reduction!).
  2. Our 36-position Stockfish-19-verified GM Tactical & Strategic Suite at
     `depth 11` (catches any over-pruning regression on tactics/endgames and
     prints exact +gained/-lost puzzle IDs vs baseline!).

Runs quietly on 1 thread (battery/library-friendly, ~45s total) and prints a
ranked table to prioritize the home 10T SPRT queue in `tools/sprt_wave2.sh`.
"""
from __future__ import annotations

import argparse
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tactics_bench as tb

CANDIDATES = [
    ("baseline", ""),
    ("qs_evasion_v2", "qs_evasion_v2=1"),
    ("skip_quiets_lmp", "skip_quiets_lmp=1"),
    ("asp_v2", "asp_v2=1"),
    ("lin_cap_see", "lin_cap_see=1"),
    ("opp_worsening", "opp_worsening=1"),
    ("nmp_verify", "nmp_verify=1"),
    ("countermove", "countermove=1"),
    ("hindsight_lmr", "hindsight_lmr=1"),
    ("corr_complexity", "corr_complexity=1"),
    ("fail_low_bonus", "fail_low_bonus=1"),
    ("mate_threat", "mate_threat=1"),
    ("endgame_scale", "endgame_scale=1"),
]

# 20 diverse opening/middlegame/sharp/endgame FENs for fixed-depth node efficiency.
EFF_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8",
    "r2q1rk1/1b1nbppp/p2p1n2/1pp1p3/3PP3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 0 11",
    "3r2k1/pb2qppp/1pn1pn2/2p5/2PP4/1PB1PN2/P2NBPPP/2RQ1RK1 w - - 0 13",
    "5rk1/1p3ppp/p2b1q2/3p4/3P4/1P1Q1N2/P4PPP/2R3K1 b - - 0 22",
    "6k1/5pp1/p2p3p/1p1P4/2r1P3/P1R3PP/1P3PK1/8 w - - 0 1",
    "r1b2rk1/pp2qppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
    "r2q1rk1/pp1bbppp/3p1n2/2p3B1/2B1P3/2Q5/PPP2PPP/RN2R1K1 w - - 0 1",
    "r1b1qrk1/p1n3bp/3p1np1/1p1PppN1/1P2P3/PQN5/3BBPPP/R4RK1 w - - 0 1",
    "r4rk1/pbn2pp1/1p1q1b1p/3pN3/3P1P2/1QN3P1/PP4BP/R4RK1 w - - 0 1",
    "r1r3k1/3b3p/2nnp1p1/1p1p4/p2P1N1P/1P1B1N2/P4PP1/2R2RK1 b - - 0 1",
    "8/5pk1/6p1/3P3p/1P6/5K1P/6P1/8 w - - 0 1",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 1",
    "4rrk1/5pp1/1pN1pn1p/p2q4/P2P3P/2R3P1/1PQ2P2/2R3K1 b - - 0 1",
]


def eval_toggle(
    binary: str, net: str | None, param_str: str, eff_depth: int, tac_depth: int
) -> Tuple[float, int, set[str], int]:
    p = subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
    )

    def send(cmd: str) -> None:
        assert p.stdin is not None
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    def wait_for(prefix: str) -> List[str]:
        assert p.stdout is not None
        out = []
        for l in p.stdout:
            s = l.strip()
            out.append(s)
            if s.startswith(prefix):
                break
        return out

    send("uci")
    wait_for("uciok")
    send("setoption name Hash value 64")
    if net:
        send(f"setoption name EvalFile value {net}")
    if param_str:
        send(f"setoption name SearchParams value {param_str}")
    send("isready")
    wait_for("readyok")

    node_counts = []
    for fen in EFF_FENS:
        send("ucinewgame")
        send("isready")
        wait_for("readyok")
        send(f"position fen {fen}")
        send(f"go depth {eff_depth}")
        lines = wait_for("bestmove")
        nodes = 1
        for l in lines:
            if l.startswith("info ") and " nodes " in l:
                toks = l.split()
                nodes = int(toks[toks.index("nodes") + 1])
        node_counts.append(max(1, nodes))

    solved_ids: set[str] = set()
    tac_nodes = 0
    for c in tb.BUILTIN_SUITE:
        send("ucinewgame")
        send(f"setoption name UCI_Chess960 value {'true' if c.chess960 else 'false'}")
        send("isready")
        wait_for("readyok")
        send(f"position fen {c.fen}")
        send(f"go depth {tac_depth}")
        lines = wait_for("bestmove")
        bm = "0000"
        nd = 0
        for l in lines:
            if l.startswith("info ") and " nodes " in l:
                toks = l.split()
                nd = int(toks[toks.index("nodes") + 1])
            elif l.startswith("bestmove"):
                bm = l.split()[1]
        tac_nodes += nd
        ok = (
            tb.san_matches(c.fen, bm, c.bm_san, c.chess960)
            if c.bm_san
            else not tb.san_matches(c.fen, bm, c.am_san, c.chess960)
        )
        if ok:
            solved_ids.add(c.id)

    send("quit")
    p.wait(timeout=5)
    geo = math.exp(statistics.mean(math.log(n) for n in node_counts))
    return geo, sum(node_counts), solved_ids, tac_nodes


def main() -> None:
    ap = argparse.ArgumentParser(description="Quiet 1T pre-screen for all 12 Wave-2 search/eval toggles")
    ap.add_argument("--engine", default="/tmp/vesper-m6-v17-pgo", help="Path to Vesper binary")
    ap.add_argument("--net", default=None, help="Optional EvalFile override")
    ap.add_argument("--eff-depth", type=int, default=12, help="Fixed depth for 20-pos node efficiency (default 12)")
    ap.add_argument("--tac-depth", type=int, default=11, help="Fixed depth for 36-pos GM tactics (default 11)")
    ap.add_argument("--extra", action="append", default=[], help="Extra candidate as name:param1=v1,param2=v2")
    ap.add_argument("--only", default="", help="Comma-separated subset of built-in candidate names to run")
    args = ap.parse_args()

    cands = list(CANDIDATES)
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        cands = [c for c in cands if c[0] in want or c[0] == "baseline"]
    for spec in args.extra:
        if ":" in spec:
            n, pstr = spec.split(":", 1)
        else:
            n, pstr = spec, spec
        cands.append((n.strip(), pstr.strip()))

    print(f"=== Wave-2 1T Pre-Screen (20-pos d{args.eff_depth} nodes + 36-pos d{args.tac_depth} GM tactics) ===")
    print(f"{'Toggle':<18s} {'GeoNodes':>10s} {'Delta':>8s} {'Tactics':>9s} {'TacNodes':>11s}  Diff vs baseline")
    base_geo = None
    base_ids: set[str] = set()
    rows = []
    for name, pstr in cands:
        geo, tot, solved_ids, tnodes = eval_toggle(args.engine, args.net, pstr, args.eff_depth, args.tac_depth)
        if base_geo is None:
            base_geo = geo
            base_ids = solved_ids
        delta = (geo / base_geo - 1.0) * 100.0
        gained = sorted(solved_ids - base_ids)
        lost = sorted(base_ids - solved_ids)
        diff_parts = [f"+{x}" for x in gained] + [f"-{x}" for x in lost]
        diff_str = " ".join(diff_parts) if diff_parts else ("-" if name != "baseline" else "REF")
        rows.append((name, pstr, geo, delta, len(solved_ids), tnodes, diff_str))
        print(f"{name:<18s} {geo:10.0f} {delta:+7.2f}% {len(solved_ids):4d}/36  {tnodes:11,d}  {diff_str}", flush=True)

    # Sort non-baseline toggles by tactical preservation first, then largest node reduction!
    ranked = sorted(rows[1:], key=lambda r: (-r[4], r[3]))
    print("\n=== Recommended Home SPRT Priority Order ===")
    for rank, (name, pstr, geo, delta, solved, _, diff_str) in enumerate(ranked, 1):
        print(f"  {rank:2d}. {pstr:<26s} (d{args.eff_depth} nodes {delta:+6.2f}%, tactics {solved}/36 [{diff_str}])")


if __name__ == "__main__":
    main()
