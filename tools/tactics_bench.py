#!/usr/bin/env python3
"""Tactical & Strategic Test Suite Runner for Vesper (EPD / built-in GM suite).

Benchmarks one or more engines/nets on a curated 36-position Grandmaster suite
covering:
  - Sacrificial Attacks & Mating Nets
  - Tactical Combinations (forks, pins, deflections, clearances, X-rays)
  - Underpromotions & Passed-Pawn Breakthroughs
  - Endgame Precision (opposition, Lucena/Philidor, zugzwang, fortresses)
  - Chess960 Castling & King-Safety Tactics

Supports both built-in suite and any external `.epd` file (e.g. WAC, Arasan, STS)
with `bm` (best move) and `am` (avoid move) tags.

Usage:
    python3 tools/tactics_bench.py --engine /tmp/vesper-m6-v14-pgo --movetime 250
    python3 tools/tactics_bench.py --engine /tmp/vesper-m6-v14-pgo \\
        --nets v3-1536=tools/nets/tempest-screlu-1536x10hm-v3.bin v4-320=/tmp/v4-320.bin \\
        --movetime 300
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class EpdCase:
    id: str
    category: str
    fen: str
    bm_san: List[str]
    am_san: List[str]
    chess960: bool = False


# 36 curated positions with verified SAN best moves (`bm`) or avoid moves (`am`).
BUILTIN_SUITE: List[EpdCase] = [
    # --- Sacrificial Attacks & Mating Nets ---
    EpdCase("WAC.001", "attack", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", ["Qg6"], []),
    EpdCase("WAC.004", "attack", "r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1", ["Qxh7+"], []),
    EpdCase("WAC.011", "attack", "2q1r1k1/1ppb4/r2p1Pp1/p4n1p/2P1n3/5NPP/PP3Q1K/2BRRB2 w - - 0 1", ["f7+"], []),
    EpdCase("WAC.014", "attack", "r2rb1k1/pp1q1p1p/2n1p1p1/2bp4/5P2/PP1BPR1Q/1BPN2PP/R5K1 w - - 0 1", ["Qxh7+"], []),
    EpdCase("WAC.021", "attack", "r1b2rk1/pp2bppp/2n1p3/q3N3/2BP4/2N5/PP2QPPP/R1B2RK1 w - - 0 1", ["Nf3"], []),
    EpdCase("WAC.029", "attack", "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1", ["Qd1+"], []),
    EpdCase("WAC.035", "attack", "2r2rk1/1bqnbpp1/1p1ppn1p/pP6/N1P1P3/P2B1N1P/1B2QPP1/R2R2K1 b - - 0 1", ["Bxe4"], []),
    EpdCase("WAC.041", "attack", "r5k1/1b1nqpbp/pp4p1/5P2/1n1B4/1N2B3/PPP1Q2P/2KR1R2 w - - 0 1", ["Bxg7"], []),
    EpdCase("MORPHY.1", "attack", "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16", ["Qb8+"], []),
    EpdCase("LEGALL.1", "attack", "r1bqkb1r/ppp2ppp/2np1n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5", ["Ng5", "d3", "d4"], []),
    # --- Tactical Combinations (deflections, pins, clearances, forks) ---
    EpdCase("WAC.002", "tactics", "8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1", ["Rxb2"], []),
    EpdCase("WAC.005", "tactics", "5rk1/1ppb3p/p1pb4/6q1/3P1p1r/2P1R2P/PP1BQ1P1/5RKN w - - 0 1", ["Rg3"], []),
    EpdCase("WAC.010", "tactics", "2br2k1/2q3rn/p2NppQ1/2p1P3/Pp5R/4P3/1P3PPP/3R2K1 w - - 0 1", ["Rxh7"], []),
    EpdCase("LASKER.1", "tactics", "2r3k1/q4ppp/p3p3/pnNp4/2rP4/2P2P2/4R1PP/2R1Q1K1 b - - 0 1", ["R8xc5"], []),
    EpdCase("SMOTHER1", "tactics", "r4rk1/pp3ppp/8/3N4/8/1Q6/PPP2PPP/R5K1 w - - 0 1", ["Ne7+"], []),
    EpdCase("WAC.023", "tactics", "r1bqk2r/ppp1bppp/2n5/3p4/3Pn3/3B1N2/PPP2PPP/RNBQ1RK1 b kq - 0 7", ["Bg4", "O-O", "Nb4"], []),
    EpdCase("WAC.026", "tactics", "6k1/6p1/7p/3Pn3/5p2/4rBqP/P4RP1/5QK1 b - - 0 1", ["Re1"], []),
    EpdCase("WAC.032", "tactics", "r3r1k1/ppqb1ppp/8/4p1NQ/8/2P5/PP3PPP/R3R1K1 b - - 0 1", ["Bf5"], []),
    EpdCase("WAC.037", "tactics", "r4rk1/1p2ppbp/p2pbnp1/q7/3BPPP1/2N2B2/PPP4P/R2Q1RK1 b - - 0 1", ["Bxg4"], []),
    EpdCase("WAC.046", "tactics", "5r1k/p5pp/8/1P1pq3/P1p2nR1/Q7/5BPP/6K1 b - - 0 1", ["Qe1+"], []),
    # --- Promotions & Pawn Breakthroughs ---
    EpdCase("PROMO.01", "promo", "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1", ["a8=Q", "b8=Q", "c8=Q"], []),
    EpdCase("PROMO.02", "promo", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", ["dxc8=Q", "dxc8=R"], []),
    EpdCase("PROMO.03", "promo", "8/5P1k/8/8/8/8/6K1/7r w - - 0 1", ["f8=Q"], []),
    EpdCase("BREAK.01", "promo", "8/ppp5/8/PPP5/8/4k3/8/7K w - - 0 1", ["b6"], []),
    EpdCase("SAAVEDRA", "promo", "8/2P5/8/8/3r4/8/2K5/k7 w - - 0 1", ["c8=R"], []),
    EpdCase("UNDER.02", "promo", "8/1P6/8/8/8/2k5/2p5/2K5 w - - 0 1", ["b8=Q"], []),
    # --- Endgame Precision (Lucena, opposition, zugzwang, rook activity) ---
    EpdCase("END.01", "endgame", "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1", ["Rd1+", "Rc4"], []),
    EpdCase("END.02", "endgame", "8/8/8/8/3k4/8/3P4/3K4 w - - 0 1", ["Ke2", "Kc2"], []),
    EpdCase("END.03", "endgame", "8/p7/8/1P6/K1k3p1/6P1/7P/8 w - - 0 1", ["Ka5"], []),
    EpdCase("END.04", "endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", ["Rxf4+"], []),
    EpdCase("END.05", "endgame", "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 1", ["a3", "Be4", "Kd6"], []),
    EpdCase("END.06", "endgame", "6k1/5pp1/p2p3p/1p1P4/2r1P3/P1R3PP/1P3PK1/8 w - - 0 1", ["Rxc4"], []),
    # --- Chess960 Castling & Opening Tactics ---
    EpdCase("F960.01", "chess960", "4k3/8/8/8/8/8/8/R5KR w HA - 0 1", ["O-O", "O-O-O", "Re1+", "Ra7", "Rh7", "Ra8+"], [], chess960=True),
    EpdCase("F960.02", "chess960", "4k3/8/8/8/8/8/4p3/4K2R w H - 0 1", ["Kxe2"], [], chess960=True),
    EpdCase("F960.03", "chess960", "rkbqnbnr/pppppppp/8/8/8/8/PPPPPPPP/RKBQNBNR w HAha - 0 1", [], ["f3", "g4"], chess960=True),
    EpdCase("F960.04", "chess960", "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w KQkq - 0 1", [], ["g3"], chess960=True),
]


def load_epd_file(path: Path) -> List[EpdCase]:
    cases: List[EpdCase] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            fen = " ".join(parts[:4]) + " 0 1"
            rest = " ".join(parts[4:])
            bm_m = re.search(r"\bbm\s+([^;]+);", rest)
            am_m = re.search(r"\bam\s+([^;]+);", rest)
            id_m = re.search(r'\bid\s+"([^"]+)"', rest)
            bm = bm_m.group(1).split() if bm_m else []
            am = am_m.group(1).split() if am_m else []
            cid = id_m.group(1) if id_m else f"EPD.{idx:03d}"
            if bm or am:
                cases.append(EpdCase(cid, "epd", fen, bm, am))
    return cases


def san_matches(fen: str, uci_mv: str, targets_san: List[str], chess960: bool) -> bool:
    import chess

    board = chess.Board(fen, chess960=chess960)
    try:
        mv = chess.Move.from_uci(uci_mv)
    except ValueError:
        return False
    if mv not in board.legal_moves:
        return False
    san = board.san(mv).rstrip("+#!?")
    for t in targets_san:
        if san == t.rstrip("+#!?"):
            return True
    return False


class UciEngine:
    def __init__(self, binary: str, eval_file: Optional[str], hash_mb: int, threads: int):
        self.proc = subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send(f"setoption name Threads value {threads}")
        if eval_file:
            self.send(f"setoption name EvalFile value {eval_file}")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, prefix: str) -> List[str]:
        assert self.proc.stdout is not None
        lines: List[str] = []
        for line in self.proc.stdout:
            s = line.strip()
            lines.append(s)
            if s.startswith(prefix):
                break
        return lines

    def solve(self, case: EpdCase, movetime_ms: int, depth: Optional[int]) -> Tuple[str, int, int, int, int]:
        """Returns `(bestmove_uci, final_depth, solve_time_ms, total_nodes, score_cp)`."""
        self.send("ucinewgame")
        self.send(f"setoption name UCI_Chess960 value {'true' if case.chess960 else 'false'}")
        self.send("isready")
        self.wait_for("readyok")
        self.send(f"position fen {case.fen}")
        if depth is not None:
            self.send(f"go depth {depth}")
        else:
            self.send(f"go movetime {movetime_ms}")

        lines = self.wait_for("bestmove")
        best_uci = "0000"
        final_d = 0
        total_nodes = 0
        score_cp = 0
        first_hit_ms = movetime_ms
        hit_streak = False
        for l in lines:
            if l.startswith("info ") and " pv " in l:
                toks = l.split()
                try:
                    d = int(toks[toks.index("depth") + 1])
                    t_ms = int(toks[toks.index("time") + 1])
                    nd = int(toks[toks.index("nodes") + 1])
                    pv0 = toks[toks.index("pv") + 1]
                    final_d = d
                    total_nodes = nd
                    if "cp" in toks:
                        score_cp = int(toks[toks.index("cp") + 1])
                    elif "mate" in toks:
                        m = int(toks[toks.index("mate") + 1])
                        score_cp = 30000 if m > 0 else -30000
                    ok = (
                        san_matches(case.fen, pv0, case.bm_san, case.chess960)
                        if case.bm_san
                        else not san_matches(case.fen, pv0, case.am_san, case.chess960)
                    )
                    if ok and not hit_streak:
                        first_hit_ms = t_ms
                        hit_streak = True
                    elif not ok:
                        hit_streak = False
                except (ValueError, IndexError):
                    pass
            elif l.startswith("bestmove"):
                toks = l.split()
                if len(toks) >= 2:
                    best_uci = toks[1]
        return best_uci, final_d, first_hit_ms, total_nodes, score_cp

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def run_suite(
    label: str,
    binary: str,
    eval_file: Optional[str],
    cases: List[EpdCase],
    movetime_ms: int,
    depth: Optional[int],
    hash_mb: int,
    threads: int,
    verbose: bool,
) -> Dict[str, object]:
    eng = UciEngine(binary, eval_file, hash_mb, threads)
    solved = 0
    by_cat: Dict[str, List[int]] = {}
    solve_times: List[int] = []
    total_nodes = 0
    misses: List[str] = []
    t0 = time.monotonic()

    try:
        for c in cases:
            mv, d, hit_ms, nodes, sc = eng.solve(c, movetime_ms, depth)
            total_nodes += nodes
            if c.bm_san:
                ok = san_matches(c.fen, mv, c.bm_san, c.chess960)
            else:
                ok = not san_matches(c.fen, mv, c.am_san, c.chess960)
            by_cat.setdefault(c.category, [0, 0])
            by_cat[c.category][1] += 1
            if ok:
                solved += 1
                by_cat[c.category][0] += 1
                solve_times.append(hit_ms)
            else:
                misses.append(f"{c.id} (got {mv}, want {'/'.join(c.bm_san) if c.bm_san else '!'+'/'.join(c.am_san)})")
            if verbose:
                mark = "PASS" if ok else "MISS"
                print(f"  [{mark}] {c.id:<10s} ({c.category:<8s}) mv={mv:<6s} d={d:2d} hit={hit_ms:4d}ms cp={sc:+6d}")
    finally:
        eng.close()

    elapsed = time.monotonic() - t0
    avg_hit = sum(solve_times) / max(1, len(solve_times))
    return {
        "label": label,
        "solved": solved,
        "total": len(cases),
        "pct": 100.0 * solved / max(1, len(cases)),
        "avg_hit_ms": avg_hit,
        "nps": total_nodes / max(1e-6, elapsed),
        "by_cat": by_cat,
        "misses": misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Vesper Tactical & Strategic EPD Suite Benchmark")
    ap.add_argument("--engine", default="./target/release/vesper", help="Path to Vesper UCI binary")
    ap.add_argument(
        "--nets",
        nargs="*",
        default=[],
        help="Optional label=path pairs to compare multiple nets (e.g. v3=net1.bin v4=net2.bin)",
    )
    ap.add_argument("--epd", type=Path, default=None, help="Optional external .epd file")
    ap.add_argument("--movetime", type=int, default=200, help="Milliseconds per position (default 200)")
    ap.add_argument("--depth", type=int, default=None, help="Fixed search depth (overrides movetime)")
    ap.add_argument("--hash", type=int, default=64, help="Hash MB (default 64)")
    ap.add_argument("--threads", type=int, default=1, help="Threads (default 1)")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-position results")
    args = ap.parse_args()

    cases = load_epd_file(args.epd) if args.epd else BUILTIN_SUITE
    targets: List[Tuple[str, Optional[str]]] = []
    if args.nets:
        for item in args.nets:
            if "=" in item:
                k, v = item.split("=", 1)
                targets.append((k, v))
            else:
                targets.append((Path(item).stem, item))
    else:
        targets.append(("embedded", None))

    mode = f"depth {args.depth}" if args.depth else f"{args.movetime}ms/pos"
    print(f"=== Vesper Tactical & Strategic Suite ({len(cases)} positions, {mode}, {args.threads}T, Hash {args.hash}MB) ===")
    results = []
    for label, net_path in targets:
        if args.verbose:
            print(f"\n--- {label} ---")
        r = run_suite(label, args.engine, net_path, cases, args.movetime, args.depth, args.hash, args.threads, args.verbose)
        results.append(r)

    print("\nSummary:")
    print(f"  {'Config':<16s} {'Solved':>10s} {'Rate':>7s} {'AvgHit':>8s}  Categories")
    for r in results:
        cats = "  ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(r["by_cat"].items()))
        print(f"  {r['label']:<16s} {r['solved']:>4d}/{r['total']:<5d} {r['pct']:6.1f}% {r['avg_hit_ms']:6.1f}ms  {cats}")
        if r["misses"]:
            print(f"    misses: {', '.join(r['misses'][:8])}" + (" ..." if len(r["misses"]) > 8 else ""))


if __name__ == "__main__":
    main()
