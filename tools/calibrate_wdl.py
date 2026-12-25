#!/usr/bin/env python3
"""Calibrate Vesper's material-aware UCI_ShowWDL polynomial model from PGN games.

Fits the Stockfish-form symmetric logistic WDL model:
    P(win | v, m)  = 1 / (1 + exp((a(m) - v) / b(m)))
    P(loss | v, m) = 1 / (1 + exp((a(m) + v) / b(m)))
    P(draw | v, m) = 1 - P(win) - P(loss)

where `m = clamp(p + 3*n + 3*b + 5*r + 9*q, 17, 78) / 58.0`, and `a(m)`, `b(m)`
are cubic polynomials in `m`.

Usage:
    python3 tools/calibrate_wdl.py games.pgn [--min-ply 16] [--max-cp 1500]

Requires `python-chess` and `scipy` (or falls back to pure-Python/numpy Adam).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

SCORE_RE = re.compile(r"([+-]?\d+\.\d+|#?[+-]?M\d+)")

PIECE_W = {
    1: 1,  # PAWN
    2: 3,  # KNIGHT
    3: 3,  # BISHOP
    4: 5,  # ROOK
    5: 9,  # QUEEN
}


def board_material(board) -> int:
    total = 0
    for pt, w in PIECE_W.items():
        total += w * (len(board.pieces(pt, True)) + len(board.pieces(pt, False)))
    return total


def parse_pgn_samples(
    pgn_paths: List[Path], min_ply: int, max_cp: int, engine_filter: str | None
) -> List[Tuple[float, float, int]]:
    """Return list of `(cp_stm, material_norm, outcome_stm)` with outcome in {+1, 0, -1}."""
    import chess.pgn

    samples: List[Tuple[float, float, int]] = []
    games = 0
    for p in pgn_paths:
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                res_str = game.headers.get("Result", "*")
                if res_str == "1-0":
                    res_w = 1
                elif res_str == "0-1":
                    res_w = -1
                elif res_str == "1/2-1/2":
                    res_w = 0
                else:
                    continue
                white_name = game.headers.get("White", "")
                black_name = game.headers.get("Black", "")
                games += 1

                board = game.board()
                ply = 0
                node = game
                while node.variations:
                    nxt = node.variation(0)
                    mover_white = board.turn
                    mover_name = white_name if mover_white else black_name
                    mat = board_material(board)
                    board.push(nxt.move)
                    ply += 1
                    node = nxt

                    if ply < min_ply:
                        continue
                    if engine_filter and engine_filter.lower() not in mover_name.lower():
                        continue
                    comment = nxt.comment or ""
                    m = SCORE_RE.search(comment)
                    if not m:
                        continue
                    tok = m.group(1)
                    if "M" in tok or "#" in tok:
                        continue
                    cp = float(tok) * 100.0
                    if abs(cp) > max_cp:
                        continue
                    outcome_stm = res_w if mover_white else -res_w
                    m_norm = max(17, min(78, mat)) / 58.0
                    samples.append((cp, m_norm, outcome_stm))
    print(f"Parsed {len(samples):,} annotated plies from {games:,} decisive/drawn games.", file=sys.stderr)
    return samples


def poly(c: Tuple[float, float, float, float], x: float) -> float:
    return ((c[0] * x + c[1]) * x + c[2]) * x + c[3]


def nll_and_brier(params: List[float], samples: List[Tuple[float, float, int]]) -> Tuple[float, float]:
    as_c = (params[0], params[1], params[2], params[3])
    bs_c = (params[4], params[5], params[6], params[7])
    nll = 0.0
    brier = 0.0
    eps = 1e-12
    for v, x, y in samples:
        a = poly(as_c, x)
        b = poly(bs_c, x)
        if b <= 1.0 or a <= 1.0:
            return 1e9, 1.0
        zw = max(-40.0, min(40.0, (a - v) / b))
        zl = max(-40.0, min(40.0, (a + v) / b))
        pw = 1.0 / (1.0 + math.exp(zw))
        pl = 1.0 / (1.0 + math.exp(zl))
        pd = max(eps, 1.0 - pw - pl)
        pw = max(eps, pw)
        pl = max(eps, pl)
        if y == 1:
            nll -= math.log(pw)
            brier += (1.0 - pw) ** 2 + pd**2 + pl**2
        elif y == 0:
            nll -= math.log(pd)
            brier += pw**2 + (1.0 - pd) ** 2 + pl**2
        else:
            nll -= math.log(pl)
            brier += pw**2 + pd**2 + (1.0 - pl) ** 2
    n = max(1, len(samples))
    return nll / n, brier / n


def fit_model(samples: List[Tuple[float, float, int]]) -> List[float]:
    init = [-5.7230, 17.3502, -15.6120, 163.9854, 67.5300, -115.9788, 63.5867, 34.4847]
    try:
        from scipy.optimize import minimize
    except ImportError:
        print("scipy not found — install scipy (`pip install scipy`) for MLE fitting.", file=sys.stderr)
        sys.exit(2)

    # Regularize high-order polynomial terms gently to prevent overfitting sparse material bins.
    def obj(p):
        loss, _ = nll_and_brier(p, samples)
        reg = 1e-6 * (p[0] ** 2 + p[1] ** 2 + p[4] ** 2 + p[5] ** 2)
        return loss + reg

    res = minimize(obj, init, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-4, "fatol": 1e-6})
    res = minimize(obj, res.x, method="BFGS", options={"maxiter": 1000})
    return [float(x) for x in res.x]


def print_report(params: List[float], samples: List[Tuple[float, float, int]]) -> None:
    nll, brier = nll_and_brier(params, samples)
    as_c = tuple(params[:4])
    bs_c = tuple(params[4:])
    print(f"\nFit complete: NLL = {nll:.5f}, Brier = {brier:.5f}")
    print("\n// Paste into src/search.rs:")
    print(f"const WDL_AS: [f64; 4] = [{as_c[0]:.4f}, {as_c[1]:.4f}, {as_c[2]:.4f}, {as_c[3]:.4f}];")
    print(f"const WDL_BS: [f64; 4] = [{bs_c[0]:.4f}, {bs_c[1]:.4f}, {bs_c[2]:.4f}, {bs_c[3]:.4f}];")
    print("\nCalibration preview (material -> a(m), b(m), W/D/L at 0, +100, +160, +250 cp):")
    for m in (20, 40, 58, 78):
        x = m / 58.0
        a = poly(as_c, x)
        b = poly(bs_c, x)
        row = []
        for cp in (0, 100, 160, 250):
            w = round(1000.0 / (1.0 + math.exp((a - cp) / b)))
            l = round(1000.0 / (1.0 + math.exp((a + cp) / b)))
            d = 1000 - w - l
            row.append(f"+{cp}:{w}/{d}/{l}")
        print(f"  m={m:2d} (a={a:5.1f}, b={b:4.1f}): " + "  ".join(row))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Vesper material-aware WDL model from PGNs")
    ap.add_argument("pgns", nargs="+", type=Path, help="Input PGN file(s) with engine eval comments")
    ap.add_argument("--min-ply", type=int, default=16, help="Skip opening book plies before this ply")
    ap.add_argument("--max-cp", type=int, default=1500, help="Ignore positions beyond |cp|")
    ap.add_argument("--engine", type=str, default=None, help="Only include moves by player matching substring")
    args = ap.parse_args()

    samples = parse_pgn_samples(args.pgns, args.min_ply, args.max_cp, args.engine)
    if len(samples) < 500:
        print(f"Only {len(samples)} samples found (need >= 500 for reliable fit).", file=sys.stderr)
        sys.exit(1)
    params = fit_model(samples)
    print_report(params, samples)


if __name__ == "__main__":
    main()
