#!/usr/bin/env python3
"""Read, write and featurise Patricia's perspective evaluation nets.

Patricia's three nets are raw little-endian blobs with no header:

    768*1024 int16 feature weights
    1024      int16 feature bias
    2048      int16 output weights   (White accumulator, Black accumulator)
    1         int16 output bias

The float view used by the trainer is exact:

    a = clamp((bias + sum(feature rows)) / 255, 0, 1)
    h = a * a
    cp = h_white . out_w[:1024] + h_black . out_w[1024:] + out_bias * 400 / (255*64)

For Black to move the two output halves are swapped, so the score is always
from the side to move's point of view (matching UCI scores).
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import chess
import numpy as np

INPUTS = 768
HIDDEN = 1024
NET_BYTES = INPUTS * HIDDEN * 2 + HIDDEN * 2 + HIDDEN * 2 * 2 + 2

# Patricia's feature layout: six piece types x two colours x 64 squares.
PIECE_BASE = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
              chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}


def parse(path: str | Path):
    raw = Path(path).read_bytes()
    if len(raw) != NET_BYTES:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {NET_BYTES}")
    off = 0
    ft = np.frombuffer(raw, dtype="<i2", count=INPUTS * HIDDEN, offset=off).copy()
    off += INPUTS * HIDDEN * 2
    bias = np.frombuffer(raw, dtype="<i2", count=HIDDEN, offset=off).copy()
    off += HIDDEN * 2
    out = np.frombuffer(raw, dtype="<i2", count=HIDDEN * 2, offset=off).copy()
    off += HIDDEN * 2 * 2
    out_bias = struct.unpack_from("<h", raw, off)[0]
    return {"ft": ft.reshape(INPUTS, HIDDEN), "bias": bias,
            "out": out.reshape(2, HIDDEN), "out_bias": out_bias}


def write(path: str | Path, p) -> None:
    ft = np.asarray(p["ft"], dtype="<i2").reshape(-1)
    bias = np.asarray(p["bias"], dtype="<i2").reshape(-1)
    out = np.asarray(p["out"], dtype="<i2").reshape(-1)
    out_bias = int(np.asarray(p["out_bias"]).reshape(-1)[0])
    assert ft.size == INPUTS * HIDDEN and bias.size == HIDDEN and out.size == HIDDEN * 2
    Path(path).write_bytes(ft.tobytes() + bias.tobytes() + out.tobytes()
                           + struct.pack("<h", out_bias))


def read_scale(net_dir: str | Path) -> int:
    """Accumulator units per 1.0 of activation (Patricia's seed = 255)."""
    path = Path(net_dir) / "scale.txt"
    if not path.exists():
        return 1
    try:
        scale = int(path.read_text().strip())
    except ValueError:
        return 1
    return scale if 1 <= scale <= 128 else 1


def to_float(p, ft_scale: int = 1):
    """Integer net -> the exact float parameterisation used by the trainer."""
    qa = 255.0 * ft_scale
    return {
        "ft": p["ft"].astype(np.float32) / qa,
        "bias": p["bias"].astype(np.float32) / qa,
        "out": p["out"].astype(np.float32) * (400.0 / 64.0),
        "out_bias": np.float32(p["out_bias"]) * (400.0 / (qa * 64.0)),
    }


def to_int(p, ft_scale: int = 1):
    """Float parameterisation -> Patricia's integer file layout."""
    qa = 255.0 * ft_scale
    return {
        "ft": np.clip(np.rint(p["ft"] * qa), -32768, 32767).astype(np.int16),
        "bias": np.clip(np.rint(p["bias"] * qa), -32768, 32767).astype(np.int16),
        "out": np.clip(np.rint(p["out"] / (400.0 / 64.0)), -32768, 32767).astype(np.int16),
        "out_bias": int(np.clip(np.rint(p["out_bias"] / (400.0 / (qa * 64.0))),
                                -32768, 32767)),
    }


def feature_indices(board: chess.Board):
    """Return (white perspective features, black perspective features)."""
    white: list[int] = []
    black: list[int] = []
    for sq, piece in board.piece_map().items():
        base = PIECE_BASE[piece.piece_type]
        color = 0 if piece.color == chess.WHITE else 1
        white.append(color * 384 + base * 64 + sq)
        black.append((color ^ 1) * 384 + base * 64 + (sq ^ 56))
    return white, black


def total_material(board: chess.Board) -> int:
    vals = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    return sum(vals[p.piece_type] for p in board.piece_map().values())


def phase_of(board: chess.Board) -> int:
    """0 = middlegame, 1 = endgame (material only; matches the Rust seed)."""
    return 1 if total_material(board) < 3500 else 0


def evaluate(p, board: chess.Board, phase: int | None = None) -> int:
    """Float-view evaluation in centipawns, side-to-move relative."""
    if phase is None:
        phase = phase_of(board)
    q = p[phase] if isinstance(p, (list, tuple)) else p
    w, b = feature_indices(board)
    acc_w = q["bias"] + q["ft"][w].sum(axis=0)
    acc_b = q["bias"] + q["ft"][b].sum(axis=0)
    hw = np.clip(acc_w, 0.0, 1.0) ** 2
    hb = np.clip(acc_b, 0.0, 1.0) ** 2
    if board.turn == chess.WHITE:
        return int(round(float(hw @ q["out"][0] + hb @ q["out"][1] + q["out_bias"])))
    return int(round(float(hw @ q["out"][1] + hb @ q["out"][0] + q["out_bias"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="tools/nets/patricia")
    ap.add_argument("--fen", action="append", default=[])
    args = ap.parse_args()
    names = ["fingolfin", "finarfin", "feanor"]
    nets = [to_float(parse(Path(args.nets) / f"{n}.nnue")) for n in names]
    fens = args.fen or [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ]
    for fen in fens:
        b = chess.Board(fen)
        print(fen, "float", evaluate(nets, b), "phase", phase_of(b))


if __name__ == "__main__":
    main()
