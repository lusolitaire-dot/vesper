#!/usr/bin/env python3
"""Evaluate an `ALNP0002` (`AlnitakPolV2`) binary on `lc0_priors_4005.jsonl`.

Outputs apples-to-apples MG and EG Top-1, Top-3, cross-entropy (CE), logit std, and maxP.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
import chess
import numpy as np

INPUT_SIZE = 768
NUM_MOVES = 1858

# Build exact move -> Lc0 1858 index mapping from src/mcts_policy_v2_map.rs
def _load_map(repo_root: Path):
    import re
    txt = (repo_root / "src" / "mcts_policy_v2_map.rs").read_text()
    m1 = txt[txt.index("MOVE_TO_IDX"):]
    m1 = m1[m1.index("= [") + 3 :]
    m1 = m1[: m1.index("];")]
    move_to_idx = [int(x) for x in re.findall(r"\d+", m1)]
    m2 = txt[txt.index("UNDERPROMO_TO_IDX"):]
    m2 = m2[m2.index("= [") + 3 :]
    m2 = m2[: m2.index("];")]
    up_to_idx = [int(x) for x in re.findall(r"\d+", m2)]
    assert len(move_to_idx) == 4096 and len(up_to_idx) == 192
    return move_to_idx, up_to_idx


def _move_idx(mv: chess.Move, flip: int, move_to_idx, up_to_idx) -> int:
    fs = mv.from_square ^ flip
    ts = mv.to_square ^ flip
    # Lc0 1858 map: knight promotions use the plain from-to index; 1792+ holds rook/bishop/queen.
    if mv.promotion in (chess.QUEEN, chess.BISHOP, chess.ROOK):
        pr = {chess.ROOK: 0, chess.BISHOP: 1, chess.QUEEN: 2}[mv.promotion]
        idx = up_to_idx[(fs & 7) * 24 + (ts & 7) * 3 + pr]
        if idx != 0xFFFF:
            return idx
    return move_to_idx[fs * 64 + ts]


def _lc0_uci(board: chess.Board, mv: chess.Move) -> str:
    """UCI string in Lc0's notation: castling is king-takes-rook."""
    if board.is_castling(mv):
        rook_file = 7 if board.is_kingside_castling(mv) else 0
        mv = chess.Move(mv.from_square, chess.square(rook_file, chess.square_rank(mv.from_square)))
    return mv.uci()


def _is_eg(board: chess.Board) -> bool:
    n = sum(
        chess.popcount(board.pieces_mask(pt, col))
        for col in (chess.WHITE, chess.BLACK)
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    return n <= 6


def eval_bin(bin_path: Path, jsonl_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    move_to_idx, up_to_idx = _load_map(repo_root)

    raw = bin_path.read_bytes()
    assert raw[:8] == b"ALNP0002", f"{bin_path}: bad magic"
    hl, nm, qa, qb, _, _ = struct.unpack_from("<6I", raw, 8)
    assert nm == NUM_MOVES
    off = 32
    l0w = np.frombuffer(raw, dtype="<i2", count=INPUT_SIZE * hl, offset=off).reshape(INPUT_SIZE, hl).astype(np.int32)
    off += INPUT_SIZE * hl * 2
    l0b = np.frombuffer(raw, dtype="<i2", count=hl, offset=off).astype(np.int32)
    off += hl * 2
    l1w = np.frombuffer(raw, dtype=np.int8, count=nm * (hl // 2), offset=off).reshape(nm, hl // 2).astype(np.int32)
    off += nm * (hl // 2)
    l1b = np.frombuffer(raw, dtype="<f4", count=nm, offset=off)
    inv = 1.0 / (127.0 * float(qb))

    stats = {"MG": [0.0, 0, 0, 0, 0.0, 0.0], "EG": [0.0, 0, 0, 0, 0.0, 0.0]}
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        board = chess.Board(obj["fen"])
        priors = obj.get("priors") or {}
        legal = list(board.legal_moves)
        keys = [_lc0_uci(board, m) for m in legal]
        if not legal or not priors:
            continue
        t_probs = np.array([float(priors.get(k, 0.0)) for k in keys], dtype=np.float64)
        s = t_probs.sum()
        if s <= 0:
            continue
        t_probs /= s

        flip = 0x38 if board.turn == chess.BLACK else 0
        acc = l0b.copy()
        for sq, pc in board.piece_map().items():
            opp = 0 if pc.color == board.turn else 1
            pt = pc.piece_type - 1
            acc += l0w[opp * 384 + pt * 64 + (sq ^ flip)]
        va = np.clip(acc[: hl // 2], 0, qa)
        vb = np.clip(acc[hl // 2 :], 0, qa)
        pw = np.minimum((va * vb) >> 9, 127)

        idxs = np.array([_move_idx(chess.Move.from_uci(k), flip, move_to_idx, up_to_idx) for k in keys], dtype=np.int64)
        logits = (l1w[idxs] @ pw) * inv + l1b[idxs]
        ex = np.exp(logits - logits.max())
        probs = ex / ex.sum()
        ce = float(-(t_probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())
        tgt_top = int(np.argmax(t_probs))
        order = np.argsort(-logits)

        phase = "EG" if _is_eg(board) else "MG"
        st = stats[phase]
        st[0] += ce
        st[1] += int(order[0] == tgt_top)
        st[2] += int(tgt_top in order[:3])
        st[3] += 1
        if len(logits) > 1:
            st[4] += float(logits.std())
        st[5] += float(probs.max())

    mg, eg = stats["MG"], stats["EG"]
    print(
        f"{bin_path.name:28s} (hl={hl}) | "
        f"MG (n={mg[3]}): CE={mg[0]/mg[3]:.4f} T1={100*mg[1]/mg[3]:5.1f}% T3={100*mg[2]/mg[3]:5.1f}% std={mg[4]/mg[3]:.2f} maxP={mg[5]/mg[3]:.2f} | "
        f"EG (n={eg[3]}): CE={eg[0]/eg[3]:.4f} T1={100*eg[1]/eg[3]:5.1f}% T3={100*eg[2]/eg[3]:5.1f}% std={eg[4]/eg[3]:.2f} maxP={eg[5]/eg[3]:.2f}"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: eval_pol_v2_holdout.py <model.bin> [lc0_priors_4005.jsonl]")
    jp = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "data" / "lc0_priors_4005.jsonl"
    eval_bin(Path(sys.argv[1]), jp)
