#!/usr/bin/env python3
"""Train Alnitak's original NEON-compatible MG & EG neural policy networks.

Architecture (bit-exact match to `ExtPolicyHalf` in `src/mcts.rs`):
  - Input: 768 sparse STM-perspective, king-file-mirrored piece-square features
      flip = (0x38 if Black else 0) | (0x07 if (stm_king_sq & 7) <= 3 else 0)
      feat = is_opp * 384 + pt * 64 + (sq ^ flip)
  - Context layer: 768 -> 32
      MG activation: clamp(x, -1, 1)  (hardtanh)
      EG activation: 3-slope piecewise linear tanh (slopes 0.5, 1.0, 0.5, sat @ 1.5)
      Split: ctx_to = ctx[:, :16], ctx_from = ctx[:, 16:]
  - 11 factorized square subnets (each 64 x (768 + 1) -> 16, ReLU):
      0/1: Pawn (bad/good SEE), 2/3: Knight, 4/5: Bishop,
      6/7: Rook, 8/9: Queen, 10: King
  - Move logit:
      from_slot = (piece_subnet(pt, False), from_sq ^ flip)
      to_slot   = (piece_subnet(pt, good_see), adj_to)
      logit(m)  = dot(ctx_from, ReLU(acc[from_slot])) + dot(ctx_to, ReLU(acc[to_slot]))
  - Phase split:
      EG if count(N, B, R, Q of both colors) <= 6 else MG
  - Binary export (QA = 256, little-endian i16):
      mg-policy.bin & eg-policy.bin, exactly 17,373,248 bytes each.

Data formats supported (can mix multiple `--data` files):
  1. Soft-policy JSONL (e.g. `tools/data/lc0_prior_20k.jsonl`):
       {"fen": "...", "priors": {"e2e4": 0.35, ...}}
  2. Hard-move JSONL:
       {"fen": "...", "move": "e2e4"}  (or "bestmove" / "uci")
  3. TSV / EPD-move lines (e.g. extracted from `tools/data/binpacks/*.binpack`):
       <fen>\t<uci_move>

Apple M6 MPS fast path:
  Computes all 704 square-subnet accumulators per batch in ONE dense GEMM
  `[B, 768] @ [768, 11264]` (<1 ms on MPS), then gathers active `(from, to)`
  slots for legal moves only.

Usage examples:
  # Quick smoke test (1 epoch on 4k Lc0 positions, ~10s on M6 MPS):
  KMP_DUPLICATE_LIB_OK=TRUE python3 tools/train_alnitak_policy.py \\
      --data tools/data/lc0_priors_4005.jsonl \\
      --out /tmp/alnitak_pol_smoke --epochs 1 --batch-size 128

  # Full AC training (Stage 1 binpacks -> Stage 2 Lc0 distillation):
  KMP_DUPLICATE_LIB_OK=TRUE python3 tools/train_alnitak_policy.py \\
      --data /tmp/policy_binpack_10m.tsv --out tools/nets/alnitak_policy_s1 \\
      --epochs 8 --batch-size 512 --lr 3e-3 --dynamism-weight 0.35
  KMP_DUPLICATE_LIB_OK=TRUE python3 tools/train_alnitak_policy.py \\
      --data tools/data/lc0_prior_20k.jsonl tools/data/lc0_big.0.jsonl \\
             tools/data/lc0_big.1.jsonl tools/data/lc0_big.2.jsonl \\
             tools/data/lc0_big.3.jsonl \\
      --init-from tools/nets/alnitak_policy_s1 \\
      --out tools/nets/alnitak_policy_v1 --epochs 20 --batch-size 256 \\
      --lr 5e-4 --dynamism-weight 0.35
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ Constants (must match src/mcts.rs)

EXT_POL_IN = 768
EXT_POL_ATTN = 16
EXT_POL_CTX = 32
EXT_POL_QA = 256
NUM_SUBNETS = 11
NUM_SLOTS = NUM_SUBNETS * 64  # 704
EXT_POL_CTX_ELEMS = (EXT_POL_IN + 1) * EXT_POL_CTX  # 24,608
EXT_POL_SUBNET_ELEMS = 64 * (EXT_POL_IN + 1) * EXT_POL_ATTN  # 787,456
EXT_POL_TOTAL_ELEMS = EXT_POL_CTX_ELEMS + NUM_SUBNETS * EXT_POL_SUBNET_ELEMS  # 8,686,624
EXT_POL_TOTAL_BYTES = EXT_POL_TOTAL_ELEMS * 2  # 17,373,248

# Exact SEE values from src/position.rs:971
SEE_VAL = (100, 320, 330, 500, 900, 20000)


# ------------------------------------------------------------------ Bit-exact chess feature & SEE helpers

def _attackers_bb(board: chess.Board, sq: int, occ: int) -> int:
    """All white+black attackers of `sq` given modified occupancy bitboard `occ`."""
    bb_sq = chess.BB_SQUARES[sq]
    wp = board.pawns & board.occupied_co[chess.WHITE]
    bp = board.pawns & board.occupied_co[chess.BLACK]
    knights = board.knights
    kings = board.kings
    bq = board.bishops | board.queens
    rq = board.rooks | board.queens

    att = (
        (chess.BB_PAWN_ATTACKS[chess.BLACK][sq] & wp)
        | (chess.BB_PAWN_ATTACKS[chess.WHITE][sq] & bp)
        | (chess.BB_KNIGHT_ATTACKS[sq] & knights)
        | (chess.BB_KING_ATTACKS[sq] & kings)
    )
    if bq & occ:
        diag_att = chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occ]
        att |= diag_att & bq
    if rq & occ:
        rank_att = chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occ]
        file_att = chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occ]
        att |= (rank_att | file_att) & rq
    return att & occ


def see_ge(board: chess.Board, move: chess.Move, threshold: int = 0) -> bool:
    """Exact port of `Position::see_ge` in `src/position.rs`."""
    from_sq = move.from_square
    to_sq = move.to_square
    is_ep = board.is_en_passant(move)
    is_promo = move.promotion is not None

    if is_ep:
        victim_val = SEE_VAL[0]
    else:
        cap_pt = board.piece_type_at(to_sq)
        victim_val = 0 if cap_pt is None else SEE_VAL[cap_pt - 1]

    swap = victim_val - threshold
    if is_promo:
        swap += SEE_VAL[move.promotion - 1] - SEE_VAL[0]
    if swap < 0:
        return False

    from_pt = board.piece_type_at(from_sq)
    assert from_pt is not None
    next_victim = (move.promotion - 1) if is_promo else (from_pt - 1)
    swap = SEE_VAL[next_victim] - swap
    if swap <= 0:
        return True

    occ = (board.occupied ^ chess.BB_SQUARES[from_sq]) & ~chess.BB_SQUARES[to_sq]
    if is_ep:
        occ ^= chess.BB_SQUARES[to_sq ^ 8]

    bq = board.bishops | board.queens
    rq = board.rooks | board.queens
    attackers = _attackers_bb(board, to_sq, occ)

    stm = board.turn
    res = 1
    occ_co = board.occupied_co
    piece_bbs = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)

    while True:
        stm = not stm
        attackers &= occ
        stm_att = attackers & occ_co[stm]
        if not stm_att:
            break

        pt = -1
        sq_bb = 0
        for p_idx in range(5):
            cand = stm_att & piece_bbs[p_idx]
            if cand:
                pt = p_idx
                sq_bb = cand & -cand
                break
        if pt == -1:
            # Only king left
            if attackers & ~occ_co[stm]:
                return res != 0
            return (res ^ 1) != 0

        res ^= 1
        swap = SEE_VAL[pt] - swap
        if swap < res:
            break

        occ ^= sq_bb
        if pt in (0, 2, 4):
            if bq & occ:
                attackers |= chess.BB_DIAG_ATTACKS[to_sq][chess.BB_DIAG_MASKS[to_sq] & occ] & bq
        if pt in (3, 4):
            if rq & occ:
                attackers |= (
                    chess.BB_RANK_ATTACKS[to_sq][chess.BB_RANK_MASKS[to_sq] & occ]
                    | chess.BB_FILE_ATTACKS[to_sq][chess.BB_FILE_MASKS[to_sq] & occ]
                ) & rq

    return res != 0


def piece_subnet_idx(pt: int, good_see: bool) -> int:
    """pt in 0..5 (P,N,B,R,Q,K) -> subnet idx in 0..10."""
    if pt == 5:
        return 10
    return pt * 2 + (1 if good_see else 0)


def is_endgame_board(board: chess.Board) -> bool:
    """Matches `ExtPolicyPair::eval_moves`: EG when non-pawn non-king pieces <= 6."""
    majors = chess.popcount(board.knights | board.bishops | board.rooks | board.queens)
    return majors <= 6


def encode_position_and_moves(
    board: chess.Board,
) -> Tuple[List[int], List[chess.Move], List[int], List[int], bool]:
    """Encode board into 768 sparse features and per-legal-move (from_slot, to_slot) in 0..703."""
    stm = board.turn
    ksq = board.king(stm)
    assert ksq is not None
    flip = (0x38 if stm == chess.BLACK else 0) | (0x07 if (ksq & 7) <= 3 else 0)

    feats: List[int] = []
    occ = board.occupied
    while occ:
        lsb = occ & -occ
        sq = lsb.bit_length() - 1
        occ ^= lsb
        pc = board.piece_at(sq)
        assert pc is not None
        pt = pc.piece_type - 1
        is_opp = 1 if pc.color != stm else 0
        feats.append(is_opp * 384 + pt * 64 + (sq ^ flip))

    moves: List[chess.Move] = []
    from_slots: List[int] = []
    to_slots: List[int] = []

    for mv in board.legal_moves:
        from_sq = mv.from_square
        to_sq = mv.to_square
        pt = board.piece_type_at(from_sq)
        assert pt is not None
        pt0 = pt - 1

        flip_from = from_sq ^ flip
        flip_to = to_sq ^ flip

        if board.is_castling(mv):
            file_ = 1 if (flip_to & 7) < (flip_from & 7) else 0
            adj_to = (flip_to & ~7) | file_
        elif mv.promotion is not None:
            promo_pt = mv.promotion - 1
            if promo_pt == 1:  # KNIGHT
                adj_to = flip_to & 7
            elif promo_pt in (2, 3):  # BISHOP | ROOK
                adj_to = 8 | (flip_to & 7)
            else:  # QUEEN
                adj_to = flip_to
        else:
            adj_to = flip_to

        from_sub = piece_subnet_idx(pt0, False)
        good_see = False if pt0 == 5 else see_ge(board, mv, 0)
        to_sub = piece_subnet_idx(pt0, good_see)

        moves.append(mv)
        from_slots.append(from_sub * 64 + flip_from)
        to_slots.append(to_sub * 64 + adj_to)

    return feats, moves, from_slots, to_slots, is_endgame_board(board)


def compute_move_dynamism(board: chess.Board, mv: chess.Move) -> float:
    """How dynamic/tactical/sacrificial the target move is (used to weight training loss)."""
    score = 0.0
    is_cap = board.is_capture(mv)
    is_promo = mv.promotion is not None
    gives_chk = board.gives_check(mv)
    if gives_chk:
        score += 1.0
    if is_promo:
        score += 0.6
    if is_cap:
        score += 0.4
        if not see_ge(board, mv, 0):
            # Genuine sacrifice (top target move has SEE < 0)!
            score += 1.2
    else:
        # Quiet sacrifice (piece moves to square where SEE < 0) or king-ring attack
        pt = board.piece_type_at(mv.from_square)
        if pt is not None and pt != chess.KING and not see_ge(board, mv, 0):
            score += 1.0
        opp_king = board.king(not board.turn)
        if opp_king is not None:
            if chess.BB_KING_ATTACKS[opp_king] & chess.BB_SQUARES[mv.to_square]:
                score += 0.5
    return min(score, 2.5)


# ------------------------------------------------------------------ Dataset loading

class PolicySample:
    __slots__ = ("feats", "from_slots", "to_slots", "targets", "weight")

    def __init__(
        self,
        feats: np.ndarray,
        from_slots: np.ndarray,
        to_slots: np.ndarray,
        targets: np.ndarray,
        weight: float,
    ):
        self.feats = feats          # uint16 [nf]
        self.from_slots = from_slots  # uint16 [nm]
        self.to_slots = to_slots      # uint16 [nm]
        self.targets = targets        # float32 [nm], sums to 1.0
        self.weight = weight


def load_samples(
    paths: Sequence[str],
    max_samples: int = 0,
    dynamism_weight: float = 0.0,
    target_temp: float = 1.0,
) -> Tuple[List[PolicySample], List[PolicySample]]:
    """Parse JSONL / TSV files and split into (mg_samples, eg_samples)."""
    mg_samples: List[PolicySample] = []
    eg_samples: List[PolicySample] = []
    skipped = 0
    total = 0

    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if max_samples > 0 and total >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue

                fen = None
                priors_map: Optional[Dict[str, float]] = None
                hard_uci: Optional[str] = None

                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    fen = obj.get("fen")
                    if "priors" in obj and isinstance(obj["priors"], dict):
                        priors_map = obj["priors"]
                    else:
                        hard_uci = obj.get("move") or obj.get("bestmove") or obj.get("uci")
                else:
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        fen = parts[0].strip()
                        hard_uci = parts[1].strip()
                    else:
                        skipped += 1
                        continue

                if not fen or (priors_map is None and not hard_uci):
                    skipped += 1
                    continue

                try:
                    board = chess.Board(fen)
                except ValueError:
                    skipped += 1
                    continue

                feats, moves, from_slots, to_slots, is_eg = encode_position_and_moves(board)
                nm = len(moves)
                if nm < 2:
                    skipped += 1
                    continue

                uci_to_idx = {m.uci(): i for i, m in enumerate(moves)}
                targets = np.zeros(nm, dtype=np.float32)

                if priors_map is not None:
                    best_p = -1.0
                    best_idx = 0
                    for uci, prob in priors_map.items():
                        idx = uci_to_idx.get(uci)
                        if idx is not None and prob > 0.0:
                            targets[idx] = float(prob)
                            if prob > best_p:
                                best_p = float(prob)
                                best_idx = idx
                    s = float(targets.sum())
                    if s <= 1e-6:
                        skipped += 1
                        continue
                    targets /= s
                    if abs(target_temp - 1.0) > 1e-4:
                        logits_t = np.log(np.clip(targets, 1e-7, 1.0)) / target_temp
                        logits_t -= logits_t.max()
                        ex = np.exp(logits_t)
                        targets = (ex / ex.sum()).astype(np.float32)
                    top_mv = moves[best_idx]
                else:
                    assert hard_uci is not None
                    idx = uci_to_idx.get(hard_uci)
                    if idx is None:
                        skipped += 1
                        continue
                    targets[idx] = 1.0
                    top_mv = moves[idx]

                w = 1.0
                if dynamism_weight > 0.0:
                    w += dynamism_weight * compute_move_dynamism(board, top_mv)

                sample = PolicySample(
                    feats=np.asarray(feats, dtype=np.uint16),
                    from_slots=np.asarray(from_slots, dtype=np.uint16),
                    to_slots=np.asarray(to_slots, dtype=np.uint16),
                    targets=targets,
                    weight=w,
                )
                if is_eg:
                    eg_samples.append(sample)
                else:
                    mg_samples.append(sample)
                total += 1

    print(
        f"Loaded {len(mg_samples)} MG + {len(eg_samples)} EG samples "
        f"(total={total}, skipped={skipped})",
        flush=True,
    )
    return mg_samples, eg_samples


# ------------------------------------------------------------------ PyTorch Model (Bit-Exact to ExtPolicyHalf)

def eg_piecewise_tanh(x: torch.Tensor) -> torch.Tensor:
    """3-slope piecewise linear tanh matching `ExtPolicyHalf::eval_moves` (is_eg=true)."""
    ax = x.abs()
    y = torch.where(
        ax >= 1.5,
        torch.ones_like(ax),
        torch.where(
            ax > 1.0,
            0.5 * ax + 0.25,
            torch.where(ax > 0.5, ax - 0.25, 0.5 * ax),
        ),
    )
    return torch.copysign(y, x)


class AlnitakPolicyHalf(nn.Module):
    """Factorized 768 -> 32 ctx + 11 x (64 x 768 -> 16) neural policy network."""

    def __init__(self, is_eg: bool):
        super().__init__()
        self.is_eg = is_eg
        # Context layer: stored as [768, 32] and [32]
        self.ctx_w = nn.Parameter(torch.empty(EXT_POL_IN, EXT_POL_CTX))
        self.ctx_b = nn.Parameter(torch.zeros(EXT_POL_CTX))
        # Subnets: stored as [768, 704 * 16] so forward is ONE single dense GEMM!
        # Note: layout [768, 704, 16] -> transposed to [704, 768, 16] on binary export.
        self.sub_w = nn.Parameter(torch.empty(EXT_POL_IN, NUM_SLOTS * EXT_POL_ATTN))
        self.sub_b = nn.Parameter(torch.zeros(NUM_SLOTS, EXT_POL_ATTN))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.ctx_w, mean=0.0, std=0.08)
        nn.init.zeros_(self.ctx_b)
        nn.init.normal_(self.sub_w, mean=0.0, std=0.06)
        nn.init.zeros_(self.sub_b)

    def forward(
        self,
        feats_dense: torch.Tensor,   # [B, 768] float32
        pos_idx: torch.Tensor,       # [M] int64
        from_slot: torch.Tensor,     # [M] int64 in 0..703
        to_slot: torch.Tensor,       # [M] int64 in 0..703
    ) -> torch.Tensor:
        # 1. Context [B, 32]
        ctx = feats_dense @ self.ctx_w + self.ctx_b
        if self.is_eg:
            ctx = eg_piecewise_tanh(ctx)
        else:
            ctx = torch.clamp(ctx, -1.0, 1.0)
        ctx_to = ctx[:, :EXT_POL_ATTN]    # [B, 16]
        ctx_from = ctx[:, EXT_POL_ATTN:]  # [B, 16]

        # 2. All 704 square subnets in ONE GEMM: [B, 768] @ [768, 11264] -> [B, 704, 16]
        all_acc = (feats_dense @ self.sub_w).view(-1, NUM_SLOTS, EXT_POL_ATTN) + self.sub_b

        # 3. Gather active legal move slots -> [M, 16]
        from_acc = F.relu(all_acc[pos_idx, from_slot])
        to_acc = F.relu(all_acc[pos_idx, to_slot])

        # 4. Dot products -> [M]
        logits = (ctx_from[pos_idx] * from_acc).sum(dim=-1) + (ctx_to[pos_idx] * to_acc).sum(dim=-1)
        return logits

    def forward_padded(
        self,
        feats_dense: torch.Tensor,  # [B, 768] float32
        from_slots: torch.Tensor,   # [B, M_max] int64
        to_slots: torch.Tensor,     # [B, M_max] int64
        n_moves: torch.Tensor,      # [B] int64
    ) -> torch.Tensor:
        """Zero-Python-loop vectorized forward for memmap `.pshard` batches -> [B, M_max] logits."""
        B, M_max = from_slots.shape
        ctx = feats_dense @ self.ctx_w + self.ctx_b
        if self.is_eg:
            ctx = eg_piecewise_tanh(ctx)
        else:
            ctx = torch.clamp(ctx, -1.0, 1.0)
        ctx_to = ctx[:, :EXT_POL_ATTN].unsqueeze(1)    # [B, 1, 16]
        ctx_from = ctx[:, EXT_POL_ATTN:].unsqueeze(1)  # [B, 1, 16]

        all_acc = (feats_dense @ self.sub_w).view(B, NUM_SLOTS, EXT_POL_ATTN) + self.sub_b
        b_idx = torch.arange(B, device=feats_dense.device).unsqueeze(1)  # [B, 1]
        from_acc = F.relu(all_acc[b_idx, from_slots])  # [B, M_max, 16]
        to_acc = F.relu(all_acc[b_idx, to_slots])      # [B, M_max, 16]
        logits = (ctx_from * from_acc).sum(dim=-1) + (ctx_to * to_acc).sum(dim=-1)  # [B, M_max]

        col_idx = torch.arange(M_max, device=feats_dense.device).unsqueeze(0)  # [1, M_max]
        mask = col_idx >= n_moves.unsqueeze(1)
        return logits.masked_fill(mask, -1e9)

    @torch.no_grad()
    def clamp_quantizable_(self) -> None:
        """Keep weights safely within i16 range at QA=256 (max |w| <= 120.0)."""
        self.ctx_w.clamp_(-120.0, 120.0)
        self.ctx_b.clamp_(-120.0, 120.0)
        self.sub_w.clamp_(-120.0, 120.0)
        self.sub_b.clamp_(-120.0, 120.0)

    @torch.no_grad()
    def export_bin(self, path: Path) -> None:
        """Export exact 17,373,248-byte little-endian i16 binary matching `ExtPolicyHalf::load`."""
        def q(t: torch.Tensor) -> np.ndarray:
            arr = torch.round(t.detach().cpu().float() * EXT_POL_QA).clamp(-32767, 32767)
            return arr.to(torch.int16).numpy()

        out = np.empty(EXT_POL_TOTAL_ELEMS, dtype="<i2")
        off = 0

        # ctx weights [768, 32] then ctx bias [32]
        cw = q(self.ctx_w).reshape(-1)
        cb = q(self.ctx_b).reshape(-1)
        out[off : off + cw.size] = cw
        off += cw.size
        out[off : off + cb.size] = cb
        off += cb.size
        assert off == EXT_POL_CTX_ELEMS

        # sub_w is [768, 704 * 16] -> reshape [768, 11, 64, 16] -> permute [11, 64, 768, 16]
        sw_all = q(self.sub_w).reshape(EXT_POL_IN, NUM_SUBNETS, 64, EXT_POL_ATTN)
        sw_all = np.transpose(sw_all, (1, 2, 0, 3))  # [11, 64, 768, 16]
        sb_all = q(self.sub_b).reshape(NUM_SUBNETS, 64, EXT_POL_ATTN)

        for s in range(NUM_SUBNETS):
            w_s = sw_all[s].reshape(-1)
            b_s = sb_all[s].reshape(-1)
            out[off : off + w_s.size] = w_s
            off += w_s.size
            out[off : off + b_s.size] = b_s
            off += b_s.size

        assert off == EXT_POL_TOTAL_ELEMS
        raw = out.tobytes()
        assert len(raw) == EXT_POL_TOTAL_BYTES, f"bad byte size {len(raw)}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    @torch.no_grad()
    def load_bin(self, path: Path) -> None:
        """Load an existing 17,373,248-byte binary for Stage-2 fine-tuning or verification."""
        raw = path.read_bytes()
        if len(raw) != EXT_POL_TOTAL_BYTES:
            raise ValueError(f"{path}: got {len(raw)} bytes, expected {EXT_POL_TOTAL_BYTES}")
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / float(EXT_POL_QA)
        off = 0
        cw_n = EXT_POL_IN * EXT_POL_CTX
        self.ctx_w.copy_(torch.from_numpy(arr[off : off + cw_n].reshape(EXT_POL_IN, EXT_POL_CTX)))
        off += cw_n
        self.ctx_b.copy_(torch.from_numpy(arr[off : off + EXT_POL_CTX]))
        off += EXT_POL_CTX

        sw = np.empty((NUM_SUBNETS, 64, EXT_POL_IN, EXT_POL_ATTN), dtype=np.float32)
        sb = np.empty((NUM_SUBNETS, 64, EXT_POL_ATTN), dtype=np.float32)
        w_sz = 64 * EXT_POL_IN * EXT_POL_ATTN
        b_sz = 64 * EXT_POL_ATTN
        for s in range(NUM_SUBNETS):
            sw[s] = arr[off : off + w_sz].reshape(64, EXT_POL_IN, EXT_POL_ATTN)
            off += w_sz
            sb[s] = arr[off : off + b_sz].reshape(64, EXT_POL_ATTN)
            off += b_sz
        # permute [11, 64, 768, 16] -> [768, 11, 64, 16] -> [768, 704 * 16]
        sw_t = np.transpose(sw, (2, 0, 1, 3)).reshape(EXT_POL_IN, NUM_SLOTS * EXT_POL_ATTN)
        self.sub_w.copy_(torch.from_numpy(sw_t))
        self.sub_b.copy_(torch.from_numpy(sb.reshape(NUM_SLOTS, EXT_POL_ATTN)))


# ------------------------------------------------------------------ Batched loss & training loop

def collate_batch(
    samples: Sequence[PolicySample],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
    B = len(samples)
    feats_dense = np.zeros((B, EXT_POL_IN), dtype=np.float32)
    lens: List[int] = []
    total_m = 0
    for i, s in enumerate(samples):
        feats_dense[i, s.feats] = 1.0
        nm = len(s.from_slots)
        lens.append(nm)
        total_m += nm

    pos_idx = np.empty(total_m, dtype=np.int64)
    from_slot = np.empty(total_m, dtype=np.int64)
    to_slot = np.empty(total_m, dtype=np.int64)
    targets = np.empty(total_m, dtype=np.float32)
    weights = np.empty(B, dtype=np.float32)

    cur = 0
    for i, s in enumerate(samples):
        nm = lens[i]
        pos_idx[cur : cur + nm] = i
        from_slot[cur : cur + nm] = s.from_slots
        to_slot[cur : cur + nm] = s.to_slots
        targets[cur : cur + nm] = s.targets
        weights[i] = s.weight
        cur += nm

    return (
        torch.from_numpy(feats_dense).to(device),
        torch.from_numpy(pos_idx).to(device),
        torch.from_numpy(from_slot).to(device),
        torch.from_numpy(to_slot).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(weights).to(device),
        lens,
    )


def segmented_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    lens: List[int],
) -> Tuple[torch.Tensor, float, float]:
    """Exact cross-entropy over ragged legal-move lists + top-1 accuracy."""
    # Pad to [B, max_m] with -1e9 so softmax runs in ONE vectorized GPU op!
    B = len(lens)
    max_m = max(lens)
    device = logits.device

    padded_logits = logits.new_full((B, max_m), -1e9)
    padded_targets = targets.new_zeros((B, max_m))

    # Build scatter indices on CPU (tiny, ~8k ints)
    row_idx = []
    col_idx = []
    for i, nm in enumerate(lens):
        row_idx.extend([i] * nm)
        col_idx.extend(range(nm))
    r_t = torch.tensor(row_idx, dtype=torch.long, device=device)
    c_t = torch.tensor(col_idx, dtype=torch.long, device=device)

    padded_logits[r_t, c_t] = logits
    padded_targets[r_t, c_t] = targets

    log_probs = F.log_softmax(padded_logits, dim=-1)
    per_pos_ce = -(padded_targets * log_probs).sum(dim=-1)  # [B]
    loss = (per_pos_ce * weights).sum() / weights.sum().clamp_min(1e-6)

    with torch.no_grad():
        pred_top1 = padded_logits.argmax(dim=-1)
        true_top1 = padded_targets.argmax(dim=-1)
        top1_acc = (pred_top1 == true_top1).float().mean().item()
        raw_ce = per_pos_ce.mean().item()
    return loss, raw_ce, top1_acc


def train_half(
    name: str,
    is_eg: bool,
    samples: List[PolicySample],
    out_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    init_path: Optional[Path] = None,
) -> AlnitakPolicyHalf:
    model = AlnitakPolicyHalf(is_eg=is_eg).to(device)
    if init_path is not None and init_path.exists():
        model.load_bin(init_path)
        print(f"[{name}] Initialized weights from {init_path}", flush=True)

    if not samples:
        print(f"[{name}] WARNING: 0 samples for phase {name}; exporting freshly initialized net.", flush=True)
        model.export_bin(out_path)
        return model

    rng = random.Random(args.seed + (1 if is_eg else 0))
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_val = max(1, min(len(samples) // 10, 4096)) if len(samples) >= 20 else 0
    val_samples = [samples[i] for i in idx[:n_val]]
    train_samples = [samples[i] for i in idx[n_val:]] if n_val > 0 else list(samples)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_samples) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.05)

    print(
        f"[{name}] Training on {device} | train={len(train_samples)} val={len(val_samples)} "
        f"| epochs={args.epochs} bs={args.batch_size} lr={args.lr} dyn={args.dynamism_weight}",
        flush=True,
    )

    best_val = float("inf")
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_samples)
        tr_ce_sum = 0.0
        tr_acc_sum = 0.0
        tr_n = 0
        t_ep = time.time()

        for start in range(0, len(train_samples), args.batch_size):
            batch = train_samples[start : start + args.batch_size]
            feats_d, pos_idx, f_slot, t_slot, tgts, wts, lens = collate_batch(batch, device)

            opt.zero_grad(set_to_none=True)
            logits = model(feats_d, pos_idx, f_slot, t_slot)
            loss, raw_ce, acc = segmented_cross_entropy(logits, tgts, wts, lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            model.clamp_quantizable_()

            b = len(batch)
            tr_ce_sum += raw_ce * b
            tr_acc_sum += acc * b
            tr_n += b

        tr_ce = tr_ce_sum / max(1, tr_n)
        tr_acc = tr_acc_sum / max(1, tr_n)
        dt = time.time() - t_ep
        pos_s = tr_n / max(dt, 1e-3)

        val_msg = ""
        val_ce = tr_ce
        if val_samples:
            model.eval()
            v_ce_sum = 0.0
            v_acc_sum = 0.0
            v_n = 0
            with torch.no_grad():
                for start in range(0, len(val_samples), args.batch_size):
                    batch = val_samples[start : start + args.batch_size]
                    feats_d, pos_idx, f_slot, t_slot, tgts, wts, lens = collate_batch(batch, device)
                    logits = model(feats_d, pos_idx, f_slot, t_slot)
                    _, raw_ce, acc = segmented_cross_entropy(logits, tgts, wts, lens)
                    b = len(batch)
                    v_ce_sum += raw_ce * b
                    v_acc_sum += acc * b
                    v_n += b
            val_ce = v_ce_sum / max(1, v_n)
            val_acc = v_acc_sum / max(1, v_n)
            val_msg = f" | val_ce={val_ce:.4f} val_top1={val_acc*100:.1f}%"

        saved = ""
        if val_ce <= best_val:
            best_val = val_ce
            model.export_bin(out_path)
            saved = " [saved]"

        print(
            f"[{name}] ep {ep:2d}/{args.epochs} | tr_ce={tr_ce:.4f} tr_top1={tr_acc*100:.1f}%"
            f"{val_msg} | {pos_s:,.0f} pos/s ({dt:.1f}s){saved}",
            flush=True,
        )

    print(
        f"[{name}] Done in {time.time() - t_start:.1f}s -> {out_path} "
        f"({out_path.stat().st_size:,} bytes, best_val_ce={best_val:.4f})",
        flush=True,
    )
    return model


@torch.no_grad()
def eval_quantized_logits_python(bin_path: Path, is_eg: bool, fen: str) -> Dict[str, float]:
    """Exact integer-simulated evaluation matching Rust `ExtPolicyHalf::eval_moves`."""
    raw = bin_path.read_bytes()
    data = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    board = chess.Board(fen)
    feats, moves, from_slots, to_slots, _ = encode_position_and_moves(board)

    ctx_bias_off = EXT_POL_IN * EXT_POL_CTX
    ctx = data[ctx_bias_off : ctx_bias_off + EXT_POL_CTX].copy()
    for f in feats:
        ctx += data[f * EXT_POL_CTX : (f + 1) * EXT_POL_CTX]
    # Simulate i16 wrapping -> int32
    ctx = ((ctx + 32768) % 65536) - 32768

    if is_eg:
        t1 = EXT_POL_QA // 2
        t3 = EXT_POL_QA + t1
        off = EXT_POL_QA // 4
        out_ctx = np.empty_like(ctx)
        for i, v in enumerate(ctx):
            av = abs(int(v))
            if av >= t3:
                ay = EXT_POL_QA
            elif av > EXT_POL_QA:
                ay = av // 2 + off
            elif av > t1:
                ay = av - off
            else:
                ay = av // 2
            out_ctx[i] = ay if v >= 0 else -ay
        ctx = out_ctx
    else:
        ctx = np.clip(ctx, -EXT_POL_QA, EXT_POL_QA)

    ctx_to = ctx[:EXT_POL_ATTN]
    ctx_from = ctx[EXT_POL_ATTN:]
    inv_qaa = 1.0 / float(EXT_POL_QA * EXT_POL_QA)

    def eval_slot(slot_id: int, ctx_half: np.ndarray) -> float:
        sub_idx = slot_id // 64
        sq_idx = slot_id % 64
        sub_off = EXT_POL_CTX_ELEMS + sub_idx * EXT_POL_SUBNET_ELEMS
        w_base = sub_off + sq_idx * EXT_POL_IN * EXT_POL_ATTN
        b_base = sub_off + 64 * EXT_POL_IN * EXT_POL_ATTN + sq_idx * EXT_POL_ATTN
        acc = data[b_base : b_base + EXT_POL_ATTN].copy()
        for f in feats:
            acc += data[w_base + f * EXT_POL_ATTN : w_base + (f + 1) * EXT_POL_ATTN]
        acc = ((acc + 32768) % 65536) - 32768
        acc = np.maximum(acc, 0)
        return float(np.dot(ctx_half, acc)) * inv_qaa

    res: Dict[str, float] = {}
    for mv, fs, ts in zip(moves, from_slots, to_slots):
        res[mv.uci()] = eval_slot(fs, ctx_from) + eval_slot(ts, ctx_to)
    return res


def select_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


PSHARD_MAX_MOVES = 96
PSHARD_DTYPE = np.dtype(
    [
        ("feats", "<u2", (32,)),
        ("from_slots", "<u2", (PSHARD_MAX_MOVES,)),
        ("to_slots", "<u2", (PSHARD_MAX_MOVES,)),
        ("n_feats", "u1"),
        ("n_moves", "u1"),
        ("target_idx", "u1"),
        ("dyn_u8", "u1"),
        ("pad", "<u4"),
    ]
)
assert PSHARD_DTYPE.itemsize == 456


def train_half_pshards(
    name: str,
    is_eg: bool,
    pshard_path: Path,
    out_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    init_path: Optional[Path] = None,
) -> AlnitakPolicyHalf:
    """Stream memory-mapped 456-byte Rust `.pshard` files at full MPS speed (0s parse, low RAM)."""
    model = AlnitakPolicyHalf(is_eg=is_eg).to(device)
    if init_path is not None and init_path.exists():
        model.load_bin(init_path)
        print(f"[{name}] Initialized weights from {init_path}", flush=True)

    mm = np.memmap(pshard_path, dtype=PSHARD_DTYPE, mode="r")
    n_total = len(mm)
    val_n = min(16384, max(256, n_total // 20))
    val_arr = np.array(mm[-val_n:])
    train_view = mm[: n_total - val_n]
    n_train = len(train_view)
    if args.max_samples > 0:
        n_train = min(n_train, args.max_samples)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = max(1, math.ceil(n_train / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps_per_ep * args.epochs), eta_min=args.lr * 0.03
    )

    print(
        f"[{name}] Streaming .pshard on {device} | train={n_train:,} val={len(val_arr):,} "
        f"| epochs={args.epochs} bs={args.batch_size} lr={args.lr} dyn={args.dynamism_weight}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed + (1 if is_eg else 0))
    best_val = float("inf")
    t_start = time.time()

    def batch_to_tensors(arr: np.ndarray):
        B = len(arr)
        nm = arr["n_moves"]
        m_max = int(nm.max())
        # Build dense [B, 768] directly via vectorized scatter (768 = pad column dropped)
        fd = np.zeros((B, EXT_POL_IN + 1), dtype=np.float32)
        rows = np.arange(B)[:, None]
        fd[rows, arr["feats"]] = 1.0
        feats_d = torch.from_numpy(np.ascontiguousarray(fd[:, :EXT_POL_IN])).to(device)
        f_slots = torch.from_numpy(arr["from_slots"][:, :m_max].astype(np.int64)).to(device)
        t_slots = torch.from_numpy(arr["to_slots"][:, :m_max].astype(np.int64)).to(device)
        n_mov = torch.from_numpy(nm.astype(np.int64)).to(device)
        tgt = torch.from_numpy(arr["target_idx"].astype(np.int64)).to(device)
        wts = torch.from_numpy(
            (1.0 + args.dynamism_weight * (arr["dyn_u8"].astype(np.float32) * 0.01))
        ).to(device)
        return feats_d, f_slots, t_slots, n_mov, tgt, wts

    chunk_sz = 131_072
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        tr_ce_sum = tr_t1_sum = tr_t3_sum = 0.0
        tr_seen = 0

        chunk_starts = list(range(0, n_train, chunk_sz))
        rng.shuffle(chunk_starts)
        for c0 in chunk_starts:
            c1 = min(n_train, c0 + chunk_sz)
            chunk = np.array(train_view[c0:c1])
            chunk = chunk[rng.permutation(len(chunk))]
            for b0 in range(0, len(chunk), args.batch_size):
                sub = chunk[b0 : b0 + args.batch_size]
                feats_d, f_slots, t_slots, n_mov, tgt, wts = batch_to_tensors(sub)

                opt.zero_grad(set_to_none=True)
                logits = model.forward_padded(feats_d, f_slots, t_slots, n_mov)
                per_pos_ce = F.cross_entropy(logits, tgt, reduction="none")
                loss = (per_pos_ce * wts).sum() / wts.sum().clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                model.clamp_quantizable_()

                with torch.no_grad():
                    bs = len(sub)
                    tr_ce_sum += per_pos_ce.mean().item() * bs
                    tr_t1_sum += (logits.argmax(dim=-1) == tgt).float().mean().item() * bs
                    k3 = min(3, logits.shape[1])
                    top3 = logits.topk(k3, dim=-1).indices
                    tr_t3_sum += (top3 == tgt.unsqueeze(-1)).any(dim=-1).float().mean().item() * bs
                    tr_seen += bs

        model.eval()
        v_ce_sum = v_t1_sum = v_t3_sum = 0.0
        v_n = 0
        with torch.no_grad():
            for b0 in range(0, len(val_arr), args.batch_size):
                sub = val_arr[b0 : b0 + args.batch_size]
                feats_d, f_slots, t_slots, n_mov, tgt, _ = batch_to_tensors(sub)
                logits = model.forward_padded(feats_d, f_slots, t_slots, n_mov)
                ce = F.cross_entropy(logits, tgt).item()
                t1 = (logits.argmax(dim=-1) == tgt).float().mean().item()
                k3 = min(3, logits.shape[1])
                t3 = (logits.topk(k3, dim=-1).indices == tgt.unsqueeze(-1)).any(dim=-1).float().mean().item()
                bs = len(sub)
                v_ce_sum += ce * bs
                v_t1_sum += t1 * bs
                v_t3_sum += t3 * bs
                v_n += bs

        val_ce = v_ce_sum / max(1, v_n)
        val_t1 = v_t1_sum / max(1, v_n)
        val_t3 = v_t3_sum / max(1, v_n)
        dt = time.time() - t_ep
        pos_s = tr_seen / max(dt, 1e-3)
        saved = ""
        if val_ce <= best_val:
            best_val = val_ce
            model.export_bin(out_path)
            saved = " [saved]"

        print(
            f"[{name}] ep {ep:2d}/{args.epochs} | tr_ce={tr_ce_sum/max(1,tr_seen):.4f} "
            f"tr_top1={tr_t1_sum/max(1,tr_seen)*100:.1f}% tr_top3={tr_t3_sum/max(1,tr_seen)*100:.1f}% | "
            f"val_ce={val_ce:.4f} val_top1={val_t1*100:.1f}% val_top3={val_t3*100:.1f}% | "
            f"{pos_s:,.0f} pos/s ({dt:.1f}s){saved}",
            flush=True,
        )

    print(
        f"[{name}] Done in {time.time() - t_start:.1f}s -> {out_path} "
        f"({out_path.stat().st_size:,} bytes, best_val_ce={best_val:.4f})",
        flush=True,
    )
    return model


SOFT_PSHARD_DTYPE = np.dtype(
    [
        ("feats", "<u2", (32,)),
        ("from_slots", "<u2", (96,)),
        ("to_slots", "<u2", (96,)),
        ("probs_u16", "<u2", (96,)),
        ("n_feats", "u1"),
        ("n_moves", "u1"),
        ("flags", "u1"),
        ("pad", "u1"),
        ("root_q", "<f4"),
    ]
)
assert SOFT_PSHARD_DTYPE.itemsize == 648


def train_half_soft_pshards(
    name: str,
    is_eg: bool,
    pshard_path: Path,
    out_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    init_path: Optional[Path] = None,
) -> AlnitakPolicyHalf:
    """Stream memory-mapped 648-byte Lc0 V6 soft-policy `.pshard` files at full MPS speed."""
    model = AlnitakPolicyHalf(is_eg=is_eg).to(device)
    if init_path is not None and init_path.exists():
        model.load_bin(init_path)
        print(f"[{name}] Initialized weights from {init_path}", flush=True)

    mm = np.memmap(pshard_path, dtype=SOFT_PSHARD_DTYPE, mode="r")
    n_total = len(mm)
    val_n = min(16384, max(256, n_total // 20))
    val_arr = np.array(mm[-val_n:])
    train_view = mm[: n_total - val_n]
    n_train = len(train_view)
    if args.max_samples > 0:
        n_train = min(n_train, args.max_samples)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = max(1, math.ceil(n_train / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps_per_ep * args.epochs), eta_min=args.lr * 0.03
    )

    print(
        f"[{name}] Streaming SOFT Lc0 .pshard on {device} | train={n_train:,} val={len(val_arr):,} "
        f"| epochs={args.epochs} bs={args.batch_size} lr={args.lr} target_temp={args.target_temp}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed + (1 if is_eg else 0))
    best_val = float("inf")
    t_start = time.time()

    def batch_to_tensors(arr: np.ndarray):
        B = len(arr)
        nm = arr["n_moves"]
        m_max = int(nm.max())
        fd = np.zeros((B, EXT_POL_IN + 1), dtype=np.float32)
        rows = np.arange(B)[:, None]
        fd[rows, arr["feats"]] = 1.0
        feats_d = torch.from_numpy(np.ascontiguousarray(fd[:, :EXT_POL_IN])).to(device)
        f_slots = torch.from_numpy(arr["from_slots"][:, :m_max].astype(np.int64)).to(device)
        t_slots = torch.from_numpy(arr["to_slots"][:, :m_max].astype(np.int64)).to(device)
        n_mov = torch.from_numpy(nm.astype(np.int64)).to(device)
        probs = arr["probs_u16"][:, :m_max].astype(np.float32) / 65535.0
        if args.target_temp != 1.0 and args.target_temp > 0.0:
            inv_t = 1.0 / args.target_temp
            probs = np.power(np.maximum(probs, 0.0), inv_t)
        s = probs.sum(axis=1, keepdims=True)
        probs = probs / np.maximum(s, 1e-6)
        tgt_p = torch.from_numpy(probs).to(device)
        return feats_d, f_slots, t_slots, n_mov, tgt_p

    chunk_sz = 131_072
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        tr_ce_sum = tr_t1_sum = tr_t3_sum = 0.0
        tr_seen = 0

        chunk_starts = list(range(0, n_train, chunk_sz))
        rng.shuffle(chunk_starts)
        for c0 in chunk_starts:
            c1 = min(n_train, c0 + chunk_sz)
            chunk = np.array(train_view[c0:c1])
            chunk = chunk[rng.permutation(len(chunk))]
            for b0 in range(0, len(chunk), args.batch_size):
                sub = chunk[b0 : b0 + args.batch_size]
                feats_d, f_slots, t_slots, n_mov, tgt_p = batch_to_tensors(sub)

                opt.zero_grad(set_to_none=True)
                logits = model.forward_padded(feats_d, f_slots, t_slots, n_mov)
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(tgt_p * log_p).sum(dim=-1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                model.clamp_quantizable_()

                with torch.no_grad():
                    bs = len(sub)
                    tgt_top = tgt_p.argmax(dim=-1)
                    tr_ce_sum += loss.item() * bs
                    tr_t1_sum += (logits.argmax(dim=-1) == tgt_top).float().mean().item() * bs
                    k3 = min(3, logits.shape[1])
                    top3 = logits.topk(k3, dim=-1).indices
                    tr_t3_sum += (top3 == tgt_top.unsqueeze(-1)).any(dim=-1).float().mean().item() * bs
                    tr_seen += bs

        model.eval()
        v_ce_sum = v_t1_sum = v_t3_sum = v_std_sum = v_maxp_sum = 0.0
        v_n = 0
        with torch.no_grad():
            for b0 in range(0, len(val_arr), args.batch_size):
                sub = val_arr[b0 : b0 + args.batch_size]
                feats_d, f_slots, t_slots, n_mov, tgt_p = batch_to_tensors(sub)
                logits = model.forward_padded(feats_d, f_slots, t_slots, n_mov)
                log_p = F.log_softmax(logits, dim=-1)
                ce = -(tgt_p * log_p).sum(dim=-1).mean().item()
                tgt_top = tgt_p.argmax(dim=-1)
                t1 = (logits.argmax(dim=-1) == tgt_top).float().mean().item()
                k3 = min(3, logits.shape[1])
                t3 = (logits.topk(k3, dim=-1).indices == tgt_top.unsqueeze(-1)).any(dim=-1).float().mean().item()
                # Track logit sharpness over valid legal moves only
                mask = torch.arange(logits.shape[1], device=device).unsqueeze(0) < n_mov.unsqueeze(1)
                mf = mask.float()
                cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mu = (logits.masked_fill(~mask, 0.0).sum(dim=-1, keepdim=True)) / cnt
                var = (((logits - mu).masked_fill(~mask, 0.0) ** 2).sum(dim=-1)) / cnt.squeeze(-1)
                lstd = var.clamp_min(0.0).sqrt().mean().item()
                maxp = log_p.exp().max(dim=-1).values.mean().item()
                bs = len(sub)
                v_ce_sum += ce * bs
                v_t1_sum += t1 * bs
                v_t3_sum += t3 * bs
                v_std_sum += lstd * bs
                v_maxp_sum += maxp * bs
                v_n += bs

        val_ce = v_ce_sum / max(1, v_n)
        val_t1 = v_t1_sum / max(1, v_n)
        val_t3 = v_t3_sum / max(1, v_n)
        val_std = v_std_sum / max(1, v_n)
        val_maxp = v_maxp_sum / max(1, v_n)
        dt = time.time() - t_ep
        pos_s = tr_seen / max(dt, 1e-3)
        saved = ""
        if val_ce <= best_val:
            best_val = val_ce
            model.export_bin(out_path)
            saved = " [saved]"

        print(
            f"[{name}] ep {ep:2d}/{args.epochs} | tr_ce={tr_ce_sum/max(1,tr_seen):.4f} "
            f"tr_top1={tr_t1_sum/max(1,tr_seen)*100:.1f}% tr_top3={tr_t3_sum/max(1,tr_seen)*100:.1f}% | "
            f"val_ce={val_ce:.4f} val_top1={val_t1*100:.1f}% val_top3={val_t3*100:.1f}% "
            f"std={val_std:.2f} maxP={val_maxp:.2f} | {pos_s:,.0f} pos/s ({dt:.1f}s){saved}",
            flush=True,
        )

    print(
        f"[{name}] Done in {time.time() - t_start:.1f}s -> {out_path} "
        f"({out_path.stat().st_size:,} bytes, best_val_ce={best_val:.4f})",
        flush=True,
    )
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Alnitak MG & EG NEON neural policy nets")
    ap.add_argument("--data", nargs="*", default=[], help="JSONL (soft or hard) and/or TSV (fen\\tuci) files")
    ap.add_argument("--pshard-dir", default="", help="Dir containing Rust-extracted mg_policy.pshard & eg_policy.pshard")
    ap.add_argument("--soft-pshard-dir", default="", help="Dir containing Lc0 V6 mg_soft.pshard & eg_soft.pshard")
    ap.add_argument("--out", required=True, help="Output directory for mg-policy.bin & eg-policy.bin")
    ap.add_argument("--init-from", default="", help="Optional dir with existing {mg,eg}-policy.bin to fine-tune")
    ap.add_argument("--phase", choices=["both", "mg", "eg"], default="both")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument(
        "--dynamism-weight",
        type=float,
        default=0.25,
        help="Upweight sharp tactical/checking/sacrificial target positions (0.0 = neutral)",
    )
    ap.add_argument("--target-temp", type=float, default=1.0, help="Soft target temperature (<1 sharpens)")
    ap.add_argument("--max-samples", type=int, default=0, help="Cap total loaded positions per phase (0 = all)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    if not args.data and not args.pshard_dir and not args.soft_pshard_dir:
        ap.error("Provide --soft-pshard-dir, --pshard-dir, or --data")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = select_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_dir = Path(args.init_from) if args.init_from else None

    if args.soft_pshard_dir:
        sdir = Path(args.soft_pshard_dir)
        if args.phase in ("both", "mg"):
            train_half_soft_pshards(
                "MG",
                is_eg=False,
                pshard_path=sdir / "mg_soft.pshard",
                out_path=out_dir / "mg-policy.bin",
                args=args,
                device=device,
                init_path=(init_dir / "mg-policy.bin") if init_dir else None,
            )
        if args.phase in ("both", "eg"):
            train_half_soft_pshards(
                "EG",
                is_eg=True,
                pshard_path=sdir / "eg_soft.pshard",
                out_path=out_dir / "eg-policy.bin",
                args=args,
                device=device,
                init_path=(init_dir / "eg-policy.bin") if init_dir else None,
            )
        return

    if args.pshard_dir:
        pdir = Path(args.pshard_dir)
        if args.phase in ("both", "mg"):
            train_half_pshards(
                "MG",
                is_eg=False,
                pshard_path=pdir / "mg_policy.pshard",
                out_path=out_dir / "mg-policy.bin",
                args=args,
                device=device,
                init_path=(init_dir / "mg-policy.bin") if init_dir else None,
            )
        if args.phase in ("both", "eg"):
            train_half_pshards(
                "EG",
                is_eg=True,
                pshard_path=pdir / "eg_policy.pshard",
                out_path=out_dir / "eg-policy.bin",
                args=args,
                device=device,
                init_path=(init_dir / "eg-policy.bin") if init_dir else None,
            )
        return

    mg_samples, eg_samples = load_samples(
        args.data,
        max_samples=args.max_samples,
        dynamism_weight=args.dynamism_weight,
        target_temp=args.target_temp,
    )

    if args.phase in ("both", "mg"):
        train_half(
            "MG",
            is_eg=False,
            samples=mg_samples,
            out_path=out_dir / "mg-policy.bin",
            args=args,
            device=device,
            init_path=(init_dir / "mg-policy.bin") if init_dir else None,
        )

    if args.phase in ("both", "eg"):
        train_half(
            "EG",
            is_eg=True,
            samples=eg_samples,
            out_path=out_dir / "eg-policy.bin",
            args=args,
            device=device,
            init_path=(init_dir / "eg-policy.bin") if init_dir else None,
        )


if __name__ == "__main__":
    main()
