#!/usr/bin/env python3
"""Train Alnitak's MCTS-native WDL Value Network (`AlnitakValV1`) on Apple M6 MPS.

Architecture (bit-exact match to `src/mcts_value.rs`):
  `(768 * 10hm -> 512) x 2 -> Pairwise (512 i8) -> 8 buckets x (32 SCReLU -> 32 SCReLU -> 3 WDL)`
  Binary format (`ALNV0001` magic): exactly 8,034,432 bytes (~7.66 MB).

Why an MCTS-native value net closes the remaining gap to Alpha-Beta:
  1. Trained on UNFILTERED positions (captures, checks, promotions, mid-exchange tactics,
     and quiet positions extracted via `binpack2vshard --mcts-value`) so 0-ply MCTS leaves
     learn tactical truth directly without paying QSearch cost.
  2. Outputs calibrated 3-head WDL `[Loss, Draw, Win]` probabilities directly, removing
     arbitrary `cp -> sigmoid` scaling and enabling true draw-contempt dynamism.
  3. 512-wide pairwise FT (~7.66 MB) refreshes ~2x faster than `v6-1024` at MCTS leaves.

Usage examples:
  # 1. Extract unfiltered tactical+quiet shards from binpacks (~40s for 20M pos):
  tools/binpack2vshard/target/release/binpack2vshard --mcts-value \\
      tools/data/binpacks/jan2024.binpack /tmp/alnitak_val_shards 20000000 4000000 2

  # 2. Train AlnitakValV1 on Apple M6 MPS:
  .venv/bin/python tools/train_alnitak_value.py \\
      --shards /tmp/alnitak_val_shards/mcts_shard_*.vshard \\
      --out tools/nets/alnitak-value-v1.bin \\
      --epochs 12 --batch-size 4096 --lr 2e-3 --wdl-weight 0.30
"""
from __future__ import annotations

import argparse
import glob
import math
import struct
import time
from pathlib import Path
from typing import List, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ Constants (must match src/mcts_value.rs)

MAGIC = b"ALNV0001"
INPUT_BUCKETS = 10
INPUT_SIZE = 768 * INPUT_BUCKETS  # 7680
PAD_IDX = INPUT_SIZE              # 7680 (fixed zero row)
HL = 512
PAIR_HALF = HL // 2               # 256
L1_IN = HL                        # 512
L1_OUT = 32
L2_OUT = 32
L3_OUT = 3                        # [Loss, Draw, Win]
OUTPUT_BUCKETS = 8
QA = 255
QB = 64
L1_INV = 1.0 / (127.0 * float(QB))

HEADER_BYTES = 32
FT_BYTES = (INPUT_SIZE * HL + HL) * 2
HEAD_BUCKET_BYTES = (
    L1_OUT * L1_IN
    + L1_OUT * 4
    + L2_OUT * L1_OUT * 4
    + L2_OUT * 4
    + L3_OUT * L2_OUT * 4
    + L3_OUT * 4
)
TOTAL_BYTES = HEADER_BYTES + FT_BYTES + OUTPUT_BUCKETS * HEAD_BUCKET_BYTES  # 8,034,432

BUCKET_LAYOUT = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
]
FILE_MAP = [0, 1, 2, 3, 3, 2, 1, 0]
BUCKET_TABLE = [BUCKET_LAYOUT[(sq // 8) * 4 + FILE_MAP[sq % 8]] for sq in range(64)]

VSHARD_DTYPE = np.dtype(
    [
        ("stm_feats", "<u2", (32,)),
        ("ntm_feats", "<u2", (32,)),
        ("score", "<i2"),
        ("wdl", "u1"),
        ("bucket", "u1"),
        ("pad", "<u4"),
    ]
)
assert VSHARD_DTYPE.itemsize == 136


# ------------------------------------------------------------------ Feature encoding (for parity/inference)

def encode_fen(fen: str) -> Tuple[List[int], List[int], int]:
    """Encode FEN into (stm_feats, ntm_feats, output_bucket) matching `src/mcts_value.rs`."""
    board = chess.Board(fen)
    stm = 0 if board.turn == chess.WHITE else 1
    wksq = board.king(chess.WHITE)
    bksq = board.king(chess.BLACK)
    assert wksq is not None and bksq is not None

    n_pieces = chess.popcount(board.occupied)
    out_bkt = min(OUTPUT_BUCKETS - 1, max(0, n_pieces - 2) // 4)

    out_feats: List[List[int]] = [[], []]
    for idx_out, persp in enumerate((stm, stm ^ 1)):
        ksq = wksq if persp == 0 else bksq
        ok = ksq ^ (persp * 56)
        flip = 7 if (ok & 7) > 3 else 0
        bkt = BUCKET_TABLE[ok]
        p_xor = (persp * 56) ^ flip
        occ = board.occupied
        while occ:
            lsb = occ & -occ
            sq = lsb.bit_length() - 1
            occ ^= lsb
            pc = board.piece_at(sq)
            assert pc is not None
            c_idx = 0 if pc.color == chess.WHITE else 1
            pt = pc.piece_type - 1
            them = 1 if c_idx != persp else 0
            out_feats[idx_out].append(bkt * 768 + them * 384 + pt * 64 + (sq ^ p_xor))
    return out_feats[0], out_feats[1], out_bkt


# ------------------------------------------------------------------ PyTorch Model

class AlnitakValV1(nn.Module):
    """`(768*10hm -> 512)x2 -> Pairwise(512) -> 8 x (32 SCReLU -> 32 SCReLU -> 3 WDL)`."""

    def __init__(self):
        super().__init__()
        # Row 7680 is fixed zero for PAD_IDX
        self.ft = nn.Embedding(INPUT_SIZE + 1, HL, padding_idx=PAD_IDX)
        self.ft_b = nn.Parameter(torch.zeros(HL))

        self.l1_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L1_OUT, L1_IN))
        self.l1_b = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L1_OUT))
        self.l2_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L2_OUT, L1_OUT))
        self.l2_b = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L2_OUT))
        self.l3_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, L3_OUT, L2_OUT))
        self.l3_b = nn.Parameter(torch.zeros(OUTPUT_BUCKETS, L3_OUT))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Positive bias init keeps Pairwise + dual-SCReLU layers 100% alive with strong gradients!
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.06)
        with torch.no_grad():
            self.ft.weight[PAD_IDX].zero_()
        nn.init.constant_(self.ft_b, 0.35)
        nn.init.normal_(self.l1_w, mean=0.0, std=0.14)
        nn.init.constant_(self.l1_b, 0.15)
        nn.init.normal_(self.l2_w, mean=0.0, std=0.25)
        nn.init.constant_(self.l2_b, 0.15)
        nn.init.normal_(self.l3_w, mean=0.0, std=0.25)
        nn.init.zeros_(self.l3_b)

    def forward(
        self,
        stm_idx: torch.Tensor,   # [B, 32] int64
        ntm_idx: torch.Tensor,   # [B, 32] int64
        buckets: torch.Tensor,   # [B] int64 in 0..7
    ) -> torch.Tensor:
        # Sparse feature sum via native MPS embedding gather + sum
        acc_stm = torch.clamp(self.ft(stm_idx).sum(dim=1) + self.ft_b, 0.0, 1.0)
        acc_ntm = torch.clamp(self.ft(ntm_idx).sum(dim=1) + self.ft_b, 0.0, 1.0)

        # Pairwise multiplication: [B, 256] + [B, 256] -> [B, 512]
        p_stm = acc_stm[:, :PAIR_HALF] * acc_stm[:, PAIR_HALF:]
        p_ntm = acc_ntm[:, :PAIR_HALF] * acc_ntm[:, PAIR_HALF:]
        x = torch.cat([p_stm, p_ntm], dim=1)  # [B, 512]

        # Vectorized per-bucket deep WDL head
        w1 = self.l1_w[buckets]  # [B, 32, 512]
        b1 = self.l1_b[buckets]  # [B, 32]
        h1 = torch.clamp(torch.bmm(w1, x.unsqueeze(-1)).squeeze(-1) + b1, 0.0, 1.0).square()

        w2 = self.l2_w[buckets]  # [B, 32, 32]
        b2 = self.l2_b[buckets]  # [B, 32]
        h2 = torch.clamp(torch.bmm(w2, h1.unsqueeze(-1)).squeeze(-1) + b2, 0.0, 1.0).square()

        w3 = self.l3_w[buckets]  # [B, 3, 32]
        b3 = self.l3_b[buckets]  # [B, 3]
        logits = torch.bmm(w3, h2.unsqueeze(-1)).squeeze(-1) + b3  # [B, 3]
        return logits

    @torch.no_grad()
    def clamp_quantizable_(self) -> None:
        self.ft.weight[PAD_IDX].zero_()
        self.ft.weight.clamp_(-120.0, 120.0)
        self.ft_b.clamp_(-120.0, 120.0)
        # L1 i8 range at QB=64: [-127/64, +127/64] = [-1.984, +1.984]
        max_l1 = 127.0 / float(QB)
        self.l1_w.clamp_(-max_l1, max_l1)

    @torch.no_grad()
    def export_bin(self, path: Path) -> None:
        """Export exact 8,034,432-byte `ALNV0001` binary matching `src/mcts_value.rs`."""
        buf = bytearray()
        buf += MAGIC
        buf += struct.pack("<6I", HL, L1_OUT, L2_OUT, OUTPUT_BUCKETS, QA, QB)
        assert len(buf) == HEADER_BYTES

        ft_w_q = (
            torch.round(self.ft.weight[:INPUT_SIZE].detach().cpu().float() * QA)
            .clamp(-32767, 32767)
            .to(torch.int16)
            .numpy()
            .astype("<i2")
        )
        ft_b_q = (
            torch.round(self.ft_b.detach().cpu().float() * QA)
            .clamp(-32767, 32767)
            .to(torch.int16)
            .numpy()
            .astype("<i2")
        )
        buf += ft_w_q.tobytes()
        buf += ft_b_q.tobytes()
        assert len(buf) == HEADER_BYTES + FT_BYTES

        l1_w_cpu = self.l1_w.detach().cpu().float()
        l1_b_cpu = self.l1_b.detach().cpu().float()
        l2_w_cpu = self.l2_w.detach().cpu().float()
        l2_b_cpu = self.l2_b.detach().cpu().float()
        l3_w_cpu = self.l3_w.detach().cpu().float()
        l3_b_cpu = self.l3_b.detach().cpu().float()

        for b in range(OUTPUT_BUCKETS):
            l1_q = (
                torch.round(l1_w_cpu[b] * QB)
                .clamp(-127, 127)
                .to(torch.int8)
                .numpy()
            )
            buf += l1_q.tobytes()
            buf += l1_b_cpu[b].numpy().astype("<f4").tobytes()
            buf += l2_w_cpu[b].numpy().astype("<f4").tobytes()
            buf += l2_b_cpu[b].numpy().astype("<f4").tobytes()
            buf += l3_w_cpu[b].numpy().astype("<f4").tobytes()
            buf += l3_b_cpu[b].numpy().astype("<f4").tobytes()

        assert len(buf) == TOTAL_BYTES, f"bad byte size {len(buf)} != {TOTAL_BYTES}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))

    @torch.no_grad()
    def load_bin(self, path: Path) -> None:
        """Load an existing 8,034,432-byte `ALNV0001` binary to resume or fine-tune."""
        raw = path.read_bytes()
        if len(raw) != TOTAL_BYTES or raw[:8] != MAGIC:
            raise ValueError(f"{path}: invalid ALNV0001 binary ({len(raw)} bytes)")
        off = HEADER_BYTES
        ft_w = np.frombuffer(raw, dtype="<i2", count=INPUT_SIZE * HL, offset=off).reshape(INPUT_SIZE, HL).astype(np.float32) / float(QA)
        off += INPUT_SIZE * HL * 2
        ft_b = np.frombuffer(raw, dtype="<i2", count=HL, offset=off).astype(np.float32) / float(QA)
        off += HL * 2
        self.ft.weight[:INPUT_SIZE].copy_(torch.from_numpy(ft_w))
        self.ft.weight[PAD_IDX].zero_()
        self.ft_b.copy_(torch.from_numpy(ft_b))
        for b in range(OUTPUT_BUCKETS):
            l1_w = np.frombuffer(raw, dtype=np.int8, count=L1_OUT * L1_IN, offset=off).reshape(L1_OUT, L1_IN).astype(np.float32) / float(QB)
            off += L1_OUT * L1_IN
            l1_b = np.frombuffer(raw, dtype="<f4", count=L1_OUT, offset=off).copy()
            off += L1_OUT * 4
            l2_w = np.frombuffer(raw, dtype="<f4", count=L2_OUT * L1_OUT, offset=off).reshape(L2_OUT, L1_OUT).copy()
            off += L2_OUT * L1_OUT * 4
            l2_b = np.frombuffer(raw, dtype="<f4", count=L2_OUT, offset=off).copy()
            off += L2_OUT * 4
            l3_w = np.frombuffer(raw, dtype="<f4", count=L3_OUT * L2_OUT, offset=off).reshape(L3_OUT, L2_OUT).copy()
            off += L3_OUT * L2_OUT * 4
            l3_b = np.frombuffer(raw, dtype="<f4", count=L3_OUT, offset=off).copy()
            off += L3_OUT * 4
            self.l1_w[b].copy_(torch.from_numpy(l1_w))
            self.l1_b[b].copy_(torch.from_numpy(l1_b))
            self.l2_w[b].copy_(torch.from_numpy(l2_w))
            self.l2_b[b].copy_(torch.from_numpy(l2_b))
            self.l3_w[b].copy_(torch.from_numpy(l3_w))
            self.l3_b[b].copy_(torch.from_numpy(l3_b))


# ------------------------------------------------------------------ Soft WDL target & Loss

def build_wdl_targets(
    scores: torch.Tensor,     # [B] float32 cp (STM POV)
    game_wdl: torch.Tensor,   # [B] int64 (0=L, 1=D, 2=W)
    wdl_weight: float,
    draw_offset: float = 220.0,
    wdl_scale: float = 140.0,
) -> torch.Tensor:
    """Calibrated Stockfish-style WDL probability vector [P(L), P(D), P(W)] blended with game WDL."""
    pw = torch.sigmoid((scores - draw_offset) / wdl_scale)
    pl = torch.sigmoid((-scores - draw_offset) / wdl_scale)
    pd = torch.clamp(1.0 - pw - pl, min=0.0, max=1.0)
    sf_wdl = torch.stack([pl, pd, pw], dim=-1)
    sf_wdl = sf_wdl / sf_wdl.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    one_hot = F.one_hot(game_wdl.clamp(0, 2), num_classes=3).float()
    return (1.0 - wdl_weight) * sf_wdl + wdl_weight * one_hot


# ------------------------------------------------------------------ Exact Quantized Python Evaluator (Parity)

def eval_quantized_python(bin_path: Path, fen: str) -> Tuple[np.ndarray, np.ndarray]:
    """Exact bit-for-bit quantized simulation of `MctsValueNet::evaluate_logits/wdl` in Rust."""
    raw = bin_path.read_bytes()
    assert len(raw) == TOTAL_BYTES and raw[:8] == MAGIC
    off = HEADER_BYTES
    ft_w = np.frombuffer(raw, dtype="<i2", count=INPUT_SIZE * HL, offset=off).reshape(INPUT_SIZE, HL).astype(np.int32)
    off += INPUT_SIZE * HL * 2
    ft_b = np.frombuffer(raw, dtype="<i2", count=HL, offset=off).astype(np.int32)
    off += HL * 2

    stm_f, ntm_f, bkt = encode_fen(fen)
    head_off = off + bkt * HEAD_BUCKET_BYTES
    l1_w = np.frombuffer(raw, dtype=np.int8, count=L1_OUT * L1_IN, offset=head_off).reshape(L1_OUT, L1_IN).astype(np.int32)
    head_off += L1_OUT * L1_IN
    l1_b = np.frombuffer(raw, dtype="<f4", count=L1_OUT, offset=head_off)
    head_off += L1_OUT * 4
    l2_w = np.frombuffer(raw, dtype="<f4", count=L2_OUT * L1_OUT, offset=head_off).reshape(L2_OUT, L1_OUT)
    head_off += L2_OUT * L1_OUT * 4
    l2_b = np.frombuffer(raw, dtype="<f4", count=L2_OUT, offset=head_off)
    head_off += L2_OUT * 4
    l3_w = np.frombuffer(raw, dtype="<f4", count=L3_OUT * L2_OUT, offset=head_off).reshape(L3_OUT, L2_OUT)
    head_off += L3_OUT * L2_OUT * 4
    l3_b = np.frombuffer(raw, dtype="<f4", count=L3_OUT, offset=head_off)

    def acc_pair(feats: List[int]) -> np.ndarray:
        acc = ft_b.copy()
        for f in feats:
            acc += ft_w[f]
        acc = ((acc + 32768) % 65536) - 32768
        acc = np.clip(acc, 0, QA)
        return ((acc[:PAIR_HALF] * acc[PAIR_HALF:]) >> 9).astype(np.int32)

    x = np.concatenate([acc_pair(stm_f), acc_pair(ntm_f)])  # [512]
    h1 = np.clip((l1_w @ x).astype(np.float32) * np.float32(L1_INV) + l1_b, 0.0, 1.0) ** 2
    h2 = np.clip(l2_w @ h1 + l2_b, 0.0, 1.0) ** 2
    logits = (l3_w @ h2 + l3_b).astype(np.float32)
    ex = np.exp(logits - logits.max())
    wdl = ex / ex.sum()  # [L, D, W]
    return logits, wdl


# ------------------------------------------------------------------ Training Loop

def select_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Alnitak MCTS-native WDL Value Network (AlnitakValV1)")
    ap.add_argument("--shards", nargs="+", required=True, help="One or more .vshard paths or globs")
    ap.add_argument("--out", required=True, help="Output path for alnitak-value.bin")
    ap.add_argument("--init-from", default="", help="Optional existing alnitak-value.bin to resume/fine-tune")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--wdl-weight", type=float, default=0.30, help="Blend weight for game outcome vs search WDL")
    ap.add_argument("--max-pos", type=int, default=0, help="Cap total positions per epoch (0 = all)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)

    shard_paths: List[str] = []
    for pat in args.shards:
        matched = sorted(glob.glob(pat))
        shard_paths.extend(matched if matched else [pat])
    mmaps = [np.memmap(p, dtype=VSHARD_DTYPE, mode="r") for p in shard_paths]
    total_avail = sum(len(m) for m in mmaps)
    print(f"Opened {len(mmaps)} shard(s): {total_avail:,} total unfiltered positions", flush=True)

    # Hold out last min(32768, 5%) positions of the last shard for validation
    val_n = min(32768, max(256, len(mmaps[-1]) // 20))
    val_arr = np.array(mmaps[-1][-val_n:])
    train_views = []
    for idx, mm in enumerate(mmaps):
        end = len(mm) - val_n if idx == len(mmaps) - 1 else len(mm)
        if end > 0:
            train_views.append(mm[:end])

    total_train = sum(len(v) for v in train_views)
    if args.max_pos > 0:
        total_train = min(total_train, args.max_pos)

    model = AlnitakValV1().to(device)
    if args.init_from:
        model.load_bin(Path(args.init_from))
        print(f"Initialized weights from {args.init_from}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = max(1, math.ceil(total_train / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps_per_ep * args.epochs), eta_min=args.lr * 0.03
    )

    out_path = Path(args.out)
    best_val = float("inf")
    rng = np.random.default_rng(args.seed)

    print(
        f"Training AlnitakValV1 on {device} | train={total_train:,} val={len(val_arr):,} "
        f"| epochs={args.epochs} bs={args.batch_size} lr={args.lr} wdl_w={args.wdl_weight}",
        flush=True,
    )

    def eval_batch_np(arr: np.ndarray):
        stm = torch.from_numpy(arr["stm_feats"].astype(np.int64)).to(device)
        ntm = torch.from_numpy(arr["ntm_feats"].astype(np.int64)).to(device)
        bkt = torch.from_numpy(arr["bucket"].astype(np.int64)).to(device)
        sc = torch.from_numpy(arr["score"].astype(np.float32)).to(device)
        wdl = torch.from_numpy(arr["wdl"].astype(np.int64)).to(device)
        return stm, ntm, bkt, sc, wdl

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        tr_loss_sum = 0.0
        tr_seen = 0

        # Stream chunk-by-chunk (256k pos per chunk) with in-chunk shuffling -> low RAM + high throughput!
        chunk_sz = 262_144
        shard_order = rng.permutation(len(train_views))
        for si in shard_order:
            view = train_views[si]
            n_v = len(view)
            for c0 in range(0, n_v, chunk_sz):
                if args.max_pos > 0 and tr_seen >= args.max_pos:
                    break
                c1 = min(n_v, c0 + chunk_sz)
                chunk = np.array(view[c0:c1])
                perm = rng.permutation(len(chunk))
                chunk = chunk[perm]
                if args.max_pos > 0 and tr_seen + len(chunk) > args.max_pos:
                    chunk = chunk[: args.max_pos - tr_seen]

                for b0 in range(0, len(chunk), args.batch_size):
                    sub = chunk[b0 : b0 + args.batch_size]
                    stm, ntm, bkt, sc, wdl = eval_batch_np(sub)
                    tgts = build_wdl_targets(sc, wdl, args.wdl_weight)

                    opt.zero_grad(set_to_none=True)
                    logits = model(stm, ntm, bkt)
                    log_p = F.log_softmax(logits, dim=-1)
                    loss = -(tgts * log_p).sum(dim=-1).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    model.clamp_quantizable_()

                    bs = len(sub)
                    tr_loss_sum += loss.item() * bs
                    tr_seen += bs

        # Validation
        model.eval()
        v_ce_sum = 0.0
        v_mse_sum = 0.0
        v_n = 0
        with torch.no_grad():
            for b0 in range(0, len(val_arr), args.batch_size):
                sub = val_arr[b0 : b0 + args.batch_size]
                stm, ntm, bkt, sc, wdl = eval_batch_np(sub)
                tgts = build_wdl_targets(sc, wdl, args.wdl_weight)
                logits = model(stm, ntm, bkt)
                log_p = F.log_softmax(logits, dim=-1)
                ce = -(tgts * log_p).sum(dim=-1).mean().item()
                probs = log_p.exp()
                pred_q = probs[:, 2] + 0.5 * probs[:, 1]
                true_q = tgts[:, 2] + 0.5 * tgts[:, 1]
                mse = F.mse_loss(pred_q, true_q).item()
                bs = len(sub)
                v_ce_sum += ce * bs
                v_mse_sum += mse * bs
                v_n += bs

        val_ce = v_ce_sum / max(1, v_n)
        val_mse = v_mse_sum / max(1, v_n)
        dt = time.time() - t_ep
        pos_s = tr_seen / max(dt, 1e-3)
        saved = ""
        if val_ce <= best_val:
            best_val = val_ce
            model.export_bin(out_path)
            saved = " [saved]"

        print(
            f"ep {ep:2d}/{args.epochs} | tr_ce={tr_loss_sum/max(1,tr_seen):.4f} "
            f"| val_ce={val_ce:.4f} val_q_mse={val_mse:.5f} | {pos_s:,.0f} pos/s ({dt:.1f}s){saved}",
            flush=True,
        )

    print(f"Done -> {out_path} ({out_path.stat().st_size:,} bytes, best_val_ce={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
