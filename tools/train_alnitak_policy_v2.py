#!/usr/bin/env python3
"""Train Alnitak `Pairwise -> SelectAffine` direct per-move policy network (`AlnitakPolV2`).

Format (`ALNP0002`, exact match to `src/mcts_policy_v2.rs`):
  - Input: 768 sparse STM-perspective piece-square features (vertical flip only for Black).
  - Layer 0: `768 -> HL` (`i16` @ QA=255), Pairwise CReLU -> `HL // 2` (`i8` in `[0..127]`).
  - Layer 1 (`SelectAffine`): `1858` canonical Lc0 move heads, each `HL // 2` `i8` (@ QB=64) + `f32` bias.
"""
from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"ALNP0002"
INPUT_SIZE = 768
PAD_IDX = 768
NUM_MOVES = 1858
QA = 255
QB = 64

V2_DTYPE = np.dtype(
    [
        ("feats", "<u2", (32,)),
        ("move_idx", "<u2", (64,)),
        ("probs_u16", "<u2", (64,)),
        ("n_feats", "u1"),
        ("n_moves", "u1"),
        ("pad", "<u2"),
        ("root_q", "<f4"),
    ]
)
assert V2_DTYPE.itemsize == 328


class AlnitakPolV2(nn.Module):
    def __init__(self, hl: int = 1024):
        super().__init__()
        self.hl = hl
        self.pair_len = hl // 2
        self.l0_w = nn.Parameter(torch.empty(INPUT_SIZE, hl))
        self.l0_b = nn.Parameter(torch.empty(hl))
        self.l1_w = nn.Parameter(torch.empty(NUM_MOVES, self.pair_len))
        self.l1_b = nn.Parameter(torch.zeros(NUM_MOVES))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Positive bias init keeps Pairwise CReLU neurons 100% alive from step 0!
        nn.init.normal_(self.l0_w, mean=0.0, std=0.08)
        nn.init.normal_(self.l0_b, mean=0.25, std=0.05)
        nn.init.normal_(self.l1_w, mean=0.0, std=0.06)
        nn.init.zeros_(self.l1_b)

    def forward_full(self, feats_dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        acc = torch.clamp(feats_dense @ self.l0_w + self.l0_b, 0.0, 1.0)
        pw = acc[:, : self.pair_len] * acc[:, self.pair_len :]
        logits = pw @ self.l1_w.t() + self.l1_b  # [B, 1858]
        return logits, acc, pw

    def forward_legal(
        self,
        feats_dense: torch.Tensor,
        move_idx: torch.Tensor,  # [B, M]
        n_moves: torch.Tensor,   # [B]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_all, acc, pw = self.forward_full(feats_dense)
        logits = torch.gather(logits_all, 1, move_idx)
        mask = torch.arange(move_idx.shape[1], device=move_idx.device).unsqueeze(0) < n_moves.unsqueeze(1)
        logits = logits.masked_fill(~mask, -1e9)
        return logits, acc, pw

    @torch.no_grad()
    def clamp_quantizable_(self) -> None:
        self.l0_w.clamp_(-1.9, 1.9)
        self.l0_b.clamp_(-1.9, 1.9)
        self.l1_w.clamp_(-127.0 / QB, 127.0 / QB)

    @torch.no_grad()
    def export_bin(self, path: Path) -> None:
        buf = bytearray()
        buf += MAGIC
        buf += struct.pack("<6I", self.hl, NUM_MOVES, QA, QB, 0, 0)
        buf += (
            torch.round(self.l0_w.detach().cpu().float() * QA)
            .clamp(-32767, 32767)
            .to(torch.int16)
            .numpy()
            .astype("<i2")
            .tobytes()
        )
        buf += (
            torch.round(self.l0_b.detach().cpu().float() * QA)
            .clamp(-32767, 32767)
            .to(torch.int16)
            .numpy()
            .astype("<i2")
            .tobytes()
        )
        buf += (
            torch.round(self.l1_w.detach().cpu().float() * QB)
            .clamp(-127, 127)
            .to(torch.int8)
            .numpy()
            .tobytes()
        )
        buf += self.l1_b.detach().cpu().float().numpy().astype("<f4").tobytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AlnitakPolV2 (Pairwise -> SelectAffine)")
    ap.add_argument("--shard", required=True, help="Path to .v2shard file")
    ap.add_argument("--out", required=True, help="Output .bin path (ALNP0002)")
    ap.add_argument("--hl", type=int, default=1024, help="Hidden layer size before pairwise (multiple of 32)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    )

    mm = np.memmap(args.shard, dtype=V2_DTYPE, mode="r")
    n_total = len(mm)
    val_n = min(32768, max(512, n_total // 20))
    val_arr = np.array(mm[-val_n:])
    train_view = mm[: n_total - val_n]
    n_train = len(train_view)

    model = AlnitakPolV2(hl=args.hl).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = max(1, math.ceil(n_train / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps_per_ep * args.epochs), eta_min=args.lr * 0.03
    )

    print(
        f"Training AlnitakPolV2 (hl={args.hl} -> pair={args.hl//2} -> {NUM_MOVES}) on {device} "
        f"| train={n_train:,} val={len(val_arr):,} | epochs={args.epochs} bs={args.batch_size} lr={args.lr}",
        flush=True,
    )

    def batch_to_tensors(arr: np.ndarray):
        B = len(arr)
        nm = arr["n_moves"]
        m_max = int(nm.max())
        fd = np.zeros((B, INPUT_SIZE + 1), dtype=np.float32)
        rows = np.arange(B)[:, None]
        fd[rows, arr["feats"]] = 1.0
        feats_d = torch.from_numpy(np.ascontiguousarray(fd[:, :INPUT_SIZE])).to(device)
        m_idx = torch.from_numpy(arr["move_idx"][:, :m_max].astype(np.int64)).to(device)
        n_mov = torch.from_numpy(nm.astype(np.int64)).to(device)
        probs = arr["probs_u16"][:, :m_max].astype(np.float32) / 65535.0
        s = probs.sum(axis=1, keepdims=True)
        probs = probs / np.maximum(s, 1e-6)
        tgt_p = torch.from_numpy(probs).to(device)
        return feats_d, m_idx, n_mov, tgt_p

    out_path = Path(args.out)
    best_ce = float("inf")
    rng = np.random.default_rng(args.seed)
    chunk_sz = 262_144

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        tr_ce = tr_t1 = tr_t3 = 0.0
        tr_seen = 0
        chunk_starts = list(range(0, n_train, chunk_sz))
        rng.shuffle(chunk_starts)
        for c0 in chunk_starts:
            c1 = min(n_train, c0 + chunk_sz)
            chunk = np.array(train_view[c0:c1])
            chunk = chunk[rng.permutation(len(chunk))]
            for b0 in range(0, len(chunk), args.batch_size):
                sub = chunk[b0 : b0 + args.batch_size]
                feats_d, m_idx, n_mov, tgt_p = batch_to_tensors(sub)
                opt.zero_grad(set_to_none=True)
                logits, _, _ = model.forward_legal(feats_d, m_idx, n_mov)
                log_p = F.log_softmax(logits, dim=-1)
                loss = -(tgt_p * log_p).sum(dim=-1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                model.clamp_quantizable_()

                with torch.no_grad():
                    bs = len(sub)
                    top = tgt_p.argmax(dim=-1)
                    tr_ce += loss.item() * bs
                    tr_t1 += (logits.argmax(dim=-1) == top).float().mean().item() * bs
                    k3 = min(3, logits.shape[1])
                    tr_t3 += (logits.topk(k3, dim=-1).indices == top.unsqueeze(-1)).any(dim=-1).float().mean().item() * bs
                    tr_seen += bs

        model.eval()
        v_ce = v_t1 = v_t3 = v_std = v_maxp = 0.0
        v_n = 0
        acc_max = None
        pw_max = None
        with torch.no_grad():
            for b0 in range(0, len(val_arr), args.batch_size):
                sub = val_arr[b0 : b0 + args.batch_size]
                feats_d, m_idx, n_mov, tgt_p = batch_to_tensors(sub)
                logits, acc, pw = model.forward_legal(feats_d, m_idx, n_mov)
                am = acc.max(dim=0).values
                pm = pw.max(dim=0).values
                acc_max = am if acc_max is None else torch.maximum(acc_max, am)
                pw_max = pm if pw_max is None else torch.maximum(pw_max, pm)
                log_p = F.log_softmax(logits, dim=-1)
                ce = -(tgt_p * log_p).sum(dim=-1).mean().item()
                top = tgt_p.argmax(dim=-1)
                t1 = (logits.argmax(dim=-1) == top).float().mean().item()
                k3 = min(3, logits.shape[1])
                t3 = (logits.topk(k3, dim=-1).indices == top.unsqueeze(-1)).any(dim=-1).float().mean().item()
                mask = torch.arange(logits.shape[1], device=device).unsqueeze(0) < n_mov.unsqueeze(1)
                mf = mask.float()
                cnt = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mu = logits.masked_fill(~mask, 0.0).sum(dim=-1, keepdim=True) / cnt
                lstd = (((logits - mu).masked_fill(~mask, 0.0) ** 2).sum(dim=-1) / cnt.squeeze(-1)).clamp_min(0).sqrt().mean().item()
                maxp = log_p.exp().max(dim=-1).values.mean().item()
                bs = len(sub)
                v_ce += ce * bs
                v_t1 += t1 * bs
                v_t3 += t3 * bs
                v_std += lstd * bs
                v_maxp += maxp * bs
                v_n += bs

        l0_dead = int((acc_max == 0).sum().item())
        pw_dead = int((pw_max == 0).sum().item())
        val_ce = v_ce / max(1, v_n)
        dt = time.time() - t_ep
        saved = ""
        if val_ce <= best_ce:
            best_ce = val_ce
            model.export_bin(out_path)
            saved = " [saved]"
        print(
            f"ep {ep:2d}/{args.epochs} | tr_ce={tr_ce/tr_seen:.4f} tr_t1={tr_t1/tr_seen*100:.1f}% "
            f"| val_ce={val_ce:.4f} val_t1={v_t1/v_n*100:.1f}% val_t3={v_t3/v_n*100:.1f}% "
            f"std={v_std/v_n:.2f} maxP={v_maxp/v_n:.2f} | dead L0={l0_dead}/{args.hl} PW={pw_dead}/{args.hl//2} "
            f"| {tr_seen/dt:,.0f} pos/s ({dt:.1f}s){saved}",
            flush=True,
        )

    print(f"Done -> {out_path} ({out_path.stat().st_size:,} bytes, best_val_ce={best_ce:.4f})", flush=True)


if __name__ == "__main__":
    main()
