#!/usr/bin/env python3
"""Neuron health & calibration diagnostics for `ALNV0001` MCTS-native WDL value nets."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_alnitak_value as tv


def check_health(bin_path: Path, shard_path: Path, n_samples: int = 32768) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = tv.AlnitakValV1().to(device)
    model.load_bin(bin_path)
    model.eval()

    mm = np.memmap(shard_path, dtype=tv.VSHARD_DTYPE, mode="r")
    val = np.array(mm[-n_samples:])
    sc = val["score"].astype(np.float32)
    wdl = val["wdl"]

    with torch.no_grad():
        stm = torch.from_numpy(val["stm_feats"].astype(np.int64)).to(device)
        ntm = torch.from_numpy(val["ntm_feats"].astype(np.int64)).to(device)
        bkt = torch.from_numpy(val["bucket"].astype(np.int64)).to(device)

        acc_s = torch.clamp(model.ft(stm).sum(1) + model.ft_b, 0.0, 1.0)
        acc_n = torch.clamp(model.ft(ntm).sum(1) + model.ft_b, 0.0, 1.0)
        x = torch.cat([acc_s[:, :256] * acc_s[:, 256:], acc_n[:, :256] * acc_n[:, 256:]], dim=1)
        h1 = torch.clamp(torch.bmm(model.l1_w[bkt], x.unsqueeze(-1)).squeeze(-1) + model.l1_b[bkt], 0.0, 1.0).square()
        h2 = torch.clamp(torch.bmm(model.l2_w[bkt], h1.unsqueeze(-1)).squeeze(-1) + model.l2_b[bkt], 0.0, 1.0).square()
        logits = torch.bmm(model.l3_w[bkt], h2.unsqueeze(-1)).squeeze(-1) + model.l3_b[bkt]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    # Per-neuron dead rates (never fired > 0 across all n_samples!)
    ft_alive = (acc_s.max(dim=0).values > 0).float()
    ft_dead_n = int((ft_alive == 0).sum().item())
    ft_mean_zero = float((acc_s == 0).float().mean().item())
    ft_mean_sat = float((acc_s == 1).float().mean().item())

    pw_stm = x[:, :256]
    pw_dead_n = int((pw_stm.max(dim=0).values == 0).sum().item())
    pw_mean_zero = float((pw_stm == 0).float().mean().item())

    # Bucket-wise dead neurons in h1 and h2 (32 neurons per bucket x 8 buckets = 256)
    h1_dead_n = 0
    h2_dead_n = 0
    h1_sat_n = 0
    h2_sat_n = 0
    bkt_np = val["bucket"]
    for b in range(8):
        m = torch.from_numpy(bkt_np == b).to(device)
        if not m.any():
            continue
        h1_b = h1[m]
        h2_b = h2[m]
        h1_dead_n += int((h1_b.max(dim=0).values == 0).sum().item())
        h2_dead_n += int((h2_b.max(dim=0).values == 0).sum().item())
        h1_sat_n += int((h1_b.min(dim=0).values >= 0.999).sum().item())
        h2_sat_n += int((h2_b.min(dim=0).values >= 0.999).sum().item())

    # Feature-transformer clipped weights
    ft_w_abs = model.ft.weight[:tv.INPUT_SIZE].abs()
    l1_w_abs = model.l1_w.abs()
    pq = probs[:, 2] + 0.5 * probs[:, 1]
    sig = 1.0 / (1.0 + np.exp(-sc / 320.0))
    hi = np.abs(sc) > 600
    emp_q = 0.5 * wdl

    # Compute CE vs target_wdl (blend=0.35 midpoint)
    tgts = tv.build_wdl_targets(
        torch.from_numpy(sc), torch.from_numpy(wdl.astype(np.int64)), 0.35
    ).numpy()
    ce = float(-(tgts * np.log(np.clip(probs, 1e-7, 1.0))).sum(axis=-1).mean())
    q_mse = float(((pq - (tgts[:, 2] + 0.5 * tgts[:, 1])) ** 2).mean())

    print(f"=== AlnitakValV1 Health Report: {bin_path} (n={n_samples:,}) ===")
    print(f"  FT (512)      : dead={ft_dead_n:3d}/512 ({ft_dead_n/512*100:4.1f}%) | avg_zero={ft_mean_zero*100:4.1f}% avg_sat={ft_mean_sat*100:4.1f}% | |w|>=0.985: {(ft_w_abs>=0.985).float().mean().item()*100:.2f}%")
    print(f"  Pairwise (256): dead={pw_dead_n:3d}/256 ({pw_dead_n/256*100:4.1f}%) | avg_zero={pw_mean_zero*100:4.1f}%")
    print(f"  L1 (8x32=256) : dead={h1_dead_n:3d}/256 ({h1_dead_n/256*100:4.1f}%) | always_sat={h1_sat_n:3d}/256 | |w|>=1.97: {(l1_w_abs>=1.97).float().mean().item()*100:.3f}%")
    print(f"  L2 (8x32=256) : dead={h2_dead_n:3d}/256 ({h2_dead_n/256*100:4.1f}%) | always_sat={h2_sat_n:3d}/256")
    print(f"  Loss (w=0.35) : CE={ce:.4f} | Q_MSE={q_mse:.5f} | corr(pred_Q,sig320)={np.corrcoef(pq,sig)[0,1]:.4f}")
    print(f"  |sc|>600      : sign_acc={((pq[hi]>0.5)==(sc[hi]>0)).mean()*100:.1f}% | mean|Q-0.5|={np.abs(pq[hi]-0.5).mean():.3f} | [sc<-1200, >1200]=[{pq[sc<-1200].mean():.3f}, {pq[sc>1200].mean():.3f}]")
    print(f"  Emp check     : pred_Q_std={pq.std():.3f} vs emp_Q_std={emp_q.std():.3f} | pred_D_mean={probs[:,1].mean():.3f} vs emp_D={(wdl==1).mean():.3f}")

    # Sanity FENs
    fens = [
        ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("+Q", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("+P", "rnbqkbnr/pppp1ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("-P", "rnbqkbnr/pppppppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1"),
        ("-Q", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
        ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ]
    out = []
    for name, fen in fens:
        _, pr = tv.eval_quantized_python(bin_path, fen)
        out.append(f"{name}={pr[2]+0.5*pr[1]:.3f}")
    print("  FEN Qs        : " + " | ".join(out))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: check_alnv_health.py <alnitak-value.bin> [shard.vshard]")
    bpath = Path(sys.argv[1])
    spath = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/alnitak_val_30m/mcts_shard_0007.vshard")
    check_health(bpath, spath)
