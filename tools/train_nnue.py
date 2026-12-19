#!/usr/bin/env python3
"""Train a HalfKP NNUE by stocking-fish distillation and export `nnue.bin`.

    .venv/bin/python tools/gen_data.py --positions 20000 --depth 10 --out tools/data.jsonl
    .venv/bin/python tools/train_nnue.py --data tools/data.jsonl --out tools/nnue.bin --epochs 8

The float model is trained in pawn units (target = Stockfish cp / 100); the
exporter folds the ×100 back into the output layer so the integer net emits
centipawns.  Scales match `tools/nnue.py` and `src/nnue.rs` exactly.
"""

import argparse
import json
import sys

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nnue import FT_IN, H, L1, Net

FT_SCALE = 1024
H_SCALE = 16
W1_SCALE = 128
W2_SCALE = 256
CP_SCALE = 100
# Upper bound of the clipped-ReLU accumulator in float units.  The integer
# path clamps at 255 after scaling, i.e. 255/a_scale ≈ 4 with a_scale ≈ 64.
ACC_MAX = 4.0


class FloatNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Shared feature transformer for both perspectives.
        self.ft = nn.EmbeddingBag(FT_IN, L1, mode="sum", sparse=True)
        nn.init.normal_(self.ft.weight, std=0.02)
        self.b_ft = nn.Parameter(torch.zeros(L1))
        self.l1 = nn.Linear(2 * L1, H)
        nn.init.kaiming_uniform_(self.l1.weight, a=5 ** 0.5)
        nn.init.zeros_(self.l1.bias)
        self.l2 = nn.Linear(H, 1)
        nn.init.normal_(self.l2.weight, std=0.01)
        nn.init.zeros_(self.l2.bias)

    def forward(self, idx0, off0, idx1, off1):
        x = self.activations(idx0, off0, idx1, off1)[0]
        h = F.relu(self.l1(x))
        return self.l2(h).squeeze(1)

    def activations(self, idx0, off0, idx1, off1):
        # The feature-transformer output is a *clipped* ReLU in NNUE; the
        # integer path clamps to [0, 255] after scaling, so training must clip
        # too or the quantised net will only see non-negative accumulators.
        a0 = torch.clamp(self.ft(idx0, off0) + self.b_ft, 0.0, ACC_MAX)
        a1 = torch.clamp(self.ft(idx1, off1) + self.b_ft, 0.0, ACC_MAX)
        x = torch.cat([a0, a1], dim=1)
        h = F.relu(self.l1(x))
        return x, h


def build_features(fens):
    from nnue import both_features

    f0, f1 = [], []
    for fen in fens:
        a, b = both_features(chess.Board(fen))
        f0.append(np.asarray(a, dtype=np.int64))
        f1.append(np.asarray(b, dtype=np.int64))
    return f0, f1


class Batcher:
    def __init__(self, feats, batch):
        self.feats = feats
        self.batch = batch

    def __len__(self):
        return (len(self.feats) + self.batch - 1) // self.batch

    def tensors(self, feats, ids):
        flat, offs = [], [0]
        for i in ids:
            f = feats[i]
            flat.append(f)
            offs.append(offs[-1] + len(f))
        idx = torch.from_numpy(np.concatenate(flat) if flat else np.zeros(0, np.int64))
        off = torch.from_numpy(np.asarray(offs[:-1], dtype=np.int64))
        return idx, off


def choose_shifts(model, f0, f1, ids, batch=512, target=200.0):
    """Pick integer shifts so activations fill [0, 255] without saturating.
    Returns (shift0, shift1, shift2) matching the exporter's scale algebra."""
    model.eval()
    pres, hs = [], []
    ids = list(ids)
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            chunk = ids[start:start + batch]
            i0, o0 = Batcher(f0, batch).tensors(f0, chunk)
            i1, o1 = Batcher(f1, batch).tensors(f1, chunk)
            pre, h = model.activations(i0, o0, i1, o1)
            pres.append(pre.abs().numpy().ravel())
            hs.append(h.numpy().ravel())
    pre = np.concatenate(pres)
    h = np.concatenate(hs)
    q_pre = float(np.quantile(pre, 0.99)) or 1.0
    q_h = float(np.quantile(h, 0.99)) or 1.0
    print(
        f"activation extremes: pre max {pre.max():.2f} q999 {np.quantile(pre, 0.999):.2f}, "
        f"hidden max {h.max():.2f} q999 {np.quantile(h, 0.999):.2f}"
    )

    # act_int ≈ (1024 / 2^shift0) * pre ; want ≈ target at q99.
    shift0 = int(round(np.log2(1024.0 * q_pre / target)))
    shift0 = max(0, min(16, shift0))
    a_scale = 1024.0 / (1 << shift0)
    # hidden_int ≈ (128 * a_scale / 2^shift1) * h ; want ≈ target at q99.
    hs_target = target / q_h
    shift1 = int(round(np.log2(128.0 * a_scale / hs_target)))
    shift1 = max(0, min(16, shift1))
    hs_actual = 128.0 * a_scale / (1 << shift1)
    # out = Σ w2_int*hidden_int >> shift2 + b2, with hidden_int ≈ hs_actual*h.
    # Choose shift2 so the effective w2 scale is ~25600 (w2_float × that).
    shift2 = int(round(np.log2(256.0 * hs_actual)))
    shift2 = max(0, min(20, shift2))
    print(
        f"activations q99: pre {q_pre:.2f}, hidden {q_h:.2f} -> "
        f"shifts ({shift0}, {shift1}, {shift2}), "
        f"pre-scale {a_scale:.1f}, hidden-scale {hs_actual:.1f}"
    )
    return shift0, shift1, shift2


def quantize(model, shifts):
    shift0, shift1, shift2 = shifts
    a_scale = 1024.0 / (1 << shift0)
    hs = 128.0 * a_scale / (1 << shift1)

    ft = model.ft.weight.detach().numpy()
    print(f"weight extremes: ft {np.abs(ft).max():.4f}, "
          f"w1 {np.abs(model.l1.weight.detach().numpy()).max():.4f}, "
          f"w2 {np.abs(model.l2.weight.detach().numpy()).max():.4f}")
    w_ft = np.clip(np.round(ft * FT_SCALE), -32768, 32767).astype(np.int16)
    b_ft = np.round(model.b_ft.detach().numpy() * FT_SCALE).astype(np.int32)
    w1 = model.l1.weight.detach().numpy()
    w1 = np.clip(np.round(w1 * W1_SCALE), -127, 127).astype(np.int8)
    b1 = np.round(model.l1.bias.detach().numpy() * hs).astype(np.int32)
    w2 = model.l2.weight.detach().numpy()[0]
    # out is centipawns = 100 * y_pawns; hidden_int ≈ hs * h.
    s_w2 = CP_SCALE * (1 << shift2) / hs
    w2 = np.round(w2 * s_w2).astype(np.int32)
    b2 = int(round(float(model.l2.bias.detach()[0]) * CP_SCALE))
    return Net(w_ft, b_ft, w1, b1, w2, b2, shift0, shift1, shift2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/data.jsonl")
    ap.add_argument("--out", default="tools/nnue.bin")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ft-lr", type=float, default=3e-3)
    ap.add_argument("--lr-decay", type=float, default=1.0, help="multiply LRs after each epoch")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--split", choices=["group", "position"], default="group",
                    help="group holds out all rows sharing a game id; position is a random row split")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rows = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        print("no data", file=sys.stderr)
        sys.exit(1)
    print(f"loaded {len(rows)} positions")

    fens = [r["fen"] for r in rows]
    targets = np.asarray([r["cp"] / CP_SCALE for r in rows], dtype=np.float32)
    f0, f1 = build_features(fens)

    n = len(rows)
    if args.split == "position":
        perm = np.random.permutation(n)
        n_val = max(1, int(n * args.val_frac))
        val_ids = np.sort(perm[:n_val])
        val_set = set(int(i) for i in val_ids)
        train_ids = np.asarray([i for i in range(n) if i not in val_set], dtype=np.int64)
        print(f"train {len(train_ids)} / val {len(val_ids)}  (position split)")
    else:
        # Split by source group so positions from the same playout cannot leak
        # between train and validation.
        groups = {}
        for idx, r in enumerate(rows):
            groups.setdefault(r.get("game", idx), []).append(idx)
        game_ids = list(groups)
        perm = np.random.permutation(len(game_ids))
        want_val = max(1, int(n * args.val_frac))
        val_ids = []
        for g in perm:
            if len(val_ids) >= want_val:
                break
            val_ids.extend(groups[game_ids[g]])
        val_set = set(val_ids)
        train_ids = np.asarray([i for i in range(n) if i not in val_set], dtype=np.int64)
        val_ids = np.asarray(val_ids, dtype=np.int64)
        print(f"train {len(train_ids)} / val {len(val_ids)}  ({len(game_ids)} games)")

    model = FloatNet()
    dense_params = [model.b_ft, model.l1.weight, model.l1.bias, model.l2.weight, model.l2.bias]
    opt_sparse = torch.optim.SparseAdam(model.ft.parameters(), lr=args.ft_lr)
    opt_dense = torch.optim.Adam(dense_params, lr=args.lr)

    batcher0 = Batcher(f0, args.batch)
    batcher1 = Batcher(f1, args.batch)

    best_val = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(train_ids)
        total, count = 0.0, 0
        for start in range(0, len(order), args.batch):
            ids = order[start:start + args.batch]
            i0, o0 = batcher0.tensors(f0, ids)
            i1, o1 = batcher1.tensors(f1, ids)
            y = torch.from_numpy(targets[ids])
            pred = model(i0, o0, i1, o1)
            loss = F.mse_loss(pred, y)
            opt_sparse.zero_grad()
            opt_dense.zero_grad()
            loss.backward()
            opt_sparse.step()
            opt_dense.step()
            total += float(loss.item()) * len(ids)
            count += len(ids)

        model.eval()
        with torch.no_grad():
            i0, o0 = batcher0.tensors(f0, val_ids)
            i1, o1 = batcher1.tensors(f1, val_ids)
            pred = model(i0, o0, i1, o1).numpy() * CP_SCALE
        val_rmse = float(np.sqrt(np.mean((pred - targets[val_ids] * CP_SCALE) ** 2)))
        print(f"epoch {epoch + 1:2d}  train_mse {total / max(1, count):.4f} pawn^2  val_rmse {val_rmse:.1f} cp")
        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for g in opt_sparse.param_groups:
            g["lr"] *= args.lr_decay
        for g in opt_dense.param_groups:
            g["lr"] *= args.lr_decay

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"using best weights (val_rmse {best_val:.1f} cp)")
    model.eval()
    with torch.no_grad():
        i0, o0 = batcher0.tensors(f0, val_ids)
        i1, o1 = batcher1.tensors(f1, val_ids)
        pred = model(i0, o0, i1, o1).numpy() * CP_SCALE
    sample_ids = val_ids[:2000] if len(val_ids) else train_ids[:2000]
    shifts = choose_shifts(model, f0, f1, sample_ids)
    net = quantize(model, shifts)
    net.save(args.out)

    # Quantisation error: integer net vs the float model on the validation set.
    from nnue import both_features

    pred_map = {int(i): float(pred[j]) for j, i in enumerate(val_ids)}
    qerr = []
    for i in val_ids[:2000]:
        f0i, f1i = both_features(chess.Board(fens[i]))
        int_eval = net.evaluate_features(f0i, f1i)
        qerr.append(int_eval - pred_map[int(i)])
    if qerr:
        qerr = np.asarray(qerr)
        print(f"quantisation vs float: MAE {np.mean(np.abs(qerr)):.1f} cp, max {np.max(np.abs(qerr)):.1f} cp")
        print("first validation positions (float cp / int cp / sf cp):")
        for j, i in enumerate(val_ids[:8]):
            b = chess.Board(fens[i])
            f0i, f1i = both_features(b)
            print(f"  {pred[j]:8.1f} / {net.evaluate_features(f0i, f1i):6d} / {targets[i] * CP_SCALE:8.1f}")

        # Component-by-component sanity check on one position.
        i = int(val_ids[0])
        i0, o0 = Batcher(f0, 1).tensors(f0, [i])
        i1, o1 = Batcher(f1, 1).tensors(f1, [i])
        with torch.no_grad():
            pre, hf = model.activations(i0, o0, i1, o1)
            y = float(model(i0, o0, i1, o1)[0]) * CP_SCALE
        f0i, f1i = both_features(chess.Board(fens[i]))
        accs = [net.b_ft + net.w_ft[np.asarray(f, dtype=np.int64)].sum(axis=0) for f in (f0i, f1i)]
        acts = [np.clip(a >> net.shift0, 0, 255) for a in accs]
        act_all = np.concatenate(acts)
        h_int = np.clip(((net.w1.astype(np.int32) @ act_all) >> net.shift1) + net.b1, 0, 255)
        a_scale = 1024.0 / (1 << net.shift0)
        hs = 128.0 * a_scale / (1 << net.shift1)
        print(f"  debug float y {y:.1f}; pre[0,:3] {pre[0, :3].numpy()}; "
              f"act[0,:3] {acts[0][:3]} (want {pre[0, :3].numpy() * a_scale})")
        print(f"  debug hidden float {hf[0, :3].numpy() * hs}; int {h_int[:3]}")
        print(f"  debug int out {net.evaluate_features(f0i, f1i)}, shifts {net.shift0},{net.shift1},{net.shift2}")
    print(f"wrote {args.out} ({net.to_blob().__len__()} bytes)")


if __name__ == "__main__":
    main()
