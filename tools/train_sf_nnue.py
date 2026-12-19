#!/usr/bin/env python3
"""Fine-tune a Stockfish-15-format NNUE (HalfKAv2_hm, 1024-wide FT).

The net keeps Stockfish's exact integer layout and scales; training treats the
stored integers as the parameters (fixed-scale, quantisation-aware training):
the forward pass mirrors `src/nnue.rs` / `tools/sf_nnue.py` arithmetic, with
straight-through rounding so gradients flow through the integer steps.

Data is JSONL with "fen" and label entries "sf"/"pat" of the form
{"cp": .., "mate": ..}, centipawns from the side to move (pawn = 100). The
target is the SF label plus `--lambda-style` times the Patricia residual
(Patricia label minus its linear calibration against SF), so style is added
on top of a sound evaluation instead of replacing it.

By default only the eight output layer stacks are trained; the feature
transformer and PSQT can be unfrozen with flags (with their own small LRs).
"""
import argparse
import json
import struct

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sf_nnue import active_features

FT_HALF = 1024
FT_IN = 22528
PSQT_BUCKETS = 8
LAYER_STACKS = 8
PAWN_VALUE_EG = 208
MAX_FEATURES = 32  # one perspective never has more active features

# --------------------------------------------------------------------------- net file


def parse_net(path):
    """Return (params: dict of numpy arrays, offsets: dict, raw bytes, desc)."""
    raw = open(path, "rb").read()
    off = 0
    version, _hashv, dlen = struct.unpack_from("<III", raw, off)
    off += 12
    assert version == 0x7AF32F20, hex(version)
    desc = raw[off:off + dlen]
    off += dlen
    offsets = {}
    p = {}

    def take(key, dtype, count):
        nonlocal off
        offsets[key] = off
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
        off += arr.nbytes
        p[key] = arr

    off += 4  # FT hash
    take("ft_bias", "<i2", FT_HALF)
    take("ft_w", "<i2", FT_IN * FT_HALF)
    take("psqt", "<i4", FT_IN * PSQT_BUCKETS)
    for s in range(LAYER_STACKS):
        off += 4  # stack hash
        take(f"fc0_b{s}", "<i4", 16)
        take(f"fc0_w{s}", "i1", 16 * FT_HALF)
        take(f"fc1_b{s}", "<i4", 32)
        take(f"fc1_w{s}", "i1", 32 * 32)
        take(f"fc2_b{s}", "<i4", 1)
        take(f"fc2_w{s}", "i1", 32)
    assert off == len(raw), (off, len(raw))
    return p, offsets, raw, desc


def write_net(template_raw, offsets, params, out_path):
    buf = bytearray(template_raw)
    for key, off in offsets.items():
        arr = np.asarray(params[key])
        buf[off:off + arr.nbytes] = arr.tobytes()
    with open(out_path, "wb") as f:
        f.write(buf)


# --------------------------------------------------------------------------- helpers


def round_ste(x):
    return x + (x.round() - x).detach()


def wq(w, lo, hi):
    return round_ste(w.clamp(lo, hi))


def trunc_div(x, d):
    return torch.trunc(x / d)


def floor_ste(x):
    """Value floor(x), gradient 1 (straight-through)."""
    return x + (x.floor() - x).detach()


def trunc_ste(x):
    """Value trunc(x), gradient 1 (straight-through)."""
    return x + (torch.trunc(x) - x).detach()


# --------------------------------------------------------------------------- model


class Model(nn.Module):
    def __init__(self, p, train_ft=False, train_psqt=False):
        super().__init__()
        # Row 0 is a zero padding row (padded features point at it).
        ft_w = np.concatenate([np.zeros((1, FT_HALF), np.float32),
                              p["ft_w"].reshape(FT_IN, FT_HALF).astype(np.float32)])
        psqt = np.concatenate([np.zeros((1, PSQT_BUCKETS), np.float32),
                              p["psqt"].reshape(FT_IN, PSQT_BUCKETS).astype(np.float32)])
        ft_bias = p["ft_bias"].astype(np.float32)
        self.ft_w = nn.Parameter(torch.from_numpy(ft_w), requires_grad=train_ft)
        self.ft_b = nn.Parameter(torch.from_numpy(ft_bias), requires_grad=train_ft)
        self.psqt = nn.Parameter(torch.from_numpy(psqt), requires_grad=train_psqt)
        self.fc0_b = nn.ParameterList()
        self.fc0_w = nn.ParameterList()
        self.fc1_b = nn.ParameterList()
        self.fc1_w = nn.ParameterList()
        self.fc2_b = nn.ParameterList()
        self.fc2_w = nn.ParameterList()
        for s in range(LAYER_STACKS):
            self.fc0_b.append(nn.Parameter(torch.from_numpy(p[f"fc0_b{s}"].astype(np.float32))))
            self.fc0_w.append(nn.Parameter(torch.from_numpy(p[f"fc0_w{s}"].reshape(16, FT_HALF).astype(np.float32))))
            self.fc1_b.append(nn.Parameter(torch.from_numpy(p[f"fc1_b{s}"].astype(np.float32))))
            self.fc1_w.append(nn.Parameter(torch.from_numpy(p[f"fc1_w{s}"].reshape(32, 32).astype(np.float32))))
            self.fc2_b.append(nn.Parameter(torch.from_numpy(p[f"fc2_b{s}"].astype(np.float32))))
            self.fc2_w.append(nn.Parameter(torch.from_numpy(p[f"fc2_w{s}"].astype(np.float32))))

    def zero_padding(self):
        with torch.no_grad():
            self.ft_w[0].zero_()
            self.psqt[0].zero_()

    def forward(self, flat_idx, offsets, buckets):
        self.zero_padding()
        acc = F.embedding_bag(flat_idx, self.ft_w, offsets, mode="sum") + self.ft_b
        n = acc.shape[0] // 2
        acc = acc.view(n, 2, FT_HALF)
        x = acc.clamp(0, 127)
        prod = floor_ste(x[:, :, : FT_HALF // 2] * x[:, :, FT_HALF // 2:] / 128.0)
        act = torch.cat([prod[:, 0], prod[:, 1]], dim=1)  # (n,1024)

        ps = F.embedding_bag(flat_idx, self.psqt, offsets, mode="sum").view(n, 2, PSQT_BUCKETS)
        psqt = trunc_ste((ps[:, 0] - ps[:, 1]) / 2)  # (n,8)

        out = torch.zeros(n, dtype=act.dtype, device=act.device)
        for s in range(LAYER_STACKS):
            sel = (buckets == s).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            a = act[sel]
            fc0 = round_ste(a @ wq(self.fc0_w[s], -128, 127).T + self.fc0_b[s])
            a0 = floor_ste(fc0 / 64).clamp(0, 127)
            # ac_0's buffer is 32 wide; only the first 16 lanes carry values.
            a0 = torch.cat([a0, torch.zeros(a0.shape[0], 16, dtype=a0.dtype)], dim=1)
            fc1 = round_ste(a0 @ wq(self.fc1_w[s], -128, 127).T + self.fc1_b[s])
            a1 = floor_ste(fc1 / 64).clamp(0, 127)
            o = round_ste(a1 @ wq(self.fc2_w[s], -128, 127) + self.fc2_b[s])
            fwd = trunc_ste(fc0[:, 15] * (600 * 16) / (127 * 64))
            out[sel] = trunc_ste((psqt[sel, s] + o + fwd) / 16)
        return out

    def export(self):
        """Integer parameter dict matching the net file layout."""
        p = {
            "ft_bias": self.ft_b.detach().round().clamp(-32768, 32767).numpy().astype(np.int16),
            "ft_w": self.ft_w.detach()[1:].round().clamp(-32768, 32767).numpy().astype(np.int16),
            "psqt": self.psqt.detach()[1:].round().clamp(-2**31, 2**31 - 1).numpy().astype(np.int32),
        }
        for s in range(LAYER_STACKS):
            p[f"fc0_b{s}"] = self.fc0_b[s].detach().round().numpy().astype(np.int32)
            p[f"fc0_w{s}"] = self.fc0_w[s].detach().round().clamp(-128, 127).numpy().astype(np.int8)
            p[f"fc1_b{s}"] = self.fc1_b[s].detach().round().numpy().astype(np.int32)
            p[f"fc1_w{s}"] = self.fc1_w[s].detach().round().clamp(-128, 127).numpy().astype(np.int8)
            p[f"fc2_b{s}"] = self.fc2_b[s].detach().round().numpy().astype(np.int32)
            p[f"fc2_w{s}"] = self.fc2_w[s].detach().round().clamp(-128, 127).numpy().astype(np.int8)
        return p


# --------------------------------------------------------------------------- data


def _cp(entry):
    if not entry or entry.get("mate") is not None:
        return None
    return entry.get("cp")


def _sf_of(row):
    """SF label from either an "sf" entry or a top-level cp/mate pair."""
    if "sf" in row:
        return _cp(row["sf"])
    if row.get("mate") is not None:
        return None
    return row.get("cp")


def load_rows(paths, limit=None):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    return rows
    return rows


def build_rows(paths, lam, calibrate, seed, val_frac, limit=None, clip_style=400.0):
    rows = load_rows(paths, limit)
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)

    sf, pat = [], []
    for r in rows:
        sc, pc = _sf_of(r), _cp(r.get("pat"))
        if sc is not None and pc is not None:
            sf.append(sc)
            pat.append(pc)
    coef = (1.0, 0.0)
    if calibrate and len(sf) > 100:
        a, b = np.polyfit(np.array(sf), np.array(pat), 1)
        coef = (float(a), float(b))
        print(f"style calibration: pat ~ {a:.3f} * sf + {b:+.1f} (n={len(sf)})")

    data = []
    for r in rows:
        sc, pc = _sf_of(r), _cp(r.get("pat"))
        if "pat" in r and (sc is None or pc is None):
            continue  # only blend where both teachers give a centipawn score
        if sc is None and pc is None:
            continue
        if sc is None:
            sc = (pc - coef[1]) / coef[0] if coef[0] else pc
        target = sc
        if pc is not None and lam:
            residual = pc - (coef[0] * sc + coef[1])
            residual = max(-clip_style, min(clip_style, residual))
            target = sc + lam * residual
        data.append((r["fen"], target, r.get("game", len(data))))

    games = sorted({g for _, _, g in data})
    np.random.default_rng(seed).shuffle(games)
    val_games = set(games[: max(1, int(len(games) * val_frac))])
    train = [d for d in data if d[2] not in val_games]
    val = [d for d in data if d[2] in val_games]
    return train, val


def featurise(rows):
    """Padded feature index tensor (n,2,32) shifted by +1, and buckets (n,)."""
    n = len(rows)
    idx = np.zeros((n, 2, MAX_FEATURES), dtype=np.int64)
    buckets = np.zeros(n, dtype=np.int64)
    for i, (fen, _, _) in enumerate(rows):
        board = chess.Board(fen)
        persp = [board.turn, not board.turn]
        for p, color in enumerate(persp):
            fs = active_features(board, color)
            idx[i, p, : len(fs)] = np.asarray(fs) + 1  # +1: 0 is the padding row
        buckets[i] = (len(board.piece_map()) - 1) // 4
    return torch.from_numpy(idx), torch.from_numpy(buckets)


def batch_inputs(idx, buckets, sel):
    sub = idx[sel].reshape(-1)
    offsets = torch.arange(0, sub.numel(), MAX_FEATURES, dtype=torch.long)
    return sub, offsets, buckets[sel]


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True, help="template/initial SF15 net")
    ap.add_argument("--data", nargs="+", required=True, help="JSONL files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-ft", type=float, default=1e-6)
    ap.add_argument("--lr-psqt", type=float, default=1e-6)
    ap.add_argument("--lr-decay", type=float, default=0.7)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--train-ft", action="store_true")
    ap.add_argument("--train-psqt", action="store_true")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lambda-style", type=float, default=1.0)
    ap.add_argument("--clip-style", type=float, default=400.0,
                    help="clip the style residual to +/- this many centipawns")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true",
                    help="verify the forward pass against tools/sf_nnue.py and exit")
    args = ap.parse_args()

    if not args.check and not args.out:
        raise SystemExit("--out is required for training")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    p, offsets, template, desc = parse_net(args.net)
    print("net:", desc)

    train_rows, val_rows = build_rows(args.data, args.lambda_style,
                                      not args.no_calibrate, args.seed,
                                      args.val_frac, args.limit, args.clip_style)
    print(f"train {len(train_rows)} / val {len(val_rows)}")
    if not train_rows:
        raise SystemExit("no training rows")

    model = Model(p, train_ft=args.train_ft, train_psqt=args.train_psqt)

    if args.check:
        from sf_nnue import SfNet

        ref = SfNet(args.net)
        sample = train_rows[:8]
        idx, buckets = featurise(sample)
        model.eval()
        with torch.no_grad():
            out = model(*batch_inputs(idx, buckets, torch.arange(len(sample))))
        worst = 0.0
        for i, (fen, _, _) in enumerate(sample):
            want = ref.evaluate(chess.Board(fen))
            got = out[i].item()
            worst = max(worst, abs(got - want))
            print(f"check {got:12.4f} vs {want:8d}  {fen}")
        print(f"worst |float - integer reference| = {worst:.4f} Value units")
        assert worst < 1e-2, "forward pass does not match the reference implementation"
        return
    groups = [{"params": list(model.fc0_b) + list(model.fc0_w) + list(model.fc1_b)
               + list(model.fc1_w) + list(model.fc2_b) + list(model.fc2_w), "lr": args.lr}]
    if args.train_psqt:
        groups.append({"params": [model.psqt], "lr": args.lr_psqt})
    if args.train_ft:
        groups.append({"params": [model.ft_w, model.ft_b], "lr": args.lr_ft})
    opt = torch.optim.Adam(groups, weight_decay=args.weight_decay)

    tr_idx, tr_buckets = featurise(train_rows)
    tr_target = torch.tensor([r[1] * PAWN_VALUE_EG / 100.0 for r in train_rows])
    if val_rows:
        va_idx, va_buckets = featurise(val_rows)
        va_target = torch.tensor([r[1] * PAWN_VALUE_EG / 100.0 for r in val_rows])
    else:
        va_idx = va_buckets = va_target = None

    def loss_on(idx, buckets, target, batch=1024):
        model.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(target), batch):
                sel = torch.arange(i, min(i + batch, len(target)))
                out = model(*batch_inputs(idx, buckets, sel))
                total += F.mse_loss(out, target[sel], reduction="sum").item()
        return total / len(target)

    n = len(train_rows)
    best = loss_on(va_idx, va_buckets, va_target) if val_rows else float("inf")
    best_state = None
    print(f"initial val mse {best:.2f} (Value^2, pawn = 208)")
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        model.train()
        total = 0.0
        for i in range(0, n, args.batch):
            sel = perm[i:i + args.batch]
            out = model(*batch_inputs(tr_idx, tr_buckets, sel))
            loss = F.mse_loss(out, tr_target[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(sel)
        train_mse = total / n
        val_mse = loss_on(va_idx, va_buckets, va_target) if val_rows else float("nan")
        if val_rows and val_mse < best:
            best = val_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d}  train_mse {train_mse:8.1f}  val_mse {val_mse:8.1f}"
              f"  val_rmse {val_mse ** 0.5:6.1f} Value", flush=True)
        for g in opt.param_groups:
            g["lr"] *= args.lr_decay

    if best_state is not None:
        model.load_state_dict(best_state)
    params = model.export()
    write_net(template, offsets, params, args.out)
    print(f"wrote {args.out}")
    print(f"best val mse {best:.1f}  rmse {best ** 0.5:.1f} Value = {best ** 0.5 * 100 / 208:.1f} cp")


if __name__ == "__main__":
    main()
