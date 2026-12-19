#!/usr/bin/env python3
"""Train Patricia-architecture nets from Tempest B self-play data.

The three seed nets are 768x2 -> 1024 -> 1 perspective networks.  This trainer
keeps that exact integer forward pass:

    a = clamp((bias + sum(feature rows)) / 255, 0, 1)
    h = a * a
    cp = h_white . out_white + h_black . out_black + out_bias

`patricia_nnue.py` owns the float/integer parameterisation, so a checkpoint
exports straight to Patricia's raw int16 file format.  Phase 0 (middlegame) and
phase 1 (endgame) are trained independently; phase 2 (the sacrifice net) is
copied through unchanged for now.

Targets blend the engine's own search score with the eventual game result:

    p_search = sigmoid(score_cp / scale)
    p_result = (result + 1) / 2
    p_target = mix * p_search + (1 - mix) * p_result

and the loss is BCEWithLogits on (pred_cp / scale).  The mix keeps the net from
simply cloning its own search while still grounding evaluations in outcomes.
Games are split train/val by game id by the data generator.

Usage:
  .venv/bin/python tools/train_patricia.py \
      --data-dir tools/runs/it1/data --init tools/runs/seed \
      --out tools/runs/it1/nets --epochs 8
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patricia_nnue import (  # noqa: E402
    HIDDEN,
    INPUTS,
    evaluate,
    feature_indices,
    parse,
    phase_of,
    read_scale,
    to_float,
    to_int,
    write,
)

NAMES = ["fingolfin", "finarfin", "feanor"]
PHASE_NAME = {0: "middlegame", 1: "endgame", 2: "sacrifice"}


class Net(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.ft = nn.EmbeddingBag(INPUTS, HIDDEN, mode="sum", sparse=True)
        with torch.no_grad():
            self.ft.weight.copy_(torch.from_numpy(np.ascontiguousarray(params["ft"])))
        self.bias = nn.Parameter(torch.from_numpy(np.ascontiguousarray(params["bias"])))
        self.out = nn.Parameter(torch.from_numpy(np.ascontiguousarray(params["out"])))
        self.out_bias = nn.Parameter(torch.tensor(float(params["out_bias"])))

    def forward(self, fw, ow, fb, ob, stm):
        acc_w = self.ft(fw, ow) + self.bias
        acc_b = self.ft(fb, ob) + self.bias
        h_w = torch.clamp(acc_w, 0.0, 1.0) ** 2
        h_b = torch.clamp(acc_b, 0.0, 1.0) ** 2
        white = (stm == 0).view(-1, 1)
        out_w = torch.where(white, self.out[0].view(1, -1), self.out[1].view(1, -1))
        out_b = torch.where(white, self.out[1].view(1, -1), self.out[0].view(1, -1))
        return (h_w * out_w).sum(1) + (h_b * out_b).sum(1) + self.out_bias


def mate_to_cp(mate: int) -> float:
    if mate == 0:
        return 0.0
    sign = 1.0 if mate > 0 else -1.0
    return sign * (2500.0 - min(abs(mate), 100) * 10.0)


def load_split(path, limit=0, seed=1, mirror=False, blend=1.0, seed_nets=None):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:limit]

    samples = []
    for d in rows:
        try:
            board = chess.Board(d["fen"])
        except ValueError:
            continue
        score = d.get("score")
        if score is None:
            score = mate_to_cp(int(d.get("mate") or 0))
        if blend < 1.0 and seed_nets is not None:
            # Blend the shallow search score with the seed net's static eval.
            # blend=0 is pure distillation (a pipeline control), blend=1 is
            # the raw self-play target.
            score = blend * float(score) + (1.0 - blend) * float(
                evaluate(seed_nets, board, phase_of(board))
            )
        if not d.get("finished", False) and d.get("result") is None and score == 0.0:
            # No usable label at all.
            if d.get("mate", 0) == 0:
                continue
        fw, fb = feature_indices(board)
        result = d.get("result")
        result = (np.nan if result is None or not d.get("finished", False)
                  else float(result))
        phase = int(d.get("phase", 0))
        samples.append(
            {
                "fw": np.asarray(fw, dtype=np.int16),
                "fb": np.asarray(fb, dtype=np.int16),
                "stm": 0 if board.turn == chess.WHITE else 1,
                "score": float(score),
                "result": result,
                "phase": phase,
            }
        )
        if mirror:
            # Mirroring swaps colours *and* the side to move, so the
            # side-to-move score and game result are unchanged (the net is
            # exactly colour-symmetric: pred(P) == pred(mirror(P))).
            mb = board.mirror()
            mw, mbk = feature_indices(mb)
            samples.append(
                {
                    "fw": np.asarray(mw, dtype=np.int16),
                    "fb": np.asarray(mbk, dtype=np.int16),
                    "stm": 0 if mb.turn == chess.WHITE else 1,
                    "score": float(score),
                    "result": result,
                    "phase": phase,
                }
            )
    return samples


def batches(ids, batch_size, rng):
    ids = np.asarray(ids)
    rng.shuffle(ids)
    for start in range(0, len(ids), batch_size):
        yield ids[start:start + batch_size].tolist()


def collate(samples, ids):
    flat_w, off_w = [], [0]
    flat_b, off_b = [], [0]
    for i in ids:
        s = samples[i]
        flat_w.extend(s["fw"].tolist())
        off_w.append(len(flat_w))
        flat_b.extend(s["fb"].tolist())
        off_b.append(len(flat_b))
    stm = torch.tensor([samples[i]["stm"] for i in ids], dtype=torch.long)
    score = torch.tensor([samples[i]["score"] for i in ids], dtype=torch.float32)
    result = torch.tensor([samples[i]["result"] for i in ids], dtype=torch.float32)
    # EmbeddingBag wants one offset per bag (the length is implied by the
    # next offset / the end of the flat input), not a terminal offset.
    return (
        torch.tensor(flat_w, dtype=torch.long),
        torch.tensor(off_w[:-1], dtype=torch.long),
        torch.tensor(flat_b, dtype=torch.long),
        torch.tensor(off_b[:-1], dtype=torch.long),
        stm,
        score,
        result,
    )


def loss_for(model, batch, scale, mix):
    fw, ow, fb, ob, stm, score, result = batch
    pred = model(fw, ow, fb, ob, stm)
    q = torch.sigmoid(score / scale)
    p = (result + 1.0) / 2.0
    p = torch.nan_to_num(p, nan=0.5)
    has_result = (~torch.isnan(result)).float()
    target = has_result * (mix * q + (1.0 - mix) * p) + (1.0 - has_result) * q
    return F.binary_cross_entropy_with_logits(pred / scale, target), pred


@torch.no_grad()
def validate(model, samples, ids, batch_size, scale, mix):
    model.eval()
    total_loss = 0.0
    total = 0
    sq_err = 0.0
    abs_err = 0.0
    sign_ok = 0
    sign_n = 0
    for ids_b in batches(list(ids), batch_size, random.Random(0)):
        batch = collate(samples, ids_b)
        loss, pred = loss_for(model, batch, scale, mix)
        n = len(ids_b)
        total_loss += float(loss) * n
        total += n
        diff = pred - batch[5]
        sq_err += float((diff * diff).sum())
        abs_err += float(diff.abs().sum())
        result = batch[6]
        decisive = (~torch.isnan(result)) & (result != 0)
        if decisive.any():
            sign_ok += int(((pred[decisive] > 0) == (result[decisive] > 0)).sum())
            sign_n += int(decisive.sum())
    model.train()
    return {
        "loss": total_loss / max(total, 1),
        "mae": abs_err / max(total, 1),
        "rmse": math.sqrt(sq_err / max(total, 1)),
        "sign_acc": sign_ok / sign_n if sign_n else float("nan"),
        "n": total,
    }


def export(model, out_path, val_samples, val_ids, phase, quant_report, ft_scale):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    p = {
        "ft": sd["ft.weight"],
        "bias": sd["bias"],
        "out": sd["out"],
        "out_bias": float(sd["out_bias"]),
    }
    q = to_int(p, ft_scale)
    write(out_path, q)
    qa = 255 * ft_scale

    # Quantisation parity: float view vs the exact integer forward pass.
    max_diff = 0
    sum_diff = 0
    n = 0
    for i in val_ids[:400]:
        s = val_samples[i]
        # evaluate both paths from the stored feature lists.
        fw = s["fw"].astype(np.int32)
        fb = s["fb"].astype(np.int32)
        acc_w = q["bias"].astype(np.int32) + q["ft"][fw].astype(np.int32).sum(0)
        acc_b = q["bias"].astype(np.int32) + q["ft"][fb].astype(np.int32).sum(0)
        a_w = np.clip(acc_w, 0, qa).astype(np.int64) ** 2
        a_b = np.clip(acc_b, 0, qa).astype(np.int64) ** 2
        if s["stm"] == 0:
            out_w, out_b = q["out"][0], q["out"][1]
        else:
            out_w, out_b = q["out"][1], q["out"][0]
        raw = int(a_w @ out_w.astype(np.int64) + a_b @ out_b.astype(np.int64)
                  + qa * int(q["out_bias"]))
        cp_int = math.trunc(raw * 400 / (qa * qa * 64))
        # Float model prediction from the same features.
        with torch.no_grad():
            pred = model(
                torch.tensor(fw, dtype=torch.long),
                torch.tensor([0], dtype=torch.long),
                torch.tensor(fb, dtype=torch.long),
                torch.tensor([0], dtype=torch.long),
                torch.tensor([s["stm"]], dtype=torch.long),
            ).item()
        d = abs(cp_int - int(round(pred)))
        max_diff = max(max_diff, d)
        sum_diff += d
        n += 1
    quant_report[phase] = {
        "ft_scale": ft_scale,
        "max_cp_diff": int(max_diff),
        "mean_cp_diff": float(sum_diff / max(n, 1)),
        "saturated_ft": int((np.abs(q["ft"].astype(np.int32)) >= 32767).sum()),
        "saturated_bias": int((np.abs(q["bias"].astype(np.int32)) >= 32767).sum()),
    }
    # Keep the float checkpoint for a second training pass / debugging.
    p["phase"] = phase
    np.savez_compressed(out_path.replace(".nnue", ".npz"),
                        ft=p["ft"], bias=p["bias"], out=p["out"],
                        out_bias=np.float32(p["out_bias"]))


def train_phase(phase, train, val, init_path, out_path, args, quant_report):
    if len(train) < args.min_samples or len(val) < 50:
        print(f"phase {phase} ({PHASE_NAME[phase]}): skipping "
              f"(train={len(train)} val={len(val)}), copying seed rescaled")
        # The directory's scale.txt applies to every net in it, so the seed's
        # accumulator grid must be converted to the exported grid as well.
        write(out_path, to_int(to_float(parse(init_path), args.init_scale),
                               args.ft_scale))
        return None

    seed_int = parse(init_path)
    seed_float = to_float(seed_int, args.init_scale)
    model = Net(seed_float)
    model.train()
    torch.manual_seed(args.seed + phase)
    rng = random.Random(args.seed + phase)

    if args.freeze_ft:
        # Small-data mode: the seed's feature layer is the prior; only the
        # output map (2k weights) is corrected, which cannot memorise the
        # training games the way the full FT can.
        model.ft.weight.requires_grad_(False)
        model.bias.requires_grad_(False)
        opt_ft = None
        opt_bias = None
    else:
        opt_ft = torch.optim.SparseAdam(model.ft.parameters(), lr=args.lr_ft)
        opt_bias = torch.optim.Adam([model.bias], lr=args.lr_ft)
    opt_out = torch.optim.Adam([model.out, model.out_bias], lr=args.lr_out)
    anchor_out = torch.from_numpy(seed_float["out"]).clone()
    anchor_bias = float(seed_float["out_bias"])

    train_ids = list(range(len(train)))
    val_ids = list(range(len(val)))
    best = None
    best_state = None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        run_loss = 0.0
        seen = 0
        for ids in batches(train_ids, args.batch, rng):
            batch = collate(train, ids)
            loss, _ = loss_for(model, batch, args.scale, args.mix)
            if args.anchor > 0:
                loss = loss + args.anchor * (
                    ((model.out - anchor_out) ** 2).mean()
                    + (model.out_bias - anchor_bias) ** 2
                )
            opt_out.zero_grad(set_to_none=True)
            if opt_ft is not None:
                opt_ft.zero_grad(set_to_none=True)
                opt_bias.zero_grad(set_to_none=True)
            loss.backward()
            if opt_ft is not None:
                opt_ft.step()
                opt_bias.step()
            opt_out.step()
            n = len(ids)
            run_loss += float(loss.detach()) * n
            seen += n
        val_metrics = validate(model, val, val_ids, args.batch, args.scale, args.mix)
        print(
            f"phase {phase} ({PHASE_NAME[phase]}) epoch {epoch}/{args.epochs}: "
            f"train_loss={run_loss / max(seen, 1):.5f} "
            f"val_loss={val_metrics['loss']:.5f} mae={val_metrics['mae']:.1f} "
            f"rmse={val_metrics['rmse']:.1f} sign={val_metrics['sign_acc']:.3f} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        if best is None or val_metrics["loss"] < best["loss"]:
            best = val_metrics
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    export(model, out_path, val, val_ids, phase, quant_report, args.ft_scale)
    print(f"phase {phase}: wrote {out_path} (best val {best})")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, action="append",
                    help="repeat to mix several self-play batches (oldest first); "
                         "later batches are capped by --max-train")
    ap.add_argument("--init", default="tools/runs/seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr-ft", type=float, default=2e-4)
    ap.add_argument("--lr-out", type=float, default=1e-3)
    ap.add_argument("--mix", type=float, default=0.65,
                    help="weight of the search-score target vs game result")
    ap.add_argument("--scale", type=float, default=350.0,
                    help="sigmoid scale in centipawns")
    ap.add_argument("--anchor", type=float, default=1e-5)
    ap.add_argument("--min-samples", type=int, default=300)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--ft-scale", type=int, default=4,
                    help="accumulator units per activation in the exported net "
                         "(seed Patricia = 1; larger = finer quantisation)")
    ap.add_argument("--phases", default="0,1")
    ap.add_argument("--mirror", action="store_true",
                    help="augment the training split with colour-mirrored samples")
    ap.add_argument("--freeze-ft", action="store_true",
                    help="train only the output map (small-data mode)")
    ap.add_argument("--blend", type=float, default=1.0,
                    help="weight of the search score vs the seed static eval "
                         "(1 = pure self-play target, 0 = pure distillation)")
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    os.makedirs(args.out, exist_ok=True)
    args.init_scale = read_scale(args.init)
    with open(os.path.join(args.out, "scale.txt"), "w") as f:
        f.write(str(args.ft_scale) + "\n")
    seed_nets = None
    if args.blend < 1.0:
        seed_nets = [to_float(parse(os.path.join(args.init, f"{n}.nnue")),
                              args.init_scale) for n in NAMES]
    train_all = []
    val_all = []
    for k, data_dir in enumerate(args.data_dir):
        limit = args.max_train if k == len(args.data_dir) - 1 else 0
        vlimit = args.max_val if k == len(args.data_dir) - 1 else 0
        train_part = load_split(os.path.join(data_dir, "train.jsonl"),
                                limit, args.seed + k, args.mirror,
                                args.blend, seed_nets)
        val_part = load_split(os.path.join(data_dir, "val.jsonl"),
                              vlimit, args.seed + k, False,
                              args.blend, seed_nets)
        print(f"  {data_dir}: train={len(train_part)} val={len(val_part)}")
        train_all.extend(train_part)
        val_all.extend(val_part)
    print(f"loaded train={len(train_all)} val={len(val_all)} positions")

    quant_report = {}
    report = {"phases": {}, "data": {"train": len(train_all), "val": len(val_all)}}
    for phase in [int(x) for x in args.phases.split(",") if x.strip()]:
        train = [s for s in train_all if s["phase"] == phase]
        val = [s for s in val_all if s["phase"] == phase]
        out_path = os.path.join(args.out, f"{NAMES[phase]}.nnue")
        metrics = train_phase(
            phase, train, val, os.path.join(args.init, f"{NAMES[phase]}.nnue"),
            out_path, args, quant_report,
        )
        report["phases"][str(phase)] = {
            "train": len(train),
            "val": len(val),
            "best": metrics,
        }

    # The sacrifice net is not selected by the current phase function, so carry
    # the seed through untouched (rescaled to the output grid) rather than
    # training it on the wrong positions.
    feanor_seed = os.path.join(args.init, "feanor.nnue")
    feanor_out = os.path.join(args.out, "feanor.nnue")
    if os.path.abspath(feanor_seed) != os.path.abspath(feanor_out):
        seed_int = parse(feanor_seed)
        write(feanor_out, to_int(to_float(seed_int, args.init_scale), args.ft_scale))

    report["quantisation"] = quant_report
    report["args"] = vars(args)
    with open(os.path.join(args.out, "train_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
