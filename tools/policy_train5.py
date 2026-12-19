#!/usr/bin/env python3
"""Vectorised trainer for the distilled move-prior head (lc0 teacher).

`policy_train4.py` does one Python loop per position per epoch, which caps the
usable dataset at a few thousand positions (~1.8 ms/position/epoch). This
version flattens the sparse features once and then runs each epoch as
numpy gather / reduceat / bincount, which is ~100x faster, so the head can be
trained on 100k+ positions where its accuracy actually lives.

Same features (`policy_train4.featurise4`) and same targets (lc0 prior
distribution, softmax cross-entropy), so results stay comparable.

Usage:
  .venv/bin/python tools/policy_train5.py \
      --priors tools/data/lc0_priors_4005.jsonl \
      --out tools/data/policy_v5.json --epochs 30
"""
import argparse
import json
import random

import chess
import numpy as np

from policy_train4 import featurise4, NFEAT4
from policy_train6 import Ctx as V6Ctx, NFEAT6


# Feature sets: each maps a board to a per-move featuriser. v6 needs per-node
# context, so it must be built once per position rather than per move.
def make_v4(board):
    return lambda m: featurise4(board, m)


def make_v6(board):
    ctx = V6Ctx(board)
    return lambda m: ctx.features(board, m)


SPECS = {
    "v4": (NFEAT4, make_v4),
    "v6": (NFEAT6, make_v6),
}


def load_priors(paths, sf_best=None):
    """Read label files; keep positions whose FEN has SF labels when given."""
    rows = []
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            fen = r.get("fen")
            pri = r.get("priors") or {}
            if not fen or not pri:
                continue
            if sf_best is not None and fen not in sf_best:
                continue
            rows.append((fen, pri))
    return rows


def load_sf_best(path):
    best = {}
    for line in open(path):
        r = json.loads(line)
        fen = chess.Board(r["fen"]).fen()
        if r.get("moves"):
            best[fen] = r["moves"][0]["uci"]
    return best


def build(rows, seed=7, shuffle=True, features="v4"):
    """Flatten to sparse arrays: flat feature idx, move offsets, legal counts."""
    nfeat, maker = SPECS[features]
    idxs, move_off, pos_move_cnt = [], [0], []
    targets, bests = [], []
    fens = []
    for fen, pri in rows:
        board = chess.Board(fen)
        if not board.is_valid():
            continue
        legal = list(board.legal_moves)
        if not legal:
            continue
        feat_of = maker(board)
        p = np.array([pri.get(m.uci(), 0.0) for m in legal], dtype=np.float32)
        s = float(p.sum())
        if s <= 0:
            continue
        p /= s
        for m in legal:
            idxs.extend(feat_of(m))
            move_off.append(len(idxs))
        targets.append(p)
        bests.append(int(np.argmax(p)))
        pos_move_cnt.append(len(legal))
        fens.append(fen)

    move_off = np.array(move_off, dtype=np.int64)
    data = {
        "flat": np.array(idxs, dtype=np.int32),
        "move_off": move_off,
        "nnz": np.diff(move_off),
        "pos_off": np.concatenate(([0], np.cumsum(pos_move_cnt))).astype(np.int64),
        "targets": np.concatenate(targets) if targets else np.zeros(0, np.float32),
        "best": np.array(bests, dtype=np.int32),
        "fens": fens,
    }
    if shuffle:
        rng = random.Random(seed)
        order = list(range(len(fens)))
        rng.shuffle(order)
        data = subset(data, order)
    return data


def subset(d, pos_order):
    """Reorder positions (with their ragged move blocks) by `pos_order`."""
    if not len(pos_order):
        return {
            "flat": np.zeros(0, np.int32), "move_off": np.zeros(1, np.int64),
            "nnz": np.zeros(0, np.int64), "pos_off": np.zeros(1, np.int64),
            "targets": np.zeros(0, np.float32), "best": np.zeros(0, np.int32),
            "fens": [],
        }
    flat_parts, tgt_parts, nnz_parts, counts = [], [], [], []
    for p in pos_order:
        a, b = int(d["pos_off"][p]), int(d["pos_off"][p + 1])
        fa, fb = int(d["move_off"][a]), int(d["move_off"][b])
        flat_parts.append(d["flat"][fa:fb])
        tgt_parts.append(d["targets"][a:b])
        nnz_parts.append(d["nnz"][a:b])
        counts.append(b - a)
    counts = np.array(counts, dtype=np.int64)
    nnz = np.concatenate(nnz_parts)
    return {
        "flat": np.concatenate(flat_parts),
        "move_off": np.concatenate(([0], np.cumsum(nnz))).astype(np.int64),
        "nnz": nnz,
        "pos_off": np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        "targets": np.concatenate(tgt_parts),
        "best": np.asarray(d["best"])[pos_order],
        "fens": [d["fens"][p] for p in pos_order],
    }


def softmax_rows(logits, sizes):
    """Row softmax over ragged move blocks."""
    out = np.empty_like(logits)
    start = 0
    for n in sizes:
        block = logits[start:start + n]
        e = np.exp(block - block.max())
        out[start:start + n] = e / e.sum()
        start += n
    return out


def gather_batch(d, pts):
    """Collect an arbitrary set of positions into one contiguous ragged block."""
    counts = np.diff(d["pos_off"])[pts]
    flat_parts, tgt_parts, nnz_parts = [], [], []
    for p in pts:
        a, b = int(d["pos_off"][p]), int(d["pos_off"][p + 1])
        fa, fb = int(d["move_off"][a]), int(d["move_off"][b])
        flat_parts.append(d["flat"][fa:fb])
        tgt_parts.append(d["targets"][a:b])
        nnz_parts.append(d["nnz"][a:b])
    return {
        "flat": np.concatenate(flat_parts),
        "nnz": np.concatenate(nnz_parts),
        "targets": np.concatenate(tgt_parts),
        "counts": counts,
    }


def logits_of(w, flat, nnz):
    """Per-move logits: w.sums grouped by move (nnz[i] features for move i)."""
    move_off = np.concatenate(([0], np.cumsum(nnz)))
    vals = w[flat]
    return np.add.reduceat(vals, move_off[:-1]), flat, move_off


def logits_for(w, d, move_lo, move_hi):
    """Per-move logits over a contiguous move range of `d`."""
    fa = int(d["move_off"][move_lo])
    fb = int(d["move_off"][move_hi])
    flat = d["flat"][fa:fb]
    starts = d["move_off"][move_lo:move_hi] - fa
    return np.add.reduceat(w[flat], starts), flat, starts


def train(d, epochs, lr, batch_pos=64, seed=7, warm=None, verbose=True,
          lr_decay=0.5, clip=5.0, nfeat=NFEAT4):
    """Minibatch SGD on softmax CE against the teacher distribution."""
    rng = np.random.default_rng(seed)
    w = np.zeros(nfeat, np.float64) if warm is None else np.array(warm, np.float64)
    npos = len(d["pos_off"]) - 1
    order = np.arange(npos)
    for ep in range(epochs):
        rng.shuffle(order)
        cur_lr = lr * (lr_decay ** ep) if lr_decay < 1.0 else lr
        total_ce, npos_done = 0.0, 0
        for s in range(0, npos, batch_pos):
            pts = order[s:s + batch_pos]
            b = gather_batch(d, pts)
            logits, flat, move_off = logits_of(w, b["flat"], b["nnz"])
            q = softmax_rows(logits, b["counts"])
            p = b["targets"]
            # per-position CE: p sums to 1 for each position in the batch
            total_ce += float(-np.sum(p * np.log(np.maximum(q, 1e-12))))
            npos_done += len(pts)
            delta = q - p
            rep = np.repeat(delta, b["nnz"])
            grad = np.bincount(flat, weights=rep, minlength=nfeat) / len(pts)
            # Guard the rare exploding feature (a square/piece index shared by
            # most moves in a batch); clip the *norm*, not entries, so
            # direction is preserved.
            n = float(np.sqrt(np.dot(grad, grad)))
            if n > clip:
                grad *= clip / n
            w -= cur_lr * grad
        if verbose:
            print(f"epoch {ep + 1}: mean CE {total_ce / max(npos_done, 1):.5f} "
                  f"(lr {cur_lr:.3f})", flush=True)
    return w


def evaluate(w, d, label):
    logits, _, _ = logits_for(w, d, 0, len(d["targets"]))
    sizes = np.diff(d["pos_off"])
    ranks, agree = [], 0
    start = 0
    for n, best in zip(sizes, d["best"]):
        block = logits[start:start + n]
        start += n
        o = np.argsort(-block, kind="stable")
        rank = int(np.where(o == best)[0][0]) + 1
        ranks.append(rank)
        agree += int(o[0] == best)
    r = np.array(ranks)
    print(f"{label}: n={len(r)} top1={(r == 1).mean():.3f} mean_rank={r.mean():.2f} "
          f"mrr={(1 / r).mean():.3f} matches_teacher_top={agree / max(len(r), 1):.3f}",
          flush=True)
    return r


def sf_metrics(w, d, sf_best, label):
    """Rank Stockfish's best move using our prior (independent of lc0 target)."""
    logits, _, _ = logits_for(w, d, 0, len(d["targets"]))
    sizes = np.diff(d["pos_off"])
    ranks = []
    start = 0
    for n, fen in zip(sizes, d["fens"]):
        block = logits[start:start + n]
        start += n
        ucis = []
        board = chess.Board(fen)
        for m in board.legal_moves:
            ucis.append(m.uci())
        want = sf_best.get(fen)
        if want not in ucis:
            continue
        o = np.argsort(-block, kind="stable")
        ranks.append(int(np.where(o == ucis.index(want))[0][0]) + 1)
    if not ranks:
        return
    r = np.array(ranks)
    print(f"{label} (vs SF best): n={len(r)} top1={(r == 1).mean():.3f} "
          f"mean_rank={r.mean():.2f} mrr={(1 / r).mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", nargs="+", required=True)
    ap.add_argument("--sf", default="", help="SF label file (evaluation + holdout check)")
    ap.add_argument("--out", default="tools/data/policy_v5.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-decay", type=float, default=0.5,
                    help="per-epoch lr multiplier; 1.0 = constant")
    ap.add_argument("--clip", type=float, default=5.0,
                    help="gradient-norm clip (0 disables)")
    ap.add_argument("--features", default="v4", choices=sorted(SPECS),
                    help="feature set (v4 = in engine today, v6 = + context)")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--exclude-fens", default="",
                    help="FEN list kept out of training (evaluation holdout)")
    ap.add_argument("--threads", type=int, default=1,
                    help="numpy BLAS threads; keep at 1 while matches run")
    args = ap.parse_args()

    sf_best = load_sf_best(args.sf) if args.sf else None
    rows = load_priors(args.priors)
    if args.exclude_fens:
        keep_out = {chess.Board(l.strip()).fen() for l in open(args.exclude_fens) if l.strip()}
        before = len(rows)
        rows = [(f, p) for f, p in rows if f not in keep_out]
        print(f"excluded {before - len(rows)} holdout positions", flush=True)
    print(f"labelled positions: {len(rows)}", flush=True)
    nfeat, _ = SPECS[args.features]
    data = build(rows, seed=7, features=args.features)
    npos = len(data["pos_off"]) - 1
    n_hold = int(npos * args.holdout)
    hold = subset(dict(data), list(range(n_hold)))
    tr = subset(dict(data), list(range(n_hold, npos)))
    print(f"train {len(tr['pos_off']) - 1} holdout {len(hold['pos_off']) - 1} "
          f"features {nfeat} nnz {len(data['flat'])}", flush=True)

    w = train(tr, args.epochs, args.lr, args.batch, nfeat=nfeat,
              lr_decay=args.lr_decay, clip=args.clip)
    evaluate(w, hold, "holdout")
    evaluate(w, tr, "train")
    if sf_best:
        sf_metrics(w, hold, sf_best, "holdout")

    wi = np.clip(np.round(w * 1000), -32767, 32767).astype(int).tolist()
    json.dump({"nfeat": nfeat, "scale": 1000, "weights": wi},
              open(args.out, "w"))
    print(f"wrote {args.out} ({len(wi)} weights)", flush=True)


if __name__ == "__main__":
    main()
