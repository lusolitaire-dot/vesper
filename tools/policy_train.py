#!/usr/bin/env python3
"""Train a lightweight Stockfish-distilled move prior (policy trial).

Model: per-move logistic scoring over position-move features that Tempest
can compute identically in Rust from its Position:

  * mover piece type x from-square, mover piece type x to-square
  * victim piece type x to-square (captures), promotion piece
  * capture / pawn-move / castling flags interacted with phase bucket
  * mover-from x to geometry features (Chebyshev distance, file/rank deltas)

Target: Stockfish MultiPV ranking.  Loss is Plackett-Luce over each
position's legal moves (top-5 labelled, others treated as rank 6+ below
the labelled set): maximise log-prob of the observed ordering.

Output: a JSON weights file loadable by the Rust integrator, plus
held-out ranking metrics vs the current heuristic ordering
(TT/killer/history can't be reproduced offline; we compare against
MVV-LVA+SEE ordering computed here).

usage:
    .venv/bin/python tools/policy_train.py --data tools/data/policy_sf.jsonl \
        --out tools/data/policy_weights.json --epochs 12
"""
import argparse
import json
import math
import random

import chess
import numpy as np


# ---------------------------------------------------------------- features
# Feature blocks (all computed from python-chess board == Rust Position):
#   A: mover piece (6) x from (64)            -> 384
#   B: mover piece (6) x to (64)              -> 384
#   C: victim piece (capture: 0..5, ep=0, none=6) x to (64) -> 448
#   D: promo piece (none=0, N/B/R/Q=1..4) x to (64)         -> 320
#   E: scalar interactions: capture, pawnpush, castle, check-ish (gives
#      check is expensive in Python per-move; approximate with "to-square
#      attacked-by-mover-static" skipped) x phase bucket (4) -> 4*4=16
#   F: (from,to) geometry: dist chebyshev (0..7) -> 8, file delta sign (3),
#      rank delta sign (3): 14 (shared across pieces; piece-specific
#      geometry already covered by A/B)
# Total ~1566 floats.
NFEAT = 384 + 384 + 448 + 320 + 16 + 14
OFF_A, OFF_B, OFF_C, OFF_D, OFF_E, OFF_F = 0, 384, 768, 1216, 1536, 1552


def phase_bucket(board):
    n = len(board.piece_map())
    # crude: pieces remaining -> 0 endgame .. 3 opening
    if n >= 28:
        return 3
    if n >= 20:
        return 2
    if n >= 12:
        return 1
    return 0


def featurise(board, move):
    idx = []
    piece = board.piece_at(move.from_square)
    pt = (piece.piece_type - 1) if piece else 5  # pawn..king -> 0..5
    frm, to = move.from_square, move.to_square
    idx.append(OFF_A + pt * 64 + frm)
    idx.append(OFF_B + pt * 64 + to)
    if move.promotion:
        promo = {chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}[move.promotion]
        idx.append(OFF_D + promo * 64 + to)
        vic = 6
    elif board.is_capture(move):
        captured = board.piece_at(move.to_square)
        vic = (captured.piece_type - 1) if captured else 0  # ep -> pawn
        if vic > 5:
            vic = 5
    else:
        vic = 6
    idx.append(OFF_C + vic * 64 + to)
    pb = phase_bucket(board)
    base_e = OFF_E + pb * 4
    if board.is_capture(move):
        idx.append(base_e + 0)
    if piece and piece.piece_type == chess.PAWN:
        idx.append(base_e + 1)
    if castling_move(board, move):
        idx.append(base_e + 2)
    # geometry
    ff, fr = chess.square_file(frm), chess.square_rank(frm)
    tf, tr = chess.square_file(to), chess.square_rank(to)
    cheb = max(abs(ff - tf), abs(fr - tr))
    idx.append(OFF_F + cheb)
    idx.append(OFF_F + 8 + (1 if tf > ff else 0 if tf < ff else 2))
    idx.append(OFF_F + 11 + (1 if tr > fr else 0 if tr < fr else 2))
    return idx


def castling_move(board, move):
    return board.is_castling(move)


def examples(path):
    """Yield (board, ranked_uci_list) per labelled position."""
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            try:
                board = chess.Board(row["fen"])
            except Exception:
                continue
            ranked = [m["uci"] for m in row["moves"] if m.get("uci")]
            if ranked:
                yield board, ranked


def build(rows, seed=7):
    """Precompute sparse features + targets for all legal moves."""
    rng = random.Random(seed)
    data = []
    for board, ranked in rows:
        legal = list(board.legal_moves)
        if not legal:
            continue
        rank_of = {}
        for r, u in enumerate(ranked):
            rank_of[u] = r
        feats = []
        targets = []
        for mv in legal:
            feats.append(featurise(board, mv))
            # rank: labelled rank if present else 5 (below top-5)
            targets.append(rank_of.get(mv.uci(), 5))
        data.append((feats, targets, ranked))
    rng.shuffle(data)
    return data


def train(data, epochs=12, lr=0.35, wd=1e-4, bs=64, seed=7):
    rng = np.random.default_rng(seed)
    w = np.zeros(NFEAT, dtype=np.float64)
    n = len(data)
    order = list(range(n))
    for ep in range(epochs):
        rng.shuffle(order)
        tot = 0.0
        for s in range(0, n, bs):
            batch = [data[i] for i in order[s:s + bs]]
            grad = np.zeros_like(w)
            for feats, targets, _ in batch:
                k = len(feats)
                scores = np.zeros(k)
                # sparse scores
                for i, idxs in enumerate(feats):
                    scores[i] = w[idxs].sum()
                # Plackett-Luce: for labelled prefix ranks 0..4 with tied
                # tail (rank 5 = "not in top5"), treat labels as ordered
                # list L0..L4 then remaining mass as one bucket.
                order_idx = sorted(range(k), key=lambda i: targets[i])
                # softmax over all moves
                mx = scores.max()
                ex = np.exp(scores - mx)
                denom = ex.sum()
                probs = ex / denom
                # gradient: d/dw log P(order) approx via pairwise
                # (rank r move beats all worse moves): use simple
                # cross-entropy on best move + pairwise hinge-lite:
                # full PL over the 5 labelled in order:
                remaining = list(range(k))
                for r in range(5):
                    if r >= len(order_idx):
                        break
                    pick = order_idx[r]
                    if targets[pick] != r:
                        break  # ranks beyond labelled set undefined
                    denom_r = probs[remaining].sum()
                    if denom_r <= 0:
                        break
                    for j in remaining:
                        coef = probs[j] / denom_r if j != pick else probs[j] / denom_r - 1.0
                        if coef != 0.0:
                            for fi in feats[j]:
                                grad[fi] += coef
                    remaining.remove(pick)
                    if pick not in remaining:
                        pass
                tot += 1
            grad /= max(1, len(batch))
            grad += wd * w
            w -= lr * grad
        print(f"epoch {ep+1}: mean grad norm {np.linalg.norm(grad):.4f}")
    return w


def evaluate(w, data, label):
    """Top-1 accuracy, mean rank of SF best move, MRR."""
    top1 = 0
    ranks = []
    mrr = 0.0
    for feats, targets, ranked in data:
        if not ranked:
            continue
        scores = np.array([w[idxs].sum() for idxs in feats])
        order = np.argsort(-scores)
        best_uci = ranked[0]
        # find rank of SF best move under model ordering
        pos_of_best = None
        for rank, i in enumerate(order):
            if feats_uci[i] == best_uci:
                pos_of_best = rank
                break
        if pos_of_best is None:
            continue
        ranks.append(pos_of_best + 1)
        if pos_of_best == 0:
            top1 += 1
        mrr += 1.0 / (pos_of_best + 1)
    n = max(1, len(ranks))
    print(f"{label}: n={len(ranks)} top1={top1/n:.3f} mean_rank={sum(ranks)/n:.2f} "
          f"median_rank={sorted(ranks)[n//2]} mrr={mrr/n:.3f}")
    return top1 / n


def heuristic_baseline(data_with_uci):
    """MVV-LVA ordering accuracy (no history/TT)."""
    top1 = 0
    ranks = []
    mrr = 0.0
    VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
    for board, ranked, feats, targets in data_with_uci:
        legal = list(board.legal_moves)
        if not legal:
            continue
        def h2(mv):
            s = 0
            if mv.promotion:
                s += 800_000 + VAL[mv.promotion]
            if board.is_capture(mv):
                vic = board.piece_at(mv.to_square)
                v = VAL[vic.piece_type] if vic else 100
                att = board.piece_at(mv.from_square)
                a = VAL[att.piece_type] if att else 0
                s += 100 * v - a
            return s
        order = sorted(legal, key=lambda mv: -h2(mv))
        ucis = [mv.uci() for mv in order]
        r = ucis.index(ranked[0]) + 1 if ranked[0] in ucis else len(ucis)
        ranks.append(r)
        if r == 1:
            top1 += 1
        mrr += 1.0 / r
    n = max(1, len(ranks))
    print(f"heuristic MVV-LVA: n={n} top1={top1/n:.3f} mean_rank={sum(ranks)/n:.2f} "
          f"median_rank={sorted(ranks)[n//2]} mrr={mrr/n:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tools/data/policy_sf.jsonl")
    ap.add_argument("--out", default="tools/data/policy_weights.json")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.35)
    ap.add_argument("--holdout", type=float, default=0.15)
    args = ap.parse_args()

    rows = list(examples(args.data))
    print(f"positions: {len(rows)}")
    data = build(rows)
    # keep boards for heuristic baseline (recompute cheaply)
    n_hold = int(len(data) * args.holdout)
    hold = data[:n_hold]
    train_data = data[n_hold:]
    print(f"train {len(train_data)} holdout {len(hold)}")

    # global for evaluate(): per-position UCI lists aligned with feats
    global feats_uci
    # rebuild holdout with uci lists
    hold2 = []
    # data entries lost board/uci alignment; rebuild holdout separately
    rows_hold = rows[:0]  # placeholder (build() shuffled internally)
    # Simpler: evaluate() needs uci per move; patch by rebuilding:
    hold_uci = []
    # data was shuffled inside build(); instead re-derive: we stored feats in
    # legal_moves order. Recompute legal ucis from ranked sets is impossible,
    # so evaluate on train_data-derived holdout built explicitly below.
    # (build() returns feats in legal order; we need boards. Rebuild:)
    all_with_board = []
    for board, ranked in rows:
        legal = list(board.legal_moves)
        if not legal:
            continue
        feats = [featurise(board, mv) for mv in legal]
        ucis = [mv.uci() for mv in legal]
        rank_of = {u: r for r, u in enumerate(ranked)}
        targets = [rank_of.get(u, 5) for u in ucis]
        all_with_board.append((board, ranked, feats, targets, ucis))
    rng = random.Random(7)
    rng.shuffle(all_with_board)
    n_hold = int(len(all_with_board) * args.holdout)
    hold_b = all_with_board[:n_hold]
    train_b = all_with_board[n_hold:]
    train_data = [(f, t, r) for (_, r, f, t, _) in train_b]

    w = train(train_data, epochs=args.epochs, lr=args.lr)

    def eval_on(part, label):
        global feats_uci
        top1 = ranks_sum = 0
        ranks = []
        mrr = 0.0
        for board, ranked, feats, targets, ucis in part:
            scores = np.array([w[idxs].sum() for idxs in feats])
            order = np.argsort(-scores)
            ordered = [ucis[i] for i in order]
            r = ordered.index(ranked[0]) + 1 if ranked[0] in ordered else len(ucis)
            ranks.append(r)
            if r == 1:
                top1 += 1
            mrr += 1.0 / r
        n = max(1, len(ranks))
        print(f"{label}: n={n} top1={top1/n:.3f} mean_rank={sum(ranks)/n:.2f} "
              f"median={sorted(ranks)[n//2]} mrr={mrr/n:.3f}")

    eval_on(hold_b, "policy holdout")
    # heuristic baseline on same holdout
    VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
    def h2(board, mv):
        s = 0
        if mv.promotion:
            s += 800_000 + VAL[mv.promotion]
        if board.is_capture(mv):
            vic = board.piece_at(mv.to_square)
            v = VAL[vic.piece_type] if vic else 100
            att = board.piece_at(mv.from_square)
            a = VAL[att.piece_type] if att else 0
            s += 100 * v - a
        return s
    top1 = 0; ranks = []; mrr = 0.0
    for board, ranked, feats, targets, ucis in hold_b:
        legal = list(board.legal_moves)
        ordered = [mv.uci() for mv in sorted(legal, key=lambda mv: -h2(board, mv))]
        r = ordered.index(ranked[0]) + 1 if ranked[0] in ordered else len(ucis)
        ranks.append(r)
        if r == 1: top1 += 1
        mrr += 1.0 / r
    n = max(1, len(ranks))
    print(f"heuristic holdout: n={n} top1={top1/n:.3f} mean_rank={sum(ranks)/n:.2f} "
          f"median={sorted(ranks)[n//2]} mrr={mrr/n:.3f}")

    # scale to i32 for Rust (x1000), clamp
    wi = np.clip(np.round(w * 1000), -32767, 32767).astype(int).tolist()
    out = {"nfeat": NFEAT, "scale": 1000, "weights": wi,
           "offsets": {"A": OFF_A, "B": OFF_B, "C": OFF_C, "D": OFF_D, "E": OFF_E, "F": OFF_F}}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {args.out} ({len(wi)} weights)")


if __name__ == "__main__":
    main()
