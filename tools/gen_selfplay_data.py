#!/usr/bin/env python3
"""Self-play data generator for the Version B bootstrap loop.

Each game is played by the current Patricia-seeded Tempest binary, one search
per move.  For every position we store:

    fen       position before the move
    score     the engine's final `score cp` for that search (side to move POV)
    mate      mate distance if the score was a mate score, else 0
    result    +1 win / 0 draw / -1 loss, from the side to move's POV
    finished  false when the game hit --max-plies
    phase     0 = middlegame, 1 = endgame (Patricia's material threshold)
    ply       half-move number in the game
    game      game id

Games are split by id into train/val files so positions from one game never
leak across the split.  Openings are the built-in book lines plus a couple of
seeded random development moves, which keeps repeated openings from producing
identical games.

Usage:
  .venv/bin/python tools/gen_selfplay_data.py \
      --engine tools/bin/tempest-b-patricia-2026-12-16 \
      --nets tools/runs/seed --games 500 --nodes 6000 \
      --out tools/runs/it1/data
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfplay import OPENINGS, UciEngine  # noqa: E402

MATERIAL = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300,
            chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
PHASE_BOUND = 3500


class SearchEngine(UciEngine):
    """UCI engine wrapper that keeps the last score of each search."""

    def uci_go(self, position, go_cmd):
        self.send("position " + position)
        self.send(go_cmd)
        score = None
        mate = 0
        depth = 0
        nodes = 0
        move = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} died mid-search")
            line = line.strip()
            if line.startswith("info") and " score " in line:
                toks = line.split()
                try:
                    i = toks.index("score")
                    kind, val = toks[i + 1], int(toks[i + 2])
                    if kind == "cp":
                        score, mate = val, 0
                    elif kind == "mate":
                        mate, score = val, None
                except (ValueError, IndexError):
                    pass
                for key, slot in (("depth", "depth"), ("nodes", "nodes")):
                    if key in toks:
                        try:
                            v = int(toks[toks.index(key) + 1])
                            if slot == "depth":
                                depth = v
                            else:
                                nodes = v
                        except (ValueError, IndexError):
                            pass
            if line.startswith("bestmove"):
                parts = line.split()
                move = parts[1] if len(parts) > 1 else None
                break
        return move, score, mate, depth, nodes


def phase_of(board: chess.Board) -> int:
    mat = sum(MATERIAL[p.piece_type] for p in board.piece_map().values())
    return 1 if mat < PHASE_BOUND else 0


def pick_opening(rng: random.Random, extra_plies: int) -> list[str]:
    moves = rng.choice(OPENINGS).split()
    board = chess.Board()
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
    for _ in range(extra_plies):
        legal = list(board.legal_moves)
        if not legal:
            break

        def desirability(m: chess.Move) -> int:
            piece = board.piece_at(m.from_square)
            if piece is None:
                return 0
            if board.is_castling(m):
                return 6
            if piece.piece_type in (chess.QUEEN, chess.ROOK, chess.KING):
                return 0
            if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                return 4
            if piece.piece_type == chess.PAWN:
                return 3 if chess.square_file(m.to_square) in (2, 3, 4, 5) else 1
            return 0

        weights = [desirability(m) for m in legal]
        if sum(weights) == 0:
            break
        move = rng.choices(legal, weights=weights, k=1)[0]
        board.push(move)
        moves.append(move.uci())
    return moves


def play_game(white, black, opening, nodes, max_plies, gid):
    board = chess.Board()
    moves = list(opening)
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
    white.send("ucinewgame")
    black.send("ucinewgame")

    records = []
    start = time.time()
    while not board.is_game_over(claim_draw=True) and len(moves) < max_plies:
        eng = white if board.turn == chess.WHITE else black
        pos_cmd = "startpos moves " + " ".join(moves) if moves else "startpos"
        mv, score, mate, depth, node_count = eng.uci_go(pos_cmd, f"go nodes {nodes}")
        if not mv or mv == "0000":
            break
        try:
            move = chess.Move.from_uci(mv)
        except ValueError:
            raise RuntimeError(f"{eng.name} returned malformed move {mv!r}")
        if move not in board.legal_moves:
            raise RuntimeError(f"{eng.name} played illegal {mv} in {board.fen()}")
        records.append(
            {
                "fen": board.fen(),
                "score": score,
                "mate": mate,
                "depth": depth,
                "nodes": node_count,
                "phase": phase_of(board),
                "ply": len(moves),
                "turn": "w" if board.turn == chess.WHITE else "b",
                "game": gid,
            }
        )
        board.push(move)
        moves.append(mv)

    if board.is_checkmate():
        white_result = 1 if not board.turn == chess.WHITE else -1
    elif board.is_game_over(claim_draw=True):
        white_result = 0
    else:
        white_result = None

    finished = white_result is not None
    for rec in records:
        turn_white = rec.pop("turn") == "w"
        if finished:
            rec["result"] = white_result if turn_white else -white_result
        else:
            rec["result"] = None
        rec["finished"] = finished
        # The depth/nodes fields are diagnostic only; drop them from training
        # rows to keep the files small.
        rec.pop("depth", None)
        rec.pop("nodes", None)
    return white_result, moves, board, records, time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="tools/bin/tempest-b-patricia-2026-12-16")
    ap.add_argument("--nets", default="tools/runs/seed",
                    help="Patricia net directory loaded through EvalFile")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--nodes", type=int, default=6000)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--extra-opening-plies", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=10,
                    help="every Nth game goes to the validation split")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", default="tools/runs/iter1/data")
    ap.add_argument("--pgn", default=None)
    ap.add_argument("--engine-opt", action="append", default=[])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.out, "train.jsonl")
    val_path = os.path.join(args.out, "val.jsonl")
    pgn_path = args.pgn or os.path.join(args.out, "games.pgn")

    opts = [f"name EvalFile value {args.nets}"] + args.engine_opt
    white = SearchEngine(args.engine, "W", args.hash, opts)
    black = SearchEngine(args.engine, "B", args.hash, opts)
    # The engine applies Threads at search time; set it once per process.
    if args.threads != 1:
        white.send(f"setoption name Threads value {args.threads}")
        black.send(f"setoption name Threads value {args.threads}")

    train = open(train_path, "w")
    val = open(val_path, "w")
    pgn = open(pgn_path, "w")
    t0 = time.time()
    counts = {"train": 0, "val": 0, "finished": 0, "unfinished": 0}
    try:
        for gid in range(args.games):
            opening = pick_opening(rng, args.extra_opening_plies)
            result, moves, board, records, dt = play_game(
                white, black, opening, args.nodes, args.max_plies, gid
            )
            is_val = args.val_every > 0 and gid % args.val_every == args.val_every - 1
            out = val if is_val else train
            for rec in records:
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            counts["val" if is_val else "train"] += len(records)
            counts["finished" if result is not None else "unfinished"] += 1

            game = chess.pgn.Game()
            node = game
            for uci in moves:
                node = node.add_variation(chess.Move.from_uci(uci))
            game.headers["Event"] = "Tempest B bootstrap"
            game.headers["White"] = "Tempest-B"
            game.headers["Black"] = "Tempest-B"
            game.headers["Result"] = ("*" if result is None
                                      else "1-0" if result == 1
                                      else "0-1" if result == -1 else "1/2-1/2")
            game.headers["Opening"] = " ".join(opening)
            game.headers["GameId"] = str(gid)
            print(game, file=pgn)
            pgn.flush()

            shown = "*" if result is None else ("1-0" if result == 1 else "0-1" if result == -1 else "draw")
            print(
                f"game {gid + 1}/{args.games}: {shown} in {len(moves)} plies, "
                f"{len(records)} positions, {dt:.1f}s; "
                f"train={counts['train']} val={counts['val']}",
                flush=True,
            )
    finally:
        white.close()
        black.close()
        train.close()
        val.close()
        pgn.close()

    meta = {
        "engine": args.engine,
        "nets": args.nets,
        "games": args.games,
        "nodes": args.nodes,
        "seed": args.seed,
        "positions": counts,
        "elapsed_s": time.time() - t0,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"wrote {train_path} and {val_path}")


if __name__ == "__main__":
    main()
