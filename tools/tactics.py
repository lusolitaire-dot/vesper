#!/usr/bin/env python3
"""Tactical benchmark: can an evaluator see the win before the clock runs out?

Two experiments, both driven through UCI with proper `bestmove` handshakes:

  solve  For every position in an EPD with `bm` annotations (default: WAC), ask
         the engine for one move at a fixed *time* (or fixed nodes) and count
         how often it plays the book move.  A move that differs from the book
         move is judged by deep Stockfish: it still counts if it keeps within
         `--judge-cp` of Stockfish's best score.  Average depth/nodes reached
         are recorded, so the "cheaper eval searches deeper" claim is checked
         directly rather than assumed.

  games  Play real games *starting from* the tactical positions, swapping the
         engines' colours on each position.  This measures who can navigate and
         convert a sharp position rather than who finds one move.

Examples
--------
  # tuned HCE (no net), 150 ms/move, judged by SF
  python tools/tactics.py solve --engine ./target/release/tempest \
      --movetime 150 --judge /opt/homebrew/bin/stockfish --label hce

  # same budget, base SF15 net
  python tools/tactics.py solve --engine ./target/release/tempest \
      --net tools/nets/nn-6877cd24400e.nnue --movetime 150 \
      --judge /opt/homebrew/bin/stockfish --label nnue

  # colour-swapped games from the first 16 tactical positions
  python tools/tactics.py games --engine ./target/release/tempest \
      --b-net tools/nets/nn-6877cd24400e.nnue --positions 16 \
      --movetime 100 --label hce-vs-nnue
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import chess

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# UCI plumbing
# --------------------------------------------------------------------------- #
class Engine:
    def __init__(self, path, name, hash_mb=64, options=None):
        self.name = name
        self.p = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{name}: died during handshake")
            if line.strip() == "uciok":
                break
        self.send(f"setoption name Hash value {hash_mb}")
        for opt in options or []:
            self.send(f"setoption {opt}")
        self.send("isready")
        while True:
            line = self.p.stdout.readline()
            if not line or line.strip() == "readyok":
                break

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def search(self, fen, go_cmd):
        """Return dict(best, depth, nodes, score) for one search."""
        self.send("ucinewgame")
        self.send("isready")
        while True:
            line = self.p.stdout.readline()
            if not line or line.strip() == "readyok":
                break
        self.send(f"position fen {fen}")
        self.send(go_cmd)

        out = {"best": None, "depth": 0, "nodes": 0, "score": None}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name}: died mid-search")
            line = line.strip()
            if line.startswith("info") and " pv " in line and "score" in line:
                toks = line.split()
                if "depth" in toks:
                    out["depth"] = int(toks[toks.index("depth") + 1])
                if "nodes" in toks:
                    out["nodes"] = int(toks[toks.index("nodes") + 1])
                i = toks.index("score")
                kind, val = toks[i + 1], toks[i + 2]
                if kind == "cp":
                    out["score"] = int(val)
                elif kind == "mate":
                    m = int(val)
                    out["score"] = (100000 - abs(m) * 1000) * (1 if m > 0 else -1)
            if line.startswith("bestmove"):
                out["best"] = line.split()[1]
                break
        return out

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=15)
        except Exception:
            self.p.kill()


# --------------------------------------------------------------------------- #
# EPD
# --------------------------------------------------------------------------- #
def load_epd(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.search(r"\bbm\s+([^;]+);", line)
            i = re.search(r'\bid\s+"([^"]+)"', line)
            if not m:
                continue
            fields = line.split()
            if len(fields) < 4:
                continue
            fen = " ".join(fields[:4]) + " 0 1"
            try:
                board = chess.Board(fen)
            except ValueError:
                continue
            bms = []
            for tok in m.group(1).split():
                try:
                    bms.append(board.parse_san(tok).uci())
                except ValueError:
                    # Some editions annotate the move before the FEN's side to
                    # move, or use a stale spelling; drop it rather than guess.
                    pass
            if not bms:
                continue
            rows.append(
                {
                    "id": i.group(1) if i else f"pos{len(rows) + 1}",
                    "fen": fen,
                    "bms": bms,
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Stockfish adjudication of a non-book move
# --------------------------------------------------------------------------- #
class Judge:
    def __init__(self, path, depth):
        self.e = Engine(path, "judge")
        self.depth = depth
        self.cache = {}

    def best(self, fen):
        key = ("best", fen)
        if key not in self.cache:
            r = self.e.search(fen, f"go depth {self.depth}")
            self.cache[key] = (r["best"], r["score"])
        return self.cache[key]

    def score_after(self, fen, move):
        key = ("after", fen, move)
        if key not in self.cache:
            r = self.e.search(f"{fen} moves {move}", f"go depth {self.depth}")
            s = r["score"]
            # The engine to move after `move` is the opponent, so flip.
            self.cache[key] = -s if s is not None else None
        return self.cache[key]

    def close(self):
        self.e.close()


# --------------------------------------------------------------------------- #
# solve
# --------------------------------------------------------------------------- #
def cmd_solve(args):
    rows = load_epd(args.epd)
    if args.limit:
        rows = rows[: args.limit]
    if args.nodes:
        go = f"go nodes {args.nodes}"
        budget = f"nodes={args.nodes}"
    elif args.depth:
        go = f"go depth {args.depth}"
        budget = f"depth={args.depth}"
    else:
        go = f"go movetime {args.movetime}"
        budget = f"movetime={args.movetime}ms"

    opts = []
    if args.net:
        opts.append(f"name EvalFile value {args.net}")
    eng = Engine(args.engine, "engine", args.hash, opts)
    judge = Judge(args.judge, args.judge_depth) if args.judge else None

    book = 0
    good = 0
    depths = []
    nodes = []
    detail = []
    t0 = time.time()
    try:
        for n, row in enumerate(rows):
            r = eng.search(row["fen"], go)
            mv = r["best"]
            solved_book = mv in row["bms"]
            if solved_book:
                book += 1
                good += 1
                loss = 0
            elif judge is not None:
                _, best_cp = judge.best(row["fen"])
                after = judge.score_after(row["fen"], mv)
                if best_cp is None or after is None:
                    loss = None
                else:
                    loss = best_cp - after
                if loss is not None and loss <= args.judge_cp:
                    good += 1
            else:
                loss = None
            if r["depth"]:
                depths.append(r["depth"])
            if r["nodes"]:
                nodes.append(r["nodes"])
            detail.append(
                {
                    "id": row["id"],
                    "fen": row["fen"],
                    "bms": row["bms"],
                    "move": mv,
                    "book": solved_book,
                    "loss": loss,
                    "depth": r["depth"],
                    "nodes": r["nodes"],
                }
            )
            if args.verbose:
                tag = "ok" if solved_book else "  "
                print(
                    f"{n + 1:3d} {row['id']:>8} {tag} {mv:>5} "
                    f"depth {r['depth']:>2} nodes {r['nodes']:>7}"
                    + ("" if loss is None else f" loss {loss:>5}"),
                    flush=True,
                )
    finally:
        eng.close()
        if judge is not None:
            judge.close()

    dt = time.time() - t0
    n = len(rows)
    label = f"[{args.label}] " if args.label else ""
    avg_depth = sum(depths) / len(depths) if depths else 0
    avg_nodes = sum(nodes) / len(nodes) if nodes else 0
    print(
        f"\n{label}{args.epd}  {budget}  n={n}  ({dt:.1f}s)\n"
        f"{label}book move {book}/{n} ({100.0 * book / n:.1f}%)  "
        f"book-or-good {good}/{n} ({100.0 * good / n:.1f}%)  "
        f"avg depth {avg_depth:.2f}  avg nodes {avg_nodes:,.0f}"
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {
                    "label": args.label,
                    "budget": budget,
                    "n": n,
                    "book": book,
                    "good": good,
                    "avg_depth": avg_depth,
                    "avg_nodes": avg_nodes,
                    "positions": detail,
                },
                f,
                indent=1,
            )
        print(f"{label}wrote {args.out}")


# --------------------------------------------------------------------------- #
# games from tactical starts
# --------------------------------------------------------------------------- #
def play_from(fen, white, black, go_white, go_black, max_plies, verbose=False):
    board = chess.Board(fen)
    white.send("ucinewgame")
    black.send("ucinewgame")
    moves = []
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        eng, go = (white, go_white) if board.turn == chess.WHITE else (black, go_black)
        # Send the full history, not just a FEN, so the engine's search sees
        # repetitions and its TT keys line up with the real game.
        if moves:
            eng.send(f"position fen {fen} moves {' '.join(moves)}")
        else:
            eng.send(f"position fen {fen}")
        eng.send(go)
        best = None
        while True:
            line = eng.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{eng.name}: died mid-game")
            if line.startswith("bestmove"):
                best = line.split()[1]
                break
        if best in (None, "0000"):
            raise RuntimeError(f"{eng.name}: no move in {board.fen()}")
        mv = chess.Move.from_uci(best)
        if mv not in board.legal_moves:
            raise RuntimeError(f"{eng.name}: illegal {best} in {board.fen()}")
        san = board.san(mv) if verbose else ""
        board.push(mv)
        moves.append(best)
        plies += 1
        if verbose:
            print(f"  {plies:3d}. {san}", flush=True)

    if board.is_checkmate():
        # side to move is mated
        return "0-1" if board.turn == chess.WHITE else "1-0", plies
    return "1/2-1/2", plies


PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}


def material_cp(board):
    s = 0
    for pt, v in PIECE_CP.items():
        s += v * (
            len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))
        )
    return s


def cmd_games(args):
    rows = load_epd(args.epd)
    if args.ids:
        want = {s.strip() for s in args.ids.split(",")}
        rows = [r for r in rows if r["id"] in want]
    if args.balanced_cp:
        rows = [
            r for r in rows
            if abs(material_cp(chess.Board(r["fen"]))) <= args.balanced_cp
        ]
    if args.positions:
        rows = rows[: args.positions]

    if args.nodes:
        go = f"go nodes {args.nodes}"
        budget = f"nodes={args.nodes}"
    else:
        go = f"go movetime {args.movetime}"
        budget = f"movetime={args.movetime}ms"

    opt_a = [f"name EvalFile value {args.a_net}"] if args.a_net else []
    opt_b = [f"name EvalFile value {args.b_net}"] if args.b_net else []
    a = Engine(args.engine, "A", args.hash, opt_a)
    b = Engine(args.engine, "B", args.hash, opt_b)

    label = f"[{args.label}] " if args.label else ""
    print(f"{label}starts: {len(rows)} tactical positions, {budget}", flush=True)
    if args.verbose:
        for r in rows:
            print(
                f"  {r['id']:>28}  material {material_cp(chess.Board(r['fen'])):+5d} cp",
                flush=True,
            )

    wins = draws = losses = 0
    score = 0.0
    details = []
    t0 = time.time()
    try:
        for pos in rows:
            stm_white = pos["fen"].split()[1] == "w"
            # Game 1: A gets the side to move; game 2: A gets the other side.
            for a_is_stm in (True, False):
                a_white = stm_white if a_is_stm else not stm_white
                w, bl = (a, b) if a_white else (b, a)
                result, plies = play_from(
                    pos["fen"], w, bl, go, go, args.max_plies, args.verbose
                )
                # result is from White's POV
                if result == "1-0":
                    s = 1.0 if a_white else 0.0
                elif result == "0-1":
                    s = 0.0 if a_white else 1.0
                else:
                    s = 0.5
                score += s
                if s == 1.0:
                    wins += 1
                elif s == 0.0:
                    losses += 1
                else:
                    draws += 1
                details.append(
                    {
                        "id": pos["id"],
                        "a_white": a_white,
                        "result": result,
                        "plies": plies,
                        "score_a": s,
                    }
                )
                if args.verbose:
                    print(
                        f"{pos['id']} A as {'white' if a_white else 'black'}: "
                        f"{result} in {plies} plies",
                        flush=True,
                    )
    finally:
        a.close()
        b.close()

    n = len(details)
    pct = 100.0 * score / n
    dt = time.time() - t0
    print(
        f"\n{label}tactical starts  {budget}  n={n} games  "
        f"({dt:.1f}s)\n{label}W/D/L {wins}/{draws}/{losses}  "
        f"A scored {score:.1f}/{n} ({pct:.1f}%)"
    )
    if 0 < score < n:
        p = score / n
        elo = -400.0 * math.log10(1.0 / p - 1.0)
        se = math.sqrt(p * (1 - p) / n)
        deriv = 400.0 / (math.log(10) * p * (1 - p))
        print(
            f"{label}Elo difference (A - B): {elo:+.0f}  "
            f"[{elo - 1.96 * deriv * se:+.0f}, {elo + 1.96 * deriv * se:+.0f}] 95%"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {
                    "label": args.label,
                    "budget": budget,
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "score": score,
                    "games": details,
                },
                f,
                indent=1,
            )
        print(f"{label}wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("--epd", default=os.path.join(HERE, "data", "wacnew.epd"))
        p.add_argument("--engine", default="./target/release/tempest")
        p.add_argument("--net", default=None, help="EvalFile for the tested engine")
        p.add_argument("--movetime", type=int, default=100)
        p.add_argument("--nodes", type=int, default=0)
        p.add_argument("--depth", type=int, default=0)
        p.add_argument("--hash", type=int, default=64)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--out", default=None)
        p.add_argument("--label", default=None)
        p.add_argument("--verbose", action="store_true")

    s = sub.add_parser("solve", help="solve-rate on annotated tactics")
    common(s)
    s.add_argument("--judge", default=None, help="Stockfish binary used to judge non-book moves")
    s.add_argument("--judge-depth", type=int, default=20)
    s.add_argument("--judge-cp", type=int, default=50)

    g = sub.add_parser("games", help="games starting from tactical positions")
    common(g)
    g.add_argument("--a-net", default=None)
    g.add_argument("--b-net", default=None)
    g.add_argument("--positions", type=int, default=16)
    g.add_argument("--ids", default=None, help="comma-separated EPD ids")
    g.add_argument("--max-plies", type=int, default=120)
    g.add_argument("--balanced-cp", type=int, default=0,
                   help="keep starts whose material is within N cp of level")

    args = ap.parse_args()
    if args.mode == "solve":
        cmd_solve(args)
    else:
        cmd_games(args)


if __name__ == "__main__":
    main()
