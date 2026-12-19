#!/usr/bin/env python3
"""Engine-vs-engine games with independent legality checking.

Every move an engine returns is validated by python-chess before it is played,
so an engine that emits an illegal move fails loudly instead of quietly
producing nonsense. Doubles as the smoke test for `tempo` and, later, as the
match harness for stage 1.

usage:
    python tools/selfplay.py --games 2 --movetime 100
    python tools/selfplay.py --games 10 --movetime 200 --black stockfish
"""

import argparse
import sys
import time

import chess
import chess.pgn


OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4",
    "e2e4 c7c5 b1c3 b8c6 g2g3",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5",
    "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5",
    "g1f3 d7d5 g2g3 g8f6 f1g2",
    "e2e4 e7e5 f2f4 e5f4 g1f3",
]


class UciEngine:
    def __init__(self, path, name=None, hash_mb=64, options=None):
        import subprocess

        self.name = name or path
        self.p = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} exited during handshake")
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
        try:
            self.p.stdin.write(cmd + "\n")
            self.p.stdin.flush()
        except BrokenPipeError:
            raise RuntimeError(f"{self.name} closed its input")

    def bestmove(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} died mid-search")
            line = line.strip()
            if line.startswith("bestmove"):
                return line.split()[1]

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def play_game(white, black, go_white, go_black, max_plies, verbose=False, opening=None):
    board = chess.Board()
    white.send("ucinewgame")
    black.send("ucinewgame")
    moves = []
    for mv in (opening or "").split():
        board.push(chess.Move.from_uci(mv))
        moves.append(mv)
    while not board.is_game_over(claim_draw=False) and len(moves) < max_plies:
        eng = white if board.turn == chess.WHITE else black
        go_cmd = go_white if board.turn == chess.WHITE else go_black
        pos = "startpos moves " + " ".join(moves) if moves else "startpos"
        eng.send(f"position {pos}")
        eng.send(go_cmd)
        mv = eng.bestmove()
        if mv == "0000" or mv is None:
            raise RuntimeError(f"{eng.name} returned no move in {board.fen()}")
        try:
            move = chess.Move.from_uci(mv)
        except ValueError:
            raise RuntimeError(f"{eng.name} returned malformed move {mv!r}")
        if move not in board.legal_moves:
            raise RuntimeError(
                f"{eng.name} played ILLEGAL move {mv} in {board.fen()}"
            )
        board.push(move)
        moves.append(mv)
        if verbose:
            print(f"{len(moves):3d}. {mv}", flush=True)

    if board.is_checkmate():
        result = "0-1" if board.turn == chess.WHITE else "1-0"
    elif board.is_game_over(claim_draw=True):
        result = "1/2-1/2"
    else:
        result = "*"
    return result, moves, board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--white", default="./target/release/tempest")
    ap.add_argument("--black", default="./target/release/tempest")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--movetime", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=0, help="fixed nodes per move, overrides movetime")
    ap.add_argument("--a-nodes", type=int, default=0,
                    help="fixed nodes for engine A only (overrides --nodes)")
    ap.add_argument("--b-nodes", type=int, default=0,
                    help="fixed nodes for engine B only (overrides --nodes)")
    ap.add_argument("--depth", type=int, default=0, help="fixed depth per move, overrides movetime")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--pgn", default=None)
    ap.add_argument("--name", default=None, help="optional label for this match run")
    ap.add_argument("--sprt-elo1", type=float, default=0.0, help="if > 0, compute SPRT LLR for [0, sprt_elo1]")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--white-opt", action="append", default=[],
                    help='extra UCI option for white, e.g. "name EvalFile value net.bin"')
    ap.add_argument("--black-opt", action="append", default=[],
                    help='extra UCI option for black')
    ap.add_argument("--white-name", default=None, help="PGN White tag")
    ap.add_argument("--black-name", default=None, help="PGN Black tag")
    ap.add_argument("--openings", default=None,
                    help="file of UCI opening lines, one per line (instead of built-ins)")
    ap.add_argument("--a-go", default=None, help='raw go command for A, e.g. "go movetime 30"')
    ap.add_argument("--b-go", default=None, help='raw go command for B, e.g. "go nodes 5000"')
    ap.add_argument("--unfinished-draw", action="store_true",
                    help="score games stopped at --max-plies as draws instead of "
                         "counting them as losses for A (they are not losses)")
    args = ap.parse_args()

    if args.a_go or args.b_go:
        go_a = args.a_go or f"go movetime {args.movetime}"
        go_b = args.b_go or f"go movetime {args.movetime}"
        mode_str = f"A: {go_a[3:]}  B: {go_b[3:]}"
    elif args.nodes or args.a_nodes or args.b_nodes:
        a_nodes = args.a_nodes or args.nodes
        b_nodes = args.b_nodes or args.nodes
        go_a = f"go nodes {a_nodes}"
        go_b = f"go nodes {b_nodes}"
        if a_nodes == b_nodes:
            mode_str = f"nodes={a_nodes}"
        else:
            mode_str = f"nodes A={a_nodes} B={b_nodes}"
    elif args.depth:
        args.go_cmd = f"go depth {args.depth}"
        go_a = go_b = args.go_cmd
        mode_str = f"depth={args.depth}"
    else:
        args.go_cmd = f"go movetime {args.movetime}"
        go_a = go_b = args.go_cmd
        mode_str = f"movetime={args.movetime}ms"

    white = UciEngine(args.white, "A", args.hash, args.white_opt)
    black = UciEngine(args.black, "B", args.hash, args.black_opt)
    openings = OPENINGS
    if args.openings:
        with open(args.openings) as f:
            openings = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        if not openings:
            raise RuntimeError(f"no openings in {args.openings}")
    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "*": 0}
    score_a = 0.0  # from the perspective of the --white engine
    pgns = []
    t0 = time.time()

    try:
        for g in range(args.games):
            a_is_white = g % 2 == 0
            opening = openings[(g // 2) % len(openings)]
            w, b = (white, black) if a_is_white else (black, white)
            gw, gb = (go_a, go_b) if a_is_white else (go_b, go_a)
            result, moves, board = play_game(
                w, b, gw, gb, args.max_plies, args.verbose, opening
            )
            results[result] += 1
            if result == "1-0":
                score_a += 1.0 if a_is_white else 0.0
            elif result == "0-1":
                score_a += 0.0 if a_is_white else 1.0
            elif result == "1/2-1/2":
                score_a += 0.5
            elif result == "*" and args.unfinished_draw:
                score_a += 0.5
            print(
                f"game {g + 1}: {result} in {len(moves)} plies "
                f"(A as {'white' if a_is_white else 'black'})  score {score_a:.1f}/{g + 1}",
                flush=True,
            )
            game = chess.pgn.Game.from_board(board)
            game.headers["White"] = (args.white_name or args.white) if a_is_white else (args.black_name or args.black)
            game.headers["Black"] = (args.black_name or args.black) if a_is_white else (args.white_name or args.white)
            game.headers["Result"] = result
            pgns.append(str(game))
    finally:
        white.close()
        black.close()

    dt = time.time() - t0
    played = max(1, args.games)
    pct = 100.0 * score_a / played
    label = f"[{args.name}] " if args.name else ""
    print(f"\n{label}mode: {mode_str}  results: {results}  ({dt:.1f}s, {dt / played:.1f}s/game)")
    print(f"{label}A scored {score_a:.1f}/{args.games} ({pct:.1f}%)")

    import math

    if 0 < score_a < played:
        p = score_a / played
        elo = -400.0 * math.log10(1.0 / p - 1.0)
        se = math.sqrt(p * (1 - p) / played)
        deriv = 400.0 / (math.log(10) * p * (1 - p))
        print(
            f"Elo difference (A - B): {elo:+.0f}  "
            f"[{elo - 1.96 * deriv * se:+.0f}, {elo + 1.96 * deriv * se:+.0f}] 95% "
            f"(n={played}, unpaired openings)"
        )
    else:
        print("Elo difference: not estimable from a perfect score")
    if args.sprt_elo1 > 0 and 0 < score_a < played:
        # Logistic SPRT LLR approximation using wins/draws/losses
        p0 = 0.5
        p1 = 1.0 / (1.0 + 10.0 ** (-args.sprt_elo1 / 400.0))
        w = score_a
        l = played - score_a
        llr = w * math.log(p1 / p0) + l * math.log((1.0 - p1) / (1.0 - p0))
        print(f"SPRT [0, +{args.sprt_elo1:.0f}] LLR: {llr:+.2f} (bounds [-2.94, +2.94])")
    print(
        f"distinct openings: "
        f"{len({openings[(g // 2) % len(openings)] for g in range(played)})}"
    )
    if args.pgn:
        with open(args.pgn, "w") as f:
            f.write("\n\n".join(pgns))
        print(f"pgn written to {args.pgn}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        sys.exit(1)
