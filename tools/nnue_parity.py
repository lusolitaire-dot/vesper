#!/usr/bin/env python3
"""Rust/Python NNUE parity check.

Generates a deterministic random net, evaluates a set of FENs with the Python
reference, then asks the Rust engine (`nnueeval`) for the same positions and
compares every value exactly.

    ./target/release/tempest build first:
        cargo build --release
        .venv/bin/python tools/nnue_parity.py
"""

import subprocess
import sys
import tempfile

import chess

from nnue import Net, random_net

FENS = [
    chess.STARTING_FEN,
    "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "4k3/8/8/8/8/8/8/4K2R b K - 0 1",
    "r1bqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
]


def main():
    engine = sys.argv[1] if len(sys.argv) > 1 else "./target/release/tempest"
    net = random_net(seed=1234)
    with tempfile.NamedTemporaryFile(suffix=".nnue", delete=False) as f:
        path = f.name
    net.save(path)
    # Reload through the blob path so serialisation bugs are covered too.
    net = Net.load(path)

    expected = [net.evaluate(chess.Board(fen)) for fen in FENS]

    p = subprocess.Popen(
        [engine],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    got = []
    try:
        p.stdin.write("uci\n")
        while "uciok" not in p.stdout.readline():
            pass
        p.stdin.write(f"setoption name EvalFile value {path}\n")
        p.stdin.write("isready\n")
        while "readyok" not in p.stdout.readline():
            pass
        for fen in FENS:
            p.stdin.write(f"position fen {fen}\n")
            p.stdin.write("nnueeval\n")
            while True:
                line = p.stdout.readline()
                if line.startswith("info string nnue"):
                    got.append(int(line.split()[-1]))
                    break
        p.stdin.write("quit\n")
    finally:
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()

    ok = True
    for fen, e, g in zip(FENS, expected, got):
        flag = "ok" if e == g else "MISMATCH"
        if e != g:
            ok = False
        print(f"{flag:8s} python={e:6d} rust={g:6d}  {fen}")
    print(f"\n{len(FENS)} positions, {'all match' if ok else 'FAILURES'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
