#!/usr/bin/env python3
"""Query Stockfish properly.

Piping `go` and `quit` into Stockfish's stdin stops the search before it starts
(Stockfish reads input during search), which makes every answer come back as
"depth 1, 0 nodes". This driver waits for `bestmove` before sending anything else.
"""
import subprocess
import sys


class Engine:
    def __init__(self, path, name="engine"):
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
                raise RuntimeError(f"{name} died during handshake")
            if line.strip() == "uciok":
                break

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def wait_bestmove(self, on_info=None):
        best = None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} died")
            line = line.strip()
            if line.startswith("info") and on_info:
                on_info(line)
            if line.startswith("bestmove"):
                best = line.split()[1]
                break
        return best

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def analyse(path, fen, depth):
    e = Engine(path)
    last = {}

    def on_info(line):
        parts = line.split()
        if "score" in parts:
            i = parts.index("score")
            last["score"] = " ".join(parts[i + 1 : i + 3])
        if "pv" in parts:
            last["pv"] = " ".join(parts[parts.index("pv") + 1 :])

    e.send(f"position fen {fen}")
    e.send(f"go depth {depth}")
    best = e.wait_bestmove(on_info)
    e.close()
    return best, last.get("score", "?"), last.get("pv", "")


if __name__ == "__main__":
    fen = sys.argv[1]
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    path = sys.argv[3] if len(sys.argv) > 3 else "stockfish"
    best, score, pv = analyse(path, fen, depth)
    print(f"bestmove {best}")
    print(f"score    {score}")
    print(f"pv       {pv}")
