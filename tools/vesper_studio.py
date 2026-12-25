#!/usr/bin/env python3
"""Vesper Studio — Self-Contained Flagship Local Web GUI & Analysis Studio.

Zero external JS/CSS dependencies (100% offline-ready). Wires directly into
Vesper over UCI with live MultiPV, calibrated material-aware WDL bar, animated
eval bar, move-by-move advantage graph, best-move arrows, live NNUE net
hot-swapping, Play vs Vesper, and full Fischer Random (Chess960 0..959) support.

Usage:
    .venv/bin/python tools/vesper_studio.py
    .venv/bin/python tools/vesper_studio.py --engine ./target/release/vesper --port 8765
"""
from __future__ import annotations

import argparse
import http.server
import json
import random
import socketserver
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

import chess

ROOT = Path(__file__).resolve().parent.parent


def find_default_engine() -> str:
    candidates = [
        ROOT / "target" / "release" / "vesper",
        Path("/tmp/vesper-m6-v14-pgo"),
        Path("/tmp/vesper-m6-v13b-pgo"),
        Path("/tmp/vesper-m6-v12-final"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return str(p)
    return str(ROOT / "target" / "release" / "vesper")


def discover_nets() -> List[Dict[str, str]]:
    nets: List[Dict[str, str]] = [{"label": "Embedded (default)", "path": "<embedded>"}]
    search_dirs = [ROOT / "tools" / "nets", Path("/tmp")]
    seen = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.bin")):
            if p.stat().st_size < 10_000_000:
                continue
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                mb = p.stat().st_size / (1024 * 1024)
                nets.append({"label": f"{p.name} ({mb:.1f} MB)", "path": rp})
    nets.append({"label": "Handcrafted Eval (no NNUE)", "path": "none"})
    return nets


class VesperBridge:
    """Thread-safe persistent UCI controller for Vesper."""

    def __init__(self, binary: str, hash_mb: int = 64, threads: int = 1, eval_file: Optional[str] = None):
        self.binary = binary
        self.lock = threading.Lock()
        self.id_name = "Vesper"
        self.current_net = eval_file or "<embedded>"
        self.proc = subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        for line in self._read_until("uciok"):
            if line.startswith("id name "):
                self.id_name = line[len("id name ") :].strip()
        self._send(f"setoption name Hash value {hash_mb}")
        self._send(f"setoption name Threads value {threads}")
        self._send("setoption name UCI_ShowWDL value true")
        if eval_file and eval_file != "<embedded>":
            self._send(f"setoption name EvalFile value {eval_file}")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> List[str]:
        assert self.proc.stdout is not None
        out: List[str] = []
        for raw in self.proc.stdout:
            s = raw.strip()
            out.append(s)
            if s.startswith(prefix):
                break
        return out

    def info(self) -> Dict[str, Any]:
        with self.lock:
            self._send("position startpos")
            self._send("eval")
            self._send("isready")
            lines = self._read_until("readyok")
            eval_line = next((l for l in lines if l.startswith("info string static eval")), "")
            return {
                "name": self.id_name,
                "binary": self.binary,
                "current_net": self.current_net,
                "eval_info": eval_line.replace("info string ", ""),
                "nets": discover_nets(),
            }

    def switch_net(self, path: str) -> Dict[str, Any]:
        with self.lock:
            if path == "<embedded>":
                # Restart cleanly to restore embedded weights.
                try:
                    self._send("quit")
                    self.proc.wait(timeout=2)
                except Exception:
                    self.proc.kill()
                self.proc = subprocess.Popen(
                    [self.binary],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self._send("uci")
                self._read_until("uciok")
                self._send("setoption name Hash value 64")
                self._send("setoption name UCI_ShowWDL value true")
                self._send("isready")
                self._read_until("readyok")
                self.current_net = "<embedded>"
            else:
                self._send(f"setoption name EvalFile value {path}")
                self._send("ucinewgame")
                self._send("isready")
                self._read_until("readyok")
                self.current_net = path
            self._send("position startpos")
            self._send("eval")
            self._send("isready")
            lines = self._read_until("readyok")
            eval_line = next((l for l in lines if l.startswith("info string static eval")), "")
            return {"ok": True, "current_net": self.current_net, "eval_info": eval_line.replace("info string ", "")}

    def analyze(
        self,
        fen: str,
        movetime_ms: int = 400,
        depth: Optional[int] = None,
        multipv: int = 3,
        chess960: bool = False,
    ) -> Dict[str, Any]:
        board = chess.Board(fen, chess960=chess960)
        legal_count = board.legal_moves.count()
        if legal_count == 0:
            return {
                "fen": fen,
                "bestmove": None,
                "lines": [],
                "game_over": True,
                "outcome": board.outcome().result() if board.outcome() else "*",
            }

        mpv = max(1, min(5, multipv, legal_count))
        with self.lock:
            self._send(f"setoption name UCI_Chess960 value {'true' if chess960 else 'false'}")
            self._send(f"setoption name MultiPV value {mpv}")
            self._send("setoption name UCI_ShowWDL value true")
            self._send("isready")
            self._read_until("readyok")
            self._send(f"position fen {fen}")
            self._send("eval")
            self._send("isready")
            eval_lines = self._read_until("readyok")
            static_str = next((l for l in eval_lines if "static eval" in l), "")

            if depth is not None and depth > 0:
                self._send(f"go depth {min(24, depth)}")
            else:
                self._send(f"go movetime {max(50, min(8000, movetime_ms))}")
            raw_lines = self._read_until("bestmove")

        best_uci = None
        ponder_uci = None
        by_mpv: Dict[int, Dict[str, Any]] = {}
        turn_sign = 1 if board.turn == chess.WHITE else -1

        for l in raw_lines:
            if l.startswith("bestmove"):
                toks = l.split()
                if len(toks) >= 2 and toks[1] != "0000":
                    best_uci = toks[1]
                if len(toks) >= 4 and toks[2] == "ponder":
                    ponder_uci = toks[3]
                continue
            if not (l.startswith("info ") and " pv " in l and " score " in l):
                continue
            toks = l.split()
            try:
                d = int(toks[toks.index("depth") + 1])
                sd = int(toks[toks.index("seldepth") + 1]) if "seldepth" in toks else d
                idx = int(toks[toks.index("multipv") + 1]) if "multipv" in toks else 1
                nodes = int(toks[toks.index("nodes") + 1]) if "nodes" in toks else 0
                nps = int(toks[toks.index("nps") + 1]) if "nps" in toks else 0
                hf = int(toks[toks.index("hashfull") + 1]) if "hashfull" in toks else 0
                t_ms = int(toks[toks.index("time") + 1]) if "time" in toks else 0

                sc_i = toks.index("score")
                sc_kind = toks[sc_i + 1]
                sc_val = int(toks[sc_i + 2])
                if sc_kind == "mate":
                    score_white_cp = (30000 - abs(sc_val) * 10) * (1 if sc_val > 0 else -1) * turn_sign
                    score_white_str = f"{'+' if sc_val * turn_sign > 0 else '-'}M{abs(sc_val)}"
                else:
                    score_white_cp = sc_val * turn_sign
                    score_white_str = f"{score_white_cp / 100.0:+.2f}"

                wdl_stm = [0, 1000, 0]
                if "wdl" in toks:
                    wi = toks.index("wdl")
                    wdl_stm = [int(toks[wi + 1]), int(toks[wi + 2]), int(toks[wi + 3])]
                wdl_white = wdl_stm if board.turn == chess.WHITE else [wdl_stm[2], wdl_stm[1], wdl_stm[0]]

                pv_uci = toks[toks.index("pv") + 1 :]
                pv_san: List[str] = []
                b2 = board.copy(stack=False)
                for u in pv_uci[:12]:
                    try:
                        mv = b2.parse_uci(u)
                        pv_san.append(b2.san(mv))
                        b2.push(mv)
                    except Exception:
                        break

                by_mpv[idx] = {
                    "multipv": idx,
                    "depth": d,
                    "seldepth": sd,
                    "score_kind": sc_kind,
                    "score_stm": sc_val,
                    "score_white_cp": score_white_cp,
                    "score_white_str": score_white_str,
                    "wdl_white": wdl_white,
                    "wdl_stm": wdl_stm,
                    "nodes": nodes,
                    "nps": nps,
                    "hashfull": hf,
                    "time_ms": t_ms,
                    "pv_uci": pv_uci[:12],
                    "pv_san": pv_san,
                }
            except (ValueError, IndexError):
                continue

        lines = [by_mpv[k] for k in sorted(by_mpv.keys())]
        return {
            "fen": fen,
            "bestmove": best_uci,
            "ponder": ponder_uci,
            "static_eval": static_str.replace("info string ", ""),
            "lines": lines,
            "game_over": False,
        }

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def legal_state(fen: str, chess960: bool) -> Dict[str, Any]:
    board = chess.Board(fen, chess960=chess960)
    moves = []
    for mv in board.legal_moves:
        uci = mv.uci()
        san = board.san(mv)
        moves.append(
            {
                "uci": uci,
                "san": san,
                "from": chess.square_name(mv.from_square),
                "to": chess.square_name(mv.to_square),
                "promo": chess.piece_symbol(mv.promotion) if mv.promotion else None,
                "castle": board.is_castling(mv),
                "capture": board.is_capture(mv),
            }
        )
    outcome = board.outcome()
    check_sq = chess.square_name(board.king(board.turn)) if board.is_check() and board.king(board.turn) is not None else None
    return {
        "fen": board.shredder_fen() if chess960 else board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": board.is_check(),
        "check_sq": check_sq,
        "moves": moves,
        "game_over": outcome is not None,
        "result": outcome.result() if outcome else None,
        "termination": outcome.termination.name if outcome else None,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Vesper Studio — Grandmaster Chess &amp; Chess960 Analysis</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #131722;
    --panel2: #191f2e;
    --border: #263047;
    --text: #e8edf7;
    --muted: #8a97b0;
    --accent: #a6c4ff;
    --accent2: #60a5fa;
    --win: #34d399;
    --draw: #94a3b8;
    --loss: #f87171;
    --sq-light: #d7dee8;
    --sq-dark: #5f738f;
    --sq-sel: rgba(96, 165, 250, 0.58);
    --sq-last: rgba(250, 204, 21, 0.36);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Inter, sans-serif;
    background: radial-gradient(circle at top left, #151c2e 0%, var(--bg) 55%);
    color: var(--text); min-height: 100vh;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 22px; border-bottom: 1px solid var(--border);
    background: rgba(11, 13, 18, 0.85); backdrop-filter: blur(10px);
    position: sticky; top: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand img { width: 38px; height: 38px; border-radius: 10px; border: 1px solid var(--border); object-fit: cover; }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; font-weight: 700; }
  .brand .sub { font-size: 12px; color: var(--muted); }
  .top-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 13px; font-family: inherit;
  }
  button { cursor: pointer; font-weight: 600; transition: 0.14s ease; }
  button:hover { border-color: var(--accent2); background: #20283d; }
  button.primary { background: linear-gradient(135deg, #2563eb, #4f46e5); border-color: #60a5fa; color: #fff; }
  button.primary:hover { filter: brightness(1.1); }
  .badge {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: rgba(96,165,250,0.14); color: var(--accent); border: 1px solid rgba(96,165,250,0.35);
    font-weight: 600;
  }
  main {
    display: grid; grid-template-columns: auto 1fr; gap: 20px;
    max-width: 1280px; margin: 18px auto; padding: 0 20px 28px;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .board-area { display: flex; gap: 12px; align-items: stretch; }
  .eval-bar {
    width: 30px; background: #1e2433; border-radius: 8px; overflow: hidden;
    border: 1px solid var(--border); position: relative; display: flex; flex-direction: column;
  }
  .eval-fill-black { background: #1c202b; transition: height 0.35s cubic-bezier(.22,1,.36,1); }
  .eval-fill-white { background: #eef2f9; flex: 1; }
  .eval-label {
    position: absolute; left: 0; right: 0; text-align: center; font-size: 10px;
    font-weight: 800; pointer-events: none; padding: 4px 1px;
  }
  .board-wrap {
    position: relative; width: min(560px, 84vw); height: min(560px, 84vw);
    border-radius: 10px; overflow: hidden; border: 2px solid var(--border);
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55); user-select: none;
  }
  .board-grid {
    display: grid; grid-template-columns: repeat(8, 1fr); grid-template-rows: repeat(8, 1fr);
    width: 100%; height: 100%;
  }
  .sq {
    position: relative; display: flex; align-items: center; justify-content: center;
    cursor: pointer; font-size: clamp(30px, 5.2vw, 52px); line-height: 1;
  }
  .sq.light { background: var(--sq-light); }
  .sq.dark { background: var(--sq-dark); }
  .sq.selected::after { content: ""; position: absolute; inset: 0; background: var(--sq-sel); pointer-events: none; }
  .sq.lastmove::before { content: ""; position: absolute; inset: 0; background: var(--sq-last); pointer-events: none; }
  .sq.incheck { box-shadow: inset 0 0 22px 6px rgba(239, 68, 68, 0.9); }
  .sq .coord-r { position: absolute; top: 2px; left: 4px; font-size: 10px; font-weight: 700; opacity: 0.65; pointer-events: none; }
  .sq .coord-f { position: absolute; bottom: 2px; right: 4px; font-size: 10px; font-weight: 700; opacity: 0.65; pointer-events: none; }
  .sq.light .coord-r, .sq.light .coord-f { color: #36455a; }
  .sq.dark .coord-r, .sq.dark .coord-f { color: #e2e8f0; }
  .piece {
    position: relative; z-index: 2; pointer-events: none;
    filter: drop-shadow(0 2px 2px rgba(0,0,0,0.45));
  }
  .piece.w { color: #ffffff; -webkit-text-stroke: 1.2px #141923; }
  .piece.b { color: #11151f; -webkit-text-stroke: 0.7px #e5ecf7; }
  .dot {
    position: absolute; z-index: 3; width: 26%; height: 26%; border-radius: 50%;
    background: rgba(15, 23, 42, 0.36); pointer-events: none;
  }
  .ring {
    position: absolute; z-index: 3; inset: 5%; border-radius: 50%;
    border: 5px solid rgba(15, 23, 42, 0.38); pointer-events: none;
  }
  #arrow-layer { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 4; }
  .sidebar { display: flex; flex-direction: column; gap: 14px; min-width: 320px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px;
  }
  .card h2 {
    margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .wdl-bar {
    height: 22px; border-radius: 7px; overflow: hidden; display: flex;
    border: 1px solid var(--border); font-size: 11px; font-weight: 700;
  }
  .wdl-w { background: var(--win); color: #052e16; display: flex; align-items: center; justify-content: center; transition: width 0.3s; }
  .wdl-d { background: var(--draw); color: #0f172a; display: flex; align-items: center; justify-content: center; transition: width 0.3s; }
  .wdl-l { background: var(--loss); color: #450a0a; display: flex; align-items: center; justify-content: center; transition: width 0.3s; }
  .pv-list { display: flex; flex-direction: column; gap: 7px; }
  .pv-row {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; font-size: 13px; display: flex; gap: 10px; align-items: baseline;
    cursor: pointer; transition: 0.12s;
  }
  .pv-row:hover { border-color: var(--accent2); }
  .pv-score {
    min-width: 58px; text-align: center; font-weight: 800; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 6px; border-radius: 6px; background: rgba(96,165,250,0.16); color: var(--accent);
  }
  .pv-moves { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--text); overflow-x: auto; white-space: nowrap; flex: 1; }
  .stats-row { display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .stats-row strong { color: var(--text); }
  .moves-box {
    max-height: 150px; overflow-y: auto; background: var(--panel2); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; line-height: 1.65;
  }
  .mv-tok { padding: 1px 4px; border-radius: 4px; cursor: pointer; }
  .mv-tok:hover { background: rgba(96,165,250,0.22); }
  .mv-tok.cur { background: #2563eb; color: #fff; font-weight: 700; }
  #eval-chart { width: 100%; height: 90px; background: var(--panel2); border-radius: 8px; border: 1px solid var(--border); display: block; }
  .fen-row { display: flex; gap: 6px; margin-top: 8px; }
  .fen-row input { flex: 1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .status-line { font-size: 13px; font-weight: 600; color: var(--accent); min-height: 18px; }
  .promo-modal {
    position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: none;
    align-items: center; justify-content: center; z-index: 50;
  }
  .promo-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 22px; display: flex; gap: 14px;
  }
  .promo-btn { font-size: 42px; width: 64px; height: 64px; display: flex; align-items: center; justify-content: center; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <img src="/logo.jpg" alt="Vesper" onerror="this.style.display='none'" />
    <div>
      <h1 id="engine-name">Vesper Studio</h1>
      <div class="sub" id="engine-sub">Connecting to Vesper UCI…</div>
    </div>
  </div>
  <div class="top-controls">
    <select id="net-select" title="Hot-swap SCReLU NNUE network"></select>
    <select id="mode-select">
      <option value="analysis">Analysis Mode</option>
      <option value="play-w">Play as White</option>
      <option value="play-b">Play as Black</option>
    </select>
    <select id="time-select" title="Engine think time">
      <option value="200">200 ms</option>
      <option value="500" selected>500 ms</option>
      <option value="1200">1.2 s</option>
      <option value="2500">2.5 s</option>
    </select>
    <select id="mpv-select" title="MultiPV lines">
      <option value="1">1 PV</option>
      <option value="3" selected>3 PVs</option>
      <option value="5">5 PVs</option>
    </select>
    <span class="badge" id="variant-badge">Standard</span>
  </div>
</header>

<main>
  <div class="board-area">
    <div class="eval-bar" title="Win expectancy (White bottom / Black top)">
      <div class="eval-fill-black" id="eval-black" style="height:50%"></div>
      <div class="eval-fill-white"></div>
      <div class="eval-label" id="eval-top" style="top:2px;color:#e2e8f0">0.00</div>
      <div class="eval-label" id="eval-bot" style="bottom:2px;color:#0f172a"></div>
    </div>
    <div>
      <div class="board-wrap">
        <div class="board-grid" id="board"></div>
        <svg id="arrow-layer" viewBox="0 0 800 800"></svg>
      </div>
      <div class="fen-row">
        <input id="fen-input" spellcheck="false" />
        <button onclick="loadFenInput()">Load FEN</button>
        <button onclick="copyFen()">Copy</button>
      </div>
    </div>
  </div>

  <div class="sidebar">
    <div class="card">
      <h2>Controls <span class="status-line" id="status-line">Ready</span></h2>
      <div class="btn-row">
        <button class="primary" onclick="newStandard()">New Game</button>
        <button onclick="newRandom960()">Random Chess960</button>
        <button onclick="analyzeNow()">Analyze</button>
        <button onclick="engineMoveNow()">Engine Move</button>
        <button onclick="undoMove()">Undo</button>
        <button onclick="flipBoard()">Flip</button>
      </div>
    </div>

    <div class="card">
      <h2>Calibrated WDL (White POV) <span id="wdl-nums" style="color:var(--text);font-size:12px">—</span></h2>
      <div class="wdl-bar">
        <div class="wdl-w" id="wdl-w" style="width:10%"></div>
        <div class="wdl-d" id="wdl-d" style="width:80%">Draw</div>
        <div class="wdl-l" id="wdl-l" style="width:10%"></div>
      </div>
      <div class="stats-row" id="stats-row">
        <span>Depth: <strong id="st-depth">—</strong></span>
        <span>NPS: <strong id="st-nps">—</strong></span>
        <span>Nodes: <strong id="st-nodes">—</strong></span>
        <span>Hash: <strong id="st-hash">—</strong></span>
      </div>
    </div>

    <div class="card">
      <h2>Principal Variations <span style="font-size:11px;color:var(--muted)">click line to play best move</span></h2>
      <div class="pv-list" id="pv-list"></div>
    </div>

    <div class="card">
      <h2>Advantage Graph &amp; Move List</h2>
      <canvas id="eval-chart" width="460" height="90"></canvas>
      <div class="moves-box" id="moves-box" style="margin-top:8px"></div>
    </div>
  </div>
</main>

<div class="promo-modal" id="promo-modal">
  <div class="promo-box" id="promo-box"></div>
</div>

<script>
const GLYPHS = {
  P:'♟', N:'♞', B:'♝', R:'♜', Q:'♛', K:'♚',
  p:'♟', n:'♞', b:'♝', r:'♜', q:'♛', k:'♚',
};
const FILES = 'abcdefgh';

let state = {
  fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
  chess960: false,
  flipped: false,
  selected: null,
  legal: [],
  turn: 'w',
  checkSq: null,
  lastMove: null,
  history: [],      // [{fen, san, uci, cp}]
  curIdx: 0,
  arrows: [],
  busy: false,
};

async function post(url, body) {
  const r = await fetch(url, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body || {})
  });
  return r.json();
}

function parseBoard(fen) {
  const rows = fen.split(' ')[0].split('/');
  const map = {};
  for (let r = 0; r < 8; r++) {
    let f = 0;
    for (const ch of rows[r]) {
      if (ch >= '1' && ch <= '8') f += Number(ch);
      else { map[FILES[f] + (8 - r)] = ch; f++; }
    }
  }
  return map;
}

function sqToXY(sq) {
  const f = FILES.indexOf(sq[0]);
  const r = Number(sq[1]) - 1;
  const col = state.flipped ? 7 - f : f;
  const row = state.flipped ? r : 7 - r;
  return [col * 100 + 50, row * 100 + 50];
}

function renderArrows() {
  const svg = document.getElementById('arrow-layer');
  let html = `<defs>
    <marker id="ah0" markerWidth="5" markerHeight="5" refX="2.7" refY="2.5" orient="auto">
      <polygon points="0 0, 5 2.5, 0 5" fill="rgba(52,211,153,0.9)" /></marker>
    <marker id="ah1" markerWidth="5" markerHeight="5" refX="2.7" refY="2.5" orient="auto">
      <polygon points="0 0, 5 2.5, 0 5" fill="rgba(166,196,255,0.58)" /></marker>
  </defs>`;
  state.arrows.forEach((a, idx) => {
    const [x1, y1] = sqToXY(a.from);
    const [x2, y2] = sqToXY(a.to);
    const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
    const ex = x2 - (dx / len) * 20, ey = y2 - (dy / len) * 20;
    const col = idx === 0 ? 'rgba(52,211,153,0.85)' : 'rgba(166,196,255,0.48)';
    const w = idx === 0 ? 15 : 10;
    html += `<line x1="${x1}" y1="${y1}" x2="${ex}" y2="${ey}" stroke="${col}" stroke-width="${w}" stroke-linecap="round" marker-end="url(#ah${idx===0?0:1})" />`;
  });
  svg.innerHTML = html;
}

function renderBoard() {
  const el = document.getElementById('board');
  const map = parseBoard(state.fen);
  const targets = new Map();
  if (state.selected) {
    for (const m of state.legal) {
      if (m.from === state.selected) targets.set(m.to, m);
    }
  }
  el.innerHTML = '';
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const f = state.flipped ? 7 - col : col;
      const r = state.flipped ? row : 7 - row;
      const sq = FILES[f] + (r + 1);
      const isLight = (f + r) % 2 === 1;
      const d = document.createElement('div');
      d.className = 'sq ' + (isLight ? 'light' : 'dark');
      if (state.selected === sq) d.classList.add('selected');
      if (state.lastMove && (state.lastMove.from === sq || state.lastMove.to === sq)) d.classList.add('lastmove');
      if (state.checkSq === sq) d.classList.add('incheck');
      if (col === 0) d.innerHTML += `<span class="coord-r">${r + 1}</span>`;
      if (row === 7) d.innerHTML += `<span class="coord-f">${FILES[f]}</span>`;
      const pc = map[sq];
      if (pc) {
        const cls = pc === pc.toUpperCase() ? 'w' : 'b';
        d.innerHTML += `<span class="piece ${cls}">${GLYPHS[pc]}</span>`;
      }
      if (targets.has(sq)) {
        const m = targets.get(sq);
        d.innerHTML += m.capture || m.castle ? '<span class="ring"></span>' : '<span class="dot"></span>';
      }
      d.onclick = () => onSquareClick(sq);
      el.appendChild(d);
    }
  }
  renderArrows();
  document.getElementById('fen-input').value = state.fen;
  document.getElementById('variant-badge').textContent = state.chess960 ? 'Chess960' : 'Standard';
}

function renderMovesAndChart() {
  const box = document.getElementById('moves-box');
  let html = '';
  for (let i = 1; i < state.history.length; i++) {
    if (i % 2 === 1) html += `<span style="color:var(--muted)">${Math.ceil(i / 2)}.</span> `;
    const cls = i === state.curIdx ? 'mv-tok cur' : 'mv-tok';
    html += `<span class="${cls}" onclick="jumpPly(${i})">${state.history[i].san}</span> `;
  }
  box.innerHTML = html || '<span style="color:var(--muted)">No moves played yet.</span>';
  box.scrollTop = box.scrollHeight;

  const cv = document.getElementById('eval-chart');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
  const pts = state.history.map(h => h.cp ?? 0);
  if (pts.length < 2) return;
  const toY = cp => H / 2 - Math.tanh(cp / 450) * (H / 2 - 8);
  ctx.beginPath();
  pts.forEach((cp, i) => {
    const x = (i / (pts.length - 1)) * (W - 12) + 6;
    const y = toY(cp);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 2.2; ctx.stroke();
  const cx = (state.curIdx / (pts.length - 1)) * (W - 12) + 6;
  ctx.fillStyle = '#34d399';
  ctx.beginPath(); ctx.arc(cx, toY(pts[state.curIdx]), 4, 0, Math.PI * 2); ctx.fill();
}

function updateEvalUI(data) {
  const lines = data.lines || [];
  const pvEl = document.getElementById('pv-list');
  pvEl.innerHTML = '';
  state.arrows = [];
  if (lines.length === 0) {
    pvEl.innerHTML = '<div style="color:var(--muted);font-size:13px">Game over or no PV lines.</div>';
    renderArrows();
    return;
  }
  const top = lines[0];
  const [w, d, l] = top.wdl_white;
  const wp = (w / 10).toFixed(1), dp = (d / 10).toFixed(1), lp = (l / 10).toFixed(1);
  document.getElementById('wdl-w').style.width = wp + '%';
  document.getElementById('wdl-d').style.width = dp + '%';
  document.getElementById('wdl-l').style.width = lp + '%';
  document.getElementById('wdl-w').textContent = w >= 120 ? wp + '%' : '';
  document.getElementById('wdl-d').textContent = d >= 120 ? dp + '%' : '';
  document.getElementById('wdl-l').textContent = l >= 120 ? lp + '%' : '';
  document.getElementById('wdl-nums').textContent = `W ${wp}% · D ${dp}% · L ${lp}%`;

  const whitePct = Math.max(4, Math.min(96, (w + 0.5 * d) / 10));
  document.getElementById('eval-black').style.height = (100 - whitePct) + '%';
  if (top.score_white_cp >= 0) {
    document.getElementById('eval-bot').textContent = top.score_white_str;
    document.getElementById('eval-top').textContent = '';
  } else {
    document.getElementById('eval-top').textContent = top.score_white_str;
    document.getElementById('eval-bot').textContent = '';
  }

  document.getElementById('st-depth').textContent = `${top.depth}/${top.seldepth}`;
  document.getElementById('st-nps').textContent = (top.nps / 1e6).toFixed(2) + 'M';
  document.getElementById('st-nodes').textContent = top.nodes.toLocaleString();
  document.getElementById('st-hash').textContent = (top.hashfull / 10).toFixed(1) + '%';

  if (state.history[state.curIdx]) {
    state.history[state.curIdx].cp = top.score_white_cp;
    renderMovesAndChart();
  }

  lines.forEach((ln, idx) => {
    if (ln.pv_uci && ln.pv_uci.length > 0 && idx < 2) {
      const u = ln.pv_uci[0];
      state.arrows.push({ from: u.slice(0, 2), to: u.slice(2, 4) });
    }
    const row = document.createElement('div');
    row.className = 'pv-row';
    row.innerHTML = `<span class="pv-score">${ln.score_white_str}</span>
      <span class="pv-moves">${ln.pv_san.join(' ')}</span>`;
    row.onclick = () => { if (ln.pv_uci[0]) applyMoveUci(ln.pv_uci[0]); };
    pvEl.appendChild(row);
  });
  renderArrows();
}

async function syncLegal(fen, resetHistory = false) {
  const st = await post('/api/legal', { fen, chess960: state.chess960 });
  state.fen = st.fen;
  state.legal = st.moves;
  state.turn = st.turn;
  state.checkSq = st.check_sq;
  state.selected = null;
  if (resetHistory) {
    state.history = [{ fen: state.fen, san: '', uci: null, cp: 0 }];
    state.curIdx = 0;
    state.lastMove = null;
  }
  renderBoard();
  renderMovesAndChart();
  if (st.game_over) {
    document.getElementById('status-line').textContent = `Game Over: ${st.result} (${st.termination})`;
  } else {
    document.getElementById('status-line').textContent = (state.turn === 'w' ? 'White' : 'Black') + ' to move';
  }
  return st;
}

async function onSquareClick(sq) {
  if (state.busy) return;
  const map = parseBoard(state.fen);
  if (state.selected) {
    const matches = state.legal.filter(m => m.from === state.selected && m.to === sq);
    if (matches.length > 0) {
      if (matches.length > 1) {
        showPromoPicker(matches);
        return;
      }
      await applyMoveUci(matches[0].uci);
      return;
    }
  }
  if (map[sq]) {
    const isW = map[sq] === map[sq].toUpperCase();
    if ((isW && state.turn === 'w') || (!isW && state.turn === 'b')) {
      state.selected = (state.selected === sq) ? null : sq;
      renderBoard();
      return;
    }
  }
  state.selected = null;
  renderBoard();
}

function showPromoPicker(matches) {
  const modal = document.getElementById('promo-modal');
  const box = document.getElementById('promo-box');
  box.innerHTML = '';
  for (const m of matches) {
    const btn = document.createElement('button');
    btn.className = 'promo-btn';
    btn.textContent = GLYPHS[state.turn === 'w' ? m.promo.toUpperCase() : m.promo];
    btn.onclick = () => { modal.style.display = 'none'; applyMoveUci(m.uci); };
    box.appendChild(btn);
  }
  modal.style.display = 'flex';
}

async function applyMoveUci(uci) {
  const res = await post('/api/apply', { fen: state.fen, uci, chess960: state.chess960 });
  if (!res.ok) return;
  state.history = state.history.slice(0, state.curIdx + 1);
  state.history.push({ fen: res.fen, san: res.san, uci, cp: null });
  state.curIdx = state.history.length - 1;
  state.lastMove = { from: uci.slice(0, 2), to: uci.slice(2, 4) };
  const st = await syncLegal(res.fen, false);
  const mode = document.getElementById('mode-select').value;
  if (!st.game_over && ((mode === 'play-w' && state.turn === 'b') || (mode === 'play-b' && state.turn === 'w'))) {
    await engineMoveNow();
  } else {
    await analyzeNow();
  }
}

async function analyzeNow() {
  if (state.busy) return;
  state.busy = true;
  document.getElementById('status-line').textContent = 'Analyzing…';
  try {
    const mt = Number(document.getElementById('time-select').value);
    const mpv = Number(document.getElementById('mpv-select').value);
    const data = await post('/api/analyze', { fen: state.fen, movetime: mt, multipv: mpv, chess960: state.chess960 });
    updateEvalUI(data);
    document.getElementById('status-line').textContent = (state.turn === 'w' ? 'White' : 'Black') + ' to move';
  } finally { state.busy = false; }
}

async function engineMoveNow() {
  if (state.busy) return;
  state.busy = true;
  document.getElementById('status-line').textContent = 'Vesper thinking…';
  try {
    const mt = Number(document.getElementById('time-select').value);
    const data = await post('/api/analyze', { fen: state.fen, movetime: mt, multipv: 1, chess960: state.chess960 });
    updateEvalUI(data);
    if (data.bestmove) {
      state.busy = false;
      const res = await post('/api/apply', { fen: state.fen, uci: data.bestmove, chess960: state.chess960 });
      if (res.ok) {
        state.history = state.history.slice(0, state.curIdx + 1);
        const cp = data.lines && data.lines[0] ? data.lines[0].score_white_cp : 0;
        state.history.push({ fen: res.fen, san: res.san, uci: data.bestmove, cp });
        state.curIdx = state.history.length - 1;
        state.lastMove = { from: data.bestmove.slice(0, 2), to: data.bestmove.slice(2, 4) };
        await syncLegal(res.fen, false);
        await analyzeNow();
      }
      return;
    }
  } finally { state.busy = false; }
}

async function newStandard() {
  state.chess960 = false;
  await syncLegal('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', true);
  await analyzeNow();
}

async function newRandom960() {
  const r = await post('/api/random960', {});
  state.chess960 = true;
  await syncLegal(r.fen, true);
  document.getElementById('status-line').textContent = `Chess960 #${r.index}`;
  await analyzeNow();
}

async function undoMove() {
  if (state.curIdx <= 0 || state.busy) return;
  state.curIdx--;
  const h = state.history[state.curIdx];
  state.lastMove = h.uci ? { from: h.uci.slice(0,2), to: h.uci.slice(2,4) } : null;
  await syncLegal(h.fen, false);
  await analyzeNow();
}

async function jumpPly(idx) {
  if (state.busy) return;
  state.curIdx = idx;
  const h = state.history[idx];
  state.lastMove = h.uci ? { from: h.uci.slice(0,2), to: h.uci.slice(2,4) } : null;
  await syncLegal(h.fen, false);
  await analyzeNow();
}

function flipBoard() { state.flipped = !state.flipped; renderBoard(); }

async function loadFenInput() {
  const fen = document.getElementById('fen-input').value.trim();
  if (!fen) return;
  const castle = (fen.split(' ')[2] || '-');
  state.chess960 = /[A-Ha-h]/.test(castle);
  await syncLegal(fen, true);
  await analyzeNow();
}

function copyFen() { navigator.clipboard.writeText(state.fen); }

async function boot() {
  const info = await (await fetch('/api/info')).json();
  document.getElementById('engine-name').textContent = info.name + ' Studio';
  document.getElementById('engine-sub').textContent = info.eval_info || info.binary;
  const sel = document.getElementById('net-select');
  sel.innerHTML = '';
  for (const n of info.nets) {
    const opt = document.createElement('option');
    opt.value = n.path; opt.textContent = n.label;
    if (n.path === info.current_net) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.onchange = async () => {
    document.getElementById('status-line').textContent = 'Loading net…';
    const r = await post('/api/switch_net', { path: sel.value });
    document.getElementById('engine-sub').textContent = r.eval_info || r.current_net;
    await analyzeNow();
  };
  await newStandard();
}
boot();
</script>
</body>
</html>
"""


def make_handler(bridge: VesperBridge):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/logo.jpg":
                p = ROOT / "assets" / "vesper-logo.jpg"
                if p.exists():
                    raw = p.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_error(404)
            elif self.path == "/api/info":
                self._json(200, bridge.info())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n > 0 else {}
            try:
                if self.path == "/api/legal":
                    self._json(200, legal_state(body["fen"], bool(body.get("chess960", False))))
                elif self.path == "/api/apply":
                    c960 = bool(body.get("chess960", False))
                    b = chess.Board(body["fen"], chess960=c960)
                    mv = b.parse_uci(body["uci"])
                    if mv not in b.legal_moves:
                        self._json(400, {"ok": False, "error": "illegal move"})
                        return
                    san = b.san(mv)
                    b.push(mv)
                    self._json(
                        200,
                        {"ok": True, "san": san, "fen": b.shredder_fen() if c960 else b.fen()},
                    )
                elif self.path == "/api/analyze":
                    self._json(
                        200,
                        bridge.analyze(
                            body["fen"],
                            movetime_ms=int(body.get("movetime", 400)),
                            depth=body.get("depth"),
                            multipv=int(body.get("multipv", 3)),
                            chess960=bool(body.get("chess960", False)),
                        ),
                    )
                elif self.path == "/api/random960":
                    idx = body.get("index")
                    idx = int(idx) % 960 if idx is not None else random.randint(0, 959)
                    b = chess.Board.from_chess960_pos(idx)
                    self._json(200, {"index": idx, "fen": b.shredder_fen()})
                elif self.path == "/api/switch_net":
                    self._json(200, bridge.switch_net(str(body.get("path", "<embedded>"))))
                else:
                    self.send_error(404)
            except Exception as e:
                self._json(400, {"ok": False, "error": str(e)})

    return Handler


class ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Vesper Studio — Local Interactive Chess & Chess960 GUI")
    ap.add_argument("--engine", default=find_default_engine(), help="Path to Vesper binary")
    ap.add_argument("--net", default=None, help="Optional SCReLU .bin net to load on startup")
    ap.add_argument("--hash", type=int, default=64, help="Hash MB (default 64)")
    ap.add_argument("--threads", type=int, default=1, help="Threads (default 1)")
    ap.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open system browser")
    args = ap.parse_args()

    bridge = VesperBridge(args.engine, hash_mb=args.hash, threads=args.threads, eval_file=args.net)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Vesper Studio running at {url}  (engine={args.engine}, threads={args.threads}, hash={args.hash}MB)")
    print("Press Ctrl-C to stop.")

    server = ReusableTCPServer(("127.0.0.1", args.port), make_handler(bridge))
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        bridge.close()


if __name__ == "__main__":
    main()
