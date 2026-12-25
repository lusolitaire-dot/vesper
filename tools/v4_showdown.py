#!/usr/bin/env python3
"""Post-v4 scientific showdown & calibration pipeline for Vesper.

Stages (select via --stages):
  verify      - Check binary size, HL width, weight distributions, fast_l1 flag, and UCI load
  nps         - 3-trial median 1T (+ optional SMP) NPS across 4 positions (v4 vs v3 vs SF)
  ebf         - 30-position d6->d14 asymptotic EBF comparison (v4 vs v3 vs SF)
  scale       - Quick ScreluScale calibration sweep (140, 150, 160, 170, 180) vs 160
  vs-v3-nodes - Paired equal-nodes match (v4 vs v3) with pentanomial Elo & 95% CI
  vs-v3-timed - Paired timed match (v4 vs v3) with pentanomial Elo, 95% CI, avg depth & NPS
  vs-sf       - Paired timed match (v4 vs --sf-bin) with pentanomial Elo, 95% CI, avg depth & NPS

Usage:
  .venv/bin/python tools/v4_showdown.py \
      --v4-net tools/nets/tempest-screlu-2048x10hm-v4.bin \
      --v3-net tools/nets/tempest-screlu-1536x10hm-v3.bin \
      --sf-bin /opt/homebrew/bin/stockfish \
      --stages verify,nps,ebf,vs-v3-nodes,vs-v3-timed \
      --pairs 100 --workers 8 --tc 3.0+0.03
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine

NET_SIZES = {
    (7680 * 768 + 768 + 8 * 2 * 768 + 8) * 2: 768,
    (7680 * 1024 + 1024 + 8 * 2 * 1024 + 8) * 2: 1024,
    (7680 * 1536 + 1536 + 8 * 2 * 1536 + 8) * 2: 1536,
    (7680 * 2048 + 2048 + 8 * 2 * 2048 + 8) * 2: 2048,
}

BENCH_FENS = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("sharp", "r4rk1/1bq1bppp/p1n1pn2/1p1p4/3P4/P1NBPN2/1PQ2PPP/R1B2RK1 w - - 0 1"),
    ("endgame", "8/2p2ppk/1p5p/p7/P1P5/1P3P1P/5PK1/3q4 w - - 0 1"),
]


def detect_hl(size: int):
    for unpadded, hl in NET_SIZES.items():
        padded = (unpadded + 63) & ~63
        if size in (unpadded, padded):
            return hl
    return None


def verify_net(engine_path: str, net_path: str) -> dict:
    sz = os.path.getsize(net_path)
    hl = detect_hl(sz)
    if hl is None:
        raise ValueError(f"Unexpected SCReLU net size {sz} for {net_path}")
    raw = array.array("h")
    with open(net_path, "rb") as f:
        raw.frombytes(f.read())
    in_size = 7680
    ob = 8
    l0w = raw[: in_size * hl]
    off = in_size * hl
    l0b = raw[off : off + hl]
    off += hl
    l1w = raw[off : off + ob * 2 * hl]
    off += ob * 2 * hl
    l1b = raw[off : off + ob]
    max_abs_l1 = max(abs(x) for x in l1w)
    fast_l1 = max_abs_l1 <= 128

    # Confirm Vesper loads the net cleanly via UCI `eval`.
    p = subprocess.Popen(
        [engine_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdin and p.stdout
    for cmd in [
        "uci",
        f"setoption name EvalFile value {net_path}",
        "isready",
        "position startpos",
        "eval",
        "quit",
    ]:
        p.stdin.write(cmd + "\n")
    p.stdin.flush()
    out = p.stdout.read()
    p.wait(timeout=10)
    eval_line = next(
        (ln.strip() for ln in out.splitlines() if "info string static eval" in ln),
        "<missing>",
    )

    info = {
        "path": net_path,
        "bytes": sz,
        "mib": round(sz / (1024 * 1024), 2),
        "hl": hl,
        "fast_l1": fast_l1,
        "l1w_min": min(l1w),
        "l1w_max": max(l1w),
        "l0w_min": min(l0w),
        "l0w_max": max(l0w),
        "l0b_range": [min(l0b), max(l0b)],
        "l1b": list(l1b),
        "uci_eval": eval_line,
    }
    print(f"\n=== [verify] {net_path} ===")
    print(
        f"  HL={hl}  size={info['mib']} MiB ({sz} B)  fast_l1={fast_l1} "
        f"(l1w=[{info['l1w_min']}, {info['l1w_max']}], l0w=[{info['l0w_min']}, {info['l0w_max']}])"
    )
    print(f"  UCI eval: {eval_line}")
    return info


def run_uci_nps(engine_path: str, net_path: str | None, movetime_ms: int, threads: int, trials: int) -> dict:
    out = {}
    for name, fen in BENCH_FENS:
        if threads > 1 and name != "kiwipete":
            continue
        samples = []
        last_depth = 0
        for _ in range(trials):
            eng = chess.engine.SimpleEngine.popen_uci(engine_path)
            cfg = {"Threads": threads, "Hash": 64}
            if net_path is not None:
                cfg["EvalFile"] = net_path
            eng.configure(cfg)
            board = chess.Board(fen)
            info = eng.analyse(board, chess.engine.Limit(time=movetime_ms / 1000.0))
            nps = info.get("nps", 0)
            last_depth = info.get("depth", 0)
            eng.quit()
            if nps:
                samples.append(nps)
        out[name] = {"median_nps": int(statistics.median(samples)) if samples else 0, "depth": last_depth}
    return out


def stage_nps(engine_path: str, v4_net: str, v3_net: str | None, sf_bin: str | None, smp_threads: int) -> dict:
    print("\n=== [nps] 3-trial median NPS (1500ms, 1T + SMP Kiwipete) ===")
    res = {"v4_1t": run_uci_nps(engine_path, v4_net, 1500, 1, 3)}
    if v3_net and os.path.exists(v3_net):
        res["v3_1t"] = run_uci_nps(engine_path, v3_net, 1500, 1, 3)
    if sf_bin and os.path.exists(sf_bin):
        res["sf_1t"] = run_uci_nps(sf_bin, None, 1500, 1, 3)
    for name, _ in BENCH_FENS:
        v4n = res["v4_1t"][name]["median_nps"]
        v4d = res["v4_1t"][name]["depth"]
        parts = [f"v4={v4n:>10,} (d{v4d:2d})"]
        if "v3_1t" in res:
            v3n = res["v3_1t"][name]["median_nps"]
            pct = 100.0 * (v4n / max(1, v3n) - 1.0)
            parts.append(f"v3={v3n:>10,} ({pct:+5.1f}%)")
        if "sf_1t" in res:
            sfn = res["sf_1t"][name]["median_nps"]
            parts.append(f"SF={sfn:>9,} ({v4n / max(1, sfn):.2f}x SF)")
        print(f"  {name:<10}: " + " | ".join(parts))

    if smp_threads > 1:
        res[f"v4_{smp_threads}t"] = run_uci_nps(engine_path, v4_net, 1500, smp_threads, 3)
        k = res[f"v4_{smp_threads}t"]["kiwipete"]
        print(f"  kiwipete {smp_threads}T: v4={k['median_nps']:>11,} NPS (d{k['depth']})")
    return res


def stage_ebf(engine_path: str, v4_net: str, v3_net: str | None, sf_bin: str | None, fen_file: str) -> dict:
    print("\n=== [ebf] 30-position d6->d14 asymptotic EBF (1T, 64MB Hash) ===")
    fens = [ln.strip() for ln in open(fen_file) if ln.strip()][:30]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sf_eval import Engine  # noqa: E402

    def measure(label: str, path: str, net: str | None):
        e = Engine(path, label)
        e.send("setoption name Threads value 1")
        e.send("setoption name Hash value 64")
        if net:
            e.send(f"setoption name EvalFile value {net}")
        e.send("isready")
        d6s, d14s = [], []
        for fen in fens:
            e.send("ucinewgame")
            e.send("isready")
            e.send(f"position fen {fen}")
            by_d = {}

            def on_info(line):
                p = line.split()
                if "depth" in p and "nodes" in p and "upperbound" not in p and "lowerbound" not in p:
                    try:
                        by_d[int(p[p.index("depth") + 1])] = int(p[p.index("nodes") + 1])
                    except Exception:
                        pass

            e.send("go depth 14")
            e.wait_bestmove(on_info)
            if 6 in by_d and 14 in by_d and by_d[6] > 0 and by_d[14] > 0:
                d6s.append(by_d[6])
                d14s.append(by_d[14])
        e.close()
        geo6 = math.exp(sum(math.log(x) for x in d6s) / len(d6s))
        geo14 = math.exp(sum(math.log(x) for x in d14s) / len(d14s))
        asym = (geo14 / geo6) ** (1.0 / 8.0)
        return {"n": len(d14s), "geo_d6": round(geo6, 1), "geo_d14": round(geo14, 1), "asym_ebf": round(asym, 4)}

    out = {"v4": measure("v4", engine_path, v4_net)}
    if v3_net and os.path.exists(v3_net):
        out["v3"] = measure("v3", engine_path, v3_net)
    if sf_bin and os.path.exists(sf_bin):
        out["sf"] = measure("sf", sf_bin, None)

    sf_ebf = out["sf"]["asym_ebf"] if "sf" in out else None
    for k, v in out.items():
        ratio = f" ({v['asym_ebf'] / sf_ebf:.4f}x SF)" if sf_ebf and k != "sf" else ""
        print(f"  {k:<4}: geo_d6={v['geo_d6']:>7.0f}  geo_d14={v['geo_d14']:>8.0f}  asym(d6->14)={v['asym_ebf']:.4f}{ratio}")
    return out


def parse_tc(tc_str: str) -> tuple[float, float]:
    if "+" in tc_str:
        b, inc = tc_str.split("+", 1)
        return float(b), float(inc)
    return float(tc_str), 0.0


def pentanomial_stats(pair_scores: list[float]) -> dict:
    # pair_scores entries in {0.0, 0.5, 1.0, 1.5, 2.0}
    n_pairs = len(pair_scores)
    n_games = 2 * n_pairs
    total = sum(pair_scores)
    mu = total / max(1, n_games)
    # Pentanomial variance of pair mean (x_i / 2)
    xs = [s / 2.0 for s in pair_scores]
    var = sum((x - mu) ** 2 for x in xs) / max(1, n_pairs - 1) if n_pairs > 1 else 0.0
    se = math.sqrt(var / max(1, n_pairs))
    lo = max(1e-4, min(1 - 1e-4, mu - 1.96 * se))
    hi = max(1e-4, min(1 - 1e-4, mu + 1.96 * se))
    mu_c = max(1e-4, min(1 - 1e-4, mu))
    elo = -400.0 * math.log10(1.0 / mu_c - 1.0)
    elo_lo = -400.0 * math.log10(1.0 / lo - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi - 1.0)
    counts = {str(k): pair_scores.count(k) for k in (2.0, 1.5, 1.0, 0.5, 0.0)}
    return {
        "pairs": n_pairs,
        "games": n_games,
        "score": round(total, 1),
        "pct": round(100.0 * mu, 2),
        "elo": round(elo, 1),
        "ci95": round((elo_hi - elo_lo) / 2.0, 1),
        "penta": counts,
    }


def play_pair(
    fen: str,
    eng_a: str,
    cfg_a: dict,
    eng_b: str,
    cfg_b: dict,
    mode: str,
    nodes: int,
    tc_base: float,
    tc_inc: float,
) -> tuple[float, float, float, float, float]:
    ea = chess.engine.SimpleEngine.popen_uci(eng_a)
    eb = chess.engine.SimpleEngine.popen_uci(eng_b)
    ea.configure(cfg_a)
    eb.configure(cfg_b)
    pair_score = 0.0
    a_d, b_d, a_n, b_n = [], [], [], []
    try:
        for a_is_white in (True, False):
            board = chess.Board(fen)
            wt = bt = tc_base
            plies = 0
            while not board.is_game_over(claim_draw=True) and plies < 300:
                a_turn = (board.turn == chess.WHITE) == a_is_white
                eng = ea if a_turn else eb
                if mode == "nodes":
                    limit = chess.engine.Limit(nodes=nodes)
                else:
                    limit = chess.engine.Limit(
                        white_clock=max(0.05, wt),
                        black_clock=max(0.05, bt),
                        white_inc=tc_inc,
                        black_inc=tc_inc,
                    )
                t0 = time.perf_counter()
                res = eng.play(board, limit, info=chess.engine.INFO_ALL)
                dt = time.perf_counter() - t0
                if mode == "timed":
                    if board.turn == chess.WHITE:
                        wt = max(0.05, wt - dt + tc_inc)
                    else:
                        bt = max(0.05, bt - dt + tc_inc)
                if res.info.get("depth"):
                    (a_d if a_turn else b_d).append(res.info["depth"])
                if res.info.get("nps"):
                    (a_n if a_turn else b_n).append(res.info["nps"])
                board.push(res.move)
                plies += 1
            oc = board.outcome(claim_draw=True)
            if oc is None or oc.winner is None:
                pair_score += 0.5
            elif (oc.winner == chess.WHITE) == a_is_white:
                pair_score += 1.0
    finally:
        ea.quit()
        eb.quit()
    return (
        pair_score,
        sum(a_d) / max(1, len(a_d)),
        sum(b_d) / max(1, len(b_d)),
        sum(a_n) / max(1, len(a_n)),
        sum(b_n) / max(1, len(b_n)),
    )


def run_match(
    title: str,
    fens: list[str],
    eng_a: str,
    cfg_a: dict,
    eng_b: str,
    cfg_b: dict,
    mode: str,
    nodes: int,
    tc_base: float,
    tc_inc: float,
    workers: int,
) -> dict:
    print(f"\n=== [{title}] {len(fens)} pairs ({2 * len(fens)} games), mode={mode}, workers={workers} ===")
    t0 = time.perf_counter()
    pair_scores, ads, bds, ans, bns = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(play_pair, fen, eng_a, cfg_a, eng_b, cfg_b, mode, nodes, tc_base, tc_inc)
            for fen in fens
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            ps, ad, bd, an, bn = fut.result()
            pair_scores.append(ps)
            ads.append(ad)
            bds.append(bd)
            ans.append(an)
            bns.append(bn)
            if idx % max(1, min(25, len(fens))) == 0 or idx == len(fens):
                st = pentanomial_stats(pair_scores)
                print(
                    f"  pairs {idx:>4}/{len(fens)} | score {st['score']:>5.1f}/{st['games']} "
                    f"({st['pct']:5.1f}%) | Elo {st['elo']:+6.1f} +/- {st['ci95']:.1f} | "
                    f"penta {st['penta']['2.0']}/{st['penta']['1.5']}/{st['penta']['1.0']}/"
                    f"{st['penta']['0.5']}/{st['penta']['0.0']}",
                    flush=True,
                )
    st = pentanomial_stats(pair_scores)
    st["avg_depth_a"] = round(sum(ads) / max(1, len(ads)), 2)
    st["avg_depth_b"] = round(sum(bds) / max(1, len(bds)), 2)
    st["avg_nps_a"] = int(sum(ans) / max(1, len(ans)))
    st["avg_nps_b"] = int(sum(bns) / max(1, len(bns)))
    st["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(
        f"  DONE in {st['elapsed_s']}s | avgD A={st['avg_depth_a']} vs B={st['avg_depth_b']} | "
        f"avgNPS A={st['avg_nps_a']:,} vs B={st['avg_nps_b']:,}"
    )
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./target/release/vesper")
    ap.add_argument("--v4-net", required=True)
    ap.add_argument("--v3-net", default="tools/nets/tempest-screlu-1536x10hm-v3.bin")
    ap.add_argument("--sf-bin", default="/opt/homebrew/bin/stockfish")
    ap.add_argument("--starts", default="tools/data/game_validation.txt")
    ap.add_argument("--ebf-fens", default="tools/data/policy_holdout.txt")
    ap.add_argument("--stages", default="verify,nps,ebf,vs-v3-nodes,vs-v3-timed")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=25000)
    ap.add_argument("--tc", default="3.0+0.03")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smp-threads", type=int, default=12)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--v4-scale", type=int, default=160)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    fens = [ln.strip() for ln in open(args.starts) if ln.strip()][: args.pairs]
    tc_base, tc_inc = parse_tc(args.tc)
    report = {"args": vars(args)}

    if "verify" in stages:
        report["verify"] = verify_net(args.engine, args.v4_net)

    if "nps" in stages:
        report["nps"] = stage_nps(args.engine, args.v4_net, args.v3_net, args.sf_bin, args.smp_threads)

    if "ebf" in stages:
        report["ebf"] = stage_ebf(args.engine, args.v4_net, args.v3_net, args.sf_bin, args.ebf_fens)

    if "scale" in stages:
        scale_res = {}
        sweep_fens = fens[: min(len(fens), 60)]
        for sc in (140, 150, 170, 180):
            cfg_a = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v4_net, "ScreluScale": sc}
            cfg_b = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v4_net, "ScreluScale": 160}
            scale_res[str(sc)] = run_match(
                f"scale {sc} vs 160",
                sweep_fens,
                args.engine,
                cfg_a,
                args.engine,
                cfg_b,
                "nodes",
                args.nodes,
                tc_base,
                tc_inc,
                args.workers,
            )
        report["scale"] = scale_res

    if "vs-v3-nodes" in stages:
        cfg_a = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v4_net, "ScreluScale": args.v4_scale}
        cfg_b = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v3_net, "ScreluScale": 160}
        report["vs_v3_nodes"] = run_match(
            "v4 vs v3 (equal nodes)",
            fens,
            args.engine,
            cfg_a,
            args.engine,
            cfg_b,
            "nodes",
            args.nodes,
            tc_base,
            tc_inc,
            args.workers,
        )

    if "vs-v3-timed" in stages:
        cfg_a = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v4_net, "ScreluScale": args.v4_scale}
        cfg_b = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v3_net, "ScreluScale": 160}
        report["vs_v3_timed"] = run_match(
            f"v4 vs v3 ({args.tc})",
            fens,
            args.engine,
            cfg_a,
            args.engine,
            cfg_b,
            "timed",
            args.nodes,
            tc_base,
            tc_inc,
            args.workers,
        )

    if "vs-sf" in stages:
        cfg_a = {"Threads": 1, "Hash": args.hash, "EvalFile": args.v4_net, "ScreluScale": args.v4_scale}
        cfg_b = {"Threads": 1, "Hash": args.hash}
        report["vs_sf"] = run_match(
            f"v4 vs {Path(args.sf_bin).name} ({args.tc})",
            fens,
            args.engine,
            cfg_a,
            args.sf_bin,
            cfg_b,
            "timed",
            args.nodes,
            tc_base,
            tc_inc,
            args.workers,
        )

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote showdown report to {args.out}")


if __name__ == "__main__":
    main()
