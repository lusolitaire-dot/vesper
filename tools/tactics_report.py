#!/usr/bin/env python3
"""Tabulate tactics.py result JSONs and compare two runs position by position.

Aggregate solve rates can hide what we care about: at the *same* budget, which
engine solves the positions the other misses?  For two runs over the same EPD
this prints the discordant pairs and a McNemar-style z score.
"""

import argparse
import json
import math
import re


def load(path):
    with open(path) as f:
        return json.load(f)


def table(runs):
    print("| run | budget | solved | rate | avg depth | avg nodes |")
    print("|---|---|---|---|---|---|")
    for r in runs:
        n = r["n"]
        print(
            f"| {r.get('label') or '?'} | {r['budget']} | {r['book']}/{n} | "
            f"{100.0 * r['book'] / n:.1f}% | {r['avg_depth']:.2f} | "
            f"{r['avg_nodes']:,.0f} |"
        )


def compare(a, b):
    pa = {p["id"]: p["book"] for p in a["positions"]}
    pb = {p["id"]: p["book"] for p in b["positions"]}
    ids = [i for i in pa if i in pb]
    h = sum(1 for i in ids if pa[i] and not pb[i])  # a only
    n_only = sum(1 for i in ids if pb[i] and not pa[i])  # b only
    both = sum(1 for i in ids if pa[i] and pb[i])
    neither = len(ids) - h - n_only - both
    print(
        f"\npaired on {len(ids)} positions: "
        f"{a.get('label')} only {h}, {b.get('label')} only {n_only}, "
        f"both {both}, neither {neither}"
    )
    if h + n_only:
        # McNemar exact-ish normal approximation with continuity correction.
        z = (abs(h - n_only) - 1) / math.sqrt(h + n_only)
        print(f"discordant pairs {h + n_only}, McNemar z = {z:+.2f}")
    # Where each run was faster/deeper.
    da = a["avg_depth"] - b["avg_depth"]
    na = a["avg_nodes"] - b["avg_nodes"]
    print(
        f"depth: {a.get('label')} {a['avg_depth']:.2f} vs "
        f"{b.get('label')} {b['avg_depth']:.2f} ({da:+.2f}); "
        f"nodes: {na:+,.0f} ({a['avg_nodes'] / max(1, b['avg_nodes']):.2f}x)"
    )


def rating_of(pid):
    m = re.search(r"\br(\d{3,4})\b", pid)
    return int(m.group(1)) if m else None


BUCKETS = [(0, 2400), (2400, 2600), (2600, 2800), (2800, 9999)]


def bucket_table(runs):
    if not any(rating_of(p["id"]) for r in runs for p in r["positions"]):
        return
    print("\n| run | " + " | ".join(
        f"{lo}–{hi if hi < 9999 else '+'}" for lo, hi in BUCKETS
    ) + " |")
    print("|---" * (len(BUCKETS) + 1) + "|")
    for r in runs:
        cells = []
        for lo, hi in BUCKETS:
            ps = [p for p in r["positions"] if (rating_of(p["id"]) or 0) and lo <= rating_of(p["id"]) < hi]
            if not ps:
                cells.append("—")
            else:
                ok = sum(1 for p in ps if p["book"])
                cells.append(f"{ok}/{len(ps)} ({100.0 * ok / len(ps):.0f}%)")
        print(f"| {r.get('label') or '?'} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--compare", action="store_true",
                    help="paired comparison of exactly two files")
    args = ap.parse_args()
    runs = [load(p) for p in args.files]
    table(runs)
    bucket_table(runs)
    if args.compare:
        if len(runs) != 2:
            raise SystemExit("--compare needs exactly two files")
        compare(runs[0], runs[1])


if __name__ == "__main__":
    main()
