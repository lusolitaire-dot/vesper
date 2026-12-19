#!/usr/bin/env python3
"""EAS (Engine Aggressiveness Score) scorer.

A faithful reimplementation of Stefan Pohl's EAS Tool V6.0 scoring rules
(https://www.sp-cc.de/eas-ratinglist.htm), using the official material
pattern files and `pgn-extract` for sacrifice / endgame / material
detection.  The wrapper is Python; the hard parts (the pattern matching)
are done by the same program the official Windows batch tool uses.

Usage:
    python tools/eas.py games.pgn --engine "Tempest M5"
    python tools/eas.py games.pgn --all
    python tools/eas.py games.pgn --engine "Tempest M5" --json out.json

The official tool needs 50+ wins and 30+ draws per engine for a reliable
score; results are flagged when below that.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_PE = os.path.join(ROOT, "tools", "bin", "pgn-extract")
DEFAULT_PAT = os.path.join(ROOT, "tools", "data", "eas")

PATTERNS = {
    "sac1w": "1_pawnsac_white",
    "sac1b": "1_pawnsac_black",
    "sac2w": "2_pawnsac_white",
    "sac2b": "2_pawnsac_black",
    "sac3w": "3_pawnsac_white",
    "sac3b": "3_pawnsac_black",
    "sac4w": "4_pawnsac_white",
    "sac4b": "4_pawnsac_black",
    "sac5w": "5_pawnsac_white",
    "sac5b": "5_pawnsac_black",
    "qsw": "queensac_white",
    "qsb": "queensac_black",
    "no_endgame": "no_endgame_draws",
}


def count_games(path):
    try:
        with open(path, "r", errors="replace") as f:
            return len(re.findall(r"^\[White ", f.read(), re.M))
    except FileNotFoundError:
        return 0


def game_lengths(path):
    """Return ply lengths of every game in a PGN file."""
    import chess.pgn

    out = []
    with open(path, "r", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            out.append(game.end().ply())
    return out


def drop_unfinished(src, dst):
    """Copy a PGN without games whose Result is '*' (capped/aborted).

    The official tool discards games carrying a Termination tag that
    suggests a non-regular ending (``termination_error``); capped games in
    our harness are marked ``*`` and must not be counted as draws.
    """
    import chess.pgn

    kept = dropped = 0
    with open(src, "r", errors="replace") as f, open(dst, "w") as out:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if game.headers.get("Result") == "*":
                dropped += 1
                continue
            out.write(str(game) + "\n\n")
            kept += 1
    return kept, dropped


def read_text(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def write_text(path, text):
    with open(path, "w") as f:
        f.write(text)


class EAS:
    def __init__(self, pe, patdir, workdir):
        self.pe = pe
        self.pat = {k: os.path.join(patdir, v) for k, v in PATTERNS.items()}
        self.wd = workdir
        self._n = 0

    def _out(self):
        self._n += 1
        return os.path.join(self.wd, f"t{self._n}.pgn")

    def extract(self, inp, args):
        out = self._out()
        cmd = [self.pe, "--quiet"] + args + [inp, "--output", out]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out

    def merge(self, a, b):
        out = self._out()
        write_text(out, read_text(a) + read_text(b))
        return out

    def complement(self, inp, remove):
        """Games in `inp` that are not in `remove` (pgn-extract -c)."""
        out = self._out()
        subprocess.run([self.pe, "--quiet", f"-c{remove}", "-D", "-o", out, inp],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out

    def dedupe(self, inp):
        out = self._out()
        subprocess.run([self.pe, "--quiet", "-D", inp, "--output", out],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out

    def clean(self, src):
        return self.extract(src, ["--fixresulttags", "-C", "-N", "-V", "--plycount"])

    def winner_games(self, clean, engine):
        w = self.extract(clean, ["-Tr1-0", f"-Tw{engine}"])
        b = self.extract(clean, ["-Tr0-1", f"-Tb{engine}"])
        return w, b

    def draw_games(self, clean, engine):
        return self.extract(clean, ["-Tr1/2-1/2", f"-Tp{engine}"])

    # -- scoring helpers -------------------------------------------------
    @staticmethod
    def pct(num, den):
        """Return (percent string, percent*100), mirroring the batch :percent.

        The batch computes ``base = (1000000000 // den) * num`` (integer
        division first), reads the hundredth/tenths digits, then rounds the
        second decimal up when the third is >= 5.  That is not exactly
        round-half-up of the true ratio, so replicate it bit for bit.
        """
        if den <= 0:
            return "00.00%", 0
        base = (1_000_000_000 // den) * num
        whole = base // 1_000_000
        rest1 = whole % 10
        whole //= 10
        rest2 = (base // 100_000) % 10
        rest3 = (base // 10_000) % 10
        if rest3 >= 5:
            rest2 += 1
        if rest2 >= 10:
            rest2 -= 10
            rest1 += 1
        if rest1 >= 10:
            rest1 -= 10
            whole += 1
        if whole > 99:
            return "100.0%", 10000
        return f"{whole:02d}.{rest1}{rest2}%", whole * 100 + rest1 * 10 + rest2

    @staticmethod
    def avg_moves(path):
        lens = game_lengths(path)
        if not lens:
            return 0
        avg_ply = sum(lens) / len(lens)
        return int(avg_ply + 0.5) // 2

    def engine_stats(self, clean, engine, avg_all):
        wins_w, wins_b = self.winner_games(clean, engine)
        wins = self.merge(wins_w, wins_b)
        draws = self.draw_games(clean, engine)
        n_wins = count_games(wins)
        n_draws = count_games(draws)
        avg_eng = self.avg_moves(wins)

        # --- short wins --------------------------------------------------
        limit = max(30, min(95, avg_all - 15))
        levels = [limit - 5 * i for i in range(5)]  # l1..l5
        le = {}
        for lv in levels:
            le[lv] = count_games(self.extract(wins, [f"-bu{lv}"]))
        # bands: (l5] 100, (l5,l4] 68, (l4,l3] 42, (l3,l2] 27, (l2,l1] 18
        band_n = [
            le[levels[4]],
            le[levels[3]] - le[levels[4]],
            le[levels[2]] - le[levels[3]],
            le[levels[1]] - le[levels[2]],
            le[levels[0]] - le[levels[1]],
        ]
        band_w = [100, 68, 42, 27, 18]
        short_score = sum(self.pct(n, n_wins)[1] * w
                          for n, w in zip(band_n, band_w))
        pct_shorts, _ = self.pct(le[levels[0]], n_wins)

        # --- sacrifices --------------------------------------------------
        w1 = self.extract(wins_w, [f"-y{self.pat['sac1w']}"])
        b1 = self.extract(wins_b, [f"-y{self.pat['sac1b']}"])
        n_sac1 = count_games(w1) + count_games(b1)

        # early sacs: cut the 1+ sac games at early_limit+8 plies and re-find
        early_limit = max(10, avg_all // 2)
        cutw = self.extract(w1, ["--plylimit", str(early_limit + 8)])
        cutb = self.extract(b1, ["--plylimit", str(early_limit + 8)])
        ew = self.extract(cutw, [f"-y{self.pat['sac1w']}"])
        eb = self.extract(cutb, [f"-y{self.pat['sac1b']}"])
        n_early = count_games(ew) + count_games(eb)
        pct_early, px_early = self.pct(n_early, n_sac1)
        early_score = (px_early // 18) * (px_early // 18)
        if avg_all > avg_eng:
            early_score += (avg_all - avg_eng) * 5000

        # categories 1..5, each searched within the previous 1+
        white, black = w1, b1
        cats = {1: self.merge(w1, b1)}
        for n in (2, 3, 4, 5):
            white = self.extract(white, [f"-y{self.pat[f'sac{n}w']}"])
            black = self.extract(black, [f"-y{self.pat[f'sac{n}b']}"])
            cats[n] = self.merge(white, black)
        q9 = self.merge(self.extract(white, [f"-y{self.pat['qsw']}"]),
                        self.extract(black, [f"-y{self.pat['qsb']}"]))

        unique = {9: self.dedupe(q9)}
        unique[5] = self.complement(cats[5], unique[9])
        unique[4] = self.complement(cats[4], cats[5])
        unique[3] = self.complement(cats[3], cats[4])
        unique[2] = self.complement(cats[2], cats[3])
        unique[1] = self.complement(cats[1], cats[2])
        n_cat = {k: count_games(v) for k, v in unique.items()}

        sac_weight = {1: 10, 2: 50, 3: 100, 4: 150, 5: 200, 9: 250}
        sac_score = sum(self.pct(n_cat[k], n_wins)[1] * sac_weight[k]
                        for k in sac_weight)
        n_all_sacs = sum(n_cat.values())
        pct_sacs, _ = self.pct(n_all_sacs, n_wins)

        # --- bad draws ---------------------------------------------------
        # draws that ended before endgame (complement of "final material
        # matches the low-material / endgame pattern")
        ended_late = self.extract(draws, [f"-z{self.pat['no_endgame']}"])
        before_end = self.complement(draws, ended_late)
        # draws where the engine had >= 1 pawn material advantage at any point
        adv_w = self.extract(draws, [f"-Tw{engine}", f"-y{self.pat['sac1b']}"])
        adv_b = self.extract(draws, [f"-Tb{engine}", f"-y{self.pat['sac1w']}"])
        bad2 = self.merge(self.merge(before_end, adv_w), adv_b)
        # ... minus draws where the engine was a pawn down at any point
        dis_w = self.extract(bad2, [f"-Tw{engine}", f"-y{self.pat['sac1w']}"])
        dis_b = self.extract(bad2, [f"-Tb{engine}", f"-y{self.pat['sac1b']}"])
        saved = self.merge(dis_w, dis_b)
        bad_final = self.complement(bad2, saved)
        n_bad = count_games(bad_final)
        pct_bad, _ = self.pct(n_bad, n_draws)
        n_good = n_draws - n_bad
        _, px_good = self.pct(n_good, n_draws)
        gd = px_good // 100
        t = (gd ** 3) // 3000
        bad_score = t * t

        total = short_score + sac_score + early_score + bad_score
        return {
            "engine": engine,
            "eas": total,
            "wins": n_wins,
            "draws": n_draws,
            "avg_win_moves": avg_eng,
            "pct_sacs": pct_sacs,
            "pct_early_sacs": pct_early,
            "pct_shorts": pct_shorts,
            "pct_bad_draws": pct_bad,
            "sacs": n_all_sacs,
            "early_sacs": n_early,
            "shorts": le[levels[0]],
            "bad_draws": n_bad,
            "cat": {k: n_cat[k] for k in (1, 2, 3, 4, 5, 9)},
            "reliable": n_wins >= 50 and n_draws >= 30,
            "components": {
                "sacs": sac_score,
                "early": early_score,
                "shorts": short_score,
                "bad_draws": bad_score,
            },
            "avg_all_wins": avg_all,
            "short_limit": limit,
            "early_limit": early_limit,
        }

    def engines(self, clean):
        names = []
        with open(clean, "r", errors="replace") as f:
            for line in f:
                m = re.match(r'^\[White "([^"]+)"\]', line)
                if m and m.group(1) not in names:
                    names.append(m.group(1))
                m = re.match(r'^\[Black "([^"]+)"\]', line)
                if m and m.group(1) not in names:
                    names.append(m.group(1))
        return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("--engine", action="append", default=[],
                    help="engine name to score; repeatable (default: all)")
    ap.add_argument("--all", action="store_true", help="score every engine")
    ap.add_argument("--pgn-extract", default=os.environ.get("PGN_EXTRACT", DEFAULT_PE))
    ap.add_argument("--patterns", default=DEFAULT_PAT)
    ap.add_argument("--json", default=None)
    ap.add_argument("--keep-unfinished", action="store_true",
                    help="score games with Result '*' (default: drop them)")
    args = ap.parse_args()

    if not os.path.exists(args.pgn_extract):
        sys.exit(f"pgn-extract not found: {args.pgn_extract} (build it or set PGN_EXTRACT)")
    if not os.path.isdir(args.patterns):
        sys.exit(f"pattern directory not found: {args.patterns}")

    with tempfile.TemporaryDirectory(prefix="eas-") as wd:
        sc = EAS(args.pgn_extract, args.patterns, wd)
        src = args.pgn
        dropped = 0
        if not args.keep_unfinished:
            src = os.path.join(wd, "finished.pgn")
            _, dropped = drop_unfinished(args.pgn, src)
        clean = sc.clean(src)
        all_dec = sc.merge(sc.extract(clean, ["-Tr1-0"]),
                           sc.extract(clean, ["-Tr0-1"]))
        avg_all = sc.avg_moves(all_dec)
        names = sc.engines(clean)
        n_games = count_games(clean)
        engines = names if args.all or not args.engine else args.engine
        missing = [e for e in engines if e not in names]
        if missing:
            sys.exit(f"engine(s) not found in PGN: {missing}\nfound: {names}")

        rows = []
        for e in engines:
            rows.append(sc.engine_stats(clean, e, avg_all))

    rows.sort(key=lambda r: -r["eas"])
    print(f"source: {args.pgn}")
    extra = f"   dropped unfinished: {dropped}" if dropped else ""
    print(f"games: {n_games}{extra}")
    print(f"avg length of all wins: {avg_all} moves   "
          f"short-win limit: {rows[0]['short_limit']}   "
          f"early-sac limit: {rows[0]['early_limit']}")
    print()
    hdr = (f"{'rank':>4} {'EAS':>9} {'sacs':>7} {'early':>7} {'shorts':>7} "
           f"{'bad':>7} {'avgW':>5} {'W':>5} {'D':>5}  engine")
    print(hdr)
    print("-" * len(hdr))
    for i, r in enumerate(rows, 1):
        flag = "" if r["reliable"] else "  (low sample)"
        print(f"{i:>4} {r['eas']:>9} {r['pct_sacs']:>7} {r['pct_early_sacs']:>7} "
              f"{r['pct_shorts']:>7} {r['pct_bad_draws']:>7} "
              f"{r['avg_win_moves']:>5} {r['wins']:>5} {r['draws']:>5}  "
              f"{r['engine']}{flag}")
    print()
    for r in rows:
        print(f"  {r['engine']}: sacs={r['sacs']} (Q{r['cat'][9]}/5+{r['cat'][5]}/"
              f"4:{r['cat'][4]}/3:{r['cat'][3]}/2:{r['cat'][2]}/1:{r['cat'][1]}) "
              f"early={r['early_sacs']} shorts={r['shorts']} bad={r['bad_draws']} "
              f"components={r['components']}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"source": args.pgn, "dropped_unfinished": dropped,
                       "avg_all_wins": avg_all, "rows": rows},
                      f, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
