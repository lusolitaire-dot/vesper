# Vesper `v1.4-exp` — SPRT Verification Workspace

This branch is the experimental workspace for **Vesper `v1.4`** search patches on top of **Vesper `1.3.0`** (`origin/main` @ `b4aa4a3`).

The patches are split into **atomic commits** so each change can be verified independently (as well as combined) with large-scale SPRT runs.

## Patches to Verify

| Order | Commit | Patch | Summary | Preliminary Local 1T Note |
| :---: | :---: | :--- | :--- | :--- |
| Base | `b4aa4a3` | Vesper `1.3.0` | Released baseline (`origin/main`) | Reference |
| 1/2 | `7d9f4df` | **Low-Ply History (`/5`)** | `low_ply_hist: [ply 0..4][(from << 6) \| to]`, aged `ply 2→0, 3→1` halved per iteration, added to quiet ordering as `score += low_ply_hist / 5`. | `+20.9 Elo` (needs large SPRT) |
| 2/2 | `99caaa2` | **Sharp-position expansion** | Computes `corrplexity = \|corrected_eval - raw_damped\|`; widens RFP margin by `((corrplexity - 20).max(0) * 3) / 4 + 35 * tt_pv` and lightens LMR by `((corrplexity - 20) * 10).min(1536)` when `corrplexity > 20`. | `+7.8 Elo` stacked (needs large SPRT) |

> **Combined diff vs `1.3.0`:** `src/search.rs` only (`+37 / -3` lines).  
> **Note:** `Vesper 1.4` has **not** been released yet — `origin/main` stays on `1.3.0` until these patches pass verification.

## Required NNUE Net

Download the official `v1.3.0` net (no weights are stored in git):

- [`vesper-v6-1024-deep-psqt.bin`](https://github.com/lusolitaire-dot/vesper/releases/download/v1.3.0/vesper-v6-1024-deep-psqt.bin)

## Build Instructions

Build **baseline** (`b4aa4a3`) and **test** (`7d9f4df` or `99caaa2`) binaries from separate worktrees:

```bash
# Baseline (Vesper 1.3.0)
git worktree add ../vesper-base b4aa4a3
cd ../vesper-base
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vesper
cp target/release/vesper ../vesper_base

# Patch 1/2 only (Low-Ply History)
git worktree add ../vesper-p1 7d9f4df
cd ../vesper-p1
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vesper
cp target/release/vesper ../vesper_p1

# Patch 1/2 + 2/2 combined (v1.4-exp HEAD)
cd ../vesper
git checkout v1.4-exp
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin vesper
cp target/release/vesper ../vesper_v14
```

To embed the net directly into the binary instead of passing `EvalFile`:

```bash
VESPER_NET=/path/to/vesper-v6-1024-deep-psqt.bin \
  RUSTFLAGS="-C target-cpu=native" \
  cargo build --release --features embed-screlu --bin vesper
```

## Running Massive SPRT

### Option A: `fastchess` (Recommended for Multi-Core SPRT)

```bash
# Example: STC 10+0.1, pentanomial SPRT [0, 5], alpha=beta=0.05
fastchess \
  -engine cmd=./vesper_v14 name=v14_exp option.EvalFile=/path/to/vesper-v6-1024-deep-psqt.bin \
  -engine cmd=./vesper_base name=v130_base option.EvalFile=/path/to/vesper-v6-1024-deep-psqt.bin \
  -each tc=10+0.1 proto=uci option.Hash=16 option.Threads=1 \
  -openings file=UHO_Lichess_4852_v1.epd format=epd order=random \
  -sprt elo0=0 elo1=5 alpha=0.05 beta=0.05 \
  -games 2 -rounds 20000 -repeat -recover \
  -concurrency 8 \
  -ratinginterval 100
```

For Patch 2/2 isolation (testing sharp expansion **on top of** Patch 1/2), pit `vesper_v14` (`99caaa2`) against `vesper_p1` (`7d9f4df`).

### Option B: Bundled Python Runner (`tools/sprt.py`)

```bash
python3 tools/sprt.py \
  --a-engine ./vesper_base \
  --b-engine ./vesper_v14 \
  --net /path/to/vesper-v6-1024-deep-psqt.bin \
  --pairs 2000 \
  --tc 10+0.1 \
  --elo0 0 --elo1 5 \
  --workers 8 \
  --out sprt_v14_result.json
```

(Or omit `--tc` and pass `--nodes 25000` for deterministic fixed-node SPRT.)

## Suggested Follow-Up Candidate (Not Yet Applied)

- **QS checking-capture exemption (`VarA`):** In `src/search.rs` `qsearch` (around lines 1815–1830 on `v1.4-exp`), delta pruning and negative SEE pruning currently run before checking whether a capture gives check. A narrow candidate patch is to keep SPSA-tuned QS margins and exempt only checking captures from those two rules, then run a dedicated SPRT against `v1.3.0` / `v1.4-exp`.

## What to Report Back

Please share for each run:
- Exact pair of commit SHAs (`base` vs `test`)
- Opening book & TC (or fixed nodes), Hash, Threads, concurrency
- Final **pentanomial** counts `[LL, LD, DD/WL, WD, WW]`, **Elo ± CI**, **LLR** (bounds `[-2.94, +2.94]`), and **SPRT verdict** (`H1 accepted` / `H0 accepted` / `stopped`)
- Any crashes, timeouts, or illegal moves
