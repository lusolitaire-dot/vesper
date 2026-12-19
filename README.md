<p align="center">
  <img src="assets/vesper-logo.jpg" alt="Vesper" width="200" />
</p>

<h1 align="center">Vesper</h1>

**Vesper** is a from-scratch, aggressively styled **Rust chess engine** with its own Bullet-trained **SCReLU NNUE** (64-byte-aligned, fused single-pass **NEON / AVX-512BW / AVX2 / SSE2** kernels), tuned for high throughput (**3.35× faster than Stockfish 19** on Apple M1; **1.19× faster than SF19** on Xeon Platinum 8573C with AVX-512+PGO) and near-parity branching efficiency (**`1.0008×` SF19** asymptotic `d6→d14` per-ply EBF).

- **Authors:** lusolitaire-dot & Antigravity
- **License:** GPL-3.0-only
- **Latest Release:** **Vesper 1.0.0** — self-contained Apple Silicon binary + `vesper-v2-1024x10hm.bin` (15.0 MB original net, **EAS `464,593`**)

---

## Highlights & Benchmarks

All measurements on Apple M1 (4P+4E cores, 8 GB RAM, AC power, Hash 64 MB).

### Speed — Kiwipete (`Hash 64 MB`)

**Apple M1** (4P+4E, `go movetime 1000`):
| Engine | 1T Depth | 1T NPS | 4T Depth | 4T NPS |
|---|---:|---:|---:|---:|
| **Vesper 1.0 (`v2-200`, 15 MB)** | `d19` | **`1,178,797`** *(3.35×)* | `d19` | **`4,347,404`** *(3.04×)* |
| Vesper search + SF15 net (47 MB) | `d20` | `1,013,841` *(2.88×)* | `d20` | `3,575,324` *(2.50×)* |
| Stockfish 19 | `d18` | `351,538` | `d19` | `1,430,441` |

**Intel Xeon Platinum 8573C** (4 vCPU, AVX-512+VNNI, `go movetime 3000`, GitHub Actions):
| Engine | 1T Depth | 1T NPS | 4T Depth | 4T NPS |
|---|---:|---:|---:|---:|
| **Vesper (`v2-200`, AVX-512+PGO)** | `d20` | **`942,235`** *(1.19×)* | `d24` | **`2,374,840`** *(1.12×)* |
| Vesper (`v2-200`, AVX2+PGO) | `d20` | `896,012` *(1.13×)* | `d24` | `2,197,834` *(1.04×)* |
| Vesper (`v2-200`, SSE2) | `d20` | `772,424` *(0.98×)* | `d21` | `1,987,699` *(0.94×)* |
| Stockfish 19 (`universal`) | `d23` | `789,552` | `d22` | `2,113,911` |

**AMD EPYC 9V74** (4 vCPU, Zen 4, `go movetime 3000`, pre-fusion run):
| Engine | 1T Depth | 1T NPS | 4T Depth | 4T NPS |
|---|---:|---:|---:|---:|
| **Vesper (`v2-200`, AVX2+PGO)** | `d20` | **`1,058,125`** *(1.06×)* | `d25` | **`2,857,393`** *(0.98×)* |
| Stockfish 19 (`universal`) | `d24` | `997,741` | `d23` | `2,912,794` |

### Search Efficiency vs Stockfish 19 (1T, Hash 64)
- **Asymptotic `d6→d14` per-ply EBF (30 positions):** Vesper **`1.5803`** vs SF19 `1.5790` (**`1.0008×`**)
- **Depth-12 geo nodes (200 positions):** `v2-200` (SPSA `scale=164`) **`43,788`** (`EBF 2.4366`, `1.0936×` SF19) — **20.2% smaller** than SF15's net (`54,857`)
- **Node ratio vs SF19 collapses with depth:** `d10: 2.83×` → `d12: 2.39×` → `d13: 2.13×` → **`d14: 1.89×`**

### Strength
| Matchup | Format | Result | Elo |
|---|---|---|---:|
| **Vesper 1.0 (`v2-200`)** vs Stockfish 19 (`UCI_Elo=3190`) | `4T 4+0.04` (32g) | `+20 =10 -2` (`25.0/32`) | **`+221.1`** *(~3411)* |
| **Vesper 1.0 (`v2-200`, SPSA)** vs Vesper + SF15 net | `4T 6+0.06` (64g) | `+3 =52 -9` (`29.0/64`) | `−32.7` *(0 flags)* |
| Vesper search + SF15 net vs Stockfish 19 (`UCI_Elo=3190`) | `4T 4+0.04` (32g) | `+22 =8 -2` (`26.0/32`) | **`+254.7`** *(~3445)* |
| Vesper search + SF15 net vs **full-strength SF19** | `4T 4+0.04` (32g) | `+0 =18 -14` (`9.0/32`) | **`−163.0`** |
| Vesper search + SF15 net vs **full-strength SF19** | `1T 50k` nodes (32g) | `+0 =14 -18` (`7.0/32`) | `−221.1` |
| Vesper search + SF15 net vs **full-strength SF19** | `1T depth 12` (32g) | `+0 =24 -8` (`12.0/32`) | **`−88.7`** *(75% draws)* |

### Style — Official EAS V6.0 (360 full games, `tools/eas.py`)
| Engine | **EAS V6.0** | Sacs | Early Sacs | Short Wins | Avg Win Len |
|---|---:|---:|---:|---:|---:|
| **Vesper 1.0 (`v2-200`)** | **`464,593`** | **`9.80%`** | **`80.00%`** | **`35.29%`** | **`57` moves** |
| Vesper + SF15 net | `140,295` | `4.57%` | `12.50%` | `19.43%` | `66` moves |

*Both engines cleared the official EAS threshold (`50+` wins, `30+` draws). Vesper `v2` is **3.31× more aggressive** than Stockfish 15.*

---

## Architecture

- **Board & Movegen:** Bitboards, deterministic runtime magic bitboards, 16-bit packed moves, incremental Zobrist hashing, lazy `MaybeUninit` move lists.
- **Search (`src/search.rs`):**
  - Iterative-deepening PVS with aspiration windows and root PVS at all depths (NNUE mode)
  - Transposition table (64-byte 4-entry buckets) with aging and `tt_pv`
  - Precomputed `64×64` fractional LMR table (1024ths of a ply)
  - `do_deeper` / `do_shallower` LMR re-searches + `cutoff_cnt` reduction bonus
  - PV & non-PV singular extensions, double extensions, multi-cut, and negative extensions
  - Bitboard threat-aware quiet move ordering & LMR (`Position::opponent_threats()`)
  - Safe quiet-check ordering (`Position::check_squares()`) + TT-cutoff quiet history bonuses
  - 4D threat-indexed butterfly history + 5-ply continuation history + pawn history + correction history (`pawn`, `nonpawn`, `cont`)
  - RFP, razoring, ProbCut, NMP, LMP, futility, capture futility, history pruning, SEE pruning, losing-capture full LMR
  - Lazy SMP with staggered helper depth schedules, subtle parameter diversity, best-thread voting, and macOS P-core QoS hints
- **Evaluation (`src/screlu.rs`):**
  - Original Bullet-trained `(768×10hm → HL)×2 → SCReLU → 8` architecture
  - Auto-detects **`HL = 768` (`11.3 MB`)**, **`HL = 1024` (`15.0 MB`)**, and **`HL = 1536` (`22.6 MB`)**
  - Dual AArch64 NEON kernels (overflow-free fast `vmulq_s16` + `vmlal_s16` when `max(|l1w|) ≤ 128`, safe `i32` fallback otherwise)
  - Per-bucket Finny accumulator cache (`40` entries) for near-free king moves & bucket flips
  - Training notebooks included in `tools/train_tempest_screlu_*_colab.ipynb`

---

## Quick Start

### Use Prebuilt Release
Download `vesper-v1.0.0-macos-arm64` from the [Releases](https://github.com/lusolitaire-dot/vesper/releases) page — the `v2` SCReLU net is **embedded inside**, so it runs directly in any UCI GUI (BanksiaGUI, En Croissant, CuteChess, Arena, etc.) with zero setup.

### Build from Source
```bash
# Portable build (loads any SCReLU .bin via EvalFile)
cargo build --release

# Self-contained build with embedded SCReLU net
VESPER_NET=/path/to/vesper-v2-1024x10hm.bin \
  cargo build --release --features embed-screlu

# Profile-Guided Optimization (PGO) build (requires llvm-tools)
tools/build_pgo.sh embed-screlu
```

### Run Tests & Bench
```bash
cargo test --release
./target/release/vesper bench
```

### Key UCI Options
| Option | Type | Default | Notes |
|---|---|---:|---|
| `Hash` | spin | `16` | Transposition table size in MB (`1..2048`) |
| `Threads` | spin | `1` | Lazy SMP worker count (`1..8`) |
| `Move Overhead` | spin | `25` | Time-management buffer in ms (`0..1000`) |
| `EvalFile` | string | `<embedded>` / `<empty>` | Path to a SCReLU `.bin` net (`HL = 768/1024/1536`) |
| `ScreluScale` | spin | `164` | Output centipawn scale (`100..600`) |
| `UCI_ShowWDL` | check | `false` | Emit `wdl W D L` in `info` lines |
| `SearchParams` | string | `<defaults>` | Override search parameters (for SPRT/SPSA tuning) |

For maximum strength with `vesper-v2-1024x10hm.bin`, you can optionally pass the SPSA-tuned parameters:
```
setoption name SearchParams value rfp_mult=72,rfp_improving=49,razor_mult=486,probcut_margin=201,qs_delta=194,futility_base=109,futility_mult=96,lmp_base=340,lmr_base=119,lmr_div=175,nmp_base=33,nmp_eval_div=152,asp_delta=20,corr_scale=105,cut_lmr=2242,screlu_scale=164
```

---

## Roadmap
- **Vesper `v3` (`HL = 1536`, 22.6 MB):** Pure-strength net trained on 4 months (`Jan–Apr`) of `linrock/test80-2024` (320 superbatches, zero draw down-sampling) — engine support already built in.
- Cross-platform release builds (Linux x86_64 AVX2, Windows x86_64).
- Deep-head NNUE architecture exploration (`1024 → 16 → 32 → 1`).

---

## Acknowledgements
- **[bullet](https://github.com/jw1912/bullet)** by `jw1912` for the blazing-fast CUDA NNUE trainer.
- **[linrock/test80-2024](https://huggingface.co/datasets/linrock/test80-2024)** for the high-quality Lc0 + Stockfish 7-piece TB binpacks.
- **Stefan Pohl** for the [EAS V6.0](https://www.sp-cc.de/eas-ratinglist.htm) aggressiveness benchmark.
- The open-source computer chess community (Chess Programming Wiki, Stockfish, Viridithas, Alexandria, Stormphrax) for foundational search and NNUE ideas.
