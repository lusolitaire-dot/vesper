<p align="center">
  <img src="assets/vesper-logo.jpg" alt="Vesper" width="200" />
</p>

<h1 align="center">Vesper</h1>

**Vesper** is a from-scratch, aggressively styled **Rust chess engine** with its own Bullet-trained **SCReLU NNUE** (64-byte-aligned, fused single-pass **NEON / AVX-512BW / AVX2 / SSE2** kernels), tuned for high throughput (**3.35× faster than Stockfish 19** on Apple M1; **1.19× faster than SF19** on Xeon Platinum 8573C with AVX-512+PGO) and near-parity branching efficiency (**`1.0008×` SF19** asymptotic `d6→d14` per-ply EBF).

- **Authors:** lusolitaire-dot & Antigravity
- **License:** GPL-3.0-only
- **Latest Release:** **Vesper 1.3.1** — self-contained PGO builds for **Windows (AVX-512/AVX2/POPCNT)**, **Linux (x86-64 AVX-512/AVX2 + ARM64)**, **Android ARM64 (NEON + dotprod)**, and **macOS Apple Silicon** with embedded **`vesper-v6-1024-deep-psqt.bin`**. Closes **+56.6 Elo** on Official Stockfish 15 over `v1.3.0` (`-147.2` → **`-90.6 ± 26.1 Elo`** at `2.0+0.02`) via critical search/TT/qsearch soundness fixes, smooth 50-move damping + improved time management (`+8.7 Elo`), Low-Ply History + sharp-position expansion, and a 3-part bit-identical speed pack (**`2.51M NPS`** PGO on Apple M6, `+8.8%` over baseline), plus forward-compatible `VESPER7` (`16hm`, `HL<=2048`) NNUE loader support.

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
- **Depth-12 geo nodes (200 positions):** `v3-320` (`HL = 1536`) **`44,915`** (`EBF 2.4417`) — **7.6% smaller** than `v2-200` (`48,587`) and **17.4% smaller** than SF15's net (`54,347`)
- **Node ratio vs SF19 collapses with depth:** `d10: 2.83×` → `d12: 2.39×` → `d13: 2.13×` → **`d14: 1.89×`**

### Strength
| Matchup | Format | Result | Elo |
|---|---|---|---:|
| **Vesper 1.3.1 (`v6-1024`, PGO)** vs **Official Stockfish 15** | `1T 2.0+0.02` (200g, M6) | `74.5/200` (`37.2%`, `65%` draws) | **`−90.6 ± 26.1`** *(+56.6 vs `v1.3.0`)* |
| **Vesper 1.3.0 (`v6-1024 Deep+PSQT`)** vs Vesper 1.2.1 (`v3-1536`) | `1T 2.0+0.02` (400g, M6) | `207.5/400` (`51.9%`, `LLR=+1.62`) | **`+13.0`** |
| **Vesper 1.2 (`v3-1536`)** vs Vesper 1.1 (`v3-1536` baseline) | `1T 25ms/move` (600g SPRT) | `329.5/600` (`54.9%`, `LLR=+5.07`) | **`+34.3`** |
| **Vesper 1.2 (`v3-1536`)** vs **Official Stockfish 15** | `1T 50ms/move` (300g, M6) | `120.5/300` (`40.2%`, `28%` draws) | **`−69.2`** *(~3480–3500)* |
| **Vesper 1.2 (`v4-600`, `HL=2048`)** vs **Official Stockfish 15** | `1T 50ms/move` (300g, M6) | `114.5/300` (`38.2%`, `27%` draws) | `−83.8` |
| **Vesper 1.2 (`v4-600`, `HL=2048`)** vs `v3-1536` (equal nodes) | `1T 25k` nodes (1,600g SPRT) | `817.5/1600` (`51.1%`) | **`+7.6`** *(33/36 GM tactics)* |
| **Vesper `v3` SPSA** vs `v2` SPSA (on `v3-320`) | `1T 25k` nodes (600g SPRT) | `328.0/600` (`54.7%`, `LLR=-3.68`) | **`+32.5`** |
| **Vesper `v3-320` (`HL=1536`)** vs `v2-200` (`HL=1024`) | `1T 25k` nodes (800g SPRT) | `413.5/800` (`51.7%`, `LLR=-2.08`) | **`+11.7`** |
| **Vesper 1.1 (`v3-320`)** vs Vesper + SF15 net (2 matches combined) | `4T 6+0.06` (128g) | `+22 =65 -41` (`54.5/128`, `0` flags) | `−52.0` |
| Vesper 1.1 (`v3-320` + `v2` SPSA) vs Vesper + SF15 net | `4T 6+0.06` (64g) | `+15 =29 -20` (`29.5/64`, `0` flags) | `−27.2` |
| Vesper 1.1 (`v3-320` + `v3` SPSA, defaults) vs Vesper + SF15 net | `4T 6+0.06` (64g) | `+7 =36 -21` (`25.0/64`, `0` flags) | `−77.2` |
| **Vesper 1.0 (`v2-200`)** vs Stockfish 19 (`UCI_Elo=3190`) | `4T 4+0.04` (32g) | `+20 =10 -2` (`25.0/32`) | **`+221.1`** *(~3411)* |
| Vesper 1.0 (`v2-200`, SPSA) vs Vesper + SF15 net | `4T 6+0.06` (64g) | `+3 =52 -9` (`29.0/64`) | `−32.7` *(0 flags)* |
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

- **Board & Movegen:** Bitboards, compact offset magic bitboards (with x86-64 `BMI2 PEXT` hardware path), zero-magic bitboard pin/legality & check detection (`is_legal_fast` / `gives_check_fast`), dedicated check-evasion movegen (`generate_evasions`), full **Chess960 (Fischer Random)** support, 16-bit packed moves, incremental Zobrist hashing, lazy `MaybeUninit` move lists.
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
  - Auto-detects **`HL = 768` (`11.3 MB`)**, **`HL = 1024` (`15.0 MB`)**, **`HL = 1536` (`22.6 MB`)**, and **`HL = 2048` (`30.1 MB`)**
  - Dual AArch64 NEON, 4×-unrolled x86-64 AVX-512BW, AVX2, and fused SSE2 kernels (overflow-free fast `i16` path when `max(|l1w|) ≤ 128`, safe `i32` fallback otherwise)
  - Per-bucket Finny accumulator cache (`40` entries) for near-free king moves & bucket flips
  - Training notebooks included in `tools/train_tempest_screlu_*_colab.ipynb`

---

## Quick Start

### Use Prebuilt Release
Download the self-contained binary for your platform from the [Releases](https://github.com/lusolitaire-dot/vesper/releases) page (**Windows AVX-512/AVX2/POPCNT**, **Linux AVX-512/AVX2**, or **macOS ARM64**) — the `v3` SCReLU net (`HL = 1536`, 22.6 MB) and SPSA-tuned defaults are **baked right inside**, so it runs at full strength in any UCI GUI (BanksiaGUI, En Croissant, CuteChess, Arena, etc.) with zero setup.

### Build from Source
```bash
# Portable build (loads any SCReLU .bin via EvalFile)
cargo build --release

# Self-contained build with embedded SCReLU net
VESPER_NET=/path/to/vesper-v3-1536x10hm.bin \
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
| `Hash` | spin | `16` | Transposition table size in MB (`1..16384`, exact MB via Lemire fast-range) |
| `Clear Hash` | button | — | Clear transposition table and search histories |
| `Threads` | spin | `1` | Lazy SMP worker count (`1..64`) |
| `MultiPV` | spin | `1` | Report top `N` principal variations (`1..64`) |
| `Ponder` | check | `false` | Support `go ponder`, `ponderhit`, and `bestmove X ponder Y` |
| `OwnBook` | check | `false` | Enable native Polyglot `.bin` opening book |
| `BookFile` | string | `<empty>` | Path to Polyglot `.bin` opening book |
| `BookBestMove` | check | `false` | Play highest-weight book move (`false` = weighted random) |
| `BookDepth` | spin | `20` | Maximum fullmove number to consult the opening book (`1..100`) |
| `Move Overhead` | spin | `25` | Time-management buffer in ms (`0..1000`) |
| `EvalFile` | string | `<embedded>` / `<empty>` | Path to a SCReLU `.bin` net (`HL = 768/1024/1536/2048`) |
| `ScreluScale` | spin | `160` | Output centipawn scale (`100..600`) |
| `UCI_Chess960` | check | `false` | Fischer Random Chess (X-FEN / Shredder-FEN, king-to-rook castling) |
| `UCI_ShowWDL` | check | `false` | Emit calibrated material-aware `wdl W D L` in `info` lines |
| `SyzygyPath` | string | `<empty>` | Path(s) to Syzygy `.rtbw`/`.rtbz` endgame tablebases (`:` / `;` separated) |
| `SyzygyProbeDepth` | spin | `1` | Minimum search depth to probe Syzygy WDL tables (`1..100`) |
| `SyzygyProbeLimit` | spin | `7` | Maximum piece count for Syzygy probing (`0..7`) |
| `Syzygy50MoveRule` | check | `true` | Respect 50-move draw rule for cursed wins / blessed losses |
| `SearchParams` | string | `<defaults>` | Override search parameters (for SPRT/SPSA tuning) |

**Vesper 1.2.0** ships with `v3` SPSA-tuned defaults plus SPRT-verified `skip_quiets_lmp=1` (+11.5 Elo), `lin_cap_see=1` (+7.2 Elo), and `endgame_scale=1` (+3.6 Elo) baked directly into `SearchParams::default()`, along with specialized NEON / AVX-512BW / AVX2 Finny & multi-ply SCReLU kernels (**2.58M 1T NPS** on Apple M6), full `UCI_Chess960`, calibrated `UCI_ShowWDL`, native Polyglot opening books, `MultiPV` (`1..64`), `Ponder`, `go searchmoves` / `go mate`, Lemire exact-MB TT (`16 GB` max), and the zero-dependency offline **Vesper Studio** web GUI (`tools/vesper_studio.py`).

---

## Roadmap
- Deep-head NNUE architecture exploration (`(768×10hm → 768/1024)×2 → 16 → 32 → 1`).
- Further `v5` net scaling & search tuning for CCRL Blitz / 40/15.

---

## Acknowledgements
- **[bullet](https://github.com/jw1912/bullet)** by `jw1912` for the blazing-fast CUDA NNUE trainer.
- **[linrock/test80-2024](https://huggingface.co/datasets/linrock/test80-2024)** for the high-quality Lc0 + Stockfish 7-piece TB binpacks.
- **Stefan Pohl** for the [EAS V6.0](https://www.sp-cc.de/eas-ratinglist.htm) aggressiveness benchmark.
- The open-source computer chess community (Chess Programming Wiki, Stockfish, Viridithas, Alexandria, Stormphrax) for foundational search and NNUE ideas.
