#!/usr/bin/env bash
# Ready-to-run home SPRT gauntlet for Wave-2 isolated search/eval toggles (12-core M6).
# Usage:
#   bash tools/sprt_wave2.sh [engine_bin] [net_path] [workers] [tier]
#     tier = "tier1" (default: top 4 highest-EV candidates from 1T pre-screen)
#            "all"   (full 13-entry gauntlet ordered strictly by 1T pre-screen EV)
#
# Tests each candidate independently against default (0) at 25k nodes/move,
# H0=0.0, H1=+10.0 Elo, using the 1,400-position combined opening suite.
set -euo pipefail

BIN="${1:-./target/release/vesper}"
NET="${2:-tools/nets/tempest-screlu-1536x10hm-v3.bin}"
WORKERS="${3:-10}"
TIER="${4:-tier1}"
STARTS="/tmp/sprt_1400.txt"

if [ ! -f "$STARTS" ]; then
    cat tools/data/game_selection.txt tools/data/game_validation.txt > "$STARTS"
fi

# Tier 1: Zero-regression & highest-EV winners from 1T pre-screen (v3-1536 & v4-320):
#   - hindsight_lmr=1:  -3.94% d12 (v3), -11.04% d12 (v4), 30/36 tactics on both!
#   - endgame_scale=1:  -4.07% d12 (v3),  -2.77% d12 (v4), 30/36 tactics (0 diff) on both!
#   - hindsight_lmr=1,endgame_scale=1: super-additive -8.72% (v3) / -14.33% (v4), 30/36!
#   - opp_worsening=1:  -5.08% d12 (v3),  -5.19% d12 (v4), strong Stockfish RFP signal.
TIER1=(
    "hindsight_lmr=1"
    "endgame_scale=1"
    "hindsight_lmr=1,endgame_scale=1"
    "opp_worsening=1"
)

# Tier 2: Safe / targeted search refinements (30/36 or strong node reduction):
TIER2=(
    "nmp_verify=1"
    "mate_threat=1"
    "qs_evasion_v2=1"
    "fail_low_bonus=1"
    "skip_quiets_lmp=1"
)

# Tier 3: Exploratory / lower-EV candidates (run after Tier 1-2):
TIER3=(
    "countermove=1"
    "asp_v2=1"
    "lin_cap_see=1"
    "corr_complexity=1"
)

if [ "$TIER" = "all" ]; then
    TOGGLES=("${TIER1[@]}" "${TIER2[@]}" "${TIER3[@]}")
else
    TOGGLES=("${TIER1[@]}")
fi

SEED=20261230
for T in "${TOGGLES[@]}"; do
    NAME="${T//,/__}"
    NAME="${NAME//=/-}"
    OUT="/tmp/sprt_wave2_${NAME}.json"
    echo "================================================================"
    echo "=== SPRT Wave-2: $T (workers=$WORKERS, 25k nodes, [0, +10]) ==="
    echo "================================================================"
    python3 tools/sprt.py \
        --a-engine "$BIN" \
        --b-engine "$BIN" \
        --a-params "$T" \
        --net "$NET" \
        --starts "$STARTS" \
        --pairs 1200 \
        --round-pairs 200 \
        --nodes 25000 \
        --workers "$WORKERS" \
        --hash 64 \
        --elo0 0 \
        --elo1 10 \
        --seed "$SEED" \
        --out "$OUT"
    SEED=$((SEED + 1))
done
