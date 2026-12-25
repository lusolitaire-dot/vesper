#!/usr/bin/env bash
# Ready-to-run home SPRT gauntlet for Wave-2 isolated search toggles (12-core M6).
# Usage:
#   bash tools/sprt_wave2.sh [engine_bin] [net_path] [workers]
#
# Tests each toggle independently against default (0) at 25k nodes/move,
# H0=0.0, H1=+10.0 Elo, using the 1,400-position combined opening suite.
set -euo pipefail

BIN="${1:-./target/release/vesper}"
NET="${2:-tools/nets/tempest-screlu-1536x10hm-v3.bin}"
WORKERS="${3:-10}"
STARTS="/tmp/sprt_1400.txt"

if [ ! -f "$STARTS" ]; then
    cat tools/data/game_selection.txt tools/data/game_validation.txt > "$STARTS"
fi

TOGGLES=(
    "qs_evasion_v2=1"
    "skip_quiets_lmp=1"
    "asp_v2=1"
    "lin_cap_see=1"
    "opp_worsening=1"
    "nmp_verify=1"
    "countermove=1"
    "hindsight_lmr=1"
    "corr_complexity=1"
)

SEED=20261230
for T in "${TOGGLES[@]}"; do
    NAME="${T%=*}"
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
