#!/usr/bin/env bash
# Profile-Guided Optimization (PGO) release build for Tempest.
#
# Usage:
#   tools/build_pgo.sh                    # builds with --features embed-net
#   tools/build_pgo.sh ""                 # builds default (non-embedded) release
#   tools/build_pgo.sh "embed-net" /path  # also copies final binary to /path
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CARGO="${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}"
RUSTC="${RUSTC:-$(command -v rustc || echo "$HOME/.cargo/bin/rustc")}"
FEATURES="${1-embed-net}"
OUT_COPY="${2-}"

SYSROOT="$("$RUSTC" --print sysroot)"
HOST="$("$RUSTC" -vV | awk '/^host:/{print $2}')"
PROFDATA="$SYSROOT/lib/rustlib/$HOST/bin/llvm-profdata"
if [[ ! -x "$PROFDATA" ]]; then
    echo "error: llvm-profdata not found at $PROFDATA" >&2
    echo "hint:  rustup component add llvm-tools" >&2
    exit 1
fi

PGO_DIR="$(mktemp -d /tmp/tempest-pgo.XXXXXX)"
trap 'rm -rf "$PGO_DIR"' EXIT
PGO_TARGET="/tmp/tempest-pgo-target"

FEAT_ARGS=()
if [[ -n "$FEATURES" ]]; then
    FEAT_ARGS=(--features "$FEATURES")
fi

echo "==> [1/4] Building instrumented binary (features: ${FEATURES:-none})"
RUSTFLAGS="-C target-cpu=native -C profile-generate=$PGO_DIR" \
    "$CARGO" build --release ${FEAT_ARGS[@]+"${FEAT_ARGS[@]}"} --target-dir "$PGO_TARGET"

INST_BIN="$PGO_TARGET/release/vesper"

echo "==> [2/4] Collecting profile data (bench + deep positions + 4T SMP)"
INIT_CMD=""
if [[ -n "${PGO_NET:-}" ]]; then
    INIT_CMD="setoption name EvalFile value $PGO_NET"
elif [[ "$FEATURES" == *"embed-screlu"* ]]; then
    INIT_CMD=""
elif [[ "$FEATURES" == *"embed-net"* ]]; then
    INIT_CMD="setoption name ChromatEval value false"
elif [[ -f "$ROOT/tools/nets/nn-6877cd24400e.nnue" ]]; then
    INIT_CMD="setoption name EvalFile value $ROOT/tools/nets/nn-6877cd24400e.nnue"
fi

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="$(command -v python3)"
fi

LLVM_PROFILE_FILE="$PGO_DIR/train_%p_%m.profraw" "$PYTHON" - "$INST_BIN" "$INIT_CMD" <<'PY'
import subprocess, sys

bin_path, init_cmd = sys.argv[1], sys.argv[2]
p = subprocess.Popen(
    [bin_path],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True,
    bufsize=1,
)

def send(cmd, wait_prefix=None):
    p.stdin.write(cmd + "\n")
    p.stdin.flush()
    if wait_prefix is None:
        return
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith(wait_prefix):
            break

send("uci", "uciok")
if init_cmd:
    send(init_cmd)
send("setoption name Hash value 64")
send("isready", "readyok")
send("bench", "bench nodes")
send("ucinewgame")

positions = [
    ("startpos", "go depth 14"),
    ("fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "go depth 14"),
    ("fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "go depth 16"),
    ("fen r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", "go depth 14"),
    ("fen r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8", "go depth 14"),
]
for pos, go in positions:
    send(f"position {pos}")
    send(go, "bestmove")

send("setoption name Threads value 4")
send("isready", "readyok")
for pos, go in [
    ("fen r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8", "go movetime 800"),
    ("fen 4rrk1/1ppq1ppp/p1np1n2/2b1p3/2B1P3/2NP1N1P/PPP1QPP1/R1B2RK1 w - - 0 10", "go movetime 800"),
]:
    send(f"position {pos}")
    send(go, "bestmove")

send("quit")
p.wait(timeout=10)
PY

echo "==> [3/4] Merging LLVM profiles"
"$PROFDATA" merge -o "$PGO_DIR/merged.profdata" "$PGO_DIR"/*.profraw

echo "==> [4/4] Building PGO-optimized release binary"
RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_DIR/merged.profdata" \
    "$CARGO" build --release ${FEAT_ARGS[@]+"${FEAT_ARGS[@]}"}

if [[ -n "$OUT_COPY" ]]; then
    cp "$ROOT/target/release/vesper" "$OUT_COPY"
    echo "==> Copied PGO binary to $OUT_COPY"
fi

echo "==> Done: $ROOT/target/release/vesper"
