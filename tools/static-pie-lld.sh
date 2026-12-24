#!/usr/bin/env bash
# Link a fully static PIE with rust-lld.
#
# Android only executes position-independent binaries, so a plain static musl
# ELF (ET_EXEC) is rejected there. rustc's aarch64-unknown-linux-musl target
# still links crt1.o; static PIE needs the self-relocating rcrt1.o start file.
set -euo pipefail

RUSTC="${RUSTC:-rustc}"
SYSROOT="$("$RUSTC" --print sysroot)"
HOST="$("$RUSTC" -vV | awk '/^host:/{print $2}')"
RUST_LLD="$SYSROOT/lib/rustlib/$HOST/bin/rust-lld"
if [[ ! -x "$RUST_LLD" ]]; then
    echo "error: rust-lld not found at $RUST_LLD" >&2
    exit 1
fi

args=()
for a in "$@"; do
    case "$a" in
        */crt1.o|crt1.o) args+=("${a%crt1.o}rcrt1.o") ;;
        */crtbegin.o|crtbegin.o) args+=("${a%crtbegin.o}crtbeginS.o") ;;
        */crtend.o|crtend.o) args+=("${a%crtend.o}crtendS.o") ;;
        -static|--static|-no-pie|--no-pie|-pie|--pie) ;;
        *) args+=("$a") ;;
    esac
done

exec "$RUST_LLD" "${args[@]}" -pie --no-dynamic-linker --static
