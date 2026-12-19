#!/usr/bin/env python3
"""Extract the value-head weights from Chromatique v4.1.0's .native model file
into a Rust include (src/chromatique_weights.rs).

The native file layout (see chromatique_eval.cpp::load_bytes):
  96-byte header (magic "CHROMA4\\0", dims [820,512,32,1968], sha, checksum),
  then COUNT float32 (value network + policy head), then the separate policy
  encoder (N*H+H floats), then P*6 bytes of move names. We only need the
  value network: FT weights [820][512], FT bias [512], W2 [32][512],
  b2 [32], value weights [32], value bias, linear/direct weights [820],
  direct bias. Policy weights are skipped (search does not use them).

Usage: .venv/bin/python tools/gen_chromatique_weights.py
"""
import struct

SRC = "/Users/SumSophia/Desktop/Chromatique-v4.1.0/weights/chromatique-v4.1.0.native"
DST = "/Users/SumSophia/Desktop/tempest/src/chromatique_weights.rs"

N, H, K, P = 820, 512, 32, 1968
O_FT = 0
O_B1 = N * H
O_W2 = O_B1 + H
O_B2 = O_W2 + H * K
O_VALUE = O_B2 + K
O_VBIAS = O_VALUE + K
O_LINEAR = O_VBIAS + 1
VALUE_COUNT = O_LINEAR + N + 1  # through direct bias


def main():
    d = open(SRC, "rb").read()
    assert d[:8] == b"CHROMA4\x00", d[:8]
    w = struct.unpack_from(f"<{VALUE_COUNT}f", d, 96)
    with open(DST, "w") as fh:
        fh.write("//! Auto-generated Chromatique v4.1.0 value-network weights\n")
        fh.write("//! (first-layer, second-layer, output, linear path).\n")
        fh.write("//! Source: tools/gen_chromatique_weights.py — regenerate, do not edit.\n\n")
        fh.write(f"pub const N_IN: usize = {N};\npub const HIDDEN: usize = {H};\npub const K_OUT: usize = {K};\n\n")
        fh.write(f"pub const FT: &[{ 'f32' }] = &[\n")
        for i in range(0, O_B1, 8):
            fh.write("    " + ", ".join(repr(x) for x in w[i : i + 8]) + ",\n")
        fh.write("];\n\n")
        for name, off, n in [
            ("B1", O_B1, H),
            ("W2", O_W2, H * K),
            ("B2", O_B2, K),
            ("VALUE_W", O_VALUE, K),
            ("VALUE_BIAS", O_VBIAS, 1),
            ("LINEAR", O_LINEAR, N),
            ("LINEAR_BIAS", O_LINEAR + N, 1),
        ]:
            if n == 1:
                fh.write(f"pub const {name}: f32 = {w[off]!r};\n\n")
            else:
                fh.write(f"pub const {name}: &[{ 'f32' }] = &[\n")
                for i in range(off, off + n, 8):
                    fh.write("    " + ", ".join(repr(x) for x in w[i : i + 8]) + ",\n")
                fh.write("];\n\n")
    print(f"wrote {DST}: FT {O_B1} floats, ends at {VALUE_COUNT}")


if __name__ == "__main__":
    main()
