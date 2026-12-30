#!/usr/bin/env python3
"""Convert a Bullet `alnitak_val_320` checkpoint (`quantised.bin`) to exact `ALNV0001` binary.

Matches `src/mcts_value.rs` bit-for-bit (exact 8,034,432 bytes).
Bullet column-major layout for a bucketed affine `(NUM_BUCKETS * OUT, IN)`:
  flat[in_idx * (NUM_BUCKETS * OUT) + b * OUT + out_idx]
ALNV0001 per-bucket layout:
  for b in 0..8:
    l1_w[b]: (32, 512) i8 row-major (out * 512 + in)
    l1_b[b]: (32,) f32
    l2_w[b]: (32, 32) f32 row-major
    l2_b[b]: (32,) f32
    l3_w[b]: (3, 32) f32 row-major
    l3_b[b]: (3,) f32
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path
import numpy as np

MAGIC = b"ALNV0001"
INPUT_SIZE = 7680
HL = 512
L1_OUT = 32
L2_OUT = 32
L3_OUT = 3
B = 8
QA = 255
QB = 64
TOTAL_BYTES = 8_034_432


def convert(in_path: Path, out_path: Path) -> None:
    raw = in_path.read_bytes()
    off = 0

    def take(dtype, count):
        nonlocal off
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).copy()
        off += arr.nbytes
        return arr

    # l0w: Bullet stores (HL, INPUT_SIZE) col-major -> linear [in_idx * HL + h_idx] = row-major (INPUT_SIZE, HL)
    l0w = take("<i2", INPUT_SIZE * HL)
    l0b = take("<i2", HL)

    # Head tensors: Bullet stores (B * OUT, IN) col-major -> reshape(IN, B, OUT) -> transpose(1, 2, 0) = (B, OUT, IN)
    l1w = take(np.int8, HL * B * L1_OUT).reshape(HL, B, L1_OUT).transpose(1, 2, 0)
    l1b = take("<f4", B * L1_OUT).reshape(B, L1_OUT)
    l2w = take("<f4", L1_OUT * B * L2_OUT).reshape(L1_OUT, B, L2_OUT).transpose(1, 2, 0)
    l2b = take("<f4", B * L2_OUT).reshape(B, L2_OUT)
    l3w = take("<f4", L2_OUT * B * L3_OUT).reshape(L2_OUT, B, L3_OUT).transpose(1, 2, 0)
    l3b = take("<f4", B * L3_OUT).reshape(B, L3_OUT)

    if off != len(raw):
        # Bullet may pad to 64 bytes
        pad = len(raw) - off
        assert 0 <= pad < 64, f"Unexpected trailing bytes: {pad} (consumed {off} / {len(raw)})"

    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<6I", HL, L1_OUT, L2_OUT, B, QA, QB)
    buf += l0w.astype("<i2").tobytes()
    buf += l0b.astype("<i2").tobytes()
    for b in range(B):
        buf += np.ascontiguousarray(l1w[b], dtype=np.int8).tobytes()
        buf += np.ascontiguousarray(l1b[b], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(l2w[b], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(l2b[b], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(l3w[b], dtype="<f4").tobytes()
        buf += np.ascontiguousarray(l3b[b], dtype="<f4").tobytes()

    assert len(buf) == TOTAL_BYTES, f"Bad output size {len(buf)} != {TOTAL_BYTES}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    print(f"Exported {out_path} ({len(buf):,} bytes) from {in_path} (consumed {off:,}/{len(raw):,} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: export_bullet_alnv.py <quantised.bin> <out.bin>")
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
