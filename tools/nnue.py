#!/usr/bin/env python3
"""HalfKP NNUE reference implementation (must match `src/nnue.rs` exactly).

This module is the single source of truth for the feature encoding and the
integer forward pass.  The Rust engine and the trainer both use this layout:

    features = 64 king buckets * 10 relative piece types * 64 squares
             = 40960 per perspective
    FT: 40960 x 512 (int16, shared by both perspectives)
    L1: 1024 -> 32 (int8)
    OUT: 32 -> 1 (int32)

Integer scales:
    ft  : w16 = round(w * 1024);  act = clamp(acc >> 7, 0, 255)
    l1  : w8  = round(w * 128);   h   = clamp((sum >> 6) + b1, 0, 255)
    out : w32 = round(w * 256);   y   = (sum >> 12) + b2

Blob layout (little endian):
    32-byte header: b"TNN1", version=1, ft_in, l1, h, shift0, shift1, shift2
    w_ft[ft_in*l1] int16      b_ft[l1] int32
    w1[h*2*l1] int8           b1[h] int32
    w2[h] int32               b2 int32

Usage:
    python tools/nnue.py make-test-net /tmp/test.nnue [seed]
    python tools/nnue.py eval /tmp/test.nnue "<fen>"
    python tools/nnue.py features "<fen>"
"""

import struct
import sys

import chess
import numpy as np

FT_IN = 40960
L1 = 512
H = 32
SHIFT0 = 7
SHIFT1 = 6
SHIFT2 = 12
MAGIC = b"TNN1"
VERSION = 1
HEADER = 32

# python-chess piece types 1..6 -> HalfKP relative base 0..4 (king excluded).
PT = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def mirror(sq, perspective):
    return sq ^ 56 if perspective == chess.BLACK else sq


def feature_indices(board, perspective):
    """List of HalfKP indices (0..40959) for one perspective."""
    king = board.king(perspective)
    if king is None:
        raise ValueError("missing king")
    base = mirror(king, perspective) * 640
    out = []
    for pt, rel in PT.items():
        for color in (chess.WHITE, chess.BLACK):
            off = rel if color == perspective else rel + 5
            for sq in board.pieces(pt, color):
                out.append(base + off * 64 + mirror(sq, perspective))
    return out


def both_features(board):
    """Features for [side-to-move, opponent], matching the Rust evaluator."""
    stm = board.turn
    return feature_indices(board, stm), feature_indices(board, stm ^ 1)


class Net:
    def __init__(self, w_ft, b_ft, w1, b1, w2, b2,
                 shift0=SHIFT0, shift1=SHIFT1, shift2=SHIFT2):
        self.w_ft = np.asarray(w_ft, dtype=np.int16).reshape(FT_IN, L1)
        self.b_ft = np.asarray(b_ft, dtype=np.int32).reshape(L1)
        self.w1 = np.asarray(w1, dtype=np.int8).reshape(H, 2 * L1)
        self.b1 = np.asarray(b1, dtype=np.int32).reshape(H)
        self.w2 = np.asarray(w2, dtype=np.int32).reshape(H)
        self.b2 = int(b2)
        self.shift0 = int(shift0)
        self.shift1 = int(shift1)
        self.shift2 = int(shift2)

    # ---------------------------------------------------------------- inference
    def evaluate_features(self, f0, f1):
        acc = np.empty((2, L1), dtype=np.int32)
        for p, feats in enumerate((f0, f1)):
            acc[p] = self.b_ft
            if feats:
                acc[p] += self.w_ft[np.asarray(feats, dtype=np.int64)].sum(axis=0, dtype=np.int32)
        act = np.clip(acc >> self.shift0, 0, 255).astype(np.int32).reshape(2 * L1)
        hidden = (self.w1.astype(np.int32) @ act) >> self.shift1
        hidden = np.clip(hidden + self.b1, 0, 255)
        out = int((self.w2.astype(np.int64) @ hidden.astype(np.int64)) >> self.shift2) + self.b2
        return max(-30000, min(30000, out))

    def evaluate(self, board):
        f0, f1 = both_features(board)
        return self.evaluate_features(f0, f1)

    # ---------------------------------------------------------------- file I/O
    def to_blob(self):
        assert self.w_ft.shape == (FT_IN, L1)
        assert self.b_ft.shape == (L1,)
        assert self.w1.shape == (H, 2 * L1)
        assert self.b1.shape == (H,)
        assert self.w2.shape == (H,)
        parts = [
            MAGIC,
            struct.pack("<7I", VERSION, FT_IN, L1, H,
                        self.shift0, self.shift1, self.shift2),
            self.w_ft.astype("<i2").tobytes(),
            self.b_ft.astype("<i4").tobytes(),
            self.w1.astype("i1").tobytes(),
            self.b1.astype("<i4").tobytes(),
            self.w2.astype("<i4").tobytes(),
            struct.pack("<i", self.b2),
        ]
        blob = b"".join(parts)
        assert len(blob) == blob_len()
        return blob

    def save(self, path):
        with open(path, "wb") as f:
            f.write(self.to_blob())

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            blob = f.read()
        return cls.from_blob(blob)

    @classmethod
    def from_blob(cls, blob):
        if len(blob) != blob_len():
            raise ValueError(f"expected {blob_len()} bytes, got {len(blob)}")
        if blob[:4] != MAGIC:
            raise ValueError("bad magic")
        ver, ft_in, l1, h, s0, s1, s2 = struct.unpack("<7I", blob[4:HEADER])
        if (ver, ft_in, l1, h) != (VERSION, FT_IN, L1, H):
            raise ValueError("dimension mismatch")
        off = HEADER

        def take(n, dtype):
            nonlocal off
            a = np.frombuffer(blob, dtype=dtype, count=n, offset=off).copy()
            off += a.nbytes
            return a

        w_ft = take(FT_IN * L1, "<i2")
        b_ft = take(L1, "<i4")
        w1 = take(H * 2 * L1, "i1")
        b1 = take(H, "<i4")
        w2 = take(H, "<i4")
        (b2,) = struct.unpack_from("<i", blob, off)
        return cls(w_ft, b_ft, w1, b1, w2, b2, s0, s1, s2)


def blob_len():
    return HEADER + FT_IN * L1 * 2 + L1 * 4 + H * 2 * L1 + H * 4 + H * 4 + 4


def random_net(seed=1, scale=0.5):
    """A random net, used only to prove Rust/Python parity.  Scales are chosen
    large enough that activations vary and clamping is exercised."""
    rng = np.random.default_rng(seed)
    w_ft = np.clip(np.round(rng.normal(0, scale, (FT_IN, L1)) * 1024), -32768, 32767).astype(np.int16)
    b_ft = np.clip(np.round(rng.normal(0, 0.05, L1) * 1024), -2**31, 2**31 - 1).astype(np.int32)
    w1 = np.clip(np.round(rng.normal(0, scale, (H, 2 * L1)) * 128), -127, 127).astype(np.int8)
    b1 = np.round(rng.normal(0, 1.0, H) * 16).astype(np.int32)
    w2 = np.round(rng.normal(0, 1.0, H) * 256).astype(np.int32)
    b2 = int(rng.integers(-100, 101))
    return Net(w_ft, b_ft, w1, b1, w2, b2)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "make-test-net":
        path = sys.argv[2]
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        net = random_net(seed)
        net.save(path)
        print(f"wrote {path} ({blob_len()} bytes, seed {seed})")
    elif cmd == "eval":
        net = Net.load(sys.argv[2])
        board = chess.Board(sys.argv[3])
        print(net.evaluate(board))
    elif cmd == "features":
        board = chess.Board(sys.argv[2])
        f0, f1 = both_features(board)
        print("stm ", f0)
        print("opp ", f1)
    else:
        print(f"unknown command {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
