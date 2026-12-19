#!/usr/bin/env python3
"""Reference reader/evaluator for Stockfish 15 NNUE nets (HalfKAv2_hm).

This is the authoritative Python description of the inference arithmetic that
`src/nnue.rs` must reproduce bit-exactly.

Net file layout (all little endian), as read by Stockfish 15:

  header:  u32 version (0x7AF32F20), u32 hash, u32 desc_len, desc bytes
  FT:      u32 hash, i16 bias[1024],
           i16 weight[22528][1024], i32 psqt[22528][8]
  8 x stack: u32 hash, i32 fc0_bias[16], i8 fc0_w[16][1024],
             i32 fc1_bias[32], i8 fc1_w[32][32],
             i32 fc2_bias[1],  i8 fc2_w[1][32]

Inference (per Stockfish 15):

  bucket  = (piece_count - 1) / 4
  psqt    = (psqtAcc[stm][bucket] - psqtAcc[!stm][bucket]) / 2     (C++ trunc div)
  output  = clamp(acc[stm][j], 0, 127) * clamp(acc[stm][j+512], 0, 127) >> 7
  fc0     = fc0_bias + fc0_w @ output                              (i32)
  act     = clamp(fc0 >> 6, 0, 127)                                (i8)
  fc1     = fc1_bias + fc1_w @ act                                 (i32)
  act1    = clamp(fc1 >> 6, 0, 127)                                (i8)
  fc2     = fc2_bias + fc2_w @ act1                                (i32)
  fwd     = fc0[15] * (600*16) / (127*64)                          (C++ trunc div)
  value   = (psqt + fc2[0] + fwd) / 16                              (C++ trunc div)

`value` is in Stockfish internal units (pawn = 208, see PawnValueEg).
UCI centipawns are value * 100 / 208.
"""

import struct

import chess

FT_HALF = 1024          # feature transformer half dimensions
FT_IN = 22528           # HalfKAv2_hm input dimensions (64 * 704 / 2)
PSQT_BUCKETS = 8
LAYER_STACKS = 8
PS_NB = 704             # piece-square slots per king bucket (11 * 64)
VERSION = 0x7AF32F20

PIECE_SLOT = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
              chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}


def _orient(perspective, s, ksq):
    return s ^ (56 if perspective == chess.BLACK else 0) ^ (
        7 if chess.square_file(ksq) < 4 else 0)


def _piece_base(perspective, color, ptype):
    slot = PIECE_SLOT[ptype]
    if ptype == chess.KING:
        return 10 * 64
    us = color == perspective
    return slot * 128 + (0 if us else 64)


def _king_bucket(oriented_ksq):
    return (7 - chess.square_rank(oriented_ksq)) * 4 + (
        7 - chess.square_file(oriented_ksq))


def feature_index(perspective, square, color, ptype, ksq):
    ok = _orient(perspective, ksq, ksq)
    return (_orient(perspective, square, ksq)
            + _piece_base(perspective, color, ptype)
            + PS_NB * _king_bucket(ok))


def active_features(board, perspective):
    ksq = board.king(perspective)
    out = []
    for sq, piece in board.piece_map().items():
        out.append(feature_index(perspective, sq, piece.color, piece.piece_type, ksq))
    return out


def _trunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class SfNet:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self._parse()

    def _parse(self):
        d = self.data
        off = 0
        version, hashv, dlen = struct.unpack_from("<III", d, off)
        off += 12
        if version != VERSION:
            raise ValueError(f"bad net version {version:#x}")
        self.description = d[off:off + dlen].decode("ascii", "replace")
        off += dlen
        self._skip_hash()  # placeholder, offsets tracked below

        def u32():
            nonlocal off
            v = struct.unpack_from("<I", d, off)[0]
            off += 4
            return v

        def i16(n):
            nonlocal off
            v = struct.unpack_from(f"<{n}h", d, off)
            off += 2 * n
            return v

        def i32(n):
            nonlocal off
            v = struct.unpack_from(f"<{n}i", d, off)
            off += 4 * n
            return v

        def i8(n):
            nonlocal off
            v = struct.unpack_from(f"<{n}b", d, off)
            off += n
            return v

        u32()  # FT hash
        self.ft_bias = i16(FT_HALF)
        self.ft_weight = i16(FT_IN * FT_HALF)
        self.psqt = i32(FT_IN * PSQT_BUCKETS)
        self.stacks = []
        for _ in range(LAYER_STACKS):
            u32()
            fc0_b = i32(16)
            fc0_w = i8(16 * FT_HALF)
            fc1_b = i32(32)
            fc1_w = i8(32 * 32)
            fc2_b = i32(1)
            fc2_w = i8(1 * 32)
            self.stacks.append((fc0_b, fc0_w, fc1_b, fc1_w, fc2_b, fc2_w))
        if off != len(d):
            raise ValueError(f"net size mismatch: parsed {off}, file {len(d)}")

    def _skip_hash(self):
        pass

    def _accumulate(self, board, perspective):
        acc = list(self.ft_bias)
        ps = [0] * PSQT_BUCKETS
        for idx in active_features(board, perspective):
            base = idx * FT_HALF
            w = self.ft_weight
            for j in range(FT_HALF):
                acc[j] += w[base + j]
            pb = idx * PSQT_BUCKETS
            for k in range(PSQT_BUCKETS):
                ps[k] += self.psqt[pb + k]
        return acc, ps

    def evaluate(self, board):
        """Return the raw Stockfish 15 NNUE value (internal units, pawn = 208)."""
        stm = board.turn
        n = len(board.piece_map())
        bucket = (n - 1) // 4
        acc_us, psqt_us = self._accumulate(board, stm)
        acc_them, psqt_them = self._accumulate(board, not stm)
        psqt = _trunc_div(psqt_us[bucket] - psqt_them[bucket], 2)

        fc0_b, fc0_w, fc1_b, fc1_w, fc2_b, fc2_w = self.stacks[bucket]
        act = [0] * 1024
        for j in range(512):
            s0 = _clamp(acc_us[j], 0, 127)
            s1 = _clamp(acc_us[j + 512], 0, 127)
            act[j] = (s0 * s1) >> 7
        for j in range(512):
            s0 = _clamp(acc_them[j], 0, 127)
            s1 = _clamp(acc_them[j + 512], 0, 127)
            act[512 + j] = (s0 * s1) >> 7

        fc0 = []
        for i in range(16):
            s = fc0_b[i]
            row = i * FT_HALF
            for j in range(FT_HALF):
                s += fc0_w[row + j] * act[j]
            fc0.append(s)

        act0 = [0] * 32
        for i in range(16):
            act0[i] = _clamp(fc0[i] >> 6, 0, 127)

        fc1 = []
        for i in range(32):
            s = fc1_b[i]
            row = i * 32
            for j in range(32):
                s += fc1_w[row + j] * act0[j]
            fc1.append(s)

        act1 = [_clamp(v >> 6, 0, 127) for v in fc1]

        out = fc2_b[0] + sum(fc2_w[j] * act1[j] for j in range(32))

        fwd = _trunc_div(fc0[15] * (600 * 16), 127 * (1 << 6))
        return _trunc_div(psqt + out + fwd, 16)

    def uci_cp(self, board):
        """Centipawns the way Stockfish's UCI reports them (pawn = 100)."""
        return _trunc_div(self.evaluate(board) * 100, 208)


if __name__ == "__main__":
    import sys
    net = SfNet(sys.argv[1] if len(sys.argv) > 1 else "tools/nets/nn-6877cd24400e.nnue")
    print("description:", net.description)
    b = chess.Board()
    v = net.evaluate(b)
    print(f"startpos value {v}  uci cp {net.uci_cp(b)}")
