#!/usr/bin/env python3
"""Policy prior v6: v4 features + per-node context interactions.

Why v6: 5x training data (20k positions) moved held-out top-1 only
23.2% -> 24.6%, and training accuracy equals holdout accuracy (25.2% vs
25.8%). The head is *underfitting*: it cannot express which of two identical
piece/square moves is better, because it has no access to position context.

v6 keeps every v4 feature and adds only information that (a) changes the
answer for the same move and (b) is cheap to compute **once per node** as
masks, then tested per move with a single bitboard `and`:

  context (per node)            feature (per move)
  ----------------------------  -----------------------------------------
  phase bucket                  existing
  enemy / own king ring (2)     to in ring              x phase  (8)
  pinned pieces of stm          from pinned             x phase  (4)
  enemy pawn attack mask        from attacked by pawn   x phase  (4)
  enemy pawn attack mask        to attacked by pawn     x phase  (4)
  own pawn attack mask          to supported by pawn    x phase  (4)
  open / half-open files        to on file              x phase  (8)
  passed-pawn push squares      pawn push lands there            (2)
  capture move                  (attacker, victim)               (36)
  capture move                  victim defended by pawn          (6)
  knight/king move              (piece, delta class)           (48)

Total 1,586 + 128 = 1,714. Everything is computable in Rust with bitboards
and magic lookups; nothing needs make/unmake, so the ordering gate in
`Searcher::policy_active` keeps the NPS cost negligible.

Usage:
  .venv/bin/python tools/policy_train5.py --features v6 \
      --priors tools/data/lc0_prior_20k.jsonl --out tools/data/policy_v6.json
"""
import chess

from policy_train import featurise, phase_bucket
from policy_train4 import featurise4, see_sign, NFEAT4

NFEAT6 = NFEAT4 + 128

OFF_RING_ENEMY = NFEAT4            # 8
OFF_RING_OWN = OFF_RING_ENEMY + 8  # 4
OFF_PINNED = OFF_RING_OWN + 4      # 4
OFF_FROM_PAWN = OFF_PINNED + 4     # 4
OFF_TO_PAWN = OFF_FROM_PAWN + 4    # 4
OFF_TO_OWN_PAWN = OFF_TO_PAWN + 4  # 4
OFF_TO_FILE = OFF_TO_OWN_PAWN + 4  # 8
OFF_PASSED = OFF_TO_FILE + 8       # 2
OFF_AV = OFF_PASSED + 2            # 36
OFF_VICTIM_PAWN_DEF = OFF_AV + 36  # 6
OFF_DELTA = OFF_VICTIM_PAWN_DEF + 6  # 48

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
       chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20_000}

# ---- per-node context ------------------------------------------------------


def _ring_2(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    m = 0
    for df in (-2, -1, 0, 1, 2):
        for dr in (-2, -1, 0, 1, 2):
            ff, rr = f + df, r + dr
            if 0 <= ff < 8 and 0 <= rr < 8:
                m |= 1 << chess.square(ff, rr)
    return m


RING2 = [_ring_2(sq) for sq in range(64)]


def _pawn_attacks(color, pawn_bb):
    m = 0
    b = pawn_bb
    while b:
        sq = (b & -b).bit_length() - 1
        b &= b - 1
        for df in (-1, 1):
            f, r = chess.square_file(sq) + df, chess.square_rank(sq) + (1 if color else -1)
            if 0 <= f < 8 and 0 <= r < 8:
                m |= 1 << chess.square(f, r)
    return m


def _passed_pushes(board, color):
    """Destination squares of passed-pawn pushes (one step)."""
    enemy_pawns = int(board.pieces(chess.PAWN, not color))
    m = 0
    for sq in chess.SquareSet(int(board.pieces(chess.PAWN, color))):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        blocked = False
        for df in (-1, 0, 1):
            ff = f + df
            if not (0 <= ff < 8):
                continue
            ranks = range(r + 1, 8) if color else range(0, r)
            for rr in ranks:
                if enemy_pawns & (1 << chess.square(ff, rr)):
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            continue
        nr = r + 1 if color else r - 1
        if 0 <= nr < 8:
            m |= 1 << chess.square(f, nr)
    return m


class Ctx:
    __slots__ = ("pb", "enemy_ring", "own_ring", "pinned", "from_pawn",
                 "to_pawn", "own_pawn", "open_files", "half_open", "passed")

    def __init__(self, board):
        stm, opp = board.turn, not board.turn
        self.pb = phase_bucket(board)
        self.enemy_ring = RING2[board.king(opp)]
        self.own_ring = RING2[board.king(stm)]
        pinned = 0
        for sq in chess.SquareSet(int(board.occupied_co[stm])):
            if board.is_pinned(stm, sq):
                pinned |= 1 << sq
        self.pinned = pinned
        my_pawns = int(board.pieces(chess.PAWN, stm))
        opp_pawns = int(board.pieces(chess.PAWN, opp))
        self.to_pawn = _pawn_attacks(opp, opp_pawns)
        self.own_pawn = _pawn_attacks(stm, my_pawns)
        self.from_pawn = self.to_pawn
        op = hp = 0
        for f in range(8):
            file_bb = 0
            for r in range(8):
                file_bb |= 1 << chess.square(f, r)
            if my_pawns & file_bb:
                continue
            if opp_pawns & file_bb:
                hp |= file_bb
            else:
                op |= file_bb
        self.open_files, self.half_open = op, hp
        self.passed = _passed_pushes(board, stm)

    def features(self, board, move):
        idx = featurise4(board, move)
        pb = self.pb
        to_sq, from_sq = move.to_square, move.from_square
        to_bit, from_bit = 1 << to_sq, 1 << from_sq
        pt = board.piece_type_at(from_sq)

        if self.enemy_ring & to_bit:
            idx.append(OFF_RING_ENEMY + pb)
        if self.own_ring & to_bit:
            idx.append(OFF_RING_ENEMY + 4 + pb)
        if self.pinned & from_bit:
            idx.append(OFF_PINNED + pb)
        if self.from_pawn & from_bit:
            idx.append(OFF_FROM_PAWN + pb)
        if self.to_pawn & to_bit:
            idx.append(OFF_TO_PAWN + pb)
        if self.own_pawn & to_bit:
            idx.append(OFF_TO_OWN_PAWN + pb)
        if self.open_files & to_bit:
            idx.append(OFF_TO_FILE + pb)
        elif self.half_open & to_bit:
            idx.append(OFF_TO_FILE + 4 + pb)
        if self.passed & to_bit and pt == chess.PAWN:
            idx.append(OFF_PASSED + (1 if board.is_capture(move) else 0))

        if board.is_capture(move):
            victim = board.piece_type_at(to_sq)
            if victim is None:  # en passant
                victim = chess.PAWN
            idx.append(OFF_AV + (pt - 1) * 6 + (victim - 1))
            if self.to_pawn & to_bit:
                idx.append(OFF_VICTIM_PAWN_DEF + victim - 1)

        # (piece, move-delta class) for the short-range pieces, where the
        # geometry of the destination is what distinguishes moves.
        if pt in (chess.KNIGHT, chess.KING):
            df = chess.square_file(to_sq) - chess.square_file(from_sq)
            dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
            cls = _delta_class(df, dr)
            idx.append(OFF_DELTA + (pt - 1) * 8 + cls)
        return idx


def _delta_class(df, dr):
    """8 classes for knight/king deltas (sign-preserving octant + distance)."""
    if df == 0 and dr == 0:
        return 0
    adx, ady = abs(df), abs(dr)
    if adx == ady:
        return 1 if df > 0 else 2
    if adx == 0:
        return 3 if dr > 0 else 4
    if ady == 0:
        return 5 if df > 0 else 6
    if adx > ady:
        return 5 if df > 0 else 6
    return 3 if dr > 0 else 4


def featurise6(board, move, ctx=None):
    if ctx is None:
        ctx = Ctx(board)
    return ctx.features(board, move)


__all__ = ["featurise6", "NFEAT6", "Ctx", "featurise4", "featurise",
           "phase_bucket", "see_sign"]
