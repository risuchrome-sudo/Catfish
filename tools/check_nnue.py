#!/usr/bin/env python3
"""Cross-check fixture for the Rust inference path.

Writes nets/test.nnue (fixed pseudo-random weights) and tests/nnue_expected.txt
holding a few boards with the centipawns this Python implementation computes.
tests/nnue.rs must reproduce those numbers exactly from the Rust side.
"""

import os
import struct

import numpy as np

PIECES = b"PNBRQKpnbrqk"
BUCKETS = 32
HIDDEN = 256
N_OUT = 16
OUT_DIV = 653

BOARDS = [
    "RNBQKBNR" + "PPPPPPPP" + "........" * 4 + "pppppppp" + "rnbqkbnr",
    "R...K..R" + ".PPPPPPP" + "........" + "...Q...." + "....p..n" + "........" + "pppp.ppp" + "r.bqkb.r",
    "........" + "........" + "..n....." + "...P...." + ".....P.." + "........" + "........" + "........",
]
SIDES = ["w", "b", "w"]


def bucket_for(board, persp_is_black):
    """King bucket, matching nnue::bucket: mirror first, then file x rank pair."""
    k = board.find("k" if persp_is_black else "K")
    if k < 0:
        k = 0
    if persp_is_black:
        k ^= 56
    return (k & 7) + 8 * ((k >> 3) // 2)


def feature(persp_is_black, piece, sq, bucket):
    if not persp_is_black:
        base = piece * 64 + sq
    else:
        mirrored = piece + 6 if piece < 6 else piece - 6
        base = mirrored * 64 + (sq ^ 56)
    return bucket * 768 + base


def main():
    rng = np.random.default_rng(12345)
    w1 = (rng.standard_normal((BUCKETS, 768, HIDDEN)) * 3.0).astype(np.float32)
    b1 = (rng.standard_normal(HIDDEN) * 0.5 + 0.5).astype(np.float32)
    w2 = (rng.standard_normal((2 * HIDDEN, N_OUT)) * 3.0).astype(np.float32)
    b2 = (rng.standard_normal(N_OUT) * 0.5 + 0.5).astype(np.float32)
    w3 = (rng.standard_normal(N_OUT) * 3.0).astype(np.float32)
    b3 = np.float32(0.05)

    w1i = np.round(w1 * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b1i = np.round(b1 * 1024).astype(np.int32)
    w2i = np.round(np.ascontiguousarray(w2.T) * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b2i = np.round(b2 * 1024 * 255).astype(np.int32)
    w3i = np.round(w3 * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b3i = int(round(float(b3) * 1024 * 255))

    os.makedirs("nets", exist_ok=True)
    with open("nets/test.nnue", "wb") as f:
        f.write(b"CFNN")
        f.write(struct.pack("<IIII", 3, HIDDEN, N_OUT, OUT_DIV))
        f.write(w1i.astype("<i2").tobytes())
        f.write(b1i.astype("<i4").tobytes())
        f.write(w2i.astype("<i2").tobytes())
        f.write(b2i.astype("<i4").tobytes())
        f.write(w3i.astype("<i2").tobytes())
        f.write(np.array([b3i], "<i4").tobytes())

    # Reference numbers are computed from the bytes that were just written, at
    # the same offsets the Rust loader uses, so the two paths compare fairly.
    blob = open("nets/test.nnue", "rb").read()
    o = 20
    w1i = np.frombuffer(blob[o : o + BUCKETS * 768 * HIDDEN * 2], dtype="<i2").astype(np.int64)
    w1i = w1i.reshape(BUCKETS * 768, HIDDEN)
    o += BUCKETS * 768 * HIDDEN * 2
    b1i = np.frombuffer(blob[o : o + HIDDEN * 4], dtype="<i4")
    o += HIDDEN * 4
    w2i = np.frombuffer(blob[o : o + 2 * HIDDEN * N_OUT * 2], dtype="<i2").astype(np.int64)
    w2i = w2i.reshape(N_OUT, 2 * HIDDEN)
    o += 2 * HIDDEN * N_OUT * 2
    b2i = np.frombuffer(blob[o : o + N_OUT * 4], dtype="<i4")
    o += N_OUT * 4
    w3i = np.frombuffer(blob[o : o + N_OUT * 2], dtype="<i2").astype(np.int64)
    o += N_OUT * 2
    b3i = int(np.frombuffer(blob[o : o + 4], dtype="<i4")[0])

    rows = []
    for board, side in zip(BOARDS, SIDES):
        assert len(board) == 64, (board, len(board))
        stm = 1 if side == "b" else 0
        halves = []
        for persp in (0, 1):
            persp_black = persp == 1
            bkt = bucket_for(board, persp_black)
            acc = b1i.astype(np.int64).copy()
            for sq in range(64):
                ch = board[sq]
                if ch == ".":
                    continue
                piece = PIECES.index(ch.encode())
                acc += w1i[feature(persp_black, piece, sq, bkt)].astype(np.int64)
            halves.append(np.clip((acc * 255) >> 10, 0, 255))
        a1 = np.concatenate(halves) if stm == 0 else np.concatenate(halves[::-1])
        y_raw = b2i.astype(np.int64) + w2i.astype(np.int64) @ a1
        a2 = np.clip(y_raw >> 10, 0, 255)
        raw = b3i + int(a2 @ w3i.astype(np.int64))
        cp = int(raw / OUT_DIV) if raw >= 0 else -int(-raw / OUT_DIV)
        rows.append(f"{board} {side} {cp}")

    os.makedirs("tests", exist_ok=True)
    with open("tests/nnue_expected.txt", "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
