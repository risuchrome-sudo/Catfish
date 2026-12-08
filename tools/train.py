#!/usr/bin/env python3
"""Train Catfish's learned evaluation.

Reads labelled position files (`catfish datagen` search scores, or Stockfish
static evaluations from `tools/label_sfeval.py`), fits a
32 king buckets x 768 -> H -> K -> 1 network (both perspectives feeding the
output layer) and writes quantised integer weights the engine loads directly.

Input lines look like:
    64 squares, a1 first   w|b   score_in_centipawns
"""

import argparse
import glob
import struct

import numpy as np

PIECES = b"PNBRQKpnbrqk"
BUCKETS = 32
HIDDEN = 256
OUT = 16
OUTPUT_SCALE = 2000.0  # network output unit -> centipawns
OUT_DIV = int(round(1024 * 255 / OUTPUT_SCALE))

PMAP = np.full(256, 255, dtype=np.uint8)
for i, ch in enumerate(PIECES):
    PMAP[ch] = i

KING_W = PIECES.index(ord("K"))
KING_B = PIECES.index(ord("k"))


def _bucket_of(ks, buckets):
    """King bucket: 32 = exact file x rank pair; 16 = 4x4 region."""
    if buckets == 16:
        return ((ks & 7) // 2 + 4 * ((ks >> 3) // 2)).astype(np.uint8)
    return ((ks & 7) + 8 * ((ks >> 3) // 2)).astype(np.uint8)


def load(paths, limit=None, buckets=BUCKETS):
    lines = []
    for p in paths:
        with open(p, "rb") as f:
            blob = f.read()
        lines.extend([l for l in blob.split(b"\n") if len(l) >= 68])
    if limit and len(lines) > limit:
        rng = np.random.default_rng(1)
        idx = rng.choice(len(lines), limit, replace=False)
        lines = [lines[i] for i in idx]
    n = len(lines)

    boards = np.frombuffer(b"".join(l[:64] for l in lines), dtype=np.uint8)
    boards = boards.reshape(n, 64)
    stm = np.frombuffer(b"".join(l[65:66] for l in lines), dtype=np.uint8)
    score = np.array([int(l[67:]) for l in lines], dtype=np.int32)

    pidx = PMAP[boards]  # (n, 64) piece index or 255
    sq = np.arange(64, dtype=np.uint32)
    black = stm == ord("b")

    # One feature row per perspective, mirrored like nnue::feature.
    feats = np.full((2, n, 64), 0xFFFF, dtype=np.uint16)
    bkt = np.zeros((2, n), dtype=np.uint8)
    for persp in (0, 1):
        mirror = persp == 1
        s = (sq ^ 56) if mirror else sq
        pi = pidx.astype(np.int64)
        if mirror:
            pi = np.where(pi == 255, 255, (pi + 6) % 12)
        f = (pi.astype(np.uint32) * 64 + s).astype(np.uint16)
        f[pi == 255] = 0xFFFF
        feats[persp] = f
        want = KING_B if mirror else KING_W
        is_king = pidx == want
        ks = np.where(is_king.any(axis=1), is_king.argmax(axis=1), 0).astype(np.uint32)
        ks = np.where(mirror, ks ^ 56, ks)
        bkt[persp] = _bucket_of(ks, buckets)

    # Targets stay side-to-move relative, which is what both perspectives
    # together are trained to produce.
    return feats, bkt, black.astype(np.int64), score.astype(np.float32)


def dense(f):
    x = np.zeros((f.shape[0], 768), dtype=np.float32)
    rows = np.repeat(np.arange(f.shape[0]), 64)
    cols = f.ravel()
    ok = cols != 0xFFFF
    x[rows[ok], cols[ok]] = 1.0
    return x


def batches(feats, bkt, stm, target, bs, rng, buckets=BUCKETS):
    n = feats.shape[1]
    order = rng.permutation(n)
    for i in range(0, n, bs):
        sel = order[i : i + bs]
        xs = np.stack([dense(feats[p][sel]) for p in (0, 1)])
        yield xs, bkt[:, sel], stm[sel], target[sel]


class Net:
    def __init__(self, seed=0, hidden=HIDDEN):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.w1 = (rng.standard_normal((BUCKETS, 768, hidden)) * (1.0 / np.sqrt(768))).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.w2 = (rng.standard_normal((2 * hidden, OUT)) * (1.0 / np.sqrt(2 * hidden))).astype(np.float32)
        self.b2 = np.zeros(OUT, np.float32)
        self.w3 = (rng.standard_normal(OUT) * (1.0 / np.sqrt(OUT))).astype(np.float32)
        self.b3 = np.float32(0.0)
        self.params = ["w1", "b1", "w2", "b2", "w3", "b3"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, xs, bkt, stm):
        h = []
        for p in (0, 1):
            acc = np.tile(self.b1, (xs.shape[1], 1))
            for b in range(BUCKETS):
                sel = bkt[p] == b
                if sel.any():
                    acc[sel] += xs[p][sel] @ self.w1[b]
            h.append(np.clip(acc, 0.0, 1.0))
        lead = stm == 0
        hs = np.where(lead[:, None], np.hstack(h), np.hstack(h[::-1]))
        y = np.clip(hs @ self.w2 + self.b2, 0.0, 1.0)
        o = y @ self.w3 + self.b3
        return h, hs, y, o

    def predict(self, xs, bkt, stm):
        return self.forward(xs, bkt, stm)[3] * OUTPUT_SCALE

    def step(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p, g in grads.items():
            self.m[p] = b1 * self.m[p] + (1 - b1) * g
            self.v[p] = b2 * self.v[p] + (1 - b2) * g * g
            mhat = self.m[p] / (1 - b1**self.t)
            vhat = self.v[p] / (1 - b2**self.t)
            setattr(self, p, getattr(self, p) - lr * mhat / (np.sqrt(vhat) + eps))


def train(net, feats, bkt, stm, target, epochs, lr, bs, seed=0, wd=1e-6):
    rng = np.random.default_rng(seed)
    n = feats.shape[1]
    steps_per_epoch = max(1, (n + bs - 1) // bs)
    total_steps = steps_per_epoch * epochs
    step = 0
    for ep in range(epochs):
        total = 0.0
        seen = 0
        for xs, bb, ss, tb in batches(feats, bkt, stm, target, bs, rng):
            tt = np.clip(tb / OUTPUT_SCALE, -1.0, 1.0)
            h, hs, y, o = net.forward(xs, bb, ss)
            oc = np.clip(o, -1.0, 1.0)
            diff = oc - tt
            total += float((diff * diff).sum())
            seen += xs.shape[1]
            d_o = 2.0 * diff / xs.shape[1]
            d_o[(o < -1.0) | (o > 1.0)] = 0.0
            g = {}
            g["w3"] = y.T @ d_o
            g["b3"] = np.float32(d_o.sum())
            d_y = np.outer(d_o, net.w3) * ((y > 0.0) & (y < 1.0))
            g["w2"] = hs.T @ d_y
            g["b2"] = d_y.sum(axis=0)
            d_hs = (d_y @ net.w2.T) * ((hs > 0.0) & (hs < 1.0))
            lead = ss == 0
            d_h = [np.where(lead[:, None], d_hs[:, : net.hidden], d_hs[:, net.hidden :]),
                   np.where(lead[:, None], d_hs[:, net.hidden :], d_hs[:, : net.hidden])]
            g["w1"] = np.zeros_like(net.w1)
            for p in (0, 1):
                for b in range(BUCKETS):
                    sel = bb[p] == b
                    if sel.any():
                        g["w1"][b] += xs[p][sel].T @ d_h[p][sel]
            g["b1"] = d_h[0].sum(axis=0) + d_h[1].sum(axis=0)
            for k in ("w1", "w2", "w3"):
                g[k] = g[k] + wd * getattr(net, k)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total_steps)))
            net.step(g, cur_lr)
            step += 1
        mse = total / max(seen, 1)
        print(f"epoch {ep+1:3d}  mse={mse:.6f}  rms_cp={np.sqrt(mse)*OUTPUT_SCALE:6.1f}  lr={cur_lr:.2e}", flush=True)
        yield ep


def quantise(net):
    w1 = np.clip(net.w1, -16.0, 16.0)
    w1i = np.round(w1 * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b1i = np.round(net.b1 * 1024).astype(np.int32)
    w2i = np.round(np.ascontiguousarray(net.w2.T) * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b2i = np.round(net.b2 * 1024 * 255).astype(np.int32)
    w3i = np.round(np.clip(net.w3, -16.0, 16.0) * 1024).astype(np.int32).clip(-32768, 32767).astype(np.int16)
    b3i = int(round(float(net.b3) * 1024 * 255))
    return w1i, b1i, w2i, b2i, w3i, b3i


def save(path, net):
    w1i, b1i, w2i, b2i, w3i, b3i = quantise(net)
    with open(path, "wb") as f:
        f.write(b"CFNN")
        f.write(struct.pack("<IIII", 3, net.hidden, OUT, OUT_DIV))
        f.write(w1i.astype("<i2").tobytes())
        f.write(b1i.astype("<i4").tobytes())
        f.write(w2i.astype("<i2").tobytes())
        f.write(b2i.astype("<i4").tobytes())
        f.write(w3i.astype("<i2").tobytes())
        f.write(np.array([b3i], "<i4").tobytes())
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pos.*.txt")
    ap.add_argument("--limit", type=int, default=1_200_000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--out", default="nets/catfish.bin")
    ap.add_argument("--save", default="nets/catfish.npz")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.data))
    if not paths:
        raise SystemExit(f"no data files match {args.data}")
    print("files:", paths)
    feats, bkt, stm, target = load(paths, args.limit)
    print(f"positions: {feats.shape[1]}")

    n = feats.shape[1]
    cut = int(n * 0.97)
    split = np.random.default_rng(7).permutation(n)
    tr, va = split[:cut], split[cut:]

    net = Net()
    for ep in train(net, feats[:, tr], bkt[:, tr], stm[tr], target[tr], args.epochs, args.lr, args.batch):
        if ep % 3 == 2:
            xs = np.stack([dense(feats[p][va]) for p in (0, 1)])
            pred = net.predict(xs, bkt[:, va], stm[va])
            err = pred - target[va]
            print(f"          val rmse {np.sqrt((err**2).mean()):6.1f} cp  "
                  f"corr {np.corrcoef(pred, target[va])[0,1]:.4f}", flush=True)
            _save_npz(net, args.save)
    save(args.out, net)


def _save_npz(net, path):
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, w1=net.w1, b1=net.b1, w2=net.w2, b2=net.b2, w3=net.w3, b3=net.b3)


if __name__ == "__main__":
    main()
