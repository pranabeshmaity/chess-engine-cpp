#!/usr/bin/env python3
"""Train SharpeGambit's NNUE evaluation on self-play data and export it as a C++ header.

Network:  (768 -> H) x 2 perspectives -> SCReLU -> 1        (same as src/nnue.cpp)
Target:   lam * sigmoid(search_score / 400) + (1 - lam) * game_result   (side to move's view)
Loss:     mean squared error between sigmoid(output) and the target

Written with NumPy + SciPy only: the first layer is a sparse matrix product and the
gradients are derived by hand below.

Scales to tens of millions of positions:
  * each text file is converted once (in parallel, one process per file) into .npy arrays
    that are memory-mapped from disk, so the dataset never has to fit in RAM;
  * every epoch visits the data in random chunks; a few chunks at a time are loaded,
    shuffled together and cut into mini-batches.

Usage:
  tools/datagen.sh 8 40000 5000 data                      # data/part1.txt ... part8.txt
  python3 tools/train_nnue.py data/part*.txt --hidden 256 --epochs 20 --out src/net_data.h
"""
import argparse
import math
import multiprocessing as mp
import os
import time

import numpy as np
import scipy.sparse as sp

PIECES = "PNBRQKpnbrqk"
N_IN = 768
PAD = N_IN          # padding index -> an always-zero extra row of the weight matrix
MAX_PIECES = 32
QA, QB, SCALE = 255, 64, 400
PARSE_CHUNK = 200_000


# ---------------------------------------------------------------------------
# Data: text -> memory-mapped arrays
# ---------------------------------------------------------------------------

def parse_line(line):
    parts = line.split(" | ")
    if len(parts) != 3:
        return None
    try:
        score = float(parts[1])
        result = float(parts[2])
    except ValueError:  # e.g. a half-written last line
        return None
    fen = parts[0].split()
    wf, bf = [], []
    rank, file = 7, 0
    for ch in fen[0]:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            p = PIECES.index(ch)
            color, ptype = p // 6, p % 6
            sq = rank * 8 + file
            wf.append(((0 if color == 0 else 6) + ptype) * 64 + sq)
            bf.append(((0 if color == 1 else 6) + ptype) * 64 + (sq ^ 56))
            file += 1
    if fen[1] == "w":
        return wf, bf, score, result
    return bf, wf, -score, 1.0 - result


def cache_paths(txt, cache_dir):
    base = os.path.join(cache_dir, os.path.basename(txt))
    return {k: f"{base}.{k}.npy" for k in ("us", "them", "score", "result")}


def convert(args):
    """Converts one text file into four .npy arrays (skipped if already up to date)."""
    txt, cache_dir = args
    paths = cache_paths(txt, cache_dir)
    if all(os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(txt) for p in paths.values()):
        return txt, int(np.load(paths["score"], mmap_mode="r").shape[0])
    with open(txt) as f:
        n = sum(1 for _ in f)
    us = np.lib.format.open_memmap(paths["us"] + ".tmp", mode="w+", dtype=np.int16, shape=(n, MAX_PIECES))
    them = np.lib.format.open_memmap(paths["them"] + ".tmp", mode="w+", dtype=np.int16, shape=(n, MAX_PIECES))
    score = np.lib.format.open_memmap(paths["score"] + ".tmp", mode="w+", dtype=np.float32, shape=(n,))
    result = np.lib.format.open_memmap(paths["result"] + ".tmp", mode="w+", dtype=np.float32, shape=(n,))
    row = 0
    buf_u, buf_t, buf_s, buf_r = [], [], [], []

    def flush():
        nonlocal row
        k = len(buf_s)
        if not k:
            return
        us[row:row + k] = buf_u
        them[row:row + k] = buf_t
        score[row:row + k] = buf_s
        result[row:row + k] = buf_r
        row += k
        buf_u.clear(); buf_t.clear(); buf_s.clear(); buf_r.clear()

    with open(txt) as f:
        for line in f:
            rec = parse_line(line)
            if rec is None:
                continue
            u, t, s, r = rec
            buf_u.append(u + [PAD] * (MAX_PIECES - len(u)))
            buf_t.append(t + [PAD] * (MAX_PIECES - len(t)))
            buf_s.append(s)
            buf_r.append(r)
            if len(buf_s) >= PARSE_CHUNK:
                flush()
    flush()
    for a in (us, them, score, result):
        a.flush()
    del us, them, score, result
    # Rows that failed to parse are left at the end; record the real count by truncating.
    for k, p in paths.items():
        arr = np.load(p + ".tmp", mmap_mode="r")
        if arr.shape[0] != row:
            np.save(p, np.asarray(arr[:row]))
            os.remove(p + ".tmp")
        else:
            del arr
            os.replace(p + ".tmp", p)
    return txt, row


class Dataset:
    def __init__(self, files, cache_dir, workers):
        os.makedirs(cache_dir, exist_ok=True)
        t0 = time.time()
        with mp.Pool(max(1, min(workers, len(files)))) as pool:
            counts = pool.map(convert, [(f, cache_dir) for f in files])
        self.shards = []
        for (txt, n) in counts:
            if n == 0:
                continue
            p = cache_paths(txt, cache_dir)
            self.shards.append({k: np.load(v, mmap_mode="r") for k, v in p.items()})
        self.size = sum(s["score"].shape[0] for s in self.shards)
        print(f"dataset: {self.size:,} positions in {len(self.shards)} files ({time.time() - t0:.0f}s to prepare)")

    def chunks(self, chunk_rows, rng, skip_rows=0):
        """Random (shard, start, stop) chunks covering the data (first skip_rows of shard 0 held out)."""
        out = []
        for i, s in enumerate(self.shards):
            n = s["score"].shape[0]
            start0 = skip_rows if i == 0 else 0
            for a in range(start0, n, chunk_rows):
                out.append((i, a, min(n, a + chunk_rows)))
        rng.shuffle(out)
        return out

    def load(self, pieces):
        us = np.concatenate([self.shards[i]["us"][a:b] for i, a, b in pieces])
        them = np.concatenate([self.shards[i]["them"][a:b] for i, a, b in pieces])
        score = np.concatenate([self.shards[i]["score"][a:b] for i, a, b in pieces])
        result = np.concatenate([self.shards[i]["result"][a:b] for i, a, b in pieces])
        return us, them, score, result


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def sparse_batch(idx):
    """Padded index rows -> CSR matrix with a 1 at every (row, feature)."""
    b = idx.shape[0]
    return sp.csr_matrix((np.ones(b * MAX_PIECES, dtype=np.float32), idx.ravel().astype(np.int32),
                          np.arange(0, b * MAX_PIECES + 1, MAX_PIECES)), shape=(b, N_IN + 1))


def screlu(x):
    return np.square(np.clip(x, 0.0, 1.0))


class Net:
    def __init__(self, hidden, rng):
        self.W = (rng.standard_normal((N_IN + 1, hidden)) * 0.08).astype(np.float32)
        self.W[PAD] = 0
        self.b = np.full(hidden, 0.15, dtype=np.float32)
        self.w = (rng.standard_normal(2 * hidden) * (1 / math.sqrt(2 * hidden))).astype(np.float32)
        self.c = np.zeros(1, dtype=np.float32)
        self.reset_optimizer()

    def reset_optimizer(self):
        self.params = [self.W, self.b, self.w, self.c]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, xu, xt):
        h = self.b.shape[0]
        au = xu @ self.W + self.b
        at = xt @ self.W + self.b
        out = screlu(au) @ self.w[:h] + screlu(at) @ self.w[h:] + self.c[0]
        return au, at, out

    def step(self, xu, xt, target, lr):
        h = self.b.shape[0]
        n = target.shape[0]
        au, at, out = self.forward(xu, xt)
        pred = 1 / (1 + np.exp(-out))
        loss = float(np.mean((pred - target) ** 2))
        g = (2 * (pred - target) * pred * (1 - pred) / n).astype(np.float32)      # dL/d(out)
        su, st = screlu(au), screlu(at)
        gw = np.concatenate([su.T @ g, st.T @ g])
        gc = np.array([g.sum()], dtype=np.float32)
        du = np.outer(g, self.w[:h]) * (2 * np.clip(au, 0, 1)) * ((au > 0) & (au < 1))
        dt = np.outer(g, self.w[h:]) * (2 * np.clip(at, 0, 1)) * ((at > 0) & (at < 1))
        gW = np.asarray(xu.T @ du + xt.T @ dt, dtype=np.float32)
        gW[PAD] = 0
        gb = (du.sum(0) + dt.sum(0)).astype(np.float32)
        self.t += 1
        for p, gp, m, v in zip(self.params, [gW, gb, gw, gc], self.m, self.v):  # Adam
            m *= 0.9
            m += 0.1 * gp
            v *= 0.999
            v += 0.001 * gp * gp
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
        # Keep weights in the range the int16 quantisation can represent.
        np.clip(self.W, -1.98, 1.98, out=self.W)
        np.clip(self.b, -1.98, 1.98, out=self.b)
        np.clip(self.w, -1.98, 1.98, out=self.w)
        return loss

    def loss(self, xu, xt, target):
        _, _, out = self.forward(xu, xt)
        pred = 1 / (1 + np.exp(-out))
        return float(np.mean((pred - target) ** 2))

    def save(self, path):
        np.savez(path, W=self.W, b=self.b, w=self.w, c=self.c)

    @staticmethod
    def load(path, rng):
        d = np.load(path)
        net = Net(d["b"].shape[0], rng)
        net.W[...] = d["W"]
        net.b[...] = d["b"]
        net.w[...] = d["w"]
        net.c[...] = d["c"]
        net.reset_optimizer()
        return net


def export(net, path):
    h = net.b.shape[0]
    ft_w = np.round(net.W[:N_IN] * QA).astype(np.int16)
    ft_b = np.round(net.b * QA).astype(np.int16)
    out_w = np.round(net.w * QB).astype(np.int16)
    out_b = int(round(float(net.c[0]) * QA * QB))

    def arr(a):
        vals = [str(int(x)) for x in a.ravel()]
        return ",\n".join(", ".join(vals[i:i + 24]) for i in range(0, len(vals), 24))

    with open(path, "w") as f:
        f.write("// Generated by tools/train_nnue.py. Do not edit by hand.\n#pragma once\n#include <cstdint>\n\n")
        f.write(f"constexpr int NNUE_HIDDEN = {h};\n\n")
        f.write(f"alignas(64) inline constexpr std::int16_t NNUE_FT_W[768 * {h}] = {{\n{arr(ft_w)}\n}};\n\n")
        f.write(f"alignas(64) inline constexpr std::int16_t NNUE_FT_B[{h}] = {{\n{arr(ft_b)}\n}};\n\n")
        f.write(f"alignas(64) inline constexpr std::int16_t NNUE_OUT_W[{2 * h}] = {{\n{arr(out_w)}\n}};\n\n")
        f.write(f"inline constexpr std::int32_t NNUE_OUT_B = {out_b};\n")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", help="text files from `sharpe-gambit datagen`")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.75, help="weight of the search score vs the game result")
    ap.add_argument("--chunk-rows", type=int, default=1 << 20, help="rows per chunk read from disk")
    ap.add_argument("--chunks-in-memory", type=int, default=4, help="chunks shuffled together")
    ap.add_argument("--val", type=int, default=100_000, help="positions held out for validation")
    ap.add_argument("--cache", default="data/cache", help="where converted arrays are stored")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="parallel conversion processes")
    ap.add_argument("--init", default="", help="start from saved float weights (.npz)")
    ap.add_argument("--save", default="", help="save float weights (.npz) after every epoch")
    ap.add_argument("--out", default="src/net_data.h")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    ds = Dataset(args.data, args.cache, args.workers)
    rng = np.random.default_rng(args.seed)
    n_val = min(args.val, ds.shards[0]["score"].shape[0] // 10)
    vu, vt, vs, vr = ds.load([(0, 0, n_val)])
    v_target = (args.lam / (1 + np.exp(-vs / SCALE)) + (1 - args.lam) * vr).astype(np.float32)
    xv_u, xv_t = sparse_batch(vu), sparse_batch(vt)

    net = Net.load(args.init, rng) if args.init else Net(args.hidden, rng)
    print(f"network: 768 -> {net.b.shape[0]} x2 -> 1   validation positions: {n_val:,}")
    print(f"initial validation loss {net.loss(xv_u, xv_t, v_target):.6f}")
    for epoch in range(1, args.epochs + 1):
        lr = args.lr * (0.3 if epoch > args.epochs * 0.6 else 1.0) * (0.3 if epoch > args.epochs * 0.85 else 1.0)
        t1, total, batches, seen = time.time(), 0.0, 0, 0
        chunks = ds.chunks(args.chunk_rows, rng, skip_rows=n_val)
        for g in range(0, len(chunks), args.chunks_in_memory):
            us, them, score, result = ds.load(chunks[g:g + args.chunks_in_memory])
            target = (args.lam / (1 + np.exp(-score / SCALE)) + (1 - args.lam) * result).astype(np.float32)
            order = rng.permutation(len(target))
            for i in range(0, len(order), args.batch):
                bi = order[i:i + args.batch]
                total += net.step(sparse_batch(us[bi]), sparse_batch(them[bi]), target[bi], lr)
                batches += 1
            seen += len(target)
        vl = net.loss(xv_u, xv_t, v_target)
        print(f"epoch {epoch:2d}  lr {lr:.1e}  train {total / batches:.6f}  val {vl:.6f}  "
              f"({seen:,} positions, {time.time() - t1:.0f}s)", flush=True)
        if args.save:
            net.save(args.save)
    export(net, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
