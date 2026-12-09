"""Train the deblurring CNN.   python -m wavecalc.train --steps 3000"""
import argparse, time
import numpy as np
from .cnn import DeblurCNN
from .data import base_images, degrade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="weights.npz")
    a = ap.parse_args()

    rng = np.random.default_rng(1)
    clean = base_images()
    pairs = [(c, degrade(c, rng)) for c in clean for _ in range(8)]   # (sharp, blurred)
    print(f"{len(pairs)} training images, {a.steps} steps")
    net = DeblurCNN(seed=0)
    P, m = a.patch, 4
    t0, run = time.time(), None
    for s in range(1, a.steps + 1):
        X = np.empty((a.batch, 1, P, P), np.float32); Y = np.empty_like(X)
        for i in range(a.batch):
            c, b = pairs[rng.integers(len(pairs))]
            y, x = rng.integers(0, c.shape[0] - P), rng.integers(0, c.shape[1] - P)
            X[i, 0], Y[i, 0] = b[y:y + P, x:x + P], c[y:y + P, x:x + P]
        pred = net.forward(X)
        diff = np.zeros_like(pred)
        diff[:, :, m:-m, m:-m] = (pred - Y)[:, :, m:-m, m:-m]       # ignore zero-padded border
        loss = float((diff ** 2).sum() / (a.batch * (P - 2 * m) ** 2))
        net.backward(2 * diff / (a.batch * (P - 2 * m) ** 2))
        lr = a.lr * (0.5 * (1 + np.cos(np.pi * s / a.steps))) + 1e-5   # cosine decay
        net.step(lr)
        run = loss if run is None else 0.98 * run + 0.02 * loss
        if s % 250 == 0 or s == 1:
            print(f"step {s:5d}  loss {run:.6f}  ({time.time() - t0:.0f}s)", flush=True)
    net.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
