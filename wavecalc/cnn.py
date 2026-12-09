"""A small residual CNN (3 conv layers) written in pure NumPy, with backprop and Adam.

Architecture (SRCNN/DnCNN style, residual learning):
    x -> Conv7x7(1->32)+ReLU -> Conv3x3(32->32)+ReLU -> Conv5x5(32->1) = r
    output = x + r          (the network only learns the missing detail)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv:
    def __init__(self, cin, cout, k, rng):
        self.k, self.cin, self.cout = k, cin, cout
        self.w = (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2.0 / (cin * k * k))).astype(np.float32)
        self.b = np.zeros(cout, np.float32)
        self.m = [np.zeros_like(self.w), np.zeros_like(self.b)]
        self.v = [np.zeros_like(self.w), np.zeros_like(self.b)]

    def forward(self, x):
        k, p = self.k, self.k // 2
        B, C, H, W = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        cols = sliding_window_view(xp, (k, k), axis=(2, 3))            # B,C,H,W,k,k
        cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(B * H * W, C * k * k)
        out = cols @ self.w.reshape(self.cout, -1).T + self.b
        self.cache = (cols, x.shape)
        return out.reshape(B, H, W, self.cout).transpose(0, 3, 1, 2)

    def backward(self, dout):
        cols, (B, C, H, W) = self.cache
        k, p = self.k, self.k // 2
        d = dout.transpose(0, 2, 3, 1).reshape(-1, self.cout)
        self.dw = (d.T @ cols).reshape(self.w.shape)
        self.db = d.sum(0)
        dcols = (d @ self.w.reshape(self.cout, -1)).reshape(B, H, W, C, k, k)
        dxp = np.zeros((B, C, H + 2 * p, W + 2 * p), np.float32)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + H, j:j + W] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, p:p + H, p:p + W]

    def adam(self, lr, t, b1=0.9, b2=0.999, eps=1e-8):
        for i, (param, g) in enumerate(((self.w, self.dw), (self.b, self.db))):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / (1 - b1 ** t)
            vh = self.v[i] / (1 - b2 ** t)
            param -= lr * mh / (np.sqrt(vh) + eps)


class DeblurCNN:
    HALO = 8  # receptive-field radius is 3+1+2=6; 8 is safe for tiling

    def __init__(self, seed=0, width=32):
        rng = np.random.default_rng(seed)
        self.layers = [Conv(1, width, 7, rng), Conv(width, width, 3, rng), Conv(width, 1, 5, rng)]
        self.layers[-1].w *= 0.1  # start close to identity
        self.t = 0

    # ---- training ----
    def forward(self, x):
        a1 = self.layers[0].forward(x)
        self.m1 = a1 > 0
        a2 = self.layers[1].forward(a1 * self.m1)
        self.m2 = a2 > 0
        r = self.layers[2].forward(a2 * self.m2)
        return x + r

    def backward(self, dy):
        d = self.layers[2].backward(dy) * self.m2
        d = self.layers[1].backward(d) * self.m1
        self.layers[0].backward(d)

    def step(self, lr):
        self.t += 1
        for l in self.layers:
            l.adam(lr, self.t)

    # ---- inference on any size image (float32, 0..1, 2-D), tiled ----
    def predict(self, img, tile=96):
        h = self.HALO
        H, W = img.shape
        pad = np.pad(img.astype(np.float32), h, mode="reflect")
        out = np.zeros_like(img, np.float32)
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                y1, x1 = min(y + tile, H), min(x + tile, W)
                patch = pad[None, None, y:y1 + 2 * h, x:x1 + 2 * h]
                a = np.maximum(self.layers[0].forward(patch), 0)
                a = np.maximum(self.layers[1].forward(a), 0)
                r = self.layers[2].forward(a)
                out[y:y1, x:x1] = (patch + r)[0, 0, h:-h, h:-h]
        return np.clip(out, 0, 1)

    def save(self, path):
        np.savez(path, **{f"w{i}": l.w for i, l in enumerate(self.layers)},
                 **{f"b{i}": l.b for i, l in enumerate(self.layers)})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls(width=z["w0"].shape[0])
        for i, l in enumerate(net.layers):
            l.w, l.b = z[f"w{i}"], z[f"b{i}"]
        return net
