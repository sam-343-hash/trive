"""Training data: space-like images, plus blur/noise degradation."""
import numpy as np
import cv2
from skimage import data as skdata


def synthetic_space(size=256, seed=0):
    """Starfield + spiral-ish galaxy + a banded planet with craters/texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = rng.random((size, size)).astype(np.float32) * 0.02
    # stars
    for _ in range(rng.integers(60, 160)):
        x, y = rng.uniform(0, size, 2)
        s = rng.uniform(0.6, 1.6)
        img += rng.uniform(0.2, 1.0) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    # galaxy
    cx, cy = rng.uniform(0.3, 0.7, 2) * size
    ang = rng.uniform(0, np.pi)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(ang) + dy * np.sin(ang)
    v = (-dx * np.sin(ang) + dy * np.cos(ang)) * 2.5
    r = np.sqrt(u * u + v * v) + 1e-3
    th = np.arctan2(v, u)
    img += 0.6 * np.exp(-r / (size * 0.08)) * (0.6 + 0.4 * np.cos(2 * th + r / 8))
    # planet
    if rng.random() < 0.7:
        px, py = rng.uniform(0.25, 0.75, 2) * size
        pr = rng.uniform(0.15, 0.3) * size
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        disk = d < pr
        bands = 0.5 + 0.25 * np.sin((yy - py) / rng.uniform(3, 8) + 2 * np.sin((xx - px) / 25))
        tex = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.5) - 0.5
        shade = np.clip(1 - (d / pr) ** 2, 0, 1) ** 0.5
        img = np.where(disk, (bands + 0.8 * tex) * shade, img)
    img = img / max(img.max(), 1e-6)
    return np.clip(img, 0, 1).astype(np.float32)


def _gray(a):
    a = a.astype(np.float32)
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    if a.max() > 1.5:
        a /= 255.0
    return a


def base_images(size=256):
    """Training set: bundled photos (incl. NASA astronaut photo) + synthetic space scenes.
    The Moon image is held out for testing."""
    imgs = []
    for name in ("camera", "coins", "astronaut", "rocket", "text", "page"):
        try:
            a = _gray(getattr(skdata, name)())
            imgs.append(cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA))
        except Exception:
            pass
    imgs += [synthetic_space(size, seed=s) for s in range(24)]
    return imgs


def moon_test():
    return _gray(skdata.moon())


def motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    return k / k.sum()


def degrade(img, rng, kind=None, sigma=None, noise=None):
    kind = kind or rng.choice(["gauss", "gauss", "motion"])
    if kind == "gauss":
        sigma = sigma if sigma is not None else rng.uniform(1.0, 2.5)
        out = cv2.GaussianBlur(img, (0, 0), sigma)
    else:
        L = int(rng.integers(5, 12)) | 1
        out = cv2.filter2D(img, -1, motion_kernel(L, rng.uniform(0, 180)), borderType=cv2.BORDER_REFLECT)
    noise = noise if noise is not None else rng.uniform(0.0, 0.01)
    out = out + rng.standard_normal(img.shape).astype(np.float32) * noise
    return np.clip(out, 0, 1).astype(np.float32)
