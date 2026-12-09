"""Frequency reading (2-D FFT) and the wave calculator."""
import math
from dataclasses import dataclass, asdict
import numpy as np


# ---------------------------------------------------------------- wave calculator
def wavelength(speed, frequency):      return speed / frequency          # λ = v / f
def frequency_from(speed, wl):         return speed / wl                  # f = v / λ
def period(frequency):                 return 1.0 / frequency             # T = 1 / f
def wavenumber(wl):                    return 2 * math.pi / wl            # k = 2π / λ
def angular_frequency(frequency):      return 2 * math.pi * frequency     # ω = 2π f
C_LIGHT = 299_792_458.0                                                    # m/s


# ---------------------------------------------------------------- spectrum
def _spectrum(img):
    img = img.astype(np.float64)
    img = img - img.mean()
    H, W = img.shape
    win = np.outer(np.hanning(H), np.hanning(W))          # reduces edge leakage
    F = np.fft.fftshift(np.fft.fft2(img * win))
    P = np.abs(F) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(H))               # cycles / pixel
    fx = np.fft.fftshift(np.fft.fftfreq(W))
    FX, FY = np.meshgrid(fx, fy)
    return P, FX, FY, np.hypot(FX, FY)


def radial_profile(img, bins=96):
    P, _, _, R = _spectrum(img)
    edges = np.linspace(0, 0.5, bins + 1)
    idx = np.digitize(R.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < bins)
    s = np.bincount(idx[ok], P.ravel()[ok], bins)
    n = np.maximum(np.bincount(idx[ok], minlength=bins), 1)
    return 0.5 * (edges[:-1] + edges[1:]), s / n


@dataclass
class FreqReport:
    dominant_freq_cpp: float        # cycles per pixel
    dominant_wavelength_px: float   # pixels per cycle
    dominant_angle_deg: float       # direction of the wave's travel across the image
    f99_cpp: float                  # frequency holding 99 % of the AC power (sharpness / bandwidth)
    f999_cpp: float                 # frequency holding 99.9 % of the AC power
    centroid_cpp: float             # power-weighted mean frequency
    laplacian_var: float            # classic focus measure (higher = sharper)

    def as_dict(self):
        return asdict(self)


def analyse(img, min_freq=0.01):
    """Read the frequency content of a grayscale float image (0..1)."""
    P, FX, FY, R = _spectrum(img)
    # dominant wave = strongest peak relative to the local radial average (removes the 1/f trend)
    freqs, prof = radial_profile(img)
    trend = np.interp(R.ravel(), freqs, prof).reshape(R.shape) + 1e-18
    score = P / trend
    cum = np.cumsum(prof * freqs) / np.sum(prof * freqs)   # ring area ∝ f
    f99 = float(np.interp(0.99, cum, freqs)); f999 = float(np.interp(0.999, cum, freqs))
    score[R < min_freq] = 0
    score[R > f99] = 0                                     # above f99 it is mostly noise, not image structure
    score[FX < 0] = 0                                      # spectrum is symmetric, keep a half-plane
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    f = float(R[iy, ix])
    ang = math.degrees(math.atan2(FY[iy, ix], FX[iy, ix]))
    cen = float(np.sum(R * P) / np.sum(P))
    lap = float(np.var(_laplacian(img)))
    return FreqReport(f, 1.0 / f if f > 0 else float("inf"), ang, f99, f999, cen, lap)


def _laplacian(img):
    a = img.astype(np.float64)
    return (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])


def physical(report, pixel_scale, speed=None):
    """Convert pixel units to real units.
    pixel_scale : physical size of one pixel (e.g. 0.5 km/pixel)
    speed       : optional wave speed in the same length unit per second -> temporal frequency."""
    wl = report.dominant_wavelength_px * pixel_scale
    out = {"wavelength": wl, "spatial_frequency_per_unit": 1.0 / wl,
           "wavenumber_rad_per_unit": wavenumber(wl),
           "finest_resolved_scale": 1.0 / report.f99_cpp * pixel_scale}
    if speed:
        f = frequency_from(speed, wl)
        out.update(temporal_frequency_hz=f, period_s=period(f), angular_frequency=angular_frequency(f))
    return out
