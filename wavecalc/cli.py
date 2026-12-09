"""Command line:
    python -m wavecalc.cli restore blurry.png --pixel-scale 0.5 --unit km --speed 3.0
    python -m wavecalc.cli demo                      # blur the Moon image, restore, score it
    python -m wavecalc.cli wave --speed 3e8 --freq 5e14
"""
import argparse, json, os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

from .cnn import DeblurCNN
from . import freq as F
from .data import moon_test, degrade

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(HERE, "weights.npz")


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    if img.dtype == np.uint16:
        img = (img / 257.0).astype(np.uint8)
    if img.ndim == 2:
        return img.astype(np.float32) / 255, None
    if img.shape[2] == 4:
        img = img[..., :3]
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    return ycc[..., 0].astype(np.float32) / 255, ycc


def restore(gray, net, passes=1):
    out = gray
    for _ in range(passes):
        out = net.predict(out)
    return out


def unsharp(gray, sigma=1.5, amount=1.5):
    return np.clip(gray + amount * (gray - cv2.GaussianBlur(gray, (0, 0), sigma)), 0, 1)


def figure(path, panels, spectra_imgs):
    n = len(panels)
    fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 8.4))
    for a, (title, im) in zip(ax[0], panels):
        a.imshow(im, cmap="gray", vmin=0, vmax=1); a.set_title(title); a.axis("off")
    for a, (title, im) in zip(ax[1], panels):
        P = F._spectrum(im)[0]
        a.imshow(np.log10(P + 1e-12), cmap="magma", extent=[-.5, .5, .5, -.5])
        a.set_title("Frequency view: " + title.split("\n")[0], fontsize=9)
        a.set_xlabel("fx (cycles/pixel)"); a.set_ylabel("fy")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    # radial spectrum comparison
    fig, a = plt.subplots(figsize=(6.5, 4.2))
    for title, im in spectra_imgs:
        f, p = F.radial_profile(im)
        a.semilogy(f, p, label=title.split("\n")[0])
    a.set_xlabel("spatial frequency (cycles/pixel)"); a.set_ylabel("power")
    a.set_title("Radial power spectrum - restored image recovers high frequencies")
    a.legend(); a.grid(alpha=.3); fig.tight_layout()
    fig.savefig(path.replace(".png", "_spectrum.png"), dpi=110); plt.close(fig)


def cmd_restore(a):
    net = DeblurCNN.load(WEIGHTS)
    gray, ycc = load_image(a.image)
    out = restore(gray, net, a.passes)
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.image))[0]
    if ycc is not None:
        ycc2 = ycc.copy(); ycc2[..., 0] = (out * 255).round().astype(np.uint8)
        rgb = cv2.cvtColor(ycc2, cv2.COLOR_YCrCb2BGR)
    else:
        rgb = (out * 255).round().astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, f"{stem}_restored.png"), rgb)
    before, after = F.analyse(gray), F.analyse(out)
    rep = {"before": before.as_dict(), "after": after.as_dict(),
           "sharpness_gain_f99": after.f99_cpp / before.f99_cpp}
    if a.pixel_scale:
        rep["physical_after"] = F.physical(after, a.pixel_scale, a.speed)
        rep["unit"] = a.unit
    figure(os.path.join(a.out, f"{stem}_report.png"),
           [("Input (blurry)", gray), ("CNN restored", out)],
           [("Input (blurry)", gray), ("CNN restored", out)])
    json.dump(rep, open(os.path.join(a.out, f"{stem}_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


def cmd_demo(a):
    net = DeblurCNN.load(WEIGHTS)
    rng = np.random.default_rng(123)
    truth = moon_test()                                   # never seen in training
    os.makedirs(a.out, exist_ok=True)
    rows, last = [], None
    for name, kw in [("Gaussian blur sigma=1.5", dict(kind="gauss", sigma=1.5, noise=0.005)),
                     ("Gaussian blur sigma=2.0", dict(kind="gauss", sigma=2.0, noise=0.005)),
                     ("Motion blur", dict(kind="motion", noise=0.005))]:
        blur = degrade(truth, rng, **kw)
        cnn = restore(blur, net)
        usm = unsharp(blur)
        r = {"case": name}
        for k, im in (("blurred", blur), ("unsharp_mask", usm), ("cnn", cnn)):
            r[k] = {"psnr": round(float(psnr(truth, im, data_range=1)), 2),
                    "ssim": round(float(ssim(truth, im, data_range=1)), 4),
                    "f99": round(F.analyse(im).f99_cpp, 4)}
        r["truth_f99"] = round(F.analyse(truth).f99_cpp, 4)
        rows.append(r)
        if name.startswith("Gaussian blur sigma=2"):
            last = (blur, usm, cnn)
    blur, usm, cnn = last
    panels = [("Sharp original (hidden)", truth), ("Blurred input\n(sigma=2.0)", blur),
              ("Unsharp mask\n(classic baseline)", usm), ("CNN restored", cnn)]
    figure(os.path.join(a.out, "demo.png"), panels, panels)
    json.dump(rows, open(os.path.join(a.out, "demo_results.json"), "w"), indent=2)
    print(f"{'case':26s}{'blurred':>16s}{'unsharp':>16s}{'CNN':>16s}   (PSNR dB / SSIM)")
    for r in rows:
        f = lambda d: f"{d['psnr']:.2f} / {d['ssim']:.3f}"
        print(f"{r['case']:26s}{f(r['blurred']):>16s}{f(r['unsharp_mask']):>16s}{f(r['cnn']):>16s}")
    print("f99 (cycles/pixel) per case:", [(r['blurred']['f99'], r['cnn']['f99'], r['truth_f99']) for r in rows],
          "(blurred, CNN, truth)")


def cmd_wave(a):
    if a.freq:
        wl = F.wavelength(a.speed, a.freq)
        print(f"wavelength = {wl:.6g}   period = {F.period(a.freq):.6g}   "
              f"k = {F.wavenumber(wl):.6g}   omega = {F.angular_frequency(a.freq):.6g}")
    elif a.wavelength:
        f = F.frequency_from(a.speed, a.wavelength)
        print(f"frequency = {f:.6g}   period = {F.period(f):.6g}   "
              f"k = {F.wavenumber(a.wavelength):.6g}   omega = {F.angular_frequency(f):.6g}")
    else:
        raise SystemExit("give --freq or --wavelength")


def main():
    p = argparse.ArgumentParser(prog="wavecalc")
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("restore"); r.add_argument("image"); r.add_argument("--out", default="output")
    r.add_argument("--passes", type=int, default=1, help="run the CNN more than once for heavier blur")
    r.add_argument("--pixel-scale", type=float, help="physical size of one pixel"); r.add_argument("--unit", default="km")
    r.add_argument("--speed", type=float, help="wave speed (same length unit per second)")
    r.set_defaults(fn=cmd_restore)
    d = s.add_parser("demo"); d.add_argument("--out", default="output"); d.set_defaults(fn=cmd_demo)
    w = s.add_parser("wave"); w.add_argument("--speed", type=float, default=F.C_LIGHT)
    w.add_argument("--freq", type=float); w.add_argument("--wavelength", type=float); w.set_defaults(fn=cmd_wave)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
