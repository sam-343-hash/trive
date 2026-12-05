# WaveCalc - blurry NASA image -> CNN clarity + frequency reading

1. **Restore**: a convolutional neural network (pure NumPy, 3 conv layers, residual learning) removes blur/noise.
2. **Read frequency**: a 2-D FFT measures the dominant spatial wave (frequency, wavelength, direction) and the
   image bandwidth `f99` (frequency that holds 99% of the power) - the number that goes UP when an image gets clearer.
3. **Wave calculator**: converts pixel wavelength to real units with `--pixel-scale`, and to temporal frequency with `--speed`
   (f = v / lambda, T = 1/f, k = 2*pi/lambda, omega = 2*pi*f).

## Run
    pip install -r requirements.txt
    python -m wavecalc.cli demo                                   # blur the Moon image, restore, score vs baseline
    python -m wavecalc.cli restore your_blurry.png --pixel-scale 0.5 --unit km --speed 3.0
    python -m wavecalc.cli restore your_blurry.png --passes 2     # heavier blur: run the CNN twice
    python -m wavecalc.cli wave --speed 3e8 --freq 5e14           # plain wave calculator
    python -m wavecalc.train --steps 3500                         # retrain (about 12 min on 2 CPU cores)

Outputs go to `output/`: restored image, before/after report figure, radial spectrum plot, JSON numbers.

## Files
- `wavecalc/cnn.py`   CNN, forward/backward, Adam, tiled inference
- `wavecalc/data.py`  training images (synthetic stars/galaxies/planets + bundled photos) and blur/noise models
- `wavecalc/train.py` training loop
- `wavecalc/freq.py`  FFT analysis + wave formulas
- `wavecalc/cli.py`   command line, figures, evaluation
- `weights.npz`      trained model

## Honest limits
- Trained on Gaussian blur (sigma 1-2.5 px) and short motion blur, light noise. Gains on the held-out Moon image: about +1 dB
  PSNR on Gaussian blur; motion blur is not improved. Heavy or unknown blur needs more training / a bigger network.
- Deblurring cannot recreate detail that was fully lost; the CNN estimates plausible detail. Do not use restored pixels as
  measurements for science.
- Training used no real NASA archive data (no internet in the build environment). To improve for NASA imagery, put NASA
  frames (e.g. Hubble/Moon/Mars PNGs) into `data.base_images()` and retrain.
- `laplacian_var` can drop after restoring because the CNN also removes noise; use `f99` as the clarity number.
- The dominant wave is searched only below `f99` (above it is mostly noise). Natural images have no single wave, so it is most meaningful for periodic scenes (ripples, dunes, rings).
- Frequency here is *spatial* frequency of the image. A temporal frequency needs a known wave speed (`--speed`).
