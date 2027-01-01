"""Mid/side EQ, glue, tone match, limiting and the level check."""
import os

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import Compressor, Distortion, Pedalboard
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, filtfilt, resample_poly, sosfilt

from .dsp import automation, high_shelf, peaking, rms, true_peak_db
from .song import BREAK, DROP1, DROP2, END, SECTION_TRIMS, SR, TAIL, at

CURVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tone_curve.npz")


def tone_match(x):
    """Apply the tone curve taken from a reference club track (one filter for mid, one for side).
    The curve is an equaliser only: it holds no audio from the reference."""
    curve = np.load(CURVE)
    out = []
    for sign, name in ((1, "mid"), (-1, "side")):
        signal = x[:, 0] + sign * x[:, 1]
        impulse = curve[name]
        half = len(impulse) // 2
        out.append(fftconvolve(signal / 2, impulse)[half:half + len(signal)])
    return np.stack([out[0] + out[1], out[0] - out[1]], 1)


def mid_side(x):
    """Mono below 140 Hz with air on the sides; a touch more sub and less low-mid in the middle."""
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    side = sosfilt(butter(4, 140, "highpass", fs=SR, output="sos"), side)
    side = high_shelf(side, 10000, 2.0)
    mid = peaking(peaking(mid, 55, 1.0, 1.0), 300, -1.0, 1.0)
    return np.stack([mid + side, mid - side], 1)


def glue(x):
    """Gentle saturation, then 2:1 compression worked to about 1.75 dB on the drops."""
    scale = 0.9 / np.abs(x).max()
    x = x * scale
    wet = Pedalboard([Distortion(drive_db=2.5)])(x.T.astype(np.float32), SR).T.astype(float)
    wet *= rms(x) / rms(wet)
    x = 0.85 * x + 0.15 * wet
    compressor = Pedalboard([Compressor(threshold_db=-12, ratio=2.0, attack_ms=30, release_ms=100)])
    hop = int(0.05 * SR)

    def power(y):
        return np.array([np.mean(y[i:i + hop] ** 2) for i in range(at(DROP1), at(BREAK) - hop, hop)] +
                        [np.mean(y[i:i + hop] ** 2) for i in range(at(DROP2), at(TAIL) - hop, hop)])

    low, high = 0.2, 4.0
    for _ in range(14):                                          # find the drive into the compressor
        k = np.sqrt(low * high)
        y = compressor((x * k).T.astype(np.float32), SR).T.astype(float)
        reduction = 10 * np.log10(power(x * k) / power(y))
        low, high = (k, high) if np.median(reduction) < 1.75 else (low, k)
    return y / k / scale


def limiter(x, gain, ceiling_db):
    """A soft knee for the sharpest hits (run at 4x so they do not overshoot between samples),
    then a look-ahead limiter: 4 ms ahead, 80 ms release."""
    ceil = 10 ** (ceiling_db / 20)
    knee, top = ceil * 0.72, ceil * 1.25
    up = resample_poly(x * gain, 4, 1, axis=0)
    up = np.where(np.abs(up) > knee,
                  np.sign(up) * (knee + (top - knee) * np.tanh((np.abs(up) - knee) / (top - knee))), up)
    y = resample_poly(up, 1, 4, axis=0)[:len(x)]
    peak = np.abs(resample_poly(y, 4, 1, axis=0)).max(axis=1)
    peak = peak[:len(y) * 4].reshape(-1, 4).max(axis=1)
    need = np.maximum(0.0, 20 * np.log10(peak / ceil + 1e-12))   # dB of reduction wanted
    w = int(0.004 * SR)
    held = maximum_filter1d(need, 2 * w + 1)
    coef, state, env = np.exp(-1 / (0.08 * SR)), 0.0, np.empty_like(held)
    for i, d in enumerate(held):
        state = d if d > state else coef * state + (1 - coef) * d
        env[i] = state
    env = uniform_filter1d(env, w)
    return y * (10 ** (-env / 20))[:, None]


def master(premix, lufs=-8.5, ceiling_db=-1.75):
    """Glue, tone match, small per-section trims and limiting to club loudness."""
    x = tone_match(glue(mid_side(premix)))
    points = []
    for first, last, trim in SECTION_TRIMS:
        points += [(first, trim), (last - 0.25, trim)]
    x = x * 10 ** (automation(len(x), points + [(END + 4, SECTION_TRIMS[-1][2])]) / 20)[:, None]

    meter = pyln.Meter(SR)
    gain = 10 ** ((lufs - meter.integrated_loudness(x)) / 20)
    for _ in range(8):
        y = limiter(x, gain, ceiling_db)
        error = lufs - meter.integrated_loudness(y)
        if abs(error) < 0.05:
            break
        gain *= 10 ** (error / 20)
    peak = true_peak_db(y)
    if peak > ceiling_db + 0.25:
        y *= 10 ** ((ceiling_db + 0.25 - peak) / 20)
    return y


def audit(path):
    """Club-master check: loudness, peak, and a mono, present low end."""
    audio, rate = sf.read(path)
    lufs = pyln.Meter(rate).integrated_loudness(audio)
    peak = 20 * np.log10(np.abs(audio).max() + 1e-12)
    b, a = butter(4, 120 / (rate / 2), btype="low")
    left, right = filtfilt(b, a, audio[:, 0]), filtfilt(b, a, audio[:, 1])
    correlation = np.corrcoef(left, right)[0, 1]
    ratio = np.sqrt(np.mean((0.5 * (left + right)) ** 2)) / np.sqrt(np.mean(audio.mean(1) ** 2))
    ok = -9.5 <= lufs <= -7.5 and peak <= -0.5 and correlation > 0.90 and ratio > 0.35
    print(f"audit: {lufs:.2f} LUFS, peak {peak:.2f} dB, sub correlation {correlation:.3f}, "
          f"sub ratio {ratio:.2f}: {'PASS' if ok else 'FAIL'}")
    return ok
