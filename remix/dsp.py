"""Filters, dynamics, space and level tools used everywhere else. Audio is (samples, 2) floats."""
import subprocess

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

from .song import BAR, BEAT, SR


def run(*cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def db(x):
    """Decibels to a linear gain."""
    return 10 ** (x / 20)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-20)


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def filt(x, kind, freq, order=2):
    """Butterworth low-pass, high-pass or band-pass."""
    return sosfilt(butter(order, freq, btype=kind, fs=SR, output="sos"), x, axis=0)


def peaking(x, freq, gain_db, q):
    """Bell-shaped EQ: boost or cut around one frequency."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * freq / SR
    alpha, c = np.sin(w) / (2 * q), np.cos(w)
    num = np.array([1 + alpha * a, -2 * c, 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * c, 1 - alpha / a])
    return lfilter(num / den[0], den / den[0], x, axis=0)


def high_shelf(x, freq, gain_db):
    g, w = 10 ** (gain_db / 40), 2 * np.pi * freq / SR
    alpha, c = np.sin(w) / np.sqrt(2), np.cos(w)
    k = 2 * np.sqrt(g) * alpha
    num = np.array([g * ((g + 1) + (g - 1) * c + k), -2 * g * ((g - 1) + (g + 1) * c),
                    g * ((g + 1) + (g - 1) * c - k)])
    den = np.array([(g + 1) - (g - 1) * c + k, 2 * ((g - 1) - (g + 1) * c), (g + 1) - (g - 1) * c - k])
    return lfilter(num / den[0], den / den[0], x, axis=0)


def _sweep(x, cutoff, q, block, highpass):
    """A 12 dB/octave filter whose cutoff follows `cutoff` (Hz, one value per sample)."""
    out = np.empty_like(x)
    state = np.zeros((2, x.shape[1]))
    for i in range(0, len(x), block):
        f = min(float(cutoff[min(i + block // 2, len(x) - 1)]), SR * 0.42)
        w = 2 * np.pi * f / SR
        alpha, c = np.sin(w) / (2 * q), np.cos(w)
        edge = (1 + c) / 2 if highpass else (1 - c) / 2
        middle = -(1 + c) if highpass else 1 - c
        num = np.array([edge, middle, edge]) / (1 + alpha)
        den = np.array([1.0, -2 * c / (1 + alpha), (1 - alpha) / (1 + alpha)])
        out[i:i + block], state = lfilter(num, den, x[i:i + block], axis=0, zi=state)
    return out


def sweep_lowpass(x, cutoff, q=0.71, block=128):
    return _sweep(x, cutoff, q, block, highpass=False)


def sweep_highpass(x, cutoff, q=0.71, block=128):
    return _sweep(x, cutoff, q, block, highpass=True)


def automation(n, points, log=False):
    """A curve through (bar, value) points, for `n` samples."""
    t = np.arange(n) / SR / BAR
    bars, values = zip(*points)
    if log:
        return np.exp(np.interp(t, bars, np.log(values)))
    return np.interp(t, bars, values)


def fades(x, attack, release):
    """Fade in over `attack` seconds and out over `release` seconds."""
    n = len(x)
    env = np.ones(n)
    na, nr = min(n, int(attack * SR)), min(n, int(release * SR))
    if na:
        env[:na] = np.linspace(0, 1, na) ** 1.5
    if nr:
        env[-nr:] *= np.linspace(1, 0, nr) ** 1.5
    return x * (env[:, None] if x.ndim == 2 else env)


def compress(x, threshold, ratio, attack=0.01, release=0.16):
    """Simple peak compressor, no make-up gain."""
    hop = 64
    peak = np.max(np.abs(x), axis=1)
    padded = np.pad(peak, (0, hop - len(peak) % hop))
    level = 20 * np.log10(padded.reshape(-1, hop).max(1) + 1e-9)
    up, down = np.exp(-hop / SR / attack), np.exp(-hop / SR / release)
    state, smooth = -120.0, np.empty_like(level)
    for i, value in enumerate(level):
        coef = up if value > state else down
        state = coef * state + (1 - coef) * value
        smooth[i] = state
    reduction = -np.maximum(smooth - threshold, 0) * (1 - 1 / ratio)
    reduction = np.interp(np.arange(len(peak)), np.arange(len(reduction)) * hop + hop / 2, reduction)
    return x * (10 ** (reduction / 20))[:, None]


def leveller(x, amount=0.6, limit=6.0):
    """Ride the fader: pull loud and quiet phrases towards the middle before compression."""
    hop = 2048
    power = np.array([np.mean(x[i:i + hop] ** 2) for i in range(0, len(x), hop)])
    power = np.convolve(power, np.ones(9) / 9, "same")                 # about 0.4 s
    level = 10 * np.log10(power + 1e-12)
    middle = np.median(level[level > level.max() - 30])
    gain = np.clip((middle - level) * amount, -limit, limit)
    gain[level < level.max() - 30] = 0
    gain = np.interp(np.arange(len(x)), np.arange(len(gain)) * hop + hop / 2, gain)
    return x * (10 ** (gain / 20))[:, None]


def widen(x, above, delay_s, amount):
    """Stereo width above `above` Hz; the mono sum does not change."""
    high = filt(x, "highpass", above).mean(1)
    d = int(delay_s * SR)
    side = np.r_[np.zeros(d), high[:-d]] * amount
    out = x.copy()
    out[:, 0] += side
    out[:, 1] -= side
    return out


def reverb(send, decay, predelay, band, dice):
    """Convolution with a decaying burst of noise, limited to `band` Hz."""
    n = int(decay * 1.6 * SR)
    env = np.exp(-np.arange(n) / SR * 6.9 / decay)
    out = np.zeros_like(send)
    p = int(predelay * SR)
    for channel in range(2):
        impulse = filt(dice.standard_normal(n) * env, "bandpass", band)
        impulse /= np.sqrt(np.sum(impulse ** 2))
        out[p:, channel] = fftconvolve(send[:, channel], impulse)[:len(send) - p]
    return out


def pingpong(x, delay_s, feedback=0.52, taps=8):
    """Echoes that alternate left and right."""
    d = int(delay_s * SR)
    out = np.zeros_like(x)
    source = filt(filt(x, "highpass", 400), "lowpass", 3200).mean(1)
    for k in range(1, taps + 1):
        out[k * d:, (k - 1) % 2] += source[:len(x) - k * d] * feedback ** (k - 1)
    return out


def noise_sweep(seconds, f0, f1, dice, q=1.4, block=128):
    """White noise through a band-pass that slides from f0 to f1: risers and fallers."""
    n = int(seconds * SR)
    x = dice.standard_normal((n, 2))
    freq = np.geomspace(f0, f1, n)
    out, state = np.empty_like(x), np.zeros((2, 2))
    for i in range(0, n, block):
        w = 2 * np.pi * freq[min(i + block // 2, n - 1)] / SR
        alpha = np.sin(w) / (2 * q)
        num = np.array([alpha, 0.0, -alpha]) / (1 + alpha)
        den = np.array([1.0, -2 * np.cos(w) / (1 + alpha), (1 - alpha) / (1 + alpha)])
        out[i:i + block], state = lfilter(num, den, x[i:i + block], axis=0, zi=state)
    return out / np.abs(out).max()


def _dips(n, kicks, depth_db, hold, release):
    """A gain curve in dB that drops on every kick and swings back up."""
    k = int(0.002 * SR)
    shape = np.r_[np.linspace(0, -depth_db, k), np.full(int(hold * SR), -depth_db),
                  -depth_db * (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, int(release * SR))))]
    curve = np.zeros(n)
    for position in kicks:
        a = max(0, position - k)
        b = min(n, a + len(shape))
        curve[a:b] = np.minimum(curve[a:b], shape[:b - a])
    return curve


def pump(n, kicks, depth_db, hold=0.04, release=0.15):
    """Audible pumping against the kick."""
    return (10 ** (_dips(n, kicks, depth_db, hold, release) / 20))[:, None]


def duck(n, kicks, depth_db, hold=0.06, release=0.11):
    """Make room for the kick: `depth_db` down, with a fast soft dip underneath."""
    t = np.arange(int(0.42 * SR)) / SR
    shape = 1 - 0.85 * np.exp(-t / 0.12) * np.minimum(t / 0.006 + 0.4, 1)
    soft = np.ones(n)
    for position in kicks:
        end = min(n, position + len(shape))
        soft[position:end] = np.minimum(soft[position:end], shape[:end - position])
    return np.minimum(10 ** (_dips(n, kicks, depth_db, hold, release) / 20), soft)[:, None]


def true_peak_db(x):
    up = max(np.max(np.abs(resample_poly(x[:, c], 4, 1))) for c in range(2))
    return 20 * np.log10(up + 1e-12)


def beats(seconds):
    return int(seconds * BEAT * SR)
