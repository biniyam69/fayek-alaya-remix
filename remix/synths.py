"""Every pitched sound that is synthesised: basses, the hook, stabs, arps and sweeps."""
import numpy as np
from pedalboard import (Chorus, Compressor, Delay, Distortion, HighShelfFilter, HighpassFilter,
                        LadderFilter, LowpassFilter, Pedalboard)

from .dsp import fades, filt, hz, sweep_lowpass
from .song import BAR, BEAT, SR, STEP

C2 = 36


def _time(seconds):
    return np.arange(int(seconds * SR)) / SR


# ---------------------------------------------------------------- the plain bass (outside the drops)
def thump(midi, steps):
    """Sub note: a sine with a little warmth, low-passed at 300 Hz."""
    t = _time(steps * STEP)
    pitch = hz(midi) * (1 + 0.25 * np.exp(-t / 0.012))
    phase = 2 * np.pi * np.cumsum(pitch) / SR
    s = np.sin(phase) + 0.22 * np.sin(2 * phase) * np.exp(-t / 0.08)
    s = filt(np.tanh(1.8 * s) / np.tanh(1.8), "lowpass", 300, 2)
    return fades(s * np.exp(-t / (steps * STEP * 0.9)), 0.006, 0.02)


def warm(midi, steps):
    """The same note an octave up, soft-clipped and kept to 180-450 Hz."""
    t = _time(steps * STEP)
    phase = (hz(midi + 12) * t) % 1.0
    s = np.tanh(1.6 * (2 * phase - 1))
    s = filt(filt(s, "highpass", 180, 3), "lowpass", 450, 3)
    return fades(s, 0.012, 0.04)


def drone(bars):
    """A held low C under the handover."""
    t = _time(bars * BAR)
    s = np.sin(2 * np.pi * hz(C2) * t) + 0.18 * np.sin(2 * np.pi * hz(C2 + 12) * t)
    return fades(s / np.abs(s).max(), 0.15, 0.3)


def pluck(midi):
    """A short muted blip, used under her first line."""
    t = _time(0.11)
    s = (2 * ((hz(midi) * t) % 1.0) - 1) * np.exp(-t / 0.035)
    return fades(s, 0.003, 0.02)


# ---------------------------------------------------------------- the drop: bass riff and hook
def saw(freq, t, phase=0.0):
    """A band-limited saw, so nothing folds back into a whistle."""
    k = np.arange(1, max(2, int(9000 / freq)) + 1)
    return (2 / np.pi) * (np.sin(2 * np.pi * np.outer(t, k * freq) + k * phase) / k).sum(1)


def _filter_envelope(x, start, end, seconds):
    """Low-pass that closes from `start` to `end` Hz, with no resonance."""
    n = len(x)
    k = min(n, int(seconds * SR))
    cutoff = np.r_[np.geomspace(start, end, k), np.full(n - k, end)]
    return sweep_lowpass(np.stack([x, x], 1), cutoff, block=64)[:, 0]


def pluck_bass(midi):
    """The woody pluck on top of the sub: 900 Hz closing to 220 Hz in 180 ms."""
    t = _time(2.6 * STEP)
    f = hz(midi + 12)
    x = 0.7 * saw(f, t) + 0.3 * np.tanh(3 * np.sin(2 * np.pi * f * t))
    x = _filter_envelope(x, 900, 220, 0.18) * np.exp(-t / 0.16)
    return fades(np.tanh(1.5 * x), 0.003, 0.03)


def lead(midi, bright=0.0):
    """The hook: two detuned saws plus a marimba's partials, short enough never to ring."""
    t = _time(0.27)
    f = hz(midi)
    body = 0.5 * saw(f * 2 ** (7 / 1200), t) + 0.5 * saw(f * 2 ** (-7 / 1200), t, 1.3)
    body = _filter_envelope(body, 3000 + bright, 650 + bright, 0.22) * np.exp(-t / 0.075)
    wood = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.08)
    wood += 0.35 * np.sin(2 * np.pi * min(3.93 * f, 4200) * t) * np.exp(-t / 0.018)
    return fades(np.tanh(1.4 * (0.75 * body + 0.6 * wood)), 0.002, 0.04)


# ---------------------------------------------------------------- the added layers
def stereo(x):
    return np.stack([x, x], 1) if x.ndim == 1 else x


def _board(x, *plugins):
    return Pedalboard(list(plugins))(stereo(x).T.astype(np.float32), SR).T.astype(float)


def _env(n, attack, decay, sustain, release):
    a, r = int(attack * SR), int(release * SR)
    t = np.arange(n) / SR
    e = sustain + (1 - sustain) * np.exp(-np.maximum(t - attack, 0) / decay)
    e[:a] *= np.linspace(0, 1, a)
    e[-r:] *= np.linspace(1, 0, r)
    return e


def _osc(freq, n, shape="saw", detune_cents=0.0):
    """Band-limited saw or square; `freq` is a number or one value per sample."""
    freq = np.broadcast_to(freq, n) * 2 ** (detune_cents / 1200)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    partials = range(1, int(min(40, 12000 / freq.max())) + 1, 1 if shape == "saw" else 2)
    return (2 / np.pi) * sum(np.sin(k * phase) / k for k in partials)


def _ladder(x, cutoffs, mode=LadderFilter.Mode.LPF24, drive=1.0, block=256):
    """Ladder low-pass with a moving cutoff and almost no resonance."""
    f = LadderFilter(mode=mode, cutoff_hz=float(cutoffs[0]), resonance=0.0, drive=drive)
    out = np.empty(len(x))
    for i in range(0, len(x), block):
        f.cutoff_hz = float(cutoffs[i])
        out[i:i + block] = f.process(x[i:i + block].astype(np.float32), SR, reset=i == 0)
    return out


def _peak(x, peak):
    return x * peak / (np.abs(x).max() + 1e-12)


def driven_sub(midi, steps, dice):
    """A square two octaves and a saw one octave under `midi`, through a driven ladder filter."""
    n = int(steps * STEP * SR)
    x = 0.6 * _osc(hz(midi - 24), n, "square") + 0.4 * _osc(hz(midi - 12), n) + 0.01 * dice.standard_normal(n)
    cutoff = 80 + 500 * _env(n, 0.002, 0.14, 0.15, 0.02)
    y = _ladder(x, cutoff, drive=2.0) * _env(n, 0.003, 0.10, 0.6, 0.04)
    y = 0.5 * y + 0.5 * np.tanh(2.5 * y) / np.tanh(2.5)
    return _peak(filt(y, "highpass", 28, 4), 0.8)


def bass_top(midi, steps):
    """A wide layer above the bass, its lows removed."""
    n = int(steps * STEP * SR)
    x = (_osc(hz(midi), n, detune_cents=9) + _osc(hz(midi), n, detune_cents=-9)) / 2
    y = _board(x * _env(n, 0.003, 0.09, 0.3, 0.03),
               Distortion(drive_db=6), Chorus(rate_hz=0.6, depth=0.25, mix=0.4))
    return _peak(filt(y, "highpass", 160, 4), 0.35)


def _three_band_squeeze(x, amount=0.5):
    """Quiet detail up, peaks down, in three frequency bands."""
    low, high = filt(x, "lowpass", 250, 2), filt(x, "highpass", 2500, 2)
    bands = []
    for band in (low, x - low - high, high):
        level = np.sqrt(np.mean(band ** 2)) + 1e-12
        squeezed = _board(band / level * 0.2, Compressor(threshold_db=-24, ratio=4, attack_ms=3, release_ms=60))
        bands.append(squeezed * level / (np.sqrt(np.mean(squeezed ** 2)) + 1e-12))
    return (1 - amount) * stereo(x) + amount * sum(bands)


def stab(midi, dice, steps=1.5):
    """The sharp counter-stab that answers the hook."""
    n = int(steps * STEP * SR)
    x = 0.55 * _osc(hz(midi), n) + 0.4 * _osc(hz(midi - 12), n) + 0.05 * dice.standard_normal(n)
    y = _ladder(x, 700 + 4500 * _env(n, 0.001, 0.05, 0.1, 0.01), drive=2.0) * _env(n, 0.002, 0.04, 0.55, 0.02)
    y = _board(y, HighpassFilter(300), HighShelfFilter(cutoff_frequency_hz=5000, gain_db=3),
               Distortion(drive_db=8), Chorus(rate_hz=0.8, depth=0.3, mix=0.35))
    return _peak(_three_band_squeeze(y), 0.5)


def arp_note(midi, steps=1):
    """One note of the build-up arp: saw pluck, 18 dB/octave low-pass, chorus, echo, slow drift."""
    n = int((steps * STEP + 0.12) * SR)
    t = np.arange(n) / SR
    pitch = hz(midi) * 2 ** (8 * np.sin(2 * np.pi * 0.23 * t) / 1200)
    x = _osc(pitch, n) * _env(n, 0.002, 0.07, 0.0, 0.03)
    y = _ladder(x, 200 + 2500 * _env(n, 0.001, 0.05, 0.0, 0.01), mode=LadderFilter.Mode.LPF12)
    y = _board(y, LowpassFilter(3200))
    y = np.tanh(1.8 * y) / np.tanh(1.8)
    y = _board(y, Chorus(rate_hz=0.5, depth=0.2, mix=0.3),
               Delay(delay_seconds=3 * STEP, feedback=0.3, mix=0.25))
    pan = 0.4 * np.sin(2 * np.pi * 0.11 * t)
    return _peak(y * np.stack([1 - pan, 1 + pan], 1), 0.4)


def open_filter(x, f0=350, f1=12000):
    """Open a whole part from dark to bright across its length."""
    cutoffs = np.geomspace(f0, f1, len(x))
    return np.stack([_ladder(channel, cutoffs) for channel in stereo(x).T], 1)


def predrop_stab(midi, bars=1, voices=5):
    """Off-beat unison saws that rise into the drop and stop before the silent beat."""
    out = np.zeros(int(bars * BAR * SR))
    n = int(1.6 * STEP * SR)
    for beat in range(int(bars * 4) - 1):
        note = sum(_osc(hz(midi), n, detune_cents=c) for c in np.linspace(-18, 18, voices))
        start = int((beat + 0.5) * BEAT * SR)
        out[start:start + n] += note * _env(n, 0.003, 0.08, 0.3, 0.03) * (0.5 + 0.5 * beat / (bars * 4))
    return _peak(filt(out, "highpass", 200, 4), 0.4)


def down_sweep(dice, bars=2):
    """Noise falling from bright to dark, on the first beat of a drop."""
    n = int(bars * BAR * SR)
    y = _ladder(dice.standard_normal(n) * 0.3, np.geomspace(9000, 250, n))
    return _peak(stereo(filt(y * np.linspace(1, 0, n) ** 1.5, "highpass", 200, 4)), 0.2)
