"""The drum kit: recorded CC0 percussion (see samples/) and one synthesised kick."""
import math
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .dsp import fades, filt, hz, peaking
from .song import SR

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")


def load(name, peak=1.0, semitones=0.0, length=None, highpass=None):
    """A sample, trimmed to its attack and normalised to `peak`."""
    x, rate = sf.read(os.path.join(SAMPLES, name + ".wav"), always_2d=True)
    x = x.mean(1)
    if rate != SR:
        d = math.gcd(rate, SR)
        x = resample_poly(x, SR // d, rate // d)
    onset = max(0, int(np.argmax(np.abs(x) > 0.04 * np.abs(x).max())) - int(0.001 * SR))
    x = x[onset:]
    if semitones:                                    # retune by playing faster or slower
        ratio = 2 ** (semitones / 12)
        x = np.interp(np.arange(0, len(x) - 1, ratio), np.arange(len(x)), x)
    if highpass:
        x = filt(x, "highpass", highpass, 2)
    if length:
        x = x[:int(length * SR)]
    x = fades(x, 0.0005, min(0.06, 0.3 * len(x) / SR))
    return peak * x / np.abs(x).max()


def tuned(name, midi, **options):
    """Retune a drum so that its strongest low partial lands on a note of the song."""
    x, rate = sf.read(os.path.join(SAMPLES, name + ".wav"), always_2d=True)
    mono = x.mean(1)
    onset = int(np.argmax(np.abs(mono) > 0.04 * np.abs(mono).max()))
    body = mono[onset + int(0.02 * rate):onset + int(0.25 * rate)]
    spectrum = np.abs(np.fft.rfft(body * np.hanning(len(body)), 1 << 16))
    freqs = np.fft.rfftfreq(1 << 16, 1 / rate)
    low = (freqs > 60) & (freqs < 400)
    found = freqs[low][np.argmax(spectrum[low])]
    semitones = 12 * math.log2(hz(midi) / found)
    semitones -= 12 * round(semitones / 12)          # never move by more than half an octave
    return load(name, semitones=semitones, **options)


def _kick():
    """A deep, muted kick with a little real drum skin on its front."""
    t = np.arange(int(0.5 * SR)) / SR
    pitch = 46 + 62 * np.exp(-t / 0.035)
    s = np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / 0.21)
    s = np.tanh(1.5 * s) / np.tanh(1.5)
    s = fades(filt(s, "lowpass", 1400, 2), 0, 0.05)
    n = int(0.0025 * SR)
    s[:n] *= np.linspace(0, 1, n)
    body = filt(np.tanh(1.8 * s) / np.tanh(1.8), "lowpass", 1100, 2)[:int(0.3 * SR)]
    body = fades(body, 0, 0.12)
    skin = load("BDrumNew_hit_v7_rr1_Sum", 0.3, length=0.2, highpass=90)
    body[:len(skin)] += skin
    return fades(body[:int(0.2 * SR)].copy(), 0, 0.09)


class Kit:
    def __init__(self):
        self.kick = _kick()
        quieter = 10 ** (-3 / 20)
        self.rim = [quieter * (load(f"TomL_rimS_v4_rr{i}_Mid", 0.7, length=0.14, highpass=250)
                               + np.pad(load(f"Darbuka_2_hit_vl2_rr{i}", 0.45, length=0.09, highpass=300),
                                        (0, int(0.14 * SR) - int(0.09 * SR)))) for i in (1, 2)]
        self.lo = [tuned(f"TomL_HitS_v3_rr{i}_Mid", 43, peak=1.0, length=0.26, highpass=75) for i in (1, 2)]
        self.mid = [tuned(f"Tumba_HitN_v3_rr{i}_Sum", 48, peak=1.0, length=0.24, highpass=110) for i in (1, 2)]
        self.hi = [tuned(f"Conga_HitN_v3_rr{i}_Sum", 55, peak=0.95, length=0.22, highpass=150) for i in (1, 2)]
        self.cg = [tuned(f"Quinto_HitN_v3_rr{i}_Sum", 60, peak=0.9, length=0.2, highpass=180) for i in (1, 2)]
        self.clap = load("Clap_rr1", 0.8, highpass=500)
        shaker = {name: load(f"Mid_Shaker{name}", 0.75, highpass=3500, length=0.09)
                  for name in ("HighFaster_Down_rr1", "LowFaster_Down_rr1", "HighFaster_Down_rr2",
                               "HighFaster_Up_rr1", "LowFaster_Up_rr1", "HighFaster_Up_rr2")}
        self.shakers = [[shaker[f"{kind}_{way}_{rr}"] for kind, rr in
                         (("HighFaster", "rr1"), ("LowFaster", "rr1"), ("HighFaster", "rr2"))]
                        for way in ("Down", "Up")]
        self._turn = {}

    def next(self, key, pool):
        """Take the next recording in turn, so that repeats do not sound like a machine."""
        self._turn[key] = self._turn.get(key, 0) + 1
        return pool[self._turn[key] % len(pool)]


def click():
    """A short 2-4 kHz knock from a recorded clave, to put an edge on the kick."""
    x = load("claves_mf", 1.0, length=0.014)
    x = filt(np.r_[x, np.zeros(int(0.006 * SR))], "bandpass", [2000, 4000])
    return x / np.abs(x).max()


def boom(dice):
    """The low hit on the first beat of a drop."""
    t = np.arange(int(3.0 * SR)) / SR
    pitch = 33 + 40 * np.exp(-t / 0.12)
    s = np.sin(2 * np.pi * np.cumsum(pitch) / SR) * np.exp(-t / 0.8)
    s += filt(dice.standard_normal(len(t)), "lowpass", 900) * np.exp(-t / 0.35) * 0.3
    return fades(np.tanh(1.3 * s), 0.003, 0.5)


def closed_hat():
    return load("HiHat_Close_rr1_Mid", 1.0, length=0.07, highpass=5000)


def open_hat(round_robin):
    x = load(f"HiHat_HitO_rr{round_robin}_Mid", 1.0, length=0.2, highpass=5000)
    return peaking(x, 3558, -7.0, 5.0)                                  # takes out a ring


def agogo(name, midi):
    """An agogo bell tuned by its strongest partial."""
    x = load(name, 1.0, length=0.2, highpass=500)
    spectrum = np.abs(np.fft.rfft(x, 1 << 16))
    freqs = np.fft.rfftfreq(1 << 16, 1 / SR)
    band = (freqs > 700) & (freqs < 2200)
    ratio = hz(midi) / freqs[band][np.argmax(spectrum[band])]
    return np.interp(np.arange(0, len(x) - 1, ratio), np.arange(len(x)), x)
