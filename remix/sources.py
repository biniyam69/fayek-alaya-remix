"""Everything cut from the song itself: her voice on the 120 BPM grid, and the string beds.

Needs three files you supply: the original song and its two stems (voice and instrumental).
Uses the `ffmpeg` and `rubberband` (version 3 or later) command line tools.
"""
import os

import librosa
import numpy as np
import soundfile as sf

from .dsp import fades, filt, peaking, run
from .song import BAR, BEAT, CLIP_ENDS, CLIPS, SR, STRING_SHIFT, VOICE_SHIFT


def _decode(path, out):
    """Any audio file to a 44.1 kHz stereo array."""
    run("ffmpeg", "-y", "-i", path, "-map", "0:a:0", "-ar", str(SR), "-ac", "2", out)
    return sf.read(out)[0]


def _find_beats(mono):
    """Beat times of the original recording (about 112 BPM, drifting), lightly smoothed."""
    _, percussive = librosa.effects.hpss(mono)
    hop = 256
    low = filt(mono, "lowpass", 220, 4).astype(np.float32)
    full = librosa.onset.onset_strength(y=mono, sr=SR, hop_length=hop)
    hits = librosa.onset.onset_strength(y=percussive, sr=SR, hop_length=hop)
    bass = librosa.onset.onset_strength(y=low, sr=SR, hop_length=hop, fmax=400, n_mels=24)
    strength = full / full.std() + hits / hits.std() + 1.5 * bass / bass.std()
    _, frames = librosa.beat.beat_track(onset_envelope=strength, sr=SR, hop_length=hop,
                                        bpm=112, tightness=300, trim=False)
    raw = frames * hop / SR
    smooth = raw.copy()
    for i in range(len(raw)):                          # straight-line fit over seven beats
        a, b = max(0, i - 3), min(len(raw), i + 4)
        smooth[i] = np.polyval(np.polyfit(np.arange(a, b), raw[a:b], 1), i)
    return smooth


def _quiet_gaps(x, floor_db=-42.0):
    """Turn the stem down where she is not singing, so nothing leaks between phrases."""
    hop = 441
    level = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x), hop)])
    gain = np.where(20 * np.log10(level + 1e-9) < floor_db, 10 ** (-24 / 20), 1.0)
    gain = np.convolve(gain, np.ones(7) / 7, "same")
    gain = np.interp(np.arange(len(x)), np.arange(len(gain)) * hop + hop / 2, gain)
    return x * gain[:, None]


def _end_at(x, start, stop):
    a, b = int(start * SR), int(stop * SR)
    y = x[:b].copy()
    y[a:] *= (np.linspace(1, 0, b - a) ** 1.5)[:, None]
    return y


class Song:
    """The source material, prepared inside `work`."""

    def __init__(self, song, vocals, instrumental, work):
        self.work = work
        os.makedirs(work, exist_ok=True)
        mono = _decode(song, self._path("song.wav")).mean(1).astype(np.float32)

        def stem(path, name):
            x = _decode(path, self._path(name))
            return np.pad(x, ((0, max(0, len(mono) - len(x))), (0, 0)))[:len(mono)]

        voice = stem(vocals, "stem_voice.wav")
        self.music = stem(instrumental, "stem_music.wav").mean(1)
        beat_times = _find_beats(mono)
        self.ref = self._clip("ref1", voice, beat_times)
        self.verse = self._clip("verse", voice, beat_times)

        # a held chord from the orchestra, for the swells
        harmonic = librosa.effects.harmonic(self.music.astype(np.float32), margin=2.0)
        self.chord = self._retune(harmonic[int(0.3 * SR):int(5.8 * SR)], STRING_SHIFT, "chord")
        # two more chords, for the string bed
        music = self.music.astype(np.float32)
        self.bed_sources = []
        for name, start in (("bed_a", 150.0), ("bed_b", 38.5)):
            part = librosa.effects.harmonic(music[int(start * SR):int((start + 3.0) * SR)], margin=2.0)
            self.bed_sources.append(self._retune(part, STRING_SHIFT, name))

    def _path(self, name):
        return os.path.join(self.work, name)

    def _retune(self, audio, semitones, name, extra=()):
        src, dst = self._path(f"{name}_src.wav"), self._path(f"{name}.wav")
        sf.write(src, audio, SR, subtype="FLOAT")
        run("rubberband", "-3", *extra, "-p", str(semitones), src, dst)
        return sf.read(dst)[0]

    def _clip(self, name, voice, beat_times):
        """Cut a phrase and time-stretch it so that every one of its beats lands on ours."""
        first, last = CLIPS[name]
        s0, s1 = first - 1, min(last + 2, len(beat_times) - 1)
        t0, t1 = beat_times[s0], beat_times[s1]
        src, dst = self._path(f"{name}_src.wav"), self._path(f"{name}.wav")
        sf.write(src, voice[int(t0 * SR):int(t1 * SR)], SR, subtype="FLOAT")
        time_map = self._path(f"{name}.map")
        with open(time_map, "w") as f:
            for i in range(s0 + 1, s1):
                f.write(f"{int((beat_times[i] - t0) * SR)} {int((i - s0) * BEAT * SR)}\n")
        run("rubberband", "-3", "-F", "-p", str(VOICE_SHIFT), "-M", time_map,
            "-D", f"{(s1 - s0) * BEAT:.6f}", src, dst)
        x = sf.read(dst)[0]
        n = int(0.6 * BEAT * SR)
        x[:n] *= np.linspace(0, 1, n)[:, None]
        x[-int(BEAT * SR):] *= np.linspace(1, 0, int(BEAT * SR))[:, None]
        return _end_at(_quiet_gaps(x), *CLIP_ENDS[name])

    # ---- pieces of her first line -----------------------------------------------------------
    def piece(self, first_beat, beats, attack=0.06, release=0.12):
        a = int(first_beat * BEAT * SR)
        return fades(self.ref[a:a + int(beats * BEAT * SR)].copy(), attack, release)

    @property
    def word(self):
        """"Fayek Alaya", the drop's answer."""
        return self.piece(1.3, 3.0)

    @property
    def line(self):
        return fades(self.ref[:int(10 * BEAT * SR)].copy(), 0.1, 0.4)

    def word_octave_down(self):
        low = self._retune(self.word, -12, "word_low", extra=("-F",))
        low = filt(filt(low, "highpass", 130, 4), "lowpass", 2500, 2)
        return fades(low.copy(), 0.03, 0.1)

    # ---- strings ------------------------------------------------------------------------------
    def swell(self, bars, dice):
        """A darkened, tape-saturated cloud of one held chord."""
        seconds = bars * BAR
        bed = grain_cloud(self.chord, seconds, dice, grain=0.45, density=14, detune=0.08)
        bed = filt(filt(bed, "lowpass", 1900, 3), "highpass", 140)
        bed = np.tanh(bed * 6) / 6
        return fades(bed, seconds * 0.55, seconds * 0.35)

    def string_bed(self, bars, top, dice):
        """Two chords taking turns every eight bars, low-passed at `top` Hz."""
        clouds = []
        for source in self.bed_sources:
            cloud = grain_cloud(source, bars * BAR, dice, grain=0.5, density=16, detune=0.05)
            cloud = peaking(peaking(cloud, 523, -7.0, 4.0), 785, -2.5, 4.0)    # no whistling
            cloud = filt(filt(cloud, "highpass", 250, 6), "lowpass", top, 8)
            if top > 1200:
                cloud = peaking(cloud, 1566, -9.0, 6.0)
            clouds.append(cloud / np.sqrt(np.mean(cloud ** 2)))
        t = np.arange(len(clouds[0])) / SR / BAR
        mix = np.interp(t % 16, [0, 7, 8.5, 14.5, 16], [0, 0, 1, 1, 0])[:, None]
        return fades(clouds[0] * np.cos(mix * np.pi / 2) + clouds[1] * np.sin(mix * np.pi / 2), 0.6, 0.8)


def grain_cloud(source, seconds, dice, grain=0.18, density=28, detune=0.06):
    """Freeze a short sound into a long, wide pad by scattering overlapping grains."""
    n, length = int(seconds * SR), int(grain * SR)
    out = np.zeros((n + length, 2))
    window = np.hanning(length)
    index = np.arange(length)
    for k in range(int(seconds * density)):
        position = int(k / density * SR + dice.uniform(-0.01, 0.01) * SR)
        position = min(max(position, 0), n - 1)
        rate = 2 ** (dice.uniform(-detune, detune) / 12)
        start = dice.uniform(0.1, 0.85) * max(1, len(source) - length * rate - 1)
        piece = np.interp(start + index * rate, np.arange(len(source)), source) * window
        pan = dice.uniform(-0.8, 0.8)
        out[position:position + length, 0] += piece * np.cos((pan + 1) * np.pi / 4)
        out[position:position + length, 1] += piece * np.sin((pan + 1) * np.pi / 4)
    out = out[:n]
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-9) * 0.1
