"""What plays when. Every sound is placed on a "bus" (one array per instrument group);
mixing.py then processes the buses and adds the drop's bass, hook and extra layers.

    0:00  intro       shaker, hand drums, sub pulse, kick
    0:24  voice       her first line over the groove; the bass drops out as it ends
    0:56  drop 1      riff and hook; she answers on bars 3 and 4 of every four
    1:44  breakdown   her verse over the string bed
    2:16  drop 2      the same, an octave-layered hook, open hats and bells
    3:04  outro       kick, shaker, bass
"""
import numpy as np

from . import synths
from .drums import Kit, agogo, boom, click, closed_hat, open_hat
from .dsp import automation, fades, filt, noise_sweep, sweep_lowpass
from .song import (ANSWERS_1, ANSWERS_2, BAR, BEAT, BREAK, CHOPS_1, CHOPS_2, DROP1, DROP2, END,
                   FILLS, HANDOVER, LINES, SR, STEP, TAIL, VOICE, at)

BUSES = ("kick", "perc", "sub", "bass", "vocal", "echo", "ghost", "extra", "pad", "bed", "riser", "fx", "gap")


class Track:
    def __init__(self, samples):
        self.n = samples
        self.bus = {name: np.zeros((samples, 2)) for name in BUSES}
        self.kicks = []                              # kick positions, for sidechaining

    def put(self, bus, sound, position, gain=1.0, pan=0.0, echo=0.0):
        """Add a sound to a bus; `echo` also sends that share of it to the echo bus."""
        position = int(position)
        if position < 0:
            sound, position = sound[-position:], 0
        end = min(self.n, position + len(sound))
        if end <= position:
            return
        part = sound[:end - position]
        if part.ndim == 1:
            left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
            part = np.stack([part * left, part * right], 1) * 1.414
        self.bus[bus][position:end] += part * gain
        if echo:
            self.bus["echo"][position:end] += part * gain * echo


class Drummer:
    """Plays the fixed one-bar groove, with a little human timing."""

    def __init__(self, track, kit, dice):
        self.track, self.kit, self.dice = track, kit, dice

    def hit(self, sound, bar, step, gain, pan=0.0, late=0.0):
        position = at(bar, step) + int((late + self.dice.normal(0, 0.0005)) * SR)
        self.track.put("perc", sound, position, gain * self.dice.uniform(0.98, 1.02), pan)

    def skip(self, hits):
        """Bars that another part plays instead still use up their random numbers,
        so that the later hits keep exactly the timing of the released mix."""
        for _ in range(hits):
            self.dice.normal(0, 0.0005)
            self.dice.uniform(0.98, 1.02)

    def bar(self, bar, kick=True, clap=True, tribal=False, lift=False):
        kit = self.kit
        if kick:
            for step in (0, 4, 8, 12):
                self.track.put("kick", kit.kick, at(bar, step), 0.85)
                self.track.kicks.append(at(bar, step))
        for step in range(16):
            accent = (0.88, 0.32, 0.62, 0.40)[step % 4]
            self.hit(kit.shakers[step % 2][0], bar, step, 0.33 * accent, 0.4)
        if clap:                                            # strictly 2 and 4
            for step in (4, 12):
                self.hit(kit.clap, bar, step, 0.36, 0.0, 0.005)
                self.hit(kit.rim[0], bar, step, 0.16, -0.15, 0.005)
        if tribal:
            for step, sound, gain, pan in ((3, kit.mid[0], 0.3, 0.25), (6, kit.mid[0], 0.18, 0.25),
                                           (11, kit.lo[0], 0.34, -0.2), (14, kit.hi[0], 0.18, -0.3)):
                self.hit(sound, bar, step, gain, pan, 0.006)
        if lift:                                            # drop 2's one extra part
            for step in (7, 15):
                self.hit(kit.cg[0], bar, step, 0.15, 0.35, 0.005)


def bass_bar(track, bar, gain=1.0):
    """The plain bass used outside the drops: C on the four off-beats."""
    for step, length, accent in ((2, 1.25, 1.0), (6, 1.0, 0.8), (10, 1.25, 0.95), (14, 1.0, 0.8)):
        track.put("sub", synths.thump(synths.C2, length), at(bar, step), 0.62 * accent * gain)
        track.put("bass", synths.warm(synths.C2, length), at(bar, step), accent * gain)


def glide_in(phrase, bars=2):
    """A phrase that arrives: low-pass opening from 700 Hz to 12 kHz, and a soft fade-in."""
    n = min(len(phrase), int(bars * BAR * SR))
    cutoff = np.r_[np.geomspace(700, 12000, n), np.full(len(phrase) - n, 12000.0)]
    y = sweep_lowpass(phrase, cutoff)
    y = y * np.r_[np.linspace(0.25, 1, n), np.ones(len(phrase) - n)][:, None]
    k = int(0.15 * SR)
    y[:k] *= np.linspace(0, 1, k)[:, None]
    return y


def phrase_ends(x):
    """Samples where the voice stops for at least half a beat (these get echo throws)."""
    hop = 441
    peak = np.abs(x).max(1) if x.ndim == 2 else np.abs(x)
    level = np.array([peak[i:i + hop * 2].max() for i in range(0, len(peak), hop)])
    on = level > 0.09 * np.percentile(level, 95)
    gap = int(0.5 * BEAT * SR / hop)
    return [i * hop for i in range(1, len(on) - gap) if on[i - 1] and not on[i:i + gap].any()]


def sing(track, phrase, bar, gain=1.0, echo_gain=None, throws_before=1e9):
    """Place a sung phrase with its one-beat pickup, and echo the end of each line."""
    start = at(bar) - int(BEAT * SR)
    track.put("vocal", phrase, start, gain)
    for end in phrase_ends(phrase):
        if end / SR > throws_before:
            continue
        a = max(0, end - int(BEAT * SR))
        track.put("echo", fades(phrase[a:end].copy(), 0.08, 0.05), start + a,
                  gain * 0.6 if echo_gain is None else echo_gain)


# ------------------------------------------------------------------------------------- sections
def groove_and_voice(track, drummer, song, dice):
    """Bars 12 to the end of drop 2: drums, plain bass, her lines, the string bed."""
    knock = click()
    swell = song.swell(8, dice.texture)

    # bars 0-11 are played by intro() instead
    drummer.skip(8 * 20 + 4 * 24)

    # her first line; the bass leaves while it ends and returns for the build
    for i in range(16):
        bar = VOICE + i
        if bar in HANDOVER:
            drummer.bar(bar)
        else:
            drummer.bar(bar, tribal=True)
            bass_bar(track, bar, 0.8)
    track.put("sub", synths.drone(len(HANDOVER)), at(HANDOVER[0]), 0.3)
    sing(track, glide_in(song.ref), VOICE, throws_before=14.0)
    sing(track, song.line, VOICE + 12, 0.95)

    def drop_clicks(bar):
        for step in (0, 4, 8, 12):
            accent = 0.3 if bar in (DROP1, DROP2) and step == 0 else 0.18
            track.put("kick", knock, at(bar, step), accent)

    for bar in range(DROP1, BREAK):
        drummer.bar(bar, tribal=True)
        drop_clicks(bar)

    # breakdown: the drums thin out, then come back
    for i in range(16):
        bar = BREAK + i
        drummer.bar(bar, clap=i < 4, tribal=i < 4 or i >= 8)
        bass_bar(track, bar, float(np.interp(i, [0, 4, 8, 15], [0.9, 0.35, 0.45, 0.8])))
    sing(track, glide_in(song.verse), BREAK, 1.0)
    track.put("bed", fades(swell.copy(), 2.0, 2.0), at(BREAK), 0.45)
    track.put("bed", fades(swell.copy(), 2.0, 1.0), at(BREAK + 8) - int(BAR * SR), 0.55)

    for bar in range(DROP2, TAIL):
        drummer.bar(bar, tribal=True, lift=True)
        drop_clicks(bar)
    drummer.skip(2 * 20)                                        # replaced by outro()


def transitions(track, song, dice):
    """Risers, falling noise, the hit on each drop and the syllable alone in the silent beat."""
    booms = dice.boom
    booms.standard_normal(82_908)                              # same noise as the released mix
    syllable = song.piece(1.3, 0.9)
    for drop in (DROP1, DROP2):
        bed = song.string_bed(32, 1200 if drop == DROP1 else 1500, dice.texture)
        shape = np.interp(np.arange(len(bed)) / SR / BAR, [0, 4, 4.01, 28, 32], [0.1, 0.7, 1.0, 1.0, 0.0])
        track.put("pad", bed * shape[:, None], at(drop - 4))
        track.put("fx", boom(booms), at(drop), 0.4)
        track.put("gap", syllable, int((drop * BAR - BEAT) * SR))

    length = 3.75 * BAR                                        # stops short of the silent beat
    for drop in (DROP1, DROP2):
        up = noise_sweep(length, 300, 8000, dice.hands)
        up *= (np.linspace(0, 1, len(up)) ** 2)[:, None]
        track.put("riser", fades(up, 0.0, 0.008), at(drop - 4))
        strings = song.swell(4, dice.texture)[:int(length * SR)]
        rise = sweep_lowpass(strings, np.geomspace(200, 2400, len(strings)))
        rise = rise * (np.linspace(0, 1, len(rise)) ** 1.8)[:, None]
        track.put("fx", fades(rise / np.abs(rise).max(), 0.0, 0.008), at(drop - 4), 0.22)
    down = noise_sweep(2 * BAR, 7000, 300, dice.hands)
    down *= (np.linspace(1, 0, len(down)) ** 2)[:, None]
    track.put("riser", fades(down, 0.02, 0.1), at(BREAK), 0.6)


def drop_percussion(track):
    """Hats, tom fills and bells that make the two drops grow."""
    kit = Kit()

    def hit(sound, bar, step, gain, pan=0.0, late=0.0):
        track.put("extra", sound, at(bar, step) + int(late * SR), gain, pan)

    hat = closed_hat()
    for bar in range(DROP1 + 12, BREAK):                       # drop 1 moves on at its 13th bar
        for step in (2, 6, 10, 14):
            hit(hat, bar, step, 0.2, 0.3)

    for bar in FILLS:
        for i, (step, drum) in enumerate(((8, "mid"), (10, "lo"), (11, "lo"), (12, "lo"), (14, "lo"), (15, "mid"))):
            hit(kit.next(drum, getattr(kit, drum)), bar, step, 0.34 + 0.03 * i, (-0.25, 0.25)[i % 2], 0.004)
    stopped = {at(bar, step) for bar in FILLS for step in (8, 12)}
    track.kicks = [k for k in track.kicks if k not in stopped and k < at(TAIL)]

    opened = [open_hat(1), open_hat(2)]
    bell_low, bell_high = agogo("Agogo_Low_v2_rr1_Mid", 84), agogo("Agogo_High_v2_rr1_Mid", 91)
    for bar in range(DROP2, TAIL):
        for i, step in enumerate((2, 6, 10, 14)):
            hit(opened[i % 2], bar, step, 0.15, -0.35)
        for step, sound, gain, pan in ((3, bell_low, 0.085, -0.85), (6, bell_high, 0.06, 0.85),
                                       (10, bell_low, 0.065, -0.85), (13, bell_high, 0.05, 0.85),
                                       (1, kit.cg[0], 0.12, -0.75), (9, kit.hi[0], 0.17, 0.75),
                                       (11, kit.hi[1], 0.12, 0.75)):
            hit(sound, bar, step, gain, pan, 0.004)


def outro(track, drummer):
    """Eight bars for the next DJ: kick, shaker, bass."""
    start = at(TAIL) - int(0.004 * SR)
    for name in ("kick", "perc", "sub", "bass"):
        track.bus[name][start:] = 0
    for bar in range(TAIL, END):
        drummer.bar(bar, clap=False)
        bass_bar(track, bar)


def call_and_response(track, song):
    """Her voice in the drops: the hook leads for two bars, she answers for two."""
    word, line, low = song.word, song.line, song.word_octave_down()
    for bar in ANSWERS_1 + ANSWERS_2:
        track.put("vocal", word, at(bar), 0.72, echo=0.4)
    for bar in CHOPS_1 + CHOPS_2:
        track.put("vocal", word, at(bar, 8), 0.72, echo=0.8)
    for bar in LINES:
        sing(track, line, bar, 1.2, echo_gain=0.72)
    for bar in ANSWERS_2:                                      # an octave-down double in drop 2
        track.put("ghost", low, at(bar))
    for bar in CHOPS_2:
        track.put("ghost", low, at(bar, 8))


def _loose_shaker(track, kit, bar, gain, dice):
    """16ths with 15 ms of swing, uneven the way a hand is."""
    for step in range(16):
        velocity = (0.88, 0.32, 0.62, 0.40)[step % 4] + dice.uniform(-0.05, 0.05)
        position = (int((bar * 16 + step) * STEP * SR) + (int(0.015 * SR) if step % 2 else 0)
                    + int(dice.normal(0, 0.002) * SR))
        sound = kit.next(f"shaker{step % 2}", kit.shakers[step % 2])
        track.put("perc", sound, max(0, position), gain * velocity, 0.4)


def intro(track, kit, dice):
    """Bars 0-11: a slow arrival. The kick only joins at bar 9."""
    edge = at(VOICE) - int(0.004 * SR)
    for name, bus in track.bus.items():
        if name != "vocal":                                    # her pickup is handled in mixing.py
            bus[:edge] = 0
    track.kicks = [k for k in track.kicks if k >= edge]

    def play(sound, bar, step, gain, pan=0.0, late=0.006):
        position = at(bar, step) + int((late + dice.intro.normal(0, 0.0018)) * SR)
        track.put("perc", sound, position, gain, pan)

    for bar in range(VOICE):
        _loose_shaker(track, kit, bar, float(np.interp(bar, [0, 3, 8, 11], [0.14, 0.28, 0.3, 0.33])), dice.intro)
        if bar >= 4:                                           # hand percussion, easing in
            ease = float(np.interp(bar, [4, 7], [0.55, 1.0]))
            last = bar == 11
            for step, sound, gain, pan in ((3, kit.hi[0], 0.3, 0.3), (6, kit.cg[0], 0.2, -0.35),
                                           (7, kit.cg[1], 0.09, -0.35), (11, kit.mid[0], 0.3, -0.2),
                                           (14, kit.hi[1], 0.22, 0.3)):
                if not (last and step >= 8):
                    play(sound, bar, step, gain * ease, pan)
            for step in (4, 12):
                play(kit.rim[0], bar, step, 0.13 * ease, -0.15)
    for i, (step, drum) in enumerate(((8, "mid"), (10, "lo"), (11, "lo"), (13, "lo"), (14, "lo"))):
        play(kit.next(drum, getattr(kit, drum)), 11, step, 0.24 + 0.025 * i, (-0.2, 0.2)[i % 2], 0.004)

    for bar in range(4, 8):                                    # a muted sub pulse under the hands
        for step, length, accent in ((2, 1.25, 1.0), (6, 1.0, 0.8), (10, 1.25, 0.95), (14, 1.0, 0.8)):
            note = filt(np.r_[synths.thump(synths.C2, length), np.zeros(int(0.03 * SR))], "lowpass", 140, 4)
            swell = float(np.interp(bar + step / 16, [4, 7.5], [0.15, 0.8]))
            track.put("sub", note, at(bar, step), 0.62 * accent * swell)

    kicks = np.zeros((int(VOICE * BAR * SR) + SR, 2))          # bars 9-12: the kick opens up
    for bar in range(8, VOICE):
        bass_bar(track, bar, 0.9)
        for step in (0, 4, 8, 12):
            position = at(bar, step)
            kicks[position:position + len(kit.kick)] += kit.kick[:, None] * 0.85
            track.kicks.append(position)
    cutoff = automation(len(kicks), [(0, 600), (8, 600), (12, 16000), (20, 16000)], log=True)
    fader = 10 ** (automation(len(kicks), [(0, -6), (8, -6), (10, 0), (20, 0)]) / 20)
    opened = sweep_lowpass(kicks, cutoff) * fader[:, None]
    end = min(at(VOICE), len(opened))
    track.bus["kick"][at(8):end] += opened[at(8):end]


def handover_parts(kit, dice):
    """A shaker and a quiet arpeggio for 0:39-0:50, under the end of her first line."""
    part = Track(int(26 * BAR * SR) + 6 * SR)
    notes = (48, 55, 60, 55, 48, 60, 55, 48)
    for bar in range(20, 24):
        _loose_shaker(part, kit, bar, 0.3, dice.intro)
        for step in range(16):
            gain = 0.55 if step % 4 == 0 else (1.0 if step % 4 == 2 else 0.75)
            part.put("bass", synths.pluck(notes[step % 8]), at(bar, step), gain, 0.3 if step % 2 else -0.3)
    for step in range(8):                                      # the arp leaves as she returns
        part.put("bass", synths.pluck(notes[step % 4]), at(24, step), 0.6 * (1 - step / 8),
                 0.3 if step % 2 else -0.3)
    return part.bus["perc"], part.bus["bass"]


def arrange(song, dice):
    """The whole track on its buses. Returns (track, kit, handover parts)."""
    track = Track(int(END * BAR * SR) + 6 * SR)
    kit = Kit()
    drummer = Drummer(track, kit, dice.hands)
    dice.texture.uniform(0.985, 1.015)                         # same string textures as the release
    groove_and_voice(track, drummer, song, dice)
    transitions(track, song, dice)
    drop_percussion(track)
    outro(track, drummer)
    call_and_response(track, song)
    handover_kicks = [k for k in track.kicks if at(19) <= k < at(26)]
    intro(track, kit, dice)
    shaker, arp = handover_parts(kit, dice)
    return track, kit, (shaker, arp, handover_kicks)
