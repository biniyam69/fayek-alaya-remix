"""Buses to stems: her voice chain, drum processing, sidechaining, the intro, the drops' bass,
hook and extra layers, and the polish (EQ and one reverb) before mastering."""
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from pedalboard import Distortion, Pedalboard, Reverb
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

from . import synths
from .drums import SAMPLES, closed_hat, open_hat
from .dsp import (automation, compress, db, duck, fades, filt, leveller, peaking, pingpong, pump,
                  reverb, rms, rms_db, sweep_highpass, sweep_lowpass, widen)
from .mastering import tone_match
from .song import (ANSWERS_1, ANSWERS_2, BAR, BASS_RIFF, BEAT, BREAK, BRIDGE_RMS, CHOPS_1, CHOPS_2,
                   DROP1, DROP2, END, FILLS, HOOK, INTRO_BELOW_DROP_LUFS, INTRO_MASTER_GAIN, LENGTH,
                   LINES, MID_BASS_GAIN, PAD_GAIN, RIFF_LOW_RMS, RISER_GAIN, SR, TAIL, VOICE, at)

INTRO = int(VOICE * BAR * SR)                    # samples in the intro
DROPS = [(DROP1, BREAK), (DROP2, TAIL)]
DROP1_SPAN = slice(at(DROP1), at(BREAK))


def span(x, bar0, bar1):
    return x[int(bar0 * BAR * SR):int(bar1 * BAR * SR)]


def level_to(x, reference, gain_db):
    """Scale x to sit `gain_db` from `reference`, both measured over the first drop."""
    want = rms_db(span(reference, DROP1, BREAK)) + gain_db
    return x * db(want - rms_db(span(x, DROP1, BREAK)))


def band(x, low, high):
    return sosfiltfilt(butter(4, [low, high], "bandpass", fs=SR, output="sos"), x, axis=0)


def inside(size, spans, ramp=0.008):
    """1 inside the (start, end) sample spans, 0 outside, with short joins."""
    out, k = np.zeros(size), int(ramp * SR)
    for i, j in spans:
        out[i:j] = 1
        out[i - k:i] = np.linspace(0, 1, k)
        out[j:j + k] = np.linspace(1, 0, k)[:len(out[j:j + k])]
    return out[:, None]


def drop_spans(size):
    return inside(size, [(at(a), at(b)) for a, b in DROPS])


def _stamp(buf, sound, position, gain=1.0, pan=0.0):
    """Add a mono sound to a stereo buffer with a pan position."""
    end = min(len(buf), position + len(sound))
    left, right = np.cos((pan + 1) * np.pi / 4) * 1.414, np.sin((pan + 1) * np.pi / 4) * 1.414
    buf[position:end, 0] += sound[:end - position] * gain * left
    buf[position:end, 1] += sound[:end - position] * gain * right


def _add(buf, sound, position, gain=1.0):
    """Add a stereo sound to a stereo buffer."""
    end = min(len(buf), position + len(sound))
    buf[position:end] += sound[:end - position] * gain


# ------------------------------------------------------------------------------------ her voice
def her_voice(raw):
    """Clean up, level and compress her, a few dB under the beat."""
    voice = filt(raw, "highpass", 150, 2)
    voice = voice - 0.15 * filt(voice, "bandpass", [280, 560]) + 0.06 * filt(voice, "bandpass", [2000, 4800])
    sung = np.abs(voice).max(1) > 0.005
    voice = voice * db(-14.5 - rms_db(voice[sung]))
    target = rms_db(compress(voice, -17.5, 3.0)[sung])
    out = compress(leveller(voice), -18.0, 4.0, 0.004, 0.12)
    return out * db(target - 3.8 - rms_db(out[sung]))


def _drop_windows(n, words, line_bars, line_len, word_len):
    """1 where her drop vocals are, 0 elsewhere."""
    mask = np.zeros(n)
    spans = [(at(bar, 8), word_len) for bar in words]
    spans += [(at(bar) - int(BEAT * SR), line_len) for bar in line_bars]
    edge = int(0.008 * SR)
    for position, length in spans:
        mask[position - edge:position + length + edge] = 1
    return mask[:, None]


def _grit(x, on):
    """Warm saturation at 30% wet, then 350 Hz to 3.8 kHz, at the level it came in."""
    peak = np.percentile(np.abs(x[on]), 99.5)
    board = Pedalboard([Distortion(drive_db=5.0)])
    wet = board((x / peak).T.astype(np.float32), SR).T.astype(float) * peak
    wet *= np.sqrt(np.mean(x[on] ** 2) / np.mean(wet[on] ** 2))
    y = filt(filt(0.7 * x + 0.3 * wet, "highpass", 350, 3), "lowpass", 3800, 3)
    return y * np.sqrt(np.mean(x[on] ** 2) / np.mean(y[on] ** 2))


def _voice_buses(track):
    """(her dry voice, her echoes). Drop lines are saturated and pumped; the rest stay clean."""
    bus, n = track.bus, track.n
    bus["vocal"][:at(VOICE) - int(0.004 * SR)] = 0             # the pickup is added in intro_window()
    voice = her_voice(bus["vocal"])
    match = db(rms_db(voice) - rms_db(bus["vocal"]))
    word_len, line_len = int(3.0 * BEAT * SR), int(10 * BEAT * SR)
    # "bar - 0.5, step 8" is beat 1 of the bar: the answers; the chops start on beat 3
    answers = [b - 0.5 for b in ANSWERS_1 + ANSWERS_2]
    mask = _drop_windows(n, answers + CHOPS_1 + CHOPS_2, LINES, line_len, word_len)
    on = mask[:, 0] > 0
    echo_clean = pingpong(bus["echo"] * (1 - mask) * match, BEAT, feedback=0.5, taps=6)
    echo_drop = pingpong(bus["echo"] * mask * match, BEAT, feedback=0.5, taps=6)
    dirty = _grit(voice * mask, on)

    ghost = bus["ghost"]                                        # octave-down double, 10 dB under
    doubled = _drop_windows(n, [b - 0.5 for b in ANSWERS_2] + CHOPS_2, LINES, 0, word_len)[:, 0] > 0
    doubled &= np.abs(ghost).max(1) > 0.002
    ghost = ghost * db(rms_db(dirty[doubled]) - 10 - rms_db(ghost[doubled]))

    pumped = pump(n, track.kicks, 5)
    dry = voice * (1 - mask) * 1.05 + (dirty * 1.05 + ghost * 1.05) * pumped
    tails = filt(filt(echo_drop, "highpass", 350, 2), "lowpass", 3800, 2)
    echo = echo_clean * 0.55 * duck(n, track.kicks, 4) + tails * 0.55 * pumped
    return voice, dry, echo


def first_word(raw_vocal, kicks, dice):
    """Her pickup into bar 12, which falls inside the intro, with its own long reverb."""
    voice = her_voice(raw_vocal)
    plate = reverb(raw_vocal * 0.3 * db(rms_db(voice) - rms_db(raw_vocal)), 4.0, 0.04, [250, 3800], dice.plate)
    return voice * 1.05 + plate * 0.55 * duck(len(voice), kicks, 4)


# ------------------------------------------------------------------------------------ the buses
def _perc_bus(x, dice):
    """Blunt the spikes, glue, add a small room and width, and soften 3 kHz."""
    drop = span(x, DROP1, BREAK)
    peaks = np.abs(drop[:len(drop) // 512 * 512]).max(1).reshape(-1, 512).max(1)
    top = 20 * np.log10(np.percentile(peaks, 90) + 1e-9)
    y = level_to(compress(x, top - 7.0, 3.0, 0.002, 0.06), x, 0.0)
    y = level_to(compress(y, top - 5.0, 2.0, 0.008, 0.09), y, 0.0)
    room = reverb(y, 0.4, 0.008, [250, 3200], dice.texture)
    y = y + level_to(room, y, -18.0)
    y = widen(y, 2000, 0.007, 0.25)
    y = y + 0.55 * filt(y, "highpass", 4500) + 0.3 * filt(y, "bandpass", [700, 2000])
    return peaking(y, 3000, -2.5, 1.0)


def _drum_cutoff(n):
    """Low-pass on the drums over the song: closed under her lines, open in the drops."""
    return automation(n, [
        (0, 17000), (VOICE, 17000), (VOICE + 8, 900), (DROP1 - 4, 900), (DROP1 - 0.25, 12000),
        (DROP1, 17000), (BREAK, 17000), (BREAK + 4, 600), (BREAK + 8, 800), (DROP2 - 4, 1200),
        (DROP2 - 0.25, 12000), (DROP2, 17000), (TAIL - 0.01, 17000), (TAIL, 16000), (END, 400),
        (END + 4, 400)], log=True)


def _build_highpass(n):
    """30 Hz everywhere, climbing to 240 Hz over the four bars before a drop, then straight back."""
    cut = np.full(n, 30.0)
    for drop in (DROP1, DROP2):
        i, j = int((drop - 4) * BAR * SR), int(drop * BAR * SR)
        ramp = np.geomspace(30, 240, j - i - int(BEAT * SR))
        cut[i:i + len(ramp)] = ramp
        cut[i + len(ramp):j] = 240
    return cut


def fader_and_gate(n):
    """The section-by-section level ride, the silent beat before each drop, and the final fade."""
    gate = np.ones(n)
    for drop in (DROP1, DROP2):
        i, j = int((drop * BAR - BEAT) * SR), int(drop * BAR * SR)
        k, up = int(0.012 * SR), int(0.002 * SR)
        gate[i - k:i] = np.linspace(1, 0, k)
        gate[i:j - up] = 0
        gate[j - up:j] = np.linspace(0, 1, up)
    level = automation(n, [
        (0, -6.1), (2, -1.1), (7, -1.1), (8, -1.9), (VOICE, -1.9), (VOICE + 4, -2.3),
        (DROP1 - 4, -2.3), (DROP1 - 0.25, -1.2), (DROP1, 0), (BREAK, 0), (BREAK + 4, -3.0),
        (DROP2 - 4, -3.0), (DROP2 - 0.25, -1.5), (DROP2, 0.8), (TAIL, 0.8), (TAIL + 1, 0), (END + 4, 0)])
    ending = np.ones(n)
    out = int(3 * BAR * SR)
    ending[LENGTH - out:LENGTH] = np.cos(np.linspace(0, np.pi / 2, out)) ** 1.5
    return gate, 10 ** (level / 20), ending


def stems_from_buses(track, dice):
    """Returns ({name: stereo stem}, gate, fader), all cut to the length of the song."""
    bus, n, kicks = track.bus, track.n, track.kicks
    voice, dry, echo = _voice_buses(track)

    dice.texture.standard_normal(2 * int(3.6 * 1.6 * SR))       # same reverb tails as the released mix
    mute = np.ones(n)                                           # the kick stops in each fill
    fade = int(0.004 * SR)
    for bar in FILLS:
        i, j = at(bar, 8) - fade, at(bar + 1)
        mute[i:i + fade] = np.linspace(1, 0, fade)
        mute[i + fade:j - fade] = 0
        mute[j - fade:j] = np.linspace(0, 1, fade)
    perc = _perc_bus(bus["perc"], dice)
    cutoff = _drum_cutoff(n)
    highpass = _build_highpass(n)

    kit_mix = bus["kick"] * mute[:, None] * 0.42 + perc * 3.1 + bus["extra"] * 3.1
    drums = sweep_highpass(sweep_lowpass(peaking(kit_mix, 150, -2.5, 1.2), cutoff), highpass)

    sub = filt(filt(bus["sub"], "highpass", 30, 4), "lowpass", 350, 4).mean(1)[:, None].repeat(2, 1)
    mid = bus["bass"].mean(1)[:, None].repeat(2, 1)
    bass = sweep_highpass(sub * duck(n, kicks, 10) * 0.44 + mid * duck(n, kicks, 9) * MID_BASS_GAIN, highpass)

    bed = filt(filt(bus["bed"], "highpass", 200), "lowpass", 1800) * duck(n, kicks, 8)
    trim = automation(n, [(0, 0), (DROP1 - 0.01, 0), (DROP1, -3.5), (BREAK, -3.5), (BREAK + 0.5, 0),
                          (DROP2 - 0.01, 0), (DROP2, -3.5), (TAIL, -3.5), (END + 4, -3.5)])
    away = automation(n, [(0, 1), (TAIL, 1), (TAIL + 2, 0), (END + 4, 0)])
    pad = bus["pad"] * duck(n, kicks, 9) * (PAD_GAIN * 10 ** (trim / 20) * away)[:, None]

    gap = filt(bus["gap"], "highpass", 150, 2)                  # the syllable in the silent beat
    sung = np.abs(gap).max(1) > 0.005
    gap = gap * db(rms_db(voice[np.abs(voice).max(1) > 0.005]) - rms_db(gap[sung]))

    gate, fader, ending = fader_and_gate(n)

    def finish(x, gated=True, extra=0.0):
        y = (x * gate[:, None] if gated else x) + extra
        y = filt(y, "highpass", 28, 4)
        y = y - 0.2 * filt(y, "highpass", 9000)
        y = filt(y, "lowpass", 17000, 4)
        return (y * (fader * ending)[:, None])[:LENGTH]

    stems = {"drums": finish(drums), "bass": finish(bass), "synth": finish(pad + bed * 1.2),
             "fx": finish(bus["riser"] * RISER_GAIN + bus["fx"] * 0.7),
             "voice": finish(dry, extra=gap), "echo": finish(echo)}
    return stems, gate[:LENGTH], fader[:LENGTH]


# ------------------------------------------------------------------------------- intro and handover
def _at_dbfs(x, target, a, z):
    """Scale x so that its stretch a:z ends up at `target` dBFS RMS after mastering."""
    pad = np.zeros((SR, 2))
    part = tone_match(np.r_[pad, x[a:z], pad])
    have = 20 * np.log10(rms(part * INTRO_MASTER_GAIN)) + 10 * np.log10((z - a + 2 * SR) / (z - a))
    return x * db(target - have)


def _atmosphere(song, dice):
    """Under the intro: a low string bed, an ocean-drum wash and one distant "Fayek"."""
    bed = song.string_bed(13, 1500, dice.texture)[:INTRO]
    bed = filt(bed, "lowpass", 700, 4)
    mid, side = (bed[:, 0] + bed[:, 1]) / 2, (bed[:, 0] - bed[:, 1]) / 2
    bed = np.stack([mid + 1.4 * side, mid - 1.4 * side], 1)
    bed = _at_dbfs(bed, -23.0, at(2), at(10))

    sea, rate = sf.read(f"{SAMPLES}/OceanDrum_Sus_1_Mid.wav", always_2d=True)
    sea = filt(sea[int(8 * rate):int(8 * rate) + INTRO].copy(), "highpass", 500, 3)
    sea = _at_dbfs(sea, -27.0, at(2), at(10))

    dry = np.zeros((INTRO, 2))
    start = at(2)
    word = song.piece(1.3, 1.8, 0.06, 0.2)
    word = fades(filt(filt(word, "highpass", 400, 3), "lowpass", 1800, 3), 0.1, 0.3)
    dry[start:start + len(word)] = word
    wet = reverb(dry, 4.0, 0.08, [400, 1800], dice.texture)
    echo = pingpong(dry, BEAT, feedback=0.55, taps=7)
    ghost = 0.15 * dry + wet * (rms(dry) / rms(wet)) + echo * 0.45
    ghost = filt(filt(ghost, "highpass", 400, 3), "lowpass", 1800, 3)
    ghost = _at_dbfs(ghost, -22.0, start, start + int(2.5 * SR))

    away = automation(INTRO, [(0, 1), (10.5, 1), (12, 0)])[:, None]
    return bed * away, sea * away, ghost


def intro_window(stems, song, pickup, dice):
    """Set the intro's level under the first drop, add its atmosphere and fade it in."""
    level = 10 ** (automation(LENGTH, [(0, -6.1), (2, -1.1), (7, -1.1), (8, -1.9), (200, -1.9)]) / 20)
    base = sum(stems[k][:INTRO] for k in stems) / level[:INTRO, None]
    bed, wash, ghost = _atmosphere(song, dice)
    air = bed + wash + ghost
    meter = pyln.Meter(SR)
    low, high = 0.05, 4.0
    for _ in range(30):                                          # find the gain by halving
        gain = np.sqrt(low * high)
        now = meter.integrated_loudness((base * gain + air)[at(8):int(11.4 * BAR * SR)])
        low, high = (gain, high) if now < INTRO_BELOW_DROP_LUFS else (low, gain)

    join = int(0.02 * SR)
    factor = gain / level[:INTRO]
    factor[-join:] = np.linspace(factor[-join], 1.0, join)
    for k in stems:
        stems[k][:INTRO] *= factor[:, None]
    stems["synth"][:INTRO] += bed + wash
    stems["voice"][:INTRO] += ghost
    start = int((VOICE * BAR - BEAT) * SR)
    stems["voice"][start:INTRO] += pickup[start:INTRO] * db(-1.9)
    rise = (np.sin(np.linspace(0, np.pi / 2, at(2))) ** 2)[:, None]
    for k in stems:
        stems[k][:len(rise)] *= rise


def handover(stems, song, parts, dice):
    """0:39-0:50: a soft string bed, shaker and arpeggio so the song does not stall."""
    shaker_part, arp_part, kicks = parts
    n = LENGTH
    a, z = int(40 * SR), int(48 * SR)
    t = np.arange(n) / SR

    def shape(points):
        return np.interp(t, *zip(*points))[:, None]

    bed = np.zeros((n, 2))
    cloud = filt(song.string_bed(6, 1500, dice.texture), "lowpass", 900, 4)
    start = int(38.5 * SR)
    bed[start:start + len(cloud)] = cloud
    bed *= shape([(0, 0), (38.8, 0), (40.8, 1), (47, 1), (49.5, 0), (n / SR, 0)])
    bed *= duck(n, kicks, 6)

    shaker, arp = np.zeros((n, 2)), np.zeros((n, 2))
    length = min(n, len(shaker_part))
    shaker[:length], arp[:length] = shaker_part[:length], arp_part[:length]
    cutoff = automation(n, [(0, 350), (20, 450), (24, 1400), (200, 1400)], log=True)
    arp = sweep_lowpass(arp, cutoff) * pump(n, kicks, 5)
    shaker = filt(shaker, "lowpass", 6500, 2) * shape(
        [(0, 0), (39.5, 0), (42.5, 1), (46, 1), (48.8, 0), (n / SR, 0)])

    def level(x, gain_db):
        return x * BRIDGE_RMS * db(gain_db) / rms(x[a:z])

    stems["synth"] += level(bed, -9.0) + level(arp, -11.0)
    stems["drums"] += level(shaker, -17.0)


# ------------------------------------------------------------------------------------ the drops
def _riff(size, kicks):
    """The drop bass: a clean mono sub and a woody pluck, playing the two-bar riff."""
    sub, pluck = np.zeros((size, 2)), np.zeros((size, 2))
    plucks = {note: synths.pluck_bass(note) for bar in BASS_RIFF for _, note in bar}
    for start, stop in DROPS:
        for bar in range(start, stop):
            notes = BASS_RIFF[(bar - start) % 2]
            for i, (step, note) in enumerate(notes):
                length = (notes[i + 1][0] if i + 1 < len(notes) else 16) - step
                accent = (1.0, 0.85, 0.95, 0.85, 0.9)[i]
                _stamp(sub, synths.thump(note, min(length, 3) * 0.92), at(bar, step), accent * 0.707)
                _stamp(pluck, plucks[note], at(bar, step), accent * 0.707)
    sub *= duck(size, kicks, 10)
    pluck *= duck(size, kicks, 7)
    return filt(sub, "highpass", 30, 4), filt(pluck, "highpass", 110, 2)


def _hook(size, voice):
    """The lead for both drops, with an eighth-note delay; 4 dB down whenever she sings."""
    y = np.zeros((size, 2))
    one = {n: synths.lead(n) for bar in HOOK for _, n in bar}
    two = {n: (synths.lead(n, 400), synths.lead(n + 12, 400)) for bar in HOOK for _, n in bar}
    for start, stop in DROPS:
        for bar in range(start, stop):
            for i, (step, note) in enumerate(HOOK[(bar - start) % 2]):
                accent = (1.0, 0.95, 0.8, 0.9, 0.85, 0.75)[i]
                position, pan = at(bar, step), (-0.12, 0.12)[i % 2]
                if start == DROP1:
                    _stamp(y, one[note], position, accent, pan)
                else:                                            # brighter, with an octave on top
                    _stamp(y, two[note][0], position, accent, pan)
                    _stamp(y, two[note][1], position, accent * 0.4, -3 * pan)
    y = y + pingpong(y, BEAT / 2, feedback=0.35, taps=3) * 0.25
    y = filt(y, "highpass", 220, 2)

    hop = int(0.01 * SR)
    level = np.array([rms(voice[i:i + hop]) for i in range(0, size, hop)])
    sings = level > np.percentile(level[level > 1e-4], 40) * 0.5
    sings = np.convolve(sings.astype(float), np.ones(30), "same") > 0            # bridge syllables
    env = np.interp(np.arange(size), np.arange(len(sings)) * hop, sings.astype(float))
    env = np.convolve(env, np.ones(int(0.06 * SR)) / int(0.06 * SR), "same")
    return y * 10 ** (-4 * env / 20)[:, None]


def drops(stems, track, gate, fader):
    """Clear the strings out of the drops, then put in the riff and the hook."""
    size = len(stems["drums"])
    ride = (gate * fader)[:, None]

    for freq in (1046.5, 1174.7, 1568.0):                        # notches against ringing
        stems["synth"] = peaking(stems["synth"], freq, -4.0, 3.0)
    keep = np.ones(size)                                         # strings fade out before each drop
    beat = int(BEAT * SR)
    for i, j in ((at(DROP1), at(BREAK)), (at(DROP2), size)):
        a, b = i - int(BAR * SR), i - beat
        keep[a:b] = np.cos(np.linspace(0, np.pi / 2, b - a)) ** 2
        keep[b:j] = 0
        if j < size:
            k = int(0.02 * SR)
            keep[j:j + k] = np.linspace(0, 1, k)
    stems["synth"] *= keep[:, None]

    sub, pluck = _riff(size, track.kicks)
    lows = butter(4, 120, "lowpass", fs=SR, output="sos")
    sub *= RIFF_LOW_RMS / rms(sosfilt(lows, sub[DROP1_SPAN], axis=0))
    pluck *= rms(sub[DROP1_SPAN]) * db(-4) / rms(pluck[DROP1_SPAN])
    windows = drop_spans(size)
    stems["bass"] = stems["bass"] * (1 - windows) + (sub + pluck) * windows * ride

    lead = _hook(size, stems["voice"])                           # a little above the drums
    leading = np.r_[tuple(np.arange(at(DROP1 + i), at(DROP1 + i + 2)) for i in range(0, 24, 4))]
    want = rms(band(stems["drums"][DROP1_SPAN], 250, 2000)) * db(1.0)
    lead *= want / rms(band(lead[DROP1_SPAN], 250, 2000)[leading - at(DROP1)])
    stems["hook"] = lead * windows * ride

    hers, under = band(stems["voice"], 250, 2000), band(stems["hook"], 250, 2000)
    singing = (np.abs(stems["voice"]).max(1) > 0.01) & (windows[:, 0] > 0.5)
    lift = float(np.clip(20 * np.log10(rms(under[singing]) / rms(hers[singing])) + 2.0, 0.0, 6.0))
    up = 1 + (db(lift) - 1) * windows                            # her answer sits on top
    stems["voice"] = stems["voice"] * up
    stems["echo"] = stems["echo"] * up


# ------------------------------------------------------------------------------- growing the drops
def _toms_hats_and_fills(stems, kicks, kit, ride):
    """Toms and bongo from bar 1, a hat loop from bar 9, rim and open hat from bar 17,
    and a triplet fill just before she answers."""
    size = len(stems["drums"])
    ref = rms(stems["drums"][DROP1_SPAN])
    toms, hats, fill, rim = (np.zeros((size, 2)) for _ in range(4))
    closed, opened = closed_hat(), open_hat(1)
    pattern_a = ((2, "lo", 1.0, -0.35), (7, "mid", 0.8, 0.3), (10, "cg", 0.7, 0.45), (15, "mid", 0.6, -0.2))
    pattern_b = ((2, "cg", 0.7, 0.45), (7, "lo", 0.9, -0.35), (9, "mid", 0.7, 0.25), (10, "cg", 0.55, -0.45),
                 (15, "cg", 0.8, 0.45))
    turn = 0
    for start, stop in DROPS:
        for bar in range(start, stop):
            i = bar - start
            for step, drum, gain, pan in (pattern_b if i % 2 else pattern_a):
                turn += 1
                _stamp(toms, getattr(kit, drum)[turn % 2], at(bar, step) + int(0.004 * SR), gain, pan)
            if i >= 8:
                for step in range(16):
                    _stamp(hats, closed, at(bar, step), (0.25, 0.45, 0.95, 0.45)[step % 4],
                           0.6 if step % 2 else -0.6)
            if i >= 16:
                for step in (4, 12):
                    _stamp(rim, kit.rim[step // 8], at(bar, step), 1.0, 0.1)
                if start == DROP1:                               # drop 2 has open hats already
                    for step in (2, 6, 10, 14):
                        _stamp(hats, opened, at(bar, step), 0.7, -0.45)
            if i % 4 == 1:                                       # three against four, beats 3 and 4
                for k in range(6):
                    drum = ("mid", "mid", "lo", "mid", "lo", "lo")[k]
                    seconds = bar * 4 * BEAT + 2 * BEAT + k * BEAT / 3
                    _stamp(fill, getattr(kit, drum)[k % 2], int(seconds * SR), 0.55 + 0.09 * k,
                           (-0.3, 0.3)[k % 2])

    def rounded(x):                                              # take the needle off each hit
        top = np.percentile(np.abs(x)[np.abs(x) > 1e-4], 99.0)
        return top * np.tanh(x / top)

    def at_level(x, where, target):
        return x * target / rms(x[where])

    ducked = duck(size, kicks, 6)
    toms = filt(toms, "highpass", 110, 4) * ducked
    hats = filt(hats, "highpass", 300) * ducked
    fill = filt(fill, "highpass", 110, 4) * ducked
    rim = filt(rim, "highpass", 250) * ducked
    toms, fill, rim = rounded(toms), rounded(fill), rounded(rim)

    fills = np.r_[tuple(np.arange(at(DROP1 + i, 8), at(DROP1 + i + 1)) for i in range(1, 24, 4))]
    toms = at_level(toms, DROP1_SPAN, ref * db(-10))
    hats = at_level(hats, slice(at(DROP1 + 8), at(BREAK)), ref * db(-16))
    fill = at_level(fill, fills, ref * db(-9))
    rim = at_level(rim, slice(at(DROP1 + 16), at(BREAK)), ref * db(-17))
    stems["drums"] = stems["drums"] + (toms + hats + fill + rim) * drop_spans(size) * ride
    return ref


def _bass_layers(stems, kicks, ride, dice):
    """A driven layer under each riff note and a narrow-banded wide one above it."""
    size = len(stems["bass"])
    under, over = np.zeros((size, 2)), np.zeros((size, 2))
    made = {}
    for start, stop in DROPS:
        for bar in range(start, stop):
            notes = BASS_RIFF[(bar - start) % 2]
            for i, (step, note) in enumerate(notes):
                length = min((notes[i + 1][0] if i + 1 < len(notes) else 16) - step, 3)
                if (note, length) not in made:
                    made[note, length] = (synths.driven_sub(note + 24, length, dice.layers),
                                          synths.bass_top(note + 12, length))
                low, high = made[note, length]
                _stamp(under, low, at(bar, step), 0.707)
                _add(over, high, at(bar, step))
    under = filt(under, "lowpass", 600, 2) * duck(size, kicks, 10)
    over = filt(filt(over, "highpass", 180, 2), "lowpass", 1100, 4) * duck(size, kicks, 7)
    old = stems["bass"]
    under *= rms(old[DROP1_SPAN]) * db(-9) / rms(under[DROP1_SPAN])
    over *= rms(old[DROP1_SPAN]) * db(-15) / rms(over[DROP1_SPAN])
    windows = drop_spans(size)
    new = old + (under + over) * windows * ride
    lows = butter(4, 120, "lowpass", fs=SR, output="sos")        # the low end weighs what it weighed
    change = rms(sosfilt(lows, old[DROP1_SPAN], axis=0)) / rms(sosfilt(lows, new[DROP1_SPAN], axis=0))
    stems["bass"] = old * (1 - windows) + new * change * windows


def _counter_stab(stems, kicks, dice):
    """From bar 9 of each drop, a sharp stab in the two bars where the hook leads."""
    size = len(stems["drums"])
    stab, made = np.zeros((size, 2)), {}
    for start, stop in DROPS:
        for bar in range(start + 8, stop):
            i = (bar - start) % 4
            if i > 1:                                            # her bars stay clear
                continue
            for step, note in (((2, 63), (10, 67)), ((2, 60), (10, 63)))[i]:
                if note not in made:
                    made[note] = synths.stab(note, dice.layers)
                _add(stab, made[note], at(bar, step))
    stab = filt(stab, "highpass", 300) * duck(size, kicks, 6)
    return stab * rms(stems["hook"][DROP1_SPAN]) * db(-9) / rms(stab[slice(at(DROP1 + 8), at(DROP1 + 10))])


def _builds(size, ref):
    """Four bars before each drop an arpeggio opens up; in the last bar, off-beat saws rise."""
    build = np.zeros((size, 2))
    cell = ((0, 60), (3, 55), (6, 60), (8, 63), (11, 60), (14, 58))
    notes = {n: synths.arp_note(n) for _, n in cell}
    for drop, under in ((DROP1, 0.0), (DROP2, -4.0)):            # drop 2's build is under her verse
        start, stop = at(drop - 4), at(drop) - int(BEAT * SR)
        part = np.zeros((stop - start, 2))
        for bar in range(4):
            for step, note in cell:
                _add(part, notes[note], at(drop - 4 + bar, step) - start)
        part = synths.open_filter(part)
        part *= np.minimum(1, np.arange(len(part)) / (BAR * SR))[:, None]
        part[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))[:, None]
        part *= ref * db(-11 + under) / rms(part[-int(BAR * SR):])
        build[start:stop] += part
        pull = synths.stereo(synths.predrop_stab(60))
        pull *= ref * db(-12 + under) / rms(pull[:int(3 * BEAT * SR)])
        _add(build, pull, at(drop - 1))
    return build


def layers(stems, track, kit, gate, fader, dice):
    """Everything that makes each drop grow, and the build into it."""
    size = len(stems["drums"])
    ride = (gate * fader)[:, None]
    ref = _toms_hats_and_fills(stems, track.kicks, kit, ride)
    _bass_layers(stems, track.kicks, ride, dice)
    stab = _counter_stab(stems, track.kicks, dice)
    build = _builds(size, ref)
    sweep = np.zeros((size, 2))                                  # noise falling on beat 1
    down = synths.down_sweep(dice.layers)
    down *= ref * db(-18) / rms(down[:int(BAR * SR)])
    for drop, _ in DROPS:
        _add(sweep, down, at(drop))
    stems["parts"] = (stab * drop_spans(size) + build) * ride
    stems["fx"] = stems["fx"] + sweep * ride


# ------------------------------------------------------------------------------------ polish
def _de_ess(x, low=5500, high=7800, deepest=-3.0):
    """Turn the 6.5 kHz region down by up to 3 dB, only while it sticks out."""
    sib = sosfiltfilt(butter(2, [low, high], "bandpass", fs=SR, output="sos"), x, axis=0)
    env = np.sqrt(np.maximum(uniform_filter1d(np.mean(sib ** 2, axis=1), int(0.006 * SR)), 0) + 1e-20)
    threshold = np.percentile(env[env > env.max() * 0.03], 70)
    cut = np.clip(20 * np.log10(env / threshold), 0, -deepest)
    cut = uniform_filter1d(maximum_filter1d(cut, int(0.004 * SR)), int(0.012 * SR))
    return x - sib * (1 - 10 ** (-cut / 20))[:, None]


def _smooth_voice(x):
    y = _de_ess(peaking(x, 3200, -3.0, 2.0))
    return sosfilt(butter(2, 13000, "lowpass", fs=SR, output="sos"), y, axis=0)


def polish(stems, gate):
    """Clear the low mids, tame harshness and put her in one dark reverb."""
    drums = stems["drums"]                                       # round off rare drum spikes
    knee = np.percentile(np.abs(drums[at(DROP1):at(TAIL)]).max(1), 99.9)
    over = np.abs(drums) > knee
    stems["drums"] = np.where(over, np.sign(drums) * (knee + 0.3 * knee * np.tanh((np.abs(drums) - knee) / (0.3 * knee))),
                              drums)
    stems["drums"] = peaking(stems["drums"], 260, -2.5, 1.4)
    for name in ("synth", "hook", "parts"):
        stems[name] = peaking(stems[name], 300, -3.0, 1.4)

    dry = _smooth_voice(stems["voice"])
    echo = _smooth_voice(stems["echo"])
    plate = Pedalboard([Reverb(room_size=0.78, damping=0.55, wet_level=1.0, dry_level=0.0, width=1.0)])
    delayed = np.r_[np.zeros((int(0.03 * SR), 2)), dry][:len(dry)]
    wet = plate(delayed.T.astype(np.float32), SR).T.astype(float)
    wet = sosfilt(butter(2, 300, "highpass", fs=SR, output="sos"), wet, axis=0)
    wet = sosfilt(butter(4, 3200, "lowpass", fs=SR, output="sos"), wet, axis=0)
    sung = np.abs(dry).max(1) > 0.003
    wet *= rms(dry[sung]) * db(-11) / rms(wet[sung])
    ending = np.ones(len(dry))
    out = int(3 * BAR * SR)
    ending[-out:] = np.cos(np.linspace(0, np.pi / 2, out)) ** 1.5
    wet *= (gate * ending)[:, None]                              # the silent beat stays silent
    stems["voice"], stems["echo"] = dry, echo + wet


def mix(song, track, kit, handover_parts_, dice):
    """Buses to one stereo premix, ready for mastering."""
    pickup = first_word(track.bus["vocal"].copy(), track.kicks, dice)
    stems, gate, fader = stems_from_buses(track, dice)
    intro_window(stems, song, pickup, dice)
    handover(stems, song, handover_parts_, dice)
    drops(stems, track, gate, fader)
    layers(stems, track, kit, gate, fader, dice)
    polish(stems, gate)
    premix = sum(stems.values())
    ride = fader[:, None]
    return np.tanh(premix / ride * 1.05) / 1.05 * ride           # soft clip on the sum
