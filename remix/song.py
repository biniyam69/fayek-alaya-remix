"""Tempo, layout, patterns and fixed levels: everything that describes the track itself."""
import numpy as np

SR = 44100
BPM = 120.0
STEP = 60.0 / BPM / 4                       # one 16th note, in seconds
BEAT, BAR = 4 * STEP, 16 * STEP             # 0.5 s and 2 s
SWING = 0.14                                # how late every second 16th lands, as a share of a 16th

# ---- layout, in bars ------------------------------------------------------------------
VOICE = 12          # 0:24  she comes in over the groove
DROP1 = 28          # 0:56
BREAK = 52          # 1:44  second breakdown, her verse
DROP2 = 68          # 2:16
TAIL = 92           # 3:04  eight bars of drums and bass for the next DJ
END = 100           # 3:20
HANDOVER = range(20, 24)                    # the bass steps back while her first line ends
LENGTH = int(END * BAR * SR)                # samples in the finished track

# ---- what happens inside the drops ------------------------------------------------------
FILLS = (DROP1 + 7, DROP1 + 15, DROP1 + 23)                  # kick stops for two beats, toms play
ANSWERS_1 = [DROP1 + i for i in (2, 6, 10, 14, 18)]          # her "Fayek Alaya" from beat 1
ANSWERS_2 = [DROP2 + i for i in (2, 6, 14, 22)]
CHOPS_1 = [DROP1 + i for i in (3, 7, 11, 15, 19)]            # and again from beat 3
CHOPS_2 = [DROP2 + i for i in (3, 7, 15, 23)]
LINES = (DROP2 + 10, DROP2 + 18)                             # her whole line, in drop 2

# (16th step, MIDI note); two bars each. Steps count from 0.
BASS_RIFF = [[(0, 36), (3, 36), (6, 39), (10, 36), (13, 31)],          # C  C  Eb C  G
             [(0, 36), (3, 36), (6, 43), (10, 39), (13, 37)]]          # C  C  G  Eb Db
HOOK = [[(0, 60), (3, 67), (6, 67), (8, 68), (11, 67), (14, 65)],      # C G  G  Ab G  F
        [(0, 67), (3, 65), (6, 63), (8, 65), (11, 63), (13, 61)]]      # G F  Eb F  Eb Db

# ---- her voice ----------------------------------------------------------------------------
VOICE_SHIFT = -0.09                         # semitones: brings her held notes onto the synths
STRING_SHIFT = -0.21                        # the same for the orchestra's chords
CLIPS = {"ref1": (46, 89), "verse": (111, 171)}              # first and last beat in the source song
CLIP_ENDS = {"ref1": (16.9, 17.5), "verse": (30.3, 30.8)}    # fade out before the orchestra returns

# ---- fixed levels --------------------------------------------------------------------------
# Measured once on the approved mix. They hold the balance between parts steady, so that
# changing one part does not silently move the others.
MID_BASS_GAIN = 0.2497948179953783          # the one-note bass's upper layer against its sub
PAD_GAIN = 0.10245689947999535              # string pad in the four bars before a drop
RISER_GAIN = 0.15184088838699097
RIFF_LOW_RMS = 0.05720935869220007          # weight of the drop bass below 120 Hz
BRIDGE_RMS = 0.11498192794687297            # level the handover parts (0:39-0:50) are set against
INTRO_MASTER_GAIN = 1.3386689960663252      # gain used to set the intro's atmosphere in dBFS
INTRO_BELOW_DROP_LUFS = -12.379658693811043 - 2.0            # the intro's target before mastering
# small level corrections per section on the finished mix: (first bar, last bar, dB)
SECTION_TRIMS = [(0, 4, -0.3), (4, 8, 0.0), (8, 12, 0.0), (12, 20, 0.0), (20, 24, -0.4),
                 (24, 28, -0.2), (28, 52, 0.0), (52, 68, 0.0), (68, 92, 0.0), (92, 100, 0.0)]


def at(bar, step=0.0):
    """Sample position of a 16th step; odd steps are swung."""
    swing = SWING * STEP if int(step) % 2 else 0.0
    return int(((bar * 16 + step) * STEP + swing) * SR)


class Dice:
    """Separate seeded random sources, so every render comes out the same."""

    def __init__(self):
        self.texture = np.random.default_rng(23)      # string grains and reverb tails
        self.hands = np.random.default_rng(88)        # timing and strength of drum hits
        self.intro = np.random.default_rng(12)        # the looser playing in the intro
        self.layers = np.random.default_rng(7)        # noise in the added synth layers
        self.plate = np.random.default_rng(10)        # reverb on her first word
        self.boom = np.random.default_rng(7)          # the hit on each drop
