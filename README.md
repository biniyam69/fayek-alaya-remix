# Fayek Alaya, Afro Tech remix

The code that renders the remix: 120 BPM, C minor, 3 minutes 20 seconds. It is a Python program, not a DAW project. Every hit, note, filter and level is written out in code and can be changed there.

**Not included:** the original song, its stems, and the reference track used for the tone curve. The song belongs to its rights holders. Not monetizing a remix does not remove their copyright, so ask them before you publish it.

## Run it

You need Python 3.10 or later, plus the `ffmpeg` and `rubberband` (3.0 or later) command line tools.

```bash
pip install -r requirements.txt
python3 render.py --song input/original.mp3 \
                  --vocals input/vocals.mp3 \
                  --instrumental input/music.mp3 \
                  --out out/
```

The two stems (voice alone, music alone) can come from any source separation tool. A render takes several minutes and writes a 24-bit WAV and a 320 kbps MP3. It ends with a check of loudness, peak level and low end.

The beat positions and clip times in `remix/song.py` were set for one particular copy of the song. A different release or a different split may need them adjusted.

## Arrangement

| Time | Part | What happens |
|------|------|--------------|
| 0:00 | Intro | Shaker, hand drums, sub pulse, then the kick opens up |
| 0:24 | Voice | Her first line over the groove |
| 0:56 | Drop 1 | Bass riff and hook, and she answers on every third and fourth bar |
| 1:44 | Breakdown | Her verse over the string bed |
| 2:16 | Drop 2 | Brighter hook with an octave on top, open hats and bells |
| 3:04 | Outro | Kick, shaker and bass for mixing out |

Each drop grows every 8 bars, and an arpeggio opens up over the 4 bars before it.

## Where things are

| File | What is in it |
|------|---------------|
| `render.py` | The four steps: sources, arrangement, mix, master |
| `remix/song.py` | Tempo, section bars, bass and hook patterns, fixed levels |
| `remix/sources.py` | Beat finding, time stretching and tuning the voice, string beds |
| `remix/drums.py` | The drum kit |
| `remix/synths.py` | Basses, hook, stabs, arpeggio, sweeps |
| `remix/arrangement.py` | What plays in which bar |
| `remix/mixing.py` | Voice chain, drum processing, sidechaining, the drop layers, polish |
| `remix/mastering.py` | Mid/side EQ, glue compression, tone curve, limiter, level check |
| `data/tone_curve.npz` | The EQ curve matched to a club reference (a filter, no audio) |
| `samples/` | CC0 percussion from the Versilian Community Sample Library |

## Common changes

- **Notes:** edit `BASS_RIFF` or `HOOK` in `remix/song.py`. Each entry is a 16th step and a MIDI note.
- **When she answers:** edit `ANSWERS_1`, `CHOPS_1` and their drop 2 versions.
- **Levels:** the `db(...)` values in `remix/mixing.py` set each added layer against the drums.

The levels listed under "fixed levels" in `song.py` were measured on the finished mix. They keep the balance steady when one part changes, so re-check them by ear after large changes.

## Reproducibility

Random details (hit timing, string grains, reverb tails) come from seeded generators, so the same inputs give the same render.

## Samples

The files in `samples/` are CC0. Their licence is in `samples/LICENSE.txt`.

## Credits

Co-authored by Claude.
