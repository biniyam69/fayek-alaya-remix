#!/usr/bin/env python3
"""Render the remix.

    python3 render.py --song original.mp3 --vocals vocals.mp3 --instrumental music.mp3 --out out/

You supply the three audio files; none are in this repository.
"""
import argparse
import os
import tempfile

import soundfile as sf

from remix.arrangement import arrange
from remix.dsp import run
from remix.mastering import audit, limiter, master
from remix.mixing import mix
from remix.song import SR, Dice
from remix.sources import Song

NAME = "Fayek Alaya (Afro Tech Remix)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--song", required=True, help="the original recording")
    parser.add_argument("--vocals", required=True, help="its isolated voice stem")
    parser.add_argument("--instrumental", required=True, help="its instrumental stem")
    parser.add_argument("--out", default="out", help="folder for the WAV and MP3")
    parser.add_argument("--work", help="folder for temporary files (default: a temporary one)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with tempfile.TemporaryDirectory() as temporary:
        work = args.work or temporary
        dice = Dice()
        print("1/4  cutting and tuning the voice and strings")
        song = Song(args.song, args.vocals, args.instrumental, work)
        print("2/4  arranging")
        track, kit, handover_parts = arrange(song, dice)
        print("3/4  mixing")
        premix = mix(song, track, kit, handover_parts, dice)
        print("4/4  mastering")
        final = master(premix)

        wav = os.path.join(args.out, NAME + ".wav")
        sf.write(wav, final, SR, subtype="PCM_24")
        for_mp3 = os.path.join(work, "mp3_source.wav")        # a little more headroom for the encoder
        sf.write(for_mp3, limiter(final, 1.0, -2.4), SR, subtype="PCM_24")
        run("ffmpeg", "-y", "-i", for_mp3, "-b:a", "320k", "-id3v2_version", "3",
            "-metadata", "title=Fayek Alaya (Afro Tech Remix)", "-metadata", "artist=Fairuz",
            "-metadata", "TBPM=120", "-metadata", "TKEY=Cm", os.path.join(args.out, NAME + ".mp3"))
        audit(wav)


if __name__ == "__main__":
    main()
