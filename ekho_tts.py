#!/usr/bin/env python3
"""Read Cantonese text with Ekho and save an MP3."""

from math import gcd
import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from _mp3_cli import SAMPLE_RATE, make_parser, read_text, write_mp3


LOCAL_EKHO = Path(__file__).resolve().parent / ".tts-models/ekho"
DEFAULT_VOICE = "Cantonese"
VOICES = (DEFAULT_VOICE,)
DEFAULT_OUTPUT = "ekho-tts.mp3"
DEFAULT_QUALITY = 128


def synthesize(text, args):
    import numpy as np
    from scipy.signal import resample_poly

    env = os.environ.copy()
    if args.ekho_bin == LOCAL_EKHO / "bin/ekho" and (LOCAL_EKHO / "share/espeak-ng-data").is_dir():
        env.setdefault("ESPEAK_DATA_PATH", str(LOCAL_EKHO / "share"))
    with TemporaryDirectory(prefix="ekho-tts-") as directory:
        source = Path(directory) / "source.txt"
        output = Path(directory) / "speech.wav"
        source.write_text(text, encoding="utf-8")
        result = subprocess.run(
            [str(args.ekho_bin), "-v", args.voice, "-t", "wav", "-o", str(output), "-f", str(source)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
        )
        if result.returncode or not output.is_file():
            detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
            raise RuntimeError(f"Ekho failed to write speech ({detail}). Check the Cantonese voice data.")
        with wave.open(str(output), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
                raise ValueError("Ekho did not return mono 16-bit PCM.")
            sample_rate = wav.getframerate()
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if not samples.any():
            raise ValueError("Ekho returned silent audio. Check the Cantonese voice data.")
        audio = samples.astype(np.float32) / 32768
        if sample_rate != SAMPLE_RATE:
            factor = gcd(SAMPLE_RATE, sample_rate)
            audio = resample_poly(audio, SAMPLE_RATE // factor, sample_rate // factor)
        return audio


def main(argv=None):
    parser = make_parser("Ekho", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    parser.add_argument("--ekho-bin", type=Path, help="path to the native Ekho executable")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if args.ekho_bin is None:
        local_binary = LOCAL_EKHO / "bin/ekho"
        binary = str(local_binary) if local_binary.is_file() else which("ekho")
        if binary is None:
            parser.error("Ekho executable is missing. See README.md for setup or use --ekho-bin.")
        args.ekho_bin = Path(binary)
    args.ekho_bin = args.ekho_bin.resolve()
    if not args.ekho_bin.is_file() or not os.access(args.ekho_bin, os.X_OK):
        parser.error("--ekho-bin must point to an executable file")
    return write_mp3(parser, args, text, synthesize, "python -m pip install numpy scipy lameenc")


if __name__ == "__main__":
    sys.exit(main())
