#!/usr/bin/env python3
"""Read text with Paradee and save an MP3. CLI options override the settings below."""

import sys

from _mp3_cli import make_parser, read_text, write_mp3


# Editable settings (MP3 quality is the bitrate in kbps).
DEFAULT_VOICE = "af_heart"
DEFAULT_OUTPUT = "paradee.mp3"
DEFAULT_QUALITY = 128

VOICES = ("af_heart", "bf_isabella", "am_puck", "bm_fable")


def synthesize(text, args):
    from paradee import Paradee

    return Paradee()(text, voice=args.voice)


def main(argv=None):
    parser = make_parser("Paradee", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    return write_mp3(parser, args, text, synthesize, "pip install -e '.[mp3]'")


if __name__ == "__main__":
    sys.exit(main())
