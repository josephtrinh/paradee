"""Shared command-line arguments and MP3 output for the checkout scripts."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
from time import perf_counter


SAMPLE_RATE = 24000
MP3_BITRATES = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
_ABBREVIATION = re.compile(r"(?:\b(?:[A-Z]|Mr|Mrs|Ms|Dr|Prof|St|v)|(?:\b[A-Za-z]\.)+[A-Za-z])\.$")


def make_parser(model, voices, default_voice, default_output, default_quality):
    parser = argparse.ArgumentParser(
        description=f"Read text with {model} and save a mono MP3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("text", nargs="?", help="text to speak; otherwise read stdin")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", dest="inline_text", help="text to speak")
    source.add_argument("--file", type=Path, help="UTF-8 text file to read")
    parser.add_argument("--voice", choices=voices, default=default_voice, help="voice to speak with")
    parser.add_argument("-o", "--output", type=Path, default=default_output, help="output MP3 filename")
    parser.add_argument("--quality", type=int, choices=MP3_BITRATES, default=default_quality,
                        help="MP3 bitrate in kbps")
    return parser


def read_text(parser, args, voices):
    if args.text is not None and (args.inline_text is not None or args.file is not None):
        parser.error("provide only one text source: positional text, --text, or --file")
    if args.voice not in voices:
        parser.error(f"invalid DEFAULT_VOICE; choose from {', '.join(voices)}")
    if args.quality not in MP3_BITRATES:
        parser.error(f"invalid DEFAULT_QUALITY; choose from {MP3_BITRATES}")

    try:
        if args.file is not None:
            text = args.file.read_text(encoding="utf-8")
        elif args.inline_text is not None:
            text = args.inline_text
        elif args.text is not None:
            text = args.text
        elif not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            parser.error("provide text, --file, or pipe text through stdin")
    except (OSError, UnicodeError) as exc:
        parser.exit(1, f"error: could not read text: {exc}\n")
    if not text.strip():
        parser.error("text must not be empty or whitespace-only")
    return text


def speech_chunks(text, limit=250):
    """Keep sentences together when they fit, with a fallback for long sentences."""
    for line in text.splitlines():
        start = 0
        for boundary in re.finditer(r"(?<=[.!?…])\s+", line):
            end = boundary.start()
            if _ABBREVIATION.search(line[start:end]):
                continue
            yield from _bounded_text(line[start:end], limit)
            start = boundary.end()
        yield from _bounded_text(line[start:], limit)


def _bounded_text(text, limit):
    text = text.strip()
    while len(text) > limit:
        cut = max((match.start() for match in re.finditer(r"\s+", text[:limit + 1])), default=limit)
        yield text[:cut].rstrip()
        text = text[cut:].lstrip()
    if text:
        yield text


def cantonese_chunks(text, limit):
    """Keep Cantonese sentences intact when they fit, and split long ones at clauses."""
    for sentence in re.split(r"(?<=[。！？])|\n+", text):
        sentence = sentence.strip()
        while len(sentence) > limit:
            breaks = list(re.finditer(r"[，、；：]|\s+", sentence[:limit]))
            cut = breaks[-1].end() if breaks else limit
            yield sentence[:cut].rstrip()
            sentence = sentence[cut:].lstrip()
        if sentence:
            yield sentence


def write_mp3(parser, args, text, synthesize, install_hint):
    print(f"Started at: {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
    started = perf_counter()

    try:
        import lameenc
        import numpy as np

        audio = synthesize(text, args)
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("the supplied text produced no valid mono speech")
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        encoder = lameenc.Encoder()
        encoder.set_in_sample_rate(SAMPLE_RATE)
        encoder.set_out_sample_rate(SAMPLE_RATE)
        encoder.set_channels(1)
        encoder.set_bit_rate(args.quality)
        encoder.set_quality(2)
        mp3 = encoder.encode(pcm.tobytes()) + encoder.flush()
    except ImportError as exc:
        parser.exit(1, f"error: missing dependency ({exc}). Install with: {install_hint}\n")
    except Exception as exc:
        parser.exit(1, f"error: speech generation or MP3 encoding failed: {exc}\n")

    try:
        args.output.write_bytes(mp3)
    except OSError as exc:
        parser.exit(1, f"error: could not save MP3: {exc}\n")
    elapsed = perf_counter() - started
    print(f"wrote {args.output} ({len(audio) / SAMPLE_RATE:.1f} s, {args.voice}, {args.quality} kbps)")
    print(f"Ended at: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"Generation time: {elapsed:.2f} seconds")
    return 0
