#!/usr/bin/env python3
"""Read English text with M5-TTS and save an MP3."""

import os
from pathlib import Path
import sys

from _mp3_cli import SAMPLE_RATE, make_parser, read_text, speech_chunks, write_mp3


DEFAULT_VOICE = "demo-en"
DEFAULT_OUTPUT = "m5-tts.mp3"
DEFAULT_QUALITY = 128

VOICES = ("demo-en", "custom")
MODEL = "ASLP-lab/M5-TTS-50M-ONNX"
MODEL_REVISION = "6a009494173b36257c1dc8611625956de08b27f3"
MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"
DEMO_AUDIO = MODEL_DIR / "m5-demo-en.wav"
DEMO_TEXT = (
    "The city is in stark contrast to the rest of the country's cities, "
    "because it has more of an Arabic flair than of an African."
)


def synthesize(text, args):
    from huggingface_hub.constants import HF_HUB_OFFLINE
    import numpy as np

    upstream = MODEL_DIR / "M5-TTS"
    if not (upstream / "infer_onnx.py").is_file():
        raise FileNotFoundError("M5-TTS inference code is missing. See the M5-TTS setup in README.md.")
    if args.voice == "demo-en" and not DEMO_AUDIO.is_file():
        raise FileNotFoundError("M5-TTS demo reference is missing. See the M5-TTS setup in README.md.")
    sys.path.insert(0, str(upstream))
    os.environ.setdefault("M5_TN_CACHE", str(MODEL_DIR / "wetext"))
    from infer_onnx import M5Onnx

    prompt_wav, prompt_text = (
        (DEMO_AUDIO, DEMO_TEXT) if args.voice == "demo-en" else (args.prompt_wav, args.prompt_text)
    )
    model = M5Onnx(
        MODEL, revision=MODEL_REVISION, cache_dir=MODEL_DIR / "huggingface", device="cpu",
        local_files_only=HF_HUB_OFFLINE,
    )
    if model.sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected a {SAMPLE_RATE} Hz model")
    chunks = list(speech_chunks(text))
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        audio = model.infer(chunk, prompt_wav, prompt_text, lang="English")
        if model.stats["truncated"]:
            raise ValueError(f"M5-TTS chunk {index} reached the generation limit before completing")
        if not audio.size:
            raise ValueError(f"M5-TTS chunk {index} produced no audio")
        parts.append(audio)
        print(f"M5-TTS completed chunk {index}/{len(chunks)}.", flush=True)
    return np.concatenate(parts)


def main(argv=None):
    parser = make_parser("M5-TTS", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    parser.add_argument("--prompt-wav", type=Path, help="reference audio for --voice custom")
    parser.add_argument("--prompt-text", help="exact reference transcript for --voice custom")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if args.voice == "custom":
        if args.prompt_wav is None or not args.prompt_wav.is_file() or not (args.prompt_text or "").strip():
            parser.error("--voice custom requires an existing --prompt-wav and a nonempty --prompt-text")
    elif args.prompt_wav is not None or args.prompt_text is not None:
        parser.error("use --voice custom with --prompt-wav and --prompt-text")
    return write_mp3(parser, args, text, synthesize, "pip install -e '.[mp3,m5-tts]'")


if __name__ == "__main__":
    sys.exit(main())
