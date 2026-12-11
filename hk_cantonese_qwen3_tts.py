#!/usr/bin/env python3
"""Read Hong Kong Cantonese text with the jmtl Qwen3-TTS voice and save an MP3."""

from math import gcd
from pathlib import Path
import sys

from _mp3_cli import SAMPLE_RATE, cantonese_chunks, make_parser, read_text, write_mp3


MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"
DEFAULT_VOICE = "hk_voice_343"
VOICES = (DEFAULT_VOICE,)
DEFAULT_OUTPUT = "hk-cantonese-qwen3-tts.mp3"
DEFAULT_QUALITY = 128


def synthesize(text, args):
    import numpy as np
    import torch
    from qwen_tts import Qwen3TTSModel
    from scipy.signal import resample_poly

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access a GPU. Check device access or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"Loading the Hong Kong Cantonese Qwen3-TTS model on {device}.", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        str(args.model_path), device_map=device,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )

    chunks = list(cantonese_chunks(text, limit=45))
    parts = []
    for index, chunk in enumerate(chunks, 1):
        wavs, sample_rate = model.generate_custom_voice(
            text=[chunk], speaker=[args.voice], language=["chinese"],
        )
        if len(wavs) != 1 or wavs[0].ndim != 1 or not wavs[0].size:
            raise ValueError(f"Qwen3-TTS chunk {index} produced no valid mono speech.")
        waveform = wavs[0]
        if sample_rate != SAMPLE_RATE:
            factor = gcd(SAMPLE_RATE, sample_rate)
            waveform = resample_poly(waveform, SAMPLE_RATE // factor, sample_rate // factor)
        parts.append(waveform)
        print(f"Qwen3-TTS completed chunk {index}/{len(chunks)}.", flush=True)
    return np.concatenate(parts)


def main(argv=None):
    parser = make_parser("Hong Kong Cantonese Qwen3-TTS", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT,
                         DEFAULT_QUALITY)
    parser.add_argument("--model-path", type=Path, default=MODEL_DIR / "hk-cantonese",
                        help="local Qwen3-TTS checkpoint with the Cantonese adapter merged")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="PyTorch inference device")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if not (args.model_path / "config.json").is_file():
        parser.error(f"merged checkpoint is missing at {args.model_path}. See README.md for setup.")
    return write_mp3(parser, args, text, synthesize, "the Qwen3-TTS dependencies in README.md")


if __name__ == "__main__":
    sys.exit(main())
