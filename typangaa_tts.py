#!/usr/bin/env python3
"""Read Hong Kong Cantonese with typangaa/canto-tts and save an MP3."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from _mp3_cli import SAMPLE_RATE, cantonese_chunks, make_parser, read_text, write_mp3


DEFAULT_VOICE = "default"
DEFAULT_OUTPUT = "typangaa-tts.mp3"
DEFAULT_QUALITY = 128

VOICES = ("default",)
MODEL = "typangaa/canto-tts-nano"
REVISION = "fe17418a293d9be85685ddf750b0cfef9c88abb4"
MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"


def synthesize(text, args):
    from canto_tts import CantoTTS
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from math import gcd
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    checkpoint = snapshot_download(
        MODEL, revision=REVISION, cache_dir=MODEL_DIR / "huggingface",
        allow_patterns=["*.onnx", "*.data", "*.json", "*.model"], local_files_only=HF_HUB_OFFLINE,
    )
    model = CantoTTS(checkpoint=checkpoint, backend="onnx")
    chunks = list(cantonese_chunks(text, limit=70))
    parts = []
    with TemporaryDirectory(prefix="typangaa-tts-") as temporary:
        wav_path = Path(temporary) / "chunk.wav"
        for index, chunk in enumerate(chunks, 1):
            model.synthesize(chunk, str(wav_path), quality="duration_filter")
            waveform, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
            if not waveform.size or not np.isfinite(waveform).all():
                raise ValueError(f"canto-tts chunk {index} produced no valid audio.")
            mono = waveform.mean(axis=1)
            divisor = gcd(sample_rate, SAMPLE_RATE)
            parts.append(resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor))
            print(f"canto-tts completed chunk {index}/{len(chunks)} ({len(mono) / sample_rate:.1f} s).", flush=True)
    return np.concatenate(parts)


def main(argv=None):
    parser = make_parser("typangaa/canto-tts", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    return write_mp3(parser, args, text, synthesize, "pip install 'canto-tts==0.1.4' lameenc scipy")


if __name__ == "__main__":
    sys.exit(main())
