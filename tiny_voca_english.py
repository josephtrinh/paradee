#!/usr/bin/env python3
"""Read English text with Tiny Voca and save an MP3."""

import json
import os
from pathlib import Path
import sys

from _mp3_cli import SAMPLE_RATE, make_parser, read_text, speech_chunks, write_mp3


DEFAULT_VOICE = "a000"
DEFAULT_OUTPUT = "tiny-voca-english.mp3"
DEFAULT_QUALITY = 160

VOICES = ("a000", "am6", "nf2", "nm2", "sf1", "sm3", "pf4", "pm2")
MODEL = "oddadmix/tiny-voca-english"
MODEL_REVISION = "fdc1245c29917d7fc71192ebf7103370ca2a3195"
MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"


def synthesize(text, args):
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    import numpy as np
    import onnxruntime as ort

    root = Path(snapshot_download(
        MODEL, revision=MODEL_REVISION, cache_dir=MODEL_DIR / "huggingface", local_files_only=HF_HUB_OFFLINE,
        allow_patterns=["onnx/model.onnx", "onnx/model.json", "code/dizione/**", "phonemizer/**"],
    ))
    os.environ["DIZIONE_DATA"] = str(root / "phonemizer")
    sys.path.insert(0, str(root / "code"))
    import dizione

    metadata = json.loads((root / "onnx/model.json").read_text(encoding="utf-8"))
    if metadata["sample_rate"] != SAMPLE_RATE:
        raise ValueError(f"expected a {SAMPLE_RATE} Hz model")
    voice = np.array([metadata["voices"].index(args.voice)], dtype=np.int64)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "onnx/model.onnx"), sess_options=options, providers=["CPUExecutionProvider"],
    )
    normal = np.ones(1, dtype=np.float32)
    no_shift = np.zeros(1, dtype=np.float32)
    parts = []
    for index, chunk in enumerate(speech_chunks(text), start=1):
        phones = dizione.phonemize(chunk)
        if len(phones.ids) > metadata["max_tokens"]:
            raise ValueError(f"Tiny Voca chunk {index} exceeds the model's phoneme limit")
        audio, _ = session.run(None, {
            "tokens": np.array([phones.ids], dtype=np.int64),
            "stress": np.array([phones.stress], dtype=np.int64),
            "voice": voice,
            "speed": normal,
            "pitch_shift": no_shift,
            "pitch_range": normal,
        })
        if not audio.size:
            raise ValueError(f"Tiny Voca chunk {index} produced no audio")
        parts.append(audio[0])
    print(f"Tiny Voca completed {len(parts)} text chunks.", flush=True)
    return np.concatenate(parts)


def main(argv=None):
    parser = make_parser("Tiny Voca English", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    return write_mp3(parser, args, text, synthesize, "pip install -e '.[mp3]'")


if __name__ == "__main__":
    sys.exit(main())
