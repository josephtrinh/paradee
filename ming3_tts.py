#!/usr/bin/env python3
"""Read Cantonese text with Ming-3.0-TTS 0.5B and save an MP3."""

import os
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from _mp3_cli import SAMPLE_RATE, make_parser, read_text, write_mp3


DEFAULT_VOICE = "demo-yue"
DEFAULT_OUTPUT = "ming3-tts.mp3"
DEFAULT_QUALITY = 128

VOICES = ("demo-yue", "custom")
MODEL = "inclusionAI/Ming-3.0-tts-0.5b"
MODEL_REVISION = "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9"
MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"


def synthesize(text, args):
    os.environ.setdefault("HF_HOME", str(MODEL_DIR / "ming-hf-home"))

    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from torchaudio.functional import resample

    upstream = MODEL_DIR / "Ming-3.0-tts"
    if not (upstream / "ming_tts.py").is_file():
        raise FileNotFoundError("Ming-3.0-TTS source is missing. See README.md for setup.")
    sys.path.insert(0, str(upstream))
    from ming_tts import MingTTS

    reference = args.prompt_wav if args.voice == "custom" else upstream / "data/wavs/yue_prompt.wav"
    waveform, sample_rate = sf.read(reference, dtype="float32", always_2d=True)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("The reference recording contains no valid audio.")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access a GPU. Check device access or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model_path = args.model_path or snapshot_download(
        MODEL, revision=MODEL_REVISION, cache_dir=MODEL_DIR / "huggingface",
        allow_patterns=["*.json", "*.safetensors", "*.onnx", "*.jinja", "*.txt", "*.py"],
        local_files_only=HF_HUB_OFFLINE,
    )
    print(f"Loading Ming-3.0-TTS 0.5B on {device}.", flush=True)
    model = MingTTS(str(model_path), device=device)
    prompt = torch.from_numpy(waveform.mean(axis=1, keepdims=True).T)
    if sample_rate != 16000:
        prompt = resample(prompt, sample_rate, 16000)
    embedding = model.spkemb_extractor(prompt)

    sentences = [part.strip() for part in re.split(r"(?<=[。！？])|\n+", text) if part.strip()]
    parts = []
    with TemporaryDirectory(prefix="ming3-tts-") as temporary:
        embedding_path = Path(temporary) / "speaker.pt"
        torch.save(embedding, embedding_path)
        for index, sentence in enumerate(sentences, 1):
            audio = model.synthesize(
                task="DIALECT",
                text=sentence,
                controls={"dialect": "cantonese"},
                spk_emb_path=str(embedding_path),
                use_spk_emb=True,
                max_length=80,
            ).detach().float().cpu().reshape(-1)
            if not audio.numel() or not torch.isfinite(audio).all():
                raise ValueError(f"Ming-3.0-TTS sentence {index} produced no valid audio.")
            parts.append(audio)
            print(f"Ming-3.0-TTS completed sentence {index}/{len(sentences)} "
                  f"({audio.numel() / model.sample_rate:.1f} s).", flush=True)

    waveform = torch.cat(parts)
    if model.sample_rate != SAMPLE_RATE:
        waveform = resample(waveform, model.sample_rate, SAMPLE_RATE)
    return waveform.numpy()


def main(argv=None):
    parser = make_parser("Ming-3.0-TTS", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="PyTorch inference device")
    parser.add_argument("--model-path", type=Path, help="local Ming-3.0-TTS 0.5B checkpoint")
    parser.add_argument("--prompt-wav", type=Path, help="reference recording for --voice custom")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if args.voice == "custom" and (args.prompt_wav is None or not args.prompt_wav.is_file()):
        parser.error("--voice custom requires an existing --prompt-wav")
    if args.voice == "demo-yue" and args.prompt_wav is not None:
        parser.error("--prompt-wav requires --voice custom")
    if args.model_path is not None and not args.model_path.is_dir():
        parser.error("--model-path must point to a checkpoint directory")
    return write_mp3(parser, args, text, synthesize, "the Ming-3.0-TTS dependencies in README.md")


if __name__ == "__main__":
    sys.exit(main())
