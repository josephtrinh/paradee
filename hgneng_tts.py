#!/usr/bin/env python3
"""Read Cantonese with hgneng’s Coqui XTTS checkpoint and save an MP3."""

import os
from pathlib import Path
import sys

from _mp3_cli import SAMPLE_RATE, cantonese_chunks, make_parser, read_text, write_mp3


DEFAULT_VOICE = "female"
DEFAULT_OUTPUT = "hgneng-tts.mp3"
DEFAULT_QUALITY = 128

VOICES = ("female", "custom")
MODEL = "hgneng/coqui-cantonese-model"
REVISION = "7a9412f25b0d4de5df0447bef6521fbd97415735"
MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"


def synthesize(text, args):
    os.environ.setdefault("HF_HOME", str(MODEL_DIR / "extra-hf-home"))
    os.environ.setdefault("MPLCONFIGDIR", str(MODEL_DIR / "hgneng-matplotlib"))

    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE
    import numpy as np
    import soundfile as sf
    import torch
    from torchaudio.functional import resample

    upstream = MODEL_DIR / "hgneng-TTS"
    if not (upstream / "TTS/tts/models/xtts.py").is_file():
        raise FileNotFoundError("The hgneng/TTS checkout is missing. See README.md for setup.")
    sys.path.insert(0, str(upstream))
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access a GPU. Check device access or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))

    checkpoint = args.model_path
    inference_cache = MODEL_DIR / "hgneng-inference"
    if checkpoint is None and (inference_cache / "model.pth").is_file():
        checkpoint = inference_cache
    if checkpoint is None:
        checkpoint = Path(snapshot_download(
            MODEL, revision=REVISION, cache_dir=MODEL_DIR / "huggingface",
            allow_patterns=["model.pth", "config.json", "vocab.json", "female.wav", "LICENSE"],
            local_files_only=HF_HUB_OFFLINE,
        ))
    print(f"Loading hgneng’s Cantonese XTTS checkpoint on {device}.", flush=True)
    config = XttsConfig()
    config.load_json(str(checkpoint / "config.json"))
    config.model_args.tokenizer_file = str(checkpoint / "vocab.json")
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(checkpoint), eval=True)
    model.to(device)

    reference = args.prompt_wav or checkpoint / "female.wav"
    audio, sample_rate = sf.read(reference, dtype="float32", always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("The reference recording contains no valid audio.")
    prompt = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0).clamp(-1, 1)
    ref_rate = config.audio.sample_rate
    if sample_rate != ref_rate:
        prompt = resample(prompt, sample_rate, ref_rate)
    prompt = prompt[:, :int(ref_rate * config.max_ref_len)].to(device)
    if config.sound_norm_refs:
        prompt = 0.75 * prompt / prompt.abs().max().clamp_min(1e-8)
    with torch.inference_mode():
        embedding = model.get_speaker_embedding(prompt, ref_rate)
        latents = model.get_gpt_cond_latents(
            prompt, ref_rate, length=config.gpt_cond_len, chunk_length=config.gpt_cond_chunk_len,
        )

    chunks = list(cantonese_chunks(text, limit=72))
    parts = []
    output_rate = model.hifigan_decoder.output_sample_rate
    for index, chunk in enumerate(chunks, 1):
        result = model.inference(
            chunk, "yue", latents, embedding, temperature=config.temperature,
            length_penalty=config.length_penalty, repetition_penalty=config.repetition_penalty,
            top_k=config.top_k, top_p=config.top_p, enable_text_splitting=False,
        )
        waveform = np.asarray(result["wav"], dtype=np.float32).reshape(-1)
        if not waveform.size or not np.isfinite(waveform).all():
            raise ValueError(f"hgneng/TTS chunk {index} produced no valid audio.")
        parts.append(waveform)
        print(f"hgneng/TTS completed chunk {index}/{len(chunks)} ({len(waveform) / output_rate:.1f} s).", flush=True)

    waveform = torch.from_numpy(np.concatenate(parts))
    if output_rate != SAMPLE_RATE:
        waveform = resample(waveform, output_rate, SAMPLE_RATE)
    return waveform.numpy()


def main(argv=None):
    parser = make_parser("hgneng/TTS", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-path", type=Path, help="local Cantonese XTTS checkpoint directory")
    parser.add_argument("--prompt-wav", type=Path, help="reference recording for --voice custom")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if args.voice == "custom" and (args.prompt_wav is None or not args.prompt_wav.is_file()):
        parser.error("--voice custom requires an existing --prompt-wav")
    if args.voice == "female" and args.prompt_wav is not None:
        parser.error("--prompt-wav requires --voice custom")
    if args.model_path is not None and not args.model_path.is_dir():
        parser.error("--model-path must point to a checkpoint directory")
    return write_mp3(parser, args, text, synthesize, "the hgneng/TTS dependencies in README.md")


if __name__ == "__main__":
    sys.exit(main())
