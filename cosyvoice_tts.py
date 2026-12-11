#!/usr/bin/env python3
"""Read Cantonese text with CosyVoice 3 and save an MP3."""

from pathlib import Path
import sys

from _mp3_cli import SAMPLE_RATE, cantonese_chunks, make_parser, read_text, write_mp3


MODEL_DIR = Path(__file__).resolve().parent / ".tts-models"
UPSTREAM = MODEL_DIR / "CosyVoice"
INSTRUCTION = "You are a helpful assistant. 请用广东话表达。<|endofprompt|>"
VOICES = ("demo", "custom")
DEFAULT_VOICE = "demo"
DEFAULT_OUTPUT = "cosyvoice-tts.mp3"
DEFAULT_QUALITY = 128


def synthesize(text, args):
    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(UPSTREAM / "third_party/Matcha-TTS"))
    import torch
    from cosyvoice.cli.cosyvoice import AutoModel
    from torchaudio.functional import resample

    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = AutoModel(model_dir=str(args.model_path))
    prompt_wav = str(args.prompt_wav)
    speaker_id = "cantonese-reference"
    model.add_zero_shot_spk(INSTRUCTION, prompt_wav, speaker_id)
    chunks = list(cantonese_chunks(text, limit=100))
    parts = []
    for index, chunk in enumerate(chunks, 1):
        results = model.inference_instruct2(
            chunk, INSTRUCTION, prompt_wav, zero_shot_spk_id=speaker_id,
            stream=False, text_frontend=False,
        )
        audio = [result["tts_speech"].detach().float().cpu().reshape(-1) for result in results]
        if not audio or any(not part.numel() for part in audio):
            raise ValueError(f"CosyVoice chunk {index} produced no speech.")
        parts.extend(audio)
        print(f"CosyVoice completed chunk {index}/{len(chunks)}.", flush=True)

    waveform = torch.cat(parts)
    if model.sample_rate != SAMPLE_RATE:
        waveform = resample(waveform, model.sample_rate, SAMPLE_RATE)
    return waveform.numpy()


def main(argv=None):
    parser = make_parser("CosyVoice 3", VOICES, DEFAULT_VOICE, DEFAULT_OUTPUT, DEFAULT_QUALITY)
    parser.add_argument("--model-path", type=Path, default=MODEL_DIR / "Fun-CosyVoice3-0.5B-2512",
                        help="local CosyVoice 3 checkpoint directory")
    parser.add_argument("--prompt-wav", type=Path, help="reference WAV for --voice custom")
    args = parser.parse_args(argv)
    text = read_text(parser, args, VOICES)
    if not (UPSTREAM / "cosyvoice/cli/cosyvoice.py").is_file():
        parser.error("CosyVoice source is missing. See README.md for setup.")
    if not (args.model_path / "cosyvoice3.yaml").is_file():
        parser.error(f"CosyVoice 3 checkpoint is missing at {args.model_path}. See README.md for setup.")
    if args.voice == "demo":
        if args.prompt_wav is not None:
            parser.error("--prompt-wav requires --voice custom")
        args.prompt_wav = UPSTREAM / "asset/zero_shot_prompt.wav"
    if args.prompt_wav is None or not args.prompt_wav.is_file():
        parser.error("provide an existing reference WAV with --voice custom --prompt-wav")
    return write_mp3(parser, args, text, synthesize, "the CosyVoice dependencies in README.md")


if __name__ == "__main__":
    sys.exit(main())
