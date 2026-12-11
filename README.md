# Paradee

Paradee is a small English text-to-speech model. It has 7.88M parameters and is distilled from
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), and it speaks four of Kokoro's voices:
`af_heart` and `am_puck` (American) and `bf_isabella` and `bm_fable` (British).

- **Small.** The int8 model is one 8.5 MB ONNX file for all four voices, against 325 MB for Kokoro.
- **Fast.** It runs about 62x faster than real time on one CPU thread, with no GPU.
- **Close to its teacher.** With `af_heart` it scores 4.40 on UTMOS (Kokoro: 4.52), and its word error rate is within a few tenths of a point of Kokoro's on all four voices.

**New in 1.2:** four voices instead of one, with British pronunciation for the two British voices. See [What changed in 1.2](#what-changed-in-12).

Paradee also runs inside the browser. It is the light voice in the
[Chickadee](https://github.com/sahilmahendrakar/chickadee) Chrome extension, where it needs no WebGPU and no download.

**Paper:** [Paradee: Distilling Kokoro-82M into an 8M-Parameter Single-Voice Text-to-Speech Model](paper/Paradee-Mahendrakar-2026.pdf) ([arXiv:2610.06817](https://arxiv.org/abs/2610.06817))

**Model files and audio samples:** [huggingface.co/sahilmahendrakar/Paradee-8M-v1.2](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.2) (earlier releases are at [Paradee-8M-v1.1](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.1) and [Paradee-8M-v1.0](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.0))

## Quick start

```bash
pip install git+https://github.com/sahilmahendrakar/paradee
python -m paradee "Paradee is a small voice that runs anywhere." -o hello.wav
python -m paradee "Paradee is a small voice that runs anywhere." --voice bf_isabella -o hello_isabella.wav
```

### Save text as MP3

From a checkout of this repository, install the MP3 extra and run `paradee.py`:

```bash
pip install -e '.[mp3]'
python3 paradee.py "Hello there."
python3 paradee.py --text "Hello there." --voice bf_isabella --output hello.mp3 --quality 160
python3 paradee.py --file article.txt -o article.mp3
cat article.txt | python3 paradee.py -o article.mp3
```

Edit `DEFAULT_VOICE`, `DEFAULT_OUTPUT`, and `DEFAULT_QUALITY` at the top of
`paradee.py` to change its settings. CLI options override those settings. The
defaults are `af_heart`, `paradee.mp3`, and 128 kbps. Choose one text source:
positional text, `--text`, `--file` (UTF-8), or stdin when no source is supplied.

`--quality` sets the MP3 bitrate in kbps: 8, 16, 24, 32, 40, 48, 56, 64, 80,
96, 112, 128, 144, or 160. Higher bitrates use more space. Output is mono at the
model's 24 kHz sample rate. MP3 encoding uses `lameenc` and needs no FFmpeg
installation. The first run downloads the model and pronunciation resources.
An existing output file is overwritten.

From Python:

```python
from paradee import Paradee, SAMPLE_RATE
import soundfile as sf

tts = Paradee()   # downloads the 8.5 MB model from the Hugging Face Hub the first time
audio = tts("Paradee is a small voice that runs anywhere.")                     # af_heart
audio = tts("Paradee is a small voice that runs anywhere.", voice="bm_fable")   # or bf_isabella, am_puck
sf.write("hello.wav", audio, SAMPLE_RATE)
```

Text is turned into phonemes with [misaki](https://github.com/hexgrad/misaki), Kokoro's own
grapheme-to-phoneme library, which is what the training data used. The first run also downloads
misaki's English dictionary data. The British voices use misaki's British dictionary, as Kokoro
does. `Paradee(version="1.1")` and `Paradee(version="1.0")` load the earlier releases, which have
`af_heart` only.

### Compare Tiny Voca English and M5-TTS

From this checkout, create a Python 3.11 virtual environment and install the MP3 extra.
Include `m5-tts` to install the dependencies for M5-TTS CPU inference.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mp3,m5-tts]'
```

For M5-TTS, fetch the upstream inference code and its official English demo reference once.

```bash
mkdir -p .tts-models
git init .tts-models/M5-TTS
git -C .tts-models/M5-TTS fetch --depth 1 https://github.com/ASLP-lab/M5-TTS.git 7b82cece14214243c444ae857260b60f41c169b7
git -C .tts-models/M5-TTS checkout --detach FETCH_HEAD
curl -fL https://aslp-lab.github.io/M5-TTS-Demo-Page/en/m5tts__lang_en__en_to_en__003/reference.wav -o .tts-models/m5-demo-en.wav
```

```bash
python tiny_voca_english.py --file article.txt -o audio/article-tiny-voca-english.mp3
python m5_tts.py --file article.txt -o audio/article-m5-tts.mp3
```

Both scripts accept positional text, `--text`, `--file`, or piped stdin, along with
`--voice`, `--output`, and `--quality`. They produce 24 kHz mono MP3s at 128 kbps by default.
Tiny Voca defaults to `a000` and lists all eight voice IDs in `--help`.
M5-TTS defaults to `demo-en`. To use your own reference, pass
`--voice custom --prompt-wav reference.wav --prompt-text "Exact transcript of the recording."`

Both scripts cache their model assets in `.tts-models/`. The first run downloads the
Tiny Voca English ONNX and phonemizer assets from revision `fdc1245` or the full
M5-TTS ONNX bundle from revision `6a00949` (about 1.86 GB). Set `HF_HUB_OFFLINE=1`
to reuse the cached weights without a network request.

### Generate Cantonese with Ming-3.0-TTS

`ming3_tts.py` uses Ming-3.0-TTS 0.5B in Cantonese dialect mode. Its default voice
uses the reference recording bundled by Ming. Set up a separate Python
environment with [Ming's PyTorch and inference dependencies](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/README.md#quick-start-).

```bash
mkdir -p .tts-models
git clone https://github.com/inclusionAI/Ming-3.0-tts.git .tts-models/Ming-3.0-tts
git -C .tts-models/Ming-3.0-tts checkout --detach c88c023ea6ccc08fd1e7a1d289cb6246c21deff1
python3.11 -m venv .tts-models/ming-venv
source .tts-models/ming-venv/bin/activate
python -m pip install -r .tts-models/Ming-3.0-tts/requirements.txt lameenc pynini==2.1.7
python ming3_tts.py --file article-canto.txt -o audio/article-canto-ming3-tts.mp3
```

The first run downloads the pinned 0.5B checkpoint to `.tts-models/huggingface/`.
Set `HF_HUB_OFFLINE=1` to reuse cached weights. If you already have a local 0.5B
checkpoint, pass its directory with `--model-path`. By default the script uses
an available CUDA or ROCm device. It saves a 24 kHz mono MP3 at 128 kbps.
To use your own Cantonese reference recording, pass `--voice custom --prompt-wav reference.wav`.

### Generate Cantonese with canto-tts or hgneng/TTS

`typangaa_tts.py` uses the default voice from the CPU ONNX release. It uses
canto-tts's duration filter when generating each chunk of an article.
[canto-tts setup](https://github.com/typangaa/canto-tts)

```bash
mkdir -p .tts-models
python3.11 -m venv .tts-models/canto-venv
.tts-models/canto-venv/bin/python -m pip install 'canto-tts==0.1.4' lameenc scipy
.tts-models/canto-venv/bin/python typangaa_tts.py --file article-canto.txt -o audio/article-canto-typangaa-tts.mp3
```

`hgneng_tts.py` uses the hgneng/TTS fork and its Cantonese XTTS checkpoint with
the published female reference recording. Use a separate Python 3.11 environment
with PyTorch and torchaudio builds appropriate for your CPU or GPU.
[hgneng model and setup](https://huggingface.co/hgneng/coqui-cantonese-model)

```bash
mkdir -p .tts-models
git clone https://github.com/hgneng/TTS.git .tts-models/hgneng-TTS
git -C .tts-models/hgneng-TTS checkout --detach f882fa942e8a31c3ff633bc2dec6267576766ceb
python3.11 -m venv .tts-models/hgneng-venv
source .tts-models/hgneng-venv/bin/activate
python -m pip install -r .tts-models/hgneng-TTS/requirements.txt 'transformers==4.46.3' 'pycantonese==3.4.0' pandas num2words pysbd lameenc
python hgneng_tts.py --file article-canto.txt -o audio/article-canto-hgneng-tts.mp3
```

Both commands write a 24 kHz mono MP3 at 128 kbps by default. Set
`HF_HUB_OFFLINE=1` to use cached weights. The hgneng command also accepts a
local checkpoint directory with `--model-path` or a reference WAV with
`--voice custom --prompt-wav reference.wav`.
When present, `.tts-models/hgneng-inference/` provides the cached inference
tensors from the published training checkpoint.

### Generate Cantonese with CosyVoice 3

`cosyvoice_tts.py` uses Fun-CosyVoice3-0.5B-2512 with the upstream Cantonese
instruction and demo reference. Set up a separate Python 3.10 environment
using the [CosyVoice installation guide](https://github.com/QwenAudio/CosyVoice#install).
Use the PyTorch and ONNX Runtime builds for your hardware. The upstream Linux
requirements default to NVIDIA packages.

```bash
mkdir -p .tts-models
git clone https://github.com/QwenAudio/CosyVoice.git .tts-models/CosyVoice
git -C .tts-models/CosyVoice checkout --detach 06becc8476ae40d1cb9afe8143e7311e650a301c
git -C .tts-models/CosyVoice submodule update --init --recursive
# In the CosyVoice environment
python -m pip install lameenc huggingface_hub
hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --local-dir .tts-models/Fun-CosyVoice3-0.5B-2512 \
  --include 'CosyVoice-BlankEN/*' cosyvoice3.yaml llm.pt flow.pt hift.pt campplus.onnx speech_tokenizer_v3.onnx
python cosyvoice_tts.py --file article-canto.txt -o audio/article-canto-cosyvoice.mp3
```

Use `--voice custom --prompt-wav reference.wav` for a different reference, or
`--model-path` to point to an existing CosyVoice 3 checkpoint directory.

### Generate Cantonese with the Hong Kong Qwen3-TTS adapter

`hk_cantonese_qwen3_tts.py` uses the adapter's `hk_voice_343` speaker and splits
long text into chunks of up to 45 characters. Use a separate Python 3.11
environment with the PyTorch build for your CPU or GPU. The adapter's published
merge script creates the local checkpoint for inference.
[Adapter setup](https://huggingface.co/jmtl/hk-cantonese-cc0-qwen3-tts#quickstart)

```bash
mkdir -p .tts-models
python3.11 -m venv .tts-models/qwen3-tts-venv
source .tts-models/qwen3-tts-venv/bin/activate
python -m pip install qwen-tts lameenc scipy safetensors huggingface_hub
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir .tts-models/Qwen3-TTS-12Hz-1.7B-Base
hf download jmtl/hk-cantonese-cc0-qwen3-tts --local-dir .tts-models/hk-cantonese-adapter
python .tts-models/hk-cantonese-adapter/scripts/apply_adapter.py \
  --base .tts-models/Qwen3-TTS-12Hz-1.7B-Base \
  --adapter .tts-models/hk-cantonese-adapter --out .tts-models/hk-cantonese
python hk_cantonese_qwen3_tts.py --file article-canto.txt -o audio/article-canto-qwen3-tts.mp3
```

Use `--model-path` for an existing merged checkpoint or `--device cpu` to
select CPU inference.

### Generate Cantonese with Ekho

`ekho_tts.py` uses Ekho's Cantonese voice on the CPU. It looks for the binary at
`.tts-models/ekho/bin/ekho` and on `PATH`. Use `--ekho-bin` to select a different
build and `EKHO_DATA_PATH` to point Ekho at its voice data if needed.

To build from source on Ubuntu, use `build-essential`, `autoconf`, `automake`,
`libtool`, `pkg-config`, `libcurl4-openssl-dev`, `libespeak-ng-dev`,
`libmpg123-dev`, `libsndfile1-dev`, `libsonic-dev`, and `libutfcpp-dev`.
The revision below bundles the Cantonese voice files.
[Ekho source and build instructions](https://github.com/hgneng/ekho)

```bash
mkdir -p .tts-models
git init .tts-models/ekho-src
git -C .tts-models/ekho-src fetch --depth 1 https://github.com/hgneng/ekho.git 6fb4ab363b714e3b2c9d6b29a788e22596a0824b
git -C .tts-models/ekho-src checkout --detach FETCH_HEAD
ekho_prefix="$PWD/.tts-models/ekho"
(
  cd .tts-models/ekho-src
  autoreconf -fi
  CPPFLAGS=-I/usr/include/utf8cpp ./configure --prefix="$ekho_prefix" --without-pulseaudio
  make -j4 ekho
  install -Dm755 ekho "$ekho_prefix/bin/ekho"
  mkdir -p "$ekho_prefix/share"
  cp -R ekho-data "$ekho_prefix/share/"
)
python -m pip install numpy scipy lameenc
python ekho_tts.py --file article-canto.txt -o audio/article-canto-ekho.mp3
```

The three commands save 24 kHz mono MP3s at 128 kbps by default.

## What changed in 1.2

The model is the same size and shape as 1.1. Each half now has a small table with one learned
vector per voice, and the voice you pick chooses the row. Everything else is shared. Both halves
started from 1.1 and were trained further on Kokoro reading 12,000 sentences in each voice.

On the same 200 held-out sentences, with the int8 ONNX file:

| Voice | UTMOS | Kokoro | WER | Kokoro |
|---|---:|---:|---:|---:|
| `af_heart` | 4.40 | 4.52 | 5.8% | 5.7% |
| `bf_isabella` | 4.06 | 4.41 | 5.7% | 5.6% |
| `am_puck` | 4.32 | 4.47 | 5.4% | 6.3% |
| `bm_fable` | 4.18 | 4.32 | 5.7% | 5.7% |

`af_heart` scores the same as in 1.1 (4.39), and the file size and speed are unchanged.
`bf_isabella` is the voice furthest from its teacher.

## What changed in 1.1

Version 1.0 used Kokoro's own audio generator at a smaller width, followed by a filter that fixed
the phase of voiced sound. Version 1.1 replaces both with a new head. The rest of the model (the
text side and the first part of the decoder) is the same.

The new head works at 80 frames a second and never upsamples, which is where the speed comes from.
For voiced sound it builds clean sine waves at the pitch and its multiples, then predicts a smooth
gain and a small phase correction for them. For everything else it shapes real noise, including
noise that pulses in time with the pitch, which is what Kokoro's upper frequencies mostly are.
Because the sine waves are generated from the pitch, their timing is right by construction, and
the separate phase filter is no longer needed.

Both ONNX files, on the same 200 held-out sentences and one CPU thread of an Apple M4 Pro:

| Release | Params | int8 file | Speed | UTMOS | WER |
|---|---:|---:|---:|---:|---:|
| Paradee 1.0 | 8.07M | 9.0 MB | 18x | 4.41 | 5.9% |
| **Paradee 1.1** | **7.88M** | **8.5 MB** | **62x** | **4.39** | **5.9%** |

UTMOS does not measure the buzz. By ear, 1.1 is the cleaner of the two. One measure that does
track it is how much energy sits on the multiples of the pitch compared with halfway between them,
between 2 and 4 kHz. Kokoro measures 3.1 dB, version 1.0 measures 1.3 dB and version 1.1 measures 3.9 dB.

The paper describes version 1.0.

## How it compares

All numbers are on the same 200 held-out sentences, from the paper, which describes version 1.0. Speed is on one CPU thread of
an Apple M4 Pro.

| Model (voice) | Params | File size | Speed | UTMOS | WER |
|---|---:|---:|---:|---:|---:|
| Kokoro-82M, teacher (af_heart) | 81.8M | 325 MB | 7.6x | 4.52 | 5.7% |
| **Paradee 1.0 (af_heart)** | **8.07M** | **8.45 MB** | **25.0x** | **4.41** | **5.7%** |
| Kokoro-7M-Distill (af_msa) | 7.48M | 30.1 MB | 35.5x | 4.18 | 7.4% |
| Piper, en_US-lessac-medium | 15.7M | 63.2 MB | 15.4x | 4.36 | 8.8% |
| KittenTTS nano 0.8 (Bella) | 14.0M | 56.8 MB | 10.7x | 4.01 | 5.5% |

UTMOS is a neural network trained on human ratings. It predicts how natural a clip sounds, on a
scale from 1 to 5. WER is the share of words that Whisper (base) transcribes wrongly.

The paper's speed is for PyTorch. The numbers for the released ONNX files are in the table under
[What changed in 1.1](#what-changed-in-11).

## How it works

Kokoro has two halves. A text side reads phonemes and predicts how long each one lasts, the pitch
and loudness over time, and a feature vector for each phoneme. A decoder turns those into audio.
Paradee is mostly Kokoro's own code at smaller widths, trained half by half against the frozen teacher.

1. **Corpus.** Kokoro reads 12,000 WikiText-103 sentences (23.9 hours of audio), and every
   intermediate value is saved.
2. **Text side (4.23M parameters).** It learns to predict the teacher's durations, pitch, loudness
   and phoneme features directly.
3. **Decoder (3.65M parameters).** It learns to turn the teacher's saved values into the teacher's
   audio, first with spectrogram losses and then with adversarial training. In 1.1 its last part is
   the new head described above, trained the same way with two extra losses that match how tonal
   and how pulsing the teacher's upper frequencies are.
4. **Assembly.** The two halves are joined with no further training, and the weights are stored
   in int8.

Version 1.0 also needed a filter with no parameters that corrected the phase of voiced sound
between 2 and 8 kHz (phase is the timing of each frequency's wave), to remove a slight buzz. In
1.1 the new head does not have that problem and the filter is gone.

The code for every step is in [`training/`](training/). It runs on one laptop.

## Using the ONNX file directly

The model is one ONNX graph that goes from token ids to audio:

- **Inputs:** `input_ids`, int64 `[1, T]`. These are phoneme ids from Kokoro's vocabulary (in
  `config.json` on the Hub), with a `0` pad token at each end, at most 512 in total. The second
  input is `speed`, float32 `[1]`, where 1.0 is normal speed. In 1.2 the third input is `voice`,
  int64 `[1]`, the voice's position in the `voices` list in `config.json` (0 is `af_heart`).
- **Output:** `waveform`, float32 `[1, samples]` at 24 kHz.

[`web/misaki.js`](web/misaki.js) is for the browser. Browser phonemizers such as
[kokoro-js](https://github.com/hexgrad/kokoro/tree/main/kokoro.js) use eSpeak NG, which writes
some sounds differently from misaki. Paradee only learned misaki's spelling. Without this
conversion Whisper mishears about 31% of words, and with it about 2%.

## License

Apache 2.0, the same as Kokoro. The sentences in `training/data/` come from WikiText-103 and are
under CC BY-SA 3.0.

## Acknowledgements

Paradee is distilled from [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad,
which builds on [StyleTTS 2](https://github.com/yl4579/StyleTTS2) and
[iSTFTNet](https://arxiv.org/abs/2203.02395). Phonemes come from
[misaki](https://github.com/hexgrad/misaki).

## Citation

```bibtex
@misc{mahendrakar2026paradee,
  title  = {Paradee: Distilling Kokoro-82M into an 8M-Parameter Single-Voice Text-to-Speech Model},
  author = {Mahendrakar, Sahil},
  year   = {2026},
  url    = {https://github.com/sahilmahendrakar/paradee}
}
```
