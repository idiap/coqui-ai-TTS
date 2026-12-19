# Quickstart

This page takes you from nothing to generated speech in a few minutes, and
points you to the right place for whatever you want to do next.

## 1. Install

Coqui needs Python 3.11 or newer. We recommend [uv](https://docs.astral.sh/uv/)
to set up a virtual environment (leave out `uv` from the commands below if you
use plain `pip`):

```bash
uv venv && source .venv/bin/activate
```

PyTorch is not installed automatically, so install it first. uv can pick the
right CPU/CUDA/ROCm build for your machine:

```bash
uv pip install torch torchaudio torchcodec --torch-backend=auto
```

Then install Coqui and check that it works:

```bash
uv pip install coqui-tts
tts --list_models
```

See the [installation page](installation.md) for optional extras (e.g. for the
server or for Chinese, Japanese and Korean support) and for installing from
source.

```{tip}
Don't want to install anything? Try the [Docker images](docker_images.md).
```

## 2. Generate your first speech

### On the command line

```bash
tts --model_name tts_models/en/vctk/vits \
    --speaker_idx p376 \
    --text "Hello! This is my first sentence with Coqui." \
    --out_path hello.wav
```

The model is downloaded on first use. Add `--device cuda` to run on a GPU.
`tts --model_name <model> --list_speaker_idxs` shows the voices that a
multi-speaker model has.

### In Python

```python
import torch
from TTS.api import TTS

device = "cuda" if torch.cuda.is_available() else "cpu"

tts = TTS("tts_models/en/vctk/vits").to(device)
tts.tts_to_file(
    text="Hello! This is my first sentence with Coqui.",
    speaker="p376",
    file_path="hello.wav",
)
```

`tts.tts(...)` returns the audio as a list of samples instead of writing a file.

## 3. Choose a model

Run `tts --list_models` to see all models. Model names follow the pattern
`<type>/<language>/<dataset>/<model>`. Some good starting points:

| Use case | Model | Notes |
|----------|-------|-------|
| Voice cloning, 17 languages | `tts_models/multilingual/multi-dataset/xtts_v2` | Best quality. A GPU is strongly recommended. [Non-commercial license](https://tts-hub.github.io/cpml). |
| Fast English, many voices | `tts_models/en/vctk/vits` | Runs fine on CPU. |
| Fast single-voice models in other languages | e.g. `tts_models/de/thorsten/vits` | See `tts --list_models`. |
| ~1100 languages | `tts_models/<iso-code>/fairseq/vits` | Lower quality, but huge language coverage. [Details](inference.md). |

`tts --model_info_by_name <model>` shows more details about a model. Each model
architecture also has its own page in the sidebar (e.g. [XTTS](models/xtts.md)).

## 4. Clone a voice

With XTTS you can clone a voice from a few seconds of clean reference audio:

```python
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
tts.tts_to_file(
    text="This is my cloned voice speaking.",
    speaker_wav="my_voice.wav",
    speaker="MyVoice",  # optional: caches the voice to reuse it without speaker_wav
    language="en",
    file_path="cloned.wav",
)
```

Learn more about [voice cloning](cloning.md) and [voice conversion](vc.md),
which changes the voice of existing recordings.

## 5. Run a local server

Install the server extra and start it with the model of your choice:

```bash
uv pip install "coqui-tts[server]"
tts-server --model_name tts_models/en/vctk/vits
```

Then open <http://localhost:5002> in your browser. The server also has an
[OpenAI-compatible endpoint](server.md#openai-compatible-endpoint), so you can
use it with existing tools built for that API. It is meant for local use only,
see the [server page](server.md) for details.

## Common problems

- **No module named `torch`:** PyTorch is not installed automatically, see
  [step 1](#1-install).
- **Errors about `torchcodec` or loading audio:** with PyTorch 2.9+ you also
  need `torchcodec`, installed with the same CPU/CUDA backend as `torch`.
- **Errors mentioning `espeak`:** many models convert text to phonemes with
  [espeak-ng](https://github.com/espeak-ng/espeak-ng), which must be installed
  separately, e.g. `sudo apt install espeak-ng` or `brew install espeak-ng`.
- **Conflicts with an old `TTS` installation:** the original `TTS` package can't
  be installed together with `coqui-tts`, see the [FAQ](faq.md).
- **Where are the models stored?** See the [FAQ](faq.md#where-does-coqui-store-downloaded-models).

## Next steps

- [Synthesizing speech](inference.md): all options of the Python API, CLI and server.
- Make a model speak in your own voice or a new language:
  - [Fine-tune XTTS](models/xtts.md#training).
  - [Fine-tune other models](training/finetuning.md), e.g. VITS, on your own
    dataset.
- [Train a model from scratch](training/training_a_model.md).
- Ask questions in [GitHub Discussions](https://github.com/idiap/coqui-ai-TTS/discussions).
