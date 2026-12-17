# Python API

{py:class}`TTS.api.TTS` is the main entry point for running 🐸TTS models from
Python. It downloads released models by name or loads local checkpoints, and
covers speech synthesis, voice cloning and voice conversion. See [Synthesizing
speech](../inference.md) for a walkthrough with examples.

## Overview

| Task | Methods |
| --- | --- |
| Find models | {py:meth}`~TTS.api.TTS.list_models` |
| Load a model | {py:class}`TTS(model_name) <TTS.api.TTS>`, {py:class}`TTS(model_path=..., config_path=...) <TTS.api.TTS>` |
| Inspect the loaded model | {py:attr}`~TTS.api.TTS.speakers`, {py:attr}`~TTS.api.TTS.languages`, {py:attr}`~TTS.api.TTS.is_multi_speaker`, {py:attr}`~TTS.api.TTS.is_multi_lingual` |
| Text to speech | {py:meth}`~TTS.api.TTS.tts`, {py:meth}`~TTS.api.TTS.tts_to_file` |
| [Voice conversion](../vc.md) | {py:meth}`~TTS.api.TTS.voice_conversion`, {py:meth}`~TTS.api.TTS.voice_conversion_to_file` |
| TTS followed by voice conversion | {py:meth}`~TTS.api.TTS.tts_with_vc`, {py:meth}`~TTS.api.TTS.tts_with_vc_to_file` |

`TTS` is a PyTorch module. Models are loaded on the CPU, so move them to a GPU
with `TTS(...).to("cuda")`. The `gpu` arguments of the constructor and the
`load_*` methods are deprecated.

For more control or additional outputs, use the underlying
[Synthesizer API](synthesizer.md) directly.

## TTS class

```{eval-rst}
.. autoclass:: TTS.api.TTS
    :members:
    :exclude-members: forward
```
