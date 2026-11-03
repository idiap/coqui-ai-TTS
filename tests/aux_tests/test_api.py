from unittest.mock import Mock

import pytest
import torch
from torch import nn

from TTS.api import TTS


def test_vocoder_model_name_rejected():
    """Passing a vocoder model name as model_name should raise a clear error."""
    with pytest.raises(ValueError, match="cannot be used as a standalone model"):
        TTS(model_name="vocoder_models/de/thorsten/wavegrad")


def test_voice_conversion_to_file_forwards_source_speaker():
    synthesizer = Mock()
    synthesizer.tts.return_value = [0.0]
    api = TTS()
    api.synthesizer = synthesizer

    path = api.voice_conversion_to_file(
        source_wav="source.wav",
        target_wav="reference.wav",
        source_speaker="source",
        speaker="target",
        file_path="converted.wav",
    )

    synthesizer.tts.assert_called_once_with(
        source_wav="source.wav",
        source_speaker_name="source",
        speaker_wav="reference.wav",
        speaker_name="target",
        voice_dir=None,
    )
    synthesizer.save_wav.assert_called_once_with(wav=[0.0], path="converted.wav", pipe_out=None)
    assert path == "converted.wav"


def test_new_models_follow_current_device():
    """Models loaded later (e.g. by tts_with_vc) are moved to the device of already loaded ones."""
    tts = TTS()
    assert tts._target_device(gpu=False) is None
    tts.synthesizer = nn.Linear(1, 1).to("meta")
    assert tts._target_device(gpu=False) == torch.device("meta")


def test_gpu_argument_deprecated():
    tts = TTS()
    with pytest.warns(DeprecationWarning, match="`gpu` is deprecated"):
        assert tts._target_device(gpu=True) == "cuda"
