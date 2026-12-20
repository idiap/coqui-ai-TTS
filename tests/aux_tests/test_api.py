from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from TTS.api import _DEFAULT_VC_MODEL, TTS
from TTS.utils.manage import ModelManager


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
    assert tts._target_device() is None
    tts.synthesizer = nn.Linear(1, 1).to("meta")
    assert tts._target_device() == torch.device("meta")


def test_gpu_argument_deprecated():
    with pytest.warns(DeprecationWarning, match="`gpu` is deprecated"):
        TTS(gpu=True)


@pytest.fixture
def mock_loading(monkeypatch):
    """Replace downloading and model construction, returning the mocked `Synthesizer` class."""
    synthesizer_cls = Mock(side_effect=lambda **_: Mock())
    monkeypatch.setattr("TTS.api.Synthesizer", synthesizer_cls)
    monkeypatch.setattr("TTS.api.ModelManager.load_model", Mock(side_effect=lambda name: f"loaded {name}"))
    monkeypatch.setattr(TTS, "_download_vocoder", Mock(return_value=(None, None)))
    return synthesizer_cls


def test_load_model_by_name_tts(mock_loading):
    tts = TTS()
    model = tts.load_model_by_name("tts_models/en/ljspeech/vits")
    assert tts.synthesizer is model
    assert tts.voice_converter is None
    assert tts.model_name == "tts_models/en/ljspeech/vits"
    assert mock_loading.call_args.kwargs["tts_model"] == "loaded tts_models/en/ljspeech/vits"


def test_load_model_by_name_vc(mock_loading):
    tts = TTS()
    tts.model_name = "tts_models/en/ljspeech/vits"
    model = tts.load_model_by_name("voice_conversion_models/multilingual/vctk/freevc24")
    assert tts.voice_converter is model
    assert tts.synthesizer is None
    assert tts.model_name == "tts_models/en/ljspeech/vits"
    assert mock_loading.call_args.kwargs["vc_model"] == "loaded voice_conversion_models/multilingual/vctk/freevc24"


def test_default_voice_converter_loaded_once(mock_loading):
    tts = TTS()
    voice_converter = tts._get_voice_converter()
    assert tts.voice_converter is voice_converter
    assert tts._get_voice_converter() is voice_converter
    mock_loading.assert_called_once()
    tts.manager.load_model.assert_called_once_with(_DEFAULT_VC_MODEL)


def test_local_vocoder_takes_precedence(monkeypatch):
    tts = TTS(vocoder_path="vocoder.pth", vocoder_config_path="vocoder.json")
    model_item = {"model_type": "tts_models", "default_vocoder": "vocoder_models/en/ljspeech/hifigan_v2"}
    download = Mock(return_value=(Path("model.pth"), Path("config.json"), model_item))
    monkeypatch.setattr(tts.manager, "download_model", download)
    paths = tts.download_model_by_name("tts_models/en/ljspeech/tacotron2-DDC")
    assert paths == (Path("model.pth"), Path("config.json"), Path("vocoder.pth"), Path("vocoder.json"))
    download.assert_called_once()


MODEL_NAME = "tts_models/en/ljspeech/vits"


def test_voice_dir_next_to_model_files(tmp_path):
    """Voices of models loaded by name are cached in the folder of the model files."""
    tts = TTS()
    tts.manager = ModelManager(output_prefix=tmp_path, progress_bar=False)

    assert tts._get_voice_dir(MODEL_NAME) == tts.manager.output_prefix / "tts_models--en--ljspeech--vits" / "voices"


def test_voice_dir_moved_from_old_location(tmp_path):
    """Voices cached in the location used in v0.28 and v0.29 are moved to the new one."""
    tts = TTS()
    tts.manager = ModelManager(output_prefix=tmp_path, progress_bar=False)
    old_voice_dir = tts.manager.output_prefix / MODEL_NAME / "voices"
    old_voice_dir.mkdir(parents=True)
    (old_voice_dir / "speaker.pth").write_bytes(b"voice")

    voice_dir = tts._get_voice_dir(MODEL_NAME)

    assert (voice_dir / "speaker.pth").read_bytes() == b"voice"
    assert not (tts.manager.output_prefix / "tts_models").exists()
