import json
from pathlib import Path

import pytest
import torch
from trainer.io import save_checkpoint

from tests import get_tests_input_path
from TTS.config import load_config, resolve_model_paths
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models import setup_model
from TTS.utils.manage import ModelManager

TTS_CONFIG = Path(get_tests_input_path()) / "dummy_model_config.json"
MODEL_NAME = "tts_models/en/test/model"


class ExternalFormatModel:
    """Stand-in for a model whose checkpoints are not in Coqui format."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir

    @classmethod
    def from_original(cls, model_dir: Path) -> "ExternalFormatModel":
        return cls(model_dir)


def _manager(tmp_path: Path, model_item: dict) -> ModelManager:
    models_file = tmp_path / "models.json"
    models_file.write_text(json.dumps({"tts_models": {"en": {"test": {"model": model_item}}}}))
    return ModelManager(models_file=models_file, output_prefix=tmp_path / "models", progress_bar=False)


def test_load_model_coqui_format(tmp_path):
    """Models in Coqui format are loaded with from_pretrained() of the class given in their config."""
    manager = _manager(tmp_path, {"github_rls_url": "https://example.com/unused.zip", "default_vocoder": None})
    # Pretend the model was already downloaded
    model_dir = manager.output_prefix / "tts_models--en--test--model"
    model_dir.mkdir(parents=True)
    config = load_config(str(TTS_CONFIG))
    config.save_json(str(model_dir / "config.json"))
    model = setup_model(config)
    save_checkpoint(config, model, str(model_dir), current_step=1, epoch=1)

    loaded = manager.load_model(MODEL_NAME)

    assert type(loaded) is type(model)
    assert not loaded.training
    for (name, expected), actual in zip(model.state_dict().items(), loaded.state_dict().values(), strict=True):
        assert torch.equal(expected, actual), name


def test_declined_tos_keeps_cached_voices(tmp_path, monkeypatch):
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    manager = _manager(tmp_path, {"repo_id": "test/model", "tos_required": True, "default_vocoder": None})
    voice = manager.get_model_dir(MODEL_NAME) / "voices" / "speaker.pth"
    voice.parent.mkdir(parents=True)
    voice.touch()

    with pytest.raises(RuntimeError, match="You must agree to the terms of service"):
        manager.load_model(MODEL_NAME)
    assert voice.is_file()


def test_load_model_custom_loader(tmp_path):
    """Models in other formats are loaded with the model_class and loader given in .models.json."""
    manager = _manager(
        tmp_path,
        {
            "model_class": f"{__name__}.ExternalFormatModel",
            "loader": "from_original",
            "default_vocoder": None,
        },
    )

    loaded = manager.load_model(MODEL_NAME)

    assert type(loaded).__name__ == "ExternalFormatModel"
    assert loaded.model_dir == manager.output_prefix / "tts_models--en--test--model"


def test_find_files_uses_latest_checkpoint(tmp_path):
    for name in ("checkpoint_900.pth", "checkpoint_10000.pth", "checkpoint_2000.pth", "config.json"):
        (tmp_path / name).touch()

    assert ModelManager._find_files(tmp_path) == (tmp_path / "checkpoint_10000.pth", tmp_path / "config.json")


def test_download_model_coqui_format(tmp_path):
    manager = _manager(tmp_path, {"github_rls_url": "https://example.com/unused.zip", "default_vocoder": None})
    model_dir = manager.output_prefix / "tts_models--en--test--model"
    model_dir.mkdir(parents=True)
    config = load_config(str(TTS_CONFIG))
    config.save_json(str(model_dir / "config.json"))
    save_checkpoint(config, setup_model(config), str(model_dir), current_step=1, epoch=1)

    model_path, config_path, _ = manager.download_model(MODEL_NAME)

    assert model_path == model_dir / "checkpoint_1.pth"
    assert config_path == model_dir / "config.json"


def test_download_model_custom_loader(tmp_path):
    """Models in other formats return the directory with all files and no config."""
    manager = _manager(
        tmp_path, {"model_class": f"{__name__}.ExternalFormatModel", "loader": "from_original", "default_vocoder": None}
    )

    model_path, config_path, _ = manager.download_model(MODEL_NAME)

    assert model_path == manager.output_prefix / "tts_models--en--test--model"
    assert config_path is None


def test_resolve_model_paths(tmp_path):
    """Paths are pointed to files in the model directory, by configured or default name."""
    config = load_config(str(TTS_CONFIG))
    config.speakers_file = "/training/run/custom_speakers.pth"
    config.d_vector_file = ["/training/run/embeddings.json"]
    config.language_ids_file = "/training/run/language_ids.json"
    (tmp_path / "custom_speakers.pth").touch()
    (tmp_path / "speakers.pth").touch()
    (tmp_path / "speakers.json").touch()

    assert resolve_model_paths(config, tmp_path)

    # Configured file name, even if a file with a default name exists
    assert config.speakers_file == str(tmp_path / "custom_speakers.pth")
    # Preferred default name, since the configured file doesn't exist
    assert config.d_vector_file == [str(tmp_path / "speakers.pth")]
    # Unchanged, no matching file
    assert config.language_ids_file == "/training/run/language_ids.json"
    assert not resolve_model_paths(config, tmp_path)


@pytest.mark.parametrize("d_vector_name", ["embeddings.json", "speakers.pth"])
def test_resolve_model_paths_speaker_ids_are_not_d_vectors(tmp_path, d_vector_name):
    """The speaker IDs saved as speakers.pth during training aren't used as d-vector file."""
    config = VitsConfig()
    d_vector_files = [f"/dataset/{d_vector_name}", "/dataset2/speakers.pth"]
    config.model_args.d_vector_file = d_vector_files
    config.model_args.speakers_file = "/training/run/speakers.pth"
    (tmp_path / "speakers.pth").touch()

    resolve_model_paths(config, tmp_path)

    assert config.model_args.speakers_file == str(tmp_path / "speakers.pth")
    assert config.model_args.d_vector_file == d_vector_files


def test_resolve_model_paths_keeps_existing_path(tmp_path):
    """Files with a default name don't replace a configured file that exists elsewhere."""
    d_vector_file = tmp_path / "embeddings.pth"
    d_vector_file.touch()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "speakers.pth").touch()
    config = VitsConfig()
    config.model_args.d_vector_file = [str(d_vector_file)]

    assert not resolve_model_paths(config, model_dir)
    assert config.model_args.d_vector_file == [str(d_vector_file)]


def test_resolve_model_paths_keeps_hf_repo_id(tmp_path):
    """A speaker encoder given as a Hugging Face repository ID isn't replaced by a bundled copy."""
    config = VitsConfig()
    config.model_args.speaker_encoder_model_path = "tts-hub/speaker_encoder_hasp"
    (tmp_path / "model_se.pth").touch()
    (tmp_path / "config_se.json").touch()

    resolve_model_paths(config, tmp_path)

    assert config.model_args.speaker_encoder_model_path == "tts-hub/speaker_encoder_hasp"


def _fake_hf_snapshot(tmp_path: Path) -> tuple[Path, Path]:
    """Create a model in a fake Hugging Face cache, where files are symlinks to blobs.

    Returns:
        The snapshot directory and the config blob.
    """
    blobs = tmp_path / "hf_cache" / "blobs"
    snapshot = tmp_path / "hf_cache" / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    config = load_config(str(TTS_CONFIG))
    config.speakers_file = "/training/run/speaker_ids.json"
    save_checkpoint(config, setup_model(config), str(snapshot), current_step=1, epoch=1)
    (snapshot / "speaker_ids.json").write_text("{}")
    config_blob = blobs / "config"
    config.save_json(str(config_blob))
    (snapshot / "config.json").symlink_to(config_blob)
    return snapshot, config_blob


def test_hf_cache_is_not_modified(tmp_path, monkeypatch):
    """Paths in configs from the Hugging Face cache are only updated in memory or in a copy."""
    manager = _manager(tmp_path, {"repo_id": "test/model", "default_vocoder": None})
    snapshot, config_blob = _fake_hf_snapshot(tmp_path)
    monkeypatch.setattr(manager, "_download_hf_model", lambda model_item: snapshot)
    original_config = config_blob.read_text()

    loaded = manager.load_model(MODEL_NAME)
    assert loaded.config.speakers_file == str(snapshot / "speaker_ids.json")
    assert config_blob.read_text() == original_config

    model_path, config_path, _ = manager.download_model(MODEL_NAME)
    assert model_path == snapshot / "checkpoint_1.pth"
    assert config_path == manager.get_model_dir(MODEL_NAME) / "config.json"
    assert load_config(str(config_path)).speakers_file == str(snapshot / "speaker_ids.json")
    assert config_blob.read_text() == original_config


def test_download_model_updates_paths_in_place(tmp_path):
    """Configs of models in the Coqui model folder are updated in place."""
    manager = _manager(tmp_path, {"github_rls_url": "https://example.com/unused.zip", "default_vocoder": None})
    model_dir = manager.output_prefix / "tts_models--en--test--model"
    model_dir.mkdir(parents=True)
    config = load_config(str(TTS_CONFIG))
    config.speakers_file = "/training/run/speaker_ids.json"
    config.save_json(str(model_dir / "config.json"))
    save_checkpoint(config, setup_model(config), str(model_dir), current_step=1, epoch=1)
    (model_dir / "speaker_ids.json").write_text("{}")

    _, config_path, _ = manager.download_model(MODEL_NAME)

    assert config_path == model_dir / "config.json"
    assert load_config(str(config_path)).speakers_file == str(model_dir / "speaker_ids.json")
