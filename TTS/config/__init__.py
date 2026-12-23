import json
import os
import re
from pathlib import Path
from typing import Any, Union, cast

import fsspec
import yaml
from coqpit import Coqpit

from TTS.config.shared_configs import BaseAudioConfig, BaseDatasetConfig, BaseTrainingConfig
from TTS.utils.generic_utils import find_module, is_hf_repo_id


def read_json_with_comments(json_path):
    """for backward compat."""
    # fallback to json
    with fsspec.open(json_path, "r", encoding="utf-8") as f:
        input_str = f.read()
    # handle comments but not urls with //
    input_str = re.sub(
        r"(\"(?:[^\"\\]|\\.)*\")|(/\*(?:.|[\\n\\r])*?\*/)|(//.*)", lambda m: m.group(1) or m.group(2) or "", input_str
    )
    return json.loads(input_str)


def register_config(model_name: str) -> type[BaseTrainingConfig]:
    """Find the right config for the given model name.

    Args:
        model_name (str): Model name.

    Raises:
        ModuleNotFoundError: No matching config for the model name.

    Returns:
        type[BaseTrainingConfig]: config class.
    """
    config_class = None
    config_name = model_name + "_config"

    # TODO: fix this
    if model_name == "xtts":
        from TTS.tts.configs.xtts_config import XttsConfig

        config_class = XttsConfig
    paths = ["TTS.tts.configs", "TTS.vocoder.configs", "TTS.encoder.configs", "TTS.vc.configs"]
    for path in paths:
        try:
            config_class = find_module(path, config_name)
            if not issubclass(config_class, BaseTrainingConfig):
                msg = f"{config_class} is not a subclass of BaseTrainingConfig."
                raise TypeError(msg)
        except ModuleNotFoundError:
            pass
    if config_class is None:
        raise ModuleNotFoundError(f" [!] Config for {model_name} cannot be found.")
    return config_class


def _process_model_name(config_dict: dict) -> str:
    """Format the model name as expected. It is a band-aid for the old `vocoder` model names.

    Args:
        config_dict (dict): A dictionary including the config fields.

    Returns:
        str: Formatted modelname.
    """
    model_name = config_dict["model"] if "model" in config_dict else config_dict["generator_model"]
    model_name = model_name.replace("_generator", "").replace("_discriminator", "")
    return model_name


def load_config(config_path: str | os.PathLike[Any]) -> BaseTrainingConfig:
    """Import `json` or `yaml` files as TTS configs. First, load the input file as a `dict` and check the model name
    to find the corresponding Config class. Then initialize the Config.

    Args:
        config_path (str): path to the config file.

    Raises:
        TypeError: given config file has an unknown type.

    Returns:
        Coqpit: TTS config object.
    """
    config_path = str(config_path)
    config_dict = {}
    ext = os.path.splitext(config_path)[1]
    if ext in (".yml", ".yaml"):
        with fsspec.open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    elif ext == ".json":
        try:
            with fsspec.open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            # backwards compat.
            data = read_json_with_comments(config_path)
    else:
        msg = f" [!] Unknown config file type {ext}"
        raise TypeError(msg)
    config_dict.update(data)
    model_name = _process_model_name(config_dict)
    config_class = register_config(model_name.lower())
    config = config_class(model=model_name)
    config.from_dict(config_dict)
    return config


def get_from_config_or_model_args(config: Coqpit, arg_name: str, def_val: Any = None) -> Any:
    """Get the given argument from `config.model_args` if exist or in `config`."""
    if getattr(config, "model_args", None) is not None and arg_name in config.model_args:
        return config.model_args[arg_name]
    if hasattr(config, arg_name):
        return config[arg_name]
    return def_val


# Config fields pointing to files that are distributed with a model, with their
# default file names in order of preference
_MODEL_FILE_FIELDS = {
    "audio.stats_path": ["scale_stats.npy"],
    "d_vector_file": ["speakers.pth", "speakers.json"],
    "speakers_file": ["speaker_ids.pth", "speaker_ids.json"],
    "language_ids_file": ["language_ids.json"],
    "speaker_encoder_model_path": ["model_se.pth.tar", "model_se.pth"],
    "speaker_encoder_config_path": ["config_se.json"],
}


def resolve_model_paths(config: Coqpit, model_dir: str | os.PathLike[Any]) -> bool:
    """Point file paths in the config to the files in the given model directory.

    Configs of pre-trained models usually contain paths from the machine they
    were trained on. For each field in `_MODEL_FILE_FIELDS`, both at the top
    level and in `model_args`, this looks for a file in `model_dir` with the
    file name of the configured path, and updates the field if one is found.
    Otherwise, if the configured path doesn't exist either, it looks for one of
    the default file names. The config is changed in place, nothing is written
    to disk.

    Training saves the speaker IDs as `speakers.pth`, which is also a common name
    for d-vector files. A file configured as `speakers_file` is therefore not used
    as `d_vector_file`, unless both fields have the same path.

    Args:
        config: Model config.
        model_dir: Directory containing the model files.

    Returns:
        True if any path in the config was changed.
    """
    model_dir = Path(model_dir)

    def _get(field_name: str) -> tuple[Coqpit | None, str]:
        """Return the (sub-)config containing the field, and the field's key."""
        keys = field_name.split(".")
        sub_conf = config
        for key in keys[:-1]:
            if not sub_conf.get(key):
                return None, keys[-1]
            sub_conf = sub_conf[key]
        if keys[-1] not in sub_conf:
            return None, keys[-1]
        return sub_conf, keys[-1]

    def _value(field_name: str) -> str | None:
        sub_conf, key = _get(field_name)
        value = sub_conf[key] if sub_conf is not None else None
        if isinstance(value, list):
            value = value[0] if value else None
        return value

    def _set_path(field_name: str, new_path: Path) -> bool:
        """Set the field to the new path if it differs from the current value."""
        sub_conf, key = _get(field_name)
        if sub_conf is None:
            return False
        current_value = sub_conf[key]
        is_list = isinstance(current_value, list)
        if is_list:
            current_value = current_value[0] if current_value else None
        if current_value and Path(current_value) == new_path:
            return False
        sub_conf[key] = [str(new_path)] if is_list else str(new_path)
        return True

    def _update_path(field_name: str, new_path: Path) -> bool:
        """Set the field (also in `model_args`) if the new path exists.

        Returns:
            True if the file exists, whether or not the config changed.
        """
        if not new_path.name or not new_path.is_file():
            return False
        nonlocal has_changes
        has_changes |= _set_path(field_name, new_path)
        if not field_name.startswith("audio."):
            has_changes |= _set_path(f"model_args.{field_name}", new_path)
        return True

    d_vector_paths = {_value("d_vector_file"), _value("model_args.d_vector_file")}
    speaker_id_paths = {_value("speakers_file"), _value("model_args.speakers_file")} - d_vector_paths
    speaker_id_names = {Path(path).name for path in speaker_id_paths if path}

    has_changes = False
    for field_name, default_names in _MODEL_FILE_FIELDS.items():
        configured_paths = [path for path in (_value(field_name), _value(f"model_args.{field_name}")) if path]
        if field_name == "speaker_encoder_model_path" and any(is_hf_repo_id(path) for path in configured_paths):
            # Downloaded from the Hugging Face Hub when needed
            continue
        candidates = [Path(path).name for path in configured_paths]
        if not any(Path(path).is_file() for path in configured_paths):
            candidates += default_names
        if field_name == "d_vector_file":
            candidates = [name for name in candidates if name not in speaker_id_names]
        for name in candidates:
            if name and _update_path(field_name, model_dir / name):
                break
    return has_changes
