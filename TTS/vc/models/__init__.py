import importlib
import logging
import re

from TTS.config.shared_configs import BaseTrainingConfig
from TTS.vc.models.base_vc import BaseVC

logger = logging.getLogger(__name__)


def get_model_class(config: BaseTrainingConfig) -> type[BaseVC]:
    """Return the voice conversion model class for the given config."""
    if config["model"].lower() == "freevc":
        return importlib.import_module("TTS.vc.models.freevc").FreeVC
    if config["model"].lower() == "knnvc":
        return importlib.import_module("TTS.vc.models.knnvc").KNNVC
    msg = f"Model {config.model} does not exist!"
    raise ValueError(msg)


def setup_model(config: BaseTrainingConfig) -> BaseVC:
    logger.info("Using model: %s", config.model)
    return get_model_class(config)(config)
