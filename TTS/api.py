"""Coqui TTS Python API."""

import logging
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn

from TTS.config import load_config
from TTS.utils.generic_utils import resolve_device
from TTS.utils.manage import ModelItem, ModelManager
from TTS.utils.sentence_splitters import BaseSentenceSplitter
from TTS.utils.synthesizer import Synthesizer

logger = logging.getLogger(__name__)

_GPU_REPLACEMENT = "`TTS(...).to('cuda')`"
_DEFAULT_VC_MODEL = "voice_conversion_models/multilingual/vctk/freevc24"


class TTS(nn.Module):
    """High-level Python interface to load and run 🐸TTS models.

    Pass a model name from :meth:`list_models` to download and load a released
    model, or ``model_path`` and ``config_path`` to load a local checkpoint.
    Models are loaded on the CPU; move them to another device like any PyTorch
    module, e.g. ``TTS(...).to("cuda")``.

    Example with a multi-speaker model:
        >>> from TTS.api import TTS
        >>> tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        >>> wav = tts.tts("This is a test! This is also a test!!", speaker=tts.speakers[0], language="en")
        >>> tts.tts_to_file(text="Hello world!", speaker=tts.speakers[0], language="en", file_path="output.wav")

    Example with a single-speaker model:
        >>> tts = TTS("tts_models/de/thorsten/tacotron2-DDC", progress_bar=False)
        >>> tts.tts_to_file(text="Ich bin eine Testnachricht.", file_path="output.wav")

    Example loading a model from a path:
        >>> tts = TTS(model_path="/path/to/checkpoint_100000.pth", config_path="/path/to/config.json")
        >>> tts.tts_to_file(text="Ich bin eine Testnachricht.", file_path="output.wav")

    Example voice cloning with YourTTS in English, French and Portuguese:
        >>> tts = TTS("tts_models/multilingual/multi-dataset/your_tts", progress_bar=False).to("cuda")
        >>> tts.tts_to_file("This is voice cloning.", speaker_wav="my/cloning/audio.wav", language="en", file_path="en.wav")
        >>> tts.tts_to_file("C'est le clonage de la voix.", speaker_wav="my/cloning/audio.wav", language="fr-fr", file_path="fr.wav")
        >>> tts.tts_to_file("Isso é clonagem de voz.", speaker_wav="my/cloning/audio.wav", language="pt-br", file_path="pt.wav")

    Example with Fairseq models (uses `ISO 639-3 language codes <https://dl.fbaipublicfiles.com/mms/tts/all-tts-languages.html>`_):
        >>> tts = TTS("tts_models/eng/fairseq/vits", progress_bar=False).to("cuda")
        >>> tts.tts_to_file("This is a test.", file_path="output.wav")

    Args:
        model_name (str): Name of a released model to load, see :meth:`list_models`.
            Defaults to ``""``, i.e. no model is loaded.
        model_path (str | None): Path to a local model checkpoint. Requires ``config_path``.
        config_path (str | None): Path to the config of the local model.
        vocoder_name (str | None): Name of a released vocoder to use instead of the model's default vocoder.
        vocoder_path (str | None): Path to a local vocoder checkpoint.
        vocoder_config_path (str | None): Path to the config of the local vocoder.
        encoder_path (str | None): Path to a speaker encoder checkpoint.
        encoder_config_path (str | None): Path to the speaker encoder config.
        speakers_file_path (str | None): Path to a JSON file with speaker IDs or embeddings
            for a local multi-speaker model.
        progress_bar (bool): Whether to show a progress bar while downloading a model. Defaults to True.
        gpu (bool): Deprecated, use ``TTS(...).to("cuda")`` instead.
        sentence_splitter: Sentence splitter backend (``"yasbd"``, ``"pysbd"``, ``"sentencex"``, ``"spacy"``)
            or a ``BaseSentenceSplitter`` subclass. Defaults to ``"yasbd"``.
    """

    def __init__(
        self,
        model_name: str = "",
        *,
        model_path: str | None = None,
        config_path: str | None = None,
        vocoder_name: str | None = None,
        vocoder_path: str | None = None,
        vocoder_config_path: str | None = None,
        encoder_path: str | None = None,
        encoder_config_path: str | None = None,
        speakers_file_path: str | None = None,
        progress_bar: bool = True,
        gpu: bool = False,
        sentence_splitter: str | type[BaseSentenceSplitter] = "yasbd",
    ) -> None:
        super().__init__()
        self.manager = ModelManager(progress_bar=progress_bar)
        self.config = load_config(config_path) if config_path else None
        self.synthesizer: Synthesizer | None = None
        self.voice_converter: Synthesizer | None = None
        self.model_name = ""
        self.voice_dir = None

        self.vocoder_path = vocoder_path
        self.vocoder_config_path = vocoder_config_path
        self.encoder_path = encoder_path
        self.encoder_config_path = encoder_config_path
        self.speakers_file_path = speakers_file_path
        self.sentence_splitter = sentence_splitter

        if model_name is not None and len(model_name) > 0:
            if "vocoder_models" in model_name:
                msg = (
                    f"Vocoder model '{model_name}' cannot be used as a standalone model. "
                    "Vocoder models can only be used together with a TTS model via the "
                    "`vocoder_name` parameter, e.g.:\n"
                    '  TTS(model_name="tts_models/de/thorsten/tacotron2-DDC", '
                    f'vocoder_name="{model_name}")'
                )
                raise ValueError(msg)
            self.voice_dir = self._get_voice_dir(model_name)
            self.load_model_by_name(model_name, vocoder_name)

        if model_path:
            self.load_tts_model_by_path(model_path, config_path)

        if device := resolve_device(None, use_cuda=gpu, arg_name="gpu", replacement=_GPU_REPLACEMENT):
            self.to(device)

    def _get_voice_dir(self, model_name: str) -> Path:
        """Return the directory for cached voices of a model loaded by name, next to its files."""
        voice_dir = self.manager.get_model_dir(model_name) / "voices"
        # TODO: Remove in v0.31. Moves voices from their location in v0.28 and v0.29
        old_voice_dir = self.manager.output_prefix / model_name / "voices"
        if old_voice_dir.is_dir() and not voice_dir.exists():
            try:
                voice_dir.parent.mkdir(parents=True, exist_ok=True)
                old_voice_dir.rename(voice_dir)
            except OSError as e:
                logger.warning("Could not move cached voices from %s to %s: %s", old_voice_dir, voice_dir, e)
                return voice_dir
            logger.info("Moved cached voices from %s to %s", old_voice_dir, voice_dir)
            # Remove the now empty parent directories of the old location
            for parent in old_voice_dir.parents:
                if parent == self.manager.output_prefix:
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break
        return voice_dir

    def _target_device(self) -> torch.device | None:
        """Return the device that a newly loaded model should be moved to.

        Models are loaded on CPU. If other models have already been loaded and
        moved to a device, new ones follow them there.
        """
        if (param := next(self.parameters(), None)) is not None:
            return param.device
        return None

    def _new_synthesizer(self, **kwargs: Any) -> Synthesizer:
        """Create a :class:`Synthesizer` on the device of the already loaded models."""
        synthesizer = Synthesizer(**kwargs)
        if (device := self._target_device()) is not None:
            synthesizer.to(device)
        return synthesizer

    @property
    def models(self) -> list[str]:
        """Names of all released TTS models."""
        return self.manager.list_tts_models()

    @property
    def is_multi_speaker(self) -> bool:
        """Whether the loaded model supports several speakers or voice cloning."""
        if self.synthesizer is not None:
            if self.synthesizer.tts_model.config.supports_cloning:
                return True
            if speaker_manager := getattr(self.synthesizer.tts_model, "speaker_manager", None):
                return speaker_manager.num_speakers > 1
        return False

    @property
    def is_multi_lingual(self) -> bool:
        """Whether the loaded model supports several languages."""
        # Not sure what sets this to None, but applied a fix to prevent crashing.
        if (
            isinstance(self.model_name, str)
            and "xtts" in self.model_name
            or self.config
            and ("xtts" in self.config.model or "languages" in self.config and len(self.config.languages) > 1)
        ):
            return True
        if self.synthesizer is not None and self.synthesizer.tts_model is not None:
            return self.synthesizer.tts_model.language_manager.num_languages > 1
        return False

    @property
    def speakers(self) -> list[str] | None:
        """Names of the available speakers, or None for single-speaker models.

        For models that support voice cloning, this includes the cached cloned voices.
        """
        if not self.is_multi_speaker:
            return None
        speakers = []
        if self.synthesizer.tts_model.config.supports_cloning:
            speakers.extend(self.synthesizer.tts_model.get_voices(self.synthesizer.voice_dir).keys())
        if self.synthesizer.tts_model.speaker_manager is not None:
            speakers.extend(self.synthesizer.tts_model.speaker_manager.speaker_names)
        return speakers

    @property
    def languages(self) -> list[str] | None:
        """Codes of the supported languages, or None for single-language models."""
        if not self.is_multi_lingual:
            return None
        return self.synthesizer.tts_model.language_manager.language_names

    @staticmethod
    def list_models() -> list[str]:
        """Return the names of all released models (TTS, vocoder and voice conversion)."""
        return ModelManager(progress_bar=False).list_models()

    def download_model_by_name(
        self, model_name: str, vocoder_name: str | None = None
    ) -> tuple[Path, Path | None, Path | None, Path | None]:
        """Download a released model and its vocoder, if it needs one.

        Args:
            model_name (str): Name of the model to download.
            vocoder_name (str | None): Name of the vocoder to download. Defaults to the model's default vocoder.

        Returns:
            Paths to the model checkpoint, model config, vocoder checkpoint and vocoder config.
            The vocoder paths are None if the model doesn't need a separate vocoder.
        """
        model_path, config_path, model_item = self.manager.download_model(model_name)
        vocoder_path, vocoder_config_path = self._download_vocoder(model_item, vocoder_name)
        return model_path, config_path, vocoder_path, vocoder_config_path

    def _download_vocoder(
        self, model_item: ModelItem, vocoder_name: str | None = None
    ) -> tuple[Path | None, Path | None]:
        """Download the vocoder for the given model, if it needs one."""
        if (default_vocoder := model_item.get("default_vocoder")) is None:
            return None, None
        if vocoder_name is None:
            vocoder_name = default_vocoder
        # A local vocoder model will take precedence if already specified in __init__
        if (
            model_item["model_type"] == "tts_models"
            and self.vocoder_path is not None
            and self.vocoder_config_path is not None
        ):
            return Path(self.vocoder_path), Path(self.vocoder_config_path)
        vocoder_path, vocoder_config_path, _ = self.manager.download_model(vocoder_name)
        return vocoder_path, vocoder_config_path

    def load_model_by_name(self, model_name: str, vocoder_name: str | None = None) -> Synthesizer:
        """Download and load a released TTS or voice conversion model by name.

        TTS models are stored in :attr:`synthesizer`, voice conversion models in
        :attr:`voice_converter`. Models follow the device of already loaded models.

        Args:
            model_name (str): Model name to load. See :meth:`list_models`.
            vocoder_name (str | None): Name of the vocoder to use instead of the model's default vocoder.

        Returns:
            The loaded model.
        """
        model = self.manager.load_model(model_name)
        vocoder_path, vocoder_config_path = self._download_vocoder(
            self.manager.get_model_item(model_name), vocoder_name
        )
        common_args: dict[str, Any] = {
            "vocoder_checkpoint": vocoder_path,
            "vocoder_config": vocoder_config_path,
            "voice_dir": self.voice_dir,
            "sentence_splitter": self.sentence_splitter,
        }
        # Model names have the form `<model_type>/<language>/<dataset>/<model>`
        if model_name.startswith("voice_conversion_models/"):
            self.voice_converter = self._new_synthesizer(vc_model=model, **common_args)
            return self.voice_converter
        self.model_name = model_name
        self.synthesizer = self._new_synthesizer(
            tts_model=model,
            encoder_checkpoint=self.encoder_path,
            encoder_config=self.encoder_config_path,
            **common_args,
        )
        return self.synthesizer

    def load_tts_model_by_path(
        self, model_path: str | os.PathLike[Any], config_path: str | os.PathLike[Any] | None
    ) -> Synthesizer:
        """Load a TTS model from a path.

        The vocoder, speaker encoder and speakers file passed to the constructor are used.

        Args:
            model_path (str | os.PathLike): Path to the model checkpoint.
            config_path (str | os.PathLike | None): Path to the model config.

        Returns:
            The loaded model.
        """
        self.synthesizer = self._new_synthesizer(
            tts_checkpoint=model_path,
            tts_config_path=config_path,
            tts_speakers_file=self.speakers_file_path,
            vocoder_checkpoint=self.vocoder_path,
            vocoder_config=self.vocoder_config_path,
            encoder_checkpoint=self.encoder_path,
            encoder_config=self.encoder_config_path,
            sentence_splitter=self.sentence_splitter,
        )
        self.voice_dir = self.synthesizer.voice_dir
        return self.synthesizer

    def _get_voice_converter(self) -> Synthesizer:
        """Return the loaded voice conversion model, loading the default one if needed."""
        return self.voice_converter or self.load_model_by_name(_DEFAULT_VC_MODEL)

    def _check_arguments(
        self,
        speaker: str | None = None,
        language: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        **kwargs,
    ) -> None:
        """Check if the arguments are valid for the model."""
        # check for the coqui tts models
        if self.is_multi_lingual and language is None:
            raise ValueError("Model is multi-lingual but no `language` is provided.")
        if not self.is_multi_speaker and speaker is not None:
            raise ValueError("Model is not multi-speaker but `speaker` is provided.")
        if not self.is_multi_lingual and language is not None:
            raise ValueError("Model is not multi-lingual but `language` is provided.")

    def tts(
        self,
        text: str,
        speaker: str | None = None,
        language: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        split_sentences: bool = True,
        **kwargs,
    ):
        """Convert text to speech.

        Args:
            text (str):
                Input text to synthesize.
            speaker (str, optional):
                Speaker name for multi-speaker. You can check whether loaded model is multi-speaker by
                `tts.is_multi_speaker` and list speakers by `tts.speakers`. Defaults to None.
            language (str, optional):
                Language code for multi-lingual models. You can check whether loaded model is multi-lingual
                `tts.is_multi_lingual` and list available languages by `tts.languages`. Defaults to None.
            speaker_wav (str, optional):
                Path to a reference wav file to use for voice cloning with supporting models like YourTTS.
                Defaults to None.
            split_sentences (bool, optional):
                Split text into sentences, synthesize them separately and concatenate the file audio.
                Setting it False uses more VRAM and possibly hit model specific text length or VRAM limits. Only
                applicable to the 🐸TTS models. Defaults to True.
            **kwargs (optional):
                Additional arguments for the model. Pass ``return_dict=True`` to get a dictionary
                with the waveform, the text and sentence timestamps instead, see
                :meth:`TTS.utils.synthesizer.Synthesizer.tts`.

        Returns:
            The waveform as a list of samples.
        """
        if self.synthesizer is None:
            msg = "The selected model does not support speech synthesis."
            raise RuntimeError(msg)
        self._check_arguments(speaker=speaker, language=language, speaker_wav=speaker_wav, **kwargs)
        wav = self.synthesizer.tts(
            text=text,
            speaker_name=speaker,
            language_name=language,
            speaker_wav=speaker_wav,
            split_sentences=split_sentences,
            **kwargs,
        )
        return wav

    def tts_to_file(
        self,
        text: str,
        speaker: str | None = None,
        language: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        pipe_out=None,
        file_path: str = "output.wav",
        split_sentences: bool = True,
        **kwargs,
    ) -> str:
        """Convert text to speech.

        Args:
            text (str):
                Input text to synthesize.
            speaker (str, optional):
                Speaker name for multi-speaker. You can check whether loaded model is multi-speaker by
                `tts.is_multi_speaker` and list speakers by `tts.speakers`. Defaults to None.
            language (str, optional):
                Language code for multi-lingual models. You can check whether loaded model is multi-lingual
                `tts.is_multi_lingual` and list available languages by `tts.languages`. Defaults to None.
            speaker_wav (str, optional):
                Path to a reference wav file to use for voice cloning with supporting models like YourTTS.
                Defaults to None.
            pipe_out (BytesIO, optional):
                Flag to stdout the generated TTS wav file for shell pipe.
            file_path (str, optional):
                Output file path. Defaults to "output.wav".
            split_sentences (bool, optional):
                Split text into sentences, synthesize them separately and concatenate the file audio.
                Setting it False uses more VRAM and possibly hit model specific text length or VRAM limits. Only
                applicable to the 🐸TTS models. Defaults to True.
            **kwargs (optional):
                Additional arguments for the model.
        """
        self._check_arguments(speaker=speaker, language=language, speaker_wav=speaker_wav, **kwargs)

        wav = self.tts(
            text=text,
            speaker=speaker,
            language=language,
            speaker_wav=speaker_wav,
            split_sentences=split_sentences,
            **kwargs,
        )
        self.synthesizer.save_wav(wav=wav, path=file_path, pipe_out=pipe_out)
        return file_path

    def voice_conversion(
        self,
        source_wav: str | os.PathLike[Any],
        target_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        *,
        speaker: str | None = None,
        voice_dir: str | os.PathLike[Any] | None = None,
        source_speaker: str | None = None,
        **kwargs,
    ):
        """Convert source wav to target speaker.

        Target speaker voices can be cached by assigning a ``speaker`` argument
        for later reuse without ``target_wav``.

        Args:
            source_wav:
                Path to the source wav file.
            target_wav:
                Path(s) to the target wav file(s).
            speaker:
                Custom target speaker ID to cache the cloned voice.
            voice_dir:
                Cache folder for cloned voices.
            source_speaker:
                Source speaker ID. Only needed for embedding-based models like Vits.
            **kwargs:
                Additional arguments for the model.
        """
        if self.voice_converter is not None:
            return self.voice_converter.voice_conversion(
                source_wav=source_wav, target_wav=target_wav, speaker_id=speaker, voice_dir=voice_dir, **kwargs
            )
        if self.synthesizer is not None and hasattr(self.synthesizer.tts_model, "voice_conversion"):
            return self.synthesizer.tts(
                source_wav=source_wav,
                source_speaker_name=source_speaker,
                speaker_wav=target_wav,
                speaker_name=speaker,
                voice_dir=voice_dir,
                **kwargs,
            )
        msg = "The selected model does not support voice conversion."
        raise RuntimeError(msg)

    def voice_conversion_to_file(
        self,
        source_wav: str | os.PathLike[Any],
        target_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        *,
        file_path: str = "output.wav",
        speaker: str | None = None,
        voice_dir: str | os.PathLike[Any] | None = None,
        source_speaker: str | None = None,
        pipe_out=None,
        **kwargs,
    ) -> str:
        """Convert source wav to target speaker.

        Target speaker voices can be cached by assigning a ``speaker`` argument
        for later reuse without ``target_wav``.

        Args:
            source_wav:
                Path to the source wav file.
            target_wav:
                Path to the target wav file.
            file_path:
                Output file path. Defaults to "output.wav".
            speaker:
                Custom speaker ID to cache the cloned voice.
            voice_dir:
                Cache folder for cloned voices.
            source_speaker:
                Source speaker ID. Only needed for embedding-based models like Vits.
            pipe_out (BytesIO, optional):
                Flag to stdout the generated TTS wav file for shell pipe.
            **kwargs:
                Additional arguments for the model.
        """
        wav = self.voice_conversion(
            source_wav=source_wav,
            target_wav=target_wav,
            speaker=speaker,
            voice_dir=voice_dir,
            source_speaker=source_speaker,
            **kwargs,
        )
        if self.voice_converter is not None:
            self.voice_converter.save_wav(wav=wav, path=file_path, pipe_out=pipe_out)
        else:
            self.synthesizer.save_wav(wav=wav, path=file_path, pipe_out=pipe_out)
        return file_path

    def tts_with_vc(
        self,
        text: str,
        *,
        language: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]],
        speaker: str | None = None,
        split_sentences: bool = True,
    ):
        """Convert text to speech with voice conversion.

        It combines tts with voice conversion to fake voice cloning.

        - Convert text to speech with tts.
        - Convert the output wav to target speaker with voice conversion.

        Args:
            text (str):
                Input text to synthesize.
            language (str, optional):
                Language code for multi-lingual models. You can check whether loaded model is multi-lingual
                `tts.is_multi_lingual` and list available languages by `tts.languages`. Defaults to None.
            speaker_wav (str, optional):
                Path to a reference wav file to use for voice cloning with supporting models like YourTTS.
                Defaults to None.
            speaker (str, optional):
                Speaker name for multi-speaker. You can check whether loaded model is multi-speaker by
                `tts.is_multi_speaker` and list speakers by `tts.speakers`. Defaults to None.
            split_sentences (bool, optional):
                Split text into sentences, synthesize them separately and concatenate the file audio.
                Setting it False uses more VRAM and possibly hit model specific text length or VRAM limits. Only
                applicable to the 🐸TTS models. Defaults to True.
        """
        if self.synthesizer.tts_model.config.supports_cloning:
            warnings.warn(
                "This TTS model directly supports voice cloning, for better quality call it with "
                "tts/tts_to_file(..., speaker_wav=...) instead."
            )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            # Lazy code... save it to a temp file to resample it while reading it for VC
            tts_wav = str(Path(tmp_dir) / "tts.wav")
            self.tts_to_file(
                text=text, speaker=speaker, language=language, file_path=tts_wav, split_sentences=split_sentences
            )
            wav = self._get_voice_converter().voice_conversion(source_wav=tts_wav, target_wav=speaker_wav)
        return wav

    def tts_with_vc_to_file(
        self,
        text: str,
        *,
        language: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]],
        file_path: str = "output.wav",
        speaker: str | None = None,
        split_sentences: bool = True,
        pipe_out=None,
    ) -> str:
        """Convert text to speech with voice conversion and save to file.

        Check `tts_with_vc` for more details.

        Args:
            text (str):
                Input text to synthesize.
            language (str, optional):
                Language code for multi-lingual models. You can check whether loaded model is multi-lingual
                `tts.is_multi_lingual` and list available languages by `tts.languages`. Defaults to None.
            speaker_wav (str, optional):
                Path to a reference wav file to use for voice cloning with supporting models like YourTTS.
                Defaults to None.
            file_path (str, optional):
                Output file path. Defaults to "output.wav".
            speaker (str, optional):
                Speaker name for multi-speaker. You can check whether loaded model is multi-speaker by
                `tts.is_multi_speaker` and list speakers by `tts.speakers`. Defaults to None.
            split_sentences (bool, optional):
                Split text into sentences, synthesize them separately and concatenate the file audio.
                Setting it False uses more VRAM and possibly hit model specific text length or VRAM limits. Only
                applicable to the 🐸TTS models. Defaults to True.
            pipe_out (BytesIO, optional):
                Flag to stdout the generated TTS wav file for shell pipe.
        """
        wav = self.tts_with_vc(
            text=text, language=language, speaker_wav=speaker_wav, speaker=speaker, split_sentences=split_sentences
        )
        self._get_voice_converter().save_wav(wav=wav, path=file_path, pipe_out=pipe_out)
        return file_path
