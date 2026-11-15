"""The Synthesizer class provides an inference API for TTS and voice conversion models."""

import logging
import os
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

from TTS.config import load_config
from TTS.tts.models import get_model_class as get_tts_model_class
from TTS.tts.models.vits import Vits
from TTS.tts.utils.languages import normalize_language
from TTS.utils.audio import AudioProcessor
from TTS.utils.audio.numpy_transforms import save_wav
from TTS.utils.generic_utils import optional_to_str, resolve_device
from TTS.utils.sentence_splitters import SENTENCE_SPLITTERS, BaseSentenceSplitter
from TTS.vc.models import get_model_class as get_vc_model_class
from TTS.vc.models.openvoice import OpenVoice
from TTS.vocoder.models import setup_model as setup_vocoder_model
from TTS.vocoder.utils.generic_utils import interpolate_vocoder_input

if TYPE_CHECKING:
    from TTS.tts.models.base_tts import BaseTTS
    from TTS.vc.models.base_vc import BaseVC
    from TTS.vocoder.models.base_vocoder import BaseVocoder


logger = logging.getLogger(__name__)


PAD_SILENCE_SAMPLES = 10000


def _is_in_hf_cache(path: Path) -> bool:
    """Check whether the path is inside the Hugging Face cache, which is managed by `huggingface_hub`."""
    from huggingface_hub import constants

    return path.resolve().is_relative_to(Path(constants.HF_HUB_CACHE).resolve())


def _warn_path_loading_deprecated(model: str) -> None:
    warnings.warn(
        f"Loading {model} models in their original format from a path in the Synthesizer is deprecated and will "
        "be removed soon. Use `TTS(model_name)`, or load the model with `ModelManager().load_model(model_name)` "
        "and pass it as `Synthesizer(tts_model=...)`/`Synthesizer(vc_model=...)`.",
        UserWarning,
        stacklevel=3,
    )


class Synthesizer(nn.Module):
    """Inference API for TTS and voice conversion models."""

    def __init__(
        self,
        *,
        tts_checkpoint: str | os.PathLike[Any] | None = None,
        tts_config_path: str | os.PathLike[Any] | None = None,
        tts_speakers_file: str | os.PathLike[Any] | None = None,
        vocoder_checkpoint: str | os.PathLike[Any] | None = None,
        vocoder_config: str | os.PathLike[Any] | None = None,
        encoder_checkpoint: str | os.PathLike[Any] | None = None,
        encoder_config: str | os.PathLike[Any] | None = None,
        vc_checkpoint: str | os.PathLike[Any] | None = None,
        vc_config: str | os.PathLike[Any] | None = None,
        voice_dir: str | os.PathLike[Any] | None = None,
        tts_model: "BaseTTS | None" = None,
        vc_model: "BaseVC | None" = None,
        use_cuda: bool = False,
        sentence_splitter: str | type[BaseSentenceSplitter] = "yasbd",
    ) -> None:
        """General 🐸 TTS interface for inference.

        It takes a TTS and a vocoder model and synthesizes speech from the provided text.

        The text is divided into a list of sentences and synthesizes
        speech on each sentence separately.

        If you have certain special characters in your text, you need to handle
        them before providing the text to Synthesizer.

        TODO: set the segmenter based on the source language

        Args:
            tts_checkpoint (str, optional): path to the tts model file.
            tts_config_path (str, optional): path to the tts config file.
            vocoder_checkpoint (str, optional): path to the vocoder model file. Defaults to None.
            vocoder_config (str, optional): path to the vocoder config file. Defaults to None.
            encoder_checkpoint (str, optional): path to the speaker encoder model file. Defaults to `""`,
            encoder_config (str, optional): path to the speaker encoder config file. Defaults to `""`,
            vc_checkpoint (str, optional): path to the voice conversion model file. Defaults to `""`,
            vc_config (str, optional): path to the voice conversion config file. Defaults to `""`,
            voice_dir (str, optional): directory for cached voices of voice cloning models.
                Defaults to `voices/` in the checkpoint directory, unless the checkpoint is in the
                Hugging Face cache or the model is passed directly. Then voices are not cached.
            tts_model (BaseTTS, optional): already loaded TTS model, used instead of `tts_checkpoint`.
            vc_model (BaseVC, optional): already loaded voice conversion model, used instead of `vc_checkpoint`.
            use_cuda (bool, optional): DEPRECATED, use `synthesizer.to("cuda")` instead.
            sentence_splitter (str | type[BaseSentenceSplitter], optional): sentence splitter backend
                (`"yasbd"`, `"pysbd"`, `"sentencex"`, `"spacy"`) or a `BaseSentenceSplitter` subclass,
                which is instantiated once per model language. Defaults to `"yasbd"`.

        """
        super().__init__()
        self.tts_checkpoint = Path(optional_to_str(tts_checkpoint))
        # If None, it is inferred from the checkpoint directory in `_load_tts()`
        self.tts_config_path = Path(tts_config_path) if tts_config_path else None
        self.tts_speakers_file = optional_to_str(tts_speakers_file)
        self.vocoder_checkpoint = optional_to_str(vocoder_checkpoint)
        self.vocoder_config = optional_to_str(vocoder_config)
        self.encoder_checkpoint = optional_to_str(encoder_checkpoint)
        self.encoder_config = optional_to_str(encoder_config)
        self.vc_checkpoint = optional_to_str(vc_checkpoint)
        self.vc_config = optional_to_str(vc_config)

        self.tts_model: BaseTTS | None = None
        self.vocoder_model: BaseVocoder | None = None
        self.vc_model: BaseVC | None = None

        checkpoint_dir = None
        if tts_model is not None:
            self._set_tts_model(tts_model)
        elif tts_checkpoint:
            # TODO: Remove deprecated loading of external models by path
            if "fairseq" in str(self.tts_checkpoint):
                _warn_path_loading_deprecated("fairseq")
                model = Vits.from_fairseq(self.tts_checkpoint)
            elif "StyleTTS2" in str(self.tts_checkpoint):
                from TTS.tts.models.styletts2 import StyleTTS2

                _warn_path_loading_deprecated("StyleTTS2")
                model = StyleTTS2.from_original(self.tts_checkpoint)
            else:
                model = self._load_tts(self.tts_checkpoint, Path(tts_config_path) if tts_config_path else None)
            self._set_tts_model(model)
            checkpoint_dir = self.tts_checkpoint if self.tts_checkpoint.is_dir() else self.tts_checkpoint.parent

        if vc_model is not None:
            self._set_vc_model(vc_model)
        elif vc_checkpoint:
            if "OpenVoice" in self.vc_checkpoint:
                _warn_path_loading_deprecated("OpenVoice")
                model = OpenVoice.from_original(self.vc_checkpoint)
            else:
                model = self._load_vc(self.vc_checkpoint, self.vc_config)
            self._set_vc_model(model)
            vc_checkpoint_path = Path(self.vc_checkpoint)
            checkpoint_dir = vc_checkpoint_path if vc_checkpoint_path.is_dir() else vc_checkpoint_path.parent

        if vocoder_checkpoint:
            self._load_vocoder(self.vocoder_checkpoint, self.vocoder_config)

        if self.tts_model is None and self.vc_model is None:
            msg = "Need to initialize a TTS or VC model via tts_model/tts_checkpoint or vc_model/vc_checkpoint"
            raise RuntimeError(msg)
        self.voice_dir: Path | None = None
        if voice_dir is not None:
            self.voice_dir = Path(voice_dir)
        elif checkpoint_dir is not None and not _is_in_hf_cache(checkpoint_dir):
            self.voice_dir = checkpoint_dir / "voices"
        elif self.vc_model is not None or self.tts_model.config.supports_cloning:
            logger.info("Cloned voices are not cached because no `voice_dir` was specified.")
        self.sentence_splitter = sentence_splitter

        if device := resolve_device(None, use_cuda=use_cuda, replacement="`Synthesizer(...).to('cuda')`"):
            self.to(device)

    @property
    def sentence_splitter(self) -> str | type[BaseSentenceSplitter]:
        return self._sentence_splitter

    @sentence_splitter.setter
    def sentence_splitter(self, value: str | type[BaseSentenceSplitter]) -> None:
        if isinstance(value, str) and value in SENTENCE_SPLITTERS:
            splitter_cls = SENTENCE_SPLITTERS[value]
        elif isinstance(value, type) and issubclass(value, BaseSentenceSplitter):
            splitter_cls = value
        else:
            msg = f"Unsupported sentence splitter: {value!r}"
            raise ValueError(msg)
        splitters: dict[str, BaseSentenceSplitter] = {}
        if self.tts_model is not None:
            for language in self.tts_model.language_manager.language_names:
                splitters[language] = splitter_cls(normalize_language(language) or "en")
            logger.info("Sentence splitter initialized: %s", value)
        # Only update once all splitters were created, so that errors leave the previous ones intact
        self.splitters = splitters
        self._sentence_splitter = value

    def _load_vc(self, vc_checkpoint: str, vc_config_path: str) -> "BaseVC":
        """Load a voice conversion model in Coqui format.

        Args:
            vc_checkpoint (str): path to the model checkpoint.
            vc_config_path (str): path to the model config file.

        """
        config = load_config(vc_config_path)
        return get_vc_model_class(config).from_pretrained(vc_checkpoint, vc_config_path)

    def _load_tts(self, tts_checkpoint: Path, tts_config_path: Path | None = None) -> "BaseTTS":
        """Load a TTS model in Coqui format.

        Args:
            tts_checkpoint: Path to checkpoint file or directory.
            tts_config_path: Path to config.json. If None, inferred from checkpoint directory.

        """
        checkpoint_dir = tts_checkpoint if tts_checkpoint.is_dir() else tts_checkpoint.parent
        if tts_config_path is None:
            tts_config_path = checkpoint_dir / "config.json"
        config = load_config(tts_config_path)
        if config.get("use_phonemes", False) and config.get("phonemizer") is None:
            msg = "Phonemizer is not defined in the TTS config."
            raise ValueError(msg)
        return get_tts_model_class(config).from_pretrained(tts_checkpoint, tts_config_path)

    def _set_tts_model(self, model: "BaseTTS") -> None:
        """Use the given TTS model, initializing its speaker encoder if needed."""
        self.tts_model = model
        self.tts_config = model.config
        self.output_sample_rate = self.tts_config.audio.get("output_sample_rate", self.tts_config.audio["sample_rate"])

        model_args = self.tts_config.get("model_args")
        if not self.encoder_checkpoint and model_args is not None and model_args.get("speaker_encoder_config_path"):
            self.encoder_checkpoint = model_args.speaker_encoder_model_path
            self.encoder_config = model_args.speaker_encoder_config_path

        if self.encoder_checkpoint and model.speaker_manager is not None:
            model.speaker_manager.init_encoder(self.encoder_checkpoint, self.encoder_config)
            model._register_speaker_encoder()

    def _set_vc_model(self, model: "BaseVC") -> None:
        """Use the given voice conversion model."""
        self.vc_model = model
        self.vc_config = model.config
        self.output_sample_rate = self.vc_config.audio.get(
            "output_sample_rate", self.vc_config.audio.get("sample_rate", None)
        )

    def _load_vocoder(self, model_file: str, model_config: str) -> None:
        """Load the vocoder model.

        1. Load the vocoder config.
        2. Init the AudioProcessor for the vocoder.
        3. Init the vocoder model from the config.

        Args:
            model_file (str): path to the model checkpoint.
            model_config (str): path to the model config file.

        """
        self.vocoder_config = load_config(model_config)
        self.output_sample_rate = self.vocoder_config.audio["sample_rate"]
        self.vocoder_ap = AudioProcessor(self.vocoder_config.audio)
        self.vocoder_model = setup_vocoder_model(self.vocoder_config)
        self.vocoder_model.load_checkpoint(self.vocoder_config, model_file, eval=True)

    def _run_vocoder(
        self,
        mel_postnet_spec: torch.Tensor,
        vocoder_device: str | torch.device,
    ) -> torch.Tensor:
        """Run the vocoder model on mel spectrogram output.

        Args:
            mel_postnet_spec: Mel spectrogram tensor from TTS model.
            vocoder_device: Device to run vocoder on.

        Returns:
            Waveform as numpy array.

        """
        mel_postnet_spec = mel_postnet_spec.detach().cpu().numpy()
        # denormalize tts output based on tts audio config
        mel_postnet_spec = self.tts_model.ap.denormalize(mel_postnet_spec.T).T
        # renormalize spectrogram based on vocoder config
        vocoder_input = self.vocoder_ap.normalize(mel_postnet_spec.T)
        # compute scale factor for possible sample rate mismatch
        scale_factor = [
            1,
            self.vocoder_config["audio"]["sample_rate"] / self.tts_model.ap.sample_rate,
        ]
        if scale_factor[1] != 1:
            logger.info("Interpolating TTS model output.")
            vocoder_input = interpolate_vocoder_input(scale_factor, vocoder_input)
        else:
            vocoder_input = torch.tensor(vocoder_input).unsqueeze(0)
        return self.vocoder_model.inference(vocoder_input.to(vocoder_device))

    def split_into_sentences(self, text: str, language: str | None = None) -> list[str]:
        """Split given text into sentences.

        Args:
            text: input text in string format.
            language: language of the text for language-dependent splitting.

        Returns:
            List[str]: list of sentences.

        """
        if language is None:
            language = self.tts_model.language_manager.language_names[0]
        logger.info("Splitting into sentences (language: %s).", language)
        return self.splitters[language].segment(text)

    def save_wav(self, wav: list[int] | torch.Tensor | np.ndarray, path: str, pipe_out=None) -> None:
        """Save the waveform as a file.

        Args:
            wav (List[int]): waveform as a list of values.
            path (str): output path to save the waveform.
            pipe_out (BytesIO, optional): Flag to stdout the generated TTS wav file for shell pipe.

        """
        # if tensor convert to numpy
        if isinstance(wav, torch.Tensor):
            wav = wav.cpu().numpy()
        if isinstance(wav, list):
            wav = np.array(wav)
        save_wav(wav=wav, path=path, sample_rate=self.output_sample_rate, pipe_out=pipe_out)

    def voice_conversion(
        self,
        source_wav: str,
        target_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        *,
        speaker_id: str | None = None,
        voice_dir: str | os.PathLike[Any] | None = None,
        **kwargs: Any,
    ) -> list[int]:
        """Run a voice conversion model."""
        start_time = time.time()
        if self.vc_model is None:
            msg = "Voice conversion model not loaded"
            raise RuntimeError(msg)
        if target_wav is None and speaker_id is None:
            msg = "Need to specify at least one of `target_wav` and `speaker_id`"
            raise RuntimeError(msg)

        voice_dir = Path(voice_dir) if voice_dir is not None else self.voice_dir
        if target_wav is not None and not isinstance(target_wav, list):
            target_wav = [target_wav]
        output = self.vc_model.voice_conversion(
            source_wav, target_wav, speaker_id=speaker_id, voice_dir=voice_dir, **kwargs
        )
        if self.vocoder_model is not None:
            output = self.vocoder_model.inference(output)

        output = output.squeeze()
        process_time = time.time() - start_time
        audio_time = len(output) / self.output_sample_rate
        logger.info("Processing time: %.3f", process_time)
        logger.info("Real-time factor: %.3f", process_time / audio_time)
        return output

    def tts(
        self,
        text: str = "",
        speaker_name: str | None = "",
        language_name: str | None = None,
        speaker_wav: str | os.PathLike[Any] | list[str | os.PathLike[Any]] | None = None,
        style_wav=None,
        style_text=None,
        source_wav=None,
        source_speaker_name=None,
        *,
        split_sentences: bool = True,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> list[int] | dict[str, Any]:
        """🐸 TTS magic. Run all the models and generate speech.

        Args:
            text (str): input text.
            speaker_name (str, optional): speaker id for multi-speaker models. Defaults to "".
            language_name (str, optional): language id for multi-language models. Defaults to "".
            speaker_wav (Union[str, List[str]], optional): path to the speaker wav for voice cloning. Defaults to None.
            style_wav ([type], optional): style waveform for GST. Defaults to None.
            style_text ([type], optional): transcription of style_wav for Capacitron. Defaults to None.
            source_wav ([type], optional): source waveform for voice conversion. Defaults to None.
            source_speaker_name ([type], optional): speaker id of source waveform. Defaults to None.
            split_sentences (bool, optional): split the input text into sentences. Defaults to True.
            return_dict (bool, optional): return additional outputs as a dictionary. Defaults to False.
            **kwargs: additional arguments to pass to the TTS model.

        Returns:
            List[int]: [description]

        """
        if self.tts_model is None:
            msg = "Text-to-speech model not loaded"
            raise RuntimeError(msg)
        start_time = time.time()
        segments = []
        current_time = 0.0
        wavs = []

        if not text and not speaker_wav and not speaker_name:
            msg = (
                "You need to define at least either `text` (for synthesis) or a "
                "`speaker_wav` or cached `speaker` name (for voice conversion) to use the Coqui TTS API."
            )
            raise ValueError(msg)

        if text:
            sens = [text]
            if split_sentences:
                sens = self.split_into_sentences(text, language_name)
            logger.info("Input: %s", sens)

        voice_dir = Path(d) if (d := kwargs.pop("voice_dir", None)) is not None else self.voice_dir
        vocoder_device = "cpu"
        use_gl = self.vocoder_model is None
        if not use_gl:
            vocoder_device = next(self.vocoder_model.parameters()).device

        if not source_wav:  # not voice conversion
            for sen in sens:
                outputs = self.tts_model.synthesize(
                    text=sen,
                    speaker=speaker_name,
                    voice_dir=voice_dir,
                    speaker_wav=speaker_wav,
                    language=language_name,
                    use_griffin_lim=use_gl,
                    **kwargs,
                )
                if use_gl:
                    waveform = outputs["wav"]
                else:
                    waveform = self._run_vocoder(outputs["outputs"]["model_outputs"][0], vocoder_device)
                if isinstance(waveform, torch.Tensor):
                    waveform = waveform.cpu().numpy()
                waveform = waveform.squeeze()

                # trim silence
                if self.tts_config.audio.get("do_trim_silence"):
                    waveform = waveform[: self.tts_model.ap.find_endpoint(waveform)]

                wavs += list(waveform)
                wavs += [0] * PAD_SILENCE_SAMPLES

                if return_dict:
                    wav_duration_sec = len(waveform) / self.output_sample_rate
                    segment = {
                        "id": len(segments),
                        "start": current_time,
                        "end": current_time + wav_duration_sec,
                        "text": sen,
                    }
                    segments.append(segment)
                    current_time += wav_duration_sec
                    current_time += PAD_SILENCE_SAMPLES / self.output_sample_rate

        else:
            outputs = self.tts_model.voice_conversion(
                source_wav, speaker_wav, source_speaker=source_speaker_name, speaker=speaker_name, voice_dir=voice_dir
            )
            wavs = outputs if use_gl else self._run_vocoder(outputs[0], vocoder_device)
            if isinstance(wavs, torch.Tensor):
                wavs = wavs.cpu().numpy()
            wavs = wavs.squeeze()

        # compute stats
        process_time = time.time() - start_time
        audio_time = len(wavs) / self.output_sample_rate
        logger.info("Processing time: %.3f", process_time)
        logger.info("Real-time factor: %.3f", process_time / audio_time)
        if return_dict:
            return {"wav": wavs, "text": text, "segments": segments}
        return wavs
