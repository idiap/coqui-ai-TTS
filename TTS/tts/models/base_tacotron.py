import copy
import logging
from abc import abstractmethod
from typing import Any, Generic, TypeVar

import torch
from coqpit import Coqpit
from torch import nn
from trainer.io import load_fsspec
from trainer.trainer_utils import get_optimizer, get_scheduler

from TTS.tts.configs.shared_configs import CapacitronVAEConfig, GSTConfig
from TTS.tts.configs.tacotron_config import TacotronConfig
from TTS.tts.layers.losses import TacotronLoss
from TTS.tts.layers.tacotron.capacitron_layers import CapacitronVAE
from TTS.tts.layers.tacotron.gst_layers import GST
from TTS.tts.layers.tacotron.tacotron import Decoder as TacotronDecoder
from TTS.tts.layers.tacotron.tacotron2 import Decoder as Tacotron2Decoder
from TTS.tts.models.base_tts import BaseTTS
from TTS.tts.utils.helpers import sequence_mask
from TTS.utils.capacitron_optimizer import CapacitronOptimizer
from TTS.utils.training import gradual_training_scheduler

logger = logging.getLogger(__name__)

DecoderT = TypeVar("DecoderT", TacotronDecoder, Tacotron2Decoder)


class BaseTacotron(BaseTTS, Generic[DecoderT]):
    """Base class shared by Tacotron and Tacotron2"""

    config: TacotronConfig

    # set by the subclasses
    decoder: DecoderT

    def __init__(
        self,
        config: Coqpit,
        ap: None = None,
        tokenizer: None = None,
        speaker_manager: None = None,
    ):
        super().__init__(config, ap, tokenizer, speaker_manager)

        # init tensors
        self.embedded_speakers = None
        self.embedded_speakers_projected = None

        # optional layers, set by the subclasses depending on the config
        self.gst_layer: GST | None = None
        self.capacitron_vae_layer: CapacitronVAE | None = None
        self.decoder_backward: DecoderT | None = None
        self.coarse_decoder: DecoderT | None = None

    @property
    def _gst_config(self) -> GSTConfig:
        if self.config.gst is None:
            msg = "`gst` must be set in the config to use global style tokens."
            raise ValueError(msg)
        return self.config.gst

    @property
    def _capacitron_config(self) -> CapacitronVAEConfig:
        if self.config.capacitron_vae is None:
            msg = "`capacitron_vae` must be set in the config to use Capacitron."
            raise ValueError(msg)
        return self.config.capacitron_vae

    @staticmethod
    def _format_aux_input(aux_input: dict[str, Any] | None) -> dict[str, Any]:
        """Set missing fields to their default values"""
        if aux_input is None:
            aux_input = {}
        for key in ("d_vectors", "speaker_ids"):
            if key not in aux_input:
                aux_input[key] = None
        return aux_input

    #############################
    # INIT FUNCTIONS
    #############################

    def _init_backward_decoder(self):
        """Init the backward decoder for Forward-Backward decoding."""
        self.decoder_backward = copy.deepcopy(self.decoder)

    def _init_coarse_decoder(self):
        """Init the coarse decoder for Double-Decoder Consistency."""
        coarse_decoder = copy.deepcopy(self.decoder)
        coarse_decoder.r_init = self.config.ddc_r
        coarse_decoder.set_r(self.config.ddc_r)
        self.coarse_decoder = coarse_decoder

    #############################
    # CORE FUNCTIONS
    #############################

    @abstractmethod
    def forward(self):
        pass

    @abstractmethod
    def inference(self):
        pass

    def synthesize(
        self, *args, language: str | None = None, style_wav=None, style_text=None, **kwargs
    ) -> dict[str, Any]:
        # GST or Capacitron processing
        # TODO: need to handle the case of setting both gst and capacitron to true somewhere
        def _compute_style_mel(style_wav):
            return torch.tensor(
                self.ap.melspectrogram(self.ap.load_wav(style_wav, sr=self.ap.sample_rate)),
                dtype=torch.float,
                device=self.device,
            ).unsqueeze(0)

        style_mel, style_text = None, None
        if self.config.has("gst") and self.config.gst and style_wav is not None:
            style_mel = style_wav if isinstance(style_wav, dict) else _compute_style_mel(style_wav)

        if self.config.has("capacitron_vae") and self.config.use_capacitron_vae and style_wav is not None:
            style_mel = _compute_style_mel(style_wav)
            style_mel = style_mel.transpose(1, 2)  # [1, time, depth]

        if not isinstance(style_mel, dict) and style_text is not None:
            if language is None and self.language_manager.num_languages == 1:
                language = self.language_manager.language_names[0]
            style_text = torch.tensor(
                self.tokenizer.text_to_ids(style_text, language=language), dtype=torch.long, device=self.device
            ).unsqueeze(0)
        extra_aux_input = {"style_mel": style_mel, "style_text": style_text}
        return super().synthesize(*args, language=language, extra_aux_input=extra_aux_input, **kwargs)

    def load_checkpoint(self, config, checkpoint_path, *, eval: bool = False, cache: bool = False) -> None:
        """Load model checkpoint and set up internals.

        Args:
            config (Coqpi): model configuration.
            checkpoint_path (str): path to checkpoint file.
            eval (bool, optional): whether to load model for evaluation.
            cache (bool, optional): If True, cache the file locally for subsequent calls.
                It is cached under `trainer.io.get_user_data_dir()/tts_cache`. Defaults to False.
        """
        state = load_fsspec(checkpoint_path, map_location=torch.device("cpu"), cache=cache)
        self.load_state_dict(state["model"])
        # TODO: set r in run-time by taking it from the new config
        if "r" in state:
            # set r from the state (for compatibility with older checkpoints)
            self.decoder.set_r(state["r"])
        elif "config" in state:
            # set r from config used at training time (for inference)
            self.decoder.set_r(state["config"]["r"])
        else:
            # set r from the new config (for new-models)
            self.decoder.set_r(config.r)
        if eval:
            self.eval()
            logger.info("Model's reduction rate `r` is set to: %d", self.decoder.r)
            assert not self.training

    def get_optimizer(self) -> torch.optim.Optimizer:
        if self.config.use_capacitron_vae:
            return CapacitronOptimizer(self.config, self.named_parameters())
        return get_optimizer(self.config.optimizer, self.config.optimizer_params, self.config.lr, self)

    def get_scheduler(self, optimizer: list[torch.optim.Optimizer]) -> torch.optim.lr_scheduler._LRScheduler | None:
        opt = optimizer[0].primary_optimizer if self.config.use_capacitron_vae else optimizer[0]
        return get_scheduler(self.config.lr_scheduler, self.config.lr_scheduler_params, opt)

    def get_criterion(self) -> nn.Module:
        """Get the model criterion used in training."""
        return TacotronLoss(self.config)

    #############################
    # COMMON COMPUTE FUNCTIONS
    #############################

    def compute_masks(self, text_lengths, mel_lengths):
        """Compute masks  against sequence paddings."""
        # B x T_in_max (boolean)
        input_mask = sequence_mask(text_lengths)
        output_mask = None
        if mel_lengths is not None:
            max_len = mel_lengths.max()
            r = self.decoder.r
            max_len = max_len + (r - (max_len % r)) if max_len % r > 0 else max_len
            output_mask = sequence_mask(mel_lengths, max_len=max_len)
        return input_mask, output_mask

    def _backward_pass(self, mel_specs, encoder_outputs, mask):
        """Run backwards decoder"""
        if self.decoder_backward is None:
            msg = "The backward decoder is only available with `bidirectional_decoder=True`."
            raise RuntimeError(msg)
        decoder_outputs_b, alignments_b, _ = self.decoder_backward(
            encoder_outputs, torch.flip(mel_specs, dims=(1,)), mask
        )
        decoder_outputs_b = decoder_outputs_b.transpose(1, 2).contiguous()
        return decoder_outputs_b, alignments_b

    def _coarse_decoder_pass(self, mel_specs, encoder_outputs, alignments, input_mask):
        """Double Decoder Consistency"""
        if self.coarse_decoder is None:
            msg = "The coarse decoder is only available with `double_decoder_consistency=True`."
            raise RuntimeError(msg)
        T = mel_specs.shape[1]
        if T % self.coarse_decoder.r > 0:
            padding_size = self.coarse_decoder.r - (T % self.coarse_decoder.r)
            mel_specs = torch.nn.functional.pad(mel_specs, (0, 0, 0, padding_size, 0, 0))
        decoder_outputs_backward, alignments_backward, _ = self.coarse_decoder(
            encoder_outputs.detach(), mel_specs, input_mask
        )
        # scale_factor = self.decoder.r_init / self.decoder.r
        alignments_backward = torch.nn.functional.interpolate(
            alignments_backward.transpose(1, 2),
            size=alignments.shape[1],
            mode="nearest",
        ).transpose(1, 2)
        decoder_outputs_backward = decoder_outputs_backward.transpose(1, 2)
        decoder_outputs_backward = decoder_outputs_backward[:, :T, :]
        return decoder_outputs_backward, alignments_backward

    #############################
    # EMBEDDING FUNCTIONS
    #############################

    def compute_gst(self, inputs, style_input, speaker_embedding=None):
        """Compute global style token"""
        if self.gst_layer is None:
            msg = "Global style tokens are only available with `use_gst=True`."
            raise RuntimeError(msg)
        gst_embedding_dim = self._gst_config.gst_embedding_dim
        if isinstance(style_input, dict):
            # multiply each style token with a weight
            query = torch.zeros(1, 1, gst_embedding_dim // 2).type_as(inputs)
            if speaker_embedding is not None:
                query = torch.cat([query, speaker_embedding.reshape(1, 1, -1)], dim=-1)

            _GST = torch.tanh(self.gst_layer.style_token_layer.style_tokens)
            gst_outputs = torch.zeros(1, 1, gst_embedding_dim).type_as(inputs)
            for k_token, v_amplifier in style_input.items():
                key = _GST[int(k_token)].unsqueeze(0).expand(1, -1, -1)
                gst_outputs_att = self.gst_layer.style_token_layer.attention(query, key)
                gst_outputs = gst_outputs + gst_outputs_att * v_amplifier
        elif style_input is None:
            # ignore style token and return zero tensor
            gst_outputs = torch.zeros(1, 1, gst_embedding_dim).type_as(inputs)
        else:
            # compute style tokens
            gst_outputs = self.gst_layer(style_input, speaker_embedding)
        inputs = self._concat_speaker_embedding(inputs, gst_outputs)
        return inputs

    def compute_capacitron_VAE_embedding(self, inputs, reference_mel_info, text_info=None, speaker_embedding=None):
        """Capacitron Variational Autoencoder"""
        if self.capacitron_vae_layer is None:
            msg = "Capacitron is only available with `use_capacitron_vae=True`."
            raise RuntimeError(msg)
        (
            VAE_outputs,
            posterior_distribution,
            prior_distribution,
            capacitron_beta,
        ) = self.capacitron_vae_layer(
            reference_mel_info,
            text_info,
            speaker_embedding,
        )

        VAE_outputs = VAE_outputs.to(inputs.device)
        encoder_output = self._concat_speaker_embedding(
            inputs, VAE_outputs
        )  # concatenate to the output of the basic tacotron encoder
        return (
            encoder_output,
            posterior_distribution,
            prior_distribution,
            capacitron_beta,
        )

    @staticmethod
    def _add_speaker_embedding(outputs, embedded_speakers):
        embedded_speakers_ = embedded_speakers.expand(outputs.size(0), outputs.size(1), -1)
        outputs = outputs + embedded_speakers_
        return outputs

    @staticmethod
    def _concat_speaker_embedding(outputs, embedded_speakers):
        embedded_speakers_ = embedded_speakers.expand(outputs.size(0), outputs.size(1), -1)
        outputs = torch.cat([outputs, embedded_speakers_], dim=-1)
        return outputs

    #############################
    # CALLBACKS
    #############################

    def on_epoch_start(self, trainer):
        """Callback for setting values wrt gradual training schedule.

        Args:
            trainer (trainer.Trainer): Trainer object that is used to train this model.
        """
        if self.config.gradual_training:
            r, batch_size = gradual_training_scheduler(trainer.total_steps_done, trainer.config)
            if r != trainer.config.r or batch_size != trainer.config.batch_size:
                # The trainer caches its data loaders, but they read `r` and `batch_size` when they are built, so
                # drop them to have them rebuilt from the samples. Loaders passed in by the user are kept.
                if trainer.train_samples:
                    trainer.train_loader = None
                if trainer.eval_samples:
                    trainer.eval_loader = None
            trainer.config.r = r
            trainer.config.batch_size = batch_size
            self.decoder.set_r(r)
            if trainer.config.bidirectional_decoder:
                trainer.model.decoder_backward.set_r(r)
            logger.info("Number of output frames: %d", self.decoder.r)

    def before_backward_pass(self, loss_dict: dict[str, Any], optimizer: list[torch.optim.Optimizer]) -> None:
        # Extracting custom training specific operations for capacitron
        # from the trainer
        if self.config.use_capacitron_vae:
            loss_dict["capacitron_vae_beta_loss"].backward()
            optimizer[0].first_step()

    def before_gradient_clipping(self) -> None:
        if self.config.use_capacitron_vae:
            # Capacitron model specific gradient clipping
            model_params_to_clip = []
            for name, param in self.named_parameters():
                if param.requires_grad and name != "capacitron_vae_layer.beta":
                    model_params_to_clip.append(param)
            torch.nn.utils.clip_grad_norm_(model_params_to_clip, self._capacitron_config.capacitron_grad_clip)
