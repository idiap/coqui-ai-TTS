from typing import Any

import torch
from coqpit import Coqpit
from torch import nn

from TTS.tts.layers.tacotron.capacitron_layers import CapacitronVAE
from TTS.tts.layers.tacotron.gst_layers import GST
from TTS.tts.layers.tacotron.tacotron import Decoder, Encoder, PostCBHG
from TTS.tts.models.base_tacotron import BaseTacotron
from TTS.tts.utils.measures import alignment_diagonal_score


class Tacotron(BaseTacotron[Decoder]):
    """Tacotron as in https://arxiv.org/abs/1703.10135
    It's an autoregressive encoder-attention-decoder-postnet architecture.
    Check `TacotronConfig` for the arguments.

    Args:
        config (TacotronConfig): Configuration for the Tacotron model.
    """

    def __init__(
        self,
        config: Coqpit,
        ap: None = None,
        tokenizer: None = None,
        speaker_manager: None = None,
    ):
        super().__init__(config, ap, tokenizer, speaker_manager)

        if self.config.num_chars is None:
            msg = "`num_chars` must be set in the config, e.g. from the tokenizer."
            raise ValueError(msg)
        decoder_in_features = self.config.decoder_in_features
        decoder_output_dim = self.config.decoder_output_dim

        # set speaker embedding channel size for determining `in_channels` for the connected layers.
        # `init_multispeaker` needs to be called once more in training to initialize the speaker embedding layer based
        # on the number of speakers infered from the dataset.
        if self.config.use_speaker_embedding or self.config.use_d_vector_file:
            self.init_multispeaker()
            decoder_in_features += self.embedded_speaker_dim  # add speaker embedding dim

        if self.config.use_gst:
            decoder_in_features += self._gst_config.gst_embedding_dim

        if self.config.use_capacitron_vae:
            decoder_in_features += self._capacitron_config.capacitron_VAE_embedding_dim

        # embedding layer
        self.embedding = nn.Embedding(self.config.num_chars, 256, padding_idx=0)
        self.embedding.weight.data.normal_(0, 0.3)

        # base model layers
        self.encoder = Encoder(self.config.encoder_in_features)
        self.decoder = Decoder(
            decoder_in_features,
            decoder_output_dim,
            self.config.r,
            self.config.memory_size,
            self.config.attention_type,
            self.config.windowing,
            self.config.attention_norm,
            self.config.prenet_type,
            self.config.prenet_dropout,
            self.config.use_forward_attn,
            self.config.transition_agent,
            self.config.forward_attn_mask,
            self.config.location_attn,
            self.config.attention_heads,
            self.config.separate_stopnet,
            self.config.max_decoder_steps,
        )
        self.postnet = PostCBHG(decoder_output_dim)
        self.last_linear = nn.Linear(self.postnet.cbhg.gru_features * 2, self.config.out_channels)

        # setup prenet dropout
        self.decoder.prenet.dropout_at_inference = self.config.prenet_dropout_at_inference

        # global style token layers
        if self.config.gst and self.config.use_gst:
            self.gst_layer = GST(
                num_mel=decoder_output_dim,
                num_heads=self._gst_config.gst_num_heads,
                num_style_tokens=self._gst_config.gst_num_style_tokens,
                gst_embedding_dim=self._gst_config.gst_embedding_dim,
            )

        # Capacitron layers
        if self.config.capacitron_vae and self.config.use_capacitron_vae:
            self.capacitron_vae_layer = CapacitronVAE(
                num_mel=decoder_output_dim,
                encoder_output_dim=self.config.encoder_in_features,
                capacitron_VAE_embedding_dim=self._capacitron_config.capacitron_VAE_embedding_dim,
                speaker_embedding_dim=(
                    self.embedded_speaker_dim
                    if self.config.use_speaker_embedding and self._capacitron_config.capacitron_use_speaker_embedding
                    else None
                ),
                text_summary_embedding_dim=(
                    self._capacitron_config.capacitron_text_summary_embedding_dim
                    if self._capacitron_config.capacitron_use_text_summary_embeddings
                    else None
                ),
            )

        # backward pass decoder
        if self.config.bidirectional_decoder:
            self._init_backward_decoder()
        # setup DDC
        if self.config.double_decoder_consistency:
            self.coarse_decoder = Decoder(
                decoder_in_features,
                decoder_output_dim,
                self.config.ddc_r,
                self.config.memory_size,
                self.config.attention_type,
                self.config.windowing,
                self.config.attention_norm,
                self.config.prenet_type,
                self.config.prenet_dropout,
                self.config.use_forward_attn,
                self.config.transition_agent,
                self.config.forward_attn_mask,
                self.config.location_attn,
                self.config.attention_heads,
                self.config.separate_stopnet,
                self.config.max_decoder_steps,
            )

    def forward(self, text, text_lengths, mel_specs=None, mel_lengths=None, aux_input: dict[str, Any] | None = None):
        """
        Shapes:
            text: [B, T_in]
            text_lengths: [B]
            mel_specs: [B, T_out, C]
            mel_lengths: [B]
            aux_input: 'speaker_ids': [B, 1] and  'd_vectors':[B, C]
        """
        aux_input = self._format_aux_input(aux_input)
        outputs = {"alignments_backward": None, "decoder_outputs_backward": None}
        inputs = self.embedding(text)
        input_mask, output_mask = self.compute_masks(text_lengths, mel_lengths)
        # B x T_in x encoder_in_features
        encoder_outputs = self.encoder(inputs)
        # sequence masking
        encoder_outputs = encoder_outputs * input_mask.unsqueeze(2).expand_as(encoder_outputs)
        # global style token
        if self.gst_layer is not None:
            # B x gst_dim
            encoder_outputs = self.compute_gst(encoder_outputs, mel_specs)
        # speaker embedding: B x 1 x speaker_embed_dim
        embedded_speakers = self._get_speaker_conditioning(
            aux_input, "speaker_embedding", normalize_d_vector=False, normalize_embedding=False, output_shape="BTC"
        )
        if embedded_speakers is not None:
            encoder_outputs = self._concat_speaker_embedding(encoder_outputs, embedded_speakers)
        # Capacitron
        if self.capacitron_vae_layer is not None:
            # B x capacitron_VAE_embedding_dim
            encoder_outputs, *capacitron_vae_outputs = self.compute_capacitron_VAE_embedding(
                encoder_outputs,
                reference_mel_info=[mel_specs, mel_lengths],
                text_info=(
                    [inputs, text_lengths] if self._capacitron_config.capacitron_use_text_summary_embeddings else None
                ),
                speaker_embedding=embedded_speakers
                if self._capacitron_config.capacitron_use_speaker_embedding
                else None,
            )
        else:
            capacitron_vae_outputs = None
        # decoder_outputs: B x decoder_in_features x T_out
        # alignments: B x T_in x encoder_in_features
        # stop_tokens: B x T_in
        decoder_outputs, alignments, stop_tokens = self.decoder(encoder_outputs, mel_specs, input_mask)
        # sequence masking
        if output_mask is not None:
            decoder_outputs = decoder_outputs * output_mask.unsqueeze(1).expand_as(decoder_outputs)
        # B x T_out x decoder_in_features
        postnet_outputs = self.postnet(decoder_outputs)
        # sequence masking
        if output_mask is not None:
            postnet_outputs = postnet_outputs * output_mask.unsqueeze(2).expand_as(postnet_outputs)
        # B x T_out x posnet_dim
        postnet_outputs = self.last_linear(postnet_outputs)
        # B x T_out x decoder_in_features
        decoder_outputs = decoder_outputs.transpose(1, 2).contiguous()
        if self.decoder_backward is not None:
            decoder_outputs_backward, alignments_backward = self._backward_pass(mel_specs, encoder_outputs, input_mask)
            outputs["alignments_backward"] = alignments_backward
            outputs["decoder_outputs_backward"] = decoder_outputs_backward
        if self.coarse_decoder is not None:
            decoder_outputs_backward, alignments_backward = self._coarse_decoder_pass(
                mel_specs, encoder_outputs, alignments, input_mask
            )
            outputs["alignments_backward"] = alignments_backward
            outputs["decoder_outputs_backward"] = decoder_outputs_backward
        outputs.update(
            {
                "model_outputs": postnet_outputs,
                "decoder_outputs": decoder_outputs,
                "alignments": alignments,
                "stop_tokens": stop_tokens,
                "capacitron_vae_outputs": capacitron_vae_outputs,
            }
        )
        return outputs

    @torch.inference_mode()
    def inference(self, text_input, aux_input=None):
        aux_input = self._format_aux_input(aux_input)
        inputs = self.embedding(text_input)
        encoder_outputs = self.encoder(inputs)
        if self.gst_layer is not None:
            # B x gst_dim
            encoder_outputs = self.compute_gst(encoder_outputs, aux_input["style_mel"], aux_input["d_vectors"])
        if self.capacitron_vae_layer is not None:
            if aux_input["style_text"] is not None:
                style_text_embedding = self.embedding(aux_input["style_text"])
                style_text_length = torch.tensor([style_text_embedding.size(1)], dtype=torch.int64).to(
                    encoder_outputs.device
                )
            reference_mel_length = (
                torch.tensor([aux_input["style_mel"].size(1)], dtype=torch.int64).to(encoder_outputs.device)
                if aux_input["style_mel"] is not None
                else None
            )
            # B x capacitron_VAE_embedding_dim
            encoder_outputs, *_ = self.compute_capacitron_VAE_embedding(
                encoder_outputs,
                reference_mel_info=(
                    [aux_input["style_mel"], reference_mel_length] if aux_input["style_mel"] is not None else None
                ),
                text_info=[style_text_embedding, style_text_length] if aux_input["style_text"] is not None else None,
                speaker_embedding=(
                    aux_input["d_vectors"] if self._capacitron_config.capacitron_use_speaker_embedding else None
                ),
            )
        if self.num_speakers > 1:
            embedded_speakers = self._get_speaker_conditioning(
                aux_input,
                "speaker_embedding",
                normalize_d_vector=False,
                normalize_embedding=False,
                output_shape="BTC",
            )
            encoder_outputs = self._concat_speaker_embedding(encoder_outputs, embedded_speakers)
        decoder_outputs, alignments, stop_tokens = self.decoder.inference(encoder_outputs)
        postnet_outputs = self.postnet(decoder_outputs)
        postnet_outputs = self.last_linear(postnet_outputs)
        decoder_outputs = decoder_outputs.transpose(1, 2)
        outputs = {
            "model_outputs": postnet_outputs,
            "decoder_outputs": decoder_outputs,
            "alignments": alignments,
            "stop_tokens": stop_tokens,
        }
        return outputs

    def train_step(
        self, batch: dict[str, Any], criterion: nn.Module, optimizer_idx: int | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Perform a single training step by fetching the right set of samples from the batch.

        Args:
            batch ([Dict]): A dictionary of input tensors.
            criterion ([torch.nn.Module]): Callable criterion to compute model loss.
        """
        text_input = batch["text_input"]
        text_lengths = batch["text_lengths"]
        mel_input = batch["mel_input"]
        mel_lengths = batch["mel_lengths"]
        linear_input = batch["linear_input"]
        stop_targets = batch["stop_targets"]
        stop_target_lengths = batch["stop_target_lengths"]
        speaker_ids = batch["speaker_ids"]
        d_vectors = batch["d_vectors"]

        aux_input = {"speaker_ids": speaker_ids, "d_vectors": d_vectors}
        outputs = self.forward(text_input, text_lengths, mel_input, mel_lengths, aux_input)

        # set the [alignment] lengths wrt reduction factor for guided attention
        if mel_lengths.max() % self.decoder.r != 0:
            alignment_lengths = (
                mel_lengths + (self.decoder.r - (mel_lengths.max() % self.decoder.r))
            ) // self.decoder.r
        else:
            alignment_lengths = mel_lengths // self.decoder.r

        # compute loss
        with torch.autocast(self.device.type, enabled=False):  # use float32 for the criterion
            loss_dict = criterion(
                outputs["model_outputs"].float(),
                outputs["decoder_outputs"].float(),
                mel_input.float(),
                linear_input.float(),
                outputs["stop_tokens"].float(),
                stop_targets.float(),
                stop_target_lengths,
                outputs["capacitron_vae_outputs"] if self.config.capacitron_vae else None,
                mel_lengths,
                None if outputs["decoder_outputs_backward"] is None else outputs["decoder_outputs_backward"].float(),
                outputs["alignments"].float(),
                alignment_lengths,
                None if outputs["alignments_backward"] is None else outputs["alignments_backward"].float(),
                text_lengths,
            )

        # compute alignment error (the lower the better )
        align_error = 1 - alignment_diagonal_score(outputs["alignments"])
        loss_dict["align_error"] = align_error
        return outputs, loss_dict

    def _create_logs(self, batch: dict[str, Any], outputs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        from TTS.tts.utils.visual import plot_alignment, plot_spectrogram

        postnet_outputs = outputs["model_outputs"]
        decoder_outputs = outputs["decoder_outputs"]
        alignments = outputs["alignments"]
        alignments_backward = outputs["alignments_backward"]
        mel_input = batch["mel_input"]
        linear_input = batch["linear_input"]

        pred_linear_spec = postnet_outputs[0].data.cpu().numpy()
        pred_mel_spec = decoder_outputs[0].data.cpu().numpy()
        gt_linear_spec = linear_input[0].data.cpu().numpy()
        gt_mel_spec = mel_input[0].data.cpu().numpy()
        align_img = alignments[0].data.cpu().numpy()

        figures = {
            "pred_linear_spec": plot_spectrogram(pred_linear_spec, self.ap, output_fig=False),
            "real_linear_spec": plot_spectrogram(gt_linear_spec, self.ap, output_fig=False),
            "pred_mel_spec": plot_spectrogram(pred_mel_spec, self.ap, output_fig=False),
            "real_mel_spec": plot_spectrogram(gt_mel_spec, self.ap, output_fig=False),
            "alignment": plot_alignment(align_img, output_fig=False),
        }

        if self.decoder_backward is not None or self.coarse_decoder is not None:
            figures["alignment_backward"] = plot_alignment(alignments_backward[0].data.cpu().numpy(), output_fig=False)

        # Sample audio
        audio = self.ap.inv_spectrogram(pred_linear_spec.T)
        return figures, {"audio": audio}
