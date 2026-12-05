import torch
from transformers import WavLMModel


def get_wavlm(device: str | torch.device = "cpu", output_layer: int | None = None) -> WavLMModel:
    """Download WavLM-Large and return the model in eval mode.

    Note that FreeVC and kNN-VC were trained on features of unnormalized audio, so the
    waveform should be passed directly to the model, without a ``Wav2Vec2FeatureExtractor``.

    Args:
        device: Device to load the model on.
        output_layer: If set, only keep the first ``output_layer`` transformer layers and skip the
            final layer norm, so that ``model(wav).last_hidden_state`` is the output of that layer.
            If ``None``, ``last_hidden_state`` is the output of the full model.
    """
    wavlm = WavLMModel.from_pretrained("tts-hub/wavlm-large")
    if output_layer is not None:
        num_layers = len(wavlm.encoder.layers)
        if not 1 <= output_layer <= num_layers:
            msg = f"output_layer must be between 1 and {num_layers}, got {output_layer}"
            raise ValueError(msg)
        wavlm.encoder.layers = wavlm.encoder.layers[:output_layer]
        wavlm.encoder.layer_norm = torch.nn.Identity()
    return wavlm.to(device).eval()
