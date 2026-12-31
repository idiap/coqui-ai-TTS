import librosa
import numpy as np
import pytest
import torch

from TTS.utils.audio import numpy_transforms as np_transforms
from TTS.utils.audio import torch_transforms
from TTS.utils.audio.torch_transforms import amp_to_db, db_to_amp


def test_amplitude_db_conversion():
    x = torch.rand(11)
    o1 = amp_to_db(x=x, spec_gain=1.0)
    o2 = db_to_amp(x=o1, spec_gain=1.0)
    np_o1 = np_transforms.amp_to_db(x=x.cpu().numpy(), base=np.e)
    np_o2 = np_transforms.db_to_amp(x=np_o1, base=np.e)
    assert torch.allclose(x, o2)
    assert torch.allclose(o1, torch.tensor(np_o1))
    assert torch.allclose(o2, torch.tensor(np_o2))


@pytest.mark.parametrize("fmax", [8000, None])
@pytest.mark.parametrize(
    "changed_params",
    [
        {"num_mels": 40},
        {"sample_rate": 24000},
        {"fmin": 100},
    ],
)
def test_spec_to_mel_cache_respects_filter_parameters(monkeypatch, changed_params, fmax):
    monkeypatch.setattr(torch_transforms, "mel_basis", {})
    spec = torch.ones(1, 257, 4)
    params = {"n_fft": 512, "num_mels": 80, "sample_rate": 16000, "fmin": 0, "fmax": fmax}
    torch_transforms.spec_to_mel(spec, **params)
    params.update(changed_params)

    actual = torch_transforms.spec_to_mel(spec, **params)
    filters = librosa.filters.mel(
        sr=params["sample_rate"],
        n_fft=params["n_fft"],
        n_mels=params["num_mels"],
        fmin=params["fmin"],
        fmax=params["fmax"],
    )
    expected = amp_to_db(torch.from_numpy(filters) @ spec)
    torch.testing.assert_close(actual, expected)
