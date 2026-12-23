import pytest
import torch

from gigaam.model import GigaAM
from gigaam.preprocess import SAMPLE_RATE, FeatureExtractor


def _model(**kwargs):
    model = GigaAM.__new__(GigaAM)
    torch.nn.Module.__init__(model)
    model.preprocessor = FeatureExtractor(SAMPLE_RATE, features=16, **kwargs)
    model.encoder = torch.nn.Linear(1, 1)
    return model


@pytest.mark.parametrize("n_fft", [400, 512])
def test_short_waveform_before_reflection_padding(monkeypatch, n_fft):
    model = _model(n_fft=n_fft)
    minimum = n_fft // 2 + 1
    for size in (0, 100, minimum - 1):
        monkeypatch.setattr("gigaam.model.load_audio", lambda path: torch.zeros(size))
        with pytest.raises(ValueError, match=f"at least {minimum} samples"):
            model.prepare_wav("short.wav")

    monkeypatch.setattr("gigaam.model.load_audio", lambda path: torch.zeros(minimum))
    wav, length = model.prepare_wav("short.wav")
    features, frames = model.preprocessor(wav, length)
    assert features.shape[-1] == frames.item()


def test_prepare_wav_keeps_upper_bound(monkeypatch):
    model = _model()
    monkeypatch.setattr("gigaam.model.load_audio", lambda path: torch.zeros(401))
    with pytest.raises(ValueError, match="Too long"):
        model.prepare_wav("long.wav", max_samples=400)
