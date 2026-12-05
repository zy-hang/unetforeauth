"""Contract tests for the revision's forecasting, normalization and model claims."""

import pytest
import torch

from unetforeauth.encoding import encode, normalize, training_pair, window_errors
from unetforeauth.model import AuthNet
from unetforeauth.runtime import begin, finish

torch.set_num_threads(1)


@pytest.mark.parametrize("kind", ["gasf", "gadf"])
@pytest.mark.parametrize("r", ["unit", "signed"])
def test_encoding_reference_formula(kind, r):
    t = torch.randn(2, 25, 6)
    a = normalize(t, r).acos()
    i, j = a.unsqueeze(-1), a.unsqueeze(-2)
    ref = (i + j).cos() if kind == "gasf" else (i - j).sin()
    torch.testing.assert_close(encode(t, kind, r), ref, rtol=1e-5, atol=1e-6)


def test_no_future_leak_and_nontrivial_mask():
    a = torch.arange(120.0, dtype=torch.float32).view(1, -1, 1).expand(1, -1, 6).clone()
    b = a.clone()
    b[:, 100:] += 1000
    x, y = training_pair(a, 100)
    xx, yy = training_pair(b, 100)
    assert x.shape == (1, 6, 120, 120)
    torch.testing.assert_close(x, xx)
    assert not torch.equal(y[:, :, :100, :100], yy[:, :, :100, :100])
    assert x[:, :, :100, :100].abs().sum() > 0
    assert not x[:, :, 100:, :].any() and not x[:, :, :, 100:].any()
    assert 1 - (100 / 120) ** 2 == pytest.approx(0.3055555556)


def test_constant_range_and_reconstruction_only():
    a = torch.ones(2, 40, 6)
    x, y = training_pair(a, 40)
    assert torch.isfinite(x).all()
    torch.testing.assert_close(x, y)
    torch.testing.assert_close(window_errors(x, y), torch.zeros(2))
    with pytest.raises(ValueError):
        window_errors(x, y[0])


@pytest.mark.parametrize("arch", ["unet", "ae", "resnet-ae"])
@pytest.mark.parametrize("kind", ["gasf", "raw"])
def test_odd_sizes_backward(arch, kind):
    raw = torch.randn(2, 41, 6)
    x, y = training_pair(raw, 25, kind)
    model = AuthNet(arch, kind, 2)
    z = model(x)
    assert z.shape == y.shape
    window_errors(z, y).mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_architecture_full_width_and_lengths():
    model = AuthNet().eval()
    count = sum(p.numel() for p in model.parameters())
    assert round(count / 1e6, 2) == 7.77
    with torch.inference_mode():
        for n in (120, 180, 200):
            x = torch.zeros(1, 6, n, n)
            assert model(x).shape == x.shape


def test_online_offline_parity_and_no_early_decision():
    raw = torch.randn(1, 40, 6)
    model = AuthNet(width=2).eval()
    pending = begin(model, raw[:, :32], 8)
    with pytest.raises(ValueError):
        finish(pending, raw[:, 32:-1], 0.4)
    with torch.no_grad():
        x, y = training_pair(raw, 32)
        expected = window_errors(model(x), y)
    score, accept = finish(pending, raw[:, 32:], float(expected.item()))
    torch.testing.assert_close(score, expected)
    assert not accept.item()  # equality rejects
    assert pending.prefix.data_ptr() != raw.data_ptr()
