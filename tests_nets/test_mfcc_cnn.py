"""Tests des MFCC et du CNN 2D léger."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pcg_edge.features.mfcc import FRAME_RATE, HOP, N_MFCC, WIN, mel_filterbank, mfcc
from pcg_edge.models.cnn2d import CNN2DConfig, MFCCCNN, macs, scaled_config
from pcg_edge.models.tcn import count_params_folded
from pcg_edge.preprocessing.signal import FS_OUT


@pytest.mark.parametrize("seconds", [0.03, 5.0, 37.3])
def test_mfcc_shape_and_finiteness(seconds):
    x = np.random.default_rng(0).standard_normal(int(seconds * FS_OUT))
    m = mfcc(x)
    n_expected = 1 + (max(len(x), WIN) - WIN) // HOP
    assert m.shape == (N_MFCC, n_expected)
    assert m.dtype == np.float32 and np.isfinite(m).all()


def test_frame_rate_is_50_per_second():
    assert FRAME_RATE == 50
    assert mfcc(np.random.default_rng(1).standard_normal(5 * FS_OUT)).shape[1] == 247


def test_mel_filters_cover_band_and_are_nonempty():
    fb = mel_filterbank()
    assert (fb.sum(axis=1) > 0).all()
    freqs = np.arange(fb.shape[1]) * FS_OUT / 128
    assert freqs[fb.sum(axis=0) > 0].min() >= 25 and freqs[fb.sum(axis=0) > 0].max() <= 400


def test_gain_only_changes_c0():
    # un gain g multiplie la puissance par g² : seul c0 (log-énergie) est décalé, de façon constante
    x = np.random.default_rng(2).standard_normal(3 * FS_OUT)
    a, b = mfcc(x), mfcc(4.0 * x)
    np.testing.assert_allclose(a[1:], b[1:], atol=1e-3)
    d = b[0] - a[0]
    assert np.allclose(d, d[0], atol=1e-3) and d[0] > 0


def test_cmn_makes_model_gain_invariant():
    torch.manual_seed(0)
    m = MFCCCNN(CNN2DConfig()).eval()
    x = np.random.default_rng(3).standard_normal(5 * FS_OUT)
    a = m(torch.from_numpy(mfcc(x))[None, None])
    b = m(torch.from_numpy(mfcc(10.0 * x))[None, None])
    torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-3)


def test_forward_backward_without_nan():
    m = MFCCCNN(scaled_config(1.25))
    out = m(torch.randn(8, 1, N_MFCC, 250))
    assert out.shape == (8,)
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_fully_convolutional_on_any_length():
    m = MFCCCNN(CNN2DConfig()).eval()
    for t in (250, 263, 1500):
        assert m(torch.randn(1, 1, N_MFCC, t)).shape == (1,)


def test_budget_matches_tcn():
    m = MFCCCNN(scaled_config(1.25))
    assert abs(count_params_folded(m) - 9425) / 9425 < 0.1
    assert macs(m, (1, N_MFCC, 250)) > 0


def test_save_and_reload(tmp_path):
    m = MFCCCNN(CNN2DConfig()).eval()
    torch.save(m.state_dict(), tmp_path / "m.pt")
    m2 = MFCCCNN(CNN2DConfig()).eval()
    m2.load_state_dict(torch.load(tmp_path / "m.pt"))
    x = torch.randn(2, 1, N_MFCC, 250)
    torch.testing.assert_close(m(x), m2(x))
