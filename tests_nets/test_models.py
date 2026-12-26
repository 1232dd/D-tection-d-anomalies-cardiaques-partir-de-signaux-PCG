"""Tests du TCN : formes, causalité, équivalence flux / hors ligne, entraînement, sauvegarde."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pcg_edge.models.tcn import (PCGTCN, TCNConfig, count_params_folded, fit_width, macs_per_second,
                                 stream_state_size)
from pcg_edge.preprocessing.signal import causal_agc
from pcg_edge.training.trainer import score_windows

BLOCKS = ["ds", "ir", "ir_hs", "shuffle"]


def _eval_model(block: str = "ds", seed: int = 0) -> PCGTCN:
    """Modèle en mode eval avec des statistiques BatchNorm non triviales."""
    torch.manual_seed(seed)
    m = PCGTCN(TCNConfig(block=block))
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.running_mean.normal_()
            mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


@pytest.mark.parametrize("block", BLOCKS)
def test_forward_shapes_and_backward_without_nan(block):
    m = PCGTCN(TCNConfig(block=block))
    x = torch.randn(4, 1, 5000)
    out = m(x)
    assert out.shape == (4,)
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


@pytest.mark.parametrize("block", BLOCKS)
def test_streaming_equals_offline(block):
    m = _eval_model(block)
    x = torch.randn(2, 1, 16 * 400)
    offline = m(x)
    state = {}
    for i in range(0, x.shape[-1], 16 * 25):  # morceaux de 400 ms
        streamed = m.stream(x[..., i:i + 16 * 25], state)
    torch.testing.assert_close(streamed, offline, atol=1e-5, rtol=1e-5)


def test_streaming_chunk_size_does_not_matter():
    m = _eval_model()
    x = torch.randn(1, 1, 16 * 300)
    results = []
    for chunk in (16, 16 * 7, 16 * 300):
        st = {}
        for i in range(0, x.shape[-1], chunk):
            r = m.stream(x[..., i:i + chunk], st)
        results.append(r)
    torch.testing.assert_close(results[0], results[1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(results[0], results[2], atol=1e-5, rtol=1e-5)


def test_features_are_causal():
    # modifier l'entrée après l'instant t ne change pas les sorties antérieures à t
    m = _eval_model()
    x = torch.randn(1, 1, 8000)
    x2 = x.clone()
    x2[..., 4000:] = torch.randn(1, 1, 4000)
    f1, f2 = m.features(x), m.features(x2)
    n_before = 4000 // m.cfg.total_stride
    torch.testing.assert_close(f1[..., :n_before], f2[..., :n_before])


def test_non_causal_variant_sees_the_future():
    torch.manual_seed(0)
    m = PCGTCN(TCNConfig(causal=False)).eval()
    x = torch.randn(1, 1, 8000)
    x2 = x.clone()
    x2[..., 4000:] = 0
    assert not torch.allclose(m.features(x)[..., :200], m.features(x2)[..., :200])
    with pytest.raises(RuntimeError):
        m.stream(x[..., :16], {})


def test_stream_rejects_misaligned_chunks_and_training_mode():
    m = _eval_model()
    with pytest.raises(ValueError):
        m.stream(torch.zeros(1, 1, 17), {})
    m.train()
    with pytest.raises(RuntimeError):
        m.stream(torch.zeros(1, 1, 16), {})


def test_default_size_matches_design_estimate():
    m = PCGTCN(TCNConfig())
    assert count_params_folded(m) == 9425           # estimation analytique (docs/novelty_analysis.md)
    assert TCNConfig().receptive_field() == 4125    # 4,1 s à 1 kHz
    assert 7e5 < macs_per_second(m) < 9e5
    assert stream_state_size(m) < 10_000            # < 10 Ko en INT8


@pytest.mark.parametrize("block", ["ir", "shuffle"])
def test_fit_width_reaches_budget(block):
    cfg = fit_width(block, 9425)
    assert abs(count_params_folded(PCGTCN(cfg)) - 9425) / 9425 < 0.1


def test_batched_windows_equal_per_window_mean():
    m = _eval_model()
    sigs = [np.random.default_rng(i).standard_normal(n).astype(np.float32) for i, n in enumerate((5300, 9000, 12000))]
    batched = score_windows(m, sigs, 5000, 1000, batch=3)
    with torch.no_grad():
        manual = [np.mean([m(torch.from_numpy(s[j:j + 5000])[None, None]).item()
                           for j in range(0, len(s) - 5000 + 1, 1000)]) for s in sigs]
    np.testing.assert_allclose(batched, manual, rtol=1e-4, atol=1e-5)


def test_agc_is_gain_invariant_and_causal():
    x = np.random.default_rng(0).standard_normal(6000).astype(np.float32)
    np.testing.assert_allclose(causal_agc(x), causal_agc(25.0 * x), rtol=1e-4, atol=1e-5)
    x2 = x.copy()
    x2[3000:] *= 10
    np.testing.assert_allclose(causal_agc(x)[:3000], causal_agc(x2)[:3000], rtol=1e-6)


def test_save_and_reload(tmp_path):
    m = _eval_model()
    torch.save(m.state_dict(), tmp_path / "m.pt")
    m2 = PCGTCN(TCNConfig())
    m2.load_state_dict(torch.load(tmp_path / "m.pt"))
    m2.eval()
    x = torch.randn(1, 1, 5000)
    torch.testing.assert_close(m(x), m2(x))
