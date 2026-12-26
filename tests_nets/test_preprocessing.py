"""Prétraitement, caractéristiques et sauvegarde/rechargement de la baseline."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from scipy import signal as sps
from sklearn.linear_model import LogisticRegression

from pcg_edge.data.audio import load_wav, signal_stats
from pcg_edge.features.handcrafted import extract_features
from pcg_edge.preprocessing.signal import FS_IN, FS_OUT, frame_signal, preprocess, rms_normalize


def _tone(freq: float, seconds: float, fs: int = FS_IN) -> np.ndarray:
    t = np.arange(int(seconds * fs)) / fs
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


@pytest.mark.parametrize("seconds", [0.5, 5.0, 37.3, 120.0])
def test_preprocess_output_length_and_finiteness(seconds):
    y = preprocess(_tone(100, seconds))
    assert y.dtype == np.float32
    assert len(y) == int(seconds * FS_IN) // 2 + (int(seconds * FS_IN) % 2)
    assert np.isfinite(y).all()


def test_bandpass_keeps_passband_and_rejects_dc_and_high_freq():
    # après le régime transitoire : 100 Hz conservé, DC et 700 Hz atténués
    def gain(x):
        y = preprocess(x)[FS_OUT:]
        return np.sqrt(np.mean(y**2)) / np.sqrt(np.mean(x[FS_IN:] ** 2))
    assert gain(_tone(100, 3)) > 0.9
    assert gain(_tone(700, 3)) < 0.05
    assert np.abs(preprocess(np.full(3 * FS_IN, 0.4, dtype=np.float32))[FS_OUT:]).max() < 1e-3


def test_preprocess_is_causal():
    # modifier le futur ne doit pas changer le passé (condition pour l'exécution en flux)
    x = np.random.default_rng(0).standard_normal(4 * FS_IN).astype(np.float32)
    x2 = x.copy()
    x2[2 * FS_IN :] = 0
    np.testing.assert_allclose(preprocess(x)[:FS_OUT * 2], preprocess(x2)[:FS_OUT * 2], atol=1e-6)


def test_rms_normalize_makes_unit_rms_and_is_gain_invariant():
    x = preprocess(np.random.default_rng(1).standard_normal(5 * FS_IN).astype(np.float32))
    a, b = rms_normalize(x), rms_normalize(7.5 * x)
    assert np.sqrt(np.mean(a**2)) == pytest.approx(1.0, rel=1e-4)
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n,length,hop,expected", [(100, 30, 10, 8), (30, 30, 10, 1), (10, 30, 10, 1)])
def test_frame_signal_shapes(n, length, hop, expected):
    f = frame_signal(np.arange(n, dtype=np.float32), length, hop)
    assert f.shape == (expected, length)


def test_frame_signal_without_padding_drops_short_signals():
    assert frame_signal(np.zeros(10, dtype=np.float32), 30, 10, pad=False).shape == (0, 30)


def test_features_are_finite_and_gain_invariant():
    rng = np.random.default_rng(2)
    x = preprocess(rng.standard_normal(8 * FS_IN).astype(np.float32))
    f1 = extract_features(rms_normalize(x))
    f2 = extract_features(rms_normalize(3.0 * x))
    assert all(np.isfinite(v) for v in f1.values())
    for k in f1:
        assert f1[k] == pytest.approx(f2[k], rel=1e-3, abs=1e-4)


def test_features_on_short_signal():
    x = rms_normalize(preprocess(_tone(60, 1.2)))
    assert all(np.isfinite(v) for v in extract_features(x).values())


def test_heart_rate_on_synthetic_beats():
    # trains d'impulsions à 75 bpm filtrées : la fréquence cardiaque estimée doit être proche
    fs, bpm = FS_IN, 75
    x = np.zeros(20 * fs, dtype=np.float32)
    burst = (sps.windows.hann(80) * np.sin(2 * np.pi * 60 * np.arange(80) / fs)).astype(np.float32)
    for k in range(0, len(x) - 80, int(fs * 60 / bpm)):
        x[k : k + 80] += burst
    hr = extract_features(rms_normalize(preprocess(x)))["heart_rate_bpm"]
    assert hr == pytest.approx(bpm, rel=0.05)


def test_load_real_wav_and_stats(records):
    x, fs = load_wav(records.iloc[0]["path"])
    st = signal_stats(x, fs)
    assert fs == FS_IN and x.ndim == 1 and not st["has_nan"] and st["duration_s"] > 5


def test_model_save_and_reload(tmp_path):
    rng = np.random.default_rng(3)
    X, y = rng.standard_normal((50, 4)), rng.integers(0, 2, 50)
    m = LogisticRegression().fit(X, y)
    joblib.dump(m, tmp_path / "m.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path / "m.joblib").predict_proba(X), m.predict_proba(X))
