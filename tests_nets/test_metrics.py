"""Calcul de la MAcc, du score officiel et du choix du seuil."""

from __future__ import annotations

import numpy as np
import pytest

from pcg_edge.evaluation.metrics import best_threshold, binary_metrics, challenge_score


def _example():
    # 100 anormaux dont 90 détectés ; 400 normaux dont 300 reconnus (exemple du module)
    y = np.array([1] * 100 + [0] * 400)
    p = np.array([1] * 90 + [0] * 10 + [0] * 300 + [1] * 100)
    return y, p


def test_macc_worked_example():
    y, p = _example()
    m = binary_metrics(y, p)
    assert m["se"] == pytest.approx(0.90)
    assert m["sp"] == pytest.approx(0.75)
    assert m["macc"] == pytest.approx(0.825)
    assert m["accuracy"] == pytest.approx(0.78)  # l'accuracy diffère bien de la MAcc
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (90, 10, 300, 100)


def test_constant_normal_prediction_gives_macc_half():
    y, _ = _example()
    m = binary_metrics(y, np.zeros_like(y))
    assert m["macc"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.8)  # trompeur : 80 % sans rien apprendre


def test_official_score_equals_macc_without_unsure():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.integers(0, 2, 300)
    sqi = rng.integers(0, 2, 300)
    official = challenge_score(y, np.where(p == 1, 1, -1), sqi)
    assert official["macc"] == pytest.approx(binary_metrics(y, p)["macc"])


def test_unsure_on_noisy_recording_counts_as_correct():
    y = np.array([1, 1, 0, 0])
    sqi = np.array([0, 1, 0, 1])
    pred = np.array([0, 1, 0, -1])  # « unsure » sur les deux bruités, correct sur les propres
    assert challenge_score(y, pred, sqi)["macc"] == pytest.approx(1.0)


def test_best_threshold_separates_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    t = best_threshold(y, s)
    assert 0.3 < t < 0.7
    assert binary_metrics(y, (s >= t).astype(int))["macc"] == 1.0
