"""Métriques de classification au niveau de l'enregistrement.

Convention : la classe positive est « anormal » (label 1).
    Se  = TP / (TP + FN)   sensibilité : proportion d'anormaux détectés
    Sp  = TN / (TN + FP)   spécificité : proportion de normaux reconnus
    MAcc = (Se + Sp) / 2   métrique officielle du challenge 2016

Exemple : 100 anormaux dont 90 détectés, 400 normaux dont 300 reconnus.
    Se = 0,90 ; Sp = 0,75 ; MAcc = 0,825.
    L'accuracy vaudrait (90 + 300) / 500 = 0,78 : elle est dominée par la classe
    majoritaire, d'où le choix de la MAcc.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Comptes TP, FN, TN, FP avec anormal = 1 comme classe positive."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
    }


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, float]:
    """Toutes les métriques binaires du protocole."""
    c = confusion(y_true, y_pred)
    se = _ratio(c["tp"], c["tp"] + c["fn"])
    sp = _ratio(c["tn"], c["tn"] + c["fp"])
    prec = _ratio(c["tp"], c["tp"] + c["fp"])
    out = {
        **c,
        "se": se,
        "sp": sp,
        "macc": (se + sp) / 2,
        "accuracy": _ratio(c["tp"] + c["tn"], sum(c.values())),
        "precision": prec,
        "f1": _ratio(2 * prec * se, prec + se) if not np.isnan(prec) else float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, y_score))
    return out


def challenge_score(y_true: np.ndarray, y_pred3: np.ndarray, sqi: np.ndarray) -> dict[str, float]:
    """Score officiel du challenge 2016 (Clifford et al., §4, tableau 2).

    y_pred3 ∈ {1 : anormal, 0 : unsure, -1 : normal} ; sqi ∈ {1 : propre, 0 : bruité}.
    Se et Sp sont des moyennes pondérées des performances sur les enregistrements
    propres et bruités. Une sortie « unsure » sur un enregistrement bruité compte
    comme correcte.

    Propriété : si y_pred3 ne contient jamais 0, le résultat est identique à la
    MAcc binaire. Le test unitaire
    correspondant vérifie cette égalité.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred3 = np.asarray(y_pred3).astype(int)
    sqi = np.asarray(sqi).astype(int)

    def part(cls: int) -> float:
        target = 1 if cls == 1 else -1
        total = np.sum(y_true == cls)
        score = 0.0
        for q in (1, 0):
            m = (y_true == cls) & (sqi == q)
            n = np.sum(m)
            if n == 0:
                continue
            w = n / total
            correct = np.sum(y_pred3[m] == target)
            if q == 0:  # enregistrement bruité : « unsure » est aussi accepté
                correct += np.sum(y_pred3[m] == 0)
            score += w * correct / n
        return score

    se, sp = part(1), part(0)
    return {"se": se, "sp": sp, "macc": (se + sp) / 2}


def best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Seuil qui maximise la MAcc sur un ensemble de VALIDATION (jamais sur le test).

    Maximiser (Se + Sp) / 2 revient à maximiser l'indice de Youden J = Se + Sp - 1.
    Les seuils candidats sont les milieux entre scores consécutifs, ce qui
    produit un seuil stable plutôt qu'une valeur collée à un exemple.
    """
    y_true = np.asarray(y_true).astype(int)
    s = np.unique(np.asarray(y_score, dtype=float))
    cands = np.concatenate([[s[0] - 1e-6], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-6]]) if len(s) > 1 else s
    best_t, best_m = 0.5, -1.0
    for t in cands:
        m = binary_metrics(y_true, (y_score >= t).astype(int))["macc"]
        if m > best_m:
            best_t, best_m = float(t), m
    return best_t
