"""Résumé commun des prédictions de test, identique pour tous les modèles.

Règles :
- **MAcc, Se, Sp** : calculées sur les prédictions regroupées d'une graine. Chaque
  prédiction a été binarisée avec le seuil de son propre modèle (choisi sur sa
  validation), le regroupement est donc légitime.
- **AUC** : toujours calculée sur les scores d'**un seul modèle**. En validation
  croisée : AUC par pli, puis moyenne des plis. En leave-one-source-out : chaque
  pli correspond à une sous-base, c'est donc l'AUC par sous-base, puis moyenne.
  On ne calcule jamais d'AUC sur des scores concaténés de modèles différents,
  dont les échelles ne sont pas comparables.
- **MAcc macro-source** : moyenne, sur les sous-bases, de la MAcc de chaque sous-base.
- Agrégation finale : moyenne et écart-type sur les graines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pcg_edge.evaluation.metrics import binary_metrics


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def per_seed_metrics(pred: pd.DataFrame, score: str = "score", label_pred: str = "pred") -> pd.DataFrame:
    """Une ligne par (scheme, seed)."""
    rows = []
    for (scheme, seed), g in pred.groupby(["scheme", "seed"]):
        m = binary_metrics(g["label"].to_numpy(), g[label_pred].to_numpy())
        fold_auc = [_auc(f["label"].to_numpy(), f[score].to_numpy()) for _, f in g.groupby("fold")]
        src_macc = [binary_metrics(sg["label"].to_numpy(), sg[label_pred].to_numpy())["macc"]
                    for _, sg in g.groupby("source") if sg["label"].nunique() == 2]
        rows.append({"scheme": scheme, "seed": int(seed), "macc": m["macc"], "se": m["se"], "sp": m["sp"],
                     "auc": float(np.nanmean(fold_auc)), "macc_macro_source": float(np.mean(src_macc))})
    return pd.DataFrame(rows)


def per_fold_metrics(pred: pd.DataFrame, score: str = "score", label_pred: str = "pred") -> pd.DataFrame:
    """Une ligne par pli (un seul modèle) : AUC et MAcc du pli."""
    rows = []
    for (scheme, seed, fold), g in pred.groupby(["scheme", "seed", "fold"]):
        y = g["label"].to_numpy()
        macc = binary_metrics(y, g[label_pred].to_numpy())["macc"] if len(np.unique(y)) == 2 else np.nan
        rows.append({"scheme": scheme, "seed": int(seed), "fold": str(fold),
                     "auc": _auc(y, g[score].to_numpy()), "macc": macc})
    return pd.DataFrame(rows)


def summary(pred: pd.DataFrame, score: str = "score", label_pred: str = "pred") -> pd.DataFrame:
    """Moyenne ± écart-type sur les graines, par protocole."""
    ps = per_seed_metrics(pred, score, label_pred)
    agg = ps.groupby("scheme").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = ps.groupby("scheme").size()
    return agg.drop(columns=["seed_mean", "seed_std"])
