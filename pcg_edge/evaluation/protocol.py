"""Boucle d'évaluation commune : entraîner sur `train`, régler sur `val`, rapporter sur `test`.

Partagée par la baseline et les réseaux, pour que tous les modèles soient
comparés exactement de la même façon.

Une fonction `fit_predict(train, val, test)` renvoie un dictionnaire
{nom_du_mode: (scores_val, scores_test)}. Le mode "main" est la prédiction
principale (colonnes `score`, `pred`, `threshold`) ; les autres modes (par
exemple "win" pour l'inférence par fenêtres) produisent des colonnes suffixées
(`score_win`, `pred_win`, `threshold_win`), chacun avec son propre seuil
choisi sur la validation.
"""

from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd

from pcg_edge.evaluation.metrics import best_threshold, binary_metrics

Scores = dict[str, tuple[np.ndarray, np.ndarray]]
FitPredict = Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], Scores]
FoldKey = tuple[str, int, str]


def iter_folds(records: pd.DataFrame, splits: pd.DataFrame) -> Iterator[tuple[FoldKey, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Itère sur les folds : (clé, train, val, test)."""
    rec = records.set_index("record")
    for (scheme, seed, fold), sp in splits.groupby(["scheme", "seed", "fold"], sort=False):
        part = sp.set_index("record")["partition"]
        df = rec.loc[part.index].assign(partition=part).reset_index()
        yield (scheme, int(seed), str(fold)), *(df[df.partition == p].reset_index(drop=True) for p in ("train", "val", "test"))


def assemble(key: FoldKey, val: pd.DataFrame, test: pd.DataFrame, scores: Scores) -> pd.DataFrame:
    """Choisit chaque seuil sur la validation et construit la table des prédictions de test."""
    scheme, seed, fold = key
    out = test[["record", "source", "label", "sqi"]].assign(scheme=scheme, seed=seed, fold=fold)
    for name, (s_val, s_test) in scores.items():
        sfx = "" if name == "main" else f"_{name}"
        thr = best_threshold(val["label"].to_numpy(), s_val)
        out[f"score{sfx}"] = s_test
        out[f"threshold{sfx}"] = thr
        out[f"pred{sfx}"] = (np.asarray(s_test) >= thr).astype(int)
    return out


def run_scheme(records: pd.DataFrame, splits: pd.DataFrame, fit_predict: FitPredict) -> pd.DataFrame:
    """Version séquentielle : entraîne et évalue chaque fold l'un après l'autre."""
    return pd.concat([assemble(k, va, te, fit_predict(tr, va, te)) for k, tr, va, te in iter_folds(records, splits)],
                     ignore_index=True)


def summarize(pred: pd.DataFrame, suffix: str = "") -> dict[str, pd.DataFrame]:
    """Résumés standard des prédictions de test pour un mode donné (suffixe "" = principal).

    - `per_fold` : métriques par fold.
    - `per_seed` : métriques sur les prédictions de test regroupées des 5 folds
      d'une graine (chaque enregistrement compté une fois). C'est la mesure
      principale : moyenne ± écart-type sur les 3 graines.
    - `per_seed_sqi1` : idem, restreint aux enregistrements de bonne qualité.
    - `per_source` : métriques par source (graines et folds regroupés par graine,
      puis moyennés), et `macc_macro_source` : moyenne des MAcc par source.
    """
    s, p = f"score{suffix}", f"pred{suffix}"

    def met(g: pd.DataFrame) -> pd.Series:
        return pd.Series(binary_metrics(g["label"].to_numpy(), g[p].to_numpy(), g[s].to_numpy()))

    per_source = pred.groupby(["scheme", "seed", "source"]).apply(met, include_groups=False)
    return {
        "per_fold": pred.groupby(["scheme", "seed", "fold"]).apply(met, include_groups=False),
        "per_seed": pred.groupby(["scheme", "seed"]).apply(met, include_groups=False),
        "per_seed_sqi1": pred[pred.sqi == 1].groupby(["scheme", "seed"]).apply(met, include_groups=False),
        "per_source": per_source,
        "macc_macro_source": per_source["macc"].groupby(level=["scheme", "seed"]).mean().to_frame("macc_macro_source"),
    }
