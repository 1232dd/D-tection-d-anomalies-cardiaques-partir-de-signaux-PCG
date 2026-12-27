"""Découpages sans fuite : validation croisée groupée et leave-one-source-out.

Principe : un « groupe » (patient, session ou enregistrement long découpé, voir
records.assign_group) n'apparaît jamais dans deux partitions différentes.

Chaque découpage est une table longue (record, scheme, seed, fold, partition) avec
partition ∈ {train, val, test}. La partition `val` (validation interne) sert à
l'early stopping, au choix du seuil et des hyperparamètres ; `test` n'est
utilisée que pour le rapport final.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _strata(df: pd.DataFrame) -> np.ndarray:
    """Strate = source × label, pour garder dans chaque fold des proportions proches du total.

    Sans cela, un fold pourrait par hasard contenir presque toute la source a
    (71 % d'anormaux) et un autre presque rien, ce qui rendrait les folds incomparables.
    """
    return (df["source"] + "_" + df["label"].astype(str)).to_numpy()


def _inner_split(train: pd.DataFrame, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sépare un ensemble d'entraînement en train / validation interne, groupé et stratifié."""
    n_splits = max(2, round(1 / val_fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(train, _strata(train), train["group"]))
    return train.index[tr_idx].to_numpy(), train.index[va_idx].to_numpy()


def grouped_cv(df: pd.DataFrame, n_folds: int, seed: int, val_fraction: float) -> pd.DataFrame:
    """Validation croisée externe en `n_folds` folds groupés et stratifiés pour une graine."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    parts = []
    for fold, (trv_idx, te_idx) in enumerate(sgkf.split(df, _strata(df), df["group"])):
        trv = df.iloc[trv_idx]
        tr, va = _inner_split(trv, val_fraction, seed + 1000 * (fold + 1))
        part = pd.Series("train", index=df.index)
        part.loc[va] = "val"
        part.loc[df.index[te_idx]] = "test"
        parts.append(pd.DataFrame({"record": df["record"], "scheme": "cv", "seed": seed, "fold": fold, "partition": part}))
    return pd.concat(parts, ignore_index=True)


def leave_one_source_out(df: pd.DataFrame, seed: int, val_fraction: float) -> pd.DataFrame:
    """Un fold par source : la source est entièrement en test, les autres en train/val."""
    parts = []
    for source in sorted(df["source"].unique()):
        trv = df[df["source"] != source]
        tr, va = _inner_split(trv, val_fraction, seed)
        part = pd.Series("test", index=df.index)
        part.loc[tr] = "train"
        part.loc[va] = "val"
        parts.append(pd.DataFrame({"record": df["record"], "scheme": "loso", "seed": seed, "fold": source, "partition": part}))
    return pd.concat(parts, ignore_index=True)


def check_no_leakage(df: pd.DataFrame, splits: pd.DataFrame) -> None:
    """Lève une erreur si un groupe apparaît dans plus d'une partition d'un même fold."""
    m = splits.merge(df[["record", "group"]], on="record")
    n_parts = m.groupby(["scheme", "seed", "fold", "group"])["partition"].nunique()
    leaks = n_parts[n_parts > 1]
    if len(leaks):
        raise AssertionError(f"Fuite : {len(leaks)} groupes répartis sur plusieurs partitions, ex. {leaks.index[:3].tolist()}")
