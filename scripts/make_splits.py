"""Génère et sauvegarde les découpages (validation croisée groupée + leave-one-source-out).

Les identifiants de chaque partition sont écrits dans results/splits/ (fichiers
CSV légers, versionnés), pour que toutes les expériences utilisent exactement
les mêmes découpages.

Usage :
    uv run python scripts/make_splits.py
"""

from __future__ import annotations

import pandas as pd

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.data.splits import check_no_leakage, grouped_cv, leave_one_source_out


def main() -> None:
    cfg = load_config()
    out = cfg["paths"]["splits_dir"]
    out.mkdir(parents=True, exist_ok=True)
    df = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    s = cfg["splits"]

    cv = pd.concat([grouped_cv(df, s["n_folds"], seed, s["inner_val_fraction"]) for seed in s["seeds"]])
    loso = leave_one_source_out(df, s["seeds"][0], s["inner_val_fraction"])
    for name, sp in (("cv", cv), ("loso", loso)):
        check_no_leakage(df, sp)
        sp.to_csv(out / f"{name}.csv", index=False)

    df.drop(columns="path").to_csv(out / "records.csv", index=False)

    # Résumé : taille et prévalence de chaque partition, pour vérifier l'équilibre des folds
    m = pd.concat([cv, loso]).merge(df[["record", "label"]], on="record")
    summ = m.groupby(["scheme", "seed", "fold", "partition"])["label"].agg(n="size", prevalence="mean").unstack("partition")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
