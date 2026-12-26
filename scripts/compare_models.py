"""Tableau comparatif de tous les modèles évalués (baseline + runs TCN).

Lit les prédictions sauvegardées (aucun réentraînement) et produit
results/comparison.md et results/comparison.csv.

Pour chaque modèle et mode d'inférence :
    MAcc CV (moyenne ± écart-type sur les graines), Se, Sp, AUC,
    MAcc macro-source, AUC par source (CV), MAcc LOSO par source et moyenne,
    paramètres, MACs par seconde d'audio, coût moyen par enregistrement.

Le coût « fenêtres » d'un enregistrement de durée D vaut
    n_fenêtres(D) × 5 s × MACs/s, avec n_fenêtres = 1 + floor((D - 5) / 1),
contre D × MACs/s en flux.

Usage :
    uv run python scripts/compare_models.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pcg_edge.config import load_config
from pcg_edge.evaluation.protocol import summarize


def describe(pred: pd.DataFrame, suffix: str) -> dict:
    s = summarize(pred, suffix)
    row: dict = {}
    if "cv" in pred.scheme.unique():
        ps = s["per_seed"].loc["cv"]
        row.update({
            "MAcc CV": f"{ps['macc'].mean():.3f} ± {ps['macc'].std():.3f}",
            "Se": round(ps["se"].mean(), 3), "Sp": round(ps["sp"].mean(), 3), "AUC": round(ps["auc"].mean(), 3),
            "MAcc SQI=1": round(s["per_seed_sqi1"].loc["cv"]["macc"].mean(), 3),
            "MAcc macro-source": round(s["macc_macro_source"].loc["cv"]["macc_macro_source"].mean(), 3),
        })
        auc = s["per_source"].loc["cv"]["auc"].groupby(level="source").mean()
        row.update({f"AUC {k}": round(v, 2) for k, v in auc.items()})
    if "loso" in pred.scheme.unique():
        lm = s["per_fold"].loc["loso"]["macc"].droplevel(0)
        row.update({f"LOSO {k}": round(v, 2) for k, v in lm.items()})
        row["LOSO moy."] = round(lm.mean(), 3)
    return row


def main() -> None:
    cfg = load_config()
    res = cfg["paths"]["results_dir"]
    durations = pd.read_csv(res / "eda" / "records.csv").set_index("record")["duration_s"]
    rows = []
    for kind in ("logreg", "rf"):
        p = res / "baseline" / f"predictions_{kind}.csv"
        if p.exists():
            rows.append({"Modèle": f"Baseline {kind}", "Mode": "enreg. entier",
                         **describe(pd.read_csv(p, dtype={"fold": str}), ""), "Param.": "18 caract."})
    labels = {"tcn": {"main": "flux", "win": "fenêtres 5 s / 1 s"},
              "mfcc_cnn": {"main": "fenêtres 5 s / 2,5 s", "full": "enreg. entier"}}
    for kind in ("mfcc_cnn", "tcn"):
        for d in sorted((res / kind).glob("*/")):
            if not (d / "predictions.csv").exists() or not (d / "report.json").exists():
                continue
            pred = pd.read_csv(d / "predictions.csv", dtype={"fold": str})
            rep = json.loads((d / "report.json").read_text())
            dur = durations.loc[pred["record"].unique()].to_numpy()
            if "modes" in rep:  # format courant (scripts/train_net.py)
                costs = {m: v["mmac_per_record_mean"] for m, v in rep["modes"].items()}
            else:  # premier run TCN (ancien format) : coût recalculé à partir des MACs par seconde
                mps = rep["macs_per_audio_second"]
                n_win = 1 + np.floor(np.maximum(dur - 5.0, 0) / 1.0)
                costs = {"main": (dur * mps).mean() / 1e6, "win": (n_win * 5.0 * mps).mean() / 1e6}
            for mode, cost in costs.items():
                sfx = "" if mode == "main" else f"_{mode}"
                rows.append({"Modèle": f"{kind} {d.name}", "Mode": labels[kind][mode], **describe(pred, sfx),
                             "Param.": rep["params_folded"], "MMAC / enreg. (moy.)": round(cost, 1)})
    table = pd.DataFrame(rows)
    table.to_csv(res / "comparison.csv", index=False)
    md = ("# Comparaison des modèles (généré par scripts/compare_models.py)\n\n"
          "Protocole : voir le papier. MAcc CV = moyenne ± écart-type sur 3 graines "
          "(prédictions de test regroupées par graine). AUC par source et LOSO : voir le papier.\n\n"
          + table.to_markdown(index=False) + "\n")
    (res / "comparison.md").write_text(md, encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
