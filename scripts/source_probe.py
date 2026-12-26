"""Sonde de source : quelle quantité d'information sur la sous-base reste dans l'embedding ?

Pour chaque pli de validation croisée (5 × 3) et chaque run, on calcule l'embedding
moyen temporel du TCN (sortie de `features`, moyenne sur l'enregistrement) pour les
enregistrements d'entraînement et de test du pli. Une régression logistique
multinomiale est entraînée à retrouver la sous-base sur l'entraînement, puis notée
sur le test (exactitude équilibrée). Elle reçoit aussi le label (one-hot), comme
l'adversaire : on mesure donc l'information de source **qui reste une fois la
classe connue**.

Une exactitude plus faible avec l'adversaire, à AUC du label égale, indique que
l'empreinte d'acquisition a été réduite.

Usage :
    python scripts/source_probe.py --runs tcn/base_all tcn/adv_all
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.evaluation.protocol import iter_folds
from pcg_edge.models.tcn import TCNConfig
from pcg_edge.training.trainer import build_model


@torch.no_grad()
def embeddings(model, signals: list[np.ndarray]) -> np.ndarray:
    model.eval()
    return np.stack([model.features(torch.from_numpy(s)[None, None]).mean(-1)[0].numpy() for s in signals])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)

    cfg = load_config()
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    with np.load(cfg["paths"]["results_dir"] / "cache" / "signals_agc_1k.npz") as z:
        sig = {k: z[k] for k in z.files}
    splits = pd.read_csv(cfg["paths"]["splits_dir"] / "cv.csv", dtype={"fold": str})
    rows = []
    for run in args.runs:
        run_dir = cfg["paths"]["results_dir"] / run
        for (scheme, seed, fold), tr, va, te in iter_folds(records, splits):
            model = build_model(TCNConfig())
            model.load_state_dict(torch.load(run_dir / "models" / f"{scheme}_s{seed}_f{fold}.pt", map_location="cpu"))
            x = lambda df: np.hstack([embeddings(model, [sig[r] for r in df["record"]]),
                                      np.eye(2)[df["label"].to_numpy()]])
            probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
            probe.fit(x(tr), tr["source"])
            acc = balanced_accuracy_score(te["source"], probe.predict(x(te)))
            rows.append({"run": run, "seed": seed, "fold": fold, "source_balanced_acc": acc})
            print(run, seed, fold, round(acc, 3), flush=True)
    out = pd.DataFrame(rows)
    out_dir = cfg["paths"]["results_dir"] / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run, g in out.groupby("run"):
        g.to_csv(out_dir / f"source_probe_{run.replace('/', '_')}.csv", index=False)
    per_seed = out.groupby(["run", "seed"]).source_balanced_acc.mean()
    print(per_seed.groupby("run").agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
