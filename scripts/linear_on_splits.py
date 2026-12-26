"""Modèles linéaires et baselines « source seule » évalués dans les découpages communs.

Les pipelines sont ceux de `pcg_project` (régression logistique équilibrée et SVM
linéaire C=1 sur les caractéristiques MFCC + statistiques du signal), avec leur
prototype INT8. Ils passent par exactement le même protocole que les réseaux :
validation croisée groupée 5 × 3 et leave-one-source-out × 3, seuil choisi sur la
validation de chaque pli, métriques de `pcg_edge.evaluation.report`.

Baselines « source seule » (chiffrent le raccourci d'acquisition) :
- `source_id`   : régression logistique sur la seule identité de la sous-base (one-hot).
                  En leave-one-source-out, la sous-base de test est inconnue : score
                  constant, AUC et MAcc de 0,5 par construction.
- `acquisition` : régression logistique sur des indices d'acquisition seuls
                  (décalage DC, crête, fichier à pleine échelle, durée, RMS brute).

Contrôle de l'adaptateur (`--check`) : SVM sur A–E, leave-one-source-out, seuil 0,
comparable au rapport d'avancement (MAcc regroupée ≈ 0,62).

Usage :
    python scripts/linear_on_splits.py            # -> results/linear/
    python scripts/linear_on_splits.py --check
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.evaluation.protocol import iter_folds, assemble
from pcg_edge.evaluation.report import per_fold_metrics, summary
from pcg_project.model import make_float_model, make_linear_svm_model, quantize_model
from pcg_project.train import _assemble_feature_sets

FEATURE_SETS = ("mfcc_plus_spectral", "mfcc_plus_signal")


def load_linear_features(path) -> dict[str, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        sets = _assemble_feature_sets(z["mfcc_features"].astype(np.float32), z["signal_features"].astype(np.float32))
        ids = z["record_ids"]
    return {k: pd.DataFrame(v, index=ids) for k, v in sets.items()}


def acquisition_features(eda: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"dc_offset": eda["dc_offset"], "peak": eda["peak"],
                         "full_scale": (eda["peak"] >= 0.999).astype(float),
                         "log_duration": np.log(eda["duration_s"]), "log_rms": np.log(eda["rms"] + 1e-9)})


def _decision(model, x):
    return model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]


def run(records, splits, feats: pd.DataFrame, make_model, int8: bool = False) -> pd.DataFrame:
    out = []
    for key, tr, va, te in iter_folds(records, splits):
        x = lambda df: feats.loc[df["record"]].to_numpy()
        m = make_model().fit(x(tr), tr["label"].to_numpy())
        if int8:
            m = quantize_model(m)
        out.append(assemble(key, va, te, {"main": (_decision(m, x(va)), _decision(m, x(te)))}))
    return pd.concat(out, ignore_index=True)


def run_source_id(records, splits) -> pd.DataFrame:
    out = []
    sources = sorted(records["source"].unique())
    onehot = pd.get_dummies(records.set_index("record")["source"]).reindex(columns=sources, fill_value=0).astype(float)
    for key, tr, va, te in iter_folds(records, splits):
        x = lambda df: onehot.loc[df["record"]].to_numpy()
        m = LogisticRegression(class_weight="balanced", max_iter=1000).fit(x(tr), tr["label"].to_numpy())
        out.append(assemble(key, va, te, {"main": (m.decision_function(x(va)), m.decision_function(x(te)))}))
    return pd.concat(out, ignore_index=True)


def check(cfg, records, feats) -> None:
    """SVM C=1, mfcc_plus_spectral, A–E, une sous-base tenue à l'écart, seuil 0."""
    from pcg_project.metrics import binary_metrics as bm
    rec = records[records.source != "f"]
    f = feats["mfcc_plus_spectral"]
    preds, labels = [], []
    for s in sorted(rec.source.unique()):
        tr, te = rec[rec.source != s], rec[rec.source == s]
        m = make_linear_svm_model(42, "balanced", 1.0).fit(f.loc[tr.record].to_numpy(), tr.label.to_numpy())
        preds.append((m.decision_function(f.loc[te.record].to_numpy()) >= 0).astype(int))
        labels.append(te.label.to_numpy())
    r = bm(np.concatenate(labels), np.concatenate(preds))
    print(f"Contrôle adaptateur (A–E, seuil 0) : MAcc regroupée = {r.macc:.3f} (rapport : 0,629 pour cette représentation)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="results/features.npz")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    feats = load_linear_features(args.features)
    if args.check:
        check(cfg, records, feats)
        return
    splits = pd.concat([pd.read_csv(cfg["paths"]["splits_dir"] / f"{s}.csv", dtype={"fold": str}) for s in ("cv", "loso")])
    eda = pd.read_csv(cfg["paths"]["results_dir"] / "eda" / "records.csv").set_index("record")
    out_dir = cfg["paths"]["results_dir"] / "linear"
    out_dir.mkdir(parents=True, exist_ok=True)

    acq = acquisition_features(eda)
    models = {
        "source_id": lambda: run_source_id(records, splits),
        "acquisition": lambda: run(records, splits, acq,
                                   lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))),
    }
    for fs in FEATURE_SETS:
        models[f"logreg_{fs}"] = lambda fs=fs: run(records, splits, feats[fs], lambda: make_float_model(42))
        models[f"svm_{fs}"] = lambda fs=fs: run(records, splits, feats[fs], lambda: make_linear_svm_model(42, "balanced", 1.0))
        models[f"svm_{fs}_int8"] = lambda fs=fs: run(records, splits, feats[fs],
                                                    lambda: make_linear_svm_model(42, "balanced", 1.0), int8=True)
    rows, folds = [], []
    for name, fn in models.items():
        pred = fn()
        pred.to_csv(out_dir / f"predictions_{name}.csv", index=False)
        s = summary(pred).reset_index().assign(model=name)
        rows.append(s)
        folds.append(per_fold_metrics(pred).assign(model=name))
        print(name, s[["scheme", "macc_mean", "auc_mean", "macc_macro_source_mean"]].round(3).to_dict("records"), flush=True)
    pd.concat(rows, ignore_index=True).to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(out_dir / "per_fold.csv", index=False)


if __name__ == "__main__":
    main()
