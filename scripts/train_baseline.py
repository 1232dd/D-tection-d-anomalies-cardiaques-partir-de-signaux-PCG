"""Baseline : caractéristiques manuelles + régression logistique / forêt aléatoire (phase 4).

Étapes :
  1. prétraitement + extraction des caractéristiques pour chaque enregistrement
     (mis en cache ; le temps de calcul est mesuré, car le coût amont compte) ;
  2. validation croisée groupée 5 folds × 3 graines + leave-one-source-out ;
  3. hyperparamètre et seuil choisis sur la validation interne uniquement ;
  4. sauvegarde des prédictions, des métriques et d'un modèle (test de rechargement).

Usage :
    uv run python scripts/train_baseline.py
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pcg_edge.config import load_config
from pcg_edge.data.audio import load_wav
from pcg_edge.data.records import build_records
from pcg_edge.evaluation.metrics import binary_metrics
from pcg_edge.evaluation.protocol import run_scheme, summarize
from pcg_edge.features.handcrafted import extract_features
from pcg_edge.preprocessing.signal import preprocess, rms_normalize

LOGREG_C_GRID = (0.01, 0.1, 1.0, 10.0)  # recherche limitée : 4 valeurs sur 3 ordres de grandeur


def compute_features(records: pd.DataFrame, cache) -> pd.DataFrame:
    """Calcule (ou relit) les caractéristiques et le temps de calcul par enregistrement."""
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for r in records.itertuples():
        x, fs = load_wav(r.path)
        t0 = time.perf_counter()
        f = extract_features(rms_normalize(preprocess(x, fs)))
        dt = time.perf_counter() - t0
        rows.append({"record": r.record, **f, "extract_time_s": dt, "audio_s": len(x) / fs})
    feats = pd.DataFrame(rows)
    feats.to_csv(cache, index=False)
    return feats


def make_fit_predict(feat_cols: list[str], kind: str):
    """Fabrique la fonction fit_predict d'un type de modèle pour protocol.run_scheme."""

    def build(c: float):
        if kind == "logreg":
            return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000))
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=0)

    def fit_predict(tr, va, te):
        Xtr, Xva, Xte = (d[feat_cols].to_numpy() for d in (tr, va, te))
        ytr, yva = tr["label"].to_numpy(), va["label"].to_numpy()
        grid = LOGREG_C_GRID if kind == "logreg" else (None,)
        best, best_auc = None, -1.0
        for c in grid:  # sélection de l'hyperparamètre sur la validation interne (AUC, indépendante du seuil)
            m = build(c).fit(Xtr, ytr)
            auc = binary_metrics(yva, np.zeros_like(yva), m.predict_proba(Xva)[:, 1])["auc"]
            if auc > best_auc:
                best, best_auc = m, auc
        return {"main": (best.predict_proba(Xva)[:, 1], best.predict_proba(Xte)[:, 1])}

    return fit_predict


def main() -> None:
    cfg = load_config()
    out = cfg["paths"]["results_dir"] / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    feats = compute_features(records, out / "features.csv")
    feat_cols = [c for c in feats.columns if c not in ("record", "extract_time_s", "audio_s")]
    if feats[feat_cols].isna().any().any() or not np.isfinite(feats[feat_cols].to_numpy()).all():
        raise ValueError("Caractéristiques non finies")
    data = records.merge(feats, on="record")

    splits = pd.concat([pd.read_csv(cfg["paths"]["splits_dir"] / f"{s}.csv", dtype={"fold": str}) for s in ("cv", "loso")])

    report = {"features": feat_cols, "n_features": len(feat_cols)}
    cost = feats["extract_time_s"] / feats["audio_s"]
    report["feature_cost_ms_per_audio_s"] = {"median": 1e3 * cost.median(), "p95": 1e3 * cost.quantile(0.95),
                                             "machine": "Mac Apple M5, CPU, 1 thread Python (scipy)"}
    for kind in ("logreg", "rf"):
        pred = run_scheme(data, splits, make_fit_predict(feat_cols, kind))
        pred.to_csv(out / f"predictions_{kind}.csv", index=False)
        summ = summarize(pred)
        for name, df in summ.items():
            df.to_csv(out / f"metrics_{kind}_{name}.csv")
        ps = summ["per_seed"].loc["cv"]
        loso = summ["per_fold"].loc["loso"].droplevel(0)
        report[kind] = {
            "cv_macc_mean": ps["macc"].mean(), "cv_macc_std": ps["macc"].std(),
            "cv_se_mean": ps["se"].mean(), "cv_sp_mean": ps["sp"].mean(), "cv_auc_mean": ps["auc"].mean(),
            "cv_sqi1_macc_mean": summ["per_seed_sqi1"].loc["cv"]["macc"].mean(),
            "cv_fold_macc_std": summ["per_fold"].loc["cv"]["macc"].std(),
            "loso_macc_by_source": loso["macc"].round(4).to_dict(),
            "loso_macc_mean": loso["macc"].mean(),
        }
        print(f"[{kind}] CV MAcc {ps['macc'].mean():.3f} ± {ps['macc'].std():.3f} | "
              f"LOSO {loso['macc'].round(3).to_dict()}")

    # Modèle final sauvegardé (fold 0, graine 0) pour vérifier sauvegarde / rechargement
    sp = splits[(splits.scheme == "cv") & (splits.seed == 0) & (splits.fold == "0")]
    tr = data[data.record.isin(sp.loc[sp.partition == "train", "record"])]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    model.fit(tr[feat_cols].to_numpy(), tr["label"].to_numpy())
    joblib.dump({"model": model, "features": feat_cols}, out / "logreg_cv_seed0_fold0.joblib")

    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_features", "feature_cost_ms_per_audio_s")}, indent=2))


if __name__ == "__main__":
    main()
