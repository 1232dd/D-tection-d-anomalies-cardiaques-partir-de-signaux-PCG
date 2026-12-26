"""Génère les figures et tableaux LaTeX du papier à partir des résultats (results/).

Chaque chiffre du papier provient d'un fichier de results/ via ce script.

Usage :
    python scripts/make_figures.py      # -> paper/figs/*.pdf, paper/tables/*.tex
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pcg_edge.config import load_config
from pcg_edge.evaluation.report import summary

PAPER = Path("paper")
FIGS, TABLES = PAPER / "figs", PAPER / "tables"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})


def fmt(m, s=None, d=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "--"
    out = f"{m:.{d}f}" if s is None or np.isnan(s) else f"{m:.{d}f}$\\pm${s:.{d}f}"
    return out.replace(".", "{,}")


def run_summary(results: Path, run: str) -> pd.DataFrame | None:
    p = results / run / "predictions.csv"
    if not p.exists():
        return None
    pred = pd.read_csv(p, dtype={"fold": str})
    if pred.groupby("scheme").seed.nunique().min() < 3:
        return None
    return summary(pred)


def table_models(results: Path) -> None:
    lin = pd.read_csv(results / "linear" / "metrics.csv").set_index(["model", "scheme"])
    rows = [("Source seule (identité)", "lin", "source_id", "--"),
            ("Source seule (acquisition)", "lin", "acquisition", "6"),
            ("LogReg MFCC+signal \\cite{rapport}", "lin", "logreg_mfcc_plus_signal", "43"),
            ("SVM MFCC+signal \\cite{rapport}", "lin", "svm_mfcc_plus_signal", "43"),
            ("SVM MFCC+signal INT8", "lin", "svm_mfcc_plus_signal_int8", "43"),
            ("CNN MFCC (fenêtres 5 s)", "run", "mfcc_cnn/main_all", "9\\,906"),
            ("TCN causal, $\\lambda=0$", "run", "tcn/base_all", "9\\,425"),
            ("TCN causal + adversaire", "run", "tcn/adv_all", "9\\,425")]
    lines = []
    for label, kind, key, params in rows:
        if kind == "lin":
            if (key, "cv") not in lin.index:
                continue
            get = lambda sch, c: (lin.loc[(key, sch), f"{c}_mean"], lin.loc[(key, sch), f"{c}_std"])
        else:
            s = run_summary(results, key)
            if s is None:
                continue
            get = lambda sch, c, s=s: (s.loc[sch, f"{c}_mean"], s.loc[sch, f"{c}_std"])
        cells = [fmt(*get(sch, c)) for sch in ("cv", "loso") for c in ("macc", "auc", "macc_macro_source")]
        lines.append(f"{label} & {params} & " + " & ".join(cells) + r" \\")
    body = "\n".join(lines)
    TABLES.joinpath("models.tex").write_text(
        "\\begin{table*}[t]\\centering\\caption{Comparaison à protocole égal (moyenne $\\pm$ écart-type sur 3 graines). "
        "VC : validation croisée groupée 5 plis ; LOSO : sous-base tenue à l'écart (A--F). AUC calculée dans chaque "
        "modèle (par pli en VC, par sous-base en LOSO) puis moyennée ; seuil choisi sur la validation de chaque pli.}"
        "\\label{tab:models}\\small\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{lrcccccc}\\toprule\n"
        " & & \\multicolumn{3}{c}{VC groupée} & \\multicolumn{3}{c}{LOSO (source inédite)}\\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
        "Modèle & Param. & MAcc & AUC & MAcc macro & MAcc & AUC & MAcc macro\\\\\\midrule\n"
        f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table*}}\n", encoding="utf-8")


VARIANT_LABELS = {"main": "FP32 (référence)", "fp32_onnx": "FP32 ONNX", "int8": "INT8 (PTQ statique)",
                  "prune50": "Pruning 50\\,\\% (1$\\times$1)", "student": "Élève $\\approx$4\\,k sans KD",
                  "student_kd": "Élève $\\approx$4\\,k + KD", "student_kd_int8": "Élève + KD + INT8"}


def table_compression(results: Path, name: str) -> pd.DataFrame | None:
    d = results / "compression" / name
    if not (d / "summary.csv").exists():
        return None
    s = pd.read_csv(d / "summary.csv").set_index(["variant", "scheme"])
    c = pd.read_csv(d / "costs.csv").set_index("variant")
    c.loc["main"] = c.loc["fp32_onnx"]
    lines = []
    for v, label in VARIANT_LABELS.items():
        if (v, "cv") not in s.index or v == "fp32_onnx":
            continue
        cells = []
        for sch in ("cv", "loso"):
            cells += [fmt(s.loc[(v, sch), "auc_mean"], s.loc[(v, sch), "auc_std"]),
                      "--" if v == "main" else fmt(s.loc[(v, sch), "d_auc_mean"], s.loc[(v, sch), "d_auc_std"])]
        cost = c.loc[v] if v in c.index else None
        nz = f"{int(cost['nonzero_params']):,}".replace(",", "\\,") if cost is not None else "--"
        size = (f"{cost['onnx_bytes'] / 1024:.1f} / {cost['onnx_gzip_bytes'] / 1024:.1f}".replace(".", "{,}")
                if cost is not None else "--")
        lat = f"{cost['latency_ms_per_5s']:.2f}".replace(".", "{,}") if cost is not None else "--"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {nz} & {size} & {lat}" + r" \\")
    TABLES.joinpath("compression.tex").write_text(
        "\\begin{table*}[t]\\centering\\caption{Compression du TCN avec adversaire (33 plis). $\\Delta$ : écart apparié "
        "pli par pli avec FP32, moyenne $\\pm$ écart-type sur 3 graines. Paramètres non nuls avant fusion des BatchNorm (9\\,937 pour le TCN, soit 9\\,425 après fusion) ; taille "
        "ONNX brute / gzip ; latence onnxruntime 1 thread pour 5 s de signal (CPU de l'ordinateur).}\\label{tab:compression}"
        "\\small\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{lcccccrr}\\toprule\n"
        " & \\multicolumn{2}{c}{VC groupée} & \\multicolumn{2}{c}{LOSO} & & & \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Variante & AUC & $\\Delta$AUC & AUC & $\\Delta$AUC & Non nuls & Ko (brut/gzip) & ms/5\\,s\\\\\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n", encoding="utf-8")
    return s.reset_index().merge(c.reset_index(), on="variant", how="left")


def fig_tradeoff(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    styles = {"cv": ("tab:blue", "o", "VC groupée"), "loso": ("tab:red", "s", "Source inédite (LOSO)")}
    short = {"main": "FP32", "int8": "INT8", "prune50": "Prune50", "student": "Élève", "student_kd": "Élève+KD",
             "student_kd_int8": "Élève+KD+INT8"}
    for sch, (col, mk, lab) in styles.items():
        d = df[(df.scheme == sch) & df.variant.isin(short)]
        x = d["onnx_gzip_bytes"] / 1024
        ax.errorbar(x, d["auc_mean"], yerr=d["auc_std"], fmt=mk, color=col, ms=3.5, capsize=2, lw=0.8, label=lab)
        if sch == "loso":
            for xi, yi, v in zip(x, d["auc_mean"], d["variant"]):
                ax.annotate(short[v], (xi, yi), fontsize=5.5, xytext=(3, -7), textcoords="offset points")
    ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Taille du modèle ONNX compressé (Ko, gzip)")
    ax.set_ylabel("AUC (moyenne intra-modèle)")
    ax.legend(frameon=False, fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "tradeoff.pdf")
    plt.close(fig)


def fig_bias(results: Path) -> dict:
    eda = pd.read_csv(results / "eda" / "records.csv")
    e = eda[eda.source == "e"]
    full = e.groupby("label").apply(lambda g: (g.peak >= 0.999).mean(), include_groups=False)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7))
    axes[0].bar(["normal", "anormal"], [full[0] * 100, full[1] * 100], color=["tab:green", "tab:red"])
    axes[0].set_ylabel("% fichiers à pleine échelle")
    axes[0].set_title("training-e", fontsize=7)
    for lab, col in ((0, "tab:green"), (1, "tab:red")):
        axes[1].hist(e[e.label == lab].dc_offset * 1e3, bins=40, alpha=0.6, color=col, density=True,
                     label="anormal" if lab else "normal")
    axes[1].set_xlabel("décalage DC ($\\times 10^{-3}$)")
    axes[1].set_xlim(-0.02e3 * 0.5, 0.04e3)
    axes[1].legend(frameon=False, fontsize=6)
    axes[1].set_yticks([])
    fig.tight_layout()
    fig.savefig(FIGS / "bias_e.pdf")
    plt.close(fig)
    return {"full_scale_normal": float(full[0]), "full_scale_abnormal": float(full[1])}


def table_probe(results: Path) -> dict | None:
    files = sorted((results / "probe").glob("source_probe_*.csv"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files])
    ps = d.groupby(["run", "seed"]).source_balanced_acc.mean().groupby("run").agg(["mean", "std"])
    return ps.round(4).to_dict("index")


def main() -> None:
    cfg = load_config()
    results = cfg["paths"]["results_dir"]
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    numbers = {"bias": fig_bias(results)}
    table_models(results)
    comp = table_compression(results, "tcn_adv_all")
    if comp is not None:
        fig_tradeoff(comp)
    numbers["probe"] = table_probe(results)
    dep = results / "compression" / "tcn_adv_all" / "deployment.json"
    if dep.exists():
        numbers["deployment"] = json.loads(dep.read_text())
    (PAPER / "numbers.json").write_text(json.dumps(numbers, indent=2, ensure_ascii=False))
    print(json.dumps(numbers, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
