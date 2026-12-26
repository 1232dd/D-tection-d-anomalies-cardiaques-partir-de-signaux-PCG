"""Analyse exploratoire du jeu PhysioNet/CinC 2016 (phase 4).

Produit dans results/eda/ :
    records.csv        table des enregistrements (labels, qualité, groupes) + statistiques du signal
    summary.md         tableau récapitulatif par source
    fig_*.png          figures (classes, durées, spectres, exemples)

Usage :
    uv run python scripts/explore_data.py
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sps

from pcg_edge.config import load_config
from pcg_edge.data.audio import load_wav, signal_stats
from pcg_edge.data.records import build_records
from pcg_edge.plotting import CLASS_COLORS, CLASS_NAMES, INK_SECONDARY, MUTED, SEQUENTIAL_CMAP, apply_style

WELCH_NPERSEG = 1024  # 0,51 s à 2 kHz -> résolution de ~2 Hz, suffisante pour situer l'énergie
BAND_LIMITS_HZ = (150, 250, 400, 500)


def compute_stats(df: pd.DataFrame, fs_expected: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Lit chaque WAV, calcule ses statistiques et sa densité spectrale (Welch).

    Renvoie la table enrichie, l'axe des fréquences et la matrice des DSP normalisées
    (chaque DSP est divisée par sa puissance totale pour comparer des formes, pas des gains).
    """
    rows, psds, freqs = [], [], None
    for rec in df.itertuples():
        x, fs = load_wav(rec.path)
        st = signal_stats(x, fs)
        st["fs"] = fs
        freqs, p = sps.welch(x - x.mean(), fs=fs, nperseg=min(WELCH_NPERSEG, len(x)))
        p = p / p.sum()
        for f_lim in BAND_LIMITS_HZ:
            st[f"energy_above_{f_lim}hz"] = float(p[freqs > f_lim].sum())
        psds.append(np.interp(np.arange(0, fs // 2 + 1, 2.0), freqs, p))
        rows.append(st)
    stats = pd.DataFrame(rows, index=df.index)
    if (stats["fs"] != fs_expected).any():
        raise ValueError("Fréquence d'échantillonnage inattendue pour certains fichiers")
    return pd.concat([df, stats], axis=1), np.arange(0, fs_expected // 2 + 1, 2.0), np.vstack(psds)


def fig_classes(df: pd.DataFrame, out) -> None:
    """Nombre d'enregistrements par source et par classe (barres horizontales groupées)."""
    counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(counts))
    h = 0.38
    for i, lab in enumerate([0, 1]):
        ax.barh(y + (i - 0.5) * (h + 0.02), counts[lab], height=h, color=CLASS_COLORS[lab], label=CLASS_NAMES[lab])
    for yi, (src, row) in zip(y, counts.iterrows()):
        prev = row[1] / row.sum()
        ax.text(row.max() + 25, yi, f"{prev:.0%} anormaux", va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(y, [f"training-{s}" for s in counts.index])
    ax.invert_yaxis()
    ax.set_xlabel("Nombre d'enregistrements")
    ax.set_xlim(0, counts.values.max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Répartition des classes par source (n = 3 240)")
    fig.savefig(out)
    plt.close(fig)


def fig_durations(df: pd.DataFrame, out) -> None:
    """Distribution des durées par classe (histogrammes en marches, échelle log)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.logspace(np.log10(df.duration_s.min()), np.log10(df.duration_s.max()), 40)
    for lab in [0, 1]:
        d = df.loc[df.label == lab, "duration_s"]
        ax.hist(d, bins=bins, histtype="step", linewidth=1.6, color=CLASS_COLORS[lab],
                label=f"{CLASS_NAMES[lab]} (médiane {d.median():.1f} s)", density=True)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 30, 60, 120], ["5", "10", "20", "30", "60", "120"])
    ax.set_xlabel("Durée de l'enregistrement (s, échelle log)")
    ax.set_ylabel("Densité")
    ax.legend()
    ax.set_title("Durée des enregistrements par classe")
    fig.savefig(out)
    plt.close(fig)


def fig_durations_by_source(df: pd.DataFrame, out) -> None:
    """Boîtes à moustaches des durées par source : la durée dépend-elle de la source ?"""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    srcs = sorted(df.source.unique())
    data = [df.loc[df.source == s, "duration_s"] for s in srcs]
    ax.boxplot(data, orientation="horizontal", widths=0.5, showfliers=True,
               flierprops={"markersize": 2, "markeredgecolor": MUTED},
               medianprops={"color": CLASS_COLORS[0], "linewidth": 1.6},
               boxprops={"color": INK_SECONDARY}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    ax.set_yticks(range(1, len(srcs) + 1), [f"training-{s}" for s in srcs])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 30, 60, 120], ["5", "10", "20", "30", "60", "120"])
    ax.set_xlabel("Durée (s, échelle log)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Durée des enregistrements par source")
    fig.savefig(out)
    plt.close(fig)


def fig_mean_psd(df: pd.DataFrame, f: np.ndarray, psd: np.ndarray, out) -> None:
    """DSP moyenne normalisée par classe : où se trouve l'énergie utile ?"""
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for lab in [0, 1]:
        m = psd[df.label.values == lab]
        med = np.median(m, axis=0)
        q1, q3 = np.percentile(m, [25, 75], axis=0)
        ax.fill_between(f, q1, q3, color=CLASS_COLORS[lab], alpha=0.15, linewidth=0)
        ax.plot(f, med, color=CLASS_COLORS[lab], label=f"{CLASS_NAMES[lab]} (médiane, IQR)")
    ax.set_yscale("log")
    ax.set_xlim(0, 1000)
    for f_lim in (250, 500):
        ax.axvline(f_lim, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(f_lim + 8, ax.get_ylim()[1] * 0.3, f"{f_lim} Hz", fontsize=7, color=MUTED)
    ax.set_xlabel("Fréquence (Hz)")
    ax.set_ylabel("Puissance relative")
    ax.legend()
    ax.set_title("Densité spectrale de puissance normalisée par classe")
    fig.savefig(out)
    plt.close(fig)


def pick_examples(df: pd.DataFrame, seed: int = 0) -> list[tuple[str, pd.Series]]:
    """Choisit un exemple par (classe, qualité), de façon reproductible et parmi des durées typiques."""
    rng = np.random.default_rng(seed)
    out = []
    for lab in [0, 1]:
        for sqi in [1, 0]:
            sub = df[(df.label == lab) & (df.sqi == sqi) & df.duration_s.between(10, 40)]
            row = sub.iloc[rng.integers(len(sub))]
            q = "bonne qualité" if sqi else "« unsure »"
            out.append((f"{CLASS_NAMES[lab]}, {q} ({row.record})", row))
    return out


def fig_examples(df: pd.DataFrame, out_wave, out_spec) -> None:
    """Exemples de signaux (5 s) et leurs spectrogrammes."""
    ex = pick_examples(df)
    fig_w, axes_w = plt.subplots(len(ex), 1, figsize=(6.4, 6.0), sharex=True)
    fig_s, axes_s = plt.subplots(len(ex), 1, figsize=(6.4, 6.4), sharex=True)
    for (title, row), aw, asp in zip(ex, axes_w, axes_s):
        x, fs = load_wav(row.path)
        seg = x[: 5 * fs]
        t = np.arange(len(seg)) / fs
        aw.plot(t, seg / (np.max(np.abs(seg)) + 1e-12), color=CLASS_COLORS[int(row.label)], linewidth=0.6)
        aw.set_title(title, fontsize=9, loc="left")
        aw.set_ylabel("Ampl. norm.")
        aw.set_ylim(-1.05, 1.05)
        f, tt, s = sps.spectrogram(seg, fs=fs, nperseg=128, noverlap=96)
        asp.pcolormesh(tt, f, 10 * np.log10(s + 1e-12), shading="auto", cmap=SEQUENTIAL_CMAP)
        asp.set_ylim(0, 800)
        asp.set_title(title, fontsize=9, loc="left")
        asp.set_ylabel("Hz")
        asp.grid(False)
    axes_w[-1].set_xlabel("Temps (s)")
    axes_s[-1].set_xlabel("Temps (s)")
    fig_w.suptitle("Exemples de PCG (5 premières secondes)", fontsize=11, fontweight="bold")
    fig_s.suptitle("Spectrogrammes (fenêtre 64 ms, échelle dB)", fontsize=11, fontweight="bold")
    fig_w.tight_layout()
    fig_s.tight_layout()
    fig_w.savefig(out_wave)
    fig_s.savefig(out_spec)
    plt.close(fig_w)
    plt.close(fig_s)


def summary_table(df: pd.DataFrame) -> str:
    """Tableau Markdown récapitulatif par source et au total."""
    def agg(g: pd.DataFrame) -> dict:
        return {
            "Enreg.": len(g),
            "Anormaux": f"{g.label.sum()} ({g.label.mean():.1%})",
            "Unsure": f"{(g.sqi == 0).sum()} ({(g.sqi == 0).mean():.1%})",
            "Groupes": g.group.nunique(),
            "Durée min / méd. / max (s)": f"{g.duration_s.min():.1f} / {g.duration_s.median():.1f} / {g.duration_s.max():.1f}",
            "Total (h)": f"{g.duration_s.sum() / 3600:.2f}",
            "RMS méd.": f"{g.rms.median():.3f}",
            "Écrêtés (>0,1 %)": int((g.clip_frac > 0.001).sum()),
            "Énergie > 500 Hz (méd.)": f"{g.energy_above_500hz.median():.2%}",
        }
    rows = {f"training-{s}": agg(g) for s, g in df.groupby("source")}
    rows["Total"] = agg(df)
    return pd.DataFrame(rows).T.to_markdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="fichier YAML (défaut : configs/default.yaml)")
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    out_dir = cfg["paths"]["results_dir"] / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    df, f, psd = compute_stats(df, cfg["data"]["fs"])
    df.drop(columns="path").to_csv(out_dir / "records.csv", index=False)

    apply_style()
    fig_classes(df, out_dir / "fig_classes_par_source.png")
    fig_durations(df, out_dir / "fig_durees_par_classe.png")
    fig_durations_by_source(df, out_dir / "fig_durees_par_source.png")
    fig_mean_psd(df, f, psd, out_dir / "fig_dsp_par_classe.png")
    fig_examples(df, out_dir / "fig_exemples_signaux.png", out_dir / "fig_exemples_spectrogrammes.png")

    table = summary_table(df)
    (out_dir / "summary.md").write_text(
        "# Récapitulatif du jeu de données (généré par scripts/explore_data.py)\n\n" + table + "\n", encoding="utf-8"
    )
    print(table)
    print(f"\nNaN : {int(df.has_nan.sum())} | fichiers vides : {int((df.n_samples == 0).sum())} | "
          f"silence > 20 % : {int((df.silent_frac > 0.2).sum())}")


if __name__ == "__main__":
    main()
