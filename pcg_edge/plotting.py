"""Style graphique commun à toutes les figures du projet (article et présentation).

Palette : deux classes (normal, anormal), donc les deux premiers emplacements
d'une palette catégorielle validée pour le daltonisme (bleu, orange), toujours
dans cet ordre. Les textes restent en encre neutre, jamais à la couleur des séries.
"""

from __future__ import annotations

import matplotlib as mpl

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CLASS_COLORS = {0: "#2a78d6", 1: "#eb6834"}  # 0 = normal (bleu), 1 = anormal (orange)
CLASS_NAMES = {0: "Normal", 1: "Anormal"}
SEQUENTIAL_CMAP = "Blues"  # une seule teinte, clair -> foncé, pour les magnitudes


def apply_style() -> None:
    """Applique le style : marques fines, grille discrète, pas de cadre superflu."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.2,
            "font.size": 9,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
