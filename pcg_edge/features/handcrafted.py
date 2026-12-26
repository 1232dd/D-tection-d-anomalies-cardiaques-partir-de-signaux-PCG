"""Caractéristiques manuelles peu coûteuses pour la baseline (famille 1 de l'énoncé, p. 20).

Choix :
- **Pas de segmentation S1/S2** (Springer) : trop coûteuse pour un MCU, et
  Zabihi et al. 2016 (2e du challenge) montrent qu'on peut s'en passer.
- **Pas de durée ni d'amplitude absolue** : l'EDA montre qu'elles identifient la
  source (b ≈ 8 s, a ≈ 35 s ; RMS ×8 entre sources). Les inclure laisserait le
  classifieur apprendre la source au lieu de la pathologie.
- Caractéristiques calculées sur le signal prétraité (1 kHz) et normalisé en RMS.

Familles :
1. Temporelles : taux de passage par zéro, aplatissement (kurtosis), asymétrie.
2. Enveloppe : régularité du rythme (pic d'autocorrélation de l'enveloppe) et
   fréquence cardiaque estimée.
3. Spectrales (Welch) : énergie relative par bande, centroïde, entropie spectrale.
4. Variabilité : écart-type, entre trames de 1 s, des énergies de bande. Un souffle
   persistant élève l'énergie entre S1 et S2 de façon régulière.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import stats

from pcg_edge.preprocessing.signal import FS_OUT

BANDS_HZ = ((25, 45), (45, 80), (80, 150), (150, 250), (250, 400))
ENV_FS = 50  # Hz : fréquence de l'enveloppe, largement suffisante pour un rythme < 4 Hz


def _envelope(x: np.ndarray, fs: int) -> np.ndarray:
    """Enveloppe d'énergie : redressement, lissage passe-bas 20 Hz, sous-échantillonnage à 50 Hz."""
    sos = sps.butter(2, 20, fs=fs, output="sos")
    env = sps.sosfilt(sos, np.abs(x))
    return env[:: fs // ENV_FS]


def _rhythm(env: np.ndarray) -> tuple[float, float]:
    """Pic d'autocorrélation de l'enveloppe entre 0,3 et 2 s (30 à 200 bpm).

    Retourne (hauteur du pic, fréquence cardiaque en bpm). Un pic élevé indique
    des cycles réguliers et bien marqués ; un pic bas, du bruit ou une arythmie.
    """
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1 :]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    lo, hi = int(0.3 * ENV_FS), min(int(2.0 * ENV_FS), len(ac) - 1)
    if hi <= lo:
        return 0.0, 0.0
    k = lo + int(np.argmax(ac[lo:hi]))
    return float(ac[k]), 60.0 * ENV_FS / k


def _band_energies(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, p = sps.welch(x, fs=fs, nperseg=min(512, len(x)))
    e = np.array([p[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS_HZ])
    return f, p, e


def extract_features(x: np.ndarray, fs: int = FS_OUT) -> dict[str, float]:
    """Vecteur de caractéristiques d'un enregistrement prétraité et normalisé en RMS."""
    feats: dict[str, float] = {}
    feats["zcr"] = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    feats["kurtosis"] = float(stats.kurtosis(x))
    feats["skewness"] = float(stats.skew(x))

    env = _envelope(x, fs)
    feats["env_cv"] = float(env.std() / (env.mean() + 1e-8))
    feats["rhythm_peak"], feats["heart_rate_bpm"] = _rhythm(env)

    f, p, e = _band_energies(x, fs)
    rel = e / (e.sum() + 1e-12)
    for (lo, hi), r in zip(BANDS_HZ, rel):
        feats[f"log_rel_energy_{lo}_{hi}"] = float(np.log(r + 1e-8))
    pn = p / (p.sum() + 1e-12)
    feats["spectral_centroid"] = float(np.sum(f * pn))
    feats["spectral_entropy"] = float(-np.sum(pn * np.log(pn + 1e-12)) / np.log(len(pn)))

    # Variabilité des énergies de bande d'une seconde à l'autre
    n_sec = len(x) // fs
    if n_sec >= 2:
        per_sec = np.array([_band_energies(x[i * fs : (i + 1) * fs], fs)[2] for i in range(n_sec)])
        per_sec = np.log(per_sec / (per_sec.sum(axis=1, keepdims=True) + 1e-12) + 1e-8)
        for (lo, hi), s in zip(BANDS_HZ, per_sec.std(axis=0)):
            feats[f"std_log_rel_energy_{lo}_{hi}"] = float(s)
    else:
        for lo, hi in BANDS_HZ:
            feats[f"std_log_rel_energy_{lo}_{hi}"] = 0.0
    return feats
