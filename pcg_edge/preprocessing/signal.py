"""Prétraitement commun à tous les modèles.

Chaîne : PCG 2 kHz -> passe-bande causal 25–400 Hz -> décimation ×2 -> 1 kHz.

Choix et justification :
- **Filtres causaux** (scipy.signal.sosfilt, pas filtfilt) : un microcontrôleur
  ne connaît pas les échantillons futurs. Entraîner sur un signal filtré en
  avant-arrière puis déployer un filtre causal créerait un décalage de
  distribution entre l'entraînement et la cible.
- **25 Hz** en bas : supprime la composante continue (jusqu'à 0,44 de décalage
  observé en EDA) et les dérives lentes (respiration, mouvement).
- **400 Hz** en haut : l'énergie au-delà de 500 Hz est médiane à 0,04 % (EDA),
  mais la DSP des anormaux dépasse celle des normaux entre 250 et 800 Hz.
  400 Hz suit la littérature (Potes et al. 2016) et sert aussi de filtre
  anti-repliement avant la décimation à 1 kHz (Nyquist 500 Hz).
- **Ordre 4** (Butterworth, sections du second ordre) : 2 biquads par côté,
  soit environ 20 multiplications par échantillon, coût négligeable sur MCU.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

FS_IN = 2000
DECIM = 2
FS_OUT = FS_IN // DECIM
BAND_HZ = (25.0, 400.0)
ORDER = 4


def design_bandpass(fs: int = FS_IN, band: tuple[float, float] = BAND_HZ, order: int = ORDER) -> np.ndarray:
    """Coefficients SOS d'un passe-bande de Butterworth (stables numériquement)."""
    return sps.butter(order, band, btype="bandpass", fs=fs, output="sos")


_SOS = design_bandpass()


def preprocess(x: np.ndarray, fs: int = FS_IN) -> np.ndarray:
    """Filtre (causal) puis décime : renvoie le signal à 1 kHz en float32.

    Pas de normalisation d'amplitude ici : elle dépend du modèle (statistiques
    par enregistrement pour la baseline, normalisation adaptée au flux pour le
    TCN) et est donc faite plus loin.
    """
    if fs != FS_IN:
        raise ValueError(f"fs={fs} Hz, {FS_IN} Hz attendu")
    y = sps.sosfilt(_SOS, x.astype(np.float64))
    return y[::DECIM].astype(np.float32)


def rms_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Divise par la RMS du signal. Le gain dépend fortement de la source
    (RMS médiane de 0,025 sur d à 0,211 sur b) : sans normalisation, l'amplitude
    deviendrait un indice de source, donc un raccourci."""
    return (x / (np.sqrt(np.mean(np.square(x, dtype=np.float64))) + eps)).astype(np.float32)


def causal_agc(x: np.ndarray, fs: int = FS_OUT, tau_s: float = 2.0, init_s: float = 0.25, eps: float = 1e-10) -> np.ndarray:
    """Contrôle automatique de gain causal : divise par la RMS glissante (moyenne exponentielle).

    Pourquoi : la normalisation RMS par enregistrement (`rms_normalize`) suppose de
    connaître tout l'enregistrement, ce qui est impossible en flux. Ici, la
    puissance est estimée en continu :
        p[n] = (1 - a) p[n-1] + a x[n]²,  a = 1 / (tau_s · fs)
        y[n] = x[n] / sqrt(p[n])
    `tau_s` = 2 s couvre plusieurs cycles cardiaques : la normalisation ne suit pas
    les battements individuels, seulement le gain global. L'état initial est la
    puissance moyenne des `init_s` premières secondes (tampon de démarrage de 250 ms).

    Propriété : y est invariant à un gain constant (x -> g·x donne le même y, au
    terme `eps` près, négligeable devant les puissances observées).
    Coût sur MCU : 3 multiplications, 1 racine et 1 division par échantillon.
    """
    x64 = x.astype(np.float64)
    a = 1.0 / (tau_s * fs)
    p0 = float(np.mean(x64[: max(1, int(init_s * fs))] ** 2))
    p, _ = sps.lfilter([a], [1.0, -(1.0 - a)], x64**2, zi=[(1.0 - a) * p0])
    return (x64 / np.sqrt(p + eps)).astype(np.float32)


def frame_signal(x: np.ndarray, length: int, hop: int, pad: bool = True) -> np.ndarray:
    """Découpe en trames de `length` échantillons avec un pas `hop`.

    Signal plus court qu'une trame : complété par des zéros si `pad`, sinon
    aucune trame. Le dernier morceau incomplet est ignoré (il est couvert par le
    recouvrement des trames précédentes quand hop < length).
    """
    if len(x) < length:
        if not pad:
            return np.empty((0, length), dtype=x.dtype)
        return np.pad(x, (0, length - len(x)))[None, :]
    n = 1 + (len(x) - length) // hop
    idx = np.arange(length)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]
