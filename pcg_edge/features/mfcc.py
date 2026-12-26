"""MFCC pour PCG, implémentés avec numpy.

Pourquoi notre propre implémentation plutôt que librosa :
- chaque étape est explicite et correspond à ce qu'un microcontrôleur calculera
  (CMSIS-DSP fournit FFT, banc Mel et DCT) ; le coût peut donc être compté étape par étape ;
- pas de dépendance lourde supplémentaire.

Étapes, pour chaque trame :
    1. fenêtre de Hann de 64 échantillons (64 ms à 1 kHz)
    2. FFT de 128 points (zéro-padding) -> spectre de puissance (65 raies, 7,8 Hz par raie)
    3. banc de 20 filtres triangulaires sur l'échelle Mel, entre 25 et 400 Hz
    4. logarithme des énergies
    5. DCT-II orthonormée -> 13 coefficients (c0 = log-énergie globale ... c12)

Réglages justifiés par les données et la physiologie :
- **Entrée** : signal prétraité (passe-bande causal 25–400 Hz, 1 kHz), voir preprocessing/signal.py.
  Le banc Mel couvre exactement cette bande : au-delà, il ne reste que du bruit (EDA).
- **Fenêtre de 64 ms** : plus courte que S1 (≈ 120 ms) et S2 (≈ 90 ms), donc la
  structure du cycle reste visible. Une résolution de 15,6 Hz est suffisante pour 20 bandes.
- **Pas de 20 ms (50 trames/s)** : au moins 4 trames par bruit cardiaque. Un segment
  de 5 s donne une image de 13 × 250.
- **20 bandes Mel** : en dessous de 1 kHz, l'échelle Mel est presque linéaire. Avec
  20 bandes sur 375 Hz, chaque filtre couvre environ 4 raies FFT ; davantage de bandes
  donnerait des filtres d'une seule raie.
- **13 coefficients** : valeur standard (Rubin et al. 2016 ; Nilanon et al. 2016).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from pcg_edge.preprocessing.signal import FS_OUT

WIN = 64
HOP = 20
N_FFT = 128
N_MELS = 20
N_MFCC = 13
FMIN, FMAX = 25.0, 400.0
FRAME_RATE = FS_OUT / HOP  # 50 trames par seconde


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(fs: int = FS_OUT, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    """Matrice (n_mels, n_fft/2+1) de filtres triangulaires (formule Mel HTK), aire non normalisée."""
    freqs = np.arange(n_fft // 2 + 1) * fs / n_fft
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, ce, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (ce - lo)
        down = (hi - freqs) / (hi - ce)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    if (fb.sum(axis=1) == 0).any():
        raise ValueError("Filtre Mel vide : résolution FFT insuffisante")
    return fb


_FB = mel_filterbank()
_WINDOW = np.hanning(WIN + 1)[:-1]  # Hann périodique


def mfcc(x: np.ndarray) -> np.ndarray:
    """MFCC (N_MFCC, n_trames) en float32 d'un signal prétraité à 1 kHz.

    La trame j couvre les échantillons [j·HOP, j·HOP + WIN). Un signal plus court
    qu'une trame est complété par des zéros (une seule trame).
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * _WINDOW, n=N_FFT, axis=1)) ** 2
    logmel = np.log(spec @ _FB.T + 1e-10)
    return dct(logmel, type=2, norm="ortho", axis=1)[:, :N_MFCC].T.astype(np.float32)


def mfcc_ops_per_second() -> dict[str, int]:
    """Nombre approximatif d'opérations (multiplications) par seconde d'audio, par étape.

    FFT réelle de N points ≈ (N/2)·log2(N/2) multiplications complexes ≈ 4 multiplications réelles chacune.
    Sert à comparer le coût du prétraitement à celui du réseau (MACs).
    """
    frames = int(FRAME_RATE)
    fft = int(4 * (N_FFT // 2) * np.log2(N_FFT // 2))
    return {
        "fenetre": frames * WIN,
        "fft": frames * fft,
        "puissance": frames * 2 * (N_FFT // 2 + 1),
        "banc_mel": frames * int((_FB > 0).sum()),
        "dct": frames * N_MELS * N_MFCC,
        "log": frames * N_MELS,  # logarithmes (opérations plus coûteuses, comptées à part)
    }
