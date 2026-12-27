"""Lecture des fichiers WAV et statistiques de base sur un signal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Lit un WAV mono et renvoie (signal float32 dans [-1, 1], fréquence d'échantillonnage).

    Les fichiers PhysioNet 2016 sont en PCM 16 bits : soundfile divise par 32768.
    Une erreur est levée si le fichier a plusieurs canaux, pour ne jamais
    mélanger silencieusement des voies.
    """
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    if x.shape[1] != 1:
        raise ValueError(f"{path} : {x.shape[1]} canaux, mono attendu")
    return x[:, 0], int(fs)


def signal_stats(x: np.ndarray, fs: int, frame_s: float = 0.05) -> dict[str, float]:
    """Statistiques descriptives d'un signal, utilisées par l'analyse exploratoire.

    - peak, rms : amplitude maximale et efficace.
    - clip_frac : fraction d'échantillons à pleine échelle (|x| >= 0,999), signe d'écrêtage.
    - silent_frac : fraction de trames de `frame_s` secondes dont l'énergie RMS
      est inférieure à 1 % de la RMS globale (silence ou capteur décroché).
    """
    n = len(x)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if n else 0.0
    hop = max(1, int(frame_s * fs))
    n_frames = n // hop
    if n_frames and rms > 0:
        frames = x[: n_frames * hop].reshape(n_frames, hop).astype(np.float64)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        silent = float(np.mean(frame_rms < 0.01 * rms))
    else:
        silent = 1.0
    return {
        "n_samples": n,
        "duration_s": n / fs,
        "peak": float(np.max(np.abs(x))) if n else 0.0,
        "rms": rms,
        "dc_offset": float(np.mean(x)) if n else 0.0,
        "clip_frac": float(np.mean(np.abs(x) >= 0.999)) if n else 0.0,
        "silent_frac": silent,
        "has_nan": bool(np.isnan(x).any()),
    }
