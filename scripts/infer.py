"""Démonstration : classe un fichier WAV PhysioNet avec le modèle ONNX déployé.

Pipeline complet, sans PyTorch ni scikit-learn : lecture WAV → prétraitement
(passe-bande 25–400 Hz, décimation à 1 kHz, gain automatique causal) → TCN ONNX
(FP32 ou INT8) → logit → décision avec le seuil choisi sur la validation du pli.

Usage :
    python scripts/infer.py ../Projet/data/training-a/a0001.wav
    python scripts/infer.py fichier.wav --model results/compression/tcn_adv_all/models/cv_s0_f0_int8.onnx
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pcg_edge.data.audio import load_wav
from pcg_edge.preprocessing.signal import causal_agc, preprocess

DEFAULT_DIR = Path("results/compression/tcn_adv_all")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--model", type=Path, default=DEFAULT_DIR / "models" / "cv_s0_f0_int8.onnx")
    ap.add_argument("--variant", default="int8", help="colonne de seuil à utiliser (int8, fp32_onnx, ...)")
    args = ap.parse_args()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(args.model), so, providers=["CPUExecutionProvider"])
    pred = pd.read_csv(DEFAULT_DIR / "predictions.csv", dtype={"fold": str})
    fold = pred[(pred.scheme == "cv") & (pred.seed == 0) & (pred.fold == "0")]
    threshold = float(fold[f"threshold_{args.variant}"].iloc[0])

    t0 = time.perf_counter()
    x, fs = load_wav(args.wav)
    s = causal_agc(preprocess(x, fs)).astype(np.float32)
    t1 = time.perf_counter()
    logit = float(sess.run(None, {"x": s[None, None]})[0][0])
    t2 = time.perf_counter()
    dur = len(s) / 1000
    print(f"{args.wav.name} : {'ANORMAL' if logit >= threshold else 'normal'} "
          f"(logit {logit:+.3f}, seuil {threshold:+.3f})")
    print(f"durée {dur:.1f} s | prétraitement {1e3 * (t1 - t0):.1f} ms | réseau {1e3 * (t2 - t1):.1f} ms "
          f"| {1e3 * (t2 - t0) / dur:.2f} ms par seconde d'audio")


if __name__ == "__main__":
    main()
