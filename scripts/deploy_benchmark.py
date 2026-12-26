"""Mesures de déploiement du modèle exporté (pli cv_s0_f0, dont la MAcc est rapportée).

Mesure, sur le CPU de l'ordinateur avec onnxruntime limité à 1 thread :
- la latence du pipeline complet par seconde d'audio (lecture WAV, prétraitement,
  réseau), sur 100 enregistrements tirés au hasard ;
- la taille des fichiers ONNX FP32 et INT8 (brute et gzip) ;
- une estimation de la RAM : plus grande activation pour un segment de 5 s
  (mode fenêtre) et taille de l'état du mode flux (tampons causaux).

Ce n'est pas une mesure sur microcontrôleur : c'est un ordre de grandeur et une
vérification de faisabilité par rapport aux contraintes de l'énoncé.

Usage :
    python scripts/deploy_benchmark.py --dir results/compression/tcn_adv_all
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from pcg_edge.config import load_config
from pcg_edge.data.audio import load_wav
from pcg_edge.data.records import build_records
from pcg_edge.models.tcn import TCNConfig, macs_per_second, stream_state_size
from pcg_edge.preprocessing.signal import causal_agc, preprocess
from pcg_edge.training.trainer import build_model


def largest_activation(model, n: int = 5000) -> int:
    sizes = []
    hooks = [m.register_forward_hook(lambda m, i, o: sizes.append(o.numel()))
             for m in model.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.BatchNorm1d))]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 1, n))
    for h in hooks:
        h.remove()
    return max(sizes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("results/compression/tcn_adv_all"))
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    import onnxruntime as ort

    cfg = load_config()
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"]).sample(args.n, random_state=0)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    model = build_model(TCNConfig())
    out = {"records": args.n, "macs_per_audio_second": macs_per_second(model),
           "largest_activation_values_5s": largest_activation(model), "stream_state_values": stream_state_size(model)}
    for name in ("fp32", "int8"):
        path = args.dir / "models" / f"cv_s0_f0_{name}.onnx"
        raw = path.read_bytes()
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        t_pre = t_net = audio = 0.0
        for r in records.itertuples():
            t0 = time.perf_counter()
            x, fs = load_wav(r.path)
            s = causal_agc(preprocess(x, fs)).astype(np.float32)
            t1 = time.perf_counter()
            sess.run(None, {"x": s[None, None]})
            t2 = time.perf_counter()
            t_pre, t_net, audio = t_pre + t1 - t0, t_net + t2 - t1, audio + len(s) / 1000
        out[name] = {"onnx_bytes": len(raw), "onnx_gzip_bytes": len(gzip.compress(raw, 9)),
                     "preprocess_ms_per_audio_s": 1e3 * t_pre / audio, "network_ms_per_audio_s": 1e3 * t_net / audio,
                     "total_ms_per_audio_s": 1e3 * (t_pre + t_net) / audio}
    (args.dir / "deployment.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
