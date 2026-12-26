"""Compression du TCN et évaluation de chaque variante dans les deux protocoles.

Pour chaque pli d'un run (validation croisée 5 × 3 et leave-one-source-out × 3),
on part des poids sauvegardés du pli et on évalue :

  main          FP32 PyTorch (contrôle : redonne les prédictions du run)
  fp32_onnx     export ONNX (axes lot et temps dynamiques), exécuté par onnxruntime
  int8          quantification statique onnxruntime (QDQ, poids par canal, calibration
                sur 200 segments de 5 s de l'entraînement du pli). C'est le modèle INT8
                évalué ET mesuré : une seule chaîne de quantification.
  prune50       pruning structuré L2 de 50 % des canaux de sortie des convolutions 1×1,
                réglage fin court (adversaire actif si le run en avait un), puis
                prune.remove : les zéros sont permanents mais les tenseurs gardent leur
                taille (taille brute et latence inchangées, seule la taille gzip baisse)
  student_kd    TCN réduit (~4 k paramètres) distillé depuis le modèle du pli
  student       même TCN réduit sans distillation (isole l'effet de la distillation)
  student_kd_int8  élève distillé, puis INT8 onnxruntime

Chaque variante a son propre seuil, choisi sur la validation du pli.

Sorties (results/compression/<run>/) :
  predictions.csv  une colonne score_/pred_/threshold_ par variante
  per_fold.csv     AUC et MAcc par pli et par variante, écart apparié avec FP32
  summary.csv      moyenne ± écart-type sur les graines, par protocole et variante
  costs.csv        paramètres non nuls, tailles ONNX brute et gzip, MACs/s, latence 1 thread
  models/cv_s0_f0_*.onnx  modèles du pli de déploiement

Usage :
    python scripts/compress.py --run tcn/adv_all --adv-lambda 0.3
    python scripts/compress.py --run tcn/adv_all --adv-lambda 0.3 --folds cv:0:0   # test rapide
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import multiprocessing as mp
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import prune

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.evaluation.protocol import assemble, iter_folds
from pcg_edge.evaluation.report import per_fold_metrics, per_seed_metrics
from pcg_edge.models.tcn import TCNConfig, count_params_folded, fit_width, macs_per_second
from pcg_edge.training.trainer import TrainConfig, build_model, score_full, train_model

VARIANTS = ["main", "fp32_onnx", "int8", "prune50", "student_kd", "student", "student_kd_int8"]
_SIG: dict[str, np.ndarray] = {}


def _init_worker(cache_path: str) -> None:
    global _SIG
    with np.load(cache_path) as z:
        _SIG = {k: z[k] for k in z.files}


# ---------------------------------------------------------------- ONNX ---------

def export_onnx(model: nn.Module, path: Path) -> None:
    model = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(model, torch.zeros(1, 1, 5000), str(path), input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "batch", 2: "time"}, "logit": {0: "batch"}}, opset_version=17,
                      dynamo=False)


class _Calib:
    def __init__(self, segments: list[np.ndarray]):
        self.it = iter([{"x": s[None, None].astype(np.float32)} for s in segments])

    def get_next(self):
        return next(self.it, None)


def quantize_int8(fp32_path: Path, int8_path: Path, segments: list[np.ndarray]) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, segs):
            self.inner = _Calib(segs)

        def get_next(self):
            return self.inner.get_next()

    pre = int8_path.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(int8_path), Reader(segments), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)


def session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def score_onnx(sess, signals: list[np.ndarray]) -> np.ndarray:
    return np.array([float(sess.run(None, {"x": s[None, None].astype(np.float32)})[0][0]) for s in signals])


def latency_ms_per_5s(sess, n: int = 200) -> float:
    x = np.random.default_rng(0).standard_normal((1, 1, 5000)).astype(np.float32)
    sess.run(None, {"x": x})
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"x": x})
    return 1e3 * (time.perf_counter() - t0) / n


# ---------------------------------------------------------------- pruning ------

def pointwise_convs(model: nn.Module) -> list[nn.Conv1d]:
    return [m for m in model.modules() if isinstance(m, nn.Conv1d) and m.kernel_size == (1,) and m.groups == 1]


def apply_pruning(amount: float):
    def prepare(model: nn.Module) -> None:
        for m in pointwise_convs(model):
            prune.ln_structured(m, "weight", amount=amount, n=2, dim=0)
    return prepare


def remove_pruning(model: nn.Module) -> nn.Module:
    for m in pointwise_convs(model):
        if prune.is_pruned(m):
            prune.remove(m, "weight")
    return model


def nonzero_params(model: nn.Module) -> int:
    return int(sum((p != 0).sum().item() for p in model.parameters()))


# ---------------------------------------------------------------- un pli -------

def _calibration_segments(signals: list[np.ndarray], n: int, length: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.integers(0, len(signals), n):
        s = signals[i]
        start = rng.integers(0, max(1, s.shape[-1] - length + 1))
        seg = s[start:start + length]
        out.append(np.pad(seg, (0, length - len(seg))))
    return out


def run_fold(args):
    key, tr, va, te, run_dir, out_dir, adv_lambda, variants, student_cfg = args
    scheme, seed, fold = key
    tag = f"{scheme}_s{seed}_f{fold}"
    get = lambda df: [_SIG[r] for r in df["record"]]
    va_sig, te_sig, tr_sig = get(va), get(te), get(tr)
    mcfg = TCNConfig()
    teacher = build_model(mcfg)
    teacher.load_state_dict(torch.load(run_dir / "models" / f"{tag}.pt", map_location="cpu"))
    teacher.eval()
    fit_seed = seed * 100 + (int(fold) if fold.isdigit() else ord(fold)) + 7
    common = dict(tr_src=tr["source"].to_numpy(), adv_lambda=adv_lambda)
    tr_y, va_y = tr["label"].to_numpy(), va["label"].to_numpy()
    scores, costs = {}, []
    keep_onnx = tag == "cv_s0_f0"
    tmp = Path(tempfile.mkdtemp())
    onnx_dir = out_dir / "models" if keep_onnx else tmp
    onnx_dir.mkdir(parents=True, exist_ok=True)
    calib = _calibration_segments(tr_sig, 200, 5000, fit_seed)

    def onnx_variant(model, name):
        fp = onnx_dir / f"{tag}_{name}.onnx"
        export_onnx(model, fp)
        return fp

    def add_cost(name, model, path):
        raw = path.read_bytes()
        costs.append({"variant": name, "params_folded": count_params_folded(model), "nonzero_params": nonzero_params(model),
                      "onnx_bytes": len(raw), "onnx_gzip_bytes": len(gzip.compress(raw, 9)),
                      "macs_per_s": macs_per_second(model), "latency_ms_per_5s": latency_ms_per_5s(session(path))})

    if "main" in variants:
        scores["main"] = (score_full(teacher, va_sig), score_full(teacher, te_sig))
    if "fp32_onnx" in variants or "int8" in variants:
        fp = onnx_variant(teacher, "fp32")
        if "fp32_onnx" in variants:
            s = session(fp)
            scores["fp32_onnx"] = (score_onnx(s, va_sig), score_onnx(s, te_sig))
        add_cost("fp32_onnx", teacher, fp)
        if "int8" in variants:
            q = onnx_dir / f"{tag}_int8.onnx"
            quantize_int8(fp, q, calib)
            s = session(q)
            scores["int8"] = (score_onnx(s, va_sig), score_onnx(s, te_sig))
            add_cost("int8", teacher, q)
    if "prune50" in variants:
        ft = TrainConfig(max_epochs=8, patience=8, lr=1e-3, threads=1)
        pm, _ = train_model(mcfg, ft, tr_sig, tr_y, va_sig, va_y, fit_seed, init_state=teacher.state_dict(),
                            prepare=apply_pruning(0.5), **common)
        pm = remove_pruning(pm)
        scores["prune50"] = (score_full(pm, va_sig), score_full(pm, te_sig))
        add_cost("prune50", pm, onnx_variant(pm, "prune50"))
    if "student_kd" in variants or "student" in variants:
        st = TrainConfig(max_epochs=60, threads=1)
        if "student_kd" in variants:
            sk, _ = train_model(student_cfg, st, tr_sig, tr_y, va_sig, va_y, fit_seed, teacher=teacher, **common)
            scores["student_kd"] = (score_full(sk, va_sig), score_full(sk, te_sig))
            fp = onnx_variant(sk, "student_kd")
            add_cost("student_kd", sk, fp)
            if "student_kd_int8" in variants:
                q = onnx_dir / f"{tag}_student_kd_int8.onnx"
                quantize_int8(fp, q, calib)
                s = session(q)
                scores["student_kd_int8"] = (score_onnx(s, va_sig), score_onnx(s, te_sig))
                add_cost("student_kd_int8", sk, q)
        if "student" in variants:
            sn, _ = train_model(student_cfg, st, tr_sig, tr_y, va_sig, va_y, fit_seed, **common)
            scores["student"] = (score_full(sn, va_sig), score_full(sn, te_sig))
            add_cost("student", sn, onnx_variant(sn, "student"))
    print(f"[{tag}] {', '.join(scores)}", flush=True)
    return assemble(key, va, te, scores), pd.DataFrame(costs).assign(scheme=scheme, seed=seed, fold=fold)


# ---------------------------------------------------------------- résumé -------

def summarize_variants(pred: pd.DataFrame, variants: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_fold, per_seed = [], []
    for v in variants:
        sfx = "" if v == "main" else f"_{v}"
        if f"score{sfx}" not in pred:
            continue
        per_fold.append(per_fold_metrics(pred, f"score{sfx}", f"pred{sfx}").assign(variant=v))
        per_seed.append(per_seed_metrics(pred, f"score{sfx}", f"pred{sfx}").assign(variant=v))
    pf, ps = pd.concat(per_fold), pd.concat(per_seed)
    ref = pf[pf.variant == "main"].set_index(["scheme", "seed", "fold"])[["auc", "macc"]]
    pf = pf.join(ref, on=["scheme", "seed", "fold"], rsuffix="_fp32")
    pf["d_auc"], pf["d_macc"] = pf["auc"] - pf["auc_fp32"], pf["macc"] - pf["macc_fp32"]
    ref_s = ps[ps.variant == "main"].set_index(["scheme", "seed"])[["macc", "auc", "macc_macro_source"]]
    ps = ps.join(ref_s, on=["scheme", "seed"], rsuffix="_fp32")
    for m in ("macc", "auc", "macc_macro_source"):
        ps[f"d_{m}"] = ps[m] - ps[f"{m}_fp32"]
    agg = ps.drop(columns=["seed"]).groupby(["variant", "scheme"]).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return pf, agg.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="dossier sous results/, ex. tcn/adv_all")
    ap.add_argument("--adv-lambda", type=float, default=0.0)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--folds", nargs="+", default=None, help="ex. cv:0:0 loso:1:e")
    ap.add_argument("--student-params", type=int, default=4000)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = load_config()
    run_dir = cfg["paths"]["results_dir"] / args.run
    out_dir = cfg["paths"]["results_dir"] / "compression" / (args.name or args.run.replace("/", "_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    cache = cfg["paths"]["results_dir"] / "cache" / "signals_agc_1k.npz"
    splits = pd.concat([pd.read_csv(cfg["paths"]["splits_dir"] / f"{s}.csv", dtype={"fold": str}) for s in ("cv", "loso")])
    available = {p.stem for p in (run_dir / "models").glob("*.pt")}
    student_cfg = fit_width("ds", args.student_params)
    jobs = []
    for k, tr, va, te in iter_folds(records, splits):
        tag = f"{k[0]}_s{k[1]}_f{k[2]}"
        if tag not in available:
            continue
        if args.folds and f"{k[0]}:{k[1]}:{k[2]}" not in args.folds:
            continue
        jobs.append((k, tr, va, te, run_dir, out_dir, args.adv_lambda, args.variants, student_cfg))
    print(f"{len(jobs)} plis, variantes {args.variants}, élève {count_params_folded(build_model(student_cfg))} paramètres",
          flush=True)
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                             initargs=(str(cache),)) as ex:
        res = list(ex.map(run_fold, jobs))
    pred = pd.concat([r[0] for r in res], ignore_index=True)
    costs = pd.concat([r[1] for r in res], ignore_index=True)
    pred.to_csv(out_dir / "predictions.csv", index=False)
    costs.to_csv(out_dir / "costs_per_fold.csv", index=False)
    costs.drop(columns=["scheme", "seed", "fold"]).groupby("variant").median().to_csv(out_dir / "costs.csv")
    pf, summ = summarize_variants(pred, args.variants)
    pf.to_csv(out_dir / "per_fold.csv", index=False)
    summ.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps({"run": args.run, "adv_lambda": args.adv_lambda,
                                                      "variants": args.variants,
                                                      "student_params": args.student_params}, indent=2))
    cols = ["variant", "scheme", "macc_mean", "macc_std", "auc_mean", "auc_std", "d_auc_mean", "d_auc_std"]
    print(summ[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
