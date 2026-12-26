"""Entraînement et évaluation des réseaux (phase 5), avec le même protocole que la baseline.

Deux modèles :
  --model mfcc_cnn  (comparaison) : CNN 2D léger sur image MFCC 13 × 250 (5 s)
      main : fenêtres de 5 s avec un pas de 2,5 s, moyenne des logits (unité déployée : un segment de 5 s)
      full : enregistrement entier en une passe (le réseau est entièrement convolutif)
  --model tcn  (modèle proposé, famille « signal brut ») : TCN causal sur PCG 1 kHz
      main : flux (enregistrement entier, équivalent exact de PCGTCN.stream)
      win  : fenêtres indépendantes de 5 s, pas de 1 s

Pour chaque fold : entraînement (MPS) avec arrêt anticipé sur l'AUC de validation,
puis notation de val et test dans chaque mode (un seuil par mode, choisi sur val).

Sorties dans results/<model>/<nom>/ : predictions.csv, histories.csv, timing.csv,
metrics_*.csv, report.json, et les poids de chaque fold (models/*.pt, non versionnés).

Exemples :
    uv run python scripts/train_net.py --model mfcc_cnn --name main          # CV 5 × 3 + LOSO
    uv run python scripts/train_net.py --model tcn --name ds_main
    uv run python scripts/train_net.py --model tcn --name ir_s0 --block ir --target-params 9425 --seeds 0 --schemes cv
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.evaluation.protocol import assemble, iter_folds, summarize
from pcg_edge.features.mfcc import FRAME_RATE, mfcc_ops_per_second
from pcg_edge.models.cnn2d import macs as count_macs
from pcg_edge.models.cnn2d import scaled_config
from pcg_edge.models.tcn import TCNConfig, count_params, count_params_folded, fit_width, macs_per_second, stream_state_size
from pcg_edge.preprocessing.signal import FS_OUT
from pcg_edge.training.trainer import (TrainConfig, build_mfcc_cache, build_model, build_signal_cache, score_full,
                                       score_windows, train_device, train_model)

_SIG: dict[str, np.ndarray] = {}

# Modes d'inférence par modèle : nom -> (fenêtre_s, pas_s) ; None = enregistrement entier
MODES = {
    "tcn": {"main": None, "win": (5.0, 1.0)},
    "mfcc_cnn": {"main": (5.0, 2.5), "full": None},
}


def _init_worker(cache_path: str) -> None:
    global _SIG
    with np.load(cache_path) as z:
        _SIG = {k: z[k] for k in z.files}


def _score(model, sigs, mode, rate, device="cpu"):
    if mode is None:
        return score_full(model, sigs)
    win, hop = int(round(mode[0] * rate)), int(round(mode[1] * rate))
    return score_windows(model, sigs, win, hop, device)


def _run_fold(args):
    key, tr, va, te, mcfg, tcfg, modes, out_dir, adv_lambda = args
    seed = key[1] * 100 + (int(key[2]) if key[2].isdigit() else ord(key[2]))
    get = lambda df: [_SIG[r] for r in df["record"]]
    t0 = time.perf_counter()
    model, hist = train_model(mcfg, tcfg, get(tr), tr["label"].to_numpy(), get(va), va["label"].to_numpy(), seed,
                              tr_src=tr["source"].to_numpy(), adv_lambda=adv_lambda)
    timing = {"scheme": key[0], "seed": key[1], "fold": key[2], "train_time_s": time.perf_counter() - t0,
              "epochs": len(hist), "best_epoch": int(hist["val_auc"].idxmax()),
              "test_audio_s": sum(s.shape[-1] for s in get(te)) / tcfg.input_rate}
    scores, dev = {}, train_device(tcfg)
    for name, mode in modes.items():
        t1 = time.perf_counter()
        s_te = _score(model, get(te), mode, tcfg.input_rate)  # chronométré sur CPU (latence comparable entre modes)
        timing[f"cpu_infer_{name}_s"] = time.perf_counter() - t1
        scores[name] = (_score(model, get(va), mode, tcfg.input_rate, dev if mode else "cpu"), s_te)
    torch.save(model.state_dict(), out_dir / "models" / f"{key[0]}_s{key[1]}_f{key[2]}.pt")
    print(f"[{key}] {len(hist)} époques, {timing['train_time_s']:.0f} s, AUC val max {hist['val_auc'].max():.3f}", flush=True)
    return assemble(key, va, te, scores), hist.assign(scheme=key[0], seed=key[1], fold=key[2]), timing


def _cost_per_record(durations: np.ndarray, model_kind: str, mode, unit_macs: float) -> np.ndarray:
    """MACs par enregistrement. unit_macs = MACs par seconde (tcn) ou par fenêtre de 5 s (mfcc_cnn)."""
    if model_kind == "tcn":
        if mode is None:
            return durations * unit_macs
        n = 1 + np.floor(np.maximum(durations - mode[0], 0) / mode[1])
        return n * mode[0] * unit_macs
    mfcc_ops = durations * sum(v for k, v in mfcc_ops_per_second().items() if k != "log")
    if mode is None:
        return mfcc_ops + durations / 5.0 * unit_macs
    n = 1 + np.floor(np.maximum(durations - mode[0], 0) / mode[1])
    return mfcc_ops + n * unit_macs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mfcc_cnn", choices=list(MODES))
    ap.add_argument("--name", required=True)
    ap.add_argument("--block", default="ds", choices=["ds", "ir", "ir_hs", "shuffle"], help="tcn : type de bloc")
    ap.add_argument("--target-params", type=int, default=None, help="tcn : budget de paramètres (après fusion BN)")
    ap.add_argument("--non-causal", action="store_true", help="tcn : ablation, convolutions centrées")
    ap.add_argument("--width", type=float, default=1.25, help="mfcc_cnn : facteur de largeur (1,25 ≈ 9,9 k param.)")
    ap.add_argument("--no-cmn", action="store_true", help="mfcc_cnn : ablation, sans normalisation cepstrale")
    ap.add_argument("--schemes", nargs="+", default=["cv", "loso"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", default=None, help="restreindre à certains folds (ex. 0 1, ou a b)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--adv-lambda", type=float, default=0.0,
                    help="tcn : poids de l'adversaire de source conditionné par le label (0 = désactivé)")
    args = ap.parse_args()

    cfg = load_config()
    out = cfg["paths"]["results_dir"] / args.model / args.name
    (out / "models").mkdir(parents=True, exist_ok=True)
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])

    if args.model == "tcn":
        cache = cfg["paths"]["results_dir"] / "cache" / "signals_agc_1k.npz"
        build_signal_cache(records, cache)
        kw = {"causal": not args.non_causal}
        mcfg = fit_width(args.block, args.target_params, **kw) if args.target_params else TCNConfig(block=args.block, **kw)
        tcfg = TrainConfig(max_epochs=args.max_epochs)
        unit_macs = macs_per_second(build_model(mcfg))
        extra = {"macs_per_audio_second": unit_macs, "receptive_field_s": mcfg.receptive_field() / FS_OUT,
                 "stream_state_values": stream_state_size(build_model(mcfg))}
    else:
        cache = cfg["paths"]["results_dir"] / "cache" / "mfcc.npz"
        build_mfcc_cache(records, cache)
        mcfg = scaled_config(args.width, cmn=not args.no_cmn)
        tcfg = TrainConfig(max_epochs=args.max_epochs, input_rate=FRAME_RATE, polarity_flip=False)
        unit_macs = count_macs(build_model(mcfg), (1, mcfg.n_mfcc, int(5 * FRAME_RATE)))
        extra = {"macs_per_5s_window": unit_macs, "mfcc_ops_per_audio_second": mfcc_ops_per_second()}
    model = build_model(mcfg)
    modes = MODES[args.model]

    splits = pd.concat([pd.read_csv(cfg["paths"]["splits_dir"] / f"{s}.csv", dtype={"fold": str}) for s in args.schemes])
    if args.seeds is not None:
        splits = splits[splits.seed.isin(args.seeds)]
    if args.folds is not None:
        splits = splits[splits.fold.isin(args.folds)]
    if args.adv_lambda > 0 and args.model != "tcn":
        ap.error("--adv-lambda n'est disponible que pour --model tcn")
    jobs = [(k, tr, va, te, mcfg, tcfg, modes, out, args.adv_lambda) for k, tr, va, te in iter_folds(records, splits)]
    print(f"{args.model}/{args.name} : {len(jobs)} folds, {count_params_folded(model)} paramètres (BN fusionnées)", flush=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                             initargs=(str(cache),)) as ex:
        res = list(ex.map(_run_fold, jobs))
    pred = pd.concat([r[0] for r in res], ignore_index=True)
    timing = pd.DataFrame([r[2] for r in res])
    pred.to_csv(out / "predictions.csv", index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(out / "histories.csv", index=False)
    timing.to_csv(out / "timing.csv", index=False)

    durations = pd.read_csv(cfg["paths"]["results_dir"] / "eda" / "records.csv").set_index("record")["duration_s"]
    dur = durations.loc[pred["record"].unique()].to_numpy()
    report = {"model_kind": args.model, "name": args.name, "adv_lambda": args.adv_lambda, "model": asdict(mcfg), "train": asdict(tcfg),
              "params_total": count_params(model)["total"], "params_folded": count_params_folded(model), **extra,
              "wall_time_min": (time.perf_counter() - t0) / 60, "mean_epochs": timing["epochs"].mean(), "modes": {}}
    for name, mode in modes.items():
        sfx = "" if name == "main" else f"_{name}"
        summ = summarize(pred, sfx)
        for k, df in summ.items():
            df.to_csv(out / f"metrics_{name}_{k}.csv")
        info = {"window": mode, "mmac_per_record_mean": float(_cost_per_record(dur, args.model, mode, unit_macs).mean() / 1e6),
                "cpu_infer_ms_per_audio_s": 1e3 * timing[f"cpu_infer_{name}_s"].sum() / timing["test_audio_s"].sum()}
        for scheme in pred.scheme.unique():
            ps = summ["per_seed"].loc[scheme]
            info[scheme] = {"macc_mean": ps["macc"].mean(), "macc_std": ps["macc"].std(), "se_mean": ps["se"].mean(),
                            "sp_mean": ps["sp"].mean(), "auc_mean": ps["auc"].mean(),
                            "macc_sqi1_mean": summ["per_seed_sqi1"].loc[scheme]["macc"].mean(),
                            "macc_macro_source_mean": summ["macc_macro_source"].loc[scheme]["macc_macro_source"].mean(),
                            "per_source_auc": summ["per_source"].loc[scheme]["auc"].groupby(level="source").mean().round(4).to_dict()}
            print(f"{scheme}/{name} : MAcc {info[scheme]['macc_mean']:.3f} ± {info[scheme]['macc_std']:.3f} | "
                  f"macro-source {info[scheme]['macc_macro_source_mean']:.3f} | AUC/source {info[scheme]['per_source_auc']}", flush=True)
        report["modes"][name] = info
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
