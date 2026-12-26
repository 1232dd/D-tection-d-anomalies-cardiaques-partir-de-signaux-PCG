"""Fusionne plusieurs dossiers de run (predictions.csv + models/) en un seul.

Sert à réunir un run existant et les graines ajoutées ensuite, par exemple :
    python scripts/merge_runs.py results/tcn/ds_main results/tcn/base_loso_s12 --out results/tcn/base_all

Un pli (scheme, seed, fold) ne doit apparaître que dans un seul dossier source.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    preds = [pd.read_csv(r / "predictions.csv", dtype={"fold": str}) for r in args.runs]
    keys = [set(map(tuple, p[["scheme", "seed", "fold"]].drop_duplicates().to_numpy())) for p in preds]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i] & keys[j]:
                raise SystemExit(f"Plis en double entre {args.runs[i]} et {args.runs[j]} : {sorted(keys[i] & keys[j])}")
    (args.out / "models").mkdir(parents=True, exist_ok=True)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    for r in args.runs:
        for f in (r / "models").glob("*.pt"):
            shutil.copy2(f, args.out / "models" / f.name)
        if (r / "report.json").exists():
            shutil.copy2(r / "report.json", args.out / f"report_{r.name}.json")
    n = pred[["scheme", "seed", "fold"]].drop_duplicates().groupby("scheme").size()
    print(f"{args.out} : {dict(n)} plis, {len(list((args.out / 'models').glob('*.pt')))} poids")


if __name__ == "__main__":
    main()
