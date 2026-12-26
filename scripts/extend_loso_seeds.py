"""Ajoute des graines au découpage leave-one-source-out (la partition de test est identique,
seule la validation interne change). Les lignes existantes ne sont pas modifiées.

Usage :
    python scripts/extend_loso_seeds.py --seeds 1 2
"""

from __future__ import annotations

import argparse

import pandas as pd

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records
from pcg_edge.data.splits import check_no_leakage, leave_one_source_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    args = ap.parse_args()

    cfg = load_config()
    path = cfg["paths"]["splits_dir"] / "loso.csv"
    existing = pd.read_csv(path, dtype={"fold": str})
    records = build_records(cfg["paths"]["data_dir"], cfg["data"]["sources"])
    new = [leave_one_source_out(records, s, cfg["splits"]["inner_val_fraction"])
           for s in args.seeds if s not in set(existing["seed"])]
    if not new:
        print("Aucune graine à ajouter.")
        return
    out = pd.concat([existing, *new], ignore_index=True)
    check_no_leakage(records, out)
    out.to_csv(path, index=False)
    print(out.groupby("seed").size())


if __name__ == "__main__":
    main()
