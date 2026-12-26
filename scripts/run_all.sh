#!/usr/bin/env bash
# Reproduit toutes les expériences du papier (macOS / Linux), depuis la racine du dépôt.
# Les données PhysioNet doivent être dans le dossier indiqué par configs/default.yaml (paths.data_dir).
set -euo pipefail
export PYTHONPATH=.
PY=${PY:-.venv/bin/python}

# 1. Baseline linéaire d'origine (A–E, protocole du rapport d'avancement)
$PY -m pcg_project.train --data-root ../Projet/data --exclude-sources training-f --feature-set all \
    --nested-selection --model linear-svm --output-dir results/nested-linear-svm-a-e

# 2. Analyse des données et découpages communs (VC groupée 5 × 3, sous-base tenue à l'écart × 3)
$PY scripts/explore_data.py
$PY scripts/make_splits.py
$PY scripts/extend_loso_seeds.py --seeds 1 2

# 3. Modèles linéaires et baselines « source seule » dans les découpages communs
$PY scripts/linear_on_splits.py --check
$PY scripts/linear_on_splits.py

# 4. Réseaux : CNN MFCC (comparaison), TCN sans et avec adversaire de source
$PY scripts/train_net.py --model mfcc_cnn --name main_all
$PY scripts/train_net.py --model tcn --name base_all
$PY scripts/train_net.py --model tcn --name adv_all --adv-lambda 0.3

# 5. Sonde de source sur les embeddings
$PY scripts/source_probe.py --runs tcn/base_all tcn/adv_all

# 6. Compression (INT8 onnxruntime, pruning, distillation) et déploiement
$PY scripts/compress.py --run tcn/adv_all --adv-lambda 0.3
$PY scripts/compress.py --run tcn/base_all --variants main fp32_onnx int8
$PY scripts/deploy_benchmark.py --dir results/compression/tcn_adv_all

# 7. Figures et tableaux du rapport
$PY scripts/make_figures.py
