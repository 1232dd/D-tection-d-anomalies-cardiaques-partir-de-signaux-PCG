"""Chargement des annotations et correspondance fichiers <-> labels (vraies données)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pcg_edge.data.records import read_appendix


def test_counts_match_challenge_description(records):
    # 3 240 enregistrements labellisés : 2 575 normaux et 665 anormaux (Potes et al. 2016)
    assert len(records) == 3240
    assert records["label"].sum() == 665
    assert (records["sqi"] == 0).sum() == 364


def test_every_record_has_a_wav(records):
    assert all(Path(p).exists() for p in records["path"])


def test_reference_and_reference_sqi_agree(records, cfg):
    # REFERENCE.csv et REFERENCE-SQI.csv doivent donner le même label
    for s in cfg["data"]["sources"]:
        ref = pd.read_csv(cfg["paths"]["data_dir"] / f"training-{s}" / "REFERENCE.csv", header=None, names=["record", "lab"])
        sub = records[records.source == s].set_index("record")
        assert ((ref.set_index("record")["lab"] == 1).astype(int) == sub["label"]).all()


def test_groups_never_cross_sources(records):
    assert (records.groupby("group")["source"].nunique() == 1).all()


def test_training_b_groups_are_subject_ids(records, cfg):
    app = read_appendix(cfg["paths"]["data_dir"])
    b = records[records.source == "b"]
    assert b["group"].nunique() == app.loc[b["record"], "Subject ID"].nunique() == 106


def test_training_e_groups_are_demographically_consistent(records, cfg):
    # Un groupe e = un enregistrement brut : sexe et âge doivent être identiques à l'intérieur
    app = read_appendix(cfg["paths"]["data_dir"])
    e = records[(records.source == "e") & records.record.isin(app.index)].copy()
    e["demo"] = app.loc[e["record"], "Gender"].values + "_" + app.loc[e["record"], "Age (year)"].values
    assert (e.groupby("group")["demo"].nunique() == 1).all()
