"""Découpages : absence de fuite, couverture complète, leave-one-source-out."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pcg_edge.data.splits import check_no_leakage, grouped_cv, leave_one_source_out


@pytest.fixture
def toy():
    """60 enregistrements, 20 groupes de 3, 2 sources, labels constants par groupe."""
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 3)
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(60)],
        "source": np.where(g < 10, "a", "b"),
        "label": (g % 4 == 0).astype(int),
        "group": [f"g{k}" for k in g],
        "noise": rng.random(60),
    })


def test_cv_partitions_cover_each_record_once_per_fold(toy):
    sp = grouped_cv(toy, n_folds=4, seed=0, val_fraction=0.25)
    assert (sp.groupby(["fold", "record"]).size() == 1).all()
    # chaque enregistrement est en test dans exactement un fold
    assert (sp[sp.partition == "test"].groupby("record").size() == 1).all()


def test_cv_has_no_group_leakage(toy):
    check_no_leakage(toy, grouped_cv(toy, n_folds=4, seed=0, val_fraction=0.25))


def test_leakage_is_detected(toy):
    sp = grouped_cv(toy, n_folds=4, seed=0, val_fraction=0.25)
    # on force un enregistrement d'un groupe de test dans le train : la vérification doit échouer
    i = sp.index[(sp.fold == 0) & (sp.partition == "test")][0]
    sp.loc[i, "partition"] = "train"
    with pytest.raises(AssertionError):
        check_no_leakage(toy, sp)


def test_loso_tests_exactly_one_source(toy):
    sp = leave_one_source_out(toy, seed=0, val_fraction=0.25).merge(toy[["record", "source"]], on="record")
    for src, f in sp.groupby("fold"):
        assert set(f.loc[f.partition == "test", "source"]) == {src}
        assert src not in set(f.loc[f.partition != "test", "source"])


def test_real_splits_have_no_leakage(records, cfg):
    s = cfg["splits"]
    check_no_leakage(records, grouped_cv(records, s["n_folds"], 0, s["inner_val_fraction"]))
    check_no_leakage(records, leave_one_source_out(records, 0, s["inner_val_fraction"]))


def test_splits_are_reproducible(toy):
    a = grouped_cv(toy, 4, seed=3, val_fraction=0.25)
    b = grouped_cv(toy, 4, seed=3, val_fraction=0.25)
    pd.testing.assert_frame_equal(a, b)
