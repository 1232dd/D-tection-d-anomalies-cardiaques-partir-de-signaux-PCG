"""Fixtures partagées. Les tests qui lisent les vraies données sont ignorés si le dossier est absent."""

from __future__ import annotations

import pytest

from pcg_edge.config import load_config
from pcg_edge.data.records import build_records


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def records(cfg):
    data_dir = cfg["paths"]["data_dir"]
    if not (data_dir / "training-a").exists():
        pytest.skip(f"Données absentes : {data_dir}")
    return build_records(data_dir, cfg["data"]["sources"])
