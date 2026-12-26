"""Chargement de la configuration YAML et résolution des chemins.

Tous les chemins de la configuration sont relatifs à la racine du dépôt, ce qui
évite les chemins absolus propres à une machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Lit un fichier YAML et convertit les entrées de `paths` en chemins absolus."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg
