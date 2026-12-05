"""Cached loaders for compiled empirical linguistic datasets (PHOIBLE, WALS, CLICS3+OEWN)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
COMPILED_DIR = PACKAGE_ROOT / "data" / "compiled"
SAVED_DIR = PACKAGE_ROOT / "saved_languages"


@lru_cache(maxsize=1)
def load_phoible_stats() -> dict[str, Any]:
    path = COMPILED_DIR / "phoible_stats.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_wals_priors() -> dict[str, Any]:
    path = COMPILED_DIR / "wals_priors.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_semantic_graph() -> dict[str, Any]:
    path = COMPILED_DIR / "semantic_graph.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)
