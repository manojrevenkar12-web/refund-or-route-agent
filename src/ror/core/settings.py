"""Loads config/platform.yaml and the help-centre articles."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ror.core.schemas import Article

ROOT = Path(os.environ.get("ROR_ROOT", Path(__file__).resolve().parents[3]))


def load_yaml(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((ROOT / "config" / name).read_text())
    return data


@lru_cache(maxsize=1)
def platform() -> dict[str, Any]:
    return load_yaml("platform.yaml")


@lru_cache(maxsize=1)
def articles() -> tuple[Article, ...]:
    raw = yaml.safe_load((ROOT / "help_centre" / "articles.yaml").read_text())
    return tuple(Article(**a) for a in raw)


def config_hash() -> str:
    h = hashlib.sha256()
    for f in ("platform.yaml", "world.yaml", "model.yaml"):
        h.update((ROOT / "config" / f).read_bytes())
    h.update((ROOT / "help_centre" / "articles.yaml").read_bytes())
    return h.hexdigest()[:16]
