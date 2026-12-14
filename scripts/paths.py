#!/usr/bin/env python3
"""Portable path resolution and environment-variable config loader."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return benchmark root directory from MICA_BENCHMARK_ROOT or repository parent."""
    return Path(os.environ.get("MICA_BENCHMARK_ROOT", Path(__file__).resolve().parent.parent)).resolve()


def get_conda_root() -> Path:
    """Return Conda base directory from CONDA_ROOT, CONDA_PREFIX, or ~/miniconda3."""
    if os.environ.get("CONDA_ROOT"):
        return Path(os.environ["CONDA_ROOT"]).resolve()
    if os.environ.get("CONDA_PREFIX"):
        prefix = Path(os.environ["CONDA_PREFIX"]).resolve()
        return prefix.parent.parent if prefix.parent.name == "envs" else prefix
    return (Path.home() / "miniconda3").resolve()


def get_phenix_root() -> Path:
    """Return Phenix installation parent directory from PHENIX_ROOT or project root."""
    return Path(os.environ.get("PHENIX_ROOT", get_project_root() / "phenix")).resolve()


def expand_config_vars(obj: Any) -> Any:
    """Recursively expand ${MICA_BENCHMARK_ROOT}, ${CONDA_ROOT}, and ${PHENIX_ROOT} in config values."""
    repl = {
        "${MICA_BENCHMARK_ROOT}": str(get_project_root()),
        "${CONDA_ROOT}": str(get_conda_root()),
        "${PHENIX_ROOT}": str(get_phenix_root()),
    }
    if isinstance(obj, str):
        val = obj
        for token, target in repl.items():
            val = val.replace(token, target)
        return os.path.expandvars(val)
    if isinstance(obj, list):
        return [expand_config_vars(item) for item in obj]
    if isinstance(obj, dict):
        return {k: expand_config_vars(v) for k, v in obj.items()}
    return obj


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file and expand portable environment placeholders."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    return expand_config_vars(json.loads(cfg_path.read_text()))
