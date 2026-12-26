"""Small, portable training records with input digests instead of molecular data."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from importlib import metadata
from typing import Any


def runtime_versions() -> dict[str, str | None]:
    """Call in the engine process, so WSL runs describe the Linux environment."""
    versions = {"python": platform.python_version()}
    for name in ("zao", "rdkit", "numpy", "scikit-learn", "lightgbm", "optuna", "torch"):
        try:
            versions[name] = metadata.version(name)
        except (metadata.PackageNotFoundError, OSError, ValueError):
            versions[name] = None
    return versions


def check_targets(values: list[Any], task: str) -> None:
    """Fail before reserving a model name or computing features on invalid labels."""
    for row, value in enumerate(values, 1):
        if value is None or not isinstance(value, (str, float, int)) or not str(value).strip():
            raise ValueError(f"Row {row}: expected a non-empty training label.")
        if task == "regression" or isinstance(value, float):
            try:
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    raise ValueError
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Row {row}: expected a finite numeric training value.") from exc


def _digest(value: Any) -> str:
    # Preserve row order, type and exact cell text, including significant whitespace.
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def training_record(replay: dict, groups: list, *, version: str, versions: dict | None) -> dict:
    """Record the requested controls without exporting names, structures, labels or paths."""
    inputs = {key: replay[key] for key in ("task_type", "smiles", "y")}
    settings = {key: replay.get(key) for key in (
        "cv", "scoring", "n_trials", "seed", "n_jobs", "use_zao", "use_mordred", "search_blocks",
        "num_conformers", "batch_size", "chunk_size",
    )}
    return {
        "schema": "ec-workbench.training.v1", "workbench_version": version,
        "engine": replay["engine"], "runtime": versions, "task_type": replay["task_type"],
        "n_samples": len(inputs["smiles"]), "n_groups": len(set(groups)),
        "input_sha256": _digest(inputs), "groups_sha256": _digest(groups),
        "library_requested": bool(replay.get("library")), "settings": settings,
    }
