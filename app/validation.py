"""Reproducible holdout audits from prediction tables. Does not load or fit a model."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import platform
from collections import Counter
from functools import cache
from statistics import mean
from threading import Event
from typing import Any

from . import __version__
from .csv_safety import unsanitize_csv_cell
from .validation_diagnostics import describe
from .validation_pairs import prepare_rows, structure_keys
from .validation_stats import MIN_GROUPS, MIN_RESAMPLES, summarize

MAX_CSV_BYTES = 4 * 1024 * 1024
MAX_ROWS = 5000
MAX_DRAWS = 5_000_000


def read_table(text: str, source: str, *, training: bool = False) -> list[dict[str, str]]:
    """Read strict, rectangular UTF-8 CSV. Never infer a target or a delimiter."""
    if len(text.encode("utf-8")) > MAX_CSV_BYTES or "\x00" in text:
        raise ValueError(f"{source}: expected UTF-8 CSV up to 4 MiB without NUL bytes.")
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    required = {"smiles"} if training else {"smiles", "actual", "prediction"}
    rows = []
    try:
        header = [cell.strip().lower() for cell in next(reader, [])]
        if not training:
            # The original --save-preds benchmark uses "predicted".
            header = ["prediction" if key == "predicted" else key for key in header]
        if not required.issubset(header):
            raise ValueError(f"{source}: required CSV columns are {', '.join(sorted(required))}.")
        if len(header) > 256 or len(set(header)) != len(header) or "" in header:
            raise ValueError(f"{source}: expected up to 256 unique non-empty column names.")
        keep = [(i, key) for i, key in enumerate(header) if key in required or key in ("name", "group")]
        for record in reader:
            if not record:
                continue
            if len(record) != len(header):
                raise ValueError(f"{source}: line {reader.line_num} does not match the CSV header width.")
            if len(rows) >= MAX_ROWS:
                raise ValueError(f"{source}: maximum {MAX_ROWS} data rows per file.")
            rows.append({key: unsanitize_csv_cell(record[i]) for i, key in keep})
    except csv.Error as exc:
        raise ValueError(f"{source}: malformed CSV near line {reader.line_num}.") from exc
    if not rows:
        raise ValueError(f"{source}: empty CSV table.")
    return rows


def _parent_key(identity: str) -> str:
    """An additional overlap check only. Never use this key to match A with B."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    try:
        parent = rdMolStandardize.FragmentParent(Chem.MolFromSmiles(identity))
        neutral = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(neutral)
        return Chem.MolToSmiles(neutral, canonical=True, isomericSmiles=True)
    except Exception as exc:
        raise ValueError("Parent standardization failed. Check training and holdout structures.") from exc


def _training_index(text: str, identify, parent_key) -> tuple[dict, set[str], set[str], set[str]]:
    rows = read_table(text, "Training", training=True)
    identities, scaffolds = set(), set()
    for i, row in enumerate(rows, 1):
        try:
            identity, scaffold = identify(row["smiles"])
        except ValueError as exc:
            raise ValueError(f"Training row {i}: {exc}") from exc
        identities.add(identity)
        scaffolds.add(scaffold)
    parents = {parent_key(key) for key in identities}
    counts = {"n_input": len(rows), "n_unique": len(identities), "n_scaffolds": len(scaffolds), "n_parents": len(parents)}
    return counts, identities, scaffolds, parents


def _loss(actual, predicted, task_type):
    if task_type == "classification":
        return int(actual != predicted)
    value = abs(predicted - actual)
    if not math.isfinite(value):
        raise ValueError("Regression error exceeds floating-point range. Check values and units.")
    return value


def validate_holdout(
    current_csv: str, *, task_type: str, reference_csv: str | None = None,
    training_csv: str | None = None, grouping: str = "murcko", target: str = "",
    seed: int = 42, resamples: int = 1000, cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Audit A and optional B on their common complete cases, retaining every source row."""
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a seed between 0 and 2147483647.")
    if type(resamples) is not int or (resamples != 0 and not MIN_RESAMPLES <= resamples <= 5000):
        raise ValueError(f"Use 0 or {MIN_RESAMPLES}–5000 resamples.")

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Holdout validation cancelled.")

    # Per-request caches: reuse work across both predictions, training and
    # repeated measurements. Never persist user structures between requests.
    identify_cached = cache(structure_keys)
    parent_cached = cache(_parent_key)

    def identify(smiles: str) -> tuple[str, str]:
        check_cancel()
        return identify_cached(smiles)

    def parent_key(identity: str) -> str:
        check_cancel()
        return parent_cached(identity)

    check_cancel()
    rows = read_table(current_csv, "A")
    reference = read_table(reference_csv, "B") if reference_csv is not None else None
    data = prepare_rows(rows, task_type=task_type, reference=reference, grouping=grouping, identify=identify)
    audit = data["audit"]
    audit["has_group_column"] = "group" in rows[0] or (reference is not None and "group" in reference[0])
    if audit["n_groups"] * resamples > MAX_DRAWS:
        raise ValueError("More than 5 million unit draws. Reduce resamples to 1000 or fewer.")
    training = None
    if training_csv is not None:
        training, structures, scaffolds, parents = _training_index(training_csv, identify, parent_key)
    included = {i: j for j, i in enumerate(data["indices"])}
    records = []
    for i, row in enumerate(rows):
        check_cancel()
        identity, scaffold = data["identities"][i], data["scaffolds"][i]
        parent = None
        status = "unchecked"
        if training is not None:
            parent = parent_key(identity)
            if identity in structures:
                status = "seen_structure"
            elif parent in parents:
                status = "same_parent"
            elif scaffold in scaffolds:
                status = "shared_scaffold"
            else:
                status = "new_scaffold"
        ref_i = data["all_reference_indices"][i] if reference is not None else None
        loss_a = loss_b = actual = pred_a = pred_b = None
        if i in included:
            j = included[i]
            actual, pred_a = data["actual"][j], data["prediction"][j]
            loss_a = _loss(actual, pred_a, task_type)
            if reference is not None:
                pred_b = data["reference"][j]
                loss_b = _loss(actual, pred_b, task_type)
        delta = None
        if loss_b is not None:
            # Account for binary rounding of equally distant decimal values.
            delta = 0 if math.isclose(loss_a, loss_b, rel_tol=1e-12) else loss_a - loss_b
        records.append({
            "row": i + 1, "reference_row": ref_i + 1 if ref_i is not None else None,
            "name": row.get("name", ""), "smiles": row["smiles"], "canonical": identity,
            "group": row.get("group", "").strip() if grouping == "provided" else None,
            "parent": parent, "scaffold": scaffold, "overlap": status, "included": i in included,
            "excluded_reason": ", ".join(data["exclusions"].get(i, [])),
            "actual": row["actual"], "prediction": row["prediction"],
            "reference": reference[ref_i]["prediction"] if ref_i is not None else None,
            "loss_a": loss_a, "loss_b": loss_b,
            "loss_delta": delta,
            "observed": actual, "estimated_a": pred_a, "estimated_b": pred_b,
            "residual_a": pred_a - actual if task_type == "regression" and loss_a is not None else None,
            "residual_b": pred_b - actual if task_type == "regression" and loss_b is not None else None,
        })

    if training is not None:
        # Overlap applies even to molecules dropped for missing measurements.
        training["overlap"] = dict(Counter(row["overlap"] for row in records))
        # Summarize per stratum as mean absolute error or fraction misclassified.
        strata = {}
        for key in ("seen_structure", "same_parent", "shared_scaffold", "new_scaffold"):
            subset = [r for r in records if r["included"] and r["overlap"] == key]
            if subset:
                strata[key] = {
                    "n": len(subset),
                    "mean_loss_a": mean(r["loss_a"] for r in subset),
                    "mean_loss_b": mean(r["loss_b"] for r in subset) if reference else None,
                }
        training["evaluated"] = strata
    if reference is not None:
        losses = [r["loss_delta"] for r in records if r["included"]]
        audit["paired_loss"] = {
            "lower_a": sum(x < 0 for x in losses), "equal": sum(x == 0 for x in losses),
            "lower_b": sum(x > 0 for x in losses),
        }
    if task_type == "classification":
        audit["support"] = dict(sorted(Counter(data["actual"]).items()))
        audit["prediction_counts"] = {"A": dict(sorted(Counter(data["prediction"]).items()))}
        if reference is not None:
            audit["prediction_counts"]["B"] = dict(sorted(Counter(data["reference"]).items()))
        audit["unobserved_predictions"] = sorted(
            (set(data["prediction"]) | set(data["reference"] or ())) - set(data["actual"])
        )
    stats = summarize(
        data["actual"], data["prediction"], task_type=task_type, reference=data["reference"],
        groups=data["groups"], seed=seed, resamples=resamples, check_cancel=check_cancel,
    )
    check_cancel()
    diagnostics = describe(records, task_type=task_type, paired=reference is not None, grouping=grouping)
    sources = {"current": current_csv, "reference": reference_csv, "training": training_csv}
    return {
        "schema": "ec-workbench.holdout.v1", "workbench_version": __version__,
        "python_version": platform.python_version(), "task_type": task_type, "target": target.strip(),
        "sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sources.items() if v is not None},
        "method": {
            "interval": "percentile", "confidence_level": 0.95, "min_units": MIN_GROUPS,
            "scaffold": "RDKit Murcko, non-stereo, acyclic molecules pooled",
            "unit": grouping, "resampling": "whole units with replacement", "weighting": "per row",
            "parent_check": "RDKit FragmentParent + Uncharger" if training is not None else None,
            "row_loss_tie_relative_tolerance": 1e-12,
            "delta": "A - B", "loss": "absolute_error" if task_type == "regression" else "misclassification",
            "missing": "complete cases across actual and all requested predictions",
        },
        "diagnostics": diagnostics,
        "audit": audit, "training": training, "statistics": stats, "rows": records,
    }
