"""Descriptive views of the same complete cases used to score a holdout."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean
from typing import Any


def _quantile(ordered: list[float], probability: float) -> float:
    # Absolute errors are finite and nonnegative. Interpolate a difference
    # rather than adding two near-maximum floating point values.
    pos = (len(ordered) - 1) * probability
    left = math.floor(pos)
    low, high = ordered[left], ordered[math.ceil(pos)]
    return low + (high - low) * (pos - left)


def _errors(rows: list[dict], key: str) -> dict:
    ordered = sorted(r["loss_" + key] for r in rows)
    signs = Counter((r["residual_" + key] > 0) - (r["residual_" + key] < 0) for r in rows)
    return {
        "median_absolute": _quantile(ordered, 0.5),
        "p90_absolute": _quantile(ordered, 0.9),
        "max_absolute": ordered[-1],
        "under": signs[-1], "exact": signs[0], "over": signs[1],
    }


def _classes(rows: list[dict], key: str) -> dict:
    # At most one nonempty cell per observation even when every label differs.
    cells = Counter((r["observed"], r["estimated_" + key]) for r in rows)
    support, predicted = Counter(), Counter()
    for (actual, label), count in cells.items():
        support[actual] += count
        predicted[label] += count
    labels = sorted(support.keys() | predicted.keys(), key=lambda v: (-support[v], -predicted[v], v))
    per_class = []
    for label in labels:
        hits = cells[label, label]
        n, p = support[label], predicted[label]
        per_class.append({
            "label": label, "support": n, "predicted": p,
            "precision": hits / p if p else None,
            "recall": hits / n if n else None,
            "f1": 2 * hits / (n + p),
        })
    return {
        "classes": per_class,
        "cells": [{"actual": a, "predicted": b, "n": n} for (a, b), n in sorted(cells.items())],
    }


def _losses(rows: list[dict], paired: bool) -> dict:
    a = mean(r["loss_a"] for r in rows) if rows else None
    b = mean(r["loss_b"] for r in rows) if rows and paired else None
    return {"n": len(rows), "loss_a": a, "loss_b": b, "delta": a - b if b is not None else None}


def describe(records: list[dict], *, task_type: str, paired: bool, grouping: str) -> dict[str, Any]:
    """Describe error tails, class confusion, unit balance and training overlap.

    All values are descriptive. These slices do not change the main estimates,
    grouping choices, paired case selection or bootstrap confidence intervals.
    """
    rows = [r for r in records if r["included"]]
    summarize = _errors if task_type == "regression" else _classes
    models = {"A": summarize(rows, "a")}
    if paired:
        models["B"] = summarize(rows, "b")
    subsets = {"complete": _losses(rows, paired)}
    if records[0]["overlap"] != "unchecked":
        subsets["unseen_parent"] = _losses(
            [r for r in rows if r["overlap"] in ("shared_scaffold", "new_scaffold")], paired
        )
        subsets["new_scaffold"] = _losses([r for r in rows if r["overlap"] == "new_scaffold"], paired)

    # Row units already have a loss in records. Do not materialize 5000 duplicates.
    units = []
    if grouping != "row":
        column = "scaffold" if grouping == "murcko" else "group"
        members = defaultdict(list)
        for row in rows:
            members[row[column]].append(row)
        units = [{"key": key, **_losses(group, paired)} for key, group in sorted(members.items())]
    return {
        "models": models, "subsets": subsets, "units": units,
        "equal_unit_loss": _losses(units or rows, paired),
    }
