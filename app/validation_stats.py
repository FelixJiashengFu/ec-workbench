"""Statistics for an already aligned, complete holdout, with paired cluster bootstrap."""

from __future__ import annotations

import math
import random
import sys
from collections import Counter
from typing import Any, Callable


MIN_GROUPS = 5
MIN_RESAMPLES = 100


def _valid_number(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return type(value) is int and abs(value) <= sys.float_info.max


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _difference(value: float | None, other: float | None) -> float | None:
    return None if value is None or other is None else _finite(value - other)


def _interval(estimate, samples, resamples):
    """Linearly interpolate empirical quantiles at (n - 1) * p."""
    if estimate is None or not samples or len(samples) != resamples:
        return None, None
    samples.sort()

    def quantile(p):
        pos = (len(samples) - 1) * p
        index = math.floor(pos)
        fraction = pos - index
        a, b = samples[index], samples[math.ceil(pos)]
        return a if a == b else _finite((1 - fraction) * a + fraction * b)

    return quantile(0.025), quantile(0.975)


def _centered_ranks(values):
    """Average the rank of tied values and subtract the common rank mean."""
    ranks = {}
    start = 0
    for value, count in sorted(Counter(values).items()):
        ranks[value] = start + (count - len(values)) / 2
        start += count
    return [ranks[v] for v in values]


def _spearman(actual, prediction):
    x, y = _centered_ranks(actual), _centered_ranks(prediction)
    denominator = math.sqrt(sum(i * i for i in x) * sum(i * i for i in y))
    return sum(i * j for i, j in zip(x, y)) / denominator if denominator else None


def _scaled_differences(left, right):
    """Scale before squaring so large and small finite residuals remain usable."""
    diffs = [float(x) - float(y) for x, y in zip(left, right)]
    scale = max(map(abs, diffs)) or 1.0
    if math.isfinite(scale):
        return [d / scale for d in diffs], scale
    # Even the subtraction can overflow when signs differ.
    scale = max(max(map(abs, left)), max(map(abs, right)))
    return [x / scale - y / scale for x, y in zip(left, right)], scale


def _r2(actual, errors, error_scale):
    # Center after subtracting an anchor to preserve variation around a large offset.
    offsets, scale = _scaled_differences(actual, [actual[0]] * len(actual))
    mean = math.fsum(offsets) / len(offsets)
    sst = math.fsum((x - mean) ** 2 for x in offsets)
    if not sst:
        return None
    sse = math.fsum(e * e for e in errors)
    ratio = math.sqrt(sse / sst) * (error_scale / scale) if sse else 0.0
    return _finite(1 - ratio * ratio)


def _regression(actual, prediction, units):
    errors, scale = _scaled_differences(prediction, actual)
    absolute = [math.fsum(abs(errors[i]) for i in group) for group in units]
    squared = [math.fsum(errors[i] ** 2 for i in group) for group in units]
    signed = [math.fsum(errors[i] for i in group) for group in units]

    def score(draw, n):
        return {
            "mae": _finite(math.fsum(map(absolute.__getitem__, draw)) / n * scale),
            "rmse": _finite(math.sqrt(math.fsum(map(squared.__getitem__, draw)) / n) * scale),
            "bias": _finite(math.fsum(map(signed.__getitem__, draw)) / n * scale),
        }

    return score, {"r2": _r2(actual, errors, scale), "spearman": _spearman(actual, prediction)}


def _classification(actual, prediction, units):
    true, pred = Counter(actual), Counter(prediction)
    tp = Counter(y for y, p in zip(actual, prediction) if y == p)
    hits = [sum(actual[i] == prediction[i] for i in group) for group in units]
    n = len(actual)
    numerator = sum(hits) * n - sum(true[k] * pred[k] for k in true)
    denominator = math.sqrt(
        (n * n - sum(c * c for c in true.values())) * (n * n - sum(c * c for c in pred.values()))
    )

    def score(draw, n):
        return {"accuracy": sum(map(hits.__getitem__, draw)) / n}

    # Both macro averages use the observed targets, independent of which models are compared.
    return score, {
        "balanced_accuracy": math.fsum(tp[k] / true[k] for k in true) / len(true) if len(true) > 1 else None,
        "f1_macro": math.fsum(2 * tp[k] / (true[k] + pred[k]) for k in true) / len(true),
        "mcc": numerator / denominator if denominator else None,
    }


def summarize(
    actual: list,
    prediction: list,
    *,
    task_type: str,
    reference: list | None = None,
    groups: list[str] | None = None,
    seed: int = 42,
    resamples: int = 1000,
    check_cancel: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Estimate row-weighted metrics and 95% percentile intervals for primary scores.

    Each draw samples whole groups (or individual rows) with replacement, using
    the same draw for both predictors. Deltas are current minus reference.
    Intervals require >= 5 units and >= 100 draws, all finite. The returned
    resamples field records the requested count even for suppressed intervals.
    """
    if task_type not in ("regression", "classification"):
        raise ValueError("Expected regression or classification")
    if type(resamples) is not int or resamples < 0 or type(seed) is not int:
        raise ValueError("Expected integer seed and non-negative integer resamples")
    n = len(actual)
    models = [prediction] if reference is None else [prediction, reference]
    if any(len(model) != n for model in models) or (groups is not None and len(groups) != n):
        raise ValueError("Holdout columns must have equal lengths")
    regression = task_type == "regression"
    for column in [actual, *models]:
        if regression:
            if not all(map(_valid_number, column)):
                raise ValueError("Expected finite regression values")
        elif any(not isinstance(v, str) or not v.strip() for v in column):
            raise ValueError("Expected non-empty class labels")

    if groups is None:
        units = [[i] for i in range(n)]
    else:
        by_group: dict[str, list[int]] = {}
        for i, key in enumerate(groups):
            if not isinstance(key, str):
                raise ValueError("Expected string group identifiers")
            by_group.setdefault(key, []).append(i)
        units = [by_group[key] for key in sorted(by_group)]
    sizes = list(map(len, units))
    indices = range(len(units))
    result = {"n": n, "n_groups": len(units), "resamples": resamples, "seed": seed}
    scores = []
    estimates = []
    for model in models:
        if not n:
            names = ("mae", "rmse", "bias", "r2", "spearman") if regression else (
                "accuracy", "balanced_accuracy", "f1_macro", "mcc"
            )
            estimates.append(dict.fromkeys(names))
            continue
        if regression:
            score, extra = _regression(actual, model, units)
        else:
            score, extra = _classification(actual, model, units)
        scores.append(score)
        estimates.append({**score(indices, n), **extra})

    samples = {key: [] for key in estimates[0]}
    references = {key: [] for key in estimates[0]}
    differences = {key: [] for key in estimates[0]}
    if len(units) >= MIN_GROUPS and resamples >= MIN_RESAMPLES:
        rng = random.Random(seed)
        for _ in range(resamples):
            if check_cancel is not None:
                check_cancel()
            draw = rng.choices(indices, k=len(units))
            rows = sum(map(sizes.__getitem__, draw))
            current = scores[0](draw, rows)
            baseline = scores[1](draw, rows) if reference is not None else {}
            for key, value in current.items():
                if value is not None:
                    samples[key].append(value)
                if baseline.get(key) is not None:
                    references[key].append(baseline[key])
                delta = _difference(value, baseline.get(key))
                if delta is not None:
                    differences[key].append(delta)

    metrics = {}
    for key, value in estimates[0].items():
        other = estimates[1][key] if reference is not None else None
        delta = _difference(value, other)
        lower, upper = _interval(value, samples[key], resamples)
        ref_lower, ref_upper = _interval(other, references[key], resamples)
        delta_lower, delta_upper = _interval(delta, differences[key], resamples)
        metrics[key] = {
            "estimate": value, "lower": lower, "upper": upper, "valid_resamples": len(samples[key]),
            "reference": other, "reference_lower": ref_lower, "reference_upper": ref_upper,
            "valid_reference_resamples": len(references[key]),
            "delta": delta, "delta_lower": delta_lower, "delta_upper": delta_upper,
            "valid_delta_resamples": len(differences[key]),
        }
    return {**result, "metrics": metrics}
