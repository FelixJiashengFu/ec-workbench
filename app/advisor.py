"""Unified hardware, dataset, preflight, and clustering recommender for ZAO Workbench.

This module is deliberately importable with only the Python standard library so
that dependency-free unit tests and lightweight tooling can use hardware tier
classification, target-column inference, clustering heuristics, and preflight
audits without requiring torch, RDKit, or zao at import time. Chemistry checks
(RDKit + ``zao.preprocess.standardize`` + ``zao.scaffold_groups``) are imported
lazily when ``inspect_smiles_eligibility`` or ``audit_dataset`` runs with its
default chemistry callbacks.
"""

from __future__ import annotations

import math
import os
import random
import statistics
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any, Callable, Sequence

HIGH_VRAM_MIB_THRESHOLD = 20 * 1024  # 20 GiB -> 24 GB+ GPU tier (RTX 3090/4090/A100/H100)
DOMINANT_SCAFFOLD_PCT_THRESHOLD = 25.0
IMBALANCE_RATIO_THRESHOLD = 0.35
REGRESSION_MEAN_SHIFT_THRESHOLD = 0.5

ALLOWED_SCORING_VALUES = (
    "auto",
    "roc_auc",
    "average_precision",
    "f1_macro",
    "r2",
    "neg_root_mean_squared_error",
)


# ---------------------------------------------------------------------------
# Hardware profile & compute recommendations
# ---------------------------------------------------------------------------


def build_hardware_profile(
    gpu: dict[str, Any] | None,
    ram: dict[str, Any] | None,
    wsl2: dict[str, Any] | None,
    *,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Classify host hardware and recommend safe ZAO compute parameters.

    Tiers match the hardware guidance in ``README.md``:
    - ``gpu_high``: NVIDIA GPU with >= 20 GiB VRAM (e.g. RTX 3090/4090, A100, H100)
    - ``gpu_8gb``: NVIDIA GPU with < 20 GiB VRAM (e.g. RTX 2080 8GB)
    - ``apple_mps``: Apple Silicon GPU via PyTorch MPS
    - ``cpu_only``: No supported GPU detected
    """
    gpu_info = gpu or {}
    ram_info = ram or {}
    wsl_info = wsl2 or {}

    cpus = int(cpu_count if cpu_count is not None else (os.cpu_count() or 4))
    cpus = max(1, cpus)
    ram_total_gb = float(ram_info.get("total_gb") or 0.0)
    wsl_available = bool(wsl_info.get("available"))
    gpu_available = bool(gpu_info.get("available"))
    apple_mps = bool(gpu_info.get("apple_mps"))
    vram_total_mib = float(gpu_info.get("vram_total_mib") or 0.0)
    vram_gb = round(vram_total_mib / 1024.0, 1) if vram_total_mib > 0 else 0.0
    gpu_name = str(gpu_info.get("name") or "").strip()

    if gpu_available and vram_total_mib >= HIGH_VRAM_MIB_THRESHOLD:
        tier = "gpu_high"
        engine = "wsl2" if wsl_available else "windows"
        batch_size = 128
        chunk_size = 2000
        n_jobs = max(4, min(8, cpus // 2 if cpus >= 8 else cpus))
        precision = "bfloat16"
    elif gpu_available:
        tier = "gpu_8gb"
        engine = "wsl2" if wsl_available else "windows"
        batch_size = 16
        chunk_size = 200 if engine == "wsl2" else 500
        n_jobs = max(1, min(4, cpus))
        precision = "fp32"
    elif apple_mps:
        tier = "apple_mps"
        engine = "windows"
        batch_size = 16
        chunk_size = 500
        n_jobs = max(2, min(6, cpus // 2 if cpus >= 4 else cpus))
        precision = "fp32"
    else:
        tier = "cpu_only"
        engine = "windows"
        batch_size = 16 if ram_total_gb >= 16.0 else 8
        chunk_size = 200
        n_jobs = max(1, min(4, cpus // 2 if cpus >= 2 else 1))
        precision = "fp32"

    return {
        "tier": tier,
        "batch_size": batch_size,
        "chunk_size": chunk_size,
        "n_jobs": n_jobs,
        "engine": engine,
        "vram_gb": vram_gb,
        "ram_gb": round(ram_total_gb, 1),
        "gpu_name": gpu_name,
        "cpu_count": cpus,
        "precision": precision,
    }


# ---------------------------------------------------------------------------
# Target column inference & scoring recommendation
# ---------------------------------------------------------------------------


def _parse_finite_float(raw: Any) -> float | None:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def infer_target_profile(values: Sequence[Any], column: str = "") -> dict[str, Any]:
    """Infer task type, class balance, and recommended scoring metric for a target column."""
    cleaned: list[str] = []
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if not s or s.lower() in ("nan", "none", "null", "na"):
            continue
        cleaned.append(s)

    n = len(cleaned)
    if n == 0:
        return {
            "column": column,
            "inferred_task": "regression",
            "unique_count": 0,
            "non_empty_count": 0,
            "is_binary": False,
            "class_balance_ratio": None,
            "imbalanced": False,
            "recommended_scoring": "r2",
        }

    counts = Counter(cleaned)
    unique_count = len(counts)

    parsed_unique: list[float] = []
    all_numeric = True
    for s in counts:
        val = _parse_finite_float(s)
        if val is None:
            all_numeric = False
            break
        parsed_unique.append(val)

    if not all_numeric:
        inferred_task = "classification"
    elif unique_count <= 2:
        inferred_task = "classification"
    elif (
        unique_count <= 10
        and n >= 20
        and (unique_count / n) <= 0.2
        and all(v == int(v) for v in parsed_unique)
    ):
        inferred_task = "classification"
    else:
        inferred_task = "regression"

    if inferred_task == "regression":
        return {
            "column": column,
            "inferred_task": "regression",
            "unique_count": unique_count,
            "non_empty_count": n,
            "is_binary": False,
            "class_balance_ratio": None,
            "imbalanced": False,
            "recommended_scoring": "r2",
        }

    is_binary = unique_count == 2
    if unique_count >= 2:
        min_count = min(counts.values())
        max_count = max(counts.values())
        balance_ratio: float | None = round(min_count / max_count, 4) if max_count > 0 else None
        imbalanced = bool(balance_ratio is not None and balance_ratio < IMBALANCE_RATIO_THRESHOLD)
    else:
        balance_ratio = None
        imbalanced = False

    if is_binary:
        recommended_scoring = "average_precision" if imbalanced else "roc_auc"
    else:
        recommended_scoring = "f1_macro"

    return {
        "column": column,
        "inferred_task": "classification",
        "unique_count": unique_count,
        "non_empty_count": n,
        "is_binary": is_binary,
        "class_balance_ratio": balance_ratio,
        "imbalanced": imbalanced,
        "recommended_scoring": recommended_scoring,
    }


def infer_csv_target_profiles(
    rows: Sequence[dict[str, Any]],
    target_candidates: Sequence[str],
    max_rows: int | None = 5000,
) -> dict[str, dict[str, Any]]:
    """Infer target profiles for every candidate target column in parsed CSV rows."""
    sample_rows = rows if max_rows is None else rows[: max(0, max_rows)]
    profiles: dict[str, dict[str, Any]] = {}
    for col in target_candidates:
        vals = [r.get(col) for r in sample_rows]
        profiles[col] = infer_target_profile(vals, column=col)
    return profiles


def _clean_target_value(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "null", "na"):
        return None
    return s


def _sort_class_labels(labels: Sequence[str]) -> list[str]:
    parsed: list[tuple[float, str]] = []
    for lbl in labels:
        val = _parse_finite_float(lbl)
        if val is None:
            return sorted(labels)
        parsed.append((val, lbl))
    parsed.sort(key=lambda item: (item[0], item[1]))
    return [lbl for _, lbl in parsed]


def _order_split_names(assignments: Sequence[str]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for split_name in assignments:
        if split_name not in seen_set:
            seen_set.add(split_name)
            seen.append(split_name)
    if "Train" in seen_set or "Test" in seen_set:
        ordered = [s for s in ("Train", "Test") if s in seen_set]
        ordered.extend(s for s in seen if s not in ("Train", "Test"))
        return ordered
    if seen and all(s.startswith("Fold ") and s[5:].isdigit() for s in seen):
        return sorted(seen, key=lambda s: int(s[5:]))
    return seen


def compute_scaffold_split_diagnostics(
    assignments: Sequence[str],
    targets: Sequence[Any],
    column: str = "",
) -> dict[str, Any]:
    """Compute per-split target distribution statistics and structured warnings."""
    if len(assignments) != len(targets):
        raise ValueError(f"assignments length ({len(assignments)}) != targets length ({len(targets)})")

    profile = infer_target_profile(targets, column=column)
    task = profile["inferred_task"]
    split_order = _order_split_names(assignments)

    by_split_raw: dict[str, list[Any]] = {name: [] for name in split_order}
    for split_name, target_val in zip(assignments, targets, strict=True):
        by_split_raw[split_name].append(target_val)

    split_stats: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if task == "classification":
        all_cleaned = [c for v in targets if (c := _clean_target_value(v)) is not None]
        dataset_classes = _sort_class_labels(list(Counter(all_cleaned).keys()))
        profile["classes"] = dataset_classes

        for split_name in split_order:
            raw_vals = by_split_raw[split_name]
            cleaned = [c for v in raw_vals if (c := _clean_target_value(v)) is not None]
            labeled_count = len(cleaned)
            counts = Counter(cleaned)

            class_counts = {cls: int(counts.get(cls, 0)) for cls in dataset_classes}
            class_proportions = {
                cls: round(class_counts[cls] / labeled_count, 4) if labeled_count > 0 else 0.0
                for cls in dataset_classes
            }
            present_classes = [cls for cls in dataset_classes if class_counts[cls] > 0]
            missing_classes = [cls for cls in dataset_classes if class_counts[cls] == 0]
            present_class_count = len(present_classes)
            class_collapse = bool(len(dataset_classes) > 0 and present_class_count < 2)

            if present_class_count >= 2:
                present_counts = [class_counts[cls] for cls in present_classes]
                min_c = min(present_counts)
                max_c = max(present_counts)
                balance_ratio: float | None = round(min_c / max_c, 4) if max_c > 0 else None
                imbalanced = bool(balance_ratio is not None and balance_ratio < IMBALANCE_RATIO_THRESHOLD)
            elif missing_classes and labeled_count > 0:
                balance_ratio = 0.0
                imbalanced = False
            else:
                balance_ratio = None
                imbalanced = False

            split_stats.append(
                {
                    "split": split_name,
                    "total_count": len(raw_vals),
                    "labeled_count": labeled_count,
                    "class_counts": class_counts,
                    "class_proportions": class_proportions,
                    "present_class_count": present_class_count,
                    "missing_classes": missing_classes,
                    "class_collapse": class_collapse,
                    "class_balance_ratio": balance_ratio,
                    "imbalanced": imbalanced,
                }
            )

            is_test = split_name.strip().lower() == "test"
            if class_collapse:
                present_desc = ", ".join(present_classes) if present_classes else "none"
                warnings.append(
                    {
                        "code": "class_collapse",
                        "severity": "warning" if is_test else "error",
                        "split": split_name,
                        "labeled_count": labeled_count,
                        "present_classes": present_classes,
                        "missing_classes": missing_classes,
                        "message": f"Split '{split_name}' has fewer than two classes (present: {present_desc}).",
                    }
                )
            if is_test and missing_classes:
                warnings.append(
                    {
                        "code": "missing_holdout_classes",
                        "severity": "warning",
                        "split": split_name,
                        "labeled_count": labeled_count,
                        "present_classes": present_classes,
                        "missing_classes": missing_classes,
                        "message": (
                            f"Holdout split '{split_name}' is missing class(es): {', '.join(missing_classes)}; "
                            "holdout metrics will be incomplete."
                        ),
                    }
                )
            elif not class_collapse and missing_classes:
                warnings.append(
                    {
                        "code": "missing_classes",
                        "severity": "warning",
                        "split": split_name,
                        "labeled_count": labeled_count,
                        "present_classes": present_classes,
                        "missing_classes": missing_classes,
                        "message": f"Split '{split_name}' is missing class(es): {', '.join(missing_classes)}.",
                    }
                )
            if imbalanced:
                warnings.append(
                    {
                        "code": "severe_class_imbalance",
                        "severity": "warning",
                        "split": split_name,
                        "labeled_count": labeled_count,
                        "class_balance_ratio": balance_ratio,
                        "message": (
                            f"Split '{split_name}' has severe class imbalance "
                            f"(min/max ratio {balance_ratio:.2f})."
                        ),
                    }
                )
    else:
        dataset_nums: list[float] = []
        for v in targets:
            c = _clean_target_value(v)
            if c is None:
                continue
            num = _parse_finite_float(c)
            if num is not None:
                dataset_nums.append(num)

        if dataset_nums:
            dataset_mean = sum(dataset_nums) / len(dataset_nums)
            dataset_std = statistics.pstdev(dataset_nums)
            profile["mean"] = round(dataset_mean, 4)
            profile["std"] = round(dataset_std, 4)
            profile["median"] = round(statistics.median(dataset_nums), 4)
            profile["min"] = round(min(dataset_nums), 4)
            profile["max"] = round(max(dataset_nums), 4)
        else:
            dataset_mean = None
            dataset_std = None

        for split_name in split_order:
            raw_vals = by_split_raw[split_name]
            nums: list[float] = []
            for v in raw_vals:
                c = _clean_target_value(v)
                if c is None:
                    continue
                num = _parse_finite_float(c)
                if num is not None:
                    nums.append(num)

            labeled_count = len(nums)
            if labeled_count > 0:
                s_mean = sum(nums) / labeled_count
                s_std = statistics.pstdev(nums)
                s_median = statistics.median(nums)
                s_min = min(nums)
                s_max = max(nums)
                if dataset_mean is not None and dataset_std is not None and dataset_std > 0:
                    mean_shift_z: float | None = round(abs(s_mean - dataset_mean) / dataset_std, 4)
                    target_shift = bool(mean_shift_z >= REGRESSION_MEAN_SHIFT_THRESHOLD)
                else:
                    mean_shift_z = 0.0 if dataset_mean is not None else None
                    target_shift = False
                split_stats.append(
                    {
                        "split": split_name,
                        "total_count": len(raw_vals),
                        "labeled_count": labeled_count,
                        "mean": round(s_mean, 4),
                        "std": round(s_std, 4),
                        "median": round(s_median, 4),
                        "min": round(s_min, 4),
                        "max": round(s_max, 4),
                        "mean_shift_z": mean_shift_z,
                        "target_shift": target_shift,
                    }
                )
                if target_shift and dataset_mean is not None and mean_shift_z is not None:
                    warnings.append(
                        {
                            "code": "regression_mean_shift",
                            "severity": "warning",
                            "split": split_name,
                            "labeled_count": labeled_count,
                            "split_mean": round(s_mean, 4),
                            "dataset_mean": round(dataset_mean, 4),
                            "mean_shift_z": mean_shift_z,
                            "message": (
                                f"Split '{split_name}' mean ({s_mean:.4g}) shifts by {mean_shift_z:.2f} SD "
                                f"from dataset mean ({dataset_mean:.4g})."
                            ),
                        }
                    )
            else:
                split_stats.append(
                    {
                        "split": split_name,
                        "total_count": len(raw_vals),
                        "labeled_count": 0,
                        "mean": None,
                        "std": None,
                        "median": None,
                        "min": None,
                        "max": None,
                        "mean_shift_z": None,
                        "target_shift": False,
                    }
                )

    return {
        "target_profile": profile,
        "split_stats": split_stats,
        "warnings": warnings,
    }


def build_regression_quantile_bins(
    targets: Sequence[Any],
    n_bins: int = 5,
) -> tuple[list[str | None], int]:
    """Bin finite numeric targets into monotonic quantile labels without external deps.

    Returns ``(bin_labels, unique_bin_count)`` where blank / non-finite rows map
    to ``None``. Identical numeric values always map to the same bin.
    """
    parsed: list[float | None] = []
    finite_vals: list[float] = []
    for raw in targets:
        cleaned = _clean_target_value(raw)
        num = _parse_finite_float(cleaned) if cleaned is not None else None
        parsed.append(num)
        if num is not None:
            finite_vals.append(num)

    distinct_vals = set(finite_vals)
    if len(distinct_vals) < 2:
        return ([None] * len(targets), len(distinct_vals))

    sorted_vals = sorted(finite_vals)
    min_val = sorted_vals[0]
    max_val = sorted_vals[-1]
    m = len(sorted_vals)
    k = max(2, min(int(n_bins), len(distinct_vals)))
    raw_edges = [sorted_vals[int(i * m / k)] for i in range(1, k)]
    edges = sorted({e for e in raw_edges if e > min_val}) or [max_val]

    labels: list[str | None] = []
    used_bins: set[str] = set()
    for num in parsed:
        if num is None:
            labels.append(None)
        else:
            b_idx = bisect_right(edges, num)
            b_label = f"q{b_idx}"
            labels.append(b_label)
            used_bins.add(b_label)
    return (labels, len(used_bins))


def stratified_scaffold_train_test_split(
    groups: Sequence[str],
    targets: Sequence[Any],
    *,
    test_size: float = 0.2,
    seed: int = 42,
    column: str = "",
) -> dict[str, Any]:
    """Partition whole scaffold groups into Train/Test with target-aware bin-packing.

    Strictly preserves scaffold isolation (every molecule sharing a scaffold string
    lands in the same split) and uses ``seed`` for deterministic tie-breaking.
    Falls back cleanly (``applied=False``) when labels are missing or degenerate.
    """
    n = len(groups)
    if n != len(targets):
        raise ValueError(f"groups length ({n}) != targets length ({len(targets)})")

    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        scaffold_to_indices[str(g)].append(idx)

    if len(scaffold_to_indices) < 2:
        return {
            "applied": False,
            "assignments": None,
            "strategy": "group_shuffle",
            "status": "fallback_insufficient_groups",
            "note": "Fewer than two unique scaffolds; falling back to unstratified split.",
        }

    profile = infer_target_profile(targets, column=column)
    task = profile["inferred_task"]
    group_keys = sorted(scaffold_to_indices.keys())
    rng = random.Random(int(seed))
    tie_breaker = {g: rng.random() for g in group_keys}

    if task == "classification":
        cleaned_targets = [_clean_target_value(v) for v in targets]
        all_counts = Counter(c for c in cleaned_targets if c is not None)
        total_labeled = sum(all_counts.values())
        if total_labeled == 0:
            return {
                "applied": False,
                "assignments": None,
                "strategy": "group_shuffle",
                "status": "fallback_unlabeled",
                "note": "No labeled target values found; falling back to unstratified split.",
            }
        classes = _sort_class_labels(list(all_counts.keys()))
        if len(classes) < 2:
            return {
                "applied": False,
                "assignments": None,
                "strategy": "group_shuffle",
                "status": "fallback_insufficient_classes",
                "note": "Fewer than two unique target classes; falling back to unstratified split.",
            }

        dataset_props = {cls: all_counts[cls] / total_labeled for cls in classes}
        group_info: dict[str, dict[str, Any]] = {}
        for g in group_keys:
            idxs = scaffold_to_indices[g]
            cls_cnt = Counter(cleaned_targets[i] for i in idxs if cleaned_targets[i] is not None)
            group_info[g] = {
                "size": len(idxs),
                "labeled": sum(cls_cnt.values()),
                "counts": cls_cnt,
            }

        ordered_groups = sorted(
            group_keys,
            key=lambda g: (-group_info[g]["labeled"], -group_info[g]["size"], tie_breaker[g]),
        )

        def _clf_penalty(
            tr_n: int,
            te_n: int,
            tr_g: int,
            te_g: int,
            tr_lbl: int,
            te_lbl: int,
            tr_cls: dict[str, int],
            te_cls: dict[str, int],
            *,
            final: bool,
        ) -> float:
            if final and (tr_g == 0 or te_g == 0):
                return float("inf")
            placed_n = tr_n + te_n
            if placed_n <= 0:
                return 0.0
            actual_test_ratio = te_n / placed_n
            size_diff = actual_test_ratio - test_size
            penalty = 8.0 * (size_diff * size_diff)
            if final:
                excess = max(0.0, abs(size_diff) - 0.15)
                penalty += 80.0 * (excess * excess)

            if tr_lbl > 0:
                tr_present = sum(1 for c in classes if tr_cls[c] > 0)
                tr_missing = len(classes) - tr_present
                if tr_present < 2:
                    penalty += 1200.0 if final else 120.0
                penalty += (250.0 if final else 35.0) * tr_missing
                tr_err = sum(((tr_cls[c] / tr_lbl) - dataset_props[c]) ** 2 for c in classes)
                penalty += 30.0 * tr_err
                if tr_present >= 2:
                    present_vals = [tr_cls[c] for c in classes if tr_cls[c] > 0]
                    ratio = min(present_vals) / max(present_vals)
                    if ratio < IMBALANCE_RATIO_THRESHOLD:
                        penalty += (45.0 if final else 10.0) * (IMBALANCE_RATIO_THRESHOLD - ratio)
            elif final:
                penalty += 1500.0

            if te_lbl > 0:
                te_present = sum(1 for c in classes if te_cls[c] > 0)
                te_missing = len(classes) - te_present
                if te_present < 2:
                    penalty += 300.0 if final else 40.0
                penalty += (180.0 if final else 25.0) * te_missing
                te_err = sum(((te_cls[c] / te_lbl) - dataset_props[c]) ** 2 for c in classes)
                penalty += 30.0 * te_err
                if te_present >= 2:
                    present_vals = [te_cls[c] for c in classes if te_cls[c] > 0]
                    ratio = min(present_vals) / max(present_vals)
                    if ratio < IMBALANCE_RATIO_THRESHOLD:
                        penalty += (30.0 if final else 8.0) * (IMBALANCE_RATIO_THRESHOLD - ratio)
            elif final:
                penalty += 600.0

            return penalty

        group_split: dict[str, str] = {}
        tr_n = te_n = tr_g = te_g = tr_lbl = te_lbl = 0
        tr_cls = {c: 0 for c in classes}
        te_cls = {c: 0 for c in classes}

        for idx_pos, g in enumerate(ordered_groups):
            info = group_info[g]
            remaining = len(ordered_groups) - idx_pos - 1
            if remaining == 0 and tr_g == 0:
                choice = "Train"
            elif remaining == 0 and te_g == 0:
                choice = "Test"
            else:
                tr_cls_cand = {c: tr_cls[c] + info["counts"].get(c, 0) for c in classes}
                te_cls_cand = {c: te_cls[c] + info["counts"].get(c, 0) for c in classes}
                pen_tr = _clf_penalty(
                    tr_n + info["size"], te_n, tr_g + 1, te_g, tr_lbl + info["labeled"], te_lbl, tr_cls_cand, te_cls, final=False
                )
                pen_te = _clf_penalty(
                    tr_n, te_n + info["size"], tr_g, te_g + 1, tr_lbl, te_lbl + info["labeled"], tr_cls, te_cls_cand, final=False
                )
                if math.isclose(pen_tr, pen_te, rel_tol=1e-12, abs_tol=1e-12):
                    choice = "Test" if tie_breaker[g] < test_size else "Train"
                else:
                    choice = "Train" if pen_tr < pen_te else "Test"

            group_split[g] = choice
            if choice == "Train":
                tr_n += info["size"]
                tr_g += 1
                tr_lbl += info["labeled"]
                for c, cnt in info["counts"].items():
                    tr_cls[c] += cnt
            else:
                te_n += info["size"]
                te_g += 1
                te_lbl += info["labeled"]
                for c, cnt in info["counts"].items():
                    te_cls[c] += cnt

        # Deterministic local 1-group move refinement against exact final objective
        cur_pen = _clf_penalty(tr_n, te_n, tr_g, te_g, tr_lbl, te_lbl, tr_cls, te_cls, final=True)
        refine_order = list(ordered_groups)
        rng.shuffle(refine_order)
        for _ in range(12):
            improved = False
            for g in refine_order:
                info = group_info[g]
                cur_side = group_split[g]
                if cur_side == "Train":
                    if tr_g <= 1:
                        continue
                    tr_cls_new = {c: tr_cls[c] - info["counts"].get(c, 0) for c in classes}
                    te_cls_new = {c: te_cls[c] + info["counts"].get(c, 0) for c in classes}
                    new_pen = _clf_penalty(
                        tr_n - info["size"], te_n + info["size"], tr_g - 1, te_g + 1,
                        tr_lbl - info["labeled"], te_lbl + info["labeled"], tr_cls_new, te_cls_new, final=True
                    )
                    if new_pen + 1e-12 < cur_pen:
                        group_split[g] = "Test"
                        tr_n -= info["size"]
                        te_n += info["size"]
                        tr_g -= 1
                        te_g += 1
                        tr_lbl -= info["labeled"]
                        te_lbl += info["labeled"]
                        tr_cls, te_cls = tr_cls_new, te_cls_new
                        cur_pen = new_pen
                        improved = True
                else:
                    if te_g <= 1:
                        continue
                    tr_cls_new = {c: tr_cls[c] + info["counts"].get(c, 0) for c in classes}
                    te_cls_new = {c: te_cls[c] - info["counts"].get(c, 0) for c in classes}
                    new_pen = _clf_penalty(
                        tr_n + info["size"], te_n - info["size"], tr_g + 1, te_g - 1,
                        tr_lbl + info["labeled"], te_lbl - info["labeled"], tr_cls_new, te_cls_new, final=True
                    )
                    if new_pen + 1e-12 < cur_pen:
                        group_split[g] = "Train"
                        tr_n += info["size"]
                        te_n -= info["size"]
                        tr_g += 1
                        te_g -= 1
                        tr_lbl += info["labeled"]
                        te_lbl -= info["labeled"]
                        tr_cls, te_cls = tr_cls_new, te_cls_new
                        cur_pen = new_pen
                        improved = True
            if not improved:
                break

        assignments = [""] * n
        for g, idxs in scaffold_to_indices.items():
            side = group_split[g]
            for i in idxs:
                assignments[i] = side
        return {
            "applied": True,
            "assignments": assignments,
            "strategy": "stratified_group_shuffle",
            "status": "applied",
            "note": None,
        }

    # Regression branch
    parsed_nums: list[float | None] = []
    all_nums: list[float] = []
    for v in targets:
        c = _clean_target_value(v)
        num = _parse_finite_float(c) if c is not None else None
        parsed_nums.append(num)
        if num is not None:
            all_nums.append(num)

    if not all_nums:
        return {
            "applied": False,
            "assignments": None,
            "strategy": "group_shuffle",
            "status": "fallback_unlabeled",
            "note": "No finite numeric target values found; falling back to unstratified split.",
        }
    if len(set(all_nums)) < 2:
        return {
            "applied": False,
            "assignments": None,
            "strategy": "group_shuffle",
            "status": "fallback_insufficient_bins",
            "note": "Fewer than two distinct numeric target values; falling back to unstratified split.",
        }

    dataset_mean = sum(all_nums) / len(all_nums)
    dataset_std = statistics.pstdev(all_nums)
    denom_std = dataset_std if dataset_std > 0 else 1.0

    group_info_reg: dict[str, dict[str, Any]] = {}
    for g in group_keys:
        idxs = scaffold_to_indices[g]
        vals = [parsed_nums[i] for i in idxs if parsed_nums[i] is not None]
        g_sum = sum(vals)
        g_lbl = len(vals)
        g_dev = abs((g_sum / g_lbl) - dataset_mean) / denom_std if g_lbl > 0 else 0.0
        group_info_reg[g] = {
            "size": len(idxs),
            "labeled": g_lbl,
            "sum": g_sum,
            "dev": g_dev,
        }

    ordered_groups = sorted(
        group_keys,
        key=lambda g: (-group_info_reg[g]["labeled"], -group_info_reg[g]["dev"], -group_info_reg[g]["size"], tie_breaker[g]),
    )

    def _reg_penalty(
        tr_n: int,
        te_n: int,
        tr_g: int,
        te_g: int,
        tr_lbl: int,
        te_lbl: int,
        tr_sum: float,
        te_sum: float,
        *,
        final: bool,
    ) -> float:
        if final and (tr_g == 0 or te_g == 0):
            return float("inf")
        placed_n = tr_n + te_n
        if placed_n <= 0:
            return 0.0
        size_diff = (te_n / placed_n) - test_size
        penalty = 8.0 * (size_diff * size_diff)
        if final:
            excess = max(0.0, abs(size_diff) - 0.15)
            penalty += 80.0 * (excess * excess)

        if tr_lbl > 0:
            z_tr = abs((tr_sum / tr_lbl) - dataset_mean) / denom_std
            penalty += 25.0 * (z_tr * z_tr)
            if z_tr >= REGRESSION_MEAN_SHIFT_THRESHOLD:
                penalty += (200.0 if final else 30.0) * (1.0 + z_tr - REGRESSION_MEAN_SHIFT_THRESHOLD)
        elif final:
            penalty += 500.0

        if te_lbl > 0:
            z_te = abs((te_sum / te_lbl) - dataset_mean) / denom_std
            penalty += 25.0 * (z_te * z_te)
            if z_te >= REGRESSION_MEAN_SHIFT_THRESHOLD:
                penalty += (200.0 if final else 30.0) * (1.0 + z_te - REGRESSION_MEAN_SHIFT_THRESHOLD)
        elif final:
            penalty += 500.0

        return penalty

    group_split_reg: dict[str, str] = {}
    tr_n = te_n = tr_g = te_g = tr_lbl = te_lbl = 0
    tr_sum = te_sum = 0.0

    for idx_pos, g in enumerate(ordered_groups):
        info = group_info_reg[g]
        remaining = len(ordered_groups) - idx_pos - 1
        if remaining == 0 and tr_g == 0:
            choice = "Train"
        elif remaining == 0 and te_g == 0:
            choice = "Test"
        else:
            pen_tr = _reg_penalty(
                tr_n + info["size"], te_n, tr_g + 1, te_g, tr_lbl + info["labeled"], te_lbl, tr_sum + info["sum"], te_sum, final=False
            )
            pen_te = _reg_penalty(
                tr_n, te_n + info["size"], tr_g, te_g + 1, tr_lbl, te_lbl + info["labeled"], tr_sum, te_sum + info["sum"], final=False
            )
            if math.isclose(pen_tr, pen_te, rel_tol=1e-12, abs_tol=1e-12):
                choice = "Test" if tie_breaker[g] < test_size else "Train"
            else:
                choice = "Train" if pen_tr < pen_te else "Test"

        group_split_reg[g] = choice
        if choice == "Train":
            tr_n += info["size"]
            tr_g += 1
            tr_lbl += info["labeled"]
            tr_sum += info["sum"]
        else:
            te_n += info["size"]
            te_g += 1
            te_lbl += info["labeled"]
            te_sum += info["sum"]

    cur_pen = _reg_penalty(tr_n, te_n, tr_g, te_g, tr_lbl, te_lbl, tr_sum, te_sum, final=True)
    refine_order = list(ordered_groups)
    rng.shuffle(refine_order)
    for _ in range(12):
        improved = False
        for g in refine_order:
            info = group_info_reg[g]
            cur_side = group_split_reg[g]
            if cur_side == "Train":
                if tr_g <= 1:
                    continue
                new_pen = _reg_penalty(
                    tr_n - info["size"], te_n + info["size"], tr_g - 1, te_g + 1,
                    tr_lbl - info["labeled"], te_lbl + info["labeled"], tr_sum - info["sum"], te_sum + info["sum"], final=True
                )
                if new_pen + 1e-12 < cur_pen:
                    group_split_reg[g] = "Test"
                    tr_n -= info["size"]
                    te_n += info["size"]
                    tr_g -= 1
                    te_g += 1
                    tr_lbl -= info["labeled"]
                    te_lbl += info["labeled"]
                    tr_sum -= info["sum"]
                    te_sum += info["sum"]
                    cur_pen = new_pen
                    improved = True
            else:
                if te_g <= 1:
                    continue
                new_pen = _reg_penalty(
                    tr_n + info["size"], te_n - info["size"], tr_g + 1, te_g - 1,
                    tr_lbl + info["labeled"], te_lbl - info["labeled"], tr_sum + info["sum"], te_sum - info["sum"], final=True
                )
                if new_pen + 1e-12 < cur_pen:
                    group_split_reg[g] = "Train"
                    tr_n += info["size"]
                    te_n -= info["size"]
                    tr_g += 1
                    te_g -= 1
                    tr_lbl += info["labeled"]
                    te_lbl -= info["labeled"]
                    tr_sum += info["sum"]
                    te_sum -= info["sum"]
                    cur_pen = new_pen
                    improved = True
        if not improved:
            break

    assignments = [""] * n
    for g, idxs in scaffold_to_indices.items():
        side = group_split_reg[g]
        for i in idxs:
            assignments[i] = side
    return {
        "applied": True,
        "assignments": assignments,
        "strategy": "regression_balanced_group_shuffle",
        "status": "applied",
        "note": None,
    }


# ---------------------------------------------------------------------------
# Cluster parameter recommendations
# ---------------------------------------------------------------------------


def recommend_cluster_params(n_molecules: int) -> dict[str, int]:
    """Recommend library-aware k-means ``k``, MaxMin ``pick_count``, and ``max_molecules``."""
    n = max(0, int(n_molecules or 0))
    if n <= 0:
        return {"k": 6, "pick_count": 12, "max_molecules": 4000}

    max_molecules = min(max(10, n), 4000)
    eff = min(n, max_molecules)

    if eff <= 4:
        k = 2
    else:
        raw_k = round(math.sqrt(eff / 2.0))
        max_k = min(20, max(2, eff // 3))
        k = max(2, min(max_k, raw_k))

    raw_pick = round(eff * 0.1)
    pick_count = max(1, min(50, eff, max(k, raw_pick)))

    return {
        "k": int(k),
        "pick_count": int(pick_count),
        "max_molecules": int(max_molecules),
    }


# ---------------------------------------------------------------------------
# Shared preflight & anti-leakage audit (CLI + FastAPI)
# ---------------------------------------------------------------------------


CLEAN_PREVIEW_LIMIT = 200
RDKIT_INVALID_REASONS = frozenset({"empty_smiles", "invalid_smiles"})


@lru_cache(maxsize=1)
def _get_rdkit_chem():
    from rdkit import Chem

    return Chem


@lru_cache(maxsize=1)
def _get_eligibility_deps():
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from zao.preprocess.standardize import standardize_smiles

    return Chem, AllChem, Descriptors, standardize_smiles


@lru_cache(maxsize=1)
def _get_rdkit_applicability_deps():
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold

    return Chem, Descriptors, MurckoScaffold


@lru_cache(maxsize=1)
def _get_rdkit_standardize_deps():
    from rdkit import rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return rdBase, rdMolStandardize, rdMolStandardize.Uncharger()


def inspect_smiles_rdkit_only(smi: str) -> tuple[bool, str, str | None]:
    """Return ``(valid, reason_code, canonical_smiles)`` using only RDKit SMILES parsing."""
    if not smi:
        return False, "empty_smiles", None

    Chem = _get_rdkit_chem()
    raw_mol = Chem.MolFromSmiles(smi)
    if raw_mol is None:
        return False, "invalid_smiles", None
    return True, "ok", Chem.MolToSmiles(raw_mol, canonical=True)


def inspect_smiles_eligibility(smi: str) -> tuple[bool, str, str | None]:
    """Return ``(eligible, reason_code, canonical_parent_smiles)`` for one SMILES."""
    if not smi:
        return False, "empty_smiles", None

    Chem, AllChem, Descriptors, standardize_smiles = _get_eligibility_deps()

    raw_mol = Chem.MolFromSmiles(smi)
    if raw_mol is None:
        return False, "invalid_smiles", None

    std = standardize_smiles(smi)
    if std is None:
        mw_raw = Descriptors.MolWt(raw_mol)
        if not (100.0 < mw_raw < 1000.0):
            return False, "mw_out_of_range", None
        return False, "standardize_failed", None

    std_mol_no_h = raw_mol if std == smi else Chem.MolFromSmiles(std)
    if std_mol_no_h is None:
        return False, "standardize_failed", None
    std_mol = Chem.AddHs(std_mol_no_h)
    n_atoms = std_mol.GetNumAtoms()
    mw = Descriptors.MolWt(std_mol)
    if not (100.0 < mw < 1000.0):
        return False, "mw_out_of_range", std
    if n_atoms > 100:
        return False, "atoms_gt_100", std
    if AllChem.MMFFGetMoleculeProperties(std_mol) is None:
        return False, "missing_mmff94", std
    return True, "ok", std


def _default_scaffold_groups(smiles: Sequence[str], scaffold: str) -> list[Any]:
    from zao import scaffold_groups

    return list(scaffold_groups(list(smiles), scaffold=scaffold))


_DEFAULT_SCAFFOLD_GROUPS_ORIG = _default_scaffold_groups


def _select_sample_indices(total: int, max_rows: int | None) -> list[int]:
    if max_rows is None or total <= max_rows:
        return list(range(total))
    # Deterministic evenly spaced stride keeps sampling reproducible across runs.
    step = total / max_rows
    return [min(total - 1, int(i * step)) for i in range(max_rows)]


def audit_dataset(
    smiles: Sequence[str],
    names: Sequence[str | None] | None = None,
    targets: Sequence[Any] | None = None,
    *,
    mode: str = "zao",
    max_rows: int | None = None,
    max_seconds: float | None = None,
    include_groups: bool = False,
    include_indices: bool = False,
    scaffolds: Sequence[str] = ("generic", "murcko"),
    inspect_fn: Callable[[str], tuple[bool, str, str | None]] | None = None,
    scaffold_fn: Callable[[Sequence[str], str], Sequence[Any]] | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run ZAO domain eligibility, salt-collision, target-conflict, and scaffold audit.

    Parameters
    ----------
    smiles:
        Raw SMILES strings.
    names:
        Optional display names aligned with ``smiles``.
    targets:
        Optional target values aligned with ``smiles`` for duplicate label conflict detection.
    mode:
        Inspection mode: ``"zao"`` (default, full ZAO encoder eligibility) or
        ``"rdkit_only"`` (checks only RDKit parse validity and skips ZAO MW, atom-count,
        MMFF94, and standardization checks).
    max_rows:
        Optional cap on evaluated rows (for responsive API feedback on huge CSVs).
        Pass ``None`` to audit every row (used by ``examples/preflight_check.py``).
    max_seconds:
        Optional wall-clock budget in seconds for the per-row inspection loop.
    include_groups:
        When ``True``, return ``dedup_indices``, ``ineligible_indices``,
        ``rdkit_invalid_indices``, ``dedup_parents``, ``gen_groups``, and ``mur_groups``
        for CLI clean export.
    include_indices:
        When ``True``, return ``dedup_indices``, ``ineligible_indices``,
        ``rdkit_invalid_indices``, ``removal_preview``, and ``duplicate_preview`` without
        serializing SMILES group arrays (unless ``include_groups`` is also ``True``).
    scaffolds:
        Scaffold types to compute (subset of ``("generic", "murcko")``). Pass ``()``
        to skip scaffold extraction entirely.
    inspect_fn / scaffold_fn:
        Optional injectable callbacks for dependency-free unit testing.
    """
    started = time.monotonic()
    total = len(smiles)
    if total == 0:
        raise ValueError("No records provided for preflight audit.")
    if mode not in ("zao", "rdkit_only"):
        raise ValueError(f"Unsupported preflight mode: {mode!r}")

    if inspect_fn is not None:
        row_inspector = inspect_fn
    elif mode == "rdkit_only":
        row_inspector = inspect_smiles_rdkit_only
    else:
        row_inspector = inspect_smiles_eligibility
    scaf_runner = scaffold_fn or _default_scaffold_groups

    indices = _select_sample_indices(total, max_rows)
    sampled = len(indices) < total

    reasons: Counter[str] = Counter()
    eligible_entries: list[tuple[int, str, str, str]] = []
    ineligible_indices: list[int] = []
    rdkit_invalid_indices: list[int] = []
    removal_preview: list[dict[str, Any]] = []
    parent_groups: dict[str, list[tuple[int, str, str | None]]] = defaultdict(list)

    evaluated = 0
    for idx in indices:
        if cancel_event is not None and cancel_event.is_set():
            sampled = True
            break
        if max_seconds is not None and evaluated > 0 and (time.monotonic() - started) >= max_seconds:
            sampled = True
            break
        smi = (smiles[idx] or "").strip()
        raw_name = names[idx] if (names is not None and idx < len(names)) else None
        nm = (str(raw_name).strip() if raw_name is not None else "") or f"Mol_{idx + 1}"
        raw_tgt = targets[idx] if (targets is not None and idx < len(targets)) else None
        tgt = str(raw_tgt).strip() if raw_tgt is not None else None

        ok, reason, std = row_inspector(smi)
        if mode == "rdkit_only" and reason not in RDKIT_INVALID_REASONS:
            ok = True
            reason = "ok"
            std = std or smi
        reasons[reason] += 1
        evaluated += 1
        if ok and std is not None:
            parent_groups[std].append((idx, nm, tgt))
            eligible_entries.append((idx, nm, smi, std))
        else:
            ineligible_indices.append(idx)
            if reason in RDKIT_INVALID_REASONS:
                rdkit_invalid_indices.append(idx)
            if include_indices and len(removal_preview) < CLEAN_PREVIEW_LIMIT:
                removal_preview.append(
                    {
                        "index": idx,
                        "name": nm,
                        "smiles": smi,
                        "reason": reason,
                    }
                )

    valid_rdkit = evaluated - reasons["empty_smiles"] - reasons["invalid_smiles"]
    n_eligible = reasons["ok"]
    pass_rate = round(100.0 * n_eligible / evaluated, 1) if evaluated else 0.0

    fail_keys = (
        "empty_smiles",
        "invalid_smiles",
        "mw_out_of_range",
        "atoms_gt_100",
        "missing_mmff94",
        "standardize_failed",
    )
    failure_breakdown = {k: int(reasons[k]) for k in fail_keys if reasons[k] > 0}

    collisions = {p: items for p, items in parent_groups.items() if len(items) > 1}
    dedup_indices: list[int] = []
    dedup_parents: list[str] = []
    duplicate_preview: list[dict[str, Any]] = []
    seen_parents: dict[str, str] = {}
    for orig_idx, nm, smi, std in eligible_entries:
        if std not in seen_parents:
            seen_parents[std] = nm
            dedup_indices.append(orig_idx)
            dedup_parents.append(std)
        elif include_indices and len(duplicate_preview) < CLEAN_PREVIEW_LIMIT:
            duplicate_preview.append(
                {
                    "index": orig_idx,
                    "name": nm,
                    "smiles": smi,
                    "parent_smiles": std,
                    "kept_name": seen_parents[std],
                }
            )

    conflict_count = 0
    collision_examples: list[str] = []
    collision_rows = sum(len(items) for items in collisions.values())
    has_targets = targets is not None
    for std, items in collisions.items():
        tgts = {t for _, _, t in items if t is not None and t != ""}
        if has_targets and len(tgts) > 1:
            conflict_count += 1
        if len(collision_examples) < 5:
            names_str = ", ".join(nm for _, nm, _ in items[:4])
            collision_examples.append(f"{names_str} -> {std}")

    gen_groups: list[Any] = []
    mur_groups: list[Any] = []
    gen_unique = 0
    mur_unique = 0
    max_cluster_cnt = 0
    max_cluster_pct = 0.0
    rec_cv = 0

    requested_scaffolds = set(scaffolds)
    if dedup_parents and (cancel_event is None or not cancel_event.is_set()):
        if "generic" in requested_scaffolds and (cancel_event is None or not cancel_event.is_set()):
            gen_groups = list(scaf_runner(dedup_parents, "generic"))
            gen_counts = Counter(gen_groups)
            gen_unique = len(gen_counts)
            max_cluster_cnt = max(gen_counts.values()) if gen_counts else 0
            max_cluster_pct = round(100.0 * max_cluster_cnt / len(dedup_parents), 1)
            rec_cv = min(5, gen_unique)
        if "murcko" in requested_scaffolds and (cancel_event is None or not cancel_event.is_set()):
            mur_groups = list(scaf_runner(dedup_parents, "murcko"))
            mur_counts = Counter(mur_groups)
            mur_unique = len(mur_counts)
    elif dedup_parents and cancel_event is not None and cancel_event.is_set():
        sampled = True

    result: dict[str, Any] = {
        "total_rows": total,
        "evaluated_rows": evaluated,
        "sampled": sampled,
        "valid_rdkit": int(valid_rdkit),
        "eligible_count": int(n_eligible),
        "pass_rate": pass_rate,
        "failure_breakdown": failure_breakdown,
        "unique_parents": len(dedup_parents),
        "salt_collision_groups": len(collisions),
        "salt_collision_rows": int(collision_rows),
        "salt_collision_examples": collision_examples,
        "target_conflicts": int(conflict_count),
        "generic_scaffolds": int(gen_unique),
        "murcko_scaffolds": int(mur_unique),
        "max_scaffold_count": int(max_cluster_cnt),
        "max_scaffold_pct": max_cluster_pct,
        "dominant_scaffold_warning": bool(max_cluster_pct > DOMINANT_SCAFFOLD_PCT_THRESHOLD),
        "recommended_cv": int(rec_cv),
        "cv_feasible": bool(rec_cv >= 2),
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 1),
    }
    if include_indices or include_groups:
        result["dedup_indices"] = dedup_indices
        result["ineligible_indices"] = ineligible_indices
        result["rdkit_invalid_indices"] = rdkit_invalid_indices
    if include_indices:
        result["removal_preview"] = removal_preview
        result["duplicate_preview"] = duplicate_preview
    if include_groups:
        result["dedup_parents"] = dedup_parents
        result["gen_groups"] = gen_groups
        result["mur_groups"] = mur_groups
    return result


# ---------------------------------------------------------------------------
# Predict, Scaffold, Search, and EGMOF recommendations
# ---------------------------------------------------------------------------


def assess_predict_applicability(
    preflight: dict[str, Any],
    model_meta: dict[str, Any] | None = None,
    *,
    query_scaffolds: Sequence[Any] | None = None,
    query_mws: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """Assess prediction-set eligibility and chemical-space overlap against a saved model."""
    evaluated = max(0, int(preflight.get("evaluated_rows") or 0))
    eligible = max(0, int(preflight.get("eligible_count") or 0))
    ineligible = max(0, evaluated - eligible)
    failure_breakdown = dict(preflight.get("failure_breakdown") or {})

    meta = model_meta or {}
    raw_train_scaffolds = meta.get("training_scaffolds")
    train_scaffold_set = (
        {str(s) for s in raw_train_scaffolds if s is not None and str(s) != ""}
        if isinstance(raw_train_scaffolds, (list, tuple, set))
        else set()
    )

    scaffolds_to_check = (
        list(query_scaffolds)
        if query_scaffolds is not None
        else list(preflight.get("gen_groups") or [])
    )
    novel_scaffold_molecules = 0
    scaffold_checked_molecules = 0
    novel_unique_scaffolds: set[str] = set()
    if train_scaffold_set and scaffolds_to_check:
        for scaf in scaffolds_to_check:
            key = str(scaf) if scaf is not None else ""
            if key:
                scaffold_checked_molecules += 1
                if key not in train_scaffold_set:
                    novel_scaffold_molecules += 1
                    novel_unique_scaffolds.add(key)

    mw_min = _parse_finite_float(meta.get("mw_min"))
    mw_max = _parse_finite_float(meta.get("mw_max"))
    mw_checked_molecules = 0
    mw_out_of_range_molecules = 0
    if (mw_min is not None or mw_max is not None) and query_mws is not None:
        for raw_mw in query_mws:
            mw = _parse_finite_float(raw_mw)
            if mw is None:
                continue
            mw_checked_molecules += 1
            if (mw_min is not None and mw < mw_min) or (mw_max is not None and mw > mw_max):
                mw_out_of_range_molecules += 1

    has_domain_meta = bool(
        train_scaffold_set
        or mw_min is not None
        or mw_max is not None
        or meta.get("generic_scaffold_count") is not None
    )

    warnings: list[str] = []
    if ineligible > 0:
        warnings.append("ineligible_molecules")
    if novel_scaffold_molecules > 0:
        warnings.append("novel_scaffolds")
    if mw_out_of_range_molecules > 0:
        warnings.append("mw_out_of_range")

    return {
        "evaluated_rows": evaluated,
        "eligible_count": eligible,
        "ineligible_count": ineligible,
        "all_ineligible": bool(evaluated > 0 and eligible == 0),
        "can_exclude_ineligible": bool(ineligible > 0 and eligible > 0),
        "failure_breakdown": failure_breakdown,
        "has_domain_meta": has_domain_meta,
        "novel_scaffold_molecules": int(novel_scaffold_molecules),
        "novel_scaffold_unique": len(novel_unique_scaffolds),
        "scaffold_checked_molecules": int(scaffold_checked_molecules),
        "mw_out_of_range_molecules": int(mw_out_of_range_molecules),
        "mw_checked_molecules": int(mw_checked_molecules),
        "mw_min": meta.get("mw_min"),
        "mw_max": meta.get("mw_max"),
        "warnings": warnings,
    }


def _extract_primary_model_score(
    model_info: dict[str, Any],
    model_meta: dict[str, Any] | None = None,
) -> tuple[float | None, str | None]:
    """Extract a comparable primary CV/holdout score for tiebreaking."""
    meta = model_meta if isinstance(model_meta, dict) else {}
    cv_scores = meta.get("cv_scores") or model_info.get("cv_scores") or {}
    metrics = meta.get("metrics") or model_info.get("metrics") or {}
    preferred_metric = meta.get("scoring") or model_info.get("scoring")

    if isinstance(cv_scores, dict) and cv_scores:
        if preferred_metric and preferred_metric in cv_scores:
            val = _parse_finite_float(cv_scores[preferred_metric])
            if val is not None:
                return val, f"CV {preferred_metric}"
        for k, raw in cv_scores.items():
            val = _parse_finite_float(raw)
            if val is not None:
                return val, f"CV {k}"

    if isinstance(metrics, dict) and metrics:
        for k in ("r2", "roc_auc", "average_precision", "f1_macro", "f1_weighted", "accuracy"):
            if k in metrics:
                val = _parse_finite_float(metrics[k])
                if val is not None:
                    return val, k.upper()
        for k, raw in metrics.items():
            val = _parse_finite_float(raw)
            if val is not None:
                return val, str(k).upper()

    return None, None


def rank_models_for_query(
    preflight: dict[str, Any],
    models_with_meta: Sequence[tuple[dict[str, Any], dict[str, Any] | None]],
    *,
    query_scaffolds: Sequence[Any] | None = None,
    query_mws: Sequence[float | None] | None = None,
    current_model: str | None = None,
) -> dict[str, Any]:
    """Score and rank all saved QSAR models against query SMILES using cached ``.meta.json`` only.

    Models with applicability-domain metadata (``training_scaffolds`` or ``mw_min``/``mw_max``)
    are ranked by chemical applicability score (in-domain scaffold overlap and MW coverage first,
    with primary CV score and training sample count as tiebreakers). Models missing domain
    metadata remain in the output with ``compatibility="unranked"`` rather than being hidden.
    """
    scaffolds_list = (
        list(query_scaffolds)
        if query_scaffolds is not None
        else list(preflight.get("gen_groups") or [])
    )
    mws_list = list(query_mws) if query_mws is not None else None
    evaluated_rows = max(0, int(preflight.get("evaluated_rows") or len(scaffolds_list) or (len(mws_list) if mws_list else 0)))

    scored_entries: list[dict[str, Any]] = []
    for model_info, model_meta in models_with_meta:
        meta = model_meta if isinstance(model_meta, dict) else {}
        app_info = assess_predict_applicability(
            preflight,
            model_meta=meta,
            query_scaffolds=scaffolds_list,
            query_mws=mws_list,
        )

        raw_train_scaffolds = meta.get("training_scaffolds")
        train_scaffold_set = (
            {str(s) for s in raw_train_scaffolds if s is not None and str(s) != ""}
            if isinstance(raw_train_scaffolds, (list, tuple, set))
            else set()
        )
        mw_min = _parse_finite_float(meta.get("mw_min"))
        mw_max = _parse_finite_float(meta.get("mw_max"))
        can_check_scaffold = bool(train_scaffold_set and scaffolds_list)
        can_check_mw = bool((mw_min is not None or mw_max is not None) and mws_list is not None)
        has_rankable_domain = has_applicability_domain_meta(meta)

        scaffold_checked = int(app_info.get("scaffold_checked_molecules") or 0)
        novel_scaf_mols = int(app_info.get("novel_scaffold_molecules") or 0)
        mw_checked = int(app_info.get("mw_checked_molecules") or 0)
        mw_out_mols = int(app_info.get("mw_out_of_range_molecules") or 0)

        scaffold_coverage: float | None = None
        if can_check_scaffold and scaffold_checked > 0:
            scaffold_coverage = max(0.0, min(1.0, (scaffold_checked - novel_scaf_mols) / scaffold_checked))

        mw_coverage: float | None = None
        if can_check_mw and mw_checked > 0:
            mw_coverage = max(0.0, min(1.0, (mw_checked - mw_out_mols) / mw_checked))

        # Per-molecule in-domain check across available criteria
        in_domain_count = 0
        checked_count = 0
        n_q = max(len(scaffolds_list), len(mws_list) if mws_list is not None else 0)
        if has_rankable_domain and n_q > 0:
            for idx in range(n_q):
                scaf_ok = True
                mw_ok = True
                checked_any = False
                if can_check_scaffold and idx < len(scaffolds_list):
                    key = str(scaffolds_list[idx]) if scaffolds_list[idx] is not None else ""
                    if key:
                        checked_any = True
                        if key not in train_scaffold_set:
                            scaf_ok = False
                if can_check_mw and mws_list is not None and idx < len(mws_list):
                    mw_val = _parse_finite_float(mws_list[idx])
                    if mw_val is not None:
                        checked_any = True
                        if (mw_min is not None and mw_val < mw_min) or (mw_max is not None and mw_val > mw_max):
                            mw_ok = False
                if checked_any:
                    checked_count += 1
                    if scaf_ok and mw_ok:
                        in_domain_count += 1

        applicability_score: float | None = None
        if has_rankable_domain and checked_count > 0:
            applicability_score = round(in_domain_count / checked_count, 4)

        if applicability_score is None:
            compatibility = "unranked"
        elif applicability_score >= 0.85:
            compatibility = "high"
        elif applicability_score >= 0.5:
            compatibility = "medium"
        else:
            compatibility = "low"

        primary_score, primary_score_label = _extract_primary_model_score(model_info, meta)
        raw_samples = model_info.get("n_samples")
        if raw_samples is None:
            raw_samples = meta.get("n_samples")
        n_samples = int(raw_samples) if isinstance(raw_samples, (int, float)) and not isinstance(raw_samples, bool) else None

        scored_entries.append(
            {
                "name": str(model_info.get("name") or ""),
                "task_type": model_info.get("task_type") or meta.get("task_type") or "regression",
                "engine": model_info.get("engine") or meta.get("engine") or "windows",
                "n_samples": n_samples,
                "primary_score": round(primary_score, 4) if primary_score is not None else None,
                "primary_score_label": primary_score_label,
                "has_domain_meta": has_rankable_domain,
                "compatibility": compatibility,
                "applicability_score": applicability_score,
                "scaffold_coverage": round(scaffold_coverage, 4) if scaffold_coverage is not None else None,
                "mw_coverage": round(mw_coverage, 4) if mw_coverage is not None else None,
                "in_domain_count": in_domain_count,
                "checked_count": checked_count,
                "novel_scaffold_molecules": novel_scaf_mols,
                "novel_scaffold_unique": int(app_info.get("novel_scaffold_unique") or 0),
                "mw_out_of_range_molecules": mw_out_mols,
                "mw_min": meta.get("mw_min"),
                "mw_max": meta.get("mw_max"),
                "warnings": list(app_info.get("warnings") or []),
            }
        )

    def _sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        is_ranked = item["applicability_score"] is not None
        app_score = item["applicability_score"] if is_ranked else -1.0
        scaf_cov = item["scaffold_coverage"] if item["scaffold_coverage"] is not None else -1.0
        mw_cov = item["mw_coverage"] if item["mw_coverage"] is not None else -1.0
        prim = item["primary_score"] if item["primary_score"] is not None else -1e9
        n_samp = item["n_samples"] if item["n_samples"] is not None else -1
        return (1 if is_ranked else 0, app_score, scaf_cov, mw_cov, prim, n_samp, item["name"])

    scored_entries.sort(key=_sort_key, reverse=True)

    ranked_count = 0
    unranked_count = 0
    for item in scored_entries:
        if item["applicability_score"] is not None:
            ranked_count += 1
            item["rank"] = ranked_count
        else:
            unranked_count += 1
            item["rank"] = None

    best = scored_entries[0] if scored_entries and scored_entries[0]["applicability_score"] is not None else None
    current_entry = (
        next((m for m in scored_entries if m["name"] == current_model), None)
        if current_model
        else None
    )

    recommended_models: list[dict[str, Any]] = []
    for item in scored_entries:
        if item["compatibility"] in ("high", "medium"):
            recommended_models.append(item)
        if len(recommended_models) >= 5:
            break

    has_better_recommendation = False
    if best is not None and best["compatibility"] in ("high", "medium"):
        if not current_model or current_entry is None:
            has_better_recommendation = True
        elif current_entry["name"] != best["name"]:
            cur_score = current_entry["applicability_score"]
            if cur_score is None or (best["applicability_score"] or 0.0) > cur_score + 0.01:
                has_better_recommendation = True

    return {
        "best": best,
        "models": scored_entries,
        "recommended_models": recommended_models,
        "has_better_recommendation": has_better_recommendation,
        "current_model": current_model,
        "total_models": len(scored_entries),
        "ranked_count": ranked_count,
        "unranked_count": unranked_count,
        "evaluated_rows": evaluated_rows,
        "truncated": False,
    }


def has_applicability_domain_meta(model_meta: dict[str, Any] | None) -> bool:
    """Return True when ``model_meta`` carries training scaffolds or MW bounds."""
    if not isinstance(model_meta, dict):
        return False
    raw_scaffolds = model_meta.get("training_scaffolds")
    if isinstance(raw_scaffolds, (list, tuple, set)) and any(
        s is not None and str(s) != "" for s in raw_scaffolds
    ):
        return True
    if _parse_finite_float(model_meta.get("mw_min")) is not None:
        return True
    if _parse_finite_float(model_meta.get("mw_max")) is not None:
        return True
    return False


_ORGANIC_ATOMIC_NUMS = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})


def _default_mol_wt(smi: str) -> float | None:
    if not smi:
        return None
    try:
        Chem, Descriptors, _ = _get_rdkit_applicability_deps()

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return float(Descriptors.MolWt(mol))
    except Exception:
        return None


_DEFAULT_MOL_WT_ORIG = _default_mol_wt


def _generic_scaffold_from_mol(smi: str, mol: Any, Chem: Any, MurckoScaffold: Any) -> str:
    """Extract a canonical generic Murcko scaffold matching ``zao.scaffold_groups(..., scaffold='generic')``."""
    needs_std = (
        "." in smi
        or "+" in smi
        or "-" in smi
        or any(atom.GetAtomicNum() not in _ORGANIC_ATOMIC_NUMS for atom in mol.GetAtoms())
    )
    if needs_std:
        rdBase, rdMolStandardize, uncharger = _get_rdkit_standardize_deps()
        with rdBase.BlockLogs():
            work_mol = rdMolStandardize.FragmentParent(mol)
            work_mol = uncharger.uncharge(work_mol)
            for atom in work_mol.GetAtoms():
                atom.SetIsotope(0)
                atom.SetAtomMapNum(0)
            Chem.SanitizeMol(work_mol)
            Chem.RemoveStereochemistry(work_mol)
            core = MurckoScaffold.GetScaffoldForMol(work_mol)
            core = MurckoScaffold.GetScaffoldForMol(MurckoScaffold.MakeScaffoldGeneric(core))
            return str(Chem.MolToSmiles(core)).strip()

    for atom in mol.GetAtoms():
        if atom.GetIsotope():
            atom.SetIsotope(0)
        if atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(mol)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    core = MurckoScaffold.GetScaffoldForMol(MurckoScaffold.MakeScaffoldGeneric(core))
    return str(Chem.MolToSmiles(core)).strip()


def _compute_applicability_features(
    unique_smiles: Sequence[str],
    *,
    need_mw: bool,
    need_scaffold: bool,
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Compute molecular weight and/or generic Murcko scaffold in one RDKit parse per unique SMILES."""
    mw_by_smiles: dict[str, float | None] = {}
    scaf_by_smiles: dict[str, str] = {}
    if not unique_smiles or (not need_mw and not need_scaffold):
        return mw_by_smiles, scaf_by_smiles

    try:
        Chem, Descriptors, MurckoScaffold = _get_rdkit_applicability_deps()
    except Exception:
        if need_scaffold:
            try:
                raw_groups = list(_default_scaffold_groups(unique_smiles, "generic"))
                for pos, smi in enumerate(unique_smiles):
                    if pos < len(raw_groups) and raw_groups[pos] is not None:
                        scaf_by_smiles[smi] = str(raw_groups[pos]).strip()
            except Exception:
                pass
        return mw_by_smiles, scaf_by_smiles

    scaffold_fallback_smiles: list[str] = []
    for smi in unique_smiles:
        try:
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None
        if mol is None:
            if need_mw:
                mw_by_smiles[smi] = None
            if need_scaffold:
                scaf_by_smiles[smi] = ""
            continue

        if need_mw:
            try:
                mw_by_smiles[smi] = _parse_finite_float(float(Descriptors.MolWt(mol)))
            except Exception:
                mw_by_smiles[smi] = None

        if need_scaffold:
            try:
                scaf_by_smiles[smi] = _generic_scaffold_from_mol(smi, mol, Chem, MurckoScaffold)
            except Exception:
                scaffold_fallback_smiles.append(smi)

    if scaffold_fallback_smiles:
        try:
            raw_groups = list(_default_scaffold_groups(scaffold_fallback_smiles, "generic"))
            for pos, smi in enumerate(scaffold_fallback_smiles):
                if pos < len(raw_groups) and raw_groups[pos] is not None:
                    scaf_by_smiles[smi] = str(raw_groups[pos]).strip()
        except Exception:
            pass

    return mw_by_smiles, scaf_by_smiles


def evaluate_predict_applicability(
    smiles: Sequence[str],
    model_meta: dict[str, Any] | None = None,
    *,
    mw_fn: Callable[[str], float | None] | None = None,
    scaffold_fn: Callable[[Sequence[str], str], Sequence[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate per-molecule applicability against a model's ``.meta.json`` domain metadata.

    Returns one dict per input SMILES with keys:
    - ``applicability``: ``"in_domain"``, ``"novel_scaffold"``, ``"mw_out_of_range"``, or ``"unknown"``
    - ``novel_scaffold``: ``bool``
    """
    n = len(smiles)
    if n == 0:
        return []

    meta = model_meta if isinstance(model_meta, dict) else {}
    raw_train_scaffolds = meta.get("training_scaffolds")
    train_scaffold_set = (
        {str(s) for s in raw_train_scaffolds if s is not None and str(s) != ""}
        if isinstance(raw_train_scaffolds, (list, tuple, set))
        else set()
    )
    mw_min = _parse_finite_float(meta.get("mw_min"))
    mw_max = _parse_finite_float(meta.get("mw_max"))

    if not train_scaffold_set and mw_min is None and mw_max is None:
        return [{"applicability": "unknown", "novel_scaffold": False} for _ in range(n)]

    cleaned = [(s or "").strip() if isinstance(s, str) else "" for s in smiles]
    unique_smiles = list(dict.fromkeys(smi for smi in cleaned if smi))

    need_mw = mw_min is not None or mw_max is not None
    need_scaffold = bool(train_scaffold_set)

    use_single_pass = (
        mw_fn is None
        and scaffold_fn is None
        and _default_mol_wt is _DEFAULT_MOL_WT_ORIG
        and _default_scaffold_groups is _DEFAULT_SCAFFOLD_GROUPS_ORIG
    )

    mw_by_smiles: dict[str, float | None] = {}
    scaf_by_smiles: dict[str, str] = {}

    if use_single_pass:
        mw_by_smiles, scaf_by_smiles = _compute_applicability_features(
            unique_smiles,
            need_mw=need_mw,
            need_scaffold=need_scaffold,
        )
    else:
        if need_mw:
            mw_calc = mw_fn or _default_mol_wt
            for smi in unique_smiles:
                try:
                    mw_by_smiles[smi] = _parse_finite_float(mw_calc(smi))
                except Exception:
                    mw_by_smiles[smi] = None

        if need_scaffold and unique_smiles:
            scaf_runner = scaffold_fn or _default_scaffold_groups
            try:
                raw_groups = list(scaf_runner(unique_smiles, "generic"))
                for pos, smi in enumerate(unique_smiles):
                    if pos < len(raw_groups) and raw_groups[pos] is not None:
                        scaf_by_smiles[smi] = str(raw_groups[pos]).strip()
            except Exception:
                pass

    results: list[dict[str, Any]] = []
    for idx in range(n):
        smi = cleaned[idx]
        scaf = scaf_by_smiles.get(smi, "") if smi else ""
        mw = mw_by_smiles.get(smi) if smi else None

        checked_scaffold = bool(train_scaffold_set and scaf)
        is_novel_scaffold = bool(checked_scaffold and scaf not in train_scaffold_set)

        checked_mw = bool(need_mw and mw is not None)
        is_mw_out = bool(
            checked_mw
            and (
                (mw_min is not None and mw < mw_min)  # type: ignore[operator]
                or (mw_max is not None and mw > mw_max)  # type: ignore[operator]
            )
        )

        if is_novel_scaffold:
            status = "novel_scaffold"
        elif is_mw_out:
            status = "mw_out_of_range"
        elif checked_scaffold or checked_mw:
            status = "in_domain"
        else:
            status = "unknown"

        results.append(
            {
                "applicability": status,
                "novel_scaffold": is_novel_scaffold,
            }
        )
    return results


def recommend_scaffold_params(
    generic_scaffolds: int,
    murcko_scaffolds: int,
    *,
    scaffold_type: str = "generic",
    split_mode: str = "kfold",
) -> dict[str, Any]:
    """Recommend safe ``GroupKFold`` fold counts or ``GroupShuffleSplit`` test ratios."""
    gen_n = max(0, int(generic_scaffolds or 0))
    mur_n = max(0, int(murcko_scaffolds or 0))
    scaf_type = "murcko" if scaffold_type == "murcko" else "generic"
    mode = "shuffle" if split_mode in ("shuffle", "train_test") else "kfold"
    unique_n = mur_n if scaf_type == "murcko" else gen_n

    feasible = unique_n >= 2
    if not feasible:
        return {
            "scaffold_type": scaf_type,
            "split_mode": mode,
            "unique_scaffolds": unique_n,
            "generic_scaffolds": gen_n,
            "murcko_scaffolds": mur_n,
            "feasible": False,
            "recommended_n_splits": 0,
            "max_n_splits": 0,
            "recommended_test_size": None,
            "max_test_size": None,
            "warning": "insufficient_scaffolds",
        }

    max_n_splits = min(20, unique_n)
    recommended_n_splits = min(5, unique_n)

    # GroupShuffleSplit requires at least 1 test group and 1 train group:
    # ceil(test_size * unique_n) <= unique_n - 1
    max_test_ratio = min(0.8, (unique_n - 1) / unique_n)
    # Snap down to 0.05 step to match the UI control.
    max_test_size = max(0.1, math.floor(max_test_ratio * 20.0) / 20.0)
    if unique_n >= 5:
        rec_test_size = 0.2
    elif unique_n == 4:
        rec_test_size = 0.25
    elif unique_n == 3:
        rec_test_size = 0.35
    else:
        rec_test_size = 0.5
    rec_test_size = round(min(rec_test_size, max_test_size), 2)

    return {
        "scaffold_type": scaf_type,
        "split_mode": mode,
        "unique_scaffolds": unique_n,
        "generic_scaffolds": gen_n,
        "murcko_scaffolds": mur_n,
        "feasible": True,
        "recommended_n_splits": int(recommended_n_splits),
        "max_n_splits": int(max_n_splits),
        "recommended_test_size": rec_test_size,
        "max_test_size": round(max_test_size, 2),
        "warning": None,
    }


def recommend_search_params(n_molecules: int) -> dict[str, Any]:
    """Recommend library-size-aware ``top_k`` and ``min_score`` defaults for similarity search."""
    n = max(0, int(n_molecules or 0))
    if n <= 0:
        return {"top_k": 12, "min_score": -0.05}

    if n <= 20:
        top_k = max(1, min(10, n))
        min_score = -0.05
    elif n < 50:
        top_k = 12
        min_score = -0.05
    elif n < 500:
        top_k = 12
        min_score = 0.5
    elif n < 2000:
        top_k = 20
        min_score = 0.65
    else:
        top_k = 30
        min_score = 0.75

    return {
        "top_k": int(min(200, max(1, top_k))),
        "min_score": float(min_score),
    }


def recommend_egmof_sampler_steps(sampler: str) -> dict[str, Any]:
    """Recommend diffusion denoising steps matched to the selected EGMOF sampler."""
    norm = str(sampler or "ddim").strip().lower()
    if norm == "ddpm":
        return {
            "sampler": "ddpm",
            "recommended_steps": 1000,
            "reason": "ddpm_standard_schedule",
        }
    return {
        "sampler": "ddim",
        "recommended_steps": 50,
        "reason": "ddim_fast_schedule",
    }


def recommend_egmof_capping_mode(
    linkers: Sequence[dict[str, Any]],
    current_mode: str = "auto",
) -> dict[str, Any]:
    """Inspect extracted EGMOF linkers for low/unknown capping confidence and suggest a mode."""
    mode = str(current_mode or "auto").strip().lower()
    total = len(linkers)
    low_count = 0
    unknown_count = 0
    for item in linkers:
        if not isinstance(item, dict):
            continue
        conf = str(item.get("cap_confidence") or "").strip().lower()
        if conf == "low":
            low_count += 1
        elif conf == "unknown":
            unknown_count += 1

    flagged = low_count + unknown_count
    if flagged == 0:
        return {
            "needs_review": False,
            "total_linkers": total,
            "low_confidence_count": 0,
            "unknown_confidence_count": 0,
            "current_mode": mode,
            "recommended_mode": None,
        }

    # Carboxylate (-COOH) caps are inaccurate for non-carboxylate / N-donor / unknown nodes;
    # neutral hydrogen (-H) capping avoids introducing spurious carboxylate groups.
    if mode in ("auto", "cooh"):
        recommended_mode = "h"
    elif mode == "h":
        recommended_mode = "ch3"
    else:
        recommended_mode = "h"

    return {
        "needs_review": True,
        "total_linkers": total,
        "low_confidence_count": low_count,
        "unknown_confidence_count": unknown_count,
        "current_mode": mode,
        "recommended_mode": recommended_mode,
    }
