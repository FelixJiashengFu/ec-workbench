"""Shared holdout evaluation and CSV export helper for Windows and WSL2 predict engines."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

try:
    from .advisor import evaluate_predict_applicability, has_applicability_domain_meta
    from .csv_safety import sanitize_csv_row
except ImportError:
    from advisor import evaluate_predict_applicability, has_applicability_domain_meta
    from csv_safety import sanitize_csv_row


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isnan(value) or math.isinf(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            scalar = value.item()
            if isinstance(scalar, float):
                return math.isnan(scalar) or math.isinf(scalar)
        except Exception:
            pass
    if isinstance(value, str):
        stripped = value.strip()
        return stripped == "" or stripped.lower() == "nan"
    return False


def _to_finite_float(value: Any) -> float | None:
    if _is_missing(value) or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _normalize_class_label(value: Any) -> str:
    if _is_missing(value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return _normalize_class_label(value.item())
        except Exception:
            pass
    text = str(value).strip()
    try:
        num = float(text)
        if math.isfinite(num) and num.is_integer() and "." in text:
            return str(int(num))
    except ValueError:
        pass
    return text


def _resolve_task_type(
    preds: list[Any],
    targets: list[Any],
    task_type: str | None,
) -> str:
    if task_type in ("regression", "classification"):
        return task_type
    saw_pair = False
    for p, t in zip(preds, targets, strict=True):
        if _is_missing(p) or _is_missing(t):
            continue
        saw_pair = True
        if _to_finite_float(p) is None or _to_finite_float(t) is None:
            return "classification"
    return "regression" if saw_pair else "regression"


def _compute_regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float | None]:
    if not y_true:
        return {}
    try:
        import sklearn.metrics as _sm

        if not getattr(_sm, "__file__", None):
            raise ImportError("stub sklearn.metrics")
        rmse = float(_sm.root_mean_squared_error(y_true, y_pred))
        mae = float(_sm.mean_absolute_error(y_true, y_pred))
        r2: float | None = None
        if len(y_true) >= 2 and min(y_true) != max(y_true):
            raw_r2 = float(_sm.r2_score(y_true, y_pred))
            if math.isfinite(raw_r2):
                r2 = round(raw_r2, 4)
        return {
            "r2": r2,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
        }
    except ImportError:
        n = len(y_true)
        diffs = [p - a for a, p in zip(y_true, y_pred, strict=True)]
        mse = sum(d * d for d in diffs) / n
        mae = sum(abs(d) for d in diffs) / n
        r2_val: float | None = None
        if n >= 2 and min(y_true) != max(y_true):
            mean_y = sum(y_true) / n
            ss_tot = sum((a - mean_y) ** 2 for a in y_true)
            ss_res = sum(d * d for d in diffs)
            if ss_tot > 0.0:
                r2_val = round(1.0 - ss_res / ss_tot, 4)
        return {
            "r2": r2_val,
            "rmse": round(math.sqrt(mse), 4),
            "mae": round(mae, 4),
        }


def _sort_class_labels(labels: set[str]) -> list[str]:
    if not labels:
        return []
    parsed: list[tuple[float, str]] = []
    for lbl in labels:
        num = _to_finite_float(lbl)
        if num is None:
            return sorted(labels)
        parsed.append((num, lbl))
    parsed.sort(key=lambda item: (item[0], item[1]))
    return [lbl for _, lbl in parsed]


def compute_classification_summary(
    y_true: list[Any],
    y_pred: list[Any],
) -> dict[str, Any] | None:
    """Compute ordered labels, confusion matrix counts, and per-class P/R/F1/support."""
    pairs: list[tuple[str, str]] = []
    for a, b in zip(y_true, y_pred, strict=True):
        t_lbl = _normalize_class_label(a)
        p_lbl = _normalize_class_label(b)
        if t_lbl and p_lbl:
            pairs.append((t_lbl, p_lbl))
    if not pairs:
        return None

    labels = _sort_class_labels({a for a, _ in pairs} | {b for _, b in pairs})
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    matrix: list[list[int]] = [[0] * k for _ in range(k)]
    for t_lbl, p_lbl in pairs:
        matrix[idx_map[t_lbl]][idx_map[p_lbl]] += 1

    per_class: list[dict[str, Any]] = []
    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        pred_total = sum(matrix[r][i] for r in range(k))
        precision = (tp / pred_total) if pred_total > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class.append(
            {
                "label": lbl,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": int(support),
            }
        )

    return {
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "total": len(pairs),
    }


def _compute_classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    if not y_true:
        return {}
    try:
        import sklearn.metrics as _sm

        if not getattr(_sm, "__file__", None):
            raise ImportError("stub sklearn.metrics")
        return {
            "accuracy": round(float(_sm.accuracy_score(y_true, y_pred)), 4),
            "f1_weighted": round(float(_sm.f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        }
    except ImportError:
        n = len(y_true)
        acc = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
        labels = sorted(set(y_true) | set(y_pred))
        weighted_f1 = 0.0
        for lbl in labels:
            support = sum(1 for a in y_true if a == lbl)
            if support == 0:
                continue
            tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == lbl and b == lbl)
            fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a != lbl and b == lbl)
            fn = support - tp
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            weighted_f1 += f1 * (support / n)
        return {
            "accuracy": round(acc, 4),
            "f1_weighted": round(weighted_f1, 4),
        }


def _csv_float(value: float) -> str:
    """Keep holdout measurements round-trippable, including sub-micromolar values."""
    return repr(value).removesuffix(".0")


def _format_prediction(p: Any) -> tuple[Any, str]:
    if _is_missing(p):
        return None, ""
    if not isinstance(p, (str, bytes, bool)):
        try:
            if hasattr(p, "item"):
                p = p.item()
        except Exception:
            pass
    if isinstance(p, float):
        return round(p, 5), f"{p:.6g}"
    if isinstance(p, int) and not isinstance(p, bool):
        return p, str(p)
    return str(p), str(p)


def build_predict_outputs(
    names: list[str],
    smiles: list[str],
    preds: list[Any],
    output_csv: Path,
    *,
    targets: list[Any] | None = None,
    target_col: str | None = None,
    task_type: str | None = None,
    model_meta: dict[str, Any] | None = None,
    applicability: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write prediction CSV and return structured rows plus optional holdout metrics.

    When ``targets`` is ``None``, the CSV schema and row structure match the
    unlabeled prediction format exactly (with an optional ``applicability``
    column when ``model_meta`` carries domain metadata or ``applicability`` is
    provided). When ``targets`` is provided, ``actual`` and ``residual``
    columns are written and holdout metrics are computed.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    app_rows: list[dict[str, Any]] | None = None
    if applicability is not None:
        app_rows = list(applicability)
    elif has_applicability_domain_meta(model_meta):
        app_rows = evaluate_predict_applicability(smiles, model_meta)

    include_applicability = app_rows is not None

    if targets is None:
        header = ["name", "smiles", "prediction"]
        if include_applicability:
            header.append("applicability")
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i, (nm, smi, p) in enumerate(zip(names, smiles, preds, strict=True)):
                val, str_val = _format_prediction(p)
                csv_row = [nm, smi, str_val]
                row_dict: dict[str, Any] = {"index": i, "name": nm, "smiles": smi, "prediction": val}
                if include_applicability and app_rows is not None:
                    app_item = app_rows[i] if i < len(app_rows) else {}
                    app_status = str(app_item.get("applicability") or "unknown")
                    app_novel = bool(app_item.get("novel_scaffold", app_status == "novel_scaffold"))
                    csv_row.append(app_status)
                    row_dict["applicability"] = app_status
                    row_dict["novel_scaffold"] = app_novel
                writer.writerow(sanitize_csv_row(csv_row))
                rows.append(row_dict)
        return {"rows": rows}

    resolved_task = _resolve_task_type(preds, targets, task_type)
    y_true_reg: list[float] = []
    y_pred_reg: list[float] = []
    y_true_clf: list[str] = []
    y_pred_clf: list[str] = []

    header = ["name", "smiles", "prediction", "actual", "residual"]
    if include_applicability:
        header.append("applicability")

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, (nm, smi, p, raw_t) in enumerate(zip(names, smiles, preds, targets, strict=True)):
            val, str_val = _format_prediction(p)
            actual_val: Any = None
            actual_str = ""
            resid_val: Any = None
            resid_str = ""

            if resolved_task == "regression":
                t_num = _to_finite_float(raw_t)
                p_num = _to_finite_float(p)
                if p_num is not None:
                    val = p_num
                    str_val = _csv_float(p_num)
                if t_num is not None:
                    actual_val = t_num
                    actual_str = _csv_float(t_num)
                elif not _is_missing(raw_t):
                    actual_val = str(raw_t).strip()
                    actual_str = actual_val
                if t_num is not None and p_num is not None:
                    resid = p_num - t_num
                    resid_val = resid
                    resid_str = _csv_float(resid)
                    y_true_reg.append(t_num)
                    y_pred_reg.append(p_num)
            else:
                t_lbl = _normalize_class_label(raw_t)
                p_lbl = _normalize_class_label(p)
                str_val = p_lbl
                if p_lbl and isinstance(val, float):
                    val = float(p)
                if t_lbl:
                    actual_val = t_lbl
                    actual_str = t_lbl
                if t_lbl and p_lbl:
                    err = 0 if p_lbl == t_lbl else 1
                    resid_val = err
                    resid_str = str(err)
                    y_true_clf.append(t_lbl)
                    y_pred_clf.append(p_lbl)

            csv_row = [nm, smi, str_val, actual_str, resid_str]
            row_dict = {
                "index": i,
                "name": nm,
                "smiles": smi,
                "prediction": val,
                "actual": actual_val,
                "residual": resid_val,
            }
            if include_applicability and app_rows is not None:
                app_item = app_rows[i] if i < len(app_rows) else {}
                app_status = str(app_item.get("applicability") or "unknown")
                app_novel = bool(app_item.get("novel_scaffold", app_status == "novel_scaffold"))
                csv_row.append(app_status)
                row_dict["applicability"] = app_status
                row_dict["novel_scaffold"] = app_novel
            writer.writerow(sanitize_csv_row(csv_row))
            rows.append(row_dict)

    classification_summary: dict[str, Any] | None = None
    if resolved_task == "regression":
        metrics: dict[str, Any] = _compute_regression_metrics(y_true_reg, y_pred_reg)
        n_evaluated = len(y_true_reg)
    else:
        metrics = _compute_classification_metrics(y_true_clf, y_pred_clf)
        classification_summary = compute_classification_summary(y_true_clf, y_pred_clf)
        n_evaluated = len(y_true_clf)

    result: dict[str, Any] = {
        "rows": rows,
        "target_col": (target_col or "").strip() or "target",
        "task_type": resolved_task,
        "n_evaluated": n_evaluated,
        "metrics": metrics,
    }
    if classification_summary is not None:
        result["classification_summary"] = classification_summary
    return result


_APPLICABILITY_SEVERITY = {
    "mw_out_of_range": 3,
    "novel_scaffold": 2,
    "unknown": 1,
    "in_domain": 0,
}


def build_multi_predict_outputs(
    names: list[str],
    smiles: list[str],
    model_results: list[dict[str, Any]],
    output_csv: Path,
) -> dict[str, Any]:
    """Merge multi-model screening predictions, optional probabilities, and applicability into one CSV and payload.

    Each item in ``model_results`` is a dict with:
    - ``name``: str
    - ``preds``: list[Any]
    - ``probabilities``: list[float | None] | None (optional, for classification)
    - ``task_type``: str | None
    - ``engine``: str
    - ``model_meta``: dict[str, Any] | None
    - ``applicability``: list[dict[str, Any]] | None (optional precomputed)
    - ``elapsed_sec``: float | None
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    n = len(smiles)

    prepared: list[dict[str, Any]] = []
    header = ["name", "smiles"]
    model_summaries: list[dict[str, Any]] = []

    for item in model_results:
        m_name = str(item["name"])
        preds = list(item.get("preds") or [])
        probs = item.get("probabilities")
        has_probs = bool(probs is not None and any(_to_finite_float(p) is not None for p in probs))

        app_rows: list[dict[str, Any]] | None = None
        if item.get("applicability") is not None:
            app_rows = list(item["applicability"])
        elif has_applicability_domain_meta(item.get("model_meta")):
            app_rows = evaluate_predict_applicability(smiles, item.get("model_meta"))
        has_app = app_rows is not None

        header.append(f"{m_name}_prediction")
        if has_probs:
            header.append(f"{m_name}_probability")
        if has_app:
            header.append(f"{m_name}_applicability")

        app_counts = {"in_domain": 0, "novel_scaffold": 0, "mw_out_of_range": 0, "unknown": 0}
        if app_rows is not None:
            for ar in app_rows:
                st = str(ar.get("applicability") or "unknown")
                if st in app_counts:
                    app_counts[st] += 1
                else:
                    app_counts["unknown"] += 1
        else:
            app_counts["unknown"] = n

        prepared.append(
            {
                "name": m_name,
                "preds": preds,
                "probs": list(probs) if has_probs and probs is not None else None,
                "has_probs": has_probs,
                "app_rows": app_rows,
                "has_app": has_app,
            }
        )
        model_summaries.append(
            {
                "name": m_name,
                "status": "done",
                "task_type": item.get("task_type") or "regression",
                "engine": item.get("engine") or "windows",
                "has_probabilities": has_probs,
                "has_applicability": has_app,
                "elapsed_sec": round(float(item["elapsed_sec"]), 2) if item.get("elapsed_sec") is not None else None,
                "applicability_summary": app_counts,
            }
        )

    rows: list[dict[str, Any]] = []
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            nm = names[i] if i < len(names) else f"Mol_{i + 1}"
            smi = smiles[i]
            csv_row: list[Any] = [nm, smi]
            preds_by_model: dict[str, dict[str, Any]] = {}
            worst_app = "unknown"
            worst_sev = -1
            any_warning = False

            for entry in prepared:
                m_name = entry["name"]
                raw_p = entry["preds"][i] if i < len(entry["preds"]) else None
                val, str_val = _format_prediction(raw_p)
                csv_row.append(str_val)

                prob_val: float | None = None
                if entry["has_probs"] and entry["probs"] is not None:
                    raw_prob = entry["probs"][i] if i < len(entry["probs"]) else None
                    pf = _to_finite_float(raw_prob)
                    if pf is not None:
                        prob_val = round(pf, 4)
                        csv_row.append(f"{prob_val:.4f}")
                    else:
                        csv_row.append("")

                app_status = "unknown"
                app_novel = False
                if entry["has_app"] and entry["app_rows"] is not None:
                    app_item = entry["app_rows"][i] if i < len(entry["app_rows"]) else {}
                    app_status = str(app_item.get("applicability") or "unknown")
                    app_novel = bool(app_item.get("novel_scaffold", app_status == "novel_scaffold"))
                    csv_row.append(app_status)
                    sev = _APPLICABILITY_SEVERITY.get(app_status, 1)
                    if sev > worst_sev:
                        worst_sev = sev
                        worst_app = app_status
                    if app_status in ("novel_scaffold", "mw_out_of_range"):
                        any_warning = True

                cell: dict[str, Any] = {
                    "prediction": val,
                    "applicability": app_status,
                    "novel_scaffold": app_novel,
                }
                if entry["has_probs"]:
                    cell["probability"] = prob_val
                preds_by_model[m_name] = cell

            writer.writerow(sanitize_csv_row(csv_row))
            rows.append(
                {
                    "index": i,
                    "name": nm,
                    "smiles": smi,
                    "predictions": preds_by_model,
                    "any_warning": any_warning,
                    "worst_applicability": worst_app if worst_sev >= 0 else "unknown",
                }
            )

    return {
        "rows": rows,
        "models": model_summaries,
        "headers": header,
    }
