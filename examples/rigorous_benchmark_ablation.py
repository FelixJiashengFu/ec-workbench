"""Publication-grade ZAO training with unseen-scaffold holdout evaluation and ZAO ablation.

Exposes full ZAOEstimator options not yet surfaced in the v1 GUI:
  - Custom Optuna scoring metric (e.g. ``roc_auc`` / ``average_precision`` for imbalanced bioassays)
  - Feature caching (``--cache-dir``), search timeout (``--timeout``), and ``--random-state``
  - Strict unseen-scaffold (or custom group) holdout test evaluation + binary ``predict_proba``
  - Optional side-by-side ablation comparing ``ZAO + Classical`` vs ``Classical Only`` (``zao=False``)
  - Optional paired holdout audit with reusable prediction tables and a split record
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from zao import ZAOClassifier, ZAORegressor, ZAOTransformer, scaffold_groups
from zao.predictors.estimator import default_features

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.csv_safety import sanitize_csv_row
from app.holdout import build_predict_outputs
from app.validation import MAX_ROWS, validate_holdout
from app.validation_pairs import structure_keys


def load_csv(csv_path: Path, smiles_col: str, target_col: str, group_col: str | None, task: str, *, strict=False):
    smiles: list[str] = []
    y: list = []
    groups: list[str] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=strict)
        if strict:
            cols = reader.fieldnames or []
            required = [smiles_col, target_col] + ([group_col] if group_col else [])
            if len(set(cols)) != len(cols) or not set(required).issubset(cols):
                raise ValueError(f"Expected unique CSV headers including {required}.")
        for row in reader:
            smi = (row.get(smiles_col) or "").strip()
            raw_y = (row.get(target_col) or "").strip()
            if strict:
                if None in row or None in row.values() or not smi or not raw_y:
                    raise ValueError(f"Line {reader.line_num}: missing SMILES/target or incorrect CSV width.")
                if group_col and not row[group_col].strip():
                    raise ValueError(f"Line {reader.line_num}: missing group in {group_col}.")
                try:
                    numeric = float(raw_y)
                except ValueError:
                    if task == "regression":
                        raise ValueError(f"Line {reader.line_num}: expected a numeric target.") from None
                else:
                    if not math.isfinite(numeric):
                        raise ValueError(f"Line {reader.line_num}: nonfinite target.")
            if not smi or raw_y == "":
                continue
            if task == "regression":
                try:
                    val_y = float(raw_y)
                except ValueError:
                    continue
                if not math.isfinite(val_y):
                    continue
            else:
                val_y = raw_y
            smiles.append(smi)
            y.append(val_y)
            if group_col:
                groups.append((row.get(group_col) or "").strip() or "default")
    return smiles, y, (groups if group_col else None)


def split_holdout(
    smiles: list[str],
    y: list,
    groups: np.ndarray,
    task: str,
    test_size: float,
    random_state: int,
    *,
    protocol: dict | None = None,
):
    """Split train and unseen-group holdout; stratify classification folds when possible."""
    splitter = None
    if task == "classification":
        n_splits = max(2, int(round(1.0 / test_size)))
        n_unique = len(set(groups))
        if n_unique >= n_splits:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if splitter is None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    if protocol is not None:
        protocol.update(splitter=type(splitter).__name__, n_splits=splitter.n_splits, fold=0)
    return next(splitter.split(smiles, y, groups))


AUDIT_FILES = ("A.csv", "B.csv", "training.csv", "report.json")


def check_audit(args, smiles, train_idx, test_idx):
    """Reject unusable paired tables before requesting weights or fitting either model."""
    if not 0 <= args.random_state < 2**31:
        raise ValueError("--random-state must be between 0 and 2147483647 for the audit.")
    if max(len(train_idx), len(test_idx)) > MAX_ROWS:
        raise ValueError(f"Audit supports up to {MAX_ROWS} rows in each partition.")
    if args.audit_dir.exists() and not args.audit_dir.is_dir():
        raise ValueError("--audit-dir must name a directory.")
    reserved = {args.csv, args.save_preds, args.save_model}
    for filename in AUDIT_FILES:
        path = args.audit_dir / filename
        if path.exists() or any(name and Path(name).resolve() == path.resolve() for name in reserved):
            raise ValueError(f"Audit file already exists or conflicts with another option: {path}")
    identities = []
    for i, smi in enumerate(smiles, 1):
        try:
            identities.append(structure_keys(smi)[0])
        except ValueError as exc:
            raise ValueError(f"Input data row {i}: {exc}") from exc
    if len({identities[i] for i in test_idx}) != len(test_idx):
        raise ValueError("Duplicate holdout structure. A paired audit requires unique holdout molecules.")


def audit_model(blocks, *, offered_zao):
    """Search may discard the ZAO block from both ensemble members."""
    return {
        "candidate_features": "ZAO + classical" if offered_zao else "classical only",
        "used_zao": any("zao" in names for names in blocks.values()),
        "selected_blocks": blocks,
    }


def write_audit(args, split, train_idx, test_idx, train_smiles, test_smiles, test_y, predictions, models):
    """Use the original predictions. Publish the report last, after validating the staged files."""
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.audit_dir) as tmp:
        stage = Path(tmp)
        names = [f"row_{i + 1}" for i in test_idx]
        for filename, values in zip(("A.csv", "B.csv"), predictions, strict=True):
            # Keep Workbench's full-precision, spreadsheet-safe row format, then append
            # the split group even for missing predictions so exclusion stays auditable.
            plain = stage / "predictions.csv"
            build_predict_outputs(
                names, test_smiles, list(values), plain,
                targets=test_y, task_type=args.task, target_col=args.target_col,
            )
            with plain.open(newline="", encoding="utf-8") as src, (stage / filename).open(
                "w", newline="", encoding="utf-8"
            ) as dst:
                reader, writer = csv.reader(src), csv.writer(dst)
                writer.writerow([*next(reader), "group"])
                for row, code in zip(reader, split["test_group_ids"], strict=True):
                    writer.writerow([*row, code])
        with (stage / "training.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "smiles"])
            for i, smi in zip(train_idx, train_smiles, strict=True):
                writer.writerow(sanitize_csv_row([f"row_{i + 1}", smi]))

        # Preserve CRLF so the report's digests match the CSVs on disk.
        a, b, train = [(stage / name).read_bytes().decode("utf-8") for name in AUDIT_FILES[:3]]
        report = validate_holdout(
            a, reference_csv=b, training_csv=train, target=args.target_col, task_type=args.task,
            grouping="provided", seed=args.random_state, resamples=1000,
        )
        versions = {}
        for dist in ("zao", "numpy", "scikit-learn", "torch", "optuna", "lightgbm"):
            try:
                versions[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                versions[dist] = None
        report["benchmark"] = {
            "source": Path(args.csv).name,
            "split": split,
            "models": models,
            "versions": versions,
            "settings": {k: getattr(args, k) for k in (
                "smiles_col", "target_col", "group_col", "test_size", "cv", "random_state", "n_trials",
                "timeout", "scoring", "mordred", "n_jobs", "batch_size", "chunk_size",
            )},
        }
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for filename in AUDIT_FILES:
            (stage / filename).rename(args.audit_dir / filename)


def extract_cv_scores(est) -> dict[str, float]:
    """Extract inner CV best_score_ for each tuned ensemble learner."""
    return {
        name: round(float(learner.best_score_), 4)
        for name, learner in zip(
            [n for n, _ in est.model_.estimators],
            est.model_.estimators_,
            strict=True,
        )
    }


def evaluate_holdout(task: str, est, test_smiles: list[str], test_y: list):
    pred = est.predict(test_smiles)
    valid_idx = [
        i for i, p in enumerate(pred) if p is not None and not (isinstance(p, float) and math.isnan(p))
    ]
    if not valid_idx:
        raise RuntimeError("No valid predictions on holdout set.")

    yt = [test_y[i] for i in valid_idx]
    yp = [pred[i] for i in valid_idx]

    if task == "regression":
        yt_arr = np.asarray(yt, dtype=float)
        yp_arr = np.asarray(yp, dtype=float)
        varies = len(set(yt)) > 1
        rho = round(float(spearmanr(yt_arr, yp_arr).statistic), 4) if varies and len(set(yp)) > 1 else None
        return {
            "n_test": len(valid_idx),
            "r2": round(float(r2_score(yt_arr, yp_arr)), 4) if varies else None,
            "rmse": round(float(root_mean_squared_error(yt_arr, yp_arr)), 4),
            "mae": round(float(mean_absolute_error(yt_arr, yp_arr)), 4),
            "spearman_r": rho,
        }, pred, None

    metrics = {
        "n_test": len(valid_idx),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
    }
    probs = None
    if hasattr(est, "predict_proba"):
        try:
            proba = est.predict_proba(test_smiles)
            if proba.shape[1] == 2:
                classes = list(est.classes_)
                pos_idx = 1
                yt_bin = np.asarray([1 if v == classes[pos_idx] else 0 for v in yt], dtype=int)
                p_pos = np.asarray([proba[i, pos_idx] for i in valid_idx], dtype=float)
                if len(set(yt_bin)) == 2:
                    metrics["roc_auc"] = round(float(roc_auc_score(yt_bin, p_pos)), 4)
                    metrics["pr_auc"] = round(float(average_precision_score(yt_bin, p_pos)), 4)
                probs = proba[:, pos_idx]
        except Exception:
            probs = None
    return metrics, pred, probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous ZAO benchmark on unseen scaffolds with optional ablation.")
    parser.add_argument("--csv", required=True, help="Input CSV dataset.")
    parser.add_argument("--smiles-col", default="smiles", help="SMILES column name.")
    parser.add_argument("--target-col", required=True, help="Target label/value column name.")
    parser.add_argument("--group-col", default=None, help="Optional group column (e.g. assay/time); defaults to generic scaffold.")
    parser.add_argument("--task", choices=("regression", "classification"), default="regression")
    parser.add_argument("--scoring", default=None, help="Optuna scoring metric (e.g. roc_auc, average_precision, neg_root_mean_squared_error).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout fraction by group (default: 0.2).")
    parser.add_argument("--cv", type=int, default=5, help="Inner scaffold CV folds (default: 5).")
    parser.add_argument("--n-trials", type=int, default=50, help="Optuna trials per learner (default: 50; 100 for full search).")
    parser.add_argument("--timeout", type=float, default=None, help="Optional seconds limit per learner.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--cache-dir", default=".zao_feature_cache", help="Disk cache dir for computed features.")
    parser.add_argument("--mordred", action="store_true", help="Include 1,613 Mordred 2D descriptors (slower, higher RAM).")
    parser.add_argument("--ablation", action="store_true", help="Also train classical-only baseline (zao=False) for comparison.")
    parser.add_argument(
        "--audit-dir", type=Path, metavar="DIRECTORY",
        help="With --ablation, write A.csv, B.csv, training.csv and report.json. Bootstrap whole outer split groups.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="ZAO forward-pass batch size.")
    parser.add_argument("--chunk-size", type=int, default=200, help="ZAO conformer chunk size.")
    parser.add_argument("--n-jobs", type=int, default=4, help="CPU worker processes (4 safe for 16GB RAM).")
    parser.add_argument("--save-model", default=None, help="Optional path to save fitted .joblib model.")
    parser.add_argument("--save-preds", default=None, help="Optional path to save holdout predictions .csv.")
    args = parser.parse_args()

    if args.audit_dir and not args.ablation:
        parser.error("--audit-dir requires --ablation.")
    protocol = {} if args.audit_dir else None
    try:
        smiles, y, custom_groups = load_csv(
            Path(args.csv), args.smiles_col, args.target_col, args.group_col, args.task, strict=bool(args.audit_dir),
        )
        groups = np.asarray(custom_groups) if custom_groups is not None else scaffold_groups(smiles, scaffold="generic")
        train_idx, test_idx = split_holdout(
            smiles, y, groups, args.task, args.test_size, args.random_state, protocol=protocol,
        )
        if args.audit_dir:
            check_audit(args, smiles, train_idx, test_idx)
            # Raw custom IDs may contain sensitive study names or spreadsheet formulas.
            # Encode the actual split groups, including ZAO's empty acyclic scaffold.
            codes = {g: f"G{i:04d}" for i, g in enumerate(sorted(set(groups[test_idx])), 1)}
            protocol.update(
                source_sha256=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
                grouping="custom" if args.group_col else "ZAO generic scaffold",
                row_numbering="1-based input data rows, excluding header and empty lines",
                train_rows=[int(i) + 1 for i in train_idx],
                test_rows=[int(i) + 1 for i in test_idx],
                train_groups=len(set(groups[train_idx])),
                test_groups=len(codes),
                test_group_ids=[codes[groups[i]] for i in test_idx],
            )
    except (OSError, ValueError, csv.Error) as exc:
        if args.audit_dir:
            parser.error(str(exc))
        raise

    train_smiles = [smiles[i] for i in train_idx]
    train_y = [y[i] for i in train_idx]
    train_groups = groups[train_idx]
    test_smiles = [smiles[i] for i in test_idx]
    test_y = [y[i] for i in test_idx]

    print(f"Dataset: {len(smiles)} total | train={len(train_smiles)} | unseen-group holdout={len(test_smiles)}")

    cls = ZAOClassifier if args.task == "classification" else ZAORegressor
    zao_tf = ZAOTransformer(
        device="auto",
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        n_jobs=args.n_jobs,
    )

    t0 = time.perf_counter()
    est = cls(
        features=default_features(zao=zao_tf, mordred=args.mordred, n_jobs=args.n_jobs),
        n_trials=args.n_trials,
        timeout=args.timeout,
        cv=args.cv,
        scoring=args.scoring,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        cache_dir=args.cache_dir,
    )
    est.fit(train_smiles, train_y, groups=train_groups)
    zao_cv_scores = extract_cv_scores(est)
    zao_metrics, pred, probs = evaluate_holdout(args.task, est, test_smiles, test_y)
    print(f"\n[ZAO + Classical candidates] ({time.perf_counter() - t0:.1f}s)")
    print("  Inner CV scores:", zao_cv_scores)
    print("  Selected blocks:", est.blocks_)
    print("  Holdout metrics:", zao_metrics)

    if args.save_model:
        out_m = Path(args.save_model)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(est, out_m)
        print(f"  Saved model to: {out_m}")

    if args.save_preds:
        out_p = Path(args.save_preds)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            header = ["smiles", "actual", "predicted"] + (["prob_pos"] if probs is not None else [])
            writer.writerow(header)
            for i, (smi, act, pr) in enumerate(zip(test_smiles, test_y, pred, strict=True)):
                row = [smi, act, pr]
                if probs is not None:
                    row.append(round(float(probs[i]), 6))
                writer.writerow(sanitize_csv_row(row))
        print(f"  Saved holdout predictions to: {out_p}")

    if args.ablation:
        t1 = time.perf_counter()
        base = cls(
            features=default_features(zao=False, mordred=args.mordred, n_jobs=args.n_jobs),
            n_trials=args.n_trials,
            timeout=args.timeout,
            cv=args.cv,
            scoring=args.scoring,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            cache_dir=args.cache_dir,
        )
        base.fit(train_smiles, train_y, groups=train_groups)
        base_cv_scores = extract_cv_scores(base)
        base_metrics, base_pred, _ = evaluate_holdout(args.task, base, test_smiles, test_y)
        print(f"\n[Classical Baseline (zao=False)] ({time.perf_counter() - t1:.1f}s)")
        print("  Inner CV scores:", base_cv_scores)
        print("  Selected blocks:", base.blocks_)
        print("  Holdout metrics:", base_metrics)
        if args.audit_dir:
            models = {
                "A": audit_model(est.blocks_, offered_zao=True),
                "B": audit_model(base.blocks_, offered_zao=False),
            }
            try:
                write_audit(
                    args, protocol, train_idx, test_idx, train_smiles, test_smiles, test_y, (pred, base_pred), models,
                )
            except (OSError, ValueError, csv.Error) as exc:
                parser.error(f"Could not create paired audit: {exc}")
            print(f"  Model A selected ZAO: {models['A']['used_zao']}")
            print(f"  Paired audit (A − B, outer split groups: {protocol['grouping']}): {args.audit_dir / 'report.json'}")


if __name__ == "__main__":
    main()
