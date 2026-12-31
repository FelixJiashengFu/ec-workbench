"""WSL2 GPU compute worker for ZAO (uses nvMolKit + PyTorch CUDA inside Ubuntu)."""

import argparse
import csv
import json
import math
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from zao import ZAOClassifier, ZAORegressor, ZAOTransformer
from zao.predictors.estimator import default_features

try:
    from .csv_safety import sanitize_csv_row
except ImportError:
    from csv_safety import sanitize_csv_row

try:
    from .holdout import build_predict_outputs, compute_classification_summary
except ImportError:
    from holdout import build_predict_outputs, compute_classification_summary

try:
    from .similarity import load_raw_library_embeddings_from_paths as _load_raw_library_embeddings_from_paths
    from .similarity import pca_2d as _pca_2d, write_embeddings_csv
except ImportError:
    from similarity import load_raw_library_embeddings_from_paths as _load_raw_library_embeddings_from_paths
    from similarity import pca_2d as _pca_2d, write_embeddings_csv

try:
    from .precomputed_zao import PrecomputedZAOTransformer, replace_transformer_instances
except ImportError:
    from precomputed_zao import PrecomputedZAOTransformer, replace_transformer_instances

try:
    from app.model_io import load_verified_model, save_signed_model
except ImportError:
    from model_io import load_verified_model, save_signed_model

try:
    from .training_record import runtime_versions
    from .train_cache import fit_with_optional_groups, predict_with_cached_features
except ImportError:
    from training_record import runtime_versions
    from train_cache import fit_with_optional_groups, predict_with_cached_features


PROGRESS_PREFIX = "@@ZAO_PROGRESS "


def log_line(log_file: Path, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")
        f.flush()


def emit_progress(
    log_file: Path,
    phase: str,
    current: int = 0,
    total: int = 0,
    percent: float | None = None,
) -> None:
    payload: dict[str, object] = {
        "phase": phase,
        "current": int(current),
        "total": int(total),
    }
    if percent is not None:
        payload["percent"] = round(max(0.0, min(100.0, float(percent))), 1)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"{PROGRESS_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
        f.flush()


def compute_pca_2d(valid_emb: np.ndarray) -> tuple[list[list[float]], list[float]]:
    return _pca_2d(valid_emb)


def compute_cosine_matrix(valid_emb: np.ndarray) -> list[list[float]]:
    if valid_emb.shape[0] == 0:
        return []
    norms = np.linalg.norm(valid_emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = valid_emb / norms
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    return sim.tolist()


def run_encode(req: dict, log_file: Path) -> dict:
    smiles: list[str] = req["smiles"]
    names: list[str] = req["names"]
    num_conformers = int(req.get("num_conformers", 10))
    batch_size = int(req.get("batch_size", 16))
    chunk_size = int(req.get("chunk_size", 200))
    n_jobs = int(req.get("n_jobs", 4))
    output_npy = Path(req["output_npy"])
    output_csv = Path(req["output_csv"])

    log_line(
        log_file,
        f"WSL2 nvMolKit GPU 编码开始：共 {len(smiles)} 个分子，"
        f"conformers={num_conformers}, batch_size={batch_size}, chunk_size={chunk_size}",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total = len(smiles)
    emit_progress(log_file, "loading_model", 0, total, 5.0)
    t0 = time.perf_counter()
    transformer = ZAOTransformer(
        device="cuda",
        conformer_backend="gpu",
        num_conformers=num_conformers,
        batch_size=batch_size,
        chunk_size=chunk_size,
        n_jobs=n_jobs,
    )
    step = max(1, chunk_size)
    emit_progress(log_file, "encoding", 0, total, 15.0)
    if total > step:
        chunks = []
        n_chunks = (total + step - 1) // step
        for chunk_idx, start in enumerate(range(0, total, step), start=1):
            end = min(start + step, total)
            chunks.append(transformer.transform(smiles[start:end]))
            emit_progress(log_file, "encoding", end, total, 15.0 + 70.0 * end / total)
            log_line(log_file, f"WSL2 批次 {chunk_idx}/{n_chunks} 完成：已编码 {end}/{total} 个分子")
        X = np.vstack(chunks)
    else:
        X = transformer.transform(smiles)
        emit_progress(log_file, "encoding", total, total, 85.0)
    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    emit_progress(log_file, "saving", total, total, 90.0)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, X)
    write_embeddings_csv(output_csv, names, smiles, X)

    valid_mask = ~np.isnan(X[:, 0])
    valid_indices = [int(i) for i in np.flatnonzero(valid_mask)]
    failed_indices = [int(i) for i in np.flatnonzero(~valid_mask)]

    norms = [None if np.isnan(row[0]) else float(np.linalg.norm(row)) for row in X]
    previews = [
        [] if np.isnan(row[0]) else [round(float(v), 5) for v in row[:4]]
        for row in X
    ]

    valid_emb = X[valid_mask]
    pca_coords_valid, pca_ratio = compute_pca_2d(valid_emb)
    pca_points = []
    for idx_in_valid, orig_idx in enumerate(valid_indices):
        pca_points.append(
            {
                "index": orig_idx,
                "name": names[orig_idx],
                "smiles": smiles[orig_idx],
                "x": pca_coords_valid[idx_in_valid][0],
                "y": pca_coords_valid[idx_in_valid][1],
                "norm": norms[orig_idx],
            }
        )

    sim_limit = min(len(valid_indices), 60)
    cosine_names = [names[i] for i in valid_indices[:sim_limit]]
    cosine_matrix = compute_cosine_matrix(valid_emb[:sim_limit])

    emit_progress(log_file, "done", total, total, 100.0)
    log_line(
        log_file,
        f"编码完成：成功 {len(valid_indices)}/{len(smiles)}，耗时 {elapsed:.2f}s，峰值显存 {peak_vram:.1f} MiB",
    )

    return {
        "ok": True,
        "engine": "wsl2",
        "conformer_backend": "gpu",
        "total_count": len(smiles),
        "valid_count": len(valid_indices),
        "failed_indices": failed_indices,
        "dim": int(X.shape[1]),
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram, 1),
        "output_npy_name": output_npy.name,
        "output_csv_name": output_csv.name,
        "rows": [
            {
                "index": i,
                "name": names[i],
                "smiles": smiles[i],
                "ok": bool(valid_mask[i]),
                "norm": None if norms[i] is None else round(norms[i], 4),
                "preview": previews[i],
            }
            for i in range(len(smiles))
        ],
        "pca": {"points": pca_points, "explained_ratio": [round(r, 4) for r in pca_ratio]},
        "cosine": {"names": cosine_names, "matrix": cosine_matrix},
    }


def run_train(req: dict, log_file: Path) -> dict:
    smiles: list[str] = req["smiles"]
    y_raw = req["y"]
    task_type: str = req["task_type"]
    n_trials = int(req.get("n_trials", 10))
    cv = int(req.get("cv", 5))
    scoring = req.get("scoring") or None
    search_blocks = bool(req.get("search_blocks", True))
    use_zao = bool(req.get("use_zao", True))
    use_mordred = bool(req.get("use_mordred", False))
    num_conformers = int(req.get("num_conformers", 10))
    batch_size = int(req.get("batch_size", 16))
    chunk_size = int(req.get("chunk_size", 200))
    n_jobs = int(req.get("n_jobs", 4))
    model_path = Path(req["model_path"])
    groups = req.get("groups")

    log_line(
        log_file,
        f"WSL2 nvMolKit GPU 训练开始：任务={task_type}, 样本数={len(smiles)}, "
        f"n_trials={n_trials}, cv={cv}, use_zao={use_zao}, use_mordred={use_mordred}",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    emit_progress(log_file, "preparing", 0, 4, 5.0)
    t0 = time.perf_counter()
    library_stem = req.get("library") or None
    library_matched: int | None = None
    if use_zao:
        embedding_lookup: dict[str, object] = {}
        emb_dim = 2048
        if req.get("library_npy") and req.get("library_csv"):
            lib_info = _load_raw_library_embeddings_from_paths(
                Path(req["library_npy"]),
                Path(req["library_csv"]),
                smiles,
                stem=library_stem,
            )
            embedding_lookup.update(lib_info["embeddings"])
            emb_dim = int(lib_info["dim"])
            library_matched = int(lib_info["matched"])
            unmatched = list(lib_info["unmatched_smiles"])
            msg = f"已从表征库 {lib_info['stem']} 复用 {lib_info['matched']}/{lib_info['total']} 个分子向量"
            if lib_info["invalid_hits"]:
                msg += f"（{lib_info['invalid_hits']} 条库内无效/NaN 向量将回退重新编码）"
            log_line(log_file, msg)
        else:
            unmatched = []
            seen_smi: set[str] = set()
            for smi in smiles:
                key = smi.strip() if isinstance(smi, str) else smi
                if key not in seen_smi:
                    seen_smi.add(key)
                    unmatched.append(smi)

        if unmatched:
            n_to_encode = len(unmatched)
            step = max(1, chunk_size)
            n_chunks = (n_to_encode + step - 1) // step
            emit_progress(log_file, "encoding", 0, n_to_encode, 10.0)
            zao_encoder = ZAOTransformer(
                device="cuda",
                conformer_backend="gpu",
                num_conformers=num_conformers,
                batch_size=batch_size,
                chunk_size=chunk_size,
                n_jobs=n_jobs,
            )
            for chunk_idx, start in enumerate(range(0, n_to_encode, step), start=1):
                end = min(start + step, n_to_encode)
                batch = unmatched[start:end]
                chunk_X = zao_encoder.transform(batch)
                if hasattr(chunk_X, "shape") and len(chunk_X.shape) == 2:
                    emb_dim = int(chunk_X.shape[1])
                for smi, row in zip(batch, chunk_X, strict=True):
                    embedding_lookup[smi] = row
                    if isinstance(smi, str):
                        stripped = smi.strip()
                        if stripped != smi:
                            embedding_lookup[stripped] = row
                emit_progress(log_file, "encoding", end, n_to_encode, 10.0 + 35.0 * end / n_to_encode)
                log_line(log_file, f"WSL2 编码批次 {chunk_idx}/{n_chunks} 完成：已编码 {end}/{n_to_encode} 个分子")
        else:
            emit_progress(log_file, "encoding", len(smiles), len(smiles), 45.0)
            log_line(log_file, "全部训练分子均命中已保存表征库，跳过 3D 构象编码")

        zao_arg: object = PrecomputedZAOTransformer(embeddings=embedding_lookup, dim=emb_dim)
    else:
        zao_arg = False

    features = default_features(zao=zao_arg, mordred=use_mordred, n_jobs=n_jobs)
    cls = ZAOClassifier if task_type == "classification" else ZAORegressor

    with tempfile.TemporaryDirectory(prefix="zao-train-cache-") as cache_dir:
        est = cls(
            features=features,
            n_trials=n_trials,
            random_state=req.get("seed"),
            cv=cv,
            scoring=scoring,
            search_blocks=search_blocks,
            n_jobs=n_jobs,
            cache_dir=cache_dir,
        )

        y_arr = [float(v) for v in y_raw] if task_type == "regression" else list(y_raw)
        emit_progress(log_file, "fitting", 1, 4, 50.0)
        fit_with_optional_groups(est, smiles, y_arr, groups)
        emit_progress(log_file, "evaluating", 2, 4, 80.0)
        pred = predict_with_cached_features(est, smiles)
        est.cache_dir = None
        elapsed = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    if use_zao:
        replace_transformer_instances(
            est,
            lambda obj: isinstance(obj, PrecomputedZAOTransformer),
            lambda _obj: ZAOTransformer(
                device="cuda",
                conformer_backend="gpu",
                num_conformers=num_conformers,
                batch_size=batch_size,
                chunk_size=chunk_size,
                n_jobs=n_jobs,
            ),
        )

    emit_progress(log_file, "saving", 3, 4, 90.0)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_signed_model(est, model_path)

    cv_scores = {}
    for name, learner in zip([n for n, _ in est.model_.estimators], est.model_.estimators_, strict=True):
        cv_scores[name] = round(float(learner.best_score_), 4)

    valid_pairs = [
        (y_arr[i], pred[i])
        for i in range(len(smiles))
        if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
    ]
    metrics = {}
    parity = []
    classification_summary = None
    if task_type == "regression" and valid_pairs:
        yt = np.array([a for a, _ in valid_pairs], dtype=float)
        yp = np.array([b for _, b in valid_pairs], dtype=float)
        metrics = {
            "r2": round(float(r2_score(yt, yp)), 4),
            "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
            "mae": round(float(mean_absolute_error(yt, yp)), 4),
        }
        parity = [
            {"smiles": smiles[i], "actual": float(y_arr[i]), "predicted": float(pred[i])}
            for i in range(len(smiles))
            if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
        ]
    elif task_type == "classification" and valid_pairs:
        yt = [a for a, _ in valid_pairs]
        yp = [b for _, b in valid_pairs]
        metrics = {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
        }
        classification_summary = compute_classification_summary(yt, yp)

    emit_progress(log_file, "done", 4, 4, 100.0)
    log_line(log_file, f"训练完成：耗时 {elapsed:.2f}s，CV 得分={cv_scores}，模型已保存至 {model_path.name}")

    return {
        "ok": True,
        "engine": "wsl2",
        "task_type": task_type,
        "model_name": model_path.stem,
        "n_samples": len(smiles),
        "_runtime_versions": runtime_versions(),
        "cv_scores": cv_scores,
        "blocks": est.blocks_,
        "metrics": metrics,
        "parity": parity,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram, 1),
        **({"classification_summary": classification_summary} if classification_summary is not None else {}),
        **({"library": library_stem, "library_matched": library_matched} if library_stem else {}),
    }


def run_predict(req: dict, log_file: Path) -> dict:
    smiles: list[str] = req["smiles"]
    names: list[str] = req["names"]
    targets = req.get("targets")
    target_col = req.get("target_col")
    task_type = req.get("task_type")
    model_path = Path(req["model_path"])
    output_csv = Path(req["output_csv"])

    total = len(smiles)
    log_line(log_file, f"WSL2 预测开始：模型={model_path.name}，分子数={total}")
    emit_progress(log_file, "loading_model", 0, total, 5.0)
    t0 = time.perf_counter()
    est = load_verified_model(model_path)
    library_stem = req.get("library") or None
    library_matched: int | None = None
    if req.get("library_npy") and req.get("library_csv"):
        lib_info = _load_raw_library_embeddings_from_paths(
            Path(req["library_npy"]),
            Path(req["library_csv"]),
            smiles,
            stem=library_stem,
        )
        library_matched = int(lib_info["matched"])
        msg = f"已从表征库 {lib_info['stem']} 复用 {lib_info['matched']}/{lib_info['total']} 个分子向量"
        if lib_info["invalid_hits"]:
            msg += f"（{lib_info['invalid_hits']} 条库内无效/NaN 向量将回退重新编码）"
        log_line(log_file, msg)
        if lib_info["embeddings"]:
            replace_transformer_instances(
                est,
                lambda obj: isinstance(obj, ZAOTransformer) and not isinstance(obj, PrecomputedZAOTransformer),
                lambda orig: PrecomputedZAOTransformer(
                    embeddings=lib_info["embeddings"],
                    dim=int(lib_info["dim"]),
                    fallback=orig,
                ),
            )
    step = 64
    emit_progress(log_file, "predicting", 0, total, 20.0)
    if total > step:
        pred = []
        n_chunks = (total + step - 1) // step
        for chunk_idx, start in enumerate(range(0, total, step), start=1):
            end = min(start + step, total)
            chunk_pred = est.predict(smiles[start:end])
            pred.extend(list(chunk_pred))
            emit_progress(log_file, "predicting", end, total, 20.0 + 65.0 * end / total)
            log_line(log_file, f"WSL2 批次 {chunk_idx}/{n_chunks} 完成：已预测 {end}/{total} 个分子")
    else:
        pred = list(est.predict(smiles))
        emit_progress(log_file, "predicting", total, total, 85.0)
    elapsed = time.perf_counter() - t0

    emit_progress(log_file, "saving", total, total, 95.0)
    out = build_predict_outputs(
        names,
        smiles,
        pred,
        output_csv,
        targets=targets,
        target_col=target_col,
        task_type=task_type,
        model_meta=req.get("model_meta"),
    )

    emit_progress(log_file, "done", total, total, 100.0)
    log_line(log_file, f"预测完成：耗时 {elapsed:.2f}s，结果已导出 {output_csv.name}")
    res = {
        "ok": True,
        "engine": "wsl2",
        "elapsed_sec": round(elapsed, 2),
        "output_csv_name": output_csv.name,
        "rows": out["rows"],
        **({"library": library_stem, "library_matched": library_matched} if library_stem else {}),
    }
    if targets is not None:
        res["target_col"] = out["target_col"]
        res["task_type"] = out["task_type"]
        res["n_evaluated"] = out["n_evaluated"]
        res["metrics"] = out["metrics"]
        if "classification_summary" in out:
            res["classification_summary"] = out["classification_summary"]
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    args = parser.parse_args()

    job_dir = Path(args.job_dir)
    req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    log_file = job_dir / "progress.log"
    result_file = job_dir / "result.json"

    try:
        task = req["task"]
        if task == "encode":
            res = run_encode(req, log_file)
        elif task == "train":
            res = run_train(req, log_file)
        elif task == "predict":
            res = run_predict(req, log_file)
        else:
            raise ValueError(f"Unknown task: {task}")
        result_file.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        log_line(log_file, f"错误：{err_msg}")
        log_line(log_file, traceback.format_exc())
        result_file.write_text(
            json.dumps({"ok": False, "error": err_msg}, ensure_ascii=False),
            encoding="utf-8",
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
