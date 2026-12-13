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
import time
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any, Callable, Sequence

HIGH_VRAM_MIB_THRESHOLD = 20 * 1024  # 20 GiB -> 24 GB+ GPU tier (RTX 3090/4090/A100/H100)
DOMINANT_SCAFFOLD_PCT_THRESHOLD = 25.0
IMBALANCE_RATIO_THRESHOLD = 0.35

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


@lru_cache(maxsize=1)
def _get_eligibility_deps():
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from zao.preprocess.standardize import standardize_smiles

    return Chem, AllChem, Descriptors, standardize_smiles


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
    max_rows: int | None = None,
    max_seconds: float | None = None,
    include_groups: bool = False,
    include_indices: bool = False,
    scaffolds: Sequence[str] = ("generic", "murcko"),
    inspect_fn: Callable[[str], tuple[bool, str, str | None]] | None = None,
    scaffold_fn: Callable[[Sequence[str], str], Sequence[Any]] | None = None,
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
    max_rows:
        Optional cap on evaluated rows (for responsive API feedback on huge CSVs).
        Pass ``None`` to audit every row (used by ``examples/preflight_check.py``).
    max_seconds:
        Optional wall-clock budget in seconds for the per-row inspection loop.
    include_groups:
        When ``True``, return ``dedup_indices``, ``ineligible_indices``, ``dedup_parents``,
        ``gen_groups``, and ``mur_groups`` for CLI clean export.
    include_indices:
        When ``True``, return ``dedup_indices`` and ``ineligible_indices`` without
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

    row_inspector = inspect_fn or inspect_smiles_eligibility
    scaf_runner = scaffold_fn or _default_scaffold_groups

    indices = _select_sample_indices(total, max_rows)
    sampled = len(indices) < total

    reasons: Counter[str] = Counter()
    eligible_entries: list[tuple[int, str]] = []
    ineligible_indices: list[int] = []
    parent_groups: dict[str, list[tuple[int, str, str | None]]] = defaultdict(list)

    evaluated = 0
    for idx in indices:
        if max_seconds is not None and evaluated > 0 and (time.monotonic() - started) >= max_seconds:
            sampled = True
            break
        smi = (smiles[idx] or "").strip()
        raw_name = names[idx] if (names is not None and idx < len(names)) else None
        nm = (str(raw_name).strip() if raw_name is not None else "") or f"Mol_{idx + 1}"
        raw_tgt = targets[idx] if (targets is not None and idx < len(targets)) else None
        tgt = str(raw_tgt).strip() if raw_tgt is not None else None

        ok, reason, std = row_inspector(smi)
        reasons[reason] += 1
        evaluated += 1
        if ok and std is not None:
            parent_groups[std].append((idx, nm, tgt))
            eligible_entries.append((idx, std))
        else:
            ineligible_indices.append(idx)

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
    seen_parents: set[str] = set()
    for orig_idx, std in eligible_entries:
        if std not in seen_parents:
            seen_parents.add(std)
            dedup_indices.append(orig_idx)
            dedup_parents.append(std)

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
    if dedup_parents:
        if "generic" in requested_scaffolds:
            gen_groups = list(scaf_runner(dedup_parents, "generic"))
            gen_counts = Counter(gen_groups)
            gen_unique = len(gen_counts)
            max_cluster_cnt = max(gen_counts.values()) if gen_counts else 0
            max_cluster_pct = round(100.0 * max_cluster_cnt / len(dedup_parents), 1)
            rec_cv = min(5, gen_unique)
        if "murcko" in requested_scaffolds:
            mur_groups = list(scaf_runner(dedup_parents, "murcko"))
            mur_counts = Counter(mur_groups)
            mur_unique = len(mur_counts)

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
    if include_groups:
        result["dedup_parents"] = dedup_parents
        result["gen_groups"] = gen_groups
        result["mur_groups"] = mur_groups
    return result
