"""Validate holdout tables, align molecules, and define bootstrap units."""

from __future__ import annotations

import math
from functools import cache
from typing import Any, Callable

from .holdout import _normalize_class_label, _to_finite_float


MAX_SMILES = 2048
ACYCLIC_GROUP = "[acyclic]"


def _normalize(value: Any, task_type: str) -> tuple[float | str | None, str | None]:
    """Return a usable measurement/label or the reason it is unavailable."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "blank"
    if not isinstance(value, (str, int, float)):
        return None, "invalid"
    try:
        if not math.isfinite(float(value)):
            return None, "nonfinite"
    except (ValueError, OverflowError):
        if task_type == "regression":
            return None, "invalid"
    if task_type == "classification":
        return _normalize_class_label(value), None
    number = _to_finite_float(value)
    return (number, None) if number is not None else (None, "invalid")


def structure_keys(smiles: str) -> tuple[str, str]:
    """Return the chemical identity and achiral Murcko unit for one molecule."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ValueError("RDKit is required to validate holdout structures.") from exc

    if not isinstance(smiles, str) or len(smiles) > MAX_SMILES:
        raise ValueError(f"Expected SMILES of at most {MAX_SMILES} characters.")
    smiles = smiles.strip()
    if not smiles or not smiles.isascii() or not smiles.isprintable() or " " in smiles:
        raise ValueError("Expected one SMILES without a name or whitespace.")
    params = Chem.SmilesParserParams()
    params.parseName = params.allowCXSMILES = False
    try:
        mol = Chem.MolFromSmiles(smiles, params)
        if not mol or not mol.GetNumAtoms() or any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
            raise ValueError("Expected a concrete molecule.")
        if any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            # A mapped pair of equivalent substituents can mimic a stereocenter.
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        key = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception as exc:
        raise ValueError("Invalid SMILES or Murcko scaffold extraction failed.") from exc
    return key, scaffold or ACYCLIC_GROUP


def prepare_rows(
    rows: list[dict[str, Any]],
    *,
    task_type: str,
    reference: list[dict[str, Any]] | None = None,
    grouping: str = "murcko",
    identify: Callable[[str], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Match entire tables before excluding unavailable measurements.

    Identities retain stereochemistry, isotopes, charges and all fragments.
    A single run retains repeated measurements. Paired runs require one row
    per identity on both sides, including rows with missing predictions.
    Indices are zero-based source positions in the order of the current run.
    Identities and scaffolds cover all current rows, including excluded rows.
    The per-field missing counts overlap and include nonfinite and invalid cells.
    """
    if task_type not in ("regression", "classification"):
        raise ValueError("task_type must be regression or classification.")
    if grouping not in ("murcko", "row", "provided"):
        raise ValueError("grouping must be murcko, row or provided.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The current table must contain holdout rows.")
    if reference is not None and (not isinstance(reference, list) or not reference):
        raise ValueError("The reference table must contain holdout rows.")

    identify = identify or cache(structure_keys)  # Request-local; do not retain molecules between audits.

    def index_table(table: list[dict[str, Any]], source: str):
        by_key: dict[str, int] = {}
        keys = []
        for i, row in enumerate(table):
            value = row.get("smiles") if isinstance(row, dict) else None
            try:
                if not isinstance(value, str):
                    raise ValueError("Missing SMILES.")
                key, group = identify(value)
            except ValueError as exc:
                raise ValueError(f"{source} row {i + 1}: {exc}") from exc
            if reference is not None and key in by_key:
                raise ValueError(
                    f"{source} rows {by_key[key] + 1} and {i + 1}: duplicate structure. "
                    "Paired analysis requires one row per molecule."
                )
            by_key[key] = i
            keys.append((key, group))
        return keys, by_key

    keys, by_key = index_table(rows, "Current")
    all_reference_indices = None
    if reference is not None:
        _, ref_by_key = index_table(reference, "Reference")
        if by_key.keys() != ref_by_key.keys():
            raise ValueError(
                f"Unmatched structures: {len(by_key.keys() - ref_by_key.keys())} only in current, "
                f"{len(ref_by_key.keys() - by_key.keys())} only in reference. Use the same holdout set."
            )
        all_reference_indices = [ref_by_key[key] for key, _ in keys]

    counts = {
        f"{reason}_{field}": 0
        for field in ("actual", "prediction", "reference_prediction")
        for reason in ("missing", "nonfinite", "invalid")
    }

    exclusions = {}

    def measure(index: int, value: Any, field: str):
        result, reason = _normalize(value, task_type)
        if reason:
            exclusions.setdefault(index, []).append(f"{field}_{reason}")
            counts[f"missing_{field}"] += 1
            if reason != "blank":
                counts[f"{reason}_{field}"] += 1
        return result

    def unit(row, position):
        value = row.get("group")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{position}: supply a non-empty group column for provided units.")
        return value.strip()

    actual, prediction, ref_prediction = [], [], []
    indices, groups = [], []
    for i, (_, group) in enumerate(keys):
        if grouping == "provided":
            group = unit(rows[i], f"Current row {i + 1}")
        target = measure(i, rows[i].get("actual"), "actual")
        pred = measure(i, rows[i].get("prediction"), "prediction")
        if reference is not None and all_reference_indices is not None:
            j = all_reference_indices[i]
            if grouping == "provided" and group != unit(reference[j], f"Reference row {j + 1}"):
                raise ValueError(f"Current row {i + 1} and reference row {j + 1}: group IDs disagree.")
            ref_target, _ = _normalize(reference[j].get("actual"), task_type)
            if target != ref_target:
                raise ValueError(f"Current row {i + 1} and reference row {j + 1}: actual labels disagree.")
            ref_pred = measure(i, reference[j].get("prediction"), "reference_prediction")
            if ref_pred is None or target is None or pred is None:
                continue
            ref_prediction.append(ref_pred)
        if target is None or pred is None:
            continue
        actual.append(target)
        prediction.append(pred)
        indices.append(i)
        groups.append(group)
    if not indices:
        raise ValueError("No evaluable rows with a usable actual label and all required predictions.")

    from rdkit import rdBase

    return {
        "identities": tuple(key for key, _ in keys),
        "scaffolds": tuple(group for _, group in keys),
        "actual": actual,
        "prediction": prediction,
        "reference": ref_prediction if reference is not None else None,
        "indices": indices,
        "exclusions": exclusions,
        "all_reference_indices": all_reference_indices,
        "reference_indices": [all_reference_indices[i] for i in indices] if all_reference_indices else None,
        "groups": groups if grouping != "row" else None,
        "audit": {
            "n_input": len(rows),
            "n_evaluated": len(indices),
            "n_excluded": len(rows) - len(indices),
            "n_unique": len(by_key),
            "n_duplicates": len(rows) - len(by_key),
            "n_groups": len(set(groups)) if grouping != "row" else len(indices),
            "n_acyclic": sum(keys[i][1] == ACYCLIC_GROUP for i in indices),
            "paired": reference is not None,
            "grouping": grouping,
            "identity": "RDKit canonical isomeric SMILES without atom maps",
            "rdkit_version": rdBase.rdkitVersion,
            **counts,
        },
    }
