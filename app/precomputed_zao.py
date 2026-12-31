"""Lightweight precomputed-embedding adapter for ZAOTransformer.

Decouples 3D conformer generation and ZAO neural inference from scikit-learn /
Optuna model fitting so that:

1. Local and WSL2 training can encode unique SMILES in cancellable chunks and
   report chunk-level progress before ``est.fit()`` starts.
2. Post-fit parity evaluation (``est.predict(smiles)``) reuses the exact same
   embeddings without re-running ``ZAOTransformer.transform()``.
3. Train and Predict can reuse raw unnormalized embeddings from saved
   ``outputs/<stem>.npy`` libraries for matched SMILES and only encode
   unmatched molecules.
4. Before ``save_signed_model()``, all transient ``PrecomputedZAOTransformer``
   instances are replaced with a standard ``ZAOTransformer`` configuration so
   saved ``.joblib`` checkpoints never serialize lookup tables and remain
   self-contained for future raw-SMILES predictions.

Module scope stays on the standard library so bare-Python static checks can
import it without numpy, torch, or zao installed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class PrecomputedZAOTransformer:
    """Scikit-learn-compatible drop-in for ``ZAOTransformer`` backed by a lookup dict."""

    def __init__(
        self,
        embeddings: dict[str, Any] | None = None,
        dim: int = 2048,
        fallback: Any = None,
        cache_fallback: bool = False,
    ) -> None:
        self.embeddings: dict[str, Any] = embeddings if embeddings is not None else {}
        self.dim = int(dim)
        self.fallback = fallback
        self.cache_fallback = bool(cache_fallback)

    def fit(self, X: Any, y: Any = None) -> PrecomputedZAOTransformer:
        return self

    def fit_transform(self, X: Any, y: Any = None) -> Any:
        return self.transform(X)

    def get_feature_names_out(self, input_features: Any = None) -> Any:
        """Expose the same block width and column names used by ZAO's feature selector."""
        import numpy as np

        return np.asarray([f"zao{i}" for i in range(self.dim)], dtype=object)

    def __sklearn_is_fitted__(self) -> bool:
        # The lookup is already available at construction, including on model reload.
        return True

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "embeddings": self.embeddings,
            "dim": self.dim,
            "fallback": self.fallback,
            "cache_fallback": self.cache_fallback,
        }

    def set_params(self, **params: Any) -> PrecomputedZAOTransformer:
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _lookup_vector(self, smi: str) -> Any:
        vec = self.embeddings.get(smi)
        if vec is not None:
            return vec
        stripped = smi.strip() if isinstance(smi, str) else smi
        if stripped != smi:
            return self.embeddings.get(stripped)
        return None

    def transform(self, X: Any) -> Any:
        smiles_list = list(X)
        n = len(smiles_list)
        if n == 0:
            try:
                import numpy as np

                if hasattr(np, "empty"):
                    return np.empty((0, self.dim), dtype=np.float32)
            except ImportError:
                pass
            return []

        missing_unique: list[str] = []
        missing_seen: set[str] = set()
        for smi in smiles_list:
            if self._lookup_vector(smi) is None:
                key = smi.strip() if isinstance(smi, str) else smi
                if key not in missing_seen:
                    missing_seen.add(key)
                    missing_unique.append(smi)

        fallback_map: dict[str, Any] = {}
        if missing_unique and self.fallback is not None:
            fb_mat = self.fallback.transform(missing_unique)
            for smi, row in zip(missing_unique, fb_mat, strict=True):
                fallback_map[smi] = row
                if self.cache_fallback:
                    self.embeddings[smi] = row
                if isinstance(smi, str):
                    stripped = smi.strip()
                    if stripped not in fallback_map:
                        fallback_map[stripped] = row
                    if self.cache_fallback and stripped not in self.embeddings:
                        self.embeddings[stripped] = row

        rows: list[Any] = []
        inferred_dim = self.dim
        for smi in smiles_list:
            vec = self._lookup_vector(smi)
            if vec is None:
                vec = fallback_map.get(smi)
                if vec is None and isinstance(smi, str):
                    vec = fallback_map.get(smi.strip())
            if vec is not None and inferred_dim <= 0:
                try:
                    inferred_dim = len(vec)
                except TypeError:
                    pass
            rows.append(vec)

        if inferred_dim <= 0:
            inferred_dim = 2048

        try:
            import numpy as np

            if hasattr(np, "empty") and hasattr(np, "asarray"):
                out = np.full((n, inferred_dim), np.nan, dtype=np.float32)
                for idx, vec in enumerate(rows):
                    if vec is not None:
                        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                        if arr.shape[0] == inferred_dim:
                            out[idx] = arr
                return out
        except ImportError:
            pass

        nan_row = [float("nan")] * inferred_dim
        return [list(vec) if vec is not None else list(nan_row) for vec in rows]


def replace_transformer_instances(
    root: Any,
    predicate: Callable[[Any], bool],
    replacement_factory: Callable[[Any], Any],
) -> int:
    """Recursively replace objects matching ``predicate`` inside an estimator graph.

    Handles arbitrary nested Python objects (``__dict__`` attributes), lists,
    tuples, and dicts while guarding against reference cycles. Returns the
    number of replacements made.
    """
    seen: set[int] = set()
    replaced = 0

    def _visit(obj: Any) -> tuple[Any, bool]:
        nonlocal replaced
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            return obj, False
        if predicate(obj):
            replaced += 1
            return replacement_factory(obj), True
        obj_id = id(obj)
        if obj_id in seen:
            return obj, False
        seen.add(obj_id)

        if isinstance(obj, list):
            for idx, item in enumerate(obj):
                new_item, changed = _visit(item)
                if changed:
                    obj[idx] = new_item
            return obj, False

        if isinstance(obj, tuple):
            items = []
            any_changed = False
            for item in obj:
                new_item, changed = _visit(item)
                if changed:
                    any_changed = True
                items.append(new_item)
            if any_changed:
                # Preserve namedtuple subclasses when possible.
                if hasattr(obj, "_fields"):
                    return type(obj)(*items), True
                return tuple(items), True
            return obj, False

        if isinstance(obj, dict):
            for key, val in list(obj.items()):
                new_val, changed = _visit(val)
                if changed:
                    obj[key] = new_val
            return obj, False

        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            for attr, val in list(obj_dict.items()):
                new_val, changed = _visit(val)
                if changed:
                    try:
                        setattr(obj, attr, new_val)
                    except Exception:
                        obj_dict[attr] = new_val
            return obj, False

        return obj, False

    _visit(root)
    return replaced
