"""Job-scoped feature cache and scaffold group forwarding helpers for QSAR training."""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from typing import Any


def serialize_scaffold_groups(groups: Iterable[Any]) -> list[Any]:
    """Convert scaffold_groups() output (ndarray or sequence) into a JSON-serializable list."""
    return [g.item() if hasattr(g, "item") else g for g in groups]


def fit_accepts_groups(fit_fn: Any) -> bool:
    """Return True when estimator.fit accepts a ``groups`` keyword argument."""
    try:
        sig = inspect.signature(fit_fn)
    except (TypeError, ValueError):
        return False
    return "groups" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def fit_with_optional_groups(est: Any, smiles: Any, y: Any, groups: Any = None) -> Any:
    """Fit ``est`` on ``(smiles, y)``, forwarding precomputed ``groups`` when supported."""
    if groups is not None and fit_accepts_groups(est.fit):
        return est.fit(smiles, y, groups=groups)
    return est.fit(smiles, y)


def predict_with_cached_features(est: Any, smiles: Any) -> Any:
    """Run ``est.predict(smiles)``, reusing the cached feature matrix from ``est.cache_dir`` when available.

    In ``zao`` 0.1.x, ``ZAOEstimator.fit`` caches ``(features_, Xf)`` in ``cache_dir`` via
    ``joblib.Memory`` while ``ZAOEstimator.predict`` calls ``self.features_.transform(smiles)``
    directly. Checking the job-scoped ``cache_dir`` hit before invoking ``est.predict(smiles)``
    eliminates duplicate 3D conformer generation, ZAO embedding inference, and descriptor
    extraction while preserving ``est.predict``'s exact NaN-filtering, warning, and label
    semantics.
    """
    cache_dir = getattr(est, "cache_dir", None)
    features_fitted = getattr(est, "features_", None)
    feature_union_fn = getattr(est, "_feature_union", None)
    if not (cache_dir and features_fitted is not None and callable(feature_union_fn)):
        return est.predict(smiles)

    try:
        import joblib
        from zao._input import as_smiles_list
        from zao.predictors.estimator import _run_featurization
    except ImportError:
        return est.predict(smiles)

    smiles_list = as_smiles_list(smiles)
    feature_union = feature_union_fn()
    cached_featurize = joblib.Memory(cache_dir, verbose=0).cache(_run_featurization)
    if not cached_featurize.check_call_in_cache(feature_union, smiles_list):
        return est.predict(smiles)

    _, cached_Xf = cached_featurize(feature_union, smiles_list)
    had_instance_transform = "transform" in getattr(features_fitted, "__dict__", {})
    orig_transform = features_fitted.transform

    def _cached_transform(X: Any) -> Any:
        if as_smiles_list(X) == smiles_list:
            return cached_Xf
        return orig_transform(X)

    features_fitted.transform = _cached_transform
    try:
        return est.predict(smiles)
    finally:
        if had_instance_transform:
            features_fitted.transform = orig_transform
        else:
            delattr(features_fitted, "transform")
