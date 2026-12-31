"""Pydantic request schemas and validation constants for the ZAO Workbench API.

Extracted from ``app/server.py`` so endpoint definitions stay focused on
orchestration and business logic while ``app/server.py`` re-exports every
schema and constant for 100% backward compatibility.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field

from . import quantum
from .validation import MAX_CSV_BYTES
from .egmof_bridge import DEFAULT_MAX_SVG_RENDER, DEFAULT_SUBPROCESS_TIMEOUT_SEC
from .system_probes import env_positive_int

MAX_SMILES_PER_REQUEST = env_positive_int("ZAO_MAX_SMILES_PER_REQUEST", 5000)
MAX_BATCH_SEARCH_QUERIES = env_positive_int("ZAO_MAX_BATCH_SEARCH_QUERIES", 50)
MAX_SCREENING_MODELS = env_positive_int("ZAO_MAX_SCREENING_MODELS", 10)


class ProvenanceMixin(BaseModel):
    """Optional workflow-chain and workspace-session lineage metadata."""

    chain_id: str | None = Field(default=None, max_length=128)
    recipe_id: str | None = Field(default=None, max_length=128)
    chain_step: int | None = Field(default=None, ge=0, le=99)
    parent_job_id: str | None = Field(default=None, max_length=64)
    session_id: str | None = Field(default=None, max_length=128)
    session_name: str | None = Field(default=None, max_length=160)


class InspectRequest(BaseModel):
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)


class PreflightRequest(BaseModel):
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    y: list[Any] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    model_name: str | None = None
    mode: Literal["zao", "rdkit_only"] = "zao"
    max_rows: int = Field(default=500, ge=20, le=2000)
    include_groups: bool = False
    include_indices: bool = False
    scaffolds: list[Literal["generic", "murcko"]] | None = None
    full_audit: bool = False


class EncodeRequest(ProvenanceMixin):
    engine: str = "windows"
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    num_conformers: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=128)
    chunk_size: int = Field(default=200, ge=10, le=5000)
    n_jobs: int = Field(default=4, ge=1, le=16)
    save_prefix: str = "zao_embeddings"


VALID_SCORING_BY_TASK_TYPE: dict[str, frozenset[str]] = {
    "regression": frozenset(
        {
            "r2",
            "neg_root_mean_squared_error",
            "neg_mean_squared_error",
            "neg_mean_absolute_error",
            "neg_mean_absolute_percentage_error",
            "neg_median_absolute_error",
            "explained_variance",
            "max_error",
            "neg_mean_squared_log_error",
            "neg_root_mean_squared_log_error",
        }
    ),
    "classification": frozenset(
        {
            "roc_auc",
            "roc_auc_ovr",
            "roc_auc_ovo",
            "roc_auc_ovr_weighted",
            "roc_auc_ovo_weighted",
            "average_precision",
            "f1",
            "f1_macro",
            "f1_micro",
            "f1_weighted",
            "f1_samples",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "precision_macro",
            "precision_micro",
            "precision_weighted",
            "recall",
            "recall_macro",
            "recall_micro",
            "recall_weighted",
            "neg_log_loss",
            "neg_brier_score",
            "matthews_corrcoef",
            "jaccard",
            "jaccard_macro",
            "jaccard_weighted",
        }
    ),
}


def validate_train_scoring(task_type: str, scoring: str | None) -> str | None:
    """Validate and normalize a training scoring metric against task_type.

    Returns None for default/auto scoring, or the normalized metric name.
    Raises HTTPException(400) if task_type or scoring is incompatible.
    """
    allowed = VALID_SCORING_BY_TASK_TYPE.get(task_type)
    if allowed is None:
        raise HTTPException(status_code=400, detail="task_type 必须为 regression 或 classification")
    if scoring is None:
        return None
    normalized = scoring.strip()
    if not normalized or normalized == "auto":
        return None
    if normalized not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"评估指标 scoring='{normalized}' 与任务类型 task_type='{task_type}' 不兼容，请选择兼容指标或使用 auto",
        )
    return normalized


class TrainRequest(ProvenanceMixin):
    engine: str = "windows"
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    y: list[Any] = Field(max_length=MAX_SMILES_PER_REQUEST)
    task_type: str = "regression"
    model_name: str = "zao_model"
    on_conflict: Literal["version", "fail", "overwrite"] = "version"
    n_trials: int = Field(default=10, ge=5, le=200)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    cv: int = Field(default=5, ge=2, le=10)
    scoring: str | None = None
    search_blocks: bool = True
    use_zao: bool = True
    use_mordred: bool = False
    num_conformers: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=128)
    chunk_size: int = Field(default=200, ge=10, le=5000)
    n_jobs: int = Field(default=4, ge=1, le=16)
    library: str | None = None
    source_dataset: str | None = Field(default=None, max_length=256)

    def validated_scoring(self) -> str | None:
        return validate_train_scoring(self.task_type, self.scoring)


class HoldoutValidationRequest(BaseModel):
    current_csv: str = Field(max_length=MAX_CSV_BYTES)
    reference_csv: str | None = Field(default=None, max_length=MAX_CSV_BYTES)
    training_csv: str | None = Field(default=None, max_length=MAX_CSV_BYTES)
    task_type: Literal["regression", "classification"]
    target: str = Field(default="", max_length=128)
    grouping: Literal["murcko", "row", "provided"] = "murcko"
    seed: int = Field(default=42, ge=0, le=2**31 - 1, strict=True)
    resamples: int = Field(default=1000, ge=0, le=5000, strict=True)


class PredictRequest(ProvenanceMixin):
    model_name: str
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    targets: list[str | float | int | None] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    target_col: str | None = Field(default=None, max_length=128)
    library: str | None = None


class MultiPredictRequest(ProvenanceMixin):
    model_names: list[str] = Field(min_length=1, max_length=MAX_SCREENING_MODELS)
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    library: str | None = None


class ModelMatchRequest(BaseModel):
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    current_model: str | None = None
    max_rows: int = Field(default=500, ge=20, le=2000)


class LibraryMatchRequest(BaseModel):
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)


VALID_SCAFFOLD_TYPES = ("generic", "murcko")


class ScaffoldRequest(ProvenanceMixin):
    smiles: list[str] = Field(max_length=MAX_SMILES_PER_REQUEST)
    names: list[str] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    targets: list[str | float | int | None] | None = Field(default=None, max_length=MAX_SMILES_PER_REQUEST)
    target_col: str | None = Field(default=None, max_length=128)
    scaffold_type: Literal["generic", "murcko"] = "generic"
    split_mode: str = "kfold"
    n_splits: int = Field(default=5, ge=2, le=20)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.95)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    stratify_targets: bool = False


class SearchRequest(ProvenanceMixin):
    """Nearest-neighbour retrieval against one encoded library."""

    library: str
    query_smiles: str | None = None
    query_smiles_list: list[str] | None = Field(default=None, max_length=MAX_BATCH_SEARCH_QUERIES)
    query_names: list[str] | None = Field(default=None, max_length=MAX_BATCH_SEARCH_QUERIES)
    query_index: int | None = None
    top_k: int = Field(default=20, ge=1, le=200)
    min_score: float = Field(default=-1.0, ge=-1.0, le=1.0)
    exclude_self: bool = True
    render_svg: bool = True
    num_conformers: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=128)
    n_jobs: int = Field(default=4, ge=1, le=16)
    save_csv: bool = True


class ClusterRequest(ProvenanceMixin):
    """k-means over one encoded library, plus a MaxMin diverse subset."""

    library: str
    k: int = Field(default=6, ge=2, le=50)
    seed: int = Field(default=0, ge=0, le=10_000)
    n_init: int = Field(default=4, ge=1, le=20)
    pick_count: int = Field(default=12, ge=1, le=500)
    max_molecules: int = Field(default=4000, ge=10, le=50_000)
    render_svg: bool = True
    save_csv: bool = True


class ClusterMembersExportRequest(BaseModel):
    """Stream selected cluster members from a saved cluster CSV in one request."""

    csv_name: str
    cluster_id: int
    q: str = ""
    select_all: bool = True
    selected_keys: list[str] = Field(default_factory=list)
    excluded_keys: list[str] = Field(default_factory=list)


class OpenFolderRequest(BaseModel):
    folder: str = "outputs"


class RenameAssetRequest(BaseModel):
    new_name: str = Field(..., min_length=1, max_length=128)


class EgmofConfigRequest(BaseModel):
    egmof_rs_bin: str = ""
    models_dir: str = ""
    egmof_repo_dir: str = ""
    egmof_python_bin: str = ""


MAX_EGMOF_MOFS = 5000
MAX_EGMOF_CIF_MOFS = 500
MAX_EGMOF_NAME_LEN = 4096
MAX_EGMOF_SVG_RENDER = DEFAULT_MAX_SVG_RENDER


class EgmofGenerateRequest(ProvenanceMixin):
    target: float = 25.0
    num_samples: int = Field(default=64, ge=1, le=2048)
    sampler: str = "ddim"
    steps: int = Field(default=50, ge=1, le=1000)
    topk: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    max_len: int = Field(default=64, ge=8, le=256)
    wmse_target: float = Field(default=0.5, gt=0.0, le=50.0)
    device: str = "auto"
    seed: int = 42
    capping_mode: str = "auto"
    deduplicate: bool = True
    timeout_sec: int = Field(default=DEFAULT_SUBPROCESS_TIMEOUT_SEC, ge=30, le=86400)


class EgmofExtractRequest(BaseModel):
    mofs: list[Any] = Field(max_length=MAX_EGMOF_MOFS)
    capping_mode: str = "auto"
    deduplicate: bool = True
    save_csv: bool = True


class EgmofBuildCifRequest(ProvenanceMixin):
    mof_names: list[str] = Field(max_length=MAX_EGMOF_CIF_MOFS)
    opt_engine: str = "mmff"
    timeout_sec: int = Field(default=DEFAULT_SUBPROCESS_TIMEOUT_SEC, ge=30, le=86400)


class CompoundLookup(BaseModel):
    source: Literal["pubchem", "chembl"]
    query: str = Field(min_length=1, max_length=100)


class QuantumRequest(ProvenanceMixin):
    name: str = Field(default="Molecule", min_length=1, max_length=128)
    smiles: str = Field(default="", max_length=2048)
    atoms: list[tuple[str, float, float, float]] = Field(min_length=1, max_length=quantum.MAX_ATOMS)
    geometry: str = Field(default="Cartesian · Å", max_length=200)
    charge: int = Field(default=0, ge=-5, le=5, strict=True)
    multiplicity: int = Field(default=1, ge=1, le=7, strict=True)
    method: Literal["HF", "PBE0", "B3LYP"] = "HF"
    basis: Literal["sto-3g", "6-31g*", "def2-svp"] = "6-31g*"
    esp: bool = Field(default=False, strict=True)
    convergence: Literal["standard", "damped", "second_order"] = "standard"
    batch_id: str | None = Field(default=None, max_length=64)
    batch_label: str | None = Field(default=None, max_length=160)
