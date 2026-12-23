"""Generate matching holdout CSVs for the workbench without ZAO or network access.

Run `python examples/paired_holdout_demo.py` with RDKit and scikit-learn installed.
The small bundled tables illustrate the workflow. Their labels and the resulting
scores do not establish experimental validity or model generalization.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.csv_safety import sanitize_csv_row
from app.holdout import build_predict_outputs
from app.validation_pairs import structure_keys

SEED = 42
TEST_FRACTION = 0.35
DESCRIPTORS = (
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "FractionCSP3",
)
DATASETS = {
    "esol": ("esol_demo_24.csv", "logS", "regression"),
    "bbb": ("cns_bbb_demo_30.csv", "bbb_class", "classification"),
}


def generate(dataset: str, output_dir: Path) -> Path:
    import numpy as np
    import rdkit
    import sklearn
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import GroupShuffleSplit

    filename, target, task = DATASETS[dataset]
    source = ROOT / "examples" / "data" / filename
    with source.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    molecules, scaffolds, identities = [], [], set()
    for row in rows:
        identity, scaffold = structure_keys(row["smiles"])
        if identity in identities:
            raise ValueError(f"Duplicate structure for {row['name']}")
        identities.add(identity)
        molecules.append(Chem.MolFromSmiles(row["smiles"]))
        scaffolds.append(scaffold)

    classification = task == "classification"
    y = np.asarray([r[target] for r in rows], dtype=int if classification else float)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=SEED)
    train, test = next(splitter.split(rows, groups=scaffolds))
    train_groups, test_groups = ({scaffolds[i] for i in part} for part in (train, test))
    if train_groups & test_groups or len(test_groups) < 5:
        raise ValueError("Demo requires at least five held-out scaffolds and no overlap")
    if classification and any(set(y[part]) != {0, 1} for part in (train, test)):
        raise ValueError("Demo requires both classes in each partition")

    forest = RandomForestClassifier if classification else RandomForestRegressor
    params = dict(n_estimators=128, random_state=SEED, n_jobs=1)
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    matrices = {
        "morgan": np.asarray([fingerprint.GetFingerprintAsNumPy(mol) for mol in molecules]),
        "descriptors": np.asarray([[getattr(Descriptors, key)(mol) for key in DESCRIPTORS] for mol in molecules]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    training_csv = output_dir / f"{dataset}_train.csv"
    with training_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "smiles"])
        for i in train:
            writer.writerow(sanitize_csv_row([rows[i]["name"], rows[i]["smiles"]]))

    outputs = {}
    for name, features in matrices.items():
        estimator = forest(**params).fit(features[train], y[train])
        predictions = estimator.predict(features[test])
        path = output_dir / f"{dataset}_{name}.csv"
        build_predict_outputs(
            [rows[i]["name"] for i in test],
            [rows[i]["smiles"] for i in test],
            predictions.tolist(),
            path,
            targets=y[test].tolist(),
            task_type=task,
            target_col=target,
        )
        outputs[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    manifest = {
        "note": "Illustrative labels and small samples. Do not infer model superiority or experimental validity.",
        "source": filename,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "target": target,
        "task_type": task,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "rdkit": rdkit.__version__, "sklearn": sklearn.__version__,
        },
        "split": {
            "method": "GroupShuffleSplit, non-stereo Murcko, all acyclic structures pooled",
            "test_group_fraction": TEST_FRACTION,
            "seed": SEED,
            "train_groups": len(train_groups),
            "test_groups": len(test_groups),
            "train": [{"name": rows[i]["name"], "scaffold": scaffolds[i]} for i in train],
            "test": [{"name": rows[i]["name"], "scaffold": scaffolds[i]} for i in test],
        },
        "estimator": forest.__name__,
        "parameters": forest(**params).get_params(),
        "features": {"morgan": fingerprint.GetInfoString(), "descriptors": DESCRIPTORS},
        "training_csv": {
            "file": training_csv.name,
            "sha256": hashlib.sha256(training_csv.read_bytes()).hexdigest(),
        },
        "outputs": outputs,
    }
    report = output_dir / f"{dataset}_manifest.json"
    report.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def bundle_entry(report: Path) -> dict:
    """Preserve the CSV bytes, including CRLF, so manifest digests can be verified."""
    manifest = json.loads(report.read_text(encoding="utf-8"))

    def csv_text(item: dict) -> str:
        data = (report.parent / item["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Changed demo file: {item['file']}")
        return data.decode("utf-8")

    return {
        "current_csv": csv_text(manifest["outputs"]["descriptors"]),
        "reference_csv": csv_text(manifest["outputs"]["morgan"]),
        "training_csv": csv_text(manifest["training_csv"]),
        "target": manifest["target"],
        "task_type": manifest["task_type"],
        "manifest": manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "paired_holdout")
    parser.add_argument("--bundle", type=Path, metavar="FILE", help="Also package both demonstrations in one JSON file")
    args = parser.parse_args()
    bundle = {}
    for dataset in DATASETS:
        report = generate(dataset, args.output_dir)
        print(f"{dataset}_morgan.csv + {dataset}_descriptors.csv + {dataset}_train.csv · {report}")
        if args.bundle:
            bundle[dataset] = bundle_entry(report)
    if args.bundle:
        args.bundle.parent.mkdir(parents=True, exist_ok=True)
        args.bundle.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(args.bundle)


if __name__ == "__main__":
    main()
