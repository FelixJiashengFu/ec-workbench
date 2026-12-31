"""Create or replay a workbench holdout audit offline with Python and RDKit.

    python scripts/holdout_audit.py --demo esol --output outputs/esol-check
    python scripts/holdout_audit.py --demo esol --verify outputs/esol-check/report.json
    python scripts/holdout_audit.py --current a.csv --reference b.csv --training train.csv \
        --task-type regression --target logS --output outputs/trial
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.csv_safety import sanitize_csv_row
from app.validation import MAX_CSV_BYTES, validate_holdout

SOURCES = ("current", "reference", "training")
# Display filenames, optional demo annotations and browser/Python formatting
# are independent of the computation. RDKit's version is part of the audit.
CHECKED = ("schema", "task_type", "target", "sha256", "method", "audit", "training",
           "statistics", "diagnostics", "rows")


def read_text(path: Path, limit: int) -> str:
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds {limit // (1024 ** 2)} MiB.")
    # Preserve BOM and CRLF exactly for the same hashes as browser uploads.
    return raw.decode("utf-8")


def load_inputs(args: argparse.Namespace) -> tuple[dict, dict]:
    if args.demo:
        if args.reference or args.training or args.task_type or args.target is not None:
            raise ValueError("The demo already includes both predictions, training rows, task and target.")
        examples = json.loads((ROOT / "app/static/validation-demo.json").read_text(encoding="utf-8"))
        data = examples[args.demo]
        manifest = data.pop("manifest")
        files = [manifest["outputs"]["descriptors"], manifest["outputs"]["morgan"], manifest["training_csv"]]
        return data, {"sources": dict(zip(SOURCES, (f["file"] for f in files))), "demo": manifest}
    files = {key: getattr(args, key) for key in SOURCES if getattr(args, key)}
    return (
        {key + "_csv": read_text(path, MAX_CSV_BYTES) for key, path in files.items()},
        {"sources": {key: path.name for key, path in files.items()}},
    )


def options(args: argparse.Namespace, inputs: dict, saved: dict | None) -> dict[str, Any]:
    if saved is not None:
        if any(x is not None for x in (args.grouping, args.seed, args.resamples, args.target, args.task_type)):
            raise ValueError("--verify uses the recorded settings. Supply only the original files or demo.")
        if not isinstance(saved, dict) or saved.get("schema") != "ec-workbench.holdout.v1":
            raise ValueError("Expected an ec-workbench.holdout.v1 JSON report.")
        try:
            return {
                "task_type": inputs.get("task_type", saved["task_type"]),
                "target": inputs.get("target", saved["target"]),
                "grouping": saved["method"]["unit"],
                "seed": saved["statistics"]["seed"], "resamples": saved["statistics"]["resamples"],
            }
        except (KeyError, TypeError) as exc:
            raise ValueError("Report is missing validation settings.") from exc
    if not args.task_type and not args.demo:
        raise ValueError("Select --task-type regression or classification for custom tables.")
    return {
        "task_type": inputs.get("task_type", args.task_type),
        "target": inputs.get("target", args.target or ""),
        "grouping": args.grouping or "murcko",
        "seed": 42 if args.seed is None else args.seed,
        "resamples": 1000 if args.resamples is None else args.resamples,
    }


def write_result(destination: Path, report: dict) -> None:
    """Build the exports before reserving a fresh directory. Never replace a previous run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        with (staging / "report.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        for name, rows in (("rows", report["rows"]), ("units", report["diagnostics"]["units"])):
            if not rows:
                continue
            with (staging / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                columns = tuple(rows[0])
                writer.writerow(columns)
                writer.writerows(sanitize_csv_row(row[c] for c in columns) for row in rows)
        destination.mkdir(exist_ok=False)
        for item in staging.iterdir():
            item.rename(destination / item.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=("esol", "bbb"))
    source.add_argument("--current", type=Path, help="Prediction CSV A")
    parser.add_argument("--reference", type=Path, help="Optional paired prediction CSV B")
    parser.add_argument("--training", type=Path, help="Optional training SMILES CSV")
    parser.add_argument("--task-type", choices=("regression", "classification"))
    parser.add_argument("--target", help="Endpoint and units, up to 128 characters")
    parser.add_argument("--grouping", choices=("murcko", "provided", "row"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resamples", type=int, help="0 or 100–5000")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New directory for JSON and CSV exports")
    action.add_argument("--verify", type=Path, help="Replay a downloaded report using its own settings")
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.exists():
            raise ValueError("Output already exists. Choose a new directory.")
        inputs, extra = load_inputs(args)
        expected = json.loads(read_text(args.verify, 128 * 1024 * 1024)) if args.verify else None
        if args.verify and expected is None:
            raise ValueError("Expected a JSON report.")
        config = options(args, inputs, expected)
        if not isinstance(config["target"], str) or len(config["target"]) > 128:
            raise ValueError("Expected a target label of at most 128 characters.")
        result = validate_holdout(**{**inputs, **config})
        if expected is not None:
            differences = [key for key in CHECKED if key not in expected or expected[key] != result[key]]
            if differences:
                print("Replay differs in " + ", ".join(differences), file=sys.stderr)
                return 1
            print("Verified input hashes, method, scores, diagnostics and rows.")
        else:
            write_result(args.output, {**result, **extra})
            print(f"Saved {args.output}")
        audit = result["audit"]
        print(f"{audit['n_evaluated']}/{audit['n_input']} complete rows in {audit['n_groups']} units.")
        return 0
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
