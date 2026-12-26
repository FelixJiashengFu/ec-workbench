"""Zero-dependency environment doctor for the ZAO Molecular Workbench.

Reports platform, Python, installed packages, Hugging Face weight cache,
runtime directories, static assets and the default backend port. The default
checks require only the standard library. The opt-in training check imports
native dependencies in a disposable child process without downloading weights.

Usage::

    python scripts/doctor.py             # human-readable report
    python scripts/doctor.py --json      # machine-readable report
    python scripts/doctor.py --strict    # exit 1 when required pieces are missing
    python scripts/doctor.py --check-training  # load native training libraries offline
"""

from __future__ import annotations

from collections.abc import Mapping
import argparse
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.desktop_launch import PORT as DEFAULT_PORT
from app.hf_cache import check_weights, resolve_hf_hub_dir

RECOMMENDED_PYTHON = (3, 12)
MINIMUM_PYTHON = (3, 11)

# Imported directly or transitively by app/server.py when the app starts.
REQUIRED_PACKAGES = (
    "torch", "zao", "numpy", "rdkit", "sklearn", "joblib", "fastapi", "uvicorn", "pydantic", "multipart", "PIL",
)
# Only needed for specific advanced workflows; absence is a warning, not an error.
OPTIONAL_PACKAGES = ("scipy", "optuna", "lightgbm", "selfies", "molmass", "dimorphite_dl")

RUNTIME_DIRS = ("outputs", "models", "jobs", "logs")
STATIC_ASSETS = (
    "index.html", "app.js", "table-import.js", "validation-insights.js", "validation.js", "validation-demo.json", "decimer.js", "focus.js", "styles.css", "theme.css", "glass.css", "i18n.js", "theme.js", "theory.js", "theory_en.js",
    "studio.html", "studio.js", "studio.css", "studio-viewer.js", "studio-viewer.css", "space.wasm",
    "wavelens.html", "wavelens/start.mjs", "wavelens/worker.mjs", "wavelens/capability.mjs", "wavelens/workbench.css",
    "wavelens/samples/butadiene.json",
    "vendor/openchemlib-9.26.0.js", "vendor/3dmol-3.0.0.js",
)


def find_package(name: str, finder: Callable[[str], Any] | None = None) -> bool:
    """Return whether an importable module exists, tolerating broken installs."""
    probe = finder if finder is not None else importlib.util.find_spec
    try:
        return probe(name) is not None
    except (ImportError, ValueError, AttributeError, TypeError):
        return False


def check_packages(names: tuple[str, ...] | list[str], finder: Callable[[str], Any] | None = None) -> dict[str, bool]:
    return {name: find_package(name, finder) for name in names}


def check_paths(root: Path, names: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Classify each runtime path as 'dir', 'file' or 'missing'."""
    result: dict[str, str] = {}
    for name in names:
        path = root / name
        if path.is_dir():
            result[name] = "dir"
        elif path.is_file():
            result[name] = "file"
        else:
            result[name] = "missing"
    return result


def check_port(port: int, host: str = "127.0.0.1", probe: Callable[[str, int], str] | None = None) -> str:
    """Return 'free' or 'in_use' for the backend port."""
    if probe is not None:
        return probe(host, port)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError:
        return "in_use"
    return "free"


def engine_hint(system: str, machine: str) -> str:
    if system == "Windows":
        return "Windows native CUDA engine; optional WSL2 nvMolKit full-GPU engine"
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        return "macOS native engine with Apple MPS (no CUDA / WSL2)"
    if system == "Darwin":
        return "macOS native engine on CPU (no CUDA / WSL2)"
    if system == "Linux":
        return "Linux native engine (CUDA when available, otherwise CPU)"
    return "Unknown platform; native CPU engine"


def check_training_runtime() -> dict[str, Any]:
    """Isolate native loader errors and timeouts from the diagnostic process."""
    code = """
from zao import ZAOClassifier, ZAORegressor
from lightgbm import LGBMRegressor
import optuna
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
if MurckoScaffoldSmiles(smiles="Cc1ccccc1") != "c1ccccc1":
    raise RuntimeError("Unexpected Murcko scaffold")
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, errors="replace",
            timeout=45, env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "detail": "Training import timed out after 45 seconds."}
    except OSError:
        return {"ok": False, "detail": "Unable to start the training probe with this Python interpreter."}
    if result.returncode == 0:
        return {"ok": True, "detail": "ZAO, LightGBM, Optuna and RDKit scaffold extraction loaded."}
    message = result.stderr.lower()
    if "libomp.dylib" in message:
        detail = "LightGBM could not load libomp.dylib. On macOS install libomp for your Python architecture."
    elif "murcko" in message or "rdkit" in message:
        detail = "RDKit scaffold extraction failed. Check the RDKit wheel and platform pin in requirements.txt."
    else:
        detail = f"Training imports failed (exit {result.returncode}). Check the Python environment and native libraries."
    return {"ok": False, "detail": detail}


def build_report(
    root: Path = ROOT,
    home: Path | None = None,
    port: int = DEFAULT_PORT,
    finder: Callable[[str], Any] | None = None,
    port_probe: Callable[[str, int], str] | None = None,
    env: Mapping[str, str] | None = None,
    check_training: bool = False,
) -> dict[str, Any]:
    """Collect all diagnostics. All external world access is injectable."""
    hub_dir = resolve_hf_hub_dir(home=home, env=env)
    static_dir = root / "app" / "static"
    system, machine = platform.system(), platform.machine()

    required = check_packages(REQUIRED_PACKAGES, finder)
    optional = check_packages(OPTIONAL_PACKAGES, finder)
    missing_required = [name for name, ok in required.items() if not ok]
    assets = {name: (static_dir / name).is_file() for name in STATIC_ASSETS}
    dirs = check_paths(root, RUNTIME_DIRS)
    blocked_dirs = [name for name, state in dirs.items() if state == "file"]
    weights_cached = check_weights(hub_dir)
    port_state = check_port(port, probe=port_probe)
    py = sys.version_info[:2]

    hints: list[str] = []
    if missing_required:
        hints.append(
            "Missing required packages: " + ", ".join(missing_required)
            + " -> follow the installation guide in the README for this platform."
        )
    if not weights_cached:
        hints.append("ZAO weights not cached -> accept SG-TVAR-1.0 on Hugging Face and run `hf auth login`.")
    if not all(assets.values()):
        hints.append("Some app/static assets are missing -> restore the full repository checkout.")
    if blocked_dirs:
        hints.append("Files are blocking runtime directory creation: " + ", ".join(blocked_dirs))
    if port_state == "in_use":
        hints.append(f"Port {port} is in use -> identify the running service before stopping it or choose another port.")
    if py < MINIMUM_PYTHON:
        hints.append(f"Python {py[0]}.{py[1]} detected; use Python {MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]} or later.")
    elif py != RECOMMENDED_PYTHON:
        hints.append(f"Python {py[0]}.{py[1]} detected; Python 3.12 is the recommended baseline.")
    if system == "Darwin" and machine in ("arm64", "aarch64"):
        hints.append("Apple Silicon: keep rdkit==2026.9.1 (newer arm64 wheels break Murcko scaffolds).")

    training = check_training_runtime() if check_training else None
    failed = training is not None and not training["ok"]
    if failed:
        hints.append(training["detail"])

    status = "ok"
    if py < MINIMUM_PYTHON or missing_required or not all(assets.values()) or blocked_dirs or failed:
        status = "incomplete"
    elif hints or any(state == "missing" for state in dirs.values()):
        status = "warning"

    catalog_path = root / "app" / "data" / "egmof_organic_bbs.json"
    egmof_info: dict[str, Any] = {
        "catalog_present": catalog_path.is_file(),
        "binary_found": False,
        "binary_path": None,
        "models_ready": False,
    }
    try:
        from app.egmof_bridge import detect_egmof_environment

        det = detect_egmof_environment(root, probe_binary=False)
        egmof_info = {
            "catalog_present": catalog_path.is_file(),
            "binary_found": det["binary_found"],
            "binary_path": det["binary_path"],
            "models_ready": det["models_ready"],
        }
    except Exception:
        pass

    return {
        "python": {
            "version": ".".join(str(part) for part in py),
            "implementation": platform.python_implementation(),
            "recommended": f"{RECOMMENDED_PYTHON[0]}.{RECOMMENDED_PYTHON[1]}",
            "meets_minimum": py >= MINIMUM_PYTHON,
        },
        "platform": {"system": system, "machine": machine, "engine_hint": engine_hint(system, machine)},
        "packages": {
            "required": required,
            "optional": optional,
            "missing_required": missing_required,
        },
        "weights": {"cache_dir": str(hub_dir), "cached": weights_cached},
        "runtime_dirs": dirs,
        "static_assets": {"root": str(static_dir), "files": assets},
        "port": {"host": "127.0.0.1", "port": port, "state": port_state},
        "egmof": egmof_info,
        **({"training_runtime": training} if training is not None else {}),
        "status": status,
        "hints": hints,
    }


def print_human(report: dict[str, Any]) -> None:
    def mark(ok: bool) -> str:
        return "[OK]" if ok else "[--]"

    print("ZAO Molecular Workbench - environment doctor")
    print(f"  Python   : {report['python']['version']} ({report['python']['implementation']}), "
          f"recommended {report['python']['recommended']}")
    print(f"  Platform : {report['platform']['system']} / {report['platform']['machine']}")
    print(f"  Engine   : {report['platform']['engine_hint']}")
    print(f"  Port     : {report['port']['port']} ({report['port']['state']})")
    print("  Required packages:")
    for name, ok in report["packages"]["required"].items():
        print(f"    {mark(ok)} {name}")
    print("  Optional packages:")
    for name, ok in report["packages"]["optional"].items():
        print(f"    {mark(ok)} {name}")
    print(f"  {mark(report['weights']['cached'])} HF weights cached at {report['weights']['cache_dir']}")
    for name, state in report["runtime_dirs"].items():
        print(f"    {mark(state == 'dir')} runtime dir {name}/ ({state})")
    for name, ok in report["static_assets"]["files"].items():
        print(f"    {mark(ok)} static asset {name}")
    eg = report.get("egmof") or {}
    print(
        f"  {mark(bool(eg.get('catalog_present')))} EGMOF bridge "
        f"(catalog={eg.get('catalog_present')}, egmof-rs={eg.get('binary_found')}, models={eg.get('models_ready')})"
    )
    if "training_runtime" in report:
        probe = report["training_runtime"]
        print(f"  {mark(probe['ok'])} Training runtime: {probe['detail']}")
    print(f"  Status   : {report['status']}")
    if report["hints"]:
        print("  Hints:")
        for hint in report["hints"]:
            print(f"    - {hint}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print a machine-readable JSON report")
    parser.add_argument("--check-training", action="store_true", help="Probe native training imports offline")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if the runtime status is incomplete")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Backend port to probe (default {DEFAULT_PORT})")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root (useful for tests)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    report = build_report(root=args.root, port=args.port, check_training=args.check_training)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_human(report)

    if args.strict and report["status"] == "incomplete":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
