"""Finite, explicitly specified molecular single points, isolated from the ZAO interpreter.

No HTTP input controls a command, path, basis file or PySCF expression. Geometry
is always in angstrom. The solver receives plain data on stdin, never in argv.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ELEMENTS = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"]
BASES = ("sto-3g", "6-31g*", "def2-svp")
METHODS = ("HF", "PBE0", "B3LYP")
MAX_ATOMS = 48
MAX_ELECTRONS = 160
MAX_AO = 400
MAX_SECONDS = 300
MAX_RESULT = 12 * 1024 * 1024

# Exact spherical (pure 5D) PySCF AO counts per element Z=1..18 (index 0 unused).
AO_COUNTS: dict[str, tuple[int, ...]] = {
    "sto-3g": (0, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 9, 9, 9, 9, 9, 9, 9, 9),
    "6-31g*": (0, 2, 2, 14, 14, 14, 14, 14, 14, 14, 14, 18, 18, 18, 18, 18, 18, 18, 18),
    "def2-svp": (0, 5, 5, 9, 9, 14, 14, 14, 14, 14, 14, 10, 15, 18, 18, 18, 18, 18, 18),
}


def estimate_ao_count(atomic_numbers: list[int], basis: str) -> int | None:
    """Return exact spherical AO count for H-Ar in the requested basis, or None if unsupported."""
    table = AO_COUNTS.get(basis)
    if table is None:
        return None
    total = 0
    for z in atomic_numbers:
        if not isinstance(z, int) or isinstance(z, bool) or not 1 <= z <= len(ELEMENTS):
            return None
        total += table[z]
    return total


class QuantumError(ValueError):
    """A bounded diagnostic that is safe to put in job history."""


class Cancelled(Exception):
    """The user stopped the isolated calculation."""


def validate_geometry(atoms: list, charge: int, multiplicity: int, method: str, basis: str) -> int:
    """Validate syntax and electron/spin consistency. Return the electron count."""
    if method not in METHODS or basis not in BASES:
        raise QuantumError("Unsupported method or basis.")
    if not isinstance(atoms, list) or not 1 <= len(atoms) <= MAX_ATOMS:
        raise QuantumError(f"Expected 1–{MAX_ATOMS} atoms including H.")
    if type(charge) is not int or abs(charge) > 5 or type(multiplicity) is not int or not 1 <= multiplicity <= 7:
        raise QuantumError("Charge must be −5…5, multiplicity 1…7.")
    electrons = -charge
    for i, atom in enumerate(atoms):
        if not isinstance(atom, (tuple, list)) or len(atom) != 4 or atom[0] not in ELEMENTS:
            raise QuantumError("Use [symbol, x, y, z] for each atom, H through Ar.")
        if not all(type(x) in (float, int) and math.isfinite(x) and abs(x) <= 500 for x in atom[1:]):
            raise QuantumError("Expected finite Cartesian coordinates in Å (±500).")
        if any(math.dist(other[1:], atom[1:]) < 0.25 for other in atoms[:i]):
            raise QuantumError("Check the geometry. Two nuclei are closer than 0.25 Å.")
        electrons += 1 + ELEMENTS.index(atom[0])
    if not 1 <= electrons <= MAX_ELECTRONS:
        raise QuantumError(f"Expected 1–{MAX_ELECTRONS} electrons.")
    if multiplicity - 1 > electrons or (electrons - multiplicity + 1) % 2:
        raise QuantumError(f"{electrons} electrons are incompatible with multiplicity {multiplicity}.")
    return electrons


def interpreter() -> str | None:
    # An isolated optional environment avoids changing the versions of NumPy/SciPy used by ZAO.
    path = os.environ.get("ZAO_QUANTUM_PYTHON", "").strip()
    if path:
        return path if Path(path).is_absolute() and os.access(path, os.X_OK) and Path(path).is_file() else None
    local = Path(__file__).resolve().parents[1] / ".venv-wavelens"
    exe = local / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if exe.is_file() and os.access(exe, os.X_OK):
        return str(exe)
    return sys.executable if importlib.util.find_spec("pyscf") is not None else None


def run_calculation(
    payload: dict[str, Any],
    cancelled: threading.Event,
    phase: Callable[[str, int], None],
    *,
    timeout: float = MAX_SECONDS,
) -> dict[str, Any]:
    """Run a single process. Always reap it, including on timeout, cancellation and malformed output."""
    validate_geometry(**{k: payload[k] for k in ("atoms", "charge", "multiplicity", "method", "basis")})
    python = interpreter()
    if not python:
        raise QuantumError("PySCF is unavailable. See docs/WAVELENS.md.")
    if cancelled.is_set():
        raise Cancelled
    script = Path(__file__).with_name("quantum_worker.py").resolve()
    with tempfile.TemporaryDirectory(prefix="zao-qm-") as tmp:
        folder = Path(tmp)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            VECLIB_MAXIMUM_THREADS="2",
            PYSCF_TMPDIR=tmp,
            TMPDIR=tmp,
            TMP=tmp,
            TEMP=tmp,
        )
        # The environment may carry user-specific PySCF config. Do not load it for reproducible runs.
        env["PYSCF_CONFIG_FILE"] = os.devnull
        with (folder / "input").open("w+b") as source:
            source.write(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("ascii"))
            source.seek(0)
            proc = subprocess.Popen(
                [python, "-I", str(script)],
                cwd=tmp,
                env=env,
                stdin=source,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.monotonic() + timeout
            progress = folder / "phase"
            last = ""
            try:
                while proc.poll() is None:
                    if cancelled.wait(0.15):
                        raise Cancelled
                    if time.monotonic() >= deadline:
                        raise QuantumError("PySCF time limit exceeded. Try a smaller basis or molecule.")
                    try:
                        key = progress.read_text("ascii")
                    except OSError:
                        continue
                    if key != last and key in {"scf", "population", "molden", "esp"}:
                        last = key
                        phase(key, {"scf": 25, "population": 80, "molden": 85, "esp": 90}[key])
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        if cancelled.is_set():
            raise Cancelled
        result = folder / "result.json"
        if not result.is_file() or proc.returncode != 0:
            raise QuantumError("PySCF could not run. Check the optional Python environment and available memory.")
        if result.stat().st_size > MAX_RESULT:
            raise QuantumError("Wavefunction exceeds the 12 MiB result limit. Reduce the basis.")
        data = json.loads(result.read_text(encoding="utf-8"))
        if "error" in data:
            raise QuantumError(data["error"])
        if not data.get("converged") or not data.get("molden") or not math.isfinite(data["energy"]):
            raise QuantumError("No converged wavefunction.")
        return data
