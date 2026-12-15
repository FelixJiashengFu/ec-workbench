"""Recreate the small public WaveLens examples and independent pointwise AO checks.

Run with the optional PySCF interpreter, e.g. .venv-wavelens/bin/python scripts/wavelens_examples.py.
These are illustrative input coordinates in Å, not experimental or optimized structures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.quantum import validate_geometry
from app.quantum_worker import calculate

DEST = ROOT / "app/static/wavelens/samples"
EXAMPLES = {
    "butadiene": (
        "1,3-Butadiene",
        "C=CC=C",
        1,
        [
            ["C", -1.847, -0.162, 0],
            ["C", -0.604, 0.338, 0],
            ["C", 0.604, -0.338, 0],
            ["C", 1.847, 0.162, 0],
            ["H", -2.717, 0.480, 0],
            ["H", -2.010, -1.232, 0],
            ["H", -0.500, 1.414, 0],
            ["H", 0.500, -1.414, 0],
            ["H", 2.010, 1.232, 0],
            ["H", 2.717, -0.480, 0],
        ],
    ),
    "formaldehyde": (
        "Formaldehyde",
        "C=O",
        1,
        [
            ["C", -0.600, 0, 0],
            ["O", 0.608, 0, 0],
            ["H", -1.181, 0.936, 0],
            ["H", -1.181, -0.936, 0],
        ],
    ),
    "pyridine": (
        "Pyridine",
        "n1ccccc1",
        1,
        [
            ["N", 1.366, 0, 0],
            ["C", 0.697, 1.153, 0],
            ["C", -0.690, 1.204, 0],
            ["C", -1.394, 0, 0],
            ["C", -0.690, -1.204, 0],
            ["C", 0.697, -1.153, 0],
            ["H", 1.278, 2.073, 0],
            ["H", -1.194, 2.165, 0],
            ["H", -2.478, 0, 0],
            ["H", -1.194, -2.165, 0],
            ["H", 1.278, -2.073, 0],
        ],
    ),
    "water": (
        "Water",
        "O",
        1,
        [
            ["O", 0, 0, 0],
            ["H", -0.75695, 0.58588, 0],
            ["H", 0.75695, 0.58588, 0],
        ],
    ),
    "oxygen": ("Triplet oxygen", "[O][O]", 3, [["O", -0.604, 0, 0], ["O", 0.604, 0, 0]]),
}


def generate(key: str) -> None:
    import numpy as np

    name, smiles, multiplicity, atoms = EXAMPLES[key]
    request = {"atoms": atoms, "charge": 0, "multiplicity": multiplicity, "method": "PBE0", "basis": "6-31g*"}
    validate_geometry(**request)
    reference = {}

    def probe(mol, mf, density) -> None:
        # Sample off-axis points near *every* nucleus so angular functions and phases are exercised.
        points = np.vstack([mol.atom_coords() + delta for delta in ([0.33, 0.12, 0.86], [-1.3, 1.1, -0.75])])
        ao = mol.eval_gto("GTOval_sph", points)
        reference["points"] = points.tolist()
        reference["density"] = np.einsum("pi,ij,pj->p", ao, density, ao).tolist()
        reference["orbitals"] = []
        lo, hi = mol.atom_coords().min(axis=0) - 6, mol.atom_coords().max(axis=0) + 6
        reference["esp"] = []
        for index in [[0, 3, 4], [15, 12, 29], [24, 22, 15], [38, 39, 37]]:
            r = lo + (hi - lo) * np.asarray(index) / 39
            with mol.with_rinv_origin(r):
                nuclear = np.sum(mol.atom_charges() / np.linalg.norm(mol.atom_coords() - r, axis=1))
                esp = nuclear - np.einsum("ij,ij", mol.intor("int1e_rinv"), density)
            reference["esp"].append([index, float(esp)])
        for c, n in enumerate(mol.nelec if mol.spin else [mol.nelec[0]]):
            for i in (n - 1, n):
                coeff = mf.mo_coeff[c] if mol.spin else mf.mo_coeff
                reference["orbitals"].append([c, i, (ao @ coeff[:, i]).tolist()])

    result = calculate(
        {**request, "name": name, "smiles": smiles, "geometry": "Illustrative XYZ / Å", "esp": True}, probe=probe
    )
    if not result.get("converged"):
        raise RuntimeError(result)
    for path, value in [(DEST / f"{key}.json", result), (ROOT / f"tests/wavelens/{key}.ref.json", reference)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{name:<20} {result['energy']:.10f} Eh    <S²> = {result['s2']:.6f}", flush=True)


def rhf_references() -> None:
    """Independent all-electron PySCF baselines for the browser solver."""
    import numpy as np
    from pyscf import gto, scf

    reference = {}
    extras = {
        "dihydrogen": ("", "", 1, [["H", 0, 0, 0], ["H", 0.74, 0, 0]]),
        "methane": (
            "",
            "",
            1,
            [
                ["C", 0, 0, 0],
                ["H", 0.629, 0.629, 0.629],
                ["H", 0.629, -0.629, -0.629],
                ["H", -0.629, 0.629, -0.629],
                ["H", -0.629, -0.629, 0.629],
            ],
        ),
        "hydrogen-fluoride": ("", "", 1, [["H", -0.27, 0.222, 0.01], ["F", 0.41, 0.21, -0.62]]),
        "ammonium": (
            "",
            "",
            1,
            [
                ["N", 0, 0, 0],
                ["H", 0.6, 0.6, 0.6],
                ["H", 0.6, -0.6, -0.6],
                ["H", -0.6, 0.6, -0.6],
                ["H", -0.6, -0.6, 0.6],
            ],
        ),
    }
    for name, (_, _, multiplicity, atoms) in (EXAMPLES | extras).items():
        if multiplicity != 1:
            continue
        mol = gto.M(atom=[(a[0], a[1:]) for a in atoms], basis="sto-3g", charge=int(name == "ammonium"), verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise RuntimeError(name)
        reference[name] = {
            "atoms": [
                {"z": int(z), "r": r.tolist()} for z, r in zip(mol.atom_charges(), mol.atom_coords(), strict=True)
            ],
            "multiplicity": 1,
            "charge": mol.charge,
            "energy": float(mf.e_tot),
            "h": float(mf.mo_energy[mol.nelec[0] - 1]),
            "l": float(mf.mo_energy[mol.nelec[0]]),
            "mu": float(np.linalg.norm(mf.dip_moment(verbose=0))),
            "q": mf.mulliken_pop(verbose=0)[1].tolist(),
        }
    (ROOT / "tests/wavelens/rhf.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="ascii")


if __name__ == "__main__":
    rhf_references()
    for sample in EXAMPLES:
        generate(sample)
