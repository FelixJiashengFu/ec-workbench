"""Private subprocess for PySCF. Also used to regenerate the public, synthetic examples."""

from __future__ import annotations

import base64
import json
import math
import sys
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from typing import Any


HARTREE_TO_EV = 27.211386245988


def _frontier_orbital_metrics(mo_energy: Any, mo_occ: Any, spin: int) -> dict[str, float]:
    """Compute HOMO, LUMO, and HOMO-LUMO gap in eV from PySCF orbital energies and occupations."""
    eps = mo_energy[0] if spin else mo_energy
    occ = mo_occ[0] if spin else mo_occ
    occupied = [float(e) for e, o in zip(eps, occ, strict=True) if float(o) > 1e-7 and math.isfinite(float(e))]
    virtual = [float(e) for e, o in zip(eps, occ, strict=True) if float(o) <= 1e-7 and math.isfinite(float(e))]
    if not occupied or not virtual:
        return {}
    homo_ha = max(occupied)
    lumo_ha = min(virtual)
    return {
        "homo_ev": float(homo_ha * HARTREE_TO_EV),
        "lumo_ev": float(lumo_ha * HARTREE_TO_EV),
        "gap_ev": float((lumo_ha - homo_ha) * HARTREE_TO_EV),
    }


def potential(mol: Any, density: Any) -> dict:
    """Electron + nuclear electrostatic potential in atomic units on a molecular box."""
    import numpy as np

    size = 40
    nuclei = mol.atom_coords()
    lo, hi = nuclei.min(axis=0) - 6.0, nuclei.max(axis=0) + 6.0
    axes = [np.linspace(a, b, size) for a, b in zip(lo, hi, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    values = np.zeros(len(points))
    for charge, center in zip(mol.atom_charges(), nuclei, strict=True):
        radius = np.linalg.norm(points - center, axis=1)
        if radius.min() < 1e-7:
            raise ValueError("A potential node coincides with a nucleus.")
        values += charge / radius
    batch = min(256, max(8, 2_000_000 // mol.nao_nr() ** 2))
    for start in range(0, len(points), batch):
        section = slice(start, start + batch)
        integrals = mol.intor("int1e_grids", grids=points[section])
        values[section] -= np.einsum("pij,ij->p", integrals, density)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite electrostatic potential.")
    return {
        "size": size,
        "origin": lo.tolist(),
        "steps": ((hi - lo) / (size - 1)).tolist(),
        "f32le": base64.b64encode(values.astype("<f4").tobytes()).decode("ascii"),
    }


CONVERGENCE_PROFILES = ("standard", "damped", "second_order")
MAX_TELEMETRY_EVENTS = 160


def _configure_scf(mf: Any, profile: str) -> tuple[Any, int]:
    """Apply a bounded, enumerated convergence profile to a PySCF mean-field object."""
    mf.chkfile = None
    mf.conv_tol = 1e-9
    if profile == "damped":
        mf.max_cycle = 120
        mf.damp = 0.5
        mf.level_shift = 0.2
        mf.diis_start_cycle = 2
        return mf, 120
    if profile == "second_order":
        mf.max_cycle = 80
        mf = mf.newton()
        mf.chkfile = None
        mf.conv_tol = 1e-9
        mf.max_cycle = 80
        return mf, 80
    mf.max_cycle = 80
    return mf, 80


def calculate(
    req: dict[str, Any],
    progress: Callable = lambda _: None,
    probe: Callable | None = None,
    on_cycle: Callable[[dict[str, Any]], None] | None = None,
) -> dict:
    import numpy as np
    import pyscf
    from pyscf import dft, gto, lib, scf
    from pyscf.tools import molden

    lib.num_threads(2)
    profile = req.get("convergence", "standard")
    if profile not in CONVERGENCE_PROFILES:
        return {"error": "Unsupported SCF convergence profile."}
    spin = req["multiplicity"] - 1
    mol = gto.M(
        atom=[(s, (x, y, z)) for s, x, y, z in req["atoms"]],
        charge=req["charge"],
        spin=spin,
        basis=req["basis"],
        verbose=0,
        unit="Angstrom",
        max_memory=1200,
        symmetry=False,
    )
    if mol.nao_nr() > 400 or max(mol.nelec) >= mol.nao_nr():
        return {"error": "Choose a basis with room for virtual orbitals and at most 400 AOs."}
    method = req["method"]
    if method == "HF":
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
        model = "UHF" if spin else "RHF"
    else:
        mf = dft.UKS(mol) if spin else dft.RKS(mol)
        mf.xc = method
        mf.grids.level = 2
        model = "UKS" if spin else "RKS"
    mf, max_cycle = _configure_scf(mf, profile)

    scf_state: dict[str, Any] = {
        "cycles": 0,
        "energy": None,
        "delta_e": None,
        "emitted": 0,
    }

    def _on_scf_cycle(envs: dict[str, Any]) -> None:
        raw_cycle = envs.get("cycle")
        if isinstance(raw_cycle, int) and not isinstance(raw_cycle, bool):
            cycle_num = max(scf_state["cycles"] + 1, raw_cycle + 1)
        else:
            cycle_num = scf_state["cycles"] + 1
        raw_e = envs.get("e_tot")
        e_val = float(raw_e) if isinstance(raw_e, (int, float)) and not isinstance(raw_e, bool) and math.isfinite(raw_e) else None
        prev_e = scf_state["energy"]
        delta_e = (e_val - prev_e) if (e_val is not None and prev_e is not None and math.isfinite(e_val - prev_e)) else None
        scf_state["cycles"] = cycle_num
        if e_val is not None:
            scf_state["energy"] = e_val
        if delta_e is not None:
            scf_state["delta_e"] = delta_e
        if on_cycle is not None and scf_state["emitted"] < MAX_TELEMETRY_EVENTS:
            scf_state["emitted"] += 1
            event: dict[str, Any] = {
                "cycle": cycle_num,
                "max_cycle": max_cycle,
            }
            if e_val is not None:
                event["energy"] = e_val
            if delta_e is not None:
                event["delta_e"] = delta_e
            on_cycle(event)

    mf.callback = _on_scf_cycle
    progress("scf")
    energy = float(mf.kernel())
    elapsed_cycles = int(getattr(mf, "cycles", 0) or scf_state["cycles"])
    final_energy = energy if math.isfinite(energy) else scf_state["energy"]
    last_delta = scf_state["delta_e"]
    if not mf.converged or not math.isfinite(energy):
        diagnostics: dict[str, Any] = {
            "reason": "scf_not_converged",
            "cycles": elapsed_cycles,
            "max_cycle": max_cycle,
            "convergence": profile,
            "energy": final_energy if final_energy is not None and math.isfinite(final_energy) else None,
            "delta_e": last_delta if last_delta is not None and math.isfinite(last_delta) else None,
        }
        parts = [f"SCF did not converge after {elapsed_cycles}/{max_cycle} cycles"]
        if diagnostics["energy"] is not None:
            parts.append(f"E = {diagnostics['energy']:.8f} Eh")
        if diagnostics["delta_e"] is not None:
            parts.append(f"ΔE = {diagnostics['delta_e']:+.2e} Eh")
        return {
            "error": " (".join([parts[0], ", ".join(parts[1:])]) + "). Recheck the geometry, charge, spin and basis, or retry with a damped or second-order SCF preset."
            if len(parts) > 1
            else parts[0] + ". Recheck the geometry, charge, spin and basis, or retry with a damped or second-order SCF preset.",
            "diagnostics": diagnostics,
        }

    progress("population")
    overlap = mf.get_ovlp()
    dm = mf.make_rdm1()
    total = dm.sum(axis=0) if spin else dm
    ds = total @ overlap
    # Mayer B_AB = sum_{μ∈A,ν∈B} [(PS)_μν(PS)_νμ + (RS)_μν(RS)_νμ].
    # P is the total density, R the alpha-minus-beta density (zero for closed shell).
    pairs = ds * ds.T
    if spin:
        rs = (dm[0] - dm[1]) @ overlap
        pairs += rs * rs.T
    eig, vec = np.linalg.eigh(overlap)
    if eig.min() <= 1e-10:
        return {"error": "Linearly dependent basis. Check the geometry or choose a smaller basis."}
    root = (vec * np.sqrt(eig)) @ vec.T
    lowdin = np.diag(root @ total @ root)
    slices = [slice(start, end) for _, _, start, end in mol.aoslice_by_atom()]
    charges, bonds = [], []
    for i, a in enumerate(slices):
        z = mol.atom_charge(i)
        charges.append([float(z - ds.diagonal()[a].sum()), float(z - lowdin[a].sum())])
        for j, b in enumerate(slices[:i]):
            bonds.append([j, i, float(pairs[a, b].sum())])
    dipole = np.asarray(mf.dip_moment(mol, dm, unit="Debye", verbose=0))
    progress("molden")
    output = StringIO()
    molden.header(mol, output, ignore_h=False)
    for index, channel in enumerate(["Alpha", "Beta"] if spin else ["Alpha"]):
        coeff, eps, occ = (v[index] if spin else v for v in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
        molden.orbital_coeff(mol, output, coeff, spin=channel, ene=eps, occ=occ, ignore_h=False)
    if probe is not None:
        probe(mol, mf, total)
    extra = _frontier_orbital_metrics(mf.mo_energy, mf.mo_occ, spin)
    if req.get("esp"):
        progress("esp")
        extra["esp"] = potential(mol, total)
    if last_delta is not None and math.isfinite(last_delta):
        extra["delta_e"] = float(last_delta)
    return {
        **extra,
        "schema": "zao.wavelens/1",
        "name": req["name"],
        "smiles": req.get("smiles", ""),
        "program": f"PySCF {pyscf.__version__}",
        "model": model,
        "method": method,
        "basis": req["basis"],
        "convergence": profile,
        "charge": int(mol.charge),
        "multiplicity": spin + 1,
        "electrons": int(mol.nelectron),
        "s2": float(mf.spin_square()[0]) if spin else 0.0,
        "converged": True,
        "energy": energy,
        "dipole": dipole.tolist(),
        "charges": charges,
        "bonds": bonds,
        "cycles": elapsed_cycles,
        "max_cycle": max_cycle,
        "geometry": req.get("geometry", "Cartesian · Å"),
        "molden": output.getvalue(),
    }


def main() -> None:
    telemetry_path = Path("telemetry.jsonl")

    def emit_cycle(event: dict[str, Any]) -> None:
        try:
            line = json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n"
            with telemetry_path.open("a", encoding="ascii") as fh:
                fh.write(line)
                fh.flush()
        except OSError:
            pass

    try:
        data = calculate(
            json.load(sys.stdin),
            lambda stage: Path("phase").write_text(stage, encoding="ascii"),
            on_cycle=emit_cycle,
        )
        raw = json.dumps(data, ensure_ascii=True, allow_nan=False)
    except ImportError:
        raw = '{"error":"PySCF or a dependency is missing in the quantum environment."}'
    except Exception:  # noqa: BLE001 -- Never serialize input geometry, paths or a solver traceback.
        raw = '{"error":"PySCF calculation failed. Check geometry, spin, basis and available memory."}'
    Path("result.json").write_text(raw, encoding="utf-8")


if __name__ == "__main__":
    main()
