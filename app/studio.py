"""Offline, weight-independent small-molecule tools for the workbench.

RDKit's native file parsers and substructure search can spend a long time in a
single call. Each request gets a short-lived, time-limited worker. No molecule
data goes into process arguments, shared files, upstream services or logs.
"""

from __future__ import annotations

import io
import json
import math
import re
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

MAX_ROWS = 200
MAX_ATOMS = 128
MAX_SMILES = 2048
MAX_UPLOAD = 5 * 1024 * 1024
FORMATS = {".mol", ".sd", ".sdf", ".inchi", ".selfies"}
SEED = 0x5A0
_TIMEOUT = 25
_SLOTS = threading.BoundedSemaphore(2)
router = APIRouter(prefix="/api/studio", tags=["Molecular studio"])


class Molecule(BaseModel):
    name: str = Field(default="", max_length=256)
    smiles: str = Field(max_length=MAX_SMILES)


class Batch(BaseModel):
    molecules: list[Molecule] = Field(min_length=1, max_length=MAX_ROWS)


class Analysis(Batch):
    query: str | None = Field(default=None, max_length=MAX_SMILES)
    smarts: str | None = Field(default=None, max_length=256)
    draw: bool = True
    fingerprints: bool = False


class ConformerRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES)
    count: int = Field(default=4, ge=1, le=8, strict=True)


class DrawRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES)
    smarts: str | None = Field(default=None, max_length=256)


class MatchRequest(Batch):
    smarts: str = Field(min_length=1, max_length=256)


def _run(operation: str, body: bytes, media_type: str = "application/json") -> Response:
    if not _SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Molecular studio is busy. Please try again shortly.")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "app.studio", operation],
            cwd=Path(__file__).resolve().parents[1],
            input=body, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(408, "Calculation timed out. Simplify the query or reduce the batch size.") from exc
    except OSError as exc:
        raise HTTPException(503, "Cannot start the chemistry worker.") from exc
    finally:
        _SLOTS.release()
    if result.returncode == 2 and result.stdout:
        raise HTTPException(422, result.stdout.decode("utf-8", errors="replace")[:300])
    if result.returncode or not result.stdout:
        raise HTTPException(500, "Chemistry worker stopped. Check the input and RDKit installation.")
    return Response(result.stdout, media_type=media_type, headers={"Cache-Control": "no-store"})


@router.post("/analyze")
def analyze(request: Analysis) -> Response:
    return _run("analyze", request.model_dump_json().encode())


@router.post("/draw")
def draw(request: DrawRequest) -> Response:
    return _run("draw", request.model_dump_json().encode())


@router.post("/match")
def match(request: MatchRequest) -> Response:
    return _run("match", request.model_dump_json().encode())


@router.post("/conformers")
def conformers(request: ConformerRequest) -> Response:
    return _run("conformers", request.model_dump_json().encode())


@router.post("/export")
def export_sdf(request: Batch) -> Response:
    response = _run("export", request.model_dump_json().encode(), "chemical/x-mdl-sdfile")
    response.headers["Content-Disposition"] = 'attachment; filename="zao-structures.sdf"'
    return response


@router.post("/import")
def import_file(file: UploadFile) -> Response:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(415, "Choose a MOL, SDF, SD, InChI or SELFIES file.")
    if file.size is not None and file.size > MAX_UPLOAD:
        raise HTTPException(413, "The structure file exceeds 5 MiB.")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The structure file exceeds 5 MiB.")
    if not data.strip():
        raise HTTPException(400, "The structure file is empty.")
    return _run(suffix, data)


class InputError(ValueError):
    """Safe validation messages that may be returned to the client."""


def _check_mol(mol: Any) -> Any:
    if mol is None or not mol.GetNumAtoms():
        raise InputError("Could not parse the structure.")
    if mol.GetNumAtoms() > MAX_ATOMS:
        raise InputError(f"Structure exceeds {MAX_ATOMS} atoms.")
    if any(atom.GetAtomicNum() == 0 or atom.HasQuery() for atom in mol.GetAtoms()) or any(
        bond.HasQuery() for bond in mol.GetBonds()
    ):
        raise InputError("Use a concrete molecule without dummy atoms or queries.")
    return mol


def _parse(smiles: str) -> Any:
    from rdkit import Chem

    if not smiles or not smiles.isascii() or not smiles.isprintable() or " " in smiles:
        raise InputError("Expected one SMILES without a name or whitespace.")
    params = Chem.SmilesParserParams()
    params.parseName = params.allowCXSMILES = False
    return _check_mol(Chem.MolFromSmiles(smiles, params))


def _unspecified(mol: Any) -> int:
    from rdkit import Chem

    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, includeCIP=False, useLegacyImplementation=False)
    return sum(label == "?" for _, label in centers)


@lru_cache(maxsize=1)
def _pains():
    from rdkit.Chem.rdfiltercatalog import FilterCatalog, FilterCatalogParams

    return FilterCatalog(FilterCatalogParams.FilterCatalogs.PAINS)


def _properties(mol: Any) -> dict:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED, inchi, rdMolDescriptors as rdmd
    from rdkit.Chem.Scaffolds import MurckoScaffold

    # Do not strip salts or standardize tautomers. All descriptors refer to
    # exactly the submitted molecule, including any counterions and isotopes.
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hba, hbd = rdmd.CalcNumHBA(mol), rdmd.CalcNumHBD(mol)
    try:
        identifier = inchi.MolToInchi(mol) if inchi.INCHI_AVAILABLE else ""
        key = inchi.InchiToInchiKey(identifier) if identifier else ""
    except inchi.InchiReadWriteError:
        identifier = key = ""
    return {
        "canonical": Chem.MolToSmiles(mol, isomericSmiles=True),
        "formula": rdmd.CalcMolFormula(mol),
        "inchi": identifier,
        "inchikey": key or "",
        "mw": mw, "exact_mass": rdmd.CalcExactMolWt(mol), "logp": logp, "tpsa": rdmd.CalcTPSA(mol),
        "hbd": hbd, "hba": hba, "rotors": rdmd.CalcNumRotatableBonds(mol, rdmd.NumRotatableBondsOptions.Strict),
        "qed": QED.qed(mol), "fsp3": rdmd.CalcFractionCSP3(mol), "charge": Chem.GetFormalCharge(mol),
        "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True),
        "heavy_atoms": mol.GetNumHeavyAtoms(), "unspecified_stereo": _unspecified(mol),
        "alerts": [entry.GetDescription() for entry in _pains().GetMatches(mol)],
        "lipinski_violations": sum((mw > 500, logp > 5, hbd > 5, hba > 10)),
    }


def _drawing(mol: Any, pattern: Any, atoms: tuple) -> str:
    from rdkit.Chem.Draw import rdMolDraw2D

    bonds = []
    if atoms:
        for bond in pattern.GetBonds():
            start = atoms[bond.GetBeginAtomIdx()]
            end = atoms[bond.GetEndAtomIdx()]
            bonds.append(mol.GetBondBetweenAtoms(start, end).GetIdx())
    drawer = rdMolDraw2D.MolDraw2DSVG(320, 190)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=list(atoms), highlightBonds=bonds)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _parse_smarts(smarts: str | None) -> Any:
    from rdkit import Chem

    if not smarts:
        return None
    if not smarts.isascii() or not smarts.isprintable() or " " in smarts:
        raise InputError("Expected a single SMARTS query.")
    params = Chem.SmartsParserParams()
    params.parseName = params.allowCXSMILES = False
    pattern = Chem.MolFromSmarts(smarts, params)
    if pattern is None or not 1 <= pattern.GetNumAtoms() <= 64:
        raise InputError("Invalid SMARTS or more than 64 query atoms.")
    return pattern


def _draw(request: DrawRequest) -> dict:
    mol = _parse(request.smiles)
    pattern = _parse_smarts(request.smarts)
    atoms = mol.GetSubstructMatch(pattern, useChirality=True) if pattern is not None else ()
    return {
        "svg": _drawing(mol, pattern, atoms),
        "match": bool(atoms) if pattern is not None else None,
        "matched_atoms": list(atoms),
    }


def _match(request: MatchRequest) -> dict:
    pattern = _parse_smarts(request.smarts)
    rows = []
    for index, item in enumerate(request.molecules):
        match_value = None
        matched_atoms: list[int] = []
        try:
            mol = _parse(item.smiles)
            atoms = mol.GetSubstructMatch(pattern, useChirality=True)
            match_value = bool(atoms)
            matched_atoms = list(atoms)
        except (InputError, ValueError, RuntimeError, OverflowError):
            pass
        rows.append({"index": index, "match": match_value, "matched_atoms": matched_atoms})
    return {"rows": rows}


def _analyze(request: Analysis) -> dict:
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    reference = None
    if request.query:
        try:
            reference = generator.GetFingerprint(_parse(request.query))
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise InputError("Invalid similarity reference SMILES.") from exc
    pattern = _parse_smarts(request.smarts)

    rows = []
    first: dict[str, int] = {}
    for index, item in enumerate(request.molecules):
        row = dict(index=index, name=item.name, smiles=item.smiles, valid=False)
        try:
            mol = _parse(item.smiles)
            props = _properties(mol)
            atoms = mol.GetSubstructMatch(pattern, useChirality=True) if pattern is not None else ()
            similarity = None
            if reference is not None or request.fingerprints:
                fp = generator.GetFingerprint(mol)
                if request.fingerprints:
                    props["bits"] = list(fp.GetOnBits())
                if reference is not None:
                    similarity = DataStructs.TanimotoSimilarity(reference, fp)
            canonical = props["canonical"]
            row.update(
                props, valid=True, similarity=similarity,
                match=bool(atoms) if pattern is not None else None, matched_atoms=list(atoms),
                svg=_drawing(mol, pattern, atoms) if request.draw else "",
                duplicate_of=first.get(canonical),
            )
            first.setdefault(canonical, index)
        except InputError as exc:
            row["error"] = str(exc)
        except (ValueError, RuntimeError, OverflowError):
            row["error"] = "RDKit could not process this molecule."
        rows.append(row)
    return {"rows": rows}


def _conformers(request: ConformerRequest) -> dict:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    source = _parse(request.smiles)
    if len(Chem.GetMolFrags(source)) != 1:
        raise InputError("Choose one connected component for 3D generation.")
    mol = Chem.AddHs(source)
    if mol.GetNumAtoms() > 120:
        raise InputError("3D generation supports up to 120 atoms including hydrogen.")
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    params.numThreads = 1
    params.maxIterations = 100
    params.pruneRmsThresh = 0.25
    params.onlyHeavyAtomsForRMS = True
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=request.count, params=params)
    if not ids:
        raise InputError("ETKDGv3 could not embed this structure.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        method = "MMFF94s"
        fitted = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500, mmffVariant=method)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        method = "UFF"
        fitted = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
    else:
        raise InputError("Neither MMFF94s nor UFF covers all atoms in this structure.")
    results = [
        {"molblock": Chem.MolToMolBlock(mol, confId=cid), "energy": energy, "converged": flag == 0}
        for cid, (flag, energy) in zip(ids, fitted, strict=True) if flag >= 0 and math.isfinite(energy)
    ]
    if not results:
        raise InputError("No finite conformer energies were obtained.")
    results.sort(key=lambda row: row["energy"])
    for result in results:
        result["relative_energy"] = result["energy"] - results[0]["energy"]
    return {
        "method": method, "energy_unit": "kcal/mol", "seed": SEED, "canonical": Chem.MolToSmiles(source),
        "unspecified_stereo": _unspecified(source), "conformers": results,
    }


def _export(request: Batch) -> str:
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    records = []
    for n, item in enumerate(request.molecules, 1):
        title = item.name.strip() or f"Mol_{n}"
        if not title.isprintable() or "$$$$" in title:
            raise InputError(f"Record {n} has an invalid SDF title.")
        try:
            mol = _parse(item.smiles)
            rdDepictor.Compute2DCoords(mol)
            mol.SetProp("_Name", title)
            props = _properties(mol)
            for key, value in props.items():
                tag = "SMILES" if key == "canonical" else key.upper()
                if key == "alerts":
                    value = "; ".join(value)
                if value != "":
                    mol.SetProp(tag, str(value))
            records.append(Chem.SDWriter.GetText(mol))
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise InputError(f"Cannot export record {n}. Check its SMILES.") from exc
    return "".join(records)


def _import(data: bytes, suffix: str) -> dict:
    from rdkit import Chem
    from rdkit.Chem import inchi

    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        raise InputError("Use a UTF-8 structure file.") from exc
    if "\0" in text:
        raise InputError("The structure file contains binary data.")
    lines = suffix in {".selfies", ".inchi"}
    if lines:
        records = []
        for line in io.StringIO(text):
            if line.strip() and not line.lstrip().startswith("#"):
                records.append(line.strip())
                if len(records) > MAX_ROWS:
                    break
    else:
        # Keep the title line even when empty. Splitting records before RDKit
        # parsing lets the next valid record survive a malformed mol block.
        records = re.split(r"(?m)^\$\$\$\$[ \t]*(?:\n|$)", text, maxsplit=MAX_ROWS + 1)
        if records and not records[-1].strip():
            records.pop()
        if suffix == ".mol" and len(records) > 1:
            raise InputError("A MOL file must contain only one record. Use SDF for multiple records.")
    if len(records) > MAX_ROWS:
        raise InputError(f"Import up to {MAX_ROWS} records at a time.")
    if suffix == ".inchi" and not inchi.INCHI_AVAILABLE:
        raise InputError("This RDKit build lacks InChI support.")
    if suffix == ".selfies":
        try:
            import selfies
        except ImportError as exc:
            raise InputError("Install the selfies package to read this file.") from exc

    molecules, warnings = [], []
    for n, record in enumerate(records, 1):
        try:
            if lines:
                code, *rest = record.split(maxsplit=1)
                title = rest[0] if rest else ""
                if len(code) > 8192:
                    raise InputError("Structure too long.")
                if suffix == ".inchi":
                    mol = inchi.MolFromInchi(code) if code.startswith("InChI=") else None
                else:
                    if "".join(selfies.split_selfies(code)) != code:
                        raise InputError("Invalid SELFIES.")
                    try:
                        mol = _parse(selfies.decoder(code))
                    except selfies.DecoderError as exc:
                        raise InputError("Invalid SELFIES.") from exc
            else:
                mol = Chem.MolFromMolBlock(record, strictParsing=True)
                title = record.partition("\n")[0].strip()
            canonical = Chem.MolToSmiles(_check_mol(mol), isomericSmiles=True)
            if len(canonical) > MAX_SMILES:
                raise InputError("SMILES too long.")
            if not title.isprintable() or len(title) > 256 or "$$$$" in title:
                warnings.append(f"Record {n} has an invalid name. A default name was used.")
                title = ""
            molecules.append({"name": title or f"Mol_{n}", "smiles": canonical})
        except (ValueError, RuntimeError, OverflowError, IndexError, KeyError, inchi.InchiReadWriteError):
            warnings.append(f"Record {n} could not be read as a small molecule.")
    if not molecules:
        raise InputError("No valid molecules were found in the file.")
    return {"molecules": molecules, "warnings": warnings}


def _worker(operation: str, data: bytes) -> bytes:
    if operation == "analyze":
        result = _analyze(Analysis.model_validate_json(data))
    elif operation == "draw":
        result = _draw(DrawRequest.model_validate_json(data))
    elif operation == "match":
        result = _match(MatchRequest.model_validate_json(data))
    elif operation == "conformers":
        result = _conformers(ConformerRequest.model_validate_json(data))
    elif operation == "export":
        return _export(Batch.model_validate_json(data)).encode()
    elif operation in FORMATS:
        result = _import(data, operation)
    else:
        raise InputError("Unknown structure operation.")
    return json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


if __name__ == "__main__":
    try:
        sys.stdout.buffer.write(_worker(sys.argv[1], sys.stdin.buffer.read()))
    except InputError as exc:
        sys.stdout.buffer.write(str(exc).encode())
        sys.exit(2)
    except (ValueError, RuntimeError, OverflowError):
        sys.stdout.buffer.write(b"Could not process this structure. Check your input.")
        sys.exit(2)
