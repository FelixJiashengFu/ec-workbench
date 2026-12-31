"""Offline, weight-independent small-molecule tools for the workbench.

RDKit's native file parsers and substructure search can spend a long time in a
single call. Requests execute in isolated, time-limited warm worker processes
managed by a bounded pool. No molecule data goes into process arguments, shared
files, upstream services or logs.
"""

from __future__ import annotations

import atexit
from pathlib import Path
import subprocess
import sys
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from app.studio_worker import (
    FORMATS,
    MAX_ATOMS,
    MAX_ROWS,
    MAX_SMILES,
    MAX_UPLOAD,
    SEED,
    InputError,
    _STATUS_INPUT_ERROR,
    _STATUS_OK,
    _analyze,
    _check_mol,
    _conformers,
    _draw,
    _match,
    _drawing,
    _export,
    _import,
    _largest_fragment,
    _pains,
    _parse,
    _preflight,
    _properties,
    _standardize,
    _unspecified,
    _worker,
    read_response,
    write_request,
)

_TIMEOUT = 25
_MAX_WORKERS = 2
_SLOTS = threading.BoundedSemaphore(_MAX_WORKERS)
_REPO_ROOT = Path(__file__).resolve().parents[1]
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


class InspectionRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES)
    ph_min: float = Field(default=6.4, ge=0, le=14, strict=True)
    ph_max: float = Field(default=8.4, ge=0, le=14, strict=True)


class DrawRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES)
    smarts: str | None = Field(default=None, max_length=256)


class MatchRequest(Batch):
    smarts: str = Field(min_length=1, max_length=256)


class PreflightRequest(Batch):
    basis: Literal["sto-3g", "6-31g*", "def2-svp"] = "6-31g*"


class StandardizeRequest(Batch):
    strip_salts: bool = True
    neutralize: bool = True


class _WorkerError(RuntimeError):
    """Raised when a worker subprocess exits unexpectedly or breaks its pipe."""


class _WorkerProcess:
    """Single persistent ``python -m app.studio_worker`` subprocess."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        self.proc = proc
        self._close_lock = threading.Lock()
        self._closed = False

    @classmethod
    def spawn(cls) -> _WorkerProcess:
        proc = subprocess.Popen(
            [sys.executable, "-m", "app.studio_worker"],
            cwd=_REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return cls(proc)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def is_alive(self) -> bool:
        return not self._closed and self.proc.poll() is None

    def terminate_and_kill(self) -> None:
        with self._close_lock:
            self._closed = True
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
            self._close_pipes_locked()
            try:
                self.proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def close(self) -> None:
        with self._close_lock:
            self._closed = True
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
            if self.proc.poll() is None:
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        self.proc.terminate()
                    except OSError:
                        pass
                    try:
                        self.proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        try:
                            self.proc.kill()
                        except OSError:
                            pass
                        try:
                            self.proc.wait(timeout=1)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
            self._close_pipes_locked()

    def _close_pipes_locked(self) -> None:
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def execute(self, operation: str, body: bytes, timeout: float) -> tuple[int, bytes]:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise _WorkerError("Worker pipes are unavailable.")
        state_lock = threading.Lock()
        done = threading.Event()
        timed_out = threading.Event()

        def _on_timeout() -> None:
            with state_lock:
                if done.is_set():
                    return
                timed_out.set()
            self.terminate_and_kill()

        timer = threading.Timer(timeout, _on_timeout)
        timer.daemon = True
        timer.start()
        try:
            write_request(self.proc.stdin, operation, body)
            response = read_response(self.proc.stdout)
        except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
            if timed_out.is_set():
                raise TimeoutError("Chemistry worker timed out.") from exc
            raise _WorkerError("Chemistry worker pipe failed.") from exc
        finally:
            with state_lock:
                done.set()
            timer.cancel()

        if timed_out.is_set():
            raise TimeoutError("Chemistry worker timed out.")
        if response is None:
            raise _WorkerError("Chemistry worker exited without responding.")
        return response


class _WorkerPool:
    """Thread-safe pool of up to two warm chemistry worker processes."""

    def __init__(self, max_workers: int = _MAX_WORKERS) -> None:
        self._max_workers = max_workers
        self._lock = threading.Lock()
        self._idle: list[_WorkerProcess] = []
        self._active: set[_WorkerProcess] = set()

    def _acquire(self) -> _WorkerProcess:
        dead: list[_WorkerProcess] = []
        worker: _WorkerProcess | None = None
        with self._lock:
            while self._idle:
                candidate = self._idle.pop()
                if candidate.is_alive():
                    worker = candidate
                    self._active.add(worker)
                    break
                dead.append(candidate)
        for stale in dead:
            stale.close()
        if worker is not None:
            return worker
        worker = _WorkerProcess.spawn()
        with self._lock:
            self._active.add(worker)
        return worker

    def _release(self, worker: _WorkerProcess) -> None:
        discard = False
        with self._lock:
            self._active.discard(worker)
            if len(self._idle) < self._max_workers and worker.is_alive():
                self._idle.append(worker)
            else:
                discard = True
        if discard:
            worker.close()

    def _discard(self, worker: _WorkerProcess) -> None:
        with self._lock:
            self._active.discard(worker)
        worker.terminate_and_kill()

    def request(self, operation: str, body: bytes, timeout: float) -> tuple[int, bytes]:
        worker = self._acquire()
        keep = False
        try:
            response = worker.execute(operation, body, timeout)
            keep = worker.is_alive()
            return response
        finally:
            if keep:
                self._release(worker)
            else:
                self._discard(worker)

    def shutdown(self) -> None:
        with self._lock:
            workers = list(self._idle) + list(self._active)
            self._idle.clear()
            self._active.clear()
        for worker in workers:
            worker.close()


_POOL = _WorkerPool(_MAX_WORKERS)
atexit.register(_POOL.shutdown)


def _run(operation: str, body: bytes, media_type: str = "application/json") -> Response:
    if not _SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Molecular studio is busy. Please try again shortly.")
    try:
        status, payload = _POOL.request(operation, body, timeout=_TIMEOUT)
    except TimeoutError as exc:
        raise HTTPException(408, "Calculation timed out. Simplify the query or reduce the batch size.") from exc
    except _WorkerError as exc:
        raise HTTPException(500, "Chemistry worker stopped. Check the input and RDKit installation.") from exc
    except OSError as exc:
        raise HTTPException(503, "Cannot start the chemistry worker.") from exc
    finally:
        _SLOTS.release()
    if status == _STATUS_INPUT_ERROR and payload:
        raise HTTPException(422, payload.decode("utf-8", errors="replace")[:300])
    if status != _STATUS_OK or not payload:
        raise HTTPException(500, "Chemistry worker stopped. Check the input and RDKit installation.")
    return Response(payload, media_type=media_type, headers={"Cache-Control": "no-store"})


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


@router.post("/inspect")
def inspect_chemistry(request: InspectionRequest) -> Response:
    """Return neutral isotope peaks and candidate protonation states for one structure."""
    if request.ph_min > request.ph_max:
        raise HTTPException(422, "Minimum pH must not exceed maximum pH.")
    return _run("inspect", request.model_dump_json().encode())


@router.post("/preflight")
def preflight(request: PreflightRequest) -> Response:
    return _run("preflight", request.model_dump_json().encode())


@router.post("/largest-fragment")
def largest_fragment(request: Batch) -> Response:
    return _run("largest_fragment", request.model_dump_json().encode())


@router.post("/standardize")
def standardize(request: StandardizeRequest) -> Response:
    return _run("standardize", request.model_dump_json().encode())


@router.post("/export")
def export_sdf(request: Batch) -> Response:
    response = _run("export", request.model_dump_json().encode(), "chemical/x-mdl-sdfile")
    response.headers["Content-Disposition"] = 'attachment; filename="zao-structures.sdf"'
    return response


@router.post("/import")
def import_file(file: UploadFile, truncate: bool = False) -> Response:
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
    return _run(f"{suffix}:truncate" if truncate else suffix, data)
