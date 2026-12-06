"""FastAPI backend serving REST endpoints for Modules 1–5, End-to-End Pipeline, Claude Agent, and Web UI."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
import inspect
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any, Iterator, Literal
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from core.bionemo_client import BioNeMoClient
from core.claude_agent import ClaudeScientistAgent
from core.executor import check_capabilities
from core.models import (
    ADMEResult,
    AgentChatRequest,
    AgentChatResponse,
    BiologicsRequest,
    DockingPose,
    ExecutionMode,
    FreeEnergyResult,
    GeneratedMolecule,
    GenerationMode,
    Interaction2DRequest,
    MDSimulationResult,
    PharmacophoreRequest,
    PipelineReport,
    PipelineRequest,
    PocketDetectRequest,
    TargetConfig,
    TargetUploadRequest,
    VirtualScreenRequest,
)
from core.pipeline import DrugDiscoveryPipeline, PipelineCancelledError
from core.report_export import generate_html_report, generate_pymol_script
from modules.biologics import analyze_biologic_sequence, simulate_point_mutations
from modules.chem_utils import DATA_TARGETS_DIR
from modules.docking import run_docking_suite
from modules.external_fetch import fetch_alphafold_pdb, fetch_pubchem_smiles, fetch_rcsb_pdb
from modules.free_energy import FreeEnergyCalculator
from modules.generative import SkeletonGenerator
from modules.md_simulation import MDSimulator
from modules.pharmacophore import (
    analyze_2d_interactions,
    extract_pharmacophore,
    extract_receptor_pharmacophore,
    screen_pharmacophore,
)
from modules.pocket_detection import detect_binding_pockets
from modules.prep import prepare_ligand, prepare_receptor, smiles_to_svg
from modules.sar_mmp import (
    analyze_matched_molecular_pairs,
    analyze_rgroup_decomposition,
    compute_enrichment_metrics,
    recompute_mpo_ranking,
)
from modules.screening import ADMEScreener
from modules.validation import run_redocking_validation
from modules.virtual_screening import parse_compound_library, run_virtual_screening

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8088",
    "http://127.0.0.1:8088",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_MAX_PDB_UPLOAD_BYTES = 15 * 1024 * 1024
_MAX_STORED_JOBS = 100

_compute_semaphore = threading.Semaphore(2)
_job_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pipeline-job")
_jobs_lock = threading.Lock()
_jobs_store: OrderedDict[str, dict[str, Any]] = OrderedDict()


@contextmanager
def _acquire_compute_slot(timeout: float = 0.5) -> Iterator[None]:
    """Limit concurrent CPU-heavy jobs to protect memory-constrained containers (e.g., Railway)."""
    acquired = _compute_semaphore.acquire(timeout=timeout)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Compute queue is busy (maximum 2 concurrent heavy calculations). Please retry shortly.",
        )
    try:
        yield
    finally:
        _compute_semaphore.release()


def _serialize_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "progress_pct": job["progress_pct"],
        "message": job["message"],
        "created_at": job["created_at"],
        "result": job["result"],
        "error": job["error"],
    }


def _update_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        job = _jobs_store.get(job_id)
        if job is not None:
            job.update(fields)


def _prune_old_jobs_locked() -> None:
    while len(_jobs_store) > _MAX_STORED_JOBS:
        removable = next(
            (jid for jid, item in _jobs_store.items() if item["status"] in ("completed", "failed", "cancelled")),
            None,
        )
        if removable is None:
            break
        _jobs_store.pop(removable, None)


def _execute_pipeline_job(job_id: str, req: PipelineRequest) -> None:
    with _jobs_lock:
        job = _jobs_store.get(job_id)
        if job is None:
            return
        cancel_event: threading.Event = job["cancel_event"]

    if cancel_event.is_set():
        _update_job(job_id, status="cancelled", stage="cancelled", message="任務已取消")
        return

    acquired = False
    try:
        while not acquired:
            if cancel_event.is_set():
                _update_job(job_id, status="cancelled", stage="cancelled", message="任務已取消")
                return
            acquired = _compute_semaphore.acquire(timeout=0.25)

        if cancel_event.is_set():
            _update_job(job_id, status="cancelled", stage="cancelled", message="任務已取消")
            return

        _update_job(job_id, status="running", stage="starting", progress_pct=5, message="正在啟動 5 階段探索管線...")

        def _on_progress(stage: str, pct: int, message: str) -> None:
            _update_job(
                job_id,
                status="running",
                stage=stage,
                progress_pct=max(0, min(99, int(pct))),
                message=message,
            )

        report = _pipeline.run_pipeline(
            req,
            progress_callback=_on_progress,
            cancel_event=cancel_event,
        )
        _update_job(
            job_id,
            status="completed",
            stage="completed",
            progress_pct=100,
            message="完成：5 階段管線與 SAR 報告已產出",
            result=report.model_dump(),
            error=None,
        )
    except PipelineCancelledError:
        _update_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            message="任務已由使用者取消",
            error=None,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            stage="failed",
            message=f"管線執行失敗：{exc}",
            error=str(exc),
        )
    finally:
        if acquired:
            _compute_semaphore.release()


def _execute_vs_job(job_id: str, req: VirtualScreenRequest) -> None:
    with _jobs_lock:
        job = _jobs_store.get(job_id)
        if job is None:
            return
        cancel_event: threading.Event = job["cancel_event"]

    if cancel_event.is_set():
        _update_job(job_id, status="cancelled", stage="cancelled", message="虛擬篩選任務已取消")
        return

    acquired = False
    try:
        while not acquired:
            if cancel_event.is_set():
                _update_job(job_id, status="cancelled", stage="cancelled", message="虛擬篩選任務已取消")
                return
            acquired = _compute_semaphore.acquire(timeout=0.25)

        if cancel_event.is_set():
            _update_job(job_id, status="cancelled", stage="cancelled", message="虛擬篩選任務已取消")
            return

        _update_job(job_id, status="running", stage="parsing", progress_pct=15, message="正在解析化合物庫...")
        compounds: list[dict[str, str]] = []
        if req.library_text:
            compounds.extend(
                parse_compound_library(
                    content=req.library_text,
                    file_format=req.file_format,
                    max_compounds=req.max_compounds,
                )
            )
        if req.compounds:
            remaining = max(0, req.max_compounds - len(compounds))
            if remaining > 0:
                compounds.extend(req.compounds[:remaining])
        if not compounds:
            raise ValueError("No valid compounds parsed from library_text or compounds input")

        if cancel_event.is_set():
            _update_job(job_id, status="cancelled", stage="cancelled", message="虛擬篩選任務已由使用者取消")
            return

        _update_job(
            job_id,
            status="running",
            stage="screening",
            progress_pct=55,
            message=f"正在篩選 {len(compounds)} 個化合物（ADME / 藥效團 / 平行對接）...",
        )
        vs_result = run_virtual_screening(
            compounds=compounds,
            target=req.target,
            min_adme_score=req.min_adme_score,
            min_esol_logs=req.min_esol_logs,
            max_lipinski=req.max_lipinski,
            dock_top_k=req.dock_top_k,
            reference_pharmacophore_smiles=req.reference_pharmacophore_smiles,
            docking_engines=req.docking_engines,
            execution_mode=req.execution_mode,
        )
        if cancel_event.is_set():
            _update_job(job_id, status="cancelled", stage="cancelled", message="虛擬篩選任務已由使用者取消")
            return

        _update_job(
            job_id,
            status="completed",
            stage="completed",
            progress_pct=100,
            message=f"完成：已篩選 {len(compounds)} 個化合物並產出命中排序",
            result=vs_result,
            error=None,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            stage="failed",
            message=f"虛擬篩選失敗：{exc}",
            error=str(exc),
        )
    finally:
        if acquired:
            _compute_semaphore.release()

_MODULES_METADATA = [
    {"id": 1, "name": "Docking Software", "engines": ["CovDocker", "AutoDock Vina/GPU", "BioNeMo DiffDock"]},
    {"id": 2, "name": "Skeleton Generative", "engines": ["REINVENT 4", "DiffSBDD", "BioNeMo MolMIM"]},
    {"id": 3, "name": "Solubility & ADME Screening", "engines": ["ADMET-AI", "RDKit ESOL LogS"]},
    {"id": 4, "name": "MD Simulation", "engines": ["OpenMM", "GROMACS"]},
    {"id": 5, "name": "Binding Affinity & Free Energy", "engines": ["OpenFE ABFE/RBFE", "MM-GBSA/MM-PBSA"]},
    {
        "id": 6,
        "name": "Pocket Detection & 3D Pharmacophore",
        "engines": ["Blind 3D Cavity Detector", "RDKit 3D Pharmacophore", "2D Interaction Diagram"],
    },
    {
        "id": 7,
        "name": "Virtual Screening",
        "engines": ["SDF/CSV/SMI Library Parser", "Multi-Stage ADME/Pharmacophore/Docking Funnel"],
    },
    {
        "id": 8,
        "name": "Biologics & Antibody Developability",
        "engines": ["PTM Liability Scanner", "SAP Aggregation Profiler", "Developability Scorer"],
    },
]


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    if not raw:
        return list(_DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(_DEFAULT_CORS_ORIGINS)


def _sanitize_mol_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (value or "").strip()).strip("_")
    if not cleaned:
        raise ValueError("mol_id must contain alphanumeric characters")
    return cleaned[:64]


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int = 10, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_auth_rate_limiter = _SlidingWindowRateLimiter(max_requests=10, window_seconds=60.0)

app = FastAPI(
    title="Anthropic Claude + NVIDIA BioNeMo Open-Source Drug Discovery Platform",
    version="1.0.0",
    description="Unified platform integrating CovDocker, AutoDock Vina, REINVENT4/MolMIM, ADMET-AI/RDKit, OpenMM/GROMACS, and OpenFE/MM-GBSA.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def _get_access_token() -> str:
    return os.getenv("WEBUI_ACCESS_TOKEN", "").strip()


def _extract_bearer_token(request: Request | None) -> str:
    if request is None:
        return ""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return ""


def _tokens_match(candidate: str, expected: str) -> bool:
    return bool(candidate) and bool(expected) and secrets.compare_digest(
        candidate.encode("utf-8"), expected.encode("utf-8")
    )


def _apply_security_headers(response: Any) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self' https://3dmol.org; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self' https://3dmol.org; worker-src 'self' blob:; "
        "frame-ancestors 'none'",
    )


@app.middleware("http")
async def access_token_middleware(request: Request, call_next):
    token = _get_access_token()
    path = request.url.path
    if token and path.startswith("/api/") and path not in ("/api/health", "/api/auth/verify"):
        bearer = _extract_bearer_token(request)
        if not _tokens_match(bearer, token):
            resp = JSONResponse(status_code=401, content={"detail": "Unauthorized: invalid or missing access token"})
            _apply_security_headers(resp)
            return resp
    response = await call_next(request)
    _apply_security_headers(response)
    return response


@app.exception_handler(ValueError)
def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_pipeline = DrugDiscoveryPipeline()
_generator = SkeletonGenerator()
_bionemo = BioNeMoClient()
_md_sim = MDSimulator()
_fe_calc = FreeEnergyCalculator()
_claude = ClaudeScientistAgent()


class GenerateRequest(BaseModel):
    seed_smiles: str = Field(
        default="C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
        min_length=1,
        max_length=2000,
    )
    mode: GenerationMode = GenerationMode.SCAFFOLD_HOPPING
    num_candidates: int = Field(default=6, ge=1, le=25)
    preserve_warhead: bool = True
    use_bionemo_nim: bool = True

    @field_validator("seed_smiles")
    @classmethod
    def validate_seed_smiles(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("seed_smiles must not be empty")
        return text


class ScreenRequest(BaseModel):
    molecules: list[dict[str, str]] = Field(
        default_factory=lambda: [
            {"mol_id": "MOL-001", "smiles": "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1"}
        ],
        min_length=1,
        max_length=50,
    )
    adme_min_score: float = Field(default=45.0, ge=0.0, le=100.0)
    min_esol_logs: float = Field(default=-6.5, ge=-15.0, le=5.0)

    @field_validator("molecules")
    @classmethod
    def validate_molecules(cls, items: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for idx, item in enumerate(items, start=1):
            smi = str(item.get("smiles", "")).strip()
            if not smi or len(smi) > 2000:
                raise ValueError(f"molecules[{idx - 1}].smiles must be 1..2000 characters")
            raw_id = item.get("mol_id")
            mol_id = _sanitize_mol_id(str(raw_id)) if raw_id else f"MOL-{idx:03d}"
            cleaned.append({"mol_id": mol_id, "smiles": smi})
        return cleaned


class DockRequest(BaseModel):
    mol_id: str = Field(default="MOL-001", min_length=1, max_length=64)
    smiles: str = Field(
        default="C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
        min_length=1,
        max_length=2000,
    )
    target: TargetConfig = Field(default_factory=TargetConfig)
    engines: list[str] = Field(default_factory=lambda: ["CovDocker", "AutoDock-Vina"], min_length=1, max_length=5)
    execution_mode: ExecutionMode = ExecutionMode.LOCAL

    @field_validator("mol_id")
    @classmethod
    def sanitize_dock_mol_id(cls, v: str) -> str:
        return _sanitize_mol_id(v)

    @field_validator("smiles")
    @classmethod
    def validate_dock_smiles(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("smiles must not be empty")
        return text


class MDRequest(BaseModel):
    pose: DockingPose
    duration_ns: float = Field(default=50.0, ge=1.0, le=500.0)
    temperature_k: float = Field(default=310.0, ge=100.0, le=600.0)
    engine: Literal["OpenMM", "GROMACS"] = "OpenMM"
    execution_mode: ExecutionMode = ExecutionMode.LOCAL

    @field_validator("engine", mode="before")
    @classmethod
    def normalize_md_engine(cls, v: Any) -> str:
        val = str(v or "OpenMM").strip().lower()
        if val == "gromacs":
            return "GROMACS"
        if val == "openmm":
            return "OpenMM"
        return str(v)


class FetchTargetRequest(BaseModel):
    source: Literal["rcsb", "alphafold"] = "rcsb"
    identifier: str = Field(..., min_length=1, max_length=64)
    save: bool = True

    @field_validator("source", mode="before")
    @classmethod
    def normalize_source(cls, v: Any) -> str:
        return str(v or "rcsb").strip().lower()


class MolSVGRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=2000)
    width: int = Field(default=240, ge=64, le=1200)
    height: int = Field(default=160, ge=64, le=1200)
    dark_mode: bool = True


class PrepLigandRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=2000)
    ph: float = Field(default=7.4, ge=0.0, le=14.0)
    enumerate_stereoisomers: bool = False
    max_isomers: int = Field(default=8, ge=1, le=16)


class PrepReceptorRequest(BaseModel):
    pdb_id: str | None = Field(default=None, max_length=32)
    pdb_content: str | None = Field(default=None, max_length=15_000_000)
    chains: list[str] | None = None
    keep_metals: bool = True
    keep_waters_within_a: float = Field(default=0.0, ge=0.0, le=30.0)
    remove_ligands: bool = True


class RedockRequest(BaseModel):
    pdb_id: str = Field(default="6OIM", min_length=1, max_length=32)
    pdb_content: str | None = Field(default=None, max_length=15_000_000)
    ligand_resname: str | None = Field(default=None, max_length=16)
    reference_smiles: str | None = Field(default=None, max_length=2000)
    execution_mode: ExecutionMode = ExecutionMode.LOCAL


class ReceptorPharmacophoreRequest(BaseModel):
    pdb_id: str | None = Field(default="6OIM", max_length=32)
    pdb_content: str | None = Field(default=None, max_length=15_000_000)
    pocket_center: list[float] | None = None
    radius: float = Field(default=8.0, gt=0.0, le=50.0)


class SARMMPRequest(BaseModel):
    molecules: list[dict[str, Any]] = Field(..., min_length=1, max_length=200)
    core_smiles: str | None = Field(default=None, max_length=2000)
    max_pairs: int = Field(default=30, ge=1, le=200)


class MPORankRequest(BaseModel):
    leads: list[dict[str, Any]] = Field(..., min_length=1, max_length=200)
    adme_results: list[dict[str, Any]] | None = None
    weights: dict[str, float] | None = None


class EnrichmentRequest(BaseModel):
    hits: list[dict[str, Any]] = Field(..., min_length=1, max_length=1000)
    active_ids: list[str] = Field(..., min_length=1, max_length=500)


class BiologicsMutateRequest(BaseModel):
    sequence: str = Field(..., min_length=10, max_length=20000)
    mutations: list[str] = Field(..., min_length=1, max_length=50)
    name: str = Field(default="mAb-Mutant", min_length=1, max_length=120)
    is_antibody: bool = True
    light_chain_sequence: str | None = Field(default=None, max_length=20000)


class FreeEnergyRequest(BaseModel):
    pose: DockingPose
    md_result: MDSimulationResult | None = None
    execution_mode: ExecutionMode = ExecutionMode.LOCAL


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request = None) -> dict[str, Any]:
    expected = _get_access_token()
    auth_required = bool(expected)
    authenticated = (not auth_required) or _tokens_match(_extract_bearer_token(request), expected)

    if auth_required and not authenticated:
        return {
            "status": "ok",
            "platform": "Anthropic Claude + NVIDIA BioNeMo Drug Discovery Platform",
            "auth_required": True,
            "authenticated": False,
            "modules": _MODULES_METADATA,
        }

    caps = check_capabilities()
    llm_status = _claude.get_llm_status()
    return {
        "status": "ok",
        "platform": "Anthropic Claude + NVIDIA BioNeMo Drug Discovery Platform",
        "auth_required": auth_required,
        "authenticated": True,
        "bionemo_nim_configured": _bionemo.is_configured,
        "anthropic_live_configured": _claude.is_live,
        "local_llm_available": llm_status["local_llm_available"],
        "local_models": llm_status["local_models"],
        "capabilities": caps,
        "modules": _MODULES_METADATA,
    }


@app.post("/api/targets/upload")
def upload_target_pdb(req: TargetUploadRequest) -> dict[str, Any]:
    clean_id = req.pdb_id
    if not _SAFE_TARGET_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=422, detail="Invalid pdb_id format (allowed: A-Za-z0-9_-, max 32 chars)")

    raw_bytes = req.pdb_content.encode("utf-8")
    if len(raw_bytes) > _MAX_PDB_UPLOAD_BYTES:
        raise HTTPException(status_code=422, detail="PDB content exceeds maximum allowed size of 15 MB")

    atom_count = sum(
        1
        for ln in req.pdb_content.splitlines()
        if ln.startswith("ATOM") and len(ln) >= 54
    )
    if atom_count < 10:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid PDB structure: at least 10 valid ATOM records are required (found {atom_count})",
        )

    DATA_TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    targets_root = DATA_TARGETS_DIR.resolve()
    target_path = (targets_root / f"{clean_id}.pdb").resolve()
    if target_path.parent != targets_root:
        raise HTTPException(status_code=422, detail="Invalid pdb_id: path escapes target directory")

    target_path.write_text(req.pdb_content, encoding="utf-8")
    return {
        "pdb_id": clean_id,
        "atom_count": atom_count,
        "saved_path": str(target_path),
    }


@app.get("/api/targets/{pdb_id}/pdb")
def get_target_pdb(pdb_id: str) -> dict[str, Any]:
    raw_id = (pdb_id or "").strip()
    if (
        not raw_id
        or ".." in raw_id
        or "/" in raw_id
        or "\\" in raw_id
        or "\x00" in raw_id
        or not _SAFE_TARGET_ID_RE.fullmatch(raw_id)
    ):
        raise HTTPException(status_code=400, detail="Invalid pdb_id format")

    clean_id = raw_id.upper()
    targets_root = DATA_TARGETS_DIR.resolve()
    candidate = (targets_root / f"{clean_id}.pdb").resolve()
    if candidate.parent != targets_root:
        raise HTTPException(status_code=400, detail="Invalid pdb_id path")

    if not candidate.is_file():
        exact_candidate = (targets_root / f"{raw_id}.pdb").resolve()
        if exact_candidate.parent == targets_root and exact_candidate.is_file():
            candidate = exact_candidate
        else:
            raise HTTPException(status_code=404, detail=f"Target PDB '{clean_id}' not found")

    content = candidate.read_text(encoding="utf-8", errors="replace")
    return {
        "pdb_id": clean_id,
        "pdb_content": content,
    }


@app.post("/api/targets/fetch")
def fetch_external_target(req: FetchTargetRequest) -> dict[str, Any]:
    try:
        src = (req.source or "rcsb").strip().lower()
        if src == "rcsb":
            return fetch_rcsb_pdb(pdb_id=req.identifier, save=req.save)
        if src == "alphafold":
            return fetch_alphafold_pdb(uniprot_id=req.identifier, save=req.save)
        raise ValueError(f"Unsupported source '{req.source}'. Expected 'rcsb' or 'alphafold'.")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/utils/pubchem")
def lookup_pubchem_smiles(query: str) -> dict[str, Any]:
    try:
        return fetch_pubchem_smiles(query=query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/utils/mol-svg")
def render_mol_svg(req: MolSVGRequest) -> dict[str, str]:
    try:
        svg = smiles_to_svg(
            smiles=req.smiles,
            width=req.width,
            height=req.height,
            dark_mode=req.dark_mode,
        )
        return {"smiles": req.smiles, "svg": svg}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/utils/prep-ligand")
def run_prep_ligand(req: PrepLigandRequest) -> dict[str, Any]:
    try:
        return prepare_ligand(
            smiles=req.smiles,
            ph=req.ph,
            enumerate_stereoisomers=req.enumerate_stereoisomers,
            max_isomers=req.max_isomers,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/utils/prep-receptor")
def run_prep_receptor(req: PrepReceptorRequest) -> dict[str, Any]:
    try:
        return prepare_receptor(
            pdb_id=req.pdb_id,
            pdb_content=req.pdb_content,
            chains=req.chains,
            keep_metals=req.keep_metals,
            keep_waters_within_a=req.keep_waters_within_a,
            remove_ligands=req.remove_ligands,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/jobs/pipeline")
def submit_pipeline_job(req: PipelineRequest) -> dict[str, Any]:
    job_id = f"job-{uuid.uuid4().hex[:10]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    job_record: dict[str, Any] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress_pct": 0,
        "message": "已排入運算佇列",
        "created_at": now_iso,
        "result": None,
        "error": None,
        "cancel_event": threading.Event(),
    }
    with _jobs_lock:
        _jobs_store[job_id] = job_record
        _prune_old_jobs_locked()

    _job_executor.submit(_execute_pipeline_job, job_id, req)
    return {
        "job_id": job_id,
        "status": "queued",
        "progress_pct": 0,
        "stage": "queued",
        "message": "已排入運算佇列",
    }


@app.get("/api/jobs/{job_id}")
def get_pipeline_job(job_id: str) -> dict[str, Any]:
    clean_id = (job_id or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    with _jobs_lock:
        job = _jobs_store.get(clean_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{clean_id}' not found")
        return _serialize_job(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_pipeline_job(job_id: str) -> dict[str, Any]:
    clean_id = (job_id or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    with _jobs_lock:
        job = _jobs_store.get(clean_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{clean_id}' not found")
        job["cancel_event"].set()
        if job["status"] == "queued":
            job["status"] = "cancelled"
            job["stage"] = "cancelled"
            job["message"] = "任務已由使用者取消"
        elif job["status"] == "running":
            job["message"] = "已送出取消請求，正在安全中止..."
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "stage": job["stage"],
            "progress_pct": job["progress_pct"],
            "message": job["message"],
        }


@app.post("/api/jobs/virtual-screen")
def submit_virtual_screen_job(req: VirtualScreenRequest) -> dict[str, Any]:
    job_id = f"vs-{uuid.uuid4().hex[:10]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    job_record: dict[str, Any] = {
        "job_id": job_id,
        "kind": "virtual_screen",
        "status": "queued",
        "stage": "queued",
        "progress_pct": 0,
        "message": "虛擬篩選已排入運算佇列",
        "created_at": now_iso,
        "result": None,
        "error": None,
        "cancel_event": threading.Event(),
    }
    with _jobs_lock:
        _jobs_store[job_id] = job_record
        _prune_old_jobs_locked()

    _job_executor.submit(_execute_vs_job, job_id, req)
    return {
        "job_id": job_id,
        "status": "queued",
        "progress_pct": 0,
        "stage": "queued",
        "message": "虛擬篩選已排入運算佇列",
    }


@app.get("/api/jobs/vs/{job_id}")
def get_virtual_screen_job(job_id: str) -> dict[str, Any]:
    clean_id = (job_id or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    with _jobs_lock:
        job = _jobs_store.get(clean_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{clean_id}' not found")
        return _serialize_job(job)


@app.post("/api/jobs/vs/{job_id}/cancel")
def cancel_virtual_screen_job(job_id: str) -> dict[str, Any]:
    return cancel_pipeline_job(job_id)


@app.post("/api/pipeline/run", response_model=PipelineReport)
def run_full_pipeline(req: PipelineRequest) -> PipelineReport:
    try:
        with _acquire_compute_slot():
            return _pipeline.run_pipeline(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs(limit: int = 20) -> dict[str, Any]:
    bounded = max(1, min(100, int(limit)))
    return {"runs": _pipeline.list_runs(limit=bounded)}


@app.get("/api/runs/compare")
def compare_runs(run_a: str, run_b: str) -> dict[str, Any]:
    clean_a = (run_a or "").strip()
    clean_b = (run_b or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(clean_a) or not _SAFE_RUN_ID_RE.fullmatch(clean_b):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    try:
        return _pipeline.compare_runs(clean_a, clean_b)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}", response_model=PipelineReport)
def get_run(run_id: str) -> PipelineReport:
    clean_id = (run_id or "").strip()
    if clean_id == "latest":
        runs = _pipeline.list_runs(limit=1)
        if not runs:
            raise HTTPException(status_code=404, detail="No persisted pipeline runs found")
        clean_id = str(runs[0]["run_id"])
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    report = _pipeline.get_run(clean_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run '{clean_id}' not found")
    return report


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> dict[str, Any]:
    clean_id = (run_id or "").strip()
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    deleted = _pipeline.delete_run(clean_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Run '{clean_id}' not found")
    return {"deleted": True, "run_id": clean_id}


@app.get("/api/runs/{run_id}/export/html")
def export_run_html(run_id: str) -> HTMLResponse:
    clean_id = (run_id or "").strip()
    if clean_id == "latest":
        runs = _pipeline.list_runs(limit=1)
        if not runs:
            raise HTTPException(status_code=404, detail="No persisted pipeline runs found")
        clean_id = str(runs[0]["run_id"])
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    report = _pipeline.get_run(clean_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run '{clean_id}' not found")

    mol_svgs: dict[str, str] = {}
    for lead in report.lead_ranking:
        try:
            mol_svgs[lead.mol_id] = smiles_to_svg(lead.smiles, width=180, height=120, dark_mode=False)
        except Exception:
            continue
    html_body = generate_html_report(report, mol_svgs=mol_svgs)
    return HTMLResponse(
        content=html_body,
        headers={"Content-Disposition": f'attachment; filename="{clean_id}_report.html"'},
    )


@app.get("/api/runs/{run_id}/export/pymol")
def export_run_pymol(run_id: str, pose_id: str | None = None) -> PlainTextResponse:
    clean_id = (run_id or "").strip()
    if clean_id == "latest":
        runs = _pipeline.list_runs(limit=1)
        if not runs:
            raise HTTPException(status_code=404, detail="No persisted pipeline runs found")
        clean_id = str(runs[0]["run_id"])
    if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    report = _pipeline.get_run(clean_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run '{clean_id}' not found")
    if not report.docking_poses:
        raise HTTPException(status_code=404, detail=f"Run '{clean_id}' has no docking poses to export")

    chosen_pose: DockingPose | None = None
    if pose_id and pose_id.strip():
        target_pose_id = pose_id.strip()
        chosen_pose = next((p for p in report.docking_poses if p.pose_id == target_pose_id), None)
        if chosen_pose is None:
            raise HTTPException(status_code=404, detail=f"Pose '{target_pose_id}' not found in run '{clean_id}'")
    else:
        chosen_pose = min(report.docking_poses, key=lambda p: p.binding_energy_kcal)

    pml_text = generate_pymol_script(
        pdb_block=chosen_pose.pdb_block,
        mol_id=chosen_pose.mol_id,
        target_name=report.target.target_name,
        covalent_residue=report.target.covalent_residue,
        interacting_residues=chosen_pose.interacting_residues,
    )
    return PlainTextResponse(
        content=pml_text,
        headers={"Content-Disposition": f'attachment; filename="{clean_id}.pml"'},
    )


@app.post("/api/modules/generate", response_model=list[GeneratedMolecule])
def run_generate(req: GenerateRequest) -> list[GeneratedMolecule]:
    try:
        molmim_smiles: list[str] = []
        if req.use_bionemo_nim:
            nim_resp = _bionemo.molmim_generate(req.seed_smiles, num_molecules=max(2, req.num_candidates // 2))
            molmim_smiles = nim_resp.get("molecules", [])
        gen_mode = req.mode.value if isinstance(req.mode, Enum) else str(req.mode)
        return _generator.generate(
            seed_smiles=req.seed_smiles,
            mode=gen_mode,
            num_candidates=req.num_candidates,
            preserve_warhead=req.preserve_warhead,
            external_smiles=molmim_smiles,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/screen", response_model=list[ADMEResult])
def run_screen(req: ScreenRequest) -> list[ADMEResult]:
    try:
        screener = ADMEScreener(adme_min_score=req.adme_min_score, min_esol_logs=req.min_esol_logs)
        pairs = [(m.get("mol_id", f"MOL-{i:03d}"), m["smiles"]) for i, m in enumerate(req.molecules, start=1)]
        return screener.screen_batch(pairs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/dock", response_model=list[DockingPose])
def run_dock(req: DockRequest) -> list[DockingPose]:
    try:
        with _acquire_compute_slot():
            return run_docking_suite(
                mol_id=req.mol_id,
                smiles=req.smiles,
                target=req.target,
                engines=req.engines,
                execution_mode=req.execution_mode,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/md", response_model=MDSimulationResult)
def run_md(req: MDRequest) -> MDSimulationResult:
    try:
        with _acquire_compute_slot():
            return _md_sim.simulate(
                pose=req.pose,
                duration_ns=req.duration_ns,
                temperature_k=req.temperature_k,
                engine=req.engine,
                execution_mode=req.execution_mode,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/free-energy", response_model=FreeEnergyResult)
def run_free_energy(req: FreeEnergyRequest) -> FreeEnergyResult:
    try:
        with _acquire_compute_slot():
            return _fe_calc.calculate(
                pose=req.pose,
                md_result=req.md_result,
                execution_mode=req.execution_mode,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/detect-pockets")
def run_detect_pockets(req: PocketDetectRequest) -> dict[str, Any]:
    try:
        with _acquire_compute_slot():
            pockets = detect_binding_pockets(
                pdb_id=req.pdb_id,
                pdb_content=req.pdb_content,
                top_k=req.top_k,
            )
        return {
            "pdb_id": req.pdb_id,
            "source": "custom_pdb" if req.pdb_content else "pdb_id",
            "count": len(pockets),
            "pockets": pockets,
        }
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/pharmacophore")
def run_pharmacophore(req: PharmacophoreRequest) -> dict[str, Any]:
    try:
        pharma = extract_pharmacophore(req.reference_smiles)
        screening_results: list[dict[str, Any]] = []
        if req.candidates:
            screen_kwargs: dict[str, Any] = {
                "reference_smiles": req.reference_smiles,
                "candidates": req.candidates,
                "min_fit_score": req.min_fit_score,
            }
            if "num_confs" in inspect.signature(screen_pharmacophore).parameters:
                screen_kwargs["num_confs"] = req.num_confs
            screening_results = screen_pharmacophore(**screen_kwargs)
        return {
            "reference_smiles": req.reference_smiles,
            "pharmacophore": pharma,
            "screening_results": screening_results,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/interaction-2d")
def run_interaction_2d(req: Interaction2DRequest) -> dict[str, Any]:
    try:
        return analyze_2d_interactions(pdb_block=req.pdb_block, smiles=req.smiles)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/virtual-screen")
def run_virtual_screen(req: VirtualScreenRequest) -> dict[str, Any]:
    try:
        compounds: list[dict[str, str]] = []
        if req.library_text:
            compounds.extend(
                parse_compound_library(
                    content=req.library_text,
                    file_format=req.file_format,
                    max_compounds=req.max_compounds,
                )
            )
        if req.compounds:
            remaining = max(0, req.max_compounds - len(compounds))
            if remaining > 0:
                compounds.extend(req.compounds[:remaining])
        if not compounds:
            raise ValueError("No valid compounds parsed from library_text or compounds input")
        with _acquire_compute_slot():
            return run_virtual_screening(
                compounds=compounds,
                target=req.target,
                min_adme_score=req.min_adme_score,
                min_esol_logs=req.min_esol_logs,
                max_lipinski=req.max_lipinski,
                dock_top_k=req.dock_top_k,
                reference_pharmacophore_smiles=req.reference_pharmacophore_smiles,
                docking_engines=req.docking_engines,
                execution_mode=req.execution_mode,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/biologics")
def run_biologics(req: BiologicsRequest) -> dict[str, Any]:
    try:
        bio_kwargs: dict[str, Any] = {
            "sequence": req.sequence,
            "name": req.name,
            "is_antibody": req.is_antibody,
        }
        sig_params = inspect.signature(analyze_biologic_sequence).parameters
        if "light_chain_sequence" in sig_params:
            bio_kwargs["light_chain_sequence"] = req.light_chain_sequence
        if "pdb_content" in sig_params and getattr(req, "pdb_content", None):
            bio_kwargs["pdb_content"] = req.pdb_content
        return analyze_biologic_sequence(**bio_kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/biologics/mutate")
def run_biologics_mutate(req: BiologicsMutateRequest) -> dict[str, Any]:
    try:
        return simulate_point_mutations(
            sequence=req.sequence,
            mutations=req.mutations,
            name=req.name,
            is_antibody=req.is_antibody,
            light_chain_sequence=req.light_chain_sequence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/redock")
def run_redock(req: RedockRequest) -> dict[str, Any]:
    try:
        with _acquire_compute_slot():
            return run_redocking_validation(
                pdb_id=req.pdb_id,
                pdb_content=req.pdb_content,
                ligand_resname=req.ligand_resname,
                reference_smiles=req.reference_smiles,
                execution_mode=req.execution_mode,
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/receptor-pharmacophore")
def run_receptor_pharmacophore(req: ReceptorPharmacophoreRequest) -> dict[str, Any]:
    try:
        return extract_receptor_pharmacophore(
            pdb_id=req.pdb_id,
            pdb_content=req.pdb_content,
            pocket_center=req.pocket_center,
            radius=req.radius,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/sar-mmp")
def run_sar_mmp(req: SARMMPRequest) -> dict[str, Any]:
    try:
        rgroup = analyze_rgroup_decomposition(molecules=req.molecules, core_smiles=req.core_smiles)
        mmps = analyze_matched_molecular_pairs(molecules=req.molecules, max_pairs=req.max_pairs)
        return {"rgroup": rgroup, "mmps": mmps}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/mpo-rank")
def run_mpo_rank(req: MPORankRequest) -> dict[str, Any]:
    try:
        ranked = recompute_mpo_ranking(
            leads=req.leads,
            adme_results=req.adme_results,
            weights=req.weights,
        )
        return {"leads": ranked}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/modules/enrichment")
def run_enrichment(req: EnrichmentRequest) -> dict[str, Any]:
    try:
        return compute_enrichment_metrics(hits=req.hits, active_ids=req.active_ids)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class AuthVerifyRequest(BaseModel):
    token: str = Field(default="", max_length=512)


@app.post("/api/auth/verify")
def verify_auth(req: AuthVerifyRequest, request: Request = None) -> dict[str, Any]:
    expected = _get_access_token()
    if not expected:
        return {"valid": True, "auth_required": False}
    client_key = request.client.host if (request is not None and request.client) else "direct"
    if not _auth_rate_limiter.allow(client_key):
        raise HTTPException(status_code=429, detail="Too many authentication attempts. Please try again later.")
    return {"valid": _tokens_match(req.token.strip(), expected), "auth_required": True}


@app.get("/api/agent/models")
def agent_models() -> dict[str, Any]:
    return _claude.get_llm_status()


@app.post("/api/agent/chat", response_model=AgentChatResponse)
def agent_chat(req: AgentChatRequest) -> AgentChatResponse:
    try:
        return _claude.chat(req, pipeline_runner=_pipeline)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/agent/chat/stream")
def agent_chat_stream(req: AgentChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _claude.chat_stream(req, pipeline_runner=_pipeline),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
