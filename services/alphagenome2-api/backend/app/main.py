"""FastAPI REST server for AlphaGenome 2 Drug Target Studio v3.0."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, AsyncIterator, Optional
import uuid

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from backend.db.storage import (
    add_workspace_item,
    add_workspace_member,
    check_db_health,
    cleanup_expired_records,
    create_shared_analysis,
    create_workspace,
    delete_shared_analysis,
    delete_workspace,
    delete_workspace_item,
    flush_usage_logs,
    get_connection,
    get_shared_analysis,
    get_usage_summary,
    get_user_by_email,
    get_user_by_id,
    get_workspace,
    get_workspace_role,
    init_db,
    list_workspace_items,
    list_workspace_members,
    list_workspaces_for_user,
    record_usage_log,
    remove_workspace_member,
    save_custom_scrna_profile,
    update_workspace,
)
from backend.engine.adapter import get_adapter, is_public_readonly_config
from backend.engine.live_sdk import shutdown_sdk_resources
from backend.engine.schemas import (
    BenchmarkCaseSummary,
    CellGemmaPerturbRequest,
    CellGemmaPerturbResponse,
    CellGemmaScreenRequest,
    CellGemmaScreenResponse,
    CellGemmaStatusResponse,
    EngineConfig,
    EngineConfigUpdate,
    HaplotypeRequest,
    HaplotypeResponse,
    ISMRequest,
    ISMResponse,
    ScRNAConditionRequest,
    ScRNAConditionResponse,
    VariantCompareRequest,
    VariantCompareResponse,
    VariantPredictionResponse,
    VariantQuery,
)
from backend.services.auth_service import (
    authenticate_user,
    get_optional_current_user,
    register_user,
    require_admin_user,
    require_current_user,
    revoke_token,
)
from backend.services.batch_pipeline import (
    generate_dossier_export,
    get_batch_job,
    get_sample_vcf,
    list_batch_jobs,
    submit_batch_job,
)
from backend.services.cellgemma_service import (
    close_cellgemma_http_clients,
    get_cellgemma_status,
    run_cellgemma_perturbation,
    run_cellgemma_screen,
)
from backend.services.copilot_service import (
    analyze_target_with_copilot,
    stream_copilot_answer,
)
from backend.services.druggability_engine import evaluate_target_druggability
from backend.services.external_apis import close_http_clients as close_external_http_clients
from backend.services.h5ad_parser import generate_sample_h5ad_bytes, parse_h5ad_bytes
from backend.services.rate_limit import _extract_client_ip, get_rate_limiter
from backend.services.structure_service import (
    close_http_clients as close_structure_http_clients,
    fetch_target_pdb_text,
    get_target_structure_metadata,
)

MAX_H5AD_UPLOAD_BYTES = 25 * 1024 * 1024
H5AD_READ_CHUNK_BYTES = 1 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 1 * 1024 * 1024
_CLEANUP_INTERVAL_SECONDS = 6 * 3600

_LOGGER = logging.getLogger("alphagenome2.api")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(_handler)
_LOGGER.setLevel(logging.INFO)
_LOGGER.propagate = False


class _RuntimeMetrics:
    """Thread-safe in-memory request latency and status counters for /api/v1/admin/metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._total_requests = 0
        self._total_errors_4xx = 0
        self._total_errors_5xx = 0
        self._total_latency_ms = 0.0
        self._by_path: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0}
        )

    def record(self, path: str, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self._total_requests += 1
            self._total_latency_ms += latency_ms
            if 400 <= status_code < 500:
                self._total_errors_4xx += 1
            elif status_code >= 500:
                self._total_errors_5xx += 1
            stat = self._by_path[path]
            stat["count"] += 1
            stat["total_ms"] += latency_ms
            if latency_ms > stat["max_ms"]:
                stat["max_ms"] = latency_ms
            if status_code >= 400:
                stat["errors"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            uptime = round(max(0.0, time.time() - self._started_at), 2)
            avg_ms = (
                round(self._total_latency_ms / self._total_requests, 2)
                if self._total_requests
                else 0.0
            )
            endpoints = {
                path: {
                    "count": s["count"],
                    "errors": s["errors"],
                    "avg_latency_ms": round(s["total_ms"] / s["count"], 2) if s["count"] else 0.0,
                    "max_latency_ms": round(s["max_ms"], 2),
                }
                for path, s in sorted(self._by_path.items(), key=lambda kv: -kv[1]["count"])[:30]
            }
            return {
                "uptime_seconds": uptime,
                "total_requests": self._total_requests,
                "errors_4xx": self._total_errors_4xx,
                "errors_5xx": self._total_errors_5xx,
                "avg_latency_ms": avg_ms,
                "endpoints": endpoints,
            }


_METRICS = _RuntimeMetrics()


def _log_structured_request(
    *,
    request_id: str,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
    error: Optional[str] = None,
) -> None:
    payload: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "request_id": request_id,
        "method": method,
        "path": path,
        "status": int(status_code),
        "latency_ms": round(float(latency_ms), 2),
    }
    if error:
        payload["error"] = error
    _LOGGER.info(json.dumps(payload, ensure_ascii=False))


def _validate_snapshot_size(snapshot: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(snapshot, ensure_ascii=False).encode("utf-8")
    if len(encoded) > MAX_SNAPSHOT_BYTES:
        raise ValueError("snapshot 序列化體積超過 1 MB 上限 (Snapshot payload exceeds 1 MB limit).")
    return snapshot


def _is_production_env() -> bool:
    return (
        bool(os.getenv("RAILWAY_ENVIRONMENT", "").strip())
        or os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        or os.getenv("ALPHAGENOME_ENV", "").strip().lower() == "production"
    )


def _is_admin_config_required() -> bool:
    return (
        bool(os.getenv("RAILWAY_ENVIRONMENT", "").strip())
        or os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        or os.getenv("ALPHAGENOME_REQUIRE_ADMIN_CONFIG", "").strip().lower() in {"1", "true", "yes"}
    )


def _are_api_docs_enabled() -> bool:
    raw = os.getenv("ENABLE_API_DOCS", "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return not _is_production_env()


def _build_allowed_origins() -> list[str]:
    origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    raw_extra = os.getenv("ALLOWED_ORIGINS", "").strip()
    if raw_extra:
        for item in raw_extra.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)

    railway_domain = os.getenv("RAILWAY_PUBLIC_DOMAIN", "").strip().rstrip("/")
    if railway_domain:
        if railway_domain.startswith(("http://", "https://")):
            railway_origin = railway_domain
        else:
            railway_origin = f"https://{railway_domain}"
        if railway_origin not in origins:
            origins.append(railway_origin)

    render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if render_url:
        if render_url.startswith(("http://", "https://")):
            render_origin = render_url
        else:
            render_origin = f"https://{render_url}"
        if render_origin not in origins:
            origins.append(render_origin)

    return origins


class BatchSubmitRequest(BaseModel):
    """Request payload for submitting a VCF variant batch screening job."""

    model_config = ConfigDict(extra="ignore")

    vcf_text: str = Field(..., min_length=1)
    target_cell_state: str = "Inflammatory_Macrophage"
    disease_context: str = "Inflammatory Bowel Disease"


class ExportDossierRequest(BaseModel):
    """Request payload for exporting a translational target dossier."""

    model_config = ConfigDict(extra="ignore")

    case_data: Optional[dict[str, Any]] = None
    druggability_data: Optional[dict[str, Any]] = None
    ism_data: Optional[dict[str, Any]] = None
    fmt: str = "markdown"


class AuthRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=6)
    display_name: str = ""


class AuthLoginRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class WorkspaceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    is_team_shared: bool = False


class WorkspaceUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = None
    is_team_shared: Optional[bool] = None


class WorkspaceMemberAddRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    user_id: Optional[str] = None
    email: Optional[str] = None
    role: str = "editor"


class WorkspaceItemCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(..., min_length=1, max_length=200)
    gene_symbol: str
    variant_id: str
    cell_state_id: str
    direction: str = "upregulation"
    notes: str = ""
    snapshot: dict[str, Any]

    @field_validator("snapshot")
    @classmethod
    def _check_snapshot_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_snapshot_size(value)


class ShareCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(..., min_length=1, max_length=200)
    gene_symbol: str
    variant_id: str
    cell_state_id: str
    snapshot: dict[str, Any]

    @field_validator("snapshot")
    @classmethod
    def _check_snapshot_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_snapshot_size(value)


class CopilotAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    question: str = Field(..., min_length=1)
    case_data: dict[str, Any]
    druggability_data: Optional[dict[str, Any]] = None
    ism_data: Optional[dict[str, Any]] = None
    structure_data: Optional[dict[str, Any]] = None
    perturbation_data: Optional[dict[str, Any]] = None
    history: Optional[list[dict[str, str]]] = None


def _normalize_batch_job(job: dict[str, Any]) -> dict[str, Any]:
    """Ensure batch job variant rows include consistent target/modality aliases."""
    cell_state = str(job.get("target_cell_state") or "Inflammatory_Macrophage")
    normalized_results: list[dict[str, Any]] = []
    for item in job.get("results", []):
        row = dict(item)
        gene = str(row.get("gene_symbol") or row.get("target_gene") or "")
        modality = str(row.get("top_modality") or row.get("recommended_modality") or "")
        row["gene_symbol"] = gene
        row["target_gene"] = gene
        row["top_modality"] = modality
        row["recommended_modality"] = modality
        row.setdefault("cell_state", cell_state)
        row.setdefault("cell_state_id", cell_state)
        row.setdefault("query_string", row.get("variant_id") or row.get("rsid") or gene)
        normalized_results.append(row)
    return {**job, "results": normalized_results}


def _safe_log_usage(
    endpoint: str,
    actor_type: str,
    actor_id: str,
    *,
    provenance: str = "n/a",
    status_code: int = 200,
    started_at: float,
) -> None:
    try:
        record_usage_log(
            endpoint=endpoint,
            actor_type=actor_type,
            actor_id=actor_id,
            data_provenance=provenance,
            status_code=status_code,
            latency_ms=(time.perf_counter() - started_at) * 1000.0,
        )
    except Exception:
        pass


async def _periodic_cleanup_loop() -> None:
    """Periodically purge expired cache/share/token records every 6 hours."""
    while True:
        await asyncio.sleep(_CLEANUP_INTERVAL_SECONDS)
        try:
            await run_in_threadpool(cleanup_expired_records)
        except Exception:
            pass


def _graceful_shutdown_resources() -> None:
    """Flush buffered telemetry, close pooled HTTP/gRPC clients, and checkpoint WAL."""
    for fn in (
        flush_usage_logs,
        close_external_http_clients,
        close_structure_http_clients,
        close_cellgemma_http_clients,
        shutdown_sdk_resources,
    ):
        try:
            fn()
        except Exception:
            pass
    try:
        with get_connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage, run periodic maintenance, and cleanly release resources."""
    init_db()
    try:
        cleanup_expired_records()
    except Exception:
        pass
    get_adapter()
    cleanup_task = asyncio.create_task(_periodic_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task
        await run_in_threadpool(_graceful_shutdown_resources)


_DOCS_ENABLED = _are_api_docs_enabled()

app = FastAPI(
    title="AlphaGenome 2 Drug Target Studio API",
    version="3.0.0",
    description=(
        "Production-grade cis-regulatory genomics, live AlphaGenome SDK caching, "
        "single-cell .h5ad conditioning, AlphaFold 3D structures, and AI target validation."
    ),
    docs_url="/docs" if _DOCS_ENABLED else None,
    redoc_url="/redoc" if _DOCS_ENABLED else None,
    openapi_url="/openapi.json" if _DOCS_ENABLED else None,
    lifespan=lifespan,
)


class ConditionalGZipMiddleware:
    """Apply GZip compression while bypassing Server-Sent Events (SSE) streams."""

    def __init__(self, asgi_app: Any, minimum_size: int = 1000) -> None:
        self.app = asgi_app
        self.gzip_app = GZipMiddleware(asgi_app, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "")
            headers = {
                k.decode("latin1").lower(): v.decode("latin1").lower()
                for k, v in (scope.get("headers") or [])
            }
            if path.endswith("/stream") or "text/event-stream" in headers.get("accept", ""):
                await self.app(scope, receive, send)
                return
        await self.gzip_app(scope, receive, send)


app.add_middleware(ConditionalGZipMiddleware, minimum_size=1000)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_build_allowed_origins(),
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Accept",
        "X-AlphaGenome-Api-Key",
        "X-Gemini-Api-Key",
        "X-CellGemma-Endpoint",
        "X-CellGemma-Token",
        "X-Request-ID",
    ],
)

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "worker-src 'self' blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


def _apply_security_headers(headers: Any) -> None:
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    headers.setdefault("Content-Security-Policy", _CSP_POLICY)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return sanitized 500 JSON with security headers and X-Request-ID."""
    req_id = getattr(request.state, "request_id", uuid.uuid4().hex[:12])
    _log_structured_request(
        request_id=req_id,
        method=request.method,
        path=request.url.path,
        status_code=500,
        latency_ms=0.0,
        error=type(exc).__name__,
    )
    _METRICS.record(request.url.path, 500, 0.0)
    resp = JSONResponse(
        status_code=500,
        content={
            "detail": "伺服器內部發生非預期錯誤，請稍後再試 (Internal server error).",
            "request_id": req_id,
        },
    )
    _apply_security_headers(resp.headers)
    resp.headers["X-Request-ID"] = req_id
    return resp


@app.middleware("http")
async def observability_security_cache_middleware(request: Request, call_next):
    """Attach X-Request-ID, structured JSON logs, metrics, security headers, and Cache-Control."""
    req_id = (request.headers.get("x-request-id") or "").strip()[:64] or uuid.uuid4().hex[:12]
    request.state.request_id = req_id
    t0 = time.perf_counter()

    response = await call_next(request)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    _apply_security_headers(response.headers)
    response.headers["X-Request-ID"] = req_id

    path = request.url.path
    if path.startswith("/assets/"):
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif not path.startswith("/api/"):
        ctype = response.headers.get("content-type", "")
        if "text/html" in ctype or path in {"/", "/index.html"}:
            response.headers["Cache-Control"] = "no-cache"

    _METRICS.record(path, response.status_code, latency_ms)
    _log_structured_request(
        request_id=req_id,
        method=request.method,
        path=path,
        status_code=response.status_code,
        latency_ms=latency_ms,
    )
    return response


@app.get("/api/v1/health", tags=["system"])
def health_check() -> Response:
    """Return service health, DB connectivity, schema version, disk space, and capabilities."""
    cfg = get_adapter().get_config()
    db_health = check_db_health()
    db_ok = bool(db_health.get("db_ok"))
    payload = {
        "status": "ok" if db_ok else "degraded",
        "mode": cfg["mode"],
        "effective_mode": cfg["effective_mode"],
        "version": "3.0.0",
        "sdk_available": cfg["sdk_available"],
        "jax_available": cfg["jax_available"],
        "degraded": cfg["degraded"] or (not db_ok),
        "config_locked": cfg["config_locked"],
        "details": cfg["status_message"] if db_ok else str(db_health.get("error") or "Database unavailable"),
        "db_ok": db_ok,
        "schema_version": db_health.get("schema_version"),
        "disk_free_mb": db_health.get("disk_free_mb"),
        "features": [
            "live_sdk_smart_cache",
            "jwt_workspaces",
            "share_permalinks",
            "alphafold_3d",
            "h5ad_anndata",
            "ai_copilot",
            "ai_copilot_sse",
            "variant_compare",
            "haplotype_epistasis",
            "guest_rate_limit_byok",
            "cellgemma_perturbation",
        ],
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)


@app.get("/api/v1/config", response_model=EngineConfig, tags=["config"])
def get_config() -> dict[str, Any]:
    """Return current inference engine configuration and runtime status."""
    return get_adapter().get_config()


@app.post("/api/v1/config", response_model=EngineConfig, tags=["config"])
def update_config(
    payload: EngineConfigUpdate,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Hot-switch inference mode or update API/checkpoint configuration."""
    if is_public_readonly_config():
        raise HTTPException(
            status_code=403,
            detail="公開雲端託管模式已鎖定伺服器 API 金鑰與全域推論設定，僅供唯讀檢視或使用 Session BYOK 金鑰 (Public managed deployment locks server configuration).",
        )
    if _is_admin_config_required():
        require_admin_user(authorization)
    try:
        return get_adapter().update_config(
            mode=payload.mode,
            api_key=payload.api_key,
            vertex_project=payload.vertex_project,
            jax_checkpoint_path=payload.jax_checkpoint_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Auth, Workspaces & Shareable Permalinks (v3.0)
# ---------------------------------------------------------------------------


@app.post("/api/v1/auth/register", tags=["auth"])
def register_endpoint(payload: AuthRegisterRequest, request: Request) -> dict[str, Any]:
    """Register a new researcher account (first user or ADMIN_EMAIL becomes admin)."""
    client_ip = _extract_client_ip(request)
    get_rate_limiter().check_and_consume_scoped("auth_register", client_ip, limit_per_min=10)
    try:
        return register_user(payload.email, payload.password, payload.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/auth/login", tags=["auth"])
def login_endpoint(payload: AuthLoginRequest, request: Request) -> dict[str, Any]:
    """Authenticate an existing account and issue a Bearer JWT token."""
    client_ip = _extract_client_ip(request)
    get_rate_limiter().check_and_consume_scoped("auth_login", client_ip, limit_per_min=10)
    try:
        return authenticate_user(payload.email, payload.password)
    except ValueError as exc:
        msg = str(exc)
        if "鎖定" in msg or "locked" in msg.lower():
            raise HTTPException(status_code=429, detail=msg) from exc
        raise HTTPException(status_code=401, detail=msg) from exc


@app.post("/api/v1/auth/logout", tags=["auth"])
def logout_endpoint(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    """Revoke the current Bearer JWT token until its natural expiration."""
    revoked = bool(authorization and revoke_token(authorization))
    return {"revoked": revoked}


@app.get("/api/v1/auth/me", tags=["auth"])
def auth_me_endpoint(user: dict[str, Any] = Depends(require_current_user)) -> dict[str, Any]:
    """Return currently authenticated researcher profile."""
    return {"user": user}


@app.get("/api/v1/workspaces", tags=["workspaces"])
def list_workspaces_endpoint(
    user: dict[str, Any] = Depends(require_current_user),
) -> list[dict[str, Any]]:
    """List personal, member, and team-shared workspaces accessible to the authenticated user."""
    return list_workspaces_for_user(user["user_id"])


@app.post("/api/v1/workspaces", tags=["workspaces"])
def create_workspace_endpoint(
    payload: WorkspaceCreateRequest,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Create a new personal or team-shared research workspace."""
    return create_workspace(
        owner_user_id=user["user_id"],
        name=payload.name,
        description=payload.description,
        is_team_shared=payload.is_team_shared,
    )


@app.patch("/api/v1/workspaces/{workspace_id}", tags=["workspaces"])
def update_workspace_endpoint(
    workspace_id: str,
    payload: WorkspaceUpdateRequest,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Update workspace metadata (owner or admin only)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    caller_role = get_workspace_role(workspace_id, user["user_id"])
    if caller_role != "owner" and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="僅工作區擁有者或管理員可修改工作區設定")
    updated = update_workspace(
        workspace_id,
        name=payload.name,
        description=payload.description,
        is_team_shared=payload.is_team_shared,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    return updated


@app.delete("/api/v1/workspaces/{workspace_id}", tags=["workspaces"])
def delete_workspace_endpoint(
    workspace_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Delete a workspace and its items/members (owner or admin only)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    caller_role = get_workspace_role(workspace_id, user["user_id"])
    if caller_role != "owner" and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="僅工作區擁有者或管理員可刪除工作區")
    deleted = delete_workspace(workspace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    return {"deleted": True, "workspace_id": workspace_id}


@app.get("/api/v1/workspaces/{workspace_id}/members", tags=["workspaces"])
def list_workspace_members_endpoint(
    workspace_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> list[dict[str, Any]]:
    """List workspace members (actual members or admin only; omit email for non-owner/non-admin)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    caller_role = get_workspace_role(workspace_id, user["user_id"])
    is_admin = user.get("role") == "admin"
    if caller_role is None and not is_admin:
        raise HTTPException(status_code=403, detail="僅工作區成員或管理員可檢視成員清單")

    members = list_workspace_members(workspace_id)
    can_view_email = (caller_role == "owner") or is_admin
    if can_view_email:
        return members
    return [{k: v for k, v in m.items() if k != "email"} for m in members]


@app.post("/api/v1/workspaces/{workspace_id}/members", tags=["workspaces"])
def add_workspace_member_endpoint(
    workspace_id: str,
    payload: WorkspaceMemberAddRequest,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Add or update a member role (owner/editor/viewer); forbids demoting original owner."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    caller_role = get_workspace_role(workspace_id, user["user_id"])
    if caller_role != "owner" and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="僅工作區擁有者或管理員可管理成員權限")

    target_user: Optional[dict[str, Any]] = None
    if payload.user_id:
        target_user = get_user_by_id(payload.user_id)
    elif payload.email:
        target_user = get_user_by_email(payload.email)
    if target_user is None:
        raise HTTPException(status_code=404, detail="找不到指定的目標研究員帳號")

    if (
        str(target_user["user_id"]) == str(ws["owner_user_id"])
        and payload.role.strip().lower() != "owner"
    ):
        raise HTTPException(status_code=400, detail="不可降級工作區原始擁有者權限")

    try:
        return add_workspace_member(workspace_id, target_user["user_id"], payload.role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/v1/workspaces/{workspace_id}/members/{target_user_id}", tags=["workspaces"])
def remove_workspace_member_endpoint(
    workspace_id: str,
    target_user_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Remove a member from a workspace (owner or admin only; forbids removing original owner)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    caller_role = get_workspace_role(workspace_id, user["user_id"])
    if caller_role != "owner" and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="僅工作區擁有者或管理員可移除成員")
    if str(target_user_id) == str(ws["owner_user_id"]):
        raise HTTPException(status_code=400, detail="不可移除工作區原始擁有者")

    removed = remove_workspace_member(workspace_id, target_user_id)
    if not removed:
        raise HTTPException(status_code=404, detail="找不到該工作區成員")
    return {"removed": True, "workspace_id": workspace_id, "user_id": target_user_id}


@app.get("/api/v1/workspaces/{workspace_id}/items", tags=["workspaces"])
def list_workspace_items_endpoint(
    workspace_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> list[dict[str, Any]]:
    """List saved target analysis snapshots in a workspace."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    role = get_workspace_role(workspace_id, user["user_id"])
    if role is None and not ws["is_team_shared"] and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="無權限讀取此工作區")
    return list_workspace_items(workspace_id)


@app.post("/api/v1/workspaces/{workspace_id}/items", tags=["workspaces"])
def add_workspace_item_endpoint(
    workspace_id: str,
    payload: WorkspaceItemCreateRequest,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Save current target analysis snapshot into a workspace (owner/editor only)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    role = get_workspace_role(workspace_id, user["user_id"])
    if role not in {"owner", "editor"} and user.get("role") != "admin":
        raise HTTPException(
            status_code=403,
            detail="無權限寫入此工作區（共享工作區對非成員僅提供唯讀檢視，需 owner 或 editor 權限）",
        )
    return add_workspace_item(
        workspace_id,
        title=payload.title,
        gene_symbol=payload.gene_symbol,
        variant_id=payload.variant_id,
        cell_state_id=payload.cell_state_id,
        direction=payload.direction,
        notes=payload.notes,
        snapshot=payload.snapshot,
        created_by=user["display_name"],
    )


@app.delete("/api/v1/workspaces/{workspace_id}/items/{item_id}", tags=["workspaces"])
def delete_workspace_item_endpoint(
    workspace_id: str,
    item_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Delete a saved item from a workspace (owner/editor/admin only)."""
    ws = get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="找不到指定的研究工作區")
    role = get_workspace_role(workspace_id, user["user_id"])
    if role not in {"owner", "editor"} and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="僅工作區擁有者或編輯成員可刪除項目")
    deleted = delete_workspace_item(workspace_id, item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="找不到該工作區分析項目")
    return {"deleted": True, "item_id": item_id}


@app.post("/api/v1/shares", tags=["shares"])
def create_share_endpoint(
    payload: ShareCreateRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Create a persistent public shareable permalink snapshot (/share/{share_id})."""
    limiter = get_rate_limiter()
    if user is None:
        limiter.check_and_consume_scoped("shares_anon", _extract_client_ip(request), limit_per_min=10)
    else:
        limiter.check_and_consume_scoped("shares_user", str(user["user_id"]), limit_per_min=30)

    created_by = user["display_name"] if user else "公開訪客"
    owner_user_id = str(user["user_id"]) if user else None
    ttl_days = 30 if user is None else None
    record = create_shared_analysis(
        title=payload.title,
        gene_symbol=payload.gene_symbol,
        variant_id=payload.variant_id,
        cell_state_id=payload.cell_state_id,
        snapshot=payload.snapshot,
        created_by=created_by,
        owner_user_id=owner_user_id,
        ttl_days=ttl_days,
    )
    return {
        "share_id": record["share_id"],
        "share_path": f"/share/{record['share_id']}",
        "title": record["title"],
        "gene_symbol": record["gene_symbol"],
        "variant_id": record["variant_id"],
        "created_at": record["created_at"],
        "expires_at": record.get("expires_at"),
    }


@app.get("/api/v1/shares/{share_id}", tags=["shares"])
def get_share_endpoint(share_id: str) -> dict[str, Any]:
    """Retrieve a public shared analysis snapshot by share_id."""
    record = get_shared_analysis(share_id, increment_views=True)
    if record is None:
        raise HTTPException(status_code=404, detail=f"找不到或已過期的分享連結 '{share_id}'")
    return record


@app.delete("/api/v1/shares/{share_id}", tags=["shares"])
def delete_share_endpoint(
    share_id: str,
    user: dict[str, Any] = Depends(require_current_user),
) -> dict[str, Any]:
    """Revoke and delete a shared analysis permalink (owner or admin only)."""
    record = get_shared_analysis(share_id, increment_views=False)
    if record is None:
        raise HTTPException(status_code=404, detail=f"找不到分享連結 '{share_id}'")
    owner_id = record.get("owner_user_id")
    is_owner = owner_id is not None and str(owner_id) == str(user["user_id"])
    is_admin = user.get("role") == "admin"
    if not (is_owner or is_admin):
        raise HTTPException(status_code=403, detail="僅分享建立者或管理員可撤銷此分享連結")
    deleted = delete_shared_analysis(share_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"找不到分享連結 '{share_id}'")
    return {"deleted": True, "share_id": share_id}


@app.get("/api/v1/admin/usage", tags=["admin"])
def admin_usage_endpoint(
    _admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    """Return platform usage metrics, provenance breakdown, and recent request telemetry."""
    flush_usage_logs()
    return get_usage_summary()


@app.get("/api/v1/admin/metrics", tags=["admin"])
def admin_metrics_endpoint(
    _admin: dict[str, Any] = Depends(require_admin_user),
) -> dict[str, Any]:
    """Return live in-memory latency, error counts, and database health telemetry."""
    return {
        "runtime": _METRICS.snapshot(),
        "database": check_db_health(),
    }


# ---------------------------------------------------------------------------
# Cases & Multi-Modal Variant / Single-Cell / ISM / Structure / Copilot
# ---------------------------------------------------------------------------


@app.get("/api/v1/cases", response_model=list[BenchmarkCaseSummary], tags=["cases"])
def list_cases() -> list[dict[str, Any]]:
    """List the curated disease benchmark cases."""
    return get_adapter().list_benchmark_cases()


@app.get("/api/v1/cases/{case_id}", response_model=VariantPredictionResponse, tags=["cases"])
def get_case(
    case_id: str,
    request: Request,
    cell_state_id: Optional[str] = Query(default=None),
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Return full 1 Mb multi-modal regulatory prediction for a benchmark case."""
    get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        return get_adapter().get_benchmark_case(
            case_id,
            cell_state_id=cell_state_id,
            override_api_key=x_alphagenome_api_key,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Benchmark case '{case_id}' not found") from exc


@app.post("/api/v1/predict/variant", response_model=VariantPredictionResponse, tags=["prediction"])
def predict_variant(
    payload: VariantQuery,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Predict 1 Mb regulatory tracks, E2G arcs, and 24 cell-state effects for any query."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        result = get_adapter().predict_variant(payload, override_api_key=x_alphagenome_api_key)
    except (ValueError, TypeError) as exc:
        _safe_log_usage("/api/v1/predict/variant", actor_type, actor_id, status_code=400, started_at=t0)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _safe_log_usage(
        "/api/v1/predict/variant",
        actor_type,
        actor_id,
        provenance=str(result.get("data_provenance", "simulated")),
        started_at=t0,
    )
    return result


@app.post("/api/v1/predict/compare", response_model=VariantCompareResponse, tags=["prediction"])
def predict_compare_endpoint(
    payload: VariantCompareRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Compare 2 to 6 variants/genes side-by-side within a shared cell-state context."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        res = get_adapter().compare_variants(
            payload.queries,
            cell_state_id=payload.cell_state_id,
            override_api_key=x_alphagenome_api_key,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage("/api/v1/predict/compare", actor_type, actor_id, provenance="compare", started_at=t0)
    return res


@app.post("/api/v1/predict/haplotype", response_model=HaplotypeResponse, tags=["prediction"])
def predict_haplotype_endpoint(
    payload: HaplotypeRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Predict combined cis-epistatic haplotype regulatory effect across 2-6 variants."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        res = get_adapter().predict_haplotype(
            payload.variants,
            gene_symbol=payload.gene_symbol,
            cell_state_id=payload.cell_state_id,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage("/api/v1/predict/haplotype", actor_type, actor_id, provenance="haplotype", started_at=t0)
    return res


@app.post("/api/v1/predict/ism", response_model=ISMResponse, tags=["prediction"])
def predict_ism(
    payload: ISMRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Run ±25 bp In Silico Mutagenesis (ISM), motif scanning, and perturbation simulation."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        res = get_adapter().run_ism_and_perturbation(
            variant_id=payload.variant_id,
            chrom=payload.chrom,
            pos=payload.pos,
            ref=payload.ref,
            alt=payload.alt,
            gene_symbol=payload.gene_symbol,
            cell_state_id=payload.cell_state_id,
            intervention_type=payload.intervention_type,
            window_bp=payload.window_bp,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage(
        "/api/v1/predict/ism",
        actor_type,
        actor_id,
        provenance=str(res.get("data_provenance", "simulated")),
        started_at=t0,
    )
    return res


@app.post(
    "/api/v1/predict/scrna-condition",
    response_model=ScRNAConditionResponse,
    tags=["prediction"],
)
def predict_scrna_condition(
    payload: ScRNAConditionRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Project custom few-shot scRNA-seq markers onto the atlas and predict target effect."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    try:
        result = get_adapter().condition_custom_scrna(payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        save_custom_scrna_profile(
            {
                "profile_name": result["profile_name"],
                "tissue": result["tissue"],
                "gene_symbol": result["gene_symbol"],
                "marker_expression": result["parsed_markers"],
                "matched_reference_states": result["matched_reference_states"][:5],
                "predicted_target_effect": result["predicted_target_effect"],
            }
        )
    except Exception:
        pass
    _safe_log_usage(
        "/api/v1/predict/scrna-condition",
        actor_type,
        actor_id,
        provenance=str(result.get("data_provenance", "simulated")),
        started_at=t0,
    )
    return result


@app.get("/api/v1/predict/sample-h5ad", tags=["prediction"])
def download_sample_h5ad_endpoint() -> Response:
    """Download a valid miniature AnnData (.h5ad) test dataset with 3 immune clusters."""
    data = generate_sample_h5ad_bytes()
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="alphagenome2_sample_immune.h5ad"'},
    )


@app.post("/api/v1/predict/scrna-h5ad", tags=["prediction"])
async def predict_scrna_h5ad_endpoint(
    request: Request,
    file: UploadFile = File(...),
    profile_name: str = Form(default=""),
    tissue: str = Form(default="Uploaded H5AD Cohort"),
    gene_symbol: str = Form(default="ETS2"),
    chrom: str = Form(default="chr21"),
    pos: int = Form(default=39099950),
    ref: str = Form(default="T"),
    alt: str = Form(default="C"),
    cluster_column: Optional[str] = Form(default=None),
    selected_cluster: Optional[str] = Form(default=None),
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Parse an uploaded .h5ad (AnnData/HDF5) file in chunks without blocking the event loop."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )

    chunks = bytearray()
    while True:
        chunk = await file.read(H5AD_READ_CHUNK_BYTES)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > MAX_H5AD_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="上傳之 .h5ad 檔案超過 25 MB 上限。")

    raw_bytes = bytes(chunks)

    try:
        parsed = await run_in_threadpool(
            parse_h5ad_bytes,
            raw_bytes,
            cluster_column=cluster_column or None,
            selected_cluster=selected_cluster or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chosen_name = profile_name.strip() or parsed["selected_cluster"]
    cond_res = await run_in_threadpool(
        get_adapter().condition_custom_scrna,
        {
            "profile_name": chosen_name,
            "tissue": tissue,
            "gene_symbol": gene_symbol,
            "chrom": chrom,
            "pos": pos,
            "ref": ref,
            "alt": alt,
            "marker_expression": parsed["marker_expression"],
        },
    )
    await run_in_threadpool(
        _safe_log_usage,
        "/api/v1/predict/scrna-h5ad",
        actor_type,
        actor_id,
        provenance="h5ad_anndata",
        started_at=t0,
    )
    return {
        "h5ad_summary": {
            "filename": file.filename or "uploaded.h5ad",
            "n_obs": parsed["n_obs"],
            "n_vars": parsed["n_vars"],
            "cluster_column": parsed["cluster_column"],
            "clusters": parsed["clusters"],
            "selected_cluster": parsed["selected_cluster"],
            "top_markers": parsed["top_markers"],
            "cluster_profiles": parsed.get("cluster_profiles", {}),
        },
        "conditioning": cond_res,
    }


@app.get("/api/v1/cellgemma/status", response_model=CellGemmaStatusResponse, tags=["cellgemma"])
def cellgemma_status_endpoint(
    x_cellgemma_endpoint: Optional[str] = Header(default=None),
    x_cellgemma_token: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Return CellGemma runtime mode, GPU endpoint readiness, available decoders, and presets."""
    return get_cellgemma_status(
        override_endpoint=x_cellgemma_endpoint,
        override_token=x_cellgemma_token,
    )


@app.post("/api/v1/cellgemma/perturb", response_model=CellGemmaPerturbResponse, tags=["cellgemma"])
def cellgemma_perturb_endpoint(
    payload: CellGemmaPerturbRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
    x_cellgemma_endpoint: Optional[str] = Header(default=None),
    x_cellgemma_token: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Run two-stage CellGemma cellular perturbation simulation or live GPU worker inference."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_cellgemma_token or x_alphagenome_api_key
    )
    try:
        res = run_cellgemma_perturbation(
            payload,
            override_endpoint=x_cellgemma_endpoint,
            override_token=x_cellgemma_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage(
        "/api/v1/cellgemma/perturb",
        actor_type,
        actor_id,
        provenance=str(res.get("data_provenance", "simulated")),
        started_at=t0,
    )
    return res


@app.post("/api/v1/cellgemma/screen", response_model=CellGemmaScreenResponse, tags=["cellgemma"])
def cellgemma_screen_endpoint(
    payload: CellGemmaScreenRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
    x_cellgemma_endpoint: Optional[str] = Header(default=None),
    x_cellgemma_token: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Run ranked virtual screening across up to 10 drug or CRISPR perturbation candidates."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_cellgemma_token or x_alphagenome_api_key
    )
    try:
        res = run_cellgemma_screen(
            payload,
            override_endpoint=x_cellgemma_endpoint,
            override_token=x_cellgemma_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage(
        "/api/v1/cellgemma/screen",
        actor_type,
        actor_id,
        provenance=str(res.get("data_provenance", "simulated")),
        started_at=t0,
    )
    return res


@app.get("/api/v1/targets/{gene_symbol}/druggability", tags=["druggability"])
def get_target_druggability(
    gene_symbol: str,
    request: Request,
    direction: str = Query(default="upregulation"),
    cell_state: str = Query(default="Inflammatory_Macrophage"),
    causal_prob: float = Query(default=0.92, ge=0.0, le=1.0),
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Evaluate 6-axis target druggability, direction-coupled modalities, and organ safety."""
    get_rate_limiter().check_and_consume(
        request, user=user, allow_byok_boost=False
    )
    return evaluate_target_druggability(
        gene_symbol=gene_symbol,
        direction=direction,
        cell_state=cell_state,
        causal_prob=causal_prob,
    )


@app.get("/api/v1/targets/{gene_symbol}/structure", tags=["structure"])
def get_target_structure_endpoint(
    gene_symbol: str,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Return AlphaFold DB 3D structure metadata, pLDDT confidence, domains, and pockets."""
    get_rate_limiter().check_and_consume(
        request, user=user, allow_byok_boost=False
    )
    return get_target_structure_metadata(gene_symbol)


@app.get("/api/v1/targets/{gene_symbol}/structure/pdb", tags=["structure"])
def get_target_structure_pdb_endpoint(
    gene_symbol: str,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Fetch and cache AlphaFold PDB coordinates for interactive 3D rendering."""
    get_rate_limiter().check_and_consume(
        request, user=user, allow_byok_boost=False
    )
    return fetch_target_pdb_text(gene_symbol)


@app.post("/api/v1/copilot/analyze", tags=["copilot"])
def copilot_analyze_endpoint(
    payload: CopilotAnalyzeRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
    x_gemini_api_key: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    """Run AI Target Co-pilot (Gemini Live or Built-in BioReasoning Engine)."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )
    res = analyze_target_with_copilot(
        question=payload.question,
        case_data=payload.case_data,
        druggability_data=payload.druggability_data,
        ism_data=payload.ism_data,
        structure_data=payload.structure_data,
        perturbation_data=payload.perturbation_data,
        override_gemini_key=x_gemini_api_key,
        history=payload.history,
    )
    _safe_log_usage("/api/v1/copilot/analyze", actor_type, actor_id, provenance=res["engine"], started_at=t0)
    return res


@app.post("/api/v1/copilot/analyze/stream", tags=["copilot"])
async def copilot_analyze_stream_endpoint(
    payload: CopilotAnalyzeRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
    x_alphagenome_api_key: Optional[str] = Header(default=None),
    x_gemini_api_key: Optional[str] = Header(default=None),
) -> StreamingResponse:
    """Stream AI Target Co-pilot analysis via Server-Sent Events (SSE) with disconnect detection."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, byok_api_key=x_alphagenome_api_key
    )

    async def _event_stream() -> AsyncIterator[str]:
        engine_used = "translational_rule_engine"
        sync_gen = stream_copilot_answer(
            question=payload.question,
            case_data=payload.case_data,
            druggability_data=payload.druggability_data,
            ism_data=payload.ism_data,
            structure_data=payload.structure_data,
            perturbation_data=payload.perturbation_data,
            override_gemini_key=x_gemini_api_key,
            history=payload.history,
        )
        try:
            async for event in iterate_in_threadpool(sync_gen):
                if await request.is_disconnected():
                    break
                ev_name = str(event.get("event", "message"))
                ev_data = event.get("data", {})
                if ev_name == "meta" and isinstance(ev_data, dict):
                    engine_used = str(ev_data.get("engine", engine_used))
                yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
        except Exception:
            err_payload = {
                "code": "copilot_stream_error",
                "message": "串流分析途中發生異常，請重試 (Co-pilot stream interrupted).",
            }
            yield f"event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n"
        finally:
            with suppress(Exception):
                sync_gen.close()
            await run_in_threadpool(
                _safe_log_usage,
                "/api/v1/copilot/analyze/stream",
                actor_type,
                actor_id,
                provenance=engine_used,
                started_at=t0,
            )

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/batch/sample-vcf", tags=["batch"])
def get_sample_vcf_endpoint() -> dict[str, Any]:
    """Return a standard VCF v4.2 panel containing 8 benchmark GWAS target variants."""
    vcf_text = get_sample_vcf()
    variant_count = sum(
        1 for line in vcf_text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )
    return {
        "filename": "alphagenome2_gwas_benchmark.vcf",
        "variant_count": variant_count,
        "vcf_text": vcf_text,
    }


@app.post("/api/v1/batch/submit", tags=["batch"])
def submit_batch_endpoint(
    payload: BatchSubmitRequest,
    request: Request,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Parse VCF variants, score cell-state and druggability priority, and persist job."""
    t0 = time.perf_counter()
    actor_type, actor_id, _ = get_rate_limiter().check_and_consume(
        request, user=user, allow_byok_boost=False
    )
    owner_user_id = str(user["user_id"]) if user else None
    try:
        job = submit_batch_job(
            vcf_text=payload.vcf_text,
            target_cell_state=payload.target_cell_state,
            disease_context=payload.disease_context,
            owner_user_id=owner_user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _safe_log_usage("/api/v1/batch/submit", actor_type, actor_id, provenance="batch_vcf", started_at=t0)
    return _normalize_batch_job(job)


@app.get("/api/v1/batch/jobs", tags=["batch"])
def list_batch_jobs_endpoint(
    limit: int = Query(default=50, ge=1, le=200),
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> list[dict[str, Any]]:
    """List persisted batch screening jobs scoped to owner via SQL filtering."""
    if user is not None:
        if user.get("role") == "admin":
            jobs = list_batch_jobs(limit=limit, owner_user_id=None)
        else:
            jobs = list_batch_jobs(limit=limit, owner_user_id=str(user["user_id"]))
    else:
        jobs = list_batch_jobs(limit=limit, anonymous_only=True)
    return [_normalize_batch_job(job) for job in jobs]


@app.get("/api/v1/batch/jobs/{job_id}", tags=["batch"])
def get_batch_job_endpoint(
    job_id: str,
    user: Optional[dict[str, Any]] = Depends(get_optional_current_user),
) -> dict[str, Any]:
    """Retrieve a single batch screening job by ID with tenant ownership enforcement."""
    job = get_batch_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Batch job '{job_id}' not found")

    owner_id = job.get("owner_user_id")
    if owner_id:
        is_owner = user is not None and str(user.get("user_id")) == str(owner_id)
        is_admin = user is not None and user.get("role") == "admin"
        if not (is_owner or is_admin):
            raise HTTPException(status_code=403, detail="無權限檢視其他研究員的批次篩選任務")

    return _normalize_batch_job(job)


@app.post("/api/v1/export/dossier", tags=["export"])
def export_dossier_endpoint(payload: ExportDossierRequest) -> Any:
    """Generate a downloadable target translation dossier in Markdown, JSON, CSV, or printable HTML."""
    try:
        result = generate_dossier_export(
            case_data=payload.case_data,
            druggability_data=payload.druggability_data,
            ism_data=payload.ism_data,
            fmt=payload.fmt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.fmt.strip().lower() == "html":
        return HTMLResponse(
            content=result["content"],
            headers={"Content-Disposition": f'inline; filename="{result["filename"]}"'},
        )
    return result


FRONTEND_DIST_DIR = (Path(__file__).resolve().parents[2] / "frontend" / "dist").resolve()
if (FRONTEND_DIST_DIR / "index.html").is_file():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if (
            full_path
            and candidate.is_file()
            and candidate.is_relative_to(FRONTEND_DIST_DIR)
        ):
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))
