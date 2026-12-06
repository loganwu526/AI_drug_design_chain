from __future__ import annotations

import json
import os
import time
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from orchestrator.graph.workflow import LANGGRAPH_AVAILABLE, PIPELINE_STAGES, get_workflow_engine
from orchestrator.tasks.celery_app import CELERY_AVAILABLE

app = FastAPI(
    title="AI Drug Design Chain Orchestrator API",
    version="1.0.0",
    description="Synchronous 8-stage Gene-to-Lead-to-Clinic DAG orchestrator, HITL gates, and DuckDB+Parquet analytical lakehouse.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateRunRequest(BaseModel):
    gene_symbol: str = Field(default="KRAS", min_length=1)
    project_name: str | None = None
    gwas_variant_id: str | None = None
    disease_context: str | None = None
    hardware_profile: str = Field(default="phase1-mock")
    execution_backend: str = Field(default="inprocess")
    auto_approve: bool = Field(default=False)
    covalent_residue: str | None = None
    seed_smiles: str | None = None
    target_chronic_drug_ids: list[str] = Field(default_factory=list)
    custom_smiles: list[str] = Field(default_factory=list)


class ApproveGateRequest(BaseModel):
    gate_name: str | None = None
    approved: bool = Field(default=True)
    approved_by: str = Field(default="chain-operator")
    reviewer: str | None = None
    comment: str = Field(default="")


class LakehouseQueryRequest(BaseModel):
    sql: str = Field(..., min_length=1)
    limit: int = Field(default=200, ge=1, le=5000)


@app.get("/api/chain/health")
def health_check() -> dict[str, Any]:
    engine = get_workflow_engine()
    return {
        "status": "ok",
        "service": "orchestrator-api",
        "port": int(os.environ.get("PORT", "8010")),
        "langgraph_available": LANGGRAPH_AVAILABLE,
        "celery_available": CELERY_AVAILABLE,
        "pipeline_root": str(engine.pipeline_root),
        "duckdb_path": str(engine.lakehouse.db_path),
        "lakehouse_views": engine.lakehouse.list_views(),
        "stages": list(PIPELINE_STAGES),
        "run_count": len(engine.list_runs()),
    }


@app.post("/api/chain/runs")
def create_run(req: CreateRunRequest) -> dict[str, Any]:
    engine = get_workflow_engine()
    try:
        merged_smiles = list(req.custom_smiles)
        if req.seed_smiles and req.seed_smiles.strip() and req.seed_smiles.strip() not in merged_smiles:
            merged_smiles.insert(0, req.seed_smiles.strip())
        return engine.start_run(
            gene_symbol=req.gene_symbol,
            project_name=req.project_name,
            gwas_variant_id=req.gwas_variant_id,
            disease_context=req.disease_context,
            hardware_profile=req.hardware_profile,
            execution_backend=req.execution_backend,
            auto_approve=req.auto_approve,
            target_chronic_drug_ids=req.target_chronic_drug_ids,
            custom_smiles=merged_smiles,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/chain/runs")
def list_runs() -> dict[str, Any]:
    engine = get_workflow_engine()
    runs = engine.list_runs()
    return {"runs": runs, "total": len(runs)}


@app.get("/api/chain/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    engine = get_workflow_engine()
    try:
        return engine.get_run_state(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chain/runs/{run_id}/approve")
def approve_run_gate(run_id: str, req: ApproveGateRequest | None = None) -> dict[str, Any]:
    engine = get_workflow_engine()
    body = req or ApproveGateRequest()
    try:
        return engine.approve_gate(
            run_id=run_id,
            gate_name=body.gate_name,
            approved_by=(body.reviewer or body.approved_by),
            comment=body.comment,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/chain/runs/{run_id}/pareto")
def get_run_pareto(run_id: str) -> dict[str, Any]:
    engine = get_workflow_engine()
    try:
        return engine.get_pareto(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chain/lakehouse/query")
def query_lakehouse(req: LakehouseQueryRequest) -> dict[str, Any]:
    engine = get_workflow_engine()
    try:
        return engine.lakehouse.query_sql(req.sql, limit=req.limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"DuckDB query error: {exc}") from exc


@app.get("/api/chain/runs/{run_id}/stream")
def stream_run_events(
    run_id: str,
    follow: bool = Query(default=False),
) -> StreamingResponse:
    engine = get_workflow_engine()
    try:
        engine.get_run_state(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _event_generator() -> Iterator[str]:
        sent_idx = 0
        polls = 0
        while True:
            state = engine.get_run_state(run_id)
            events = state.get("events", [])
            while sent_idx < len(events):
                ev = events[sent_idx]
                payload = json.dumps({"event_index": sent_idx, **ev}, ensure_ascii=False)
                yield f"event: stage\ndata: {payload}\n\n"
                sent_idx += 1

            summary = json.dumps(
                {
                    "run_id": run_id,
                    "status": state["status"],
                    "current_stage": state["current_stage"],
                    "pending_gate": state.get("pending_gate"),
                    "completed_stages": state.get("completed_stages", []),
                },
                ensure_ascii=False,
            )
            yield f"event: state\ndata: {summary}\n\n"

            if not follow or state["status"] in {"COMPLETED", "FAILED", "WAITING_GATE"} or polls >= 20:
                break
            polls += 1
            time.sleep(0.5)

    return StreamingResponse(_event_generator(), media_type="text/event-stream")
