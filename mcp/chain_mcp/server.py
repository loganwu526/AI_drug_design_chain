"""Chain Orchestrator + DuckDB Federated Lakehouse MCP Server (MCP 2.0 synchronous API)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from mcp.server import MCPServer

mcp = MCPServer(
    name="chain-orchestrator-lakehouse",
    instructions=(
        "End-to-end Gene-to-Lead-to-Clinic orchestrator MCP server for launching runs, "
        "checking 8-stage progress, approving HITL gates, and querying the DuckDB/Parquet lakehouse."
    ),
)


def _orchestrator_base_url() -> str:
    return os.getenv("ORCHESTRATOR_API_URL", "http://127.0.0.1:8010").rstrip("/")


def _http_timeout() -> float:
    return float(os.getenv("MCP_HTTP_TIMEOUT", "60.0"))


@mcp.tool()
def start_gene_to_lead_run_tool(
    gene_symbol: str,
    gwas_variant_id: str | None = None,
    disease_context: str = "Non-Small Cell Lung Cancer (NSCLC)",
    seed_smiles: str | None = None,
    hardware_profile: str = "spark",
    execution_backend: str = "inprocess",
    auto_approve: bool = False,
    covalent_residue: str | None = None,
    project_name: str | None = None,
) -> str:
    """Start an 8-stage Gene-to-Lead-to-Clinic pipeline run on the chain orchestrator."""
    clean_gene = (gene_symbol or "").strip().upper()
    if not clean_gene:
        raise ValueError("gene_symbol must not be empty")
    payload: dict[str, Any] = {
        "project_name": project_name or f"MCP-{clean_gene}-Run",
        "gene_symbol": clean_gene,
        "gwas_variant_id": gwas_variant_id,
        "disease_context": disease_context,
        "seed_smiles": seed_smiles,
        "hardware_profile": hardware_profile,
        "execution_backend": execution_backend,
        "auto_approve": auto_approve,
        "covalent_residue": covalent_residue,
    }
    try:
        with httpx.Client(base_url=_orchestrator_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/chain/runs", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "orchestrator-api",
                "endpoint": "/api/chain/runs",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def get_run_status_tool(run_id: str) -> str:
    """Fetch current 8-stage execution status, gate state, and results for a chain run."""
    clean_id = (run_id or "").strip()
    if not clean_id:
        raise ValueError("run_id must not be empty")
    try:
        with httpx.Client(base_url=_orchestrator_base_url(), timeout=_http_timeout()) as client:
            resp = client.get(f"/api/chain/runs/{clean_id}")
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "orchestrator-api",
                "endpoint": f"/api/chain/runs/{clean_id}",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def approve_gate_tool(
    run_id: str,
    gate_name: str = "gate_modality_confirm",
    approved: bool = True,
    reviewer: str = "mcp-copilot",
) -> str:
    """Approve or reject a Human-in-the-Loop (HITL) gate for a waiting chain run."""
    clean_id = (run_id or "").strip()
    if not clean_id:
        raise ValueError("run_id must not be empty")
    payload = {
        "gate_name": gate_name,
        "approved": approved,
        "reviewer": reviewer,
    }
    try:
        with httpx.Client(base_url=_orchestrator_base_url(), timeout=_http_timeout()) as client:
            resp = client.post(f"/api/chain/runs/{clean_id}/approve", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "orchestrator-api",
                "endpoint": f"/api/chain/runs/{clean_id}/approve",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def query_lakehouse_sql_tool(sql: str) -> str:
    """Execute a read-only SELECT/WITH DuckDB SQL query over federated Parquet views."""
    clean_sql = (sql or "").strip()
    if not clean_sql:
        raise ValueError("sql must not be empty")
    try:
        with httpx.Client(base_url=_orchestrator_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/chain/lakehouse/query", json={"sql": clean_sql})
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "orchestrator-api",
                "endpoint": "/api/chain/lakehouse/query",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")
