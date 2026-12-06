"""AlphaGenome2 + CellGemma MCP Server (MCP 2.0 synchronous API)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from mcp.server import MCPServer

mcp = MCPServer(
    name="ag2-genomics-cellgemma",
    instructions=(
        "AlphaGenome2 regulatory genomics, target druggability, and CellGemma "
        "single-cell perturbation screening MCP server."
    ),
)


def _ag2_base_url() -> str:
    return os.getenv("AG2_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _http_timeout() -> float:
    return float(os.getenv("MCP_HTTP_TIMEOUT", "30.0"))


@mcp.tool()
def predict_variant_regulatory_tool(
    gene_symbol: str | None = None,
    variant_id: str | None = None,
    query: str | None = None,
    rsid: str | None = None,
    chrom: str | None = None,
    pos: int | None = None,
    ref: str | None = None,
    alt: str | None = None,
    cell_state_id: str | None = None,
    disease: str | None = None,
) -> str:
    """Predict variant regulatory impact, causal target gene, and tissue tracks via AlphaGenome2."""
    payload: dict[str, Any] = {
        k: v
        for k, v in {
            "gene_symbol": gene_symbol,
            "variant_id": variant_id,
            "query": query or variant_id or gene_symbol,
            "rsid": rsid,
            "chrom": chrom,
            "pos": pos,
            "ref": ref,
            "alt": alt,
            "cell_state_id": cell_state_id,
            "disease": disease,
        }.items()
        if v is not None
    }
    try:
        with httpx.Client(base_url=_ag2_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/v1/predict/variant", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "alphagenome2-api",
                "endpoint": "/api/v1/predict/variant",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def evaluate_target_druggability_tool(gene_symbol: str) -> str:
    """Evaluate target druggability, modality routing, and organ safety profile from AlphaGenome2."""
    clean_gene = (gene_symbol or "").strip().upper()
    if not clean_gene:
        raise ValueError("gene_symbol must not be empty")
    try:
        with httpx.Client(base_url=_ag2_base_url(), timeout=_http_timeout()) as client:
            resp = client.get(f"/api/v1/targets/{clean_gene}/druggability")
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "alphagenome2-api",
                "endpoint": f"/api/v1/targets/{clean_gene}/druggability",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def run_cellgemma_screen_tool(
    candidates: list[dict[str, Any]],
    cell_state_id: str = "Inflammatory_Macrophage",
    target_gene: str = "ETS2",
    target_direction: str = "upregulation",
    decoder: str = "tahoe",
    disease_context: str | None = None,
    cell_source_label: str | None = None,
) -> str:
    """Run batch CellGemma perturbation virtual screening against a target cell state."""
    if not candidates:
        raise ValueError("candidates must contain at least one perturbation entry")
    payload: dict[str, Any] = {
        "cell_state_id": cell_state_id,
        "target_gene": target_gene,
        "target_direction": target_direction,
        "decoder": decoder,
        "candidates": candidates,
    }
    if disease_context is not None:
        payload["disease_context"] = disease_context
    if cell_source_label is not None:
        payload["cell_source_label"] = cell_source_label

    try:
        with httpx.Client(base_url=_ag2_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/v1/cellgemma/screen", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "alphagenome2-api",
                "endpoint": "/api/v1/cellgemma/screen",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")
