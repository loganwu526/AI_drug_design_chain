"""Taiwan NHI DDI GraphRAG + Virtual Drug DDI MCP Server (MCP 2.0 synchronous API)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from mcp.server import MCPServer

mcp = MCPServer(
    name="ddi-nhi-graphrag",
    instructions=(
        "Taiwan NHI drug-drug interaction knowledge graph MCP server supporting both "
        "approved prescription checks and stateless virtual drug candidate 2-hop screening."
    ),
)


def _ddi_base_url() -> str:
    return os.getenv("DDI_API_URL", "http://127.0.0.1:8002").rstrip("/")


def _http_timeout() -> float:
    return float(os.getenv("MCP_HTTP_TIMEOUT", "30.0"))


@mcp.tool()
def check_prescription_ddi_tool(drugs: list[str]) -> str:
    """Check clinical drug-drug interactions among existing Taiwan NHI drugs."""
    if not drugs:
        raise ValueError("drugs must contain at least one drug name or ID")
    try:
        with httpx.Client(base_url=_ddi_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/ddi/check", json={"drugs": drugs})
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "ddi-graphrag",
                "endpoint": "/api/ddi/check",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def check_virtual_drug_ddi_tool(
    mol_id: str,
    smiles: str,
    enzyme_modulations: list[dict[str, Any]],
    metabolized_by: list[dict[str, Any]] | None = None,
    target_chronic_drug_ids: list[str] | None = None,
) -> str:
    """Run stateless 2-hop virtual drug DDI screening against chronic NHI medications."""
    payload: dict[str, Any] = {
        "mol_id": mol_id,
        "smiles": smiles,
        "enzyme_modulations": enzyme_modulations,
        "metabolized_by": metabolized_by or [],
        "target_chronic_drug_ids": target_chronic_drug_ids or [],
    }
    try:
        with httpx.Client(base_url=_ddi_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/api/ddi/virtual-screen", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "ddi-graphrag",
                "endpoint": "/api/ddi/virtual-screen",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")
