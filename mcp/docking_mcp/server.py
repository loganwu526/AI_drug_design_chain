"""Docking Studio + Uni-Dock + Boltz-2 MCP Server (MCP 2.0 synchronous API)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from mcp.server import MCPServer

_DOCKING_STUDIO_ROOT = Path(__file__).resolve().parents[2] / "services" / "docking-studio"

mcp = MCPServer(
    name="docking-unidock-boltz2",
    instructions=(
        "Unified 3D structure-based drug discovery MCP server bridging docking-studio "
        "(pocket detection, CovDocker/Vina docking, SAR/MMP, biologics) plus GPU "
        "Uni-Dock high-throughput screening and Boltz-2 co-folding rescoring."
    ),
)


def _docking_base_url() -> str:
    return os.getenv("DOCKING_API_URL", "http://127.0.0.1:8088").rstrip("/")


def _unidock_base_url() -> str:
    return os.getenv("UNIDOCK_WORKER_URL", "http://127.0.0.1:8002").rstrip("/")


def _boltz2_base_url() -> str:
    return os.getenv("BOLTZ2_WORKER_URL", "http://127.0.0.1:8001").rstrip("/")


def _http_timeout() -> float:
    return float(os.getenv("MCP_HTTP_TIMEOUT", "60.0"))


def _ensure_docking_studio_on_path() -> bool:
    if _DOCKING_STUDIO_ROOT.is_dir():
        root_str = str(_DOCKING_STUDIO_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        return True
    return False


@mcp.tool()
def detect_binding_pockets_tool(
    pdb_id: str | None = "6OIM",
    pdb_content: str | None = None,
    top_k: int = 5,
) -> str:
    """Detect binding pockets via docking-studio module or HTTP API."""
    if os.getenv("DOCKING_USE_HTTP", "").strip().lower() not in {"1", "true", "yes"}:
        if _ensure_docking_studio_on_path():
            try:
                from modules.pocket_detection import detect_binding_pockets

                pockets = detect_binding_pockets(
                    pdb_id=pdb_id, pdb_content=pdb_content, top_k=top_k
                )
                return json.dumps(
                    {
                        "pdb_id": pdb_id,
                        "source": "docking-studio-module",
                        "count": len(pockets),
                        "pockets": pockets,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            except Exception:
                pass

    try:
        with httpx.Client(base_url=_docking_base_url(), timeout=_http_timeout()) as client:
            resp = client.post(
                "/api/modules/detect-pockets",
                json={"pdb_id": pdb_id, "pdb_content": pdb_content, "top_k": top_k},
            )
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "docking-studio",
                "endpoint": "/api/modules/detect-pockets",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def run_molecular_docking_tool(
    smiles: str,
    target_name: str = "KRAS-G12C",
    pdb_id: str = "6OIM",
    covalent_residue: str | None = None,
    engines: list[str] | None = None,
    binding_site_center: list[float] | None = None,
    execution_mode: str = "local",
) -> str:
    """Run CovDocker / AutoDock-Vina docking via docking-studio module or HTTP API."""
    if os.getenv("DOCKING_USE_HTTP", "").strip().lower() not in {"1", "true", "yes"}:
        if _ensure_docking_studio_on_path():
            try:
                from core.models import ExecutionMode, TargetConfig
                from modules.docking import run_docking_suite

                center = (
                    (float(binding_site_center[0]), float(binding_site_center[1]), float(binding_site_center[2]))
                    if binding_site_center and len(binding_site_center) == 3
                    else None
                )
                target = TargetConfig(
                    target_name=target_name,
                    pdb_id=pdb_id,
                    covalent_residue=covalent_residue,
                    binding_site_center=center,
                )
                resolved_engines = engines or (
                    ["CovDocker", "AutoDock-Vina"] if covalent_residue else ["AutoDock-Vina"]
                )
                poses = run_docking_suite(
                    mol_id="MOL-001",
                    smiles=smiles,
                    target=target,
                    engines=resolved_engines,
                    execution_mode=ExecutionMode(execution_mode),
                )
                compact: list[dict[str, Any]] = []
                for p in poses:
                    d = p.model_dump()
                    d.pop("pdb_block", None)
                    compact.append(d)
                return json.dumps(
                    {"source": "docking-studio-module", "poses": compact},
                    ensure_ascii=False,
                    indent=2,
                )
            except Exception:
                pass

    try:
        with httpx.Client(base_url=_docking_base_url(), timeout=_http_timeout()) as client:
            resp = client.post(
                "/api/jobs/pipeline",
                json={
                    "project_name": f"MCP-{target_name}",
                    "seed_smiles": smiles,
                    "target": {
                        "target_name": target_name,
                        "pdb_id": pdb_id,
                        "covalent_residue": covalent_residue,
                        "binding_site_center": binding_site_center,
                    },
                    "docking_engines": engines
                    or (["CovDocker", "AutoDock-Vina"] if covalent_residue else ["AutoDock-Vina"]),
                    "execution_mode": execution_mode,
                },
            )
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "docking-studio",
                "endpoint": "/api/jobs/pipeline",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def analyze_sar_mmp_tool(
    molecules: list[dict[str, Any]],
    core_smiles: str | None = None,
    max_pairs: int = 30,
) -> str:
    """Run R-Group Decomposition and Matched Molecular Pair (MMP) analysis via docking-studio."""
    if os.getenv("DOCKING_USE_HTTP", "").strip().lower() not in {"1", "true", "yes"}:
        if _ensure_docking_studio_on_path():
            try:
                from modules.sar_mmp import (
                    analyze_matched_molecular_pairs,
                    analyze_rgroup_decomposition,
                )

                return json.dumps(
                    {
                        "source": "docking-studio-module",
                        "rgroup": analyze_rgroup_decomposition(
                            molecules=molecules, core_smiles=core_smiles
                        ),
                        "mmp_pairs": analyze_matched_molecular_pairs(
                            molecules=molecules, max_pairs=max_pairs
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            except Exception:
                pass

    try:
        with httpx.Client(base_url=_docking_base_url(), timeout=_http_timeout()) as client:
            resp = client.post(
                "/api/modules/sar-mmp",
                json={"molecules": molecules, "core_smiles": core_smiles, "max_pairs": max_pairs},
            )
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "docking-studio",
                "endpoint": "/api/modules/sar-mmp",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def submit_unidock_batch_tool(
    smiles_list: list[str],
    receptor_pdbqt_path: str | None = None,
    pdb_id: str = "6OIM",
    pocket_center: list[float] | None = None,
    box_size: list[float] | None = None,
    top_k: int = 100,
) -> str:
    """Submit a high-throughput ligand batch to the Uni-Dock GPU screening worker."""
    if not smiles_list:
        raise ValueError("smiles_list must contain at least one SMILES string")
    payload: dict[str, Any] = {
        "smiles_list": smiles_list,
        "pdb_id": pdb_id,
        "receptor_pdbqt_path": receptor_pdbqt_path,
        "pocket_center": pocket_center or [12.0, -4.5, 18.2],
        "box_size": box_size or [22.0, 22.0, 22.0],
        "top_k": top_k,
    }
    try:
        with httpx.Client(base_url=_unidock_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/screen", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "unidock-worker",
                "endpoint": "/screen",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


@mcp.tool()
def rescore_boltz2_tool(
    candidates: list[dict[str, Any]],
    uniprot_id: str = "P01116",
    protein_sequence: str | None = None,
    use_msa_server: bool = False,
) -> str:
    """Rescore top Uni-Dock candidates with offline Boltz-2 flexible co-folding."""
    if use_msa_server:
        raise ValueError("Offline security policy forbids use_msa_server=True inside internal_net.")
    if not candidates:
        raise ValueError("candidates must contain at least one molecule dict")
    payload: dict[str, Any] = {
        "uniprot_id": uniprot_id,
        "protein_sequence": protein_sequence,
        "candidates": candidates,
        "msa": "empty",
        "use_msa_server": False,
    }
    try:
        with httpx.Client(base_url=_boltz2_base_url(), timeout=_http_timeout()) as client:
            resp = client.post("/rescore", json=payload)
            resp.raise_for_status()
            return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.HTTPError as exc:
        return json.dumps(
            {
                "ok": False,
                "service": "boltz2-worker",
                "endpoint": "/rescore",
                "error": str(exc),
            },
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")
