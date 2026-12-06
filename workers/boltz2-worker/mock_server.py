"""Deterministic zero-GPU mock worker for Boltz-2 v2 affinity & pose rescoring (:8001)."""

from __future__ import annotations

import hashlib
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Boltz-2 Mock Worker", version="1.0.0")


class Boltz2RescoreItem(BaseModel):
    mol_id: str = "MOL-1"
    smiles: str = ""
    protein_sequence: str = ""
    yaml_content: str = ""
    msa_path: str = "empty"


class Boltz2RescoreRequest(BaseModel):
    job_id: str = "boltz2-job"
    target_gene: str = "KRAS"
    items: list[Boltz2RescoreItem] = Field(default_factory=list)
    mol_id: str | None = None
    smiles: str | None = None
    protein_sequence: str | None = None
    yaml_content: str | None = None


def _score_single_item(item: dict[str, Any], target_gene: str = "KRAS") -> dict[str, Any]:
    mol_id = str(item.get("mol_id") or "MOL-1")
    smiles = str(item.get("smiles") or item.get("ligand_smiles") or "")
    seq = str(item.get("protein_sequence") or "")
    yaml_content = str(item.get("yaml_content") or "")

    if "--use_msa_server" in yaml_content:
        raise ValueError("Offline Boltz-2 mock forbids '--use_msa_server'")

    seed = f"{target_gene}|{mol_id}|{smiles}|{len(seq)}"
    digest = hashlib.sha256(seed.encode("utf-8", errors="replace")).hexdigest()
    v1 = int(digest[0:8], 16) / 0xFFFFFFFF
    v2 = int(digest[8:16], 16) / 0xFFFFFFFF
    v3 = int(digest[16:24], 16) / 0xFFFFFFFF
    v4 = int(digest[24:32], 16) / 0xFFFFFFFF

    # Reasonable drug-like bonus for realistic scaffolds
    len_bonus = -0.8 if 18 <= len(smiles) <= 75 else -0.2
    affinity_kcal = round(-6.8 - v1 * 3.8 + len_bonus, 3)
    iptm = round(0.62 + v2 * 0.30, 4)
    ptm = round(0.75 + v3 * 0.21, 4)
    ligand_plddt = round(72.0 + v4 * 22.0, 2)

    return {
        "mol_id": mol_id,
        "smiles": smiles,
        "boltz2_affinity_kcal": affinity_kcal,
        "boltz2_iptm": iptm,
        "boltz2_ptm": ptm,
        "boltz2_ligand_plddt": ligand_plddt,
        "msa_mode": "local_or_empty_offline",
    }


def run_mock_boltz2(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure Python deterministic Boltz-2 v2 rescoring simulation."""
    target_gene = str(payload.get("target_gene") or "KRAS")
    items = list(payload.get("items") or [])
    if not items and (payload.get("smiles") or payload.get("ligand_smiles") or payload.get("yaml_content")):
        items = [
            {
                "mol_id": payload.get("mol_id") or payload.get("job_id") or "MOL-1",
                "smiles": payload.get("smiles") or payload.get("ligand_smiles") or "",
                "protein_sequence": payload.get("protein_sequence") or "",
                "yaml_content": payload.get("yaml_content") or "",
            }
        ]

    scored = [_score_single_item(dict(it), target_gene=target_gene) for it in items]
    top = scored[0] if scored else {}
    return {
        "job_id": payload.get("job_id") or "boltz2-job",
        "target_gene": target_gene,
        "results": scored,
        "boltz2_affinity_kcal": top.get("boltz2_affinity_kcal"),
        "boltz2_iptm": top.get("boltz2_iptm"),
        "boltz2_ptm": top.get("boltz2_ptm"),
        "boltz2_ligand_plddt": top.get("boltz2_ligand_plddt"),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "boltz2-worker-mock",
        "mode": "cpu_mock",
        "offline_msa_enforced": True,
    }


@app.post("/rescore")
def rescore(req: Boltz2RescoreRequest) -> dict[str, Any]:
    return run_mock_boltz2(req.model_dump())
