"""Deterministic zero-GPU mock worker for AiZynthFinder retrosynthesis (:8004)."""

from __future__ import annotations

import hashlib
import os
import sys
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="AiZynthFinder Mock Worker", version="1.0.0")

_SASCORER = None
try:
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import RDConfig, rdMolDescriptors  # type: ignore

    _RDKIT_AVAILABLE = True
    _sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if _sa_dir not in sys.path:
        sys.path.append(_sa_dir)
    import sascorer as _sascorer_mod  # type: ignore

    _SASCORER = _sascorer_mod
except Exception:
    Chem = None
    _RDKIT_AVAILABLE = False


class RetrosynthRequest(BaseModel):
    mol_id: str = "MOL-1"
    smiles: str = Field(..., min_length=1)
    time_limit: int = 60
    max_transforms: int = 5
    stock: str = "zinc"


def _compute_sa_score(smiles: str) -> float:
    if _RDKIT_AVAILABLE and smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            if _SASCORER is not None:
                try:
                    return round(float(_SASCORER.calculateScore(mol)), 3)
                except Exception:
                    pass
            rings = rdMolDescriptors.CalcNumRings(mol)
            spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
            bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
            chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
            heavy = mol.GetNumHeavyAtoms()
            score = 1.6 + 0.045 * heavy + 0.28 * rings + 0.45 * chiral + 0.8 * (spiro + bridge)
            return round(max(1.0, min(10.0, score)), 3)

    digest = hashlib.sha256(smiles.encode("utf-8", errors="replace")).hexdigest()
    return round(2.0 + (int(digest[:4], 16) / 65535.0) * 3.5, 3)


def run_mock_aizynth(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure Python deterministic SA score & AiZynthFinder retrosynthesis tree."""
    mol_id = str(payload.get("mol_id") or "MOL-1")
    smiles = str(payload.get("smiles") or "").strip()
    max_transforms = max(1, min(8, int(payload.get("max_transforms") or 5)))

    sa_score = _compute_sa_score(smiles)
    digest = hashlib.sha256(f"{mol_id}|{smiles}".encode("utf-8", errors="replace")).hexdigest()
    h_val = int(digest[:8], 16)

    solved = sa_score <= 5.8
    steps = max(1, min(max_transforms, int(round(sa_score - 0.8)) + (h_val % 2)))

    # Build deterministic multi-step synthesis tree ending in ZINC stock precursors
    current_tree: dict[str, Any] = {
        "type": "mol",
        "smiles": smiles,
        "in_stock": False,
        "children": [
            {
                "type": "reaction",
                "metadata": {
                    "template_rule": "Amide_coupling_or_Suzuki_Miyaura",
                    "step": 1,
                },
                "children": [
                    {
                        "type": "mol",
                        "smiles": "Nc1ccc(F)cc1",
                        "in_stock": True,
                        "stock": "zinc",
                    },
                    {
                        "type": "mol",
                        "smiles": "O=C(O)c1ccnc(Cl)c1",
                        "in_stock": True,
                        "stock": "zinc",
                    },
                ],
            }
        ],
    }

    if steps >= 3:
        current_tree["children"][0]["children"][1] = {
            "type": "mol",
            "smiles": "O=C(O)c1ccnc(Cl)c1",
            "in_stock": False,
            "children": [
                {
                    "type": "reaction",
                    "metadata": {"template_rule": "Ester_hydrolysis", "step": 2},
                    "children": [
                        {
                            "type": "mol",
                            "smiles": "COC(=O)c1ccnc(Cl)c1",
                            "in_stock": True,
                            "stock": "zinc",
                        }
                    ],
                }
            ],
        }

    return {
        "mol_id": mol_id,
        "smiles": smiles,
        "sa_score": sa_score,
        "aizynth_solved": solved,
        "aizynth_steps": steps,
        "aizynth_route_json": {
            "solved": solved,
            "num_steps": steps,
            "stock": "zinc",
            "tree": current_tree,
        },
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "aizynth-worker-mock",
        "mode": "cpu_mock",
        "rdkit_available": _RDKIT_AVAILABLE,
        "sascorer_available": _SASCORER is not None,
    }


@app.post("/retrosynth")
def retrosynth(req: RetrosynthRequest) -> dict[str, Any]:
    return run_mock_aizynth(req.model_dump())
