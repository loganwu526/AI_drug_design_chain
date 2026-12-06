"""Deterministic zero-GPU mock worker for UniDock batch docking (:8002)."""

from __future__ import annotations

import hashlib
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="UniDock Mock Worker", version="1.0.0")

try:
    from rdkit import Chem  # type: ignore

    _RDKIT_AVAILABLE = True
except Exception:
    Chem = None
    _RDKIT_AVAILABLE = False

_COVALENT_WARHEAD_SMARTS = ("C=CC(=O)", "C#CC(=O)", "C1CO1", "S(=O)(=O)F")


class UniDockScreenRequest(BaseModel):
    run_id: str = ""
    target_name: str = "KRAS-G12C"
    pdb_id: str = "6OIM"
    covalent_residue: str | None = None
    center: tuple[float, float, float] | None = None
    box_size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    consensus_pockets: list[dict[str, Any]] = Field(default_factory=list)


def _protonate_ph74(smiles: str) -> tuple[str, bool]:
    """Compute pH 7.4 protonated SMILES heuristics using RDKit when available."""
    cleaned = smiles.strip()
    if not _RDKIT_AVAILABLE or not cleaned:
        return cleaned, False

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return cleaned, False

    canon = Chem.MolToSmiles(mol, canonical=True)
    # Detect carboxylic acid -> carboxylate at pH 7.4 or tertiary aliphatic amine -> ammonium
    acid_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    amine_pat = Chem.MolFromSmarts("[NX3;H0,H1,H2;!$(NC=O);!$(NS=O);!$(N-[a]);!$([n])]")
    has_warhead = any(w in canon for w in _COVALENT_WARHEAD_SMARTS)

    if acid_pat and mol.HasSubstructMatch(acid_pat):
        rw = Chem.ReplaceSubstructs(
            mol,
            acid_pat,
            Chem.MolFromSmiles("C(=O)[O-]"),
            replaceAll=False,
        )
        if rw:
            return Chem.MolToSmiles(rw[0], canonical=True), has_warhead

    if amine_pat and mol.HasSubstructMatch(amine_pat):
        # Leave neutral SMILES canonicalized unless explicit charge adjustment is safe
        return canon, has_warhead

    return canon, has_warhead


def run_mock_unidock(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure Python deterministic UniDock batch screening simulation."""
    target_name = str(payload.get("target_name") or "KRAS-G12C")
    pdb_id = str(payload.get("pdb_id") or "6OIM")
    covalent_residue = payload.get("covalent_residue")
    candidates = list(payload.get("candidates") or payload.get("ligands") or [])
    pockets = list(payload.get("consensus_pockets") or [])

    if not pockets:
        center = payload.get("center") or [12.4, -4.8, 18.2]
        pockets = [
            {
                "pocket_id": "CONSENSUS-1",
                "center": [float(center[0]), float(center[1]), float(center[2])],
                "box_size": list(payload.get("box_size") or [22.0, 22.0, 22.0]),
                "consensus_score": 0.86,
                "nucleophilic_residues": [covalent_residue] if covalent_residue else [],
            }
        ]

    results: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        if isinstance(cand, str):
            mol_id = f"LIG-{idx + 1}"
            smiles = cand
        else:
            mol_id = str(cand.get("mol_id") or f"LIG-{idx + 1}")
            smiles = str(cand.get("smiles") or "").strip()

        if not smiles:
            continue

        prot_smiles, has_warhead = _protonate_ph74(smiles)
        digest = hashlib.sha256(f"{pdb_id}|{mol_id}|{prot_smiles}".encode("utf-8")).hexdigest()
        frac = int(digest[:8], 16) / 0xFFFFFFFF

        cov_bonus = -1.65 if (covalent_residue and has_warhead) else 0.0
        unidock_kcal = round(-6.5 - frac * 3.9 + cov_bonus, 3)

        results.append(
            {
                "mol_id": mol_id,
                "smiles": smiles,
                "protonated_smiles_ph74": prot_smiles,
                "unidock_kcal": unidock_kcal,
                "is_covalent": bool(covalent_residue and has_warhead),
                "covalent_residue": covalent_residue if (covalent_residue and has_warhead) else None,
                "pocket_id": pockets[0].get("pocket_id", "CONSENSUS-1"),
            }
        )

    results.sort(key=lambda r: float(r["unidock_kcal"]))
    return {
        "run_id": payload.get("run_id") or "",
        "target_name": target_name,
        "pdb_id": pdb_id,
        "covalent_residue": covalent_residue,
        "consensus_pockets": pockets,
        "results": results,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "unidock-worker-mock",
        "mode": "cpu_mock",
        "rdkit_available": _RDKIT_AVAILABLE,
    }


@app.post("/screen")
def screen(req: UniDockScreenRequest) -> dict[str, Any]:
    return run_mock_unidock(req.model_dump())
