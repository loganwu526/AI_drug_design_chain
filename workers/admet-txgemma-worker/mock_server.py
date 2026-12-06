"""Deterministic zero-GPU mock worker for ADMET (41 endpoints) + TxGemma TDC (:8003)."""

from __future__ import annotations

import hashlib
import math
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="ADMET + TxGemma Mock Worker", version="1.0.0")

try:
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, rdMolDescriptors  # type: ignore

    _RDKIT_AVAILABLE = True
    _PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
    _PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    _PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)
    _BASIC_AMINE_SMARTS = Chem.MolFromSmarts(
        "[$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(NP=O);!$(NC=[N,S]);!$(N-[a]);!$([n])]),$([NX4+;!$([n+])])]"
    )
    _ACIDIC_SMARTS = Chem.MolFromSmarts("[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1])]")
    _AMES_SMARTS = Chem.MolFromSmarts("[$([c][N+](=O)[O-]),$([NX3;H2]-[c]),$([N]=[N+]=[N-]),$([N]-[N]=O)]")
except Exception:
    Chem = None
    _RDKIT_AVAILABLE = False
    _PAINS_CATALOG = None
    _BASIC_AMINE_SMARTS = None
    _ACIDIC_SMARTS = None
    _AMES_SMARTS = None


class AdmetPredictRequest(BaseModel):
    mol_id: str = "MOL-1"
    smiles: str = ""
    txgemma_prompt: str = ""
    items: list[dict[str, Any]] = Field(default_factory=list)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _compute_41_endpoints(smiles: str) -> dict[str, Any]:
    """Compute 41 ADMET endpoints via RDKit descriptors/QSAR or deterministic hash fallback."""
    mol = Chem.MolFromSmiles(smiles) if (_RDKIT_AVAILABLE and smiles) else None

    if mol is not None:
        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        rot = int(Lipinski.NumRotatableBonds(mol))
        heavy = max(1, int(mol.GetNumHeavyAtoms()))
        arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        mol_mr = float(Crippen.MolMR(mol))
        labute_asa = float(rdMolDescriptors.CalcLabuteASA(mol))
        n_basic = len(mol.GetSubstructMatches(_BASIC_AMINE_SMARTS)) if _BASIC_AMINE_SMARTS else 0
        n_acidic = len(mol.GetSubstructMatches(_ACIDIC_SMARTS)) if _ACIDIC_SMARTS else 0
        n_ames = len(mol.GetSubstructMatches(_AMES_SMARTS)) if _AMES_SMARTS else 0
        pains_count = len(_PAINS_CATALOG.GetMatches(mol)) if _PAINS_CATALOG else 0
        arom_prop = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy
        formal_charge = int(Chem.GetFormalCharge(mol))
    else:
        digest = hashlib.sha256(smiles.encode("utf-8", errors="replace")).hexdigest()
        u = [int(digest[i : i + 4], 16) / 65535.0 for i in range(0, 32, 4)]
        mw = round(280.0 + u[0] * 220.0, 2)
        logp = round(1.2 + u[1] * 3.4, 3)
        tpsa = round(42.0 + u[2] * 75.0, 2)
        hbd = int(1 + u[3] * 3)
        hba = int(3 + u[4] * 5)
        rot = int(2 + u[5] * 6)
        heavy = max(12, int(mw / 14.0))
        arom_rings = int(1 + u[6] * 3)
        fsp3 = round(0.2 + u[7] * 0.45, 3)
        mol_mr = round(mw * 0.27, 2)
        labute_asa = round(mw * 0.42, 2)
        n_basic = 1 if "N" in smiles and u[3] > 0.5 else 0
        n_acidic = 1 if "C(=O)O" in smiles else 0
        n_ames = 1 if "[N+](=O)[O-]" in smiles else 0
        pains_count = 0
        arom_prop = 0.38
        formal_charge = 0

    logd = round(logp - 0.55 * min(2, n_basic) - 1.15 * min(2, n_acidic), 3)
    esol_logs = round(0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74 * arom_prop, 3)
    sol_mg_ml = round(max(1e-6, (10.0 ** esol_logs) * mw), 6)
    lipinski_violations = sum([mw > 500.0, logp > 5.0, hbd > 5, hba > 10])

    hia_ellipse = ((tpsa - 71.051) / 65.0) ** 2 + ((logp - 2.292) / 3.8) ** 2
    hia_prob = round(_sigmoid(2.4 - 1.15 * hia_ellipse - 0.004 * max(0.0, mw - 500.0)), 3)

    bbb_ellipse = ((tpsa - 38.117) / 41.0) ** 2 + ((logp - 3.177) / 2.6) ** 2
    bbb_prob = round(_sigmoid(1.1 - 1.35 * bbb_ellipse - 0.28 * max(0, hbd - 1)), 3)

    caco2_cm_s = round(max(0.5, min(55.0, 24.5 - 0.16 * max(0.0, tpsa - 55.0) + 1.6 * logd - 1.2 * max(0, hbd - 1))), 2)
    mdck_perm = round(caco2_cm_s * 0.85, 2)
    bioavail_f20 = round(_sigmoid(1.2 - 0.4 * lipinski_violations - 0.005 * max(0.0, tpsa - 90.0)), 3)
    bioavail_f30 = round(_sigmoid(0.8 - 0.45 * lipinski_violations - 0.006 * max(0.0, tpsa - 85.0)), 3)

    pgp_sub = round(_sigmoid(-1.6 + 0.006 * max(0.0, mw - 340.0) + 0.012 * max(0.0, tpsa - 60.0) + 0.35 * n_basic), 3)
    pgp_inh = round(_sigmoid(-2.1 + 0.35 * logp + 0.004 * max(0.0, mw - 380.0)), 3)
    ppb_pct = round(min(99.5, max(35.0, 62.0 + 7.5 * logp - 0.12 * tpsa)), 2)
    vdss_l_kg = round(max(0.15, min(12.0, 0.8 + 0.55 * logp + 1.1 * n_basic - 0.4 * n_acidic)), 3)
    half_life_hr = round(max(0.8, min(36.0, 3.5 + 1.1 * logd + 0.005 * mw)), 2)
    cl_plasma = round(max(1.5, min(85.0, 28.0 - 2.2 * logp + 0.08 * tpsa)), 2)

    cyp1a2_inh = round(_sigmoid(-2.3 + 0.45 * arom_rings + 0.32 * logp - 0.9 * fsp3), 3)
    cyp2c9_inh = round(_sigmoid(-2.5 + 0.38 * logp + 0.25 * arom_rings + 0.6 * n_acidic), 3)
    cyp2c19_inh = round(_sigmoid(-2.2 + 0.35 * logp + 0.008 * mol_mr - 0.015 * tpsa), 3)
    cyp2d6_inh = round(_sigmoid(-2.6 + 0.85 * n_basic + 0.34 * logp + 0.22 * arom_rings), 3)
    cyp3a4_inh = round(_sigmoid(-2.8 + 0.0055 * labute_asa + 0.30 * logp - 0.008 * tpsa), 3)

    cyp2c9_sub = round(_sigmoid(-2.0 + 0.3 * logp + 0.8 * n_acidic), 3)
    cyp2d6_sub = round(_sigmoid(-2.1 + 0.9 * n_basic + 0.2 * arom_rings), 3)
    cyp3a4_sub = round(_sigmoid(-1.8 + 0.004 * mw + 0.25 * logp), 3)

    herg_prob = round(_sigmoid(-2.4 + 0.42 * logp + 0.72 * min(2, n_basic) + 0.25 * arom_rings - 0.008 * tpsa), 3)
    dili_prob = round(_sigmoid(-1.9 + 0.28 * logp + 0.002 * max(0.0, mw - 300.0)), 3)
    ames_prob = round(_sigmoid(-2.3 + 0.35 * arom_rings + 1.35 * min(3, n_ames)), 3)
    clintox_prob = round(_sigmoid(-2.6 + 0.30 * logp + 0.5 * pains_count), 3)
    carcinogenicity_prob = round(_sigmoid(-2.4 + 0.8 * n_ames + 0.2 * arom_rings), 3)
    skin_sens_prob = round(_sigmoid(-2.1 + 0.25 * logp + 0.35 * pains_count), 3)
    resp_tox_prob = round(_sigmoid(-2.3 + 0.22 * logp + 0.4 * n_basic), 3)
    renal_clearance = round(max(0.2, min(15.0, 4.5 - 0.4 * logp + 0.03 * tpsa)), 2)

    adme_score = round(
        max(
            5.0,
            min(
                99.0,
                max(0.0, min(25.0, 25.0 + (esol_logs + 2.0) * 4.0))
                + hia_prob * 25.0
                + 30.0 * (1.0 - 0.45 * herg_prob - 0.35 * ames_prob - 0.20 * dili_prob)
                + max(0.0, 20.0 - 6.0 * lipinski_violations - 3.5 * pains_count - 1.5 * max(0, rot - 8)),
            ),
        ),
        1,
    )

    # 41 explicit ADMET endpoints
    return {
        "mw": round(mw, 2),
        "logp": round(logp, 3),
        "logd": logd,
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rot,
        "heavy_atoms": heavy,
        "aromatic_rings": arom_rings,
        "fsp3": round(fsp3, 3),
        "mol_mr": round(mol_mr, 2),
        "labute_asa": round(labute_asa, 2),
        "formal_charge": formal_charge,
        "esol_logs": esol_logs,
        "solubility_mg_ml": sol_mg_ml,
        "hia_prob": hia_prob,
        "bbb_prob": bbb_prob,
        "caco2_cm_s": caco2_cm_s,
        "mdck_perm": mdck_perm,
        "bioavailability_f20": bioavail_f20,
        "bioavailability_f30": bioavail_f30,
        "pgp_substrate_prob": pgp_sub,
        "pgp_inhib_prob": pgp_inh,
        "ppb_pct": ppb_pct,
        "vdss_l_kg": vdss_l_kg,
        "half_life_hr": half_life_hr,
        "cl_plasma": cl_plasma,
        "renal_clearance": renal_clearance,
        "cyp1a2_inhib_prob": cyp1a2_inh,
        "cyp2c9_inhib_prob": cyp2c9_inh,
        "cyp2c19_inhib_prob": cyp2c19_inh,
        "cyp2d6_inhib_prob": cyp2d6_inh,
        "cyp3a4_inhib_prob": cyp3a4_inh,
        "cyp2c9_substrate_prob": cyp2c9_sub,
        "cyp2d6_substrate_prob": cyp2d6_sub,
        "cyp3a4_substrate_prob": cyp3a4_sub,
        "herg_prob": herg_prob,
        "dili_prob": dili_prob,
        "ames_prob": ames_prob,
        "clintox_prob": clintox_prob,
        "carcinogenicity_prob": carcinogenicity_prob,
        "skin_sens_prob": skin_sens_prob,
        "resp_tox_prob": resp_tox_prob,
        "lipinski_violations": lipinski_violations,
        "pains_count": pains_count,
        "adme_score": adme_score,
    }


def _build_rationale(mol_id: str, ep: dict[str, Any]) -> str:
    flags: list[str] = []
    if ep["herg_prob"] > 0.35:
        flags.append(f"elevated hERG ({ep['herg_prob']:.2f})")
    if ep["dili_prob"] > 0.45:
        flags.append(f"DILI risk ({ep['dili_prob']:.2f})")
    if ep["cyp3a4_inhib_prob"] >= 0.55:
        flags.append(f"CYP3A4 inhibition ({ep['cyp3a4_inhib_prob']:.2f})")
    if ep["esol_logs"] < -5.0:
        flags.append(f"low solubility LogS={ep['esol_logs']:.2f}")
    flag_txt = "; ".join(flags) if flags else "balanced physicochemical and safety profile"
    return (
        f"TxGemma-TDC assessment for {mol_id}: ADME score {ep['adme_score']}/100, "
        f"HIA={ep['hia_prob']:.2f}, BBB={ep['bbb_prob']:.2f}; key notes: {flag_txt}."
    )


def run_mock_admet_txgemma(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure Python deterministic 41-endpoint ADMET + TxGemma rationale worker."""
    items = list(payload.get("items") or [])
    if not items:
        items = [
            {
                "mol_id": payload.get("mol_id") or "MOL-1",
                "smiles": payload.get("smiles") or "",
            }
        ]

    results: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        mol_id = str(it.get("mol_id") or f"MOL-{idx + 1}")
        smiles = str(it.get("smiles") or "").strip()
        endpoints = _compute_41_endpoints(smiles)
        rationale = _build_rationale(mol_id, endpoints)
        results.append(
            {
                "mol_id": mol_id,
                "smiles": smiles,
                "endpoint_count": len(endpoints),
                "admet_endpoints": endpoints,
                "txgemma_rationale": rationale,
            }
        )

    first = results[0] if results else {}
    return {
        "service": "admet-txgemma-worker-mock",
        "rdkit_available": _RDKIT_AVAILABLE,
        "results": results,
        "mol_id": first.get("mol_id"),
        "smiles": first.get("smiles"),
        "admet_endpoints": first.get("admet_endpoints", {}),
        "txgemma_rationale": first.get("txgemma_rationale", ""),
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "admet-txgemma-worker-mock",
        "mode": "cpu_mock",
        "rdkit_available": _RDKIT_AVAILABLE,
    }


@app.post("/predict")
def predict(req: AdmetPredictRequest) -> dict[str, Any]:
    return run_mock_admet_txgemma(req.model_dump())
