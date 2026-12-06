"""Comprehensive automated integration tests for the 10 platform enhancements."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.routing import Match

import app.main as app_main
import core.claude_agent as claude_agent_mod
import modules.external_fetch as external_fetch_mod
import modules.validation as validation_mod
from app.main import (
    BiologicsMutateRequest,
    EnrichmentRequest,
    FetchTargetRequest,
    MPORankRequest,
    MolSVGRequest,
    PrepLigandRequest,
    PrepReceptorRequest,
    ReceptorPharmacophoreRequest,
    RedockRequest,
    SARMMPRequest,
    agent_chat_stream,
    app,
    cancel_virtual_screen_job,
    compare_runs as api_compare_runs,
    delete_run as api_delete_run,
    export_run_html,
    export_run_pymol,
    fetch_external_target,
    get_virtual_screen_job,
    lookup_pubchem_smiles,
    render_mol_svg,
    run_biologics,
    run_biologics_mutate,
    run_enrichment,
    run_mpo_rank,
    run_prep_ligand,
    run_prep_receptor,
    run_receptor_pharmacophore,
    run_redock,
    run_sar_mmp,
    submit_virtual_screen_job,
)
from core.claude_agent import ClaudeScientistAgent
from core.models import (
    AgentChatRequest,
    BiologicsRequest,
    ExecutionMode,
    PipelineRequest,
    TargetConfig,
    VirtualScreenRequest,
)
from core.pipeline import DrugDiscoveryPipeline
from core.report_export import generate_html_report, generate_pymol_script
from core.storage import RunStorage
from mcp_server.server import (
    analyze_2d_interactions_tool,
    analyze_biologic_developability_tool,
    analyze_sar_mmp_tool,
    extract_receptor_pharmacophore_tool,
    fetch_external_structure_tool,
    run_redocking_validation_tool,
)
from modules.biologics import analyze_biologic_sequence, simulate_point_mutations
from modules.docking import CovDockerAdapter
from modules.external_fetch import (
    fetch_alphafold_pdb,
    fetch_pubchem_smiles,
    fetch_rcsb_pdb,
)
from modules.md_simulation import MDSimulator
from modules.pharmacophore import PHARMACOPHORE_FAMILIES, extract_receptor_pharmacophore
from modules.prep import prepare_ligand, prepare_receptor, smiles_to_svg
from modules.sar_mmp import (
    analyze_matched_molecular_pairs,
    analyze_rgroup_decomposition,
    compute_enrichment_metrics,
    recompute_mpo_ranking,
)
from modules.validation import run_redocking_validation

SEED_KRAS_SMILES = "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1"

TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY"
    "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPS"
    "RFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)


def _make_synthetic_pdb(include_chain_b: bool = False) -> str:
    """Build a valid multi-record synthetic PDB with optional Chain B, metal, ligand, and waters."""
    lines = [
        f"ATOM  {i:5d}  CA  ALA A{i:4d}      {10.0 + i:7.3f} {5.0:7.3f} {2.0:7.3f}  1.00 20.00           C"
        for i in range(1, 13)
    ]
    if include_chain_b:
        lines.extend(
            f"ATOM  {20 + i:5d}  CA  GLY B{i:4d}      {30.0 + i:7.3f} {5.0:7.3f} {2.0:7.3f}  1.00 20.00           C"
            for i in range(1, 6)
        )
        # Metal ion on chain A
        lines.append("HETATM   40 MG    MG A 201      12.000   5.000   2.000  1.00 10.00          MG")
        # Co-crystal ligand on chain A
        lines.append("HETATM   41  C1  LIG A 301      14.000   6.000   2.000  1.00 15.00           C")
        # Proximal water (2.5 A from ALA A1 at x=11, y=5, z=2) and distant water (20 A away)
        lines.append("HETATM   42  O   HOH A 401      11.000   7.500   2.000  1.00 30.00           O")
        lines.append("HETATM   43  O   HOH A 402      11.000  25.000   2.000  1.00 30.00           O")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _parse_sse_events(chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text frames into (event_name, json_payload) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    raw_stream = "".join(chunks)
    for frame in raw_stream.split("\n\n"):
        frame = frame.strip()
        if not frame:
            continue
        ev_name = ""
        data_lines: list[str] = []
        for ln in frame.splitlines():
            if ln.startswith("event:"):
                ev_name = ln[len("event:") :].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[len("data:") :].strip())
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


# ---------------------------------------------------------------------------
# 1. External Database Fetching (modules/external_fetch.py & FastAPI)
# ---------------------------------------------------------------------------


def test_1_external_fetch_and_security_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample_pdb = _make_synthetic_pdb()
    requested_urls: list[str] = []

    class _MockHTTPResponse:
        def __init__(self, status_code: int = 200, text: str = "", json_data: Any = None) -> None:
            self.status_code = status_code
            self._text = text
            self._json = json_data
            self.content = text.encode("utf-8")

        @property
        def text(self) -> str:
            return self._text

        def json(self) -> Any:
            return self._json

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("GET", "https://mock.example/")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=resp)

    class _MockHTTPClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_MockHTTPClient":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        def get(self, url: str, **kwargs: Any) -> _MockHTTPResponse:
            requested_urls.append(url)
            if "files.rcsb.org/download/6OIM.pdb" in url:
                return _MockHTTPResponse(200, text=sample_pdb)
            if "alphafold.ebi.ac.uk/api/prediction/P01116" in url:
                return _MockHTTPResponse(
                    200,
                    json_data=[
                        {
                            "entryId": "AF-P01116-F1",
                            "uniprotAccession": "P01116",
                            "pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P01116-F1-model_v4.pdb",
                        }
                    ],
                )
            if "alphafold.ebi.ac.uk/files/AF-P01116-F1-model_v4.pdb" in url:
                return _MockHTTPResponse(200, text=sample_pdb)
            if "pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/aspirin" in url:
                return _MockHTTPResponse(
                    200,
                    json_data={
                        "PropertyTable": {
                            "Properties": [
                                {
                                    "CID": 2244,
                                    "IsomericSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
                                    "CanonicalSMILES": "CC(=O)Oc1ccccc1C(=O)O",
                                    "MolecularFormula": "C9H8O4",
                                    "MolecularWeight": "180.16",
                                }
                            ]
                        }
                    },
                )
            return _MockHTTPResponse(404, text="Not found")

    monkeypatch.setattr(external_fetch_mod.httpx, "Client", _MockHTTPClient)
    monkeypatch.setattr(external_fetch_mod, "DATA_TARGETS_DIR", tmp_path)

    # Direct module calls
    rcsb_res = fetch_rcsb_pdb("6oim", save=True)
    assert rcsb_res["pdb_id"] == "6OIM"
    assert rcsb_res["source"] == "rcsb"
    assert rcsb_res["atom_count"] == 12
    assert (tmp_path / "6OIM.pdb").is_file()

    af_res = fetch_alphafold_pdb("p01116", save=True)
    assert af_res["pdb_id"] == "AF_P01116"
    assert af_res["uniprot_id"] == "P01116"
    assert af_res["source"] == "alphafold"
    assert af_res["atom_count"] == 12
    assert (tmp_path / "AF_P01116.pdb").is_file()

    pubchem_res = fetch_pubchem_smiles("aspirin")
    assert pubchem_res["cid"] == 2244
    assert pubchem_res["smiles"] == "CC(=O)OC1=CC=CC=C1C(=O)O"
    assert pubchem_res["canonical_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert pubchem_res["formula"] == "C9H8O4"
    assert pubchem_res["mw"] == 180.16

    # Path traversal & invalid ID protection
    for bad_id in ("", "../escape", "sub/dir", r"sub\dir", "bad.id", "A" * 40):
        with pytest.raises(ValueError):
            fetch_rcsb_pdb(bad_id, save=False)
        with pytest.raises(ValueError):
            fetch_alphafold_pdb(bad_id, save=False)

    with pytest.raises(ValueError):
        fetch_pubchem_smiles("")

    # FastAPI endpoints (/api/targets/fetch & /api/utils/pubchem)
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    assert "/api/targets/fetch" in registered_paths
    assert "/api/utils/pubchem" in registered_paths

    api_rcsb = fetch_external_target(FetchTargetRequest(source="rcsb", identifier="6OIM", save=False))
    assert api_rcsb["pdb_id"] == "6OIM" and api_rcsb["saved_path"] is None

    api_af = fetch_external_target(FetchTargetRequest(source="alphafold", identifier="P01116", save=False))
    assert api_af["pdb_id"] == "AF_P01116"

    with pytest.raises(HTTPException) as bad_fetch_exc:
        fetch_external_target(FetchTargetRequest(source="rcsb", identifier="../evil", save=False))
    assert bad_fetch_exc.value.status_code == 422

    api_pub = lookup_pubchem_smiles("aspirin")
    assert api_pub["cid"] == 2244

    with pytest.raises(HTTPException) as missing_pub_exc:
        lookup_pubchem_smiles("nonexistent_compound_xyz")
    assert missing_pub_exc.value.status_code == 422
    assert any("6OIM.pdb" in u for u in requested_urls)


# ---------------------------------------------------------------------------
# 2. Ligand & Receptor Preparation + 2D SVG (modules/prep.py & FastAPI)
# ---------------------------------------------------------------------------


def test_2_prep_ligand_receptor_and_svg_endpoints() -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for ep in ("/api/utils/mol-svg", "/api/utils/prep-ligand", "/api/utils/prep-receptor"):
        assert ep in registered_paths

    # Ligand desalting + protonation at pH 7.4 (aliphatic amine -> +1, carboxylic acid -> -1)
    amine_salt = prepare_ligand("CCN(CC)CC.Cl", ph=7.4)
    assert "." not in amine_salt["standardized_smiles"]
    assert amine_salt["formal_charge_ph74"] == 1
    assert any("desalted" in c for c in amine_salt["changes"])
    assert any("protonated" in c for c in amine_salt["changes"])

    acid_res = prepare_ligand("CC(=O)O", ph=7.4)
    assert acid_res["formal_charge_ph74"] == -1
    acid_low_ph = prepare_ligand("CC(=O)O", ph=2.0)
    assert acid_low_ph["formal_charge_ph74"] == 0

    # Zwitterion neutralization in standardized_smiles
    zwitter = prepare_ligand("[NH3+]CC(=O)[O-]", ph=7.4)
    assert zwitter["standardized_smiles"] == "NCC(=O)O"

    # Stereoisomer enumeration (2 chiral centers -> 4 stereoisomers)
    iso_res = prepare_ligand("CC(O)C(N)C(=O)O", ph=7.4, enumerate_stereoisomers=True, max_isomers=8)
    assert len(iso_res["stereoisomers"]) == 4

    # Receptor preparation: chain filter, ligand removal, metal retention, proximal water cutoff
    complex_pdb = _make_synthetic_pdb(include_chain_b=True)
    rec_clean = prepare_receptor(
        pdb_content=complex_pdb,
        chains=["A"],
        keep_metals=True,
        keep_waters_within_a=4.0,
        remove_ligands=True,
    )
    assert rec_clean["available_chains"] == ["A", "B"]
    assert rec_clean["kept_chains"] == ["A"]
    assert "MG" in rec_clean["detected_metals"]
    assert "LIG" in rec_clean["detected_ligands"]
    assert rec_clean["water_count_before"] == 2
    assert rec_clean["water_count_kept"] == 1
    assert "MG A 201" in rec_clean["cleaned_pdb"]
    assert "LIG A 301" not in rec_clean["cleaned_pdb"]
    assert "HOH A 401" in rec_clean["cleaned_pdb"]
    assert "HOH A 402" not in rec_clean["cleaned_pdb"]
    assert "GLY B" not in rec_clean["cleaned_pdb"]

    # Toggle remove_ligands=False and keep_metals=False
    rec_keep_lig_no_metal = prepare_receptor(
        pdb_content=complex_pdb,
        chains=["A"],
        keep_metals=False,
        keep_waters_within_a=0.0,
        remove_ligands=False,
    )
    assert "MG A 201" not in rec_keep_lig_no_metal["cleaned_pdb"]
    assert "LIG A 301" in rec_keep_lig_no_metal["cleaned_pdb"]
    assert rec_keep_lig_no_metal["water_count_kept"] == 0

    # 2D SVG rendering (dark vs light mode)
    svg_dark = smiles_to_svg(SEED_KRAS_SMILES, width=260, height=180, dark_mode=True)
    svg_light = smiles_to_svg(SEED_KRAS_SMILES, width=260, height=180, dark_mode=False)
    assert svg_dark.startswith("<svg") and not svg_dark.startswith("<?xml")
    assert svg_light.startswith("<svg") and svg_dark != svg_light
    assert "#FFFFFF" in svg_light.upper()

    # FastAPI endpoints
    api_svg = render_mol_svg(MolSVGRequest(smiles="CCO", width=180, height=120, dark_mode=False))
    assert "<svg" in api_svg["svg"]

    api_lig = run_prep_ligand(PrepLigandRequest(smiles="CCNCC.Br", ph=7.4, enumerate_stereoisomers=False))
    assert api_lig["formal_charge_ph74"] == 1

    api_rec = run_prep_receptor(PrepReceptorRequest(pdb_id="6OIM", chains=["A"], remove_ligands=True))
    assert "A" in api_rec["kept_chains"] and api_rec["atom_count"] > 100

    with pytest.raises(HTTPException) as bad_smi_exc:
        render_mol_svg(MolSVGRequest(smiles="NOT_A_VALID_SMILES_$$$"))
    assert bad_smi_exc.value.status_code == 422


# ---------------------------------------------------------------------------
# 3. Redocking RMSD Validation (modules/validation.py & /api/modules/redock)
# ---------------------------------------------------------------------------


def test_3_redocking_validation_and_traffic_light_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    assert "/api/modules/redock" in registered_paths

    # 1. Real 6OIM redocking via API endpoint
    redock_res = run_redock(RedockRequest(pdb_id="6OIM"))
    assert redock_res["pdb_id"] == "6OIM"
    assert redock_res["ligand_resname"] == "MOV"
    assert redock_res["rmsd_a"] >= 0.0
    assert redock_res["status"] in {"pass", "warning", "fail"}
    assert len(redock_res["crystal_center"]) == 3
    assert "HETATM" in redock_res["redocked_pdb"]
    assert "HETATM" in redock_res["crystal_ligand_pdb"]

    # 2. Verify traffic-light status thresholds (pass < 2.0, 2.0 <= warning <= 3.0, fail > 3.0)
    crystal_block = redock_res["crystal_ligand_pdb"]

    def _shift_pdb_hetatm(pdb_text: str, dx: float) -> str:
        out: list[str] = []
        for ln in pdb_text.splitlines():
            if ln.startswith("HETATM") and len(ln) >= 54:
                x = float(ln[30:38]) + dx
                out.append(f"{ln[:30]}{x:8.3f}{ln[38:]}")
            else:
                out.append(ln)
        return "\n".join(out) + "\n"

    for shift_x, expected_status in ((0.8, "pass"), (2.5, "warning"), (4.5, "fail")):
        shifted_pdb = _shift_pdb_hetatm(crystal_block, shift_x)

        def _mock_dock_suite(*args: Any, _pdb: str = shifted_pdb, **kwargs: Any) -> list[Any]:
            return [SimpleNamespace(pdb_block=_pdb, binding_energy_kcal=-8.5)]

        monkeypatch.setattr(validation_mod, "run_docking_suite", _mock_dock_suite)
        res = run_redocking_validation(pdb_id="6OIM")
        assert abs(res["rmsd_a"] - shift_x) < 0.05
        assert res["status"] == expected_status


# ---------------------------------------------------------------------------
# 4. SAR R-Group / MMP / MPO / Enrichment (modules/sar_mmp.py & FastAPI)
# ---------------------------------------------------------------------------


def test_4_sar_rgroup_mmp_mpo_and_enrichment() -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for ep in ("/api/modules/sar-mmp", "/api/modules/mpo-rank", "/api/modules/enrichment"):
        assert ep in registered_paths

    series = [
        {"mol_id": "SAR-1", "smiles": "O=C(Nc1ccc(F)cc1)c1ccccc1", "dg_fep_kcal": -8.2, "adme_score": 78.0, "docking_kcal": -7.8},
        {"mol_id": "SAR-2", "smiles": "O=C(Nc1ccc(Cl)cc1)c1ccccc1", "dg_fep_kcal": -9.1, "adme_score": 71.0, "docking_kcal": -8.4},
        {"mol_id": "SAR-3", "smiles": "O=C(Nc1ccc(OC)cc1)c1ccccc1", "dg_fep_kcal": -7.5, "adme_score": 84.0, "docking_kcal": -7.2},
        {"mol_id": "SAR-4", "smiles": "O=C(Nc1ccc(C)cc1)c1ccccc1", "dg_fep_kcal": -8.0, "adme_score": 75.0, "docking_kcal": -7.6},
    ]

    rgd = analyze_rgroup_decomposition(series, core_smiles="O=C(Nc1ccccc1)c1ccccc1")
    assert rgd["core_smiles"]
    assert len(rgd["r_columns"]) >= 1
    assert len(rgd["rows"]) == 4
    assert all(r["matched"] is True for r in rgd["rows"])
    assert rgd["unmatched_count"] == 0

    mmps = analyze_matched_molecular_pairs(series, max_pairs=20)
    assert len(mmps) >= 3
    assert ">>" in mmps[0]["transformation"]
    assert mmps[0]["delta_dg_fep"] is not None
    assert mmps[0]["delta_adme_score"] is not None
    assert mmps[0]["delta_esol_logs"] is not None

    api_sar = run_sar_mmp(SARMMPRequest(molecules=series, core_smiles="O=C(Nc1ccccc1)c1ccccc1", max_pairs=10))
    assert api_sar["rgroup"]["unmatched_count"] == 0
    assert len(api_sar["mmps"]) >= 3

    # MPO re-ranking: changing weights flips rank #1 vs #2
    leads = [
        {
            "mol_id": "LEAD-AFF",
            "dg_fep_kcal": -12.5,
            "adme_score": 25.0,
            "pocket_stability_score": 60.0,
            "esol_logs": -6.0,
            "bbb_prob": 0.2,
            "herg_risk": 0.6,
        },
        {
            "mol_id": "LEAD-ADME",
            "dg_fep_kcal": -6.0,
            "adme_score": 96.0,
            "pocket_stability_score": 60.0,
            "esol_logs": -2.0,
            "bbb_prob": 0.8,
            "herg_risk": 0.1,
        },
    ]
    aff_ranked = recompute_mpo_ranking(
        leads,
        weights={"affinity": 0.90, "adme": 0.05, "md": 0.05, "solubility": 0.0, "bbb": 0.0, "herg_safety": 0.0},
    )
    adme_ranked = run_mpo_rank(
        MPORankRequest(
            leads=leads,
            weights={"affinity": 0.05, "adme": 0.90, "md": 0.05, "solubility": 0.0, "bbb": 0.0, "herg_safety": 0.0},
        )
    )["leads"]
    assert aff_ranked[0]["mol_id"] == "LEAD-AFF" and aff_ranked[0]["rank"] == 1
    assert adme_ranked[0]["mol_id"] == "LEAD-ADME" and adme_ranked[0]["rank"] == 1
    assert aff_ranked[0]["mpo_score"] != adme_ranked[0]["mpo_score"]

    # Enrichment ROC-AUC & EF
    perfect_hits = [{"mol_id": f"M-{i}"} for i in range(1, 21)]
    perfect_enr = compute_enrichment_metrics(perfect_hits, active_ids=["M-1", "M-2"])
    assert 0.0 <= perfect_enr["roc_auc"] <= 1.0
    assert perfect_enr["roc_auc"] == 1.0
    assert perfect_enr["ef_10pct"] == 10.0

    mixed_enr = run_enrichment(EnrichmentRequest(hits=perfect_hits, active_ids=["M-1", "M-10", "M-20"]))
    assert 0.0 <= mixed_enr["roc_auc"] <= 1.0
    assert mixed_enr["found_actives"] == 3


# ---------------------------------------------------------------------------
# 5. Receptor-Based 3D Pharmacophore (modules/pharmacophore.py & FastAPI)
# ---------------------------------------------------------------------------


def test_5_receptor_based_pharmacophore() -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    assert "/api/modules/receptor-pharmacophore" in registered_paths

    res = extract_receptor_pharmacophore(pdb_id="6OIM", radius=8.0)
    assert res["pdb_id"] == "6OIM"
    assert len(res["pocket_center"]) == 3
    assert res["total_features"] > 0
    assert sum(res["feature_counts"].values()) == res["total_features"]
    for feat in res["features"]:
        assert feat["family"] in PHARMACOPHORE_FAMILIES
        assert str(feat["type"]).startswith("ReceptorComplement-")
        assert feat["receptor_residue"]

    api_res = run_receptor_pharmacophore(
        ReceptorPharmacophoreRequest(pdb_id="6OIM", pocket_center=res["pocket_center"], radius=7.5)
    )
    assert api_res["total_features"] > 0


# ---------------------------------------------------------------------------
# 6. MD Trajectory Multi-MODEL PDB Export (modules/md_simulation.py)
# ---------------------------------------------------------------------------


def test_6_md_trajectory_multimodel_pdb_output() -> None:
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    pose = CovDockerAdapter().dock("MOL-MD-TRAJ", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    md_res = MDSimulator().simulate(pose, duration_ns=10.0, execution_mode=ExecutionMode.LOCAL)

    traj_frames = md_res.execution_artifact.get("trajectory_frames")
    traj_pdb = md_res.execution_artifact.get("trajectory_pdb", "")
    assert isinstance(traj_frames, int) and traj_frames >= 2
    assert re.search(r"^MODEL\s+1\b", traj_pdb, re.MULTILINE)
    assert "ENDMDL" in traj_pdb
    assert traj_pdb.count("ENDMDL") == traj_frames


# ---------------------------------------------------------------------------
# 7. Biologics 3D SASA-SAP & Point Mutations (modules/biologics.py & FastAPI)
# ---------------------------------------------------------------------------


def test_7_biologics_3d_sasa_sap_and_point_mutations() -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    assert "/api/modules/biologics/mutate" in registered_paths

    # 3D SASA-weighted SAP using 6OIM PDB content
    pdb_6oim = (Path(__file__).resolve().parent.parent / "data" / "targets" / "6OIM.pdb").read_text(encoding="utf-8")
    bio_3d = analyze_biologic_sequence(
        TRASTUZUMAB_VH,
        name="Trastuzumab-3D",
        is_antibody=True,
        pdb_content=pdb_6oim,
    )
    assert len(bio_3d["sasa_3d_profile"]) > 50
    assert bio_3d["sasa_weighted_sap_score"] is not None
    assert 0.0 <= bio_3d["sasa_weighted_sap_score"] <= 1.0
    sample_entry = bio_3d["sasa_3d_profile"][0]
    assert {"rsasa", "sap_contribution", "exposed"}.issubset(sample_entry.keys())

    api_bio_3d = run_biologics(
        BiologicsRequest(sequence=TRASTUZUMAB_VH, name="API-3D", is_antibody=True, pdb_content=pdb_6oim)
    )
    assert api_bio_3d["sasa_weighted_sap_score"] == bio_3d["sasa_weighted_sap_score"]

    # Point mutation removing NG deamidation hotspot in Trastuzumab VH (N55Q)
    assert TRASTUZUMAB_VH[54:56] == "NG"
    mut_res = simulate_point_mutations(
        sequence=TRASTUZUMAB_VH,
        mutations=["H:N55Q"],
        name="Trastuzumab-N55Q",
        is_antibody=True,
        light_chain_sequence=TRASTUZUMAB_VL,
    )
    assert isinstance(mut_res["delta_score"], float)
    assert any(
        p["type"] == "Deamidation" and p["motif"] == "NG" and p["position"] == 55
        for p in mut_res["resolved_ptms"]
    )
    assert mut_res["mutant"]["developability_score"] >= mut_res["wild_type"]["developability_score"]

    api_mut = run_biologics_mutate(
        BiologicsMutateRequest(
            sequence=TRASTUZUMAB_VH,
            mutations=["N55Q"],
            light_chain_sequence=TRASTUZUMAB_VL,
        )
    )
    assert len(api_mut["resolved_ptms"]) >= 1

    # Invalid mutation position / WT mismatch raises ValueError & HTTP 422
    for bad_mut in ("H:N999Q", "H:A55Q", "INVALID_MUT"):
        with pytest.raises(ValueError):
            simulate_point_mutations(TRASTUZUMAB_VH, mutations=[bad_mut])
        with pytest.raises(HTTPException) as bad_mut_exc:
            run_biologics_mutate(BiologicsMutateRequest(sequence=TRASTUZUMAB_VH, mutations=[bad_mut]))
        assert bad_mut_exc.value.status_code == 422


# ---------------------------------------------------------------------------
# 8. Persistent RunStorage & HTML/PyMOL Export & Route Ordering
# ---------------------------------------------------------------------------


def test_8_run_storage_report_export_and_compare_route_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Verify /api/runs/compare precedes /api/runs/{run_id} and matches compare_runs endpoint
    route_paths = [getattr(r, "path", None) for r in app.router.routes]
    assert "/api/runs/compare" in route_paths
    assert "/api/runs/{run_id}" in route_paths
    assert route_paths.index("/api/runs/compare") < route_paths.index("/api/runs/{run_id}")

    compare_scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/runs/compare",
        "query_string": b"run_a=run-1&run_b=run-2",
        "headers": [],
    }
    matched_endpoint = None
    for route in app.router.routes:
        match, _ = route.matches(compare_scope)
        if match == Match.FULL:
            matched_endpoint = getattr(route, "endpoint", None)
            break
    assert matched_endpoint is api_compare_runs

    temp_pipeline = DrugDiscoveryPipeline(runs_dir=tmp_path)
    try:
        rep_a = temp_pipeline.run_pipeline(
            PipelineRequest(
                project_name='XSS <script>alert("xss")</script> Project A',
                seed_smiles=SEED_KRAS_SMILES,
                num_candidates=2,
                md_top_k=1,
                use_bionemo_nim=False,
                ask_claude_analysis=False,
            )
        )
        rep_b = temp_pipeline.run_pipeline(
            PipelineRequest(
                project_name="Project B",
                seed_smiles="C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1",
                num_candidates=2,
                md_top_k=1,
                use_bionemo_nim=False,
                ask_claude_analysis=False,
            )
        )

        # Dual write: SQLite + JSON
        assert (tmp_path / "aidocking.db").is_file()
        assert (tmp_path / f"{rep_a.run_id}.json").is_file()
        assert (tmp_path / f"{rep_b.run_id}.json").is_file()

        # Fresh RunStorage reads back from SQLite
        reopened = RunStorage(runs_dir=tmp_path)
        try:
            loaded_a = reopened.get_run(rep_a.run_id)
            assert loaded_a is not None and loaded_a.run_id == rep_a.run_id
            listed = reopened.list_runs(limit=10)
            listed_ids = {item["run_id"] for item in listed}
            assert {rep_a.run_id, rep_b.run_id}.issubset(listed_ids)

            cmp_res = reopened.compare_runs(rep_a.run_id, rep_b.run_id)
            assert cmp_res["target_comparison"]["same_pdb"] is True
            assert "delta_score" in cmp_res
            assert 0.0 <= cmp_res["jaccard_similarity"] <= 1.0
        finally:
            reopened.close()

        # API compare / export HTML / export PyMOL / delete
        monkeypatch.setattr(app_main, "_pipeline", temp_pipeline)

        api_cmp = api_compare_runs(rep_a.run_id, rep_b.run_id)
        assert api_cmp["run_a"]["run_id"] == rep_a.run_id

        # HTML single-file report with XSS escaping + sanitized embedded SVG
        malicious_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80">'
            '<script>alert("svg-xss")</script>'
            '<circle cx="40" cy="40" r="20" onload="alert(1)"/></svg>'
        )
        rep_a.claude_sar_summary = 'Test <img src=x onerror="alert(1)"> & <script>evil()</script>'
        top_mol_id = rep_a.lead_ranking[0].mol_id
        html_doc = generate_html_report(rep_a, mol_svgs={top_mol_id: malicious_svg})
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
        assert "<script>alert" not in html_doc
        assert "<script>evil()" not in html_doc
        assert "onload=" not in html_doc
        assert "<svg" in html_doc

        html_resp = export_run_html(rep_a.run_id)
        assert "<!DOCTYPE html>" in html_resp.body.decode("utf-8")
        assert "<svg" in html_resp.body.decode("utf-8")

        # PyMOL .pml export
        pml_text = generate_pymol_script(
            pdb_block=rep_a.docking_poses[0].pdb_block,
            mol_id=top_mol_id,
            target_name=rep_a.target.target_name,
            covalent_residue=rep_a.target.covalent_residue,
            interacting_residues=rep_a.docking_poses[0].interacting_residues,
        )
        assert "cmd.read_pdbstr(pdb_data" in pml_text
        assert "select receptor" in pml_text
        assert "select ligand" in pml_text
        assert "covalent_res" in pml_text

        pml_resp = export_run_pymol(rep_a.run_id)
        assert "cmd.read_pdbstr" in pml_resp.body.decode("utf-8")

        # Delete run removes from both SQLite and JSON
        del_res = api_delete_run(rep_b.run_id)
        assert del_res == {"deleted": True, "run_id": rep_b.run_id}
        assert not (tmp_path / f"{rep_b.run_id}.json").exists()
        assert temp_pipeline.get_run(rep_b.run_id) is None
        assert temp_pipeline._storage.delete_run(rep_b.run_id) is False
    finally:
        temp_pipeline._storage.close()


# ---------------------------------------------------------------------------
# 9. Asynchronous Virtual Screening Job Queue (app/main.py)
# ---------------------------------------------------------------------------


def test_9_async_virtual_screening_job_queue_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for ep in ("/api/jobs/virtual-screen", "/api/jobs/vs/{job_id}", "/api/jobs/vs/{job_id}/cancel"):
        assert ep in registered_paths

    compounds = [
        {"mol_id": "VS-1", "smiles": SEED_KRAS_SMILES},
        {"mol_id": "VS-2", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ]
    queued = submit_virtual_screen_job(
        VirtualScreenRequest(
            compounds=compounds,
            min_adme_score=20.0,
            min_esol_logs=-8.0,
            max_lipinski=2,
            dock_top_k=2,
        )
    )
    job_id = queued["job_id"]
    assert queued["status"] == "queued"

    deadline = time.monotonic() + 30.0
    state = get_virtual_screen_job(job_id)
    while state["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        state = get_virtual_screen_job(job_id)

    assert state["status"] == "completed", f"Unexpected VS job state: {state}"
    assert state["progress_pct"] == 100
    assert state["result"]["funnel"]["total_input"] == 2
    assert len(state["result"]["hits"]) == 2

    with pytest.raises(HTTPException) as bad_exc:
        get_virtual_screen_job("../evil")
    assert bad_exc.value.status_code == 400
    with pytest.raises(HTTPException) as missing_exc:
        get_virtual_screen_job("vs-missing-001")
    assert missing_exc.value.status_code == 404

    # Controlled cancellation check
    started_evt = threading.Event()
    release_evt = threading.Event()

    def _slow_vs(**kwargs: Any) -> dict[str, Any]:
        started_evt.set()
        release_evt.wait(timeout=5.0)
        return {"funnel": {"total_input": 1}, "hits": []}

    monkeypatch.setattr(app_main, "run_virtual_screening", _slow_vs)
    cancel_queued = submit_virtual_screen_job(VirtualScreenRequest(compounds=[compounds[0]], dock_top_k=1))
    cancel_id = cancel_queued["job_id"]
    assert started_evt.wait(timeout=5.0)
    cancel_resp = cancel_virtual_screen_job(cancel_id)
    assert cancel_resp["job_id"] == cancel_id
    release_evt.set()

    deadline = time.monotonic() + 5.0
    cancelled_state = get_virtual_screen_job(cancel_id)
    while cancelled_state["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        cancelled_state = get_virtual_screen_job(cancel_id)
    assert cancelled_state["status"] == "cancelled"


# ---------------------------------------------------------------------------
# 10. Native Tool-Calling Agent & SSE + All New/Upgraded MCP Tools
# ---------------------------------------------------------------------------


def test_10_native_tool_calling_sse_and_mcp_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    claude_agent_mod._local_backend_cache.clear()

    # 10A. OpenAI-compatible multi-step tool calling + SSE streaming
    openai_step = 0

    class _FakeLLMResp:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeOpenAIClient:
        def get(self, url: str, **kwargs: Any) -> _FakeLLMResp:
            return _FakeLLMResp({"data": [{"id": "mock-tool-llm"}]})

        def post(self, url: str, **kwargs: Any) -> _FakeLLMResp:
            nonlocal openai_step
            openai_step += 1
            if openai_step == 1:
                return _FakeLLMResp({
                    "choices": [{
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "detect_binding_pockets",
                                    "arguments": json.dumps({"pdb_id": "6OIM", "top_k": 2}),
                                },
                            }],
                        }
                    }]
                })
            if openai_step == 2:
                return _FakeLLMResp({
                    "choices": [{
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "screen_adme",
                                    "arguments": json.dumps({"smiles": SEED_KRAS_SMILES}),
                                },
                            }],
                        }
                    }]
                })
            return _FakeLLMResp({
                "choices": [{
                    "message": {
                        "content": "Completed multi-step pocket detection and ADME screening synthesis."
                    }
                }]
            })

    local_agent = ClaudeScientistAgent(
        local_base_url="https://mock-tool-llm.example/v1",
        local_model="mock-tool-llm",
    )
    monkeypatch.setattr(local_agent, "_get_client", lambda: _FakeOpenAIClient())

    chat_res = local_agent.chat(
        AgentChatRequest(message="Analyze 6OIM pockets then screen SEED_KRAS_SMILES", llm_provider="local")
    )
    assert chat_res.provider == "local-llm-openai"
    assert chat_res.reply == "Completed multi-step pocket detection and ADME screening synthesis."
    assert "Blind 3D Cavity Detector" in chat_res.tools_invoked
    assert "ADMET-AI + RDKit ESOL" in chat_res.tools_invoked
    assert chat_res.structured_results is not None
    assert chat_res.structured_results["module"] == "multi_tool"
    assert len(chat_res.structured_results["tool_calls"]) == 2

    # Reset step counter to test SSE streaming (chat_stream + agent_chat_stream)
    openai_step = 0
    sse_chunks = list(
        local_agent.chat_stream(
            AgentChatRequest(message="Stream multi-step tool calls", llm_provider="local")
        )
    )
    sse_events = _parse_sse_events(sse_chunks)
    ev_names = [name for name, _ in sse_events]
    assert "status" in ev_names
    assert ev_names.count("tool_start") == 2
    assert ev_names.count("tool_result") == 2
    assert "token" in ev_names
    assert ev_names[-1] == "done"
    done_payload = sse_events[-1][1]
    assert len(done_payload["tools_invoked"]) == 2

    monkeypatch.setattr(app_main, "_claude", local_agent)
    stream_resp = agent_chat_stream(AgentChatRequest(message="Stream check", llm_provider="rule"))
    assert isinstance(stream_resp, StreamingResponse)
    assert stream_resp.media_type == "text/event-stream"

    # 10B. Anthropic native tool-calling loop
    ant_step = 0

    class _FakeAnthropicClient:
        def post(self, url: str, **kwargs: Any) -> _FakeLLMResp:
            nonlocal ant_step
            ant_step += 1
            if ant_step == 1:
                return _FakeLLMResp({
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "analyze_pharmacophore",
                        "input": {"reference_smiles": SEED_KRAS_SMILES},
                    }]
                })
            return _FakeLLMResp({
                "content": [{
                    "type": "text",
                    "text": "Anthropic multi-step pharmacophore synthesis complete.",
                }]
            })

    ant_agent = ClaudeScientistAgent(api_key="sk-ant-mock-test")
    monkeypatch.setattr(ant_agent, "_get_client", lambda: _FakeAnthropicClient())
    ant_res = ant_agent.chat(
        AgentChatRequest(message="Run pharmacophore via Anthropic", llm_provider="anthropic")
    )
    assert ant_res.provider == "anthropic-live"
    assert "RDKit 3D Pharmacophore" in ant_res.tools_invoked
    assert ant_res.reply == "Anthropic multi-step pharmacophore synthesis complete."

    # 10C. MCP server new & upgraded tools
    # (i) analyze_biologic_developability_tool: dual-chain + pdb_content & mutations
    pdb_6oim = (Path(__file__).resolve().parent.parent / "data" / "targets" / "6OIM.pdb").read_text(encoding="utf-8")
    bio_dual_mcp = json.loads(
        analyze_biologic_developability_tool(
            sequence=TRASTUZUMAB_VH,
            light_chain_sequence=TRASTUZUMAB_VL,
            pdb_content=pdb_6oim,
        )
    )
    assert bio_dual_mcp["is_dual_chain"] is True
    assert bio_dual_mcp["sasa_weighted_sap_score"] is not None

    bio_mut_mcp = json.loads(
        analyze_biologic_developability_tool(
            sequence=TRASTUZUMAB_VH,
            light_chain_sequence=TRASTUZUMAB_VL,
            mutations=["H:N55Q"],
        )
    )
    assert "resolved_ptms" in bio_mut_mcp and "delta_score" in bio_mut_mcp

    # (ii) analyze_2d_interactions_tool
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    pose = CovDockerAdapter().dock("MOL-MCP-2D", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    inter_mcp = json.loads(analyze_2d_interactions_tool(pdb_block=pose.pdb_block, smiles=SEED_KRAS_SMILES))
    assert inter_mcp["total_interactions"] > 0

    # (iii) extract_receptor_pharmacophore_tool
    rec_ph_mcp = json.loads(extract_receptor_pharmacophore_tool(pdb_id="6OIM", radius=8.0))
    assert rec_ph_mcp["total_features"] > 0

    # (iv) fetch_external_structure_tool (mocked offline)
    class _MCPMockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> "_MCPMockClient":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            return False

        def get(self, url: str, **kwargs: Any) -> _FakeLLMResp:
            if "pubchem" in url:
                return _FakeLLMResp({
                    "PropertyTable": {
                        "Properties": [
                            {"CID": 2244, "IsomericSMILES": "CC(=O)Oc1ccccc1C(=O)O", "MolecularFormula": "C9H8O4", "MolecularWeight": "180.16"}
                        ]
                    }
                })
            sample = _make_synthetic_pdb()
            resp = _FakeLLMResp({})
            resp.text = sample  # type: ignore[attr-defined]
            resp.content = sample.encode("utf-8")  # type: ignore[attr-defined]
            return resp

    monkeypatch.setattr(external_fetch_mod.httpx, "Client", _MCPMockClient)
    monkeypatch.setattr(external_fetch_mod, "DATA_TARGETS_DIR", tmp_path)
    mcp_rcsb = json.loads(fetch_external_structure_tool(source="rcsb", identifier="6OIM", save=False))
    assert mcp_rcsb["pdb_id"] == "6OIM"
    mcp_pub = json.loads(fetch_external_structure_tool(source="pubchem", identifier="aspirin"))
    assert mcp_pub["cid"] == 2244

    # (v) run_redocking_validation_tool
    redock_mcp = json.loads(run_redocking_validation_tool(pdb_id="6OIM"))
    assert redock_mcp["rmsd_a"] >= 0.0 and redock_mcp["status"] in {"pass", "warning", "fail"}

    # (vi) analyze_sar_mmp_tool
    sar_series = [
        {"mol_id": "S1", "smiles": "O=C(Nc1ccc(F)cc1)c1ccccc1", "dg_fep_kcal": -8.4, "adme_score": 80.0},
        {"mol_id": "S2", "smiles": "O=C(Nc1ccc(Cl)cc1)c1ccccc1", "dg_fep_kcal": -9.0, "adme_score": 74.0},
        {"mol_id": "S3", "smiles": "O=C(Nc1ccc(C)cc1)c1ccccc1", "dg_fep_kcal": -7.8, "adme_score": 76.0},
    ]
    sar_mcp = json.loads(
        analyze_sar_mmp_tool(
            molecules=sar_series,
            core_smiles="O=C(Nc1ccccc1)c1ccccc1",
            active_ids=["S2"],
        )
    )
    assert sar_mcp["rgroup"]["unmatched_count"] == 0
    assert len(sar_mcp["mmp_pairs"]) >= 1
    assert len(sar_mcp["mpo_ranking"]) == 3
    assert sar_mcp["enrichment"]["roc_auc"] >= 0.0
