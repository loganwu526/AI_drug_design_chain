"""Automated unit & integration tests for all 5 modules, pipeline modes, MCP tools, and FastAPI."""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from rdkit import Chem

import app.main as app_main
import core.claude_agent as claude_agent_mod
import modules.pocket_detection as pocket_detection_mod
import modules.virtual_screening as virtual_screening_mod
from app.main import (
    AuthVerifyRequest,
    DockRequest,
    FreeEnergyRequest,
    GenerateRequest,
    MDRequest,
    ScreenRequest,
    _apply_security_headers,
    _auth_rate_limiter,
    _extract_bearer_token,
    agent_chat,
    app,
    cancel_pipeline_job,
    get_pipeline_job,
    get_run,
    get_target_pdb,
    health,
    list_runs,
    run_biologics,
    run_detect_pockets,
    run_dock,
    run_free_energy,
    run_full_pipeline,
    run_generate,
    run_interaction_2d,
    run_md,
    run_pharmacophore,
    run_screen,
    run_virtual_screen,
    serve_dashboard,
    submit_pipeline_job,
    upload_target_pdb,
    verify_auth,
)
from core.bionemo_client import BioNeMoClient, _truncate_pdb_on_lines
from core.claude_agent import ClaudeScientistAgent
from core.executor import ExecutionManager
from core.models import (
    AgentChatRequest,
    BiologicsRequest,
    ExecutionMode,
    Interaction2DRequest,
    PharmacophoreRequest,
    PipelineRequest,
    PocketDetectRequest,
    TargetConfig,
    TargetUploadRequest,
    VirtualScreenRequest,
)
from core.pipeline import DrugDiscoveryPipeline, PipelineCancelledError
from mcp_server.server import (
    analyze_biologic_developability_tool,
    analyze_pharmacophore_tool,
    calculate_binding_free_energy,
    detect_binding_pockets_tool,
    generate_molecular_scaffolds,
    run_full_bionemo_pipeline,
    run_md_simulation,
    run_molecular_docking,
    run_virtual_screening_tool,
    screen_solubility_and_adme,
)
from modules.biologics import analyze_biologic_sequence
from modules.chem_utils import DATA_WORK_DIR, mol_to_pdbqt, smiles_to_3d_mol
from modules.docking import AutodockAdapter, CovDockerAdapter, run_docking_suite
from modules.free_energy import (
    FreeEnergyCalculator,
    _evaluate_ensemble_mmgbsa,
    _select_per_residue_decomposition,
)
from modules.generative import SkeletonGenerator
from modules.md_simulation import MDSimulator
from modules.pharmacophore import (
    analyze_2d_interactions,
    extract_pharmacophore,
    screen_pharmacophore,
)
from modules.pocket_detection import clear_pocket_detect_cache, detect_binding_pockets
from modules.screening import ACIDIC_GROUP_SMARTS, BASIC_AMINE_SMARTS, ADMEScreener
from modules.virtual_screening import (
    export_hits_csv,
    parse_compound_library,
    run_virtual_screening,
)

SEED_KRAS_SMILES = "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1"


def test_module2_skeleton_generator_preserves_warhead() -> None:
    gen = SkeletonGenerator()
    mols = gen.generate(SEED_KRAS_SMILES, mode="scaffold_hopping", num_candidates=5, preserve_warhead=True)
    assert len(mols) == 5
    assert mols[0].mol_id == "MOL-001"
    assert mols[0].warhead_type == "Acrylamide"
    assert all(0.0 <= m.qed <= 1.0 for m in mols)
    assert all(1.0 <= m.sa_score <= 10.0 for m in mols)


def test_module3_solubility_and_adme_screening() -> None:
    screener = ADMEScreener(adme_min_score=40.0, min_esol_logs=-7.0)
    res = screener.screen_one("MOL-001", SEED_KRAS_SMILES)
    assert res.mw > 200.0
    assert -10.0 <= res.esol_logs <= 2.0
    assert res.solubility_mg_ml > 0.0
    assert res.solubility_class in {"High", "Moderate", "Low", "Insoluble"}
    assert "CYP3A4" in res.cyp_inhibition
    assert 0.0 <= res.adme_score <= 100.0


def test_module1_covdocker_and_autodock_outputs_pdb() -> None:
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    cov_pose = CovDockerAdapter().dock("MOL-001", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    vina_pose = AutodockAdapter().dock("MOL-001", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)

    assert cov_pose.is_covalent is True
    assert cov_pose.warhead_type == "Acrylamide"
    assert cov_pose.covalent_bond_distance_a is not None
    assert 1.5 <= cov_pose.covalent_bond_distance_a <= 2.1
    assert cov_pose.binding_energy_kcal < vina_pose.binding_energy_kcal
    assert "ATOM" in cov_pose.pdb_block and "HETATM" in cov_pose.pdb_block and "CONECT" in cov_pose.pdb_block
    assert vina_pose.is_covalent is False


def test_module4_and_module5_md_and_free_energy() -> None:
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    pose = CovDockerAdapter().dock("MOL-001", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)

    md_res = MDSimulator().simulate(pose, duration_ns=50.0, execution_mode=ExecutionMode.REMOTE_HPC)
    assert len(md_res.time_ps) == 25
    assert len(md_res.ligand_rmsd_series) == 25
    assert md_res.pocket_stability_score > 50.0
    assert "LangevinMiddleIntegrator" in md_res.openmm_script
    assert "#SBATCH --gres=gpu:1" in md_res.slurm_script

    fe_res = FreeEnergyCalculator().calculate(pose, md_result=md_res, execution_mode=ExecutionMode.LOCAL)
    assert fe_res.dg_fep_kcal < -5.0
    assert fe_res.predicted_kd_nm > 0.0
    assert fe_res.kinact_ki_m_inv_s_inv is not None and fe_res.kinact_ki_m_inv_s_inv > 0.0
    assert len(fe_res.per_residue_decomposition) >= 4


def test_full_pipeline_across_execution_modes() -> None:
    pipeline = DrugDiscoveryPipeline()
    for mode in (ExecutionMode.LOCAL, ExecutionMode.DOCKER, ExecutionMode.REMOTE_HPC):
        req = PipelineRequest(
            project_name=f"Test-{mode.value}",
            seed_smiles=SEED_KRAS_SMILES,
            num_candidates=4,
            md_top_k=2,
            execution_mode=mode,
            use_bionemo_nim=False,
        )
        report = pipeline.run_pipeline(req)
        assert report.execution_mode == mode
        assert report.funnel_counts["generated"] == 4
        assert report.funnel_counts["md_simulated"] == 2
        assert len(report.lead_ranking) == 2
        assert report.lead_ranking[0].rank == 1
        assert "docker compose" in report.backend_scripts["docker_command"]
        assert "#SBATCH" in report.backend_scripts["slurm_batch_script"]


def test_fastapi_endpoints() -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for expected in (
        "/",
        "/api/health",
        "/api/pipeline/run",
        "/api/modules/generate",
        "/api/modules/screen",
        "/api/modules/dock",
        "/api/modules/md",
        "/api/modules/free-energy",
        "/api/agent/chat",
    ):
        assert expected in registered_paths

    health_data = health()
    assert health_data["status"] == "ok"
    assert len(health_data["modules"]) == 8

    dashboard_resp = serve_dashboard()
    assert dashboard_resp.path.name == "index.html"
    assert "Open-Source Drug Discovery Workbench" in dashboard_resp.path.read_text(encoding="utf-8")

    gen_data = run_generate(GenerateRequest(seed_smiles=SEED_KRAS_SMILES, num_candidates=3, use_bionemo_nim=False))
    assert len(gen_data) == 3

    screen_data = run_screen(ScreenRequest(molecules=[{"mol_id": "MOL-001", "smiles": SEED_KRAS_SMILES}]))
    assert len(screen_data) == 1

    poses = run_dock(DockRequest(mol_id="MOL-001", smiles=SEED_KRAS_SMILES))
    assert len(poses) == 2

    md_res = run_md(MDRequest(pose=poses[0], duration_ns=20.0))
    assert md_res.duration_ns == 20.0

    fe_res = run_free_energy(FreeEnergyRequest(pose=poses[0], md_result=md_res))
    assert fe_res.dg_fep_kcal < 0.0

    pipe_report = run_full_pipeline(
        PipelineRequest(seed_smiles=SEED_KRAS_SMILES, num_candidates=4, md_top_k=2, use_bionemo_nim=False)
    )
    assert len(pipe_report.lead_ranking) == 2
    assert len(pipe_report.docking_poses) >= 4

    chat_res = agent_chat(AgentChatRequest(message="針對 KRAS G12C 設計共價抑制劑並執行對接與自由能計算"))
    assert len(chat_res.tools_invoked) >= 3


def test_mcp_server_tools() -> None:
    scaffolds = json.loads(generate_molecular_scaffolds(SEED_KRAS_SMILES, num_candidates=3))
    assert len(scaffolds) == 3

    adme = json.loads(screen_solubility_and_adme([SEED_KRAS_SMILES]))
    assert len(adme) == 1 and "esol_logs" in adme[0]

    docked = json.loads(run_molecular_docking(SEED_KRAS_SMILES))
    assert len(docked) == 2

    md = json.loads(run_md_simulation(SEED_KRAS_SMILES, duration_ns=20.0))
    assert md["duration_ns"] == 20.0

    fe = json.loads(calculate_binding_free_energy(SEED_KRAS_SMILES))
    assert fe["dg_fep_kcal"] < 0.0

    full = json.loads(run_full_bionemo_pipeline(SEED_KRAS_SMILES, num_candidates=4))
    assert full["funnel_counts"]["generated"] == 4


def test_screening_acidic_smarts_basic_amine_and_solubility_floor() -> None:
    assert ACIDIC_GROUP_SMARTS is not None
    assert BASIC_AMINE_SMARTS is not None

    screener = ADMEScreener(adme_min_score=30.0, min_esol_logs=-8.0)
    ibu = screener.screen_one("IBU", "CC(C)Cc1ccc(cc1)C(C)C(=O)O")
    sulfonic = screener.screen_one("SULF", "Cc1ccc(S(=O)(=O)O)cc1")
    aniline = screener.screen_one("ANIL", "Nc1ccccc1")
    lipophilic = screener.screen_one("LIPO", "CCCCCCCCCCCCCCCCCCCCc1ccccc1")

    assert ibu.logd < ibu.logp
    assert sulfonic.logd < sulfonic.logp
    assert aniline.logd == aniline.logp
    assert lipophilic.solubility_mg_ml > 0.0


def test_pdbqt_four_char_halogen_alignment_and_docking(tmp_path: Path) -> None:
    cl_br_smiles = "O=C(CCl)N1CCN(c2ccc(c(Cl)c2)Br)CC1"
    mol_3d = smiles_to_3d_mol(cl_br_smiles)
    pdbqt_path = mol_to_pdbqt(mol_3d, tmp_path / "halogen_test.pdbqt")
    pdbqt_lines = pdbqt_path.read_text(encoding="utf-8").splitlines()

    four_char_lines = [ln for ln in pdbqt_lines if ln.startswith("ATOM") and ln[12:16] in ("Cl14", "Br16")]
    assert len(four_char_lines) == 2
    for ln in four_char_lines:
        assert abs(float(ln[30:38])) < 1000.0
        assert abs(float(ln[38:46])) < 1000.0
        assert abs(float(ln[46:54])) < 1000.0

    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    poses = run_docking_suite(
        mol_id="MOL-HALO",
        smiles=cl_br_smiles,
        target=target,
        engines=["CovDocker", "AutoDock-Vina"],
        execution_mode=ExecutionMode.LOCAL,
    )
    assert len(poses) == 2
    assert poses[0].engine == "CovDocker" and poses[0].warhead_type == "Chloroacetamide"
    assert poses[1].engine == "AutoDock-Vina" and poses[1].is_covalent is False
    for ln in poses[0].pdb_block.splitlines():
        if ln.startswith("HETATM"):
            assert ln[76:78].strip() in {"C", "N", "O", "Cl", "Br"}

    boronic_pose = AutodockAdapter().dock(
        "MOL-BOR",
        "OB(O)c1ccc(CNC(=O)c2ccccc2)cc1",
        target,
        ExecutionMode.LOCAL,
    )
    assert boronic_pose.binding_energy_kcal < 0.0


def test_docking_suite_reuses_single_vina_and_leaves_no_temp_files(monkeypatch: pytest.MonkeyPatch) -> None:
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    unique_mol_id = "MOL-ISO-999"
    before_work = set(DATA_WORK_DIR.iterdir()) if DATA_WORK_DIR.exists() else set()
    tmp_root = Path(tempfile.gettempdir())
    before_tmp_dirs = {p.name for p in tmp_root.glob(f"vina_{unique_mol_id}_*")}

    vina_calls = 0
    orig_dock = AutodockAdapter.dock

    def counting_dock(self, mol_id, smiles, tgt, execution_mode=ExecutionMode.LOCAL):
        nonlocal vina_calls
        vina_calls += 1
        return orig_dock(self, mol_id, smiles, tgt, execution_mode)

    monkeypatch.setattr(AutodockAdapter, "dock", counting_dock)

    poses = run_docking_suite(
        mol_id=unique_mol_id,
        smiles=SEED_KRAS_SMILES,
        target=target,
        engines=["CovDocker", "AutoDock-Vina"],
        execution_mode=ExecutionMode.LOCAL,
    )
    assert len(poses) == 2
    assert vina_calls == 1

    after_work = set(DATA_WORK_DIR.iterdir()) if DATA_WORK_DIR.exists() else set()
    new_work_files = [p.name for p in (after_work - before_work)]
    assert new_work_files == []
    after_tmp_dirs = {p.name for p in tmp_root.glob(f"vina_{unique_mol_id}_*")}
    assert (after_tmp_dirs - before_tmp_dirs) == set()


def test_still_gb_factor_multi_lambda_fep_and_md_reproducibility() -> None:
    # 1. Verify exact 2x factor (332.0636) in Still GB cross-desolvation for unique lig-rec pairs
    r_dist = 6.0
    q_l, q_r = 1.0, -1.0
    rad_l, rad_r = 1.70, 1.55
    ai_aj = rad_l * rad_r
    f_gb = math.sqrt(r_dist * r_dist + ai_aj * math.exp(-(r_dist * r_dist) / (4.0 * ai_aj)))
    eps_factor = (1.0 / 2.5) - (1.0 / 78.5)
    expected_elec = (332.0636 * q_l * q_r) / (2.5 * r_dist)
    expected_gb_cross = -(332.0636 * eps_factor * q_l * q_r) / f_gb

    ens = _evaluate_ensemble_mmgbsa(
        rec_xyz=np.array([[r_dist, 0.0, 0.0]], dtype=np.float64),
        rec_q=np.array([q_r], dtype=np.float64),
        rec_rad=np.array([rad_r], dtype=np.float64),
        ensemble_arr=np.array([[[0.0, 0.0, 0.0]]], dtype=np.float64),
        lig_q=np.array([q_l], dtype=np.float64),
        lig_rad=np.array([rad_l], dtype=np.float64),
        nb_mask=np.ones((1, 1), dtype=np.float64),
    )
    assert math.isclose(float(ens["elec"][0]), expected_elec, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        float(ens["per_rec_mean"][0] - ens["vdw"][0]),
        expected_elec + expected_gb_cross,
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # 2. Verify deterministic MD simulation seed & multi-lambda FEP temperature scaling
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    pose = CovDockerAdapter().dock("MOL-SEED", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    sim = MDSimulator()
    md_a = sim.simulate(pose, duration_ns=20.0, temperature_k=298.15)
    md_b = sim.simulate(pose, duration_ns=20.0, temperature_k=298.15)
    assert md_a.protein_rmsd_series == md_b.protein_rmsd_series
    assert md_a.ligand_rmsd_series == md_b.ligand_rmsd_series
    assert md_a.potential_energy_series == md_b.potential_energy_series

    fe_calc = FreeEnergyCalculator()
    fe_298 = fe_calc.calculate(pose, md_result=md_a, temperature_k=298.15)
    md_330 = sim.simulate(pose, duration_ns=20.0, temperature_k=330.0)
    fe_330 = fe_calc.calculate(pose, md_result=md_330, temperature_k=330.0)

    assert fe_298.execution_artifact["fep_lambdas"] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    win_dgs = fe_298.execution_artifact["fep_window_dgs_kcal"]
    assert len(win_dgs) == 5 and len(set(win_dgs)) > 1
    assert fe_298.execution_artifact["temperature_k"] == 298.15
    assert fe_330.execution_artifact["temperature_k"] == 330.0
    assert fe_298.kinact_s_inv != fe_330.kinact_s_inv

    decomp = _select_per_residue_decomposition(
        ["GLY10:A", "ASP69:A", "VAL99:B"],
        np.array([-2.4, -1.1, 3.8], dtype=np.float64),
    )
    assert decomp["GLY10:A"] < 0.0 and decomp["VAL99:B"] > 0.0


def test_api_security_runs_persistence_and_422_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _auth_rate_limiter.reset()
    try:
        # 1. WEBUI_ACCESS_TOKEN verification, health redaction, no query-param auth, and rate limit
        monkeypatch.setenv("WEBUI_ACCESS_TOKEN", "secret-token-xyz")
        unauth_health = health(request=None)
        assert unauth_health["auth_required"] is True
        assert unauth_health["authenticated"] is False
        assert "capabilities" not in unauth_health
        assert "local_models" not in unauth_health

        no_header_req = SimpleNamespace(headers={}, query_params={"token": "secret-token-xyz"})
        assert _extract_bearer_token(no_header_req) == ""

        ok_req = SimpleNamespace(
            headers={"Authorization": "Bearer secret-token-xyz"},
            client=SimpleNamespace(host="127.0.0.99"),
        )
        auth_health = health(request=ok_req)
        assert auth_health["auth_required"] is True
        assert auth_health["authenticated"] is True
        assert "capabilities" in auth_health

        assert verify_auth(AuthVerifyRequest(token="wrong-pass"), request=ok_req)["valid"] is False
        assert verify_auth(AuthVerifyRequest(token="secret-token-xyz"), request=ok_req)["valid"] is True

        # Remaining 8 allowed requests in window=10, then 11th raises 429
        for _ in range(8):
            verify_auth(AuthVerifyRequest(token="wrong-pass"), request=ok_req)
        with pytest.raises(HTTPException) as rate_exc:
            verify_auth(AuthVerifyRequest(token="wrong-pass"), request=ok_req)
        assert rate_exc.value.status_code == 429
    finally:
        _auth_rate_limiter.reset()

    # 2. Run history persistence via GET /api/runs and GET /api/runs/{run_id}
    temp_pipeline = DrugDiscoveryPipeline(runs_dir=tmp_path)
    monkeypatch.setattr(app_main, "_pipeline", temp_pipeline)

    report = run_full_pipeline(
        PipelineRequest(
            project_name="Persistence-Test",
            seed_smiles=SEED_KRAS_SMILES,
            num_candidates=3,
            md_top_k=1,
            use_bionemo_nim=False,
            ask_claude_analysis=False,
        )
    )
    assert (tmp_path / f"{report.run_id}.json").is_file()

    runs_listing = list_runs(limit=10)
    assert "runs" in runs_listing and len(runs_listing["runs"]) == 1
    assert runs_listing["runs"][0]["run_id"] == report.run_id

    fetched = get_run(report.run_id)
    assert fetched.run_id == report.run_id
    latest = get_run("latest")
    assert latest.run_id == report.run_id

    with pytest.raises(HTTPException) as not_found_exc:
        get_run("run-nonexistent-00")
    assert not_found_exc.value.status_code == 404

    with pytest.raises(HTTPException) as bad_id_exc:
        get_run("../escape")
    assert bad_id_exc.value.status_code == 400

    # 3. Invalid SMILES 422 handling & mol_id path traversal sanitization
    with pytest.raises(HTTPException) as gen_exc:
        run_generate(GenerateRequest(seed_smiles="NOT_A_VALID_SMILES", use_bionemo_nim=False))
    assert gen_exc.value.status_code == 422

    with pytest.raises(HTTPException) as screen_exc:
        run_screen(ScreenRequest(molecules=[{"mol_id": "MOL-1", "smiles": "INVALID_SMILES"}]))
    assert screen_exc.value.status_code == 422

    bad_dock_req = DockRequest(mol_id="../../evil_id", smiles="INVALID_SMILES")
    assert bad_dock_req.mol_id == "evil_id"
    with pytest.raises(HTTPException) as dock_exc:
        run_dock(bad_dock_req)
    assert dock_exc.value.status_code == 422

    with pytest.raises(HTTPException) as pipe_exc:
        run_full_pipeline(PipelineRequest(seed_smiles="INVALID_SMILES", use_bionemo_nim=False))
    assert pipe_exc.value.status_code == 422


def test_agent_intent_guard_shell_escaping_and_ui_contracts() -> None:
    agent = ClaudeScientistAgent()
    qa_res = agent.chat(
        AgentChatRequest(
            message="為什麼 KRAS G12C 抑制劑常採用 Acrylamide 彈頭？",
            llm_provider="rule",
            history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        ),
        pipeline_runner=None,
    )
    assert qa_res.tools_invoked == []

    slurm = ExecutionManager(ExecutionMode.REMOTE_HPC).build_slurm_script(
        "bad; rm -rf /",
        "python cli.py status",
    )
    assert "rm -rf" not in slurm

    registered = {getattr(route, "path", None) for route in app.routes}
    assert "/api/runs" in registered
    assert "/api/runs/{run_id}" in registered

    de_novo_mols = SkeletonGenerator().generate(SEED_KRAS_SMILES, mode="de_novo", num_candidates=3)
    assert len(de_novo_mols) == 3

    pdb_sample = "\n".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}       1.000   2.000   3.000  1.00 20.00           C"
        for i in range(1, 20)
    )
    line_len = len(pdb_sample.splitlines()[0])
    trimmed = _truncate_pdb_on_lines(pdb_sample, max_chars=250)
    assert trimmed.endswith("END")
    for ln in trimmed.splitlines()[:-1]:
        assert len(ln) == line_len

    root = Path(__file__).resolve().parent.parent
    app_js = (root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    index_html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert ".innerHTML" not in app_js
    assert "drawBidirectionalFEPChart" in app_js
    assert 'value="de_novo"' in index_html
    assert 'id="run-history-select"' in index_html


def test_module6_blind_pocket_detection() -> None:
    pockets = detect_binding_pockets(pdb_id="6OIM", top_k=5)
    assert len(pockets) >= 1
    top = pockets[0]
    assert top["pocket_id"] == "POCKET-1"
    assert len(top["center"]) == 3
    assert len(top["box_size"]) == 3
    assert top["volume_a3"] > 0.0
    assert 0.0 <= top["druggability_score"] <= 1.0
    assert 0.0 <= top["hydrophobic_ratio"] <= 1.0
    assert 0.0 <= top["polar_ratio"] <= 1.0
    assert any("CYS12" in res for p in pockets for res in p["nucleophilic_residues"])

    pdb_path = Path(__file__).resolve().parent.parent / "data" / "targets" / "6OIM.pdb"
    custom_pdb_text = pdb_path.read_text(encoding="utf-8")
    custom_pockets = detect_binding_pockets(pdb_content=custom_pdb_text, top_k=3)
    assert len(custom_pockets) >= 1
    assert custom_pockets[0]["pocket_id"] == "POCKET-1"
    assert math.isclose(custom_pockets[0]["volume_a3"], top["volume_a3"], rel_tol=1e-5)
    assert math.isclose(custom_pockets[0]["druggability_score"], top["druggability_score"], rel_tol=1e-5)


def test_module6_pharmacophore_and_2d_interactions() -> None:
    pharma = extract_pharmacophore(SEED_KRAS_SMILES)
    assert pharma["total_features"] == len(pharma["features"])
    assert pharma["total_features"] >= 4
    assert pharma["distance_matrix_summary"]["pair_count"] > 0
    assert sum(pharma["feature_counts"].values()) == pharma["total_features"]

    candidates = [
        {"mol_id": "SAME", "smiles": SEED_KRAS_SMILES},
        {"mol_id": "ANALOG", "smiles": "C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1"},
        {"mol_id": "ETHANOL", "smiles": "CCO"},
    ]
    screened = screen_pharmacophore(SEED_KRAS_SMILES, candidates, min_fit_score=0.4)
    assert len(screened) == 3
    assert screened[0]["mol_id"] == "SAME"
    assert screened[0]["fit_score"] >= 0.99
    assert screened[0]["passed"] is True
    assert screened[-1]["mol_id"] == "ETHANOL"
    assert screened[-1]["passed"] is False
    assert screened[0]["fit_score"] >= screened[1]["fit_score"] >= screened[2]["fit_score"]

    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    cov_pose = CovDockerAdapter().dock("MOL-2D", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    inter = analyze_2d_interactions(cov_pose.pdb_block, SEED_KRAS_SMILES)
    assert len(inter["ligand_atoms"]) >= 10
    assert len(inter["ligand_bonds"]) >= 10
    assert len(inter["residues"]) >= 1
    assert inter["total_interactions"] >= 1
    assert inter["summary"]["covalent"] >= 1
    assert all("x" in atom and "y" in atom and "symbol" in atom for atom in inter["ligand_atoms"])


def test_module7_virtual_screening_csv_and_sdf() -> None:
    csv_text = (
        "mol_id,smiles\n"
        f"VS-KRAS-1,{SEED_KRAS_SMILES}\n"
        "VS-KRAS-2,C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1\n"
        "VS-BAD,NOT_A_VALID_SMILES\n"
        "VS-ASPIRIN,CC(=O)Oc1ccccc1C(=O)O\n"
    )
    parsed_csv = parse_compound_library(csv_text, file_format="csv", max_compounds=10)
    assert len(parsed_csv) == 3
    assert [c["mol_id"] for c in parsed_csv] == ["VS-KRAS-1", "VS-KRAS-2", "VS-ASPIRIN"]

    sdf_buf = io.StringIO()
    writer = Chem.SDWriter(sdf_buf)
    for mol_id, smi in [
        ("SDF-1", SEED_KRAS_SMILES),
        ("SDF-2", "CC(=O)Oc1ccccc1C(=O)O"),
    ]:
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp("_Name", mol_id)
        writer.write(mol)
    writer.close()
    parsed_sdf = parse_compound_library(sdf_buf.getvalue(), file_format="sdf", max_compounds=10)
    assert len(parsed_sdf) == 2
    assert [c["mol_id"] for c in parsed_sdf] == ["SDF-1", "SDF-2"]

    parsed_smi = parse_compound_library(f"{SEED_KRAS_SMILES} SMI-1\nCCO SMI-2\n", file_format="smi")
    assert len(parsed_smi) == 2

    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    vs_result = run_virtual_screening(
        compounds=parsed_csv,
        target=target,
        min_adme_score=30.0,
        min_esol_logs=-7.5,
        max_lipinski=2,
        dock_top_k=2,
        reference_pharmacophore_smiles=SEED_KRAS_SMILES,
        execution_mode=ExecutionMode.LOCAL,
    )
    assert vs_result["funnel"]["total_input"] == 3
    assert vs_result["funnel"]["valid_smiles"] == 3
    assert vs_result["funnel"]["docked_hits"] >= 1
    assert len(vs_result["hits"]) == 3
    assert vs_result["hits"][0]["rank"] == 1
    assert vs_result["hits"][0]["pharmacophore_fit"] is not None
    assert vs_result["hits"][0]["docking_kcal"] is not None
    assert vs_result["hits"][0]["docking_kcal"] < 0.0
    assert len(vs_result["top_poses"]) >= 1


def test_module8_biologics_developability() -> None:
    trastuzumab_vh = (
        ">Trastuzumab_VH\n"
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY"
        "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
    )
    clean_res = analyze_biologic_sequence(trastuzumab_vh, name="Trastuzumab-VH", is_antibody=True)
    assert clean_res["length"] == 120
    assert clean_res["mw_kda"] > 12.0
    assert 4.0 <= clean_res["isoelectric_point"] <= 11.0
    assert 0.0 <= clean_res["developability_score"] <= 100.0
    assert clean_res["developability_grade"] in {"A", "B", "C", "D"}
    assert len(clean_res["hydropathy_profile"]) > 100
    assert any(p["motif"] == "NG" for p in clean_res["ptm_liabilities"])
    assert any(p["motif"] == "DG" for p in clean_res["ptm_liabilities"])

    risky_seq = "EVQLNGVVDGNKTDPWWWWVVVVVVVVVCMKTVVVVVVVVNGDG"
    risky_res = analyze_biologic_sequence(risky_seq, name="Risky-mAb", is_antibody=True)
    ptm_types = {p["type"] for p in risky_res["ptm_liabilities"]}
    assert "Deamidation" in ptm_types
    assert "Isomerization" in ptm_types
    assert "N-Glycosylation" in ptm_types
    assert len(risky_res["aggregation_hotspots"]) >= 1
    assert risky_res["sap_score"] > clean_res["sap_score"]
    assert risky_res["developability_score"] < clean_res["developability_score"]
    assert len(risky_res["engineering_recommendations"]) >= 1


def test_discovery_studio_fastapi_mcp_and_csp() -> None:
    # 1. Verify all 5 new FastAPI routes are registered
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for expected in (
        "/api/modules/detect-pockets",
        "/api/modules/pharmacophore",
        "/api/modules/interaction-2d",
        "/api/modules/virtual-screen",
        "/api/modules/biologics",
    ):
        assert expected in registered_paths

    # 2. Directly call the 5 synchronous FastAPI route handlers (no TestClient)
    pockets_resp = run_detect_pockets(PocketDetectRequest(pdb_id="6OIM", top_k=3))
    assert pockets_resp["source"] == "pdb_id"
    assert pockets_resp["count"] >= 1

    pharma_resp = run_pharmacophore(
        PharmacophoreRequest(
            reference_smiles=SEED_KRAS_SMILES,
            candidates=[{"mol_id": "M1", "smiles": SEED_KRAS_SMILES}, {"mol_id": "M2", "smiles": "CCO"}],
            min_fit_score=0.4,
        )
    )
    assert pharma_resp["pharmacophore"]["total_features"] >= 4
    assert len(pharma_resp["screening_results"]) == 2

    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    pose = CovDockerAdapter().dock("MOL-API-2D", SEED_KRAS_SMILES, target, ExecutionMode.LOCAL)
    inter_resp = run_interaction_2d(Interaction2DRequest(pdb_block=pose.pdb_block, smiles=SEED_KRAS_SMILES))
    assert inter_resp["total_interactions"] >= 1

    vs_resp = run_virtual_screen(
        VirtualScreenRequest(
            library_text=f"mol_id,smiles\nAPI-1,{SEED_KRAS_SMILES}\nAPI-2,CC(=O)Oc1ccccc1C(=O)O\n",
            file_format="csv",
            dock_top_k=1,
            min_adme_score=30.0,
            min_esol_logs=-7.5,
        )
    )
    assert vs_resp["funnel"]["valid_smiles"] == 2
    assert vs_resp["funnel"]["docked_hits"] >= 1

    bio_resp = run_biologics(
        BiologicsRequest(
            sequence="EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
            name="API-mAb",
            is_antibody=True,
        )
    )
    assert bio_resp["length"] == 120
    assert bio_resp["developability_score"] > 0.0

    with pytest.raises(HTTPException) as bad_pharma_exc:
        run_pharmacophore(PharmacophoreRequest(reference_smiles="INVALID_SMILES"))
    assert bad_pharma_exc.value.status_code == 422

    # 3. Directly call the 4 new synchronous MCP tools
    mcp_pockets = json.loads(detect_binding_pockets_tool(pdb_id="6OIM", top_k=2))
    assert mcp_pockets["count"] >= 1

    mcp_pharma = json.loads(analyze_pharmacophore_tool(SEED_KRAS_SMILES, candidate_smiles=[SEED_KRAS_SMILES, "CCO"]))
    assert mcp_pharma["pharmacophore"]["total_features"] >= 4
    assert len(mcp_pharma["screening_results"]) == 2

    mcp_vs = json.loads(
        run_virtual_screening_tool(
            smiles_list=[SEED_KRAS_SMILES, "CC(=O)Oc1ccccc1C(=O)O"],
            dock_top_k=1,
            min_adme_score=30.0,
            min_esol_logs=-7.5,
        )
    )
    assert mcp_vs["funnel"]["valid_smiles"] == 2
    assert mcp_vs["funnel"]["docked_hits"] >= 1

    mcp_bio = json.loads(
        analyze_biologic_developability_tool(
            sequence="EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
            name="MCP-mAb",
        )
    )
    assert mcp_bio["length"] == 120

    # 4. Verify CSP header compatibility with 3Dmol.js in index.html & new DS tabs
    dummy_resp = SimpleNamespace(headers={})
    _apply_security_headers(dummy_resp)
    csp = dummy_resp.headers["Content-Security-Policy"]
    assert "https://3dmol.org" in csp
    assert "worker-src 'self' blob:" in csp
    assert "img-src 'self' data: blob:" in csp

    root = Path(__file__).resolve().parent.parent
    index_html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "https://3dmol.org/build/3Dmol-min.js" in index_html
    assert 'id="tab-pocket-pharma"' in index_html
    assert 'id="tab-virtual-screen"' in index_html
    assert 'id="tab-biologics"' in index_html


TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY"
    "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPS"
    "RFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)


def test_custom_pdb_upload_and_target_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    assert "/api/targets/upload" in registered_paths
    assert "/api/targets/{pdb_id}/pdb" in registered_paths

    monkeypatch.setattr(app_main, "DATA_TARGETS_DIR", tmp_path)

    valid_pdb = "\n".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}      {10.0 + i:7.3f} {5.0:7.3f} {2.0:7.3f}  1.00 20.00           C"
        for i in range(1, 16)
    ) + "\nEND\n"
    short_pdb = "\n".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}      {10.0 + i:7.3f} {5.0:7.3f} {2.0:7.3f}  1.00 20.00           C"
        for i in range(1, 6)
    ) + "\nEND\n"

    # 1. Path traversal rejection in upload & download
    for evil_id in ("../escape", "sub/dir", r"sub\dir", ".."):
        with pytest.raises(ValidationError):
            TargetUploadRequest(pdb_id=evil_id, pdb_content=valid_pdb)
        with pytest.raises(HTTPException) as dl_exc:
            get_target_pdb(evil_id)
        assert dl_exc.value.status_code == 400

    # 2. Insufficient ATOM records (< 10) rejected with 422
    with pytest.raises(HTTPException) as atom_exc:
        upload_target_pdb(TargetUploadRequest(pdb_id="TINY_PDB", pdb_content=short_pdb))
    assert atom_exc.value.status_code == 422

    # 3. Successful upload sanitizes ID to uppercase and saves file
    up_res = upload_target_pdb(TargetUploadRequest(pdb_id="my_target-01.pdb", pdb_content=valid_pdb))
    assert up_res["pdb_id"] == "MY_TARGET-01"
    assert up_res["atom_count"] == 15
    assert (tmp_path / "MY_TARGET-01.pdb").is_file()

    # 4. GET /api/targets/{pdb_id}/pdb returns uploaded PDB content; missing returns 404
    dl_res = get_target_pdb("my_target-01")
    assert dl_res["pdb_id"] == "MY_TARGET-01"
    assert dl_res["pdb_content"] == valid_pdb

    with pytest.raises(HTTPException) as nf_exc:
        get_target_pdb("DOES_NOT_EXIST")
    assert nf_exc.value.status_code == 404


def test_pocket_detection_memory_cache_hit_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_pocket_detect_cache()
    parse_calls = 0
    orig_parse = pocket_detection_mod._parse_protein_heavy_atoms

    def counting_parse(pdb_text: str):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(pdb_text)

    monkeypatch.setattr(pocket_detection_mod, "_parse_protein_heavy_atoms", counting_parse)
    try:
        first = detect_binding_pockets(pdb_id="6OIM", top_k=3)
        assert parse_calls == 1
        assert len(first) >= 1

        # Mutate returned list to ensure cache returns a deep copy
        first[0]["pocket_id"] = "MUTATED-BY-CALLER"

        second = detect_binding_pockets(pdb_id="6OIM", top_k=3)
        assert parse_calls == 1
        assert second[0]["pocket_id"] == "POCKET-1"

        # Content-based cache hit check
        pdb_text = (Path(__file__).resolve().parent.parent / "data" / "targets" / "6OIM.pdb").read_text(encoding="utf-8")
        c1 = detect_binding_pockets(pdb_content=pdb_text, top_k=2)
        assert parse_calls == 2
        c2 = detect_binding_pockets(pdb_content=pdb_text, top_k=2)
        assert parse_calls == 2
        assert c1[0]["center"] == c2[0]["center"]

        # Clearing cache forces recomputation
        clear_pocket_detect_cache()
        detect_binding_pockets(pdb_id="6OIM", top_k=3)
        assert parse_calls == 3
    finally:
        clear_pocket_detect_cache()


def test_pharmacophore_multiconformer_screening_and_api() -> None:
    candidates = [
        {"mol_id": "SAME", "smiles": SEED_KRAS_SMILES},
        {"mol_id": "ANALOG", "smiles": "C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1"},
        {"mol_id": "ETHANOL", "smiles": "CCO"},
    ]
    res = screen_pharmacophore(SEED_KRAS_SMILES, candidates, min_fit_score=0.4, num_confs=5)
    assert len(res) == 3
    assert res[0]["mol_id"] == "SAME"
    assert res[0]["fit_score"] >= 0.99
    assert res[0]["conformers_evaluated"] == 5
    assert 0 <= res[0]["best_conformer_idx"] < res[0]["conformers_evaluated"]
    assert res[-1]["mol_id"] == "ETHANOL" and res[-1]["passed"] is False

    api_res = run_pharmacophore(
        PharmacophoreRequest(
            reference_smiles=SEED_KRAS_SMILES,
            candidates=candidates,
            min_fit_score=0.4,
            num_confs=5,
        )
    )
    assert len(api_res["screening_results"]) == 3
    assert api_res["screening_results"][0]["conformers_evaluated"] == 5


def test_virtual_screening_fault_tolerance_and_csv_export(monkeypatch: pytest.MonkeyPatch) -> None:
    real_dock_suite = virtual_screening_mod.run_docking_suite

    def flaky_dock_suite(mol_id: str, smiles: str, target: TargetConfig, **kwargs):
        if mol_id == "VS-FAIL":
            raise RuntimeError("Simulated Vina docking failure")
        return real_dock_suite(mol_id=mol_id, smiles=smiles, target=target, **kwargs)

    monkeypatch.setattr(virtual_screening_mod, "run_docking_suite", flaky_dock_suite)

    compounds = [
        {"mol_id": "VS-OK-1", "smiles": SEED_KRAS_SMILES},
        {"mol_id": "VS-FAIL", "smiles": "C=CC(=O)N1CCN(c2nc(=O)n3cc(F)c(c4c(O)cccc4)cc3n2)CC1"},
        {"mol_id": "VS-OK-2", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ]
    target = TargetConfig(target_name="KRAS-G12C", pdb_id="6OIM", covalent_residue="CYS12")
    vs_res = run_virtual_screening(
        compounds=compounds,
        target=target,
        min_adme_score=20.0,
        min_esol_logs=-8.0,
        max_lipinski=2,
        dock_top_k=3,
        execution_mode=ExecutionMode.LOCAL,
    )

    assert vs_res["funnel"]["total_input"] == 3
    assert vs_res["funnel"]["docked_hits"] == 2
    assert vs_res["funnel"]["docking_failed"] == 1
    assert len(vs_res["docking_errors"]) == 1
    assert vs_res["docking_errors"][0]["mol_id"] == "VS-FAIL"
    assert "Simulated Vina docking failure" in vs_res["docking_errors"][0]["error"]

    hits_by_id = {h["mol_id"]: h for h in vs_res["hits"]}
    assert hits_by_id["VS-OK-1"]["docking_kcal"] is not None and hits_by_id["VS-OK-1"]["docking_error"] is None
    assert hits_by_id["VS-OK-2"]["docking_kcal"] is not None and hits_by_id["VS-OK-2"]["docking_error"] is None
    assert hits_by_id["VS-FAIL"]["docking_kcal"] is None
    assert "Simulated Vina docking failure" in str(hits_by_id["VS-FAIL"]["docking_error"])

    csv_text = export_hits_csv(vs_res["hits"])
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    assert {"rank", "mol_id", "smiles", "docking_kcal", "docking_error"}.issubset(rows[0].keys())
    fail_row = next(r for r in rows if r["mol_id"] == "VS-FAIL")
    assert "Simulated Vina docking failure" in fail_row["docking_error"]


def test_biologics_dual_chain_vh_vl_and_cdr_ptm_annotation() -> None:
    vh_only = analyze_biologic_sequence(TRASTUZUMAB_VH, name="Trastuzumab-VH", is_antibody=True)
    vl_only = analyze_biologic_sequence(TRASTUZUMAB_VL, name="Trastuzumab-VL", is_antibody=True)
    fv_res = analyze_biologic_sequence(
        TRASTUZUMAB_VH,
        name="Trastuzumab-Fv",
        is_antibody=True,
        light_chain_sequence=TRASTUZUMAB_VL,
    )

    assert fv_res["is_dual_chain"] is True
    assert fv_res["length"] == len(TRASTUZUMAB_VH) + len(TRASTUZUMAB_VL)
    assert math.isclose(fv_res["mw_kda"], vh_only["mw_kda"] + vl_only["mw_kda"], abs_tol=0.05)
    assert set(fv_res["chains"].keys()) == {"H", "L"}
    assert fv_res["chains"]["H"]["cdr_annotated"] is True
    assert fv_res["chains"]["L"]["cdr_annotated"] is True
    assert {"CDR-H1", "CDR-H2", "CDR-H3"}.issubset(fv_res["chains"]["H"]["cdrs"].keys())
    assert {"CDR-L1", "CDR-L2", "CDR-L3"}.issubset(fv_res["chains"]["L"]["cdrs"].keys())

    cdr_ptms = [p for p in fv_res["ptm_liabilities"] if str(p.get("region", "")).startswith("CDR-")]
    assert len(cdr_ptms) >= 1
    assert fv_res["ptm_summary"]["cdr_ptm_count"] == len(cdr_ptms)
    assert all(p["in_cdr"] is True and p["cdr_risk_elevated"] is True for p in cdr_ptms)
    assert any(p["chain"] == "H" for p in fv_res["ptm_liabilities"])
    assert any(p["chain"] == "L" for p in fv_res["ptm_liabilities"])

    api_fv = run_biologics(
        BiologicsRequest(
            sequence=TRASTUZUMAB_VH,
            light_chain_sequence=TRASTUZUMAB_VL,
            name="API-Trastuzumab-Fv",
            is_antibody=True,
        )
    )
    assert api_fv["is_dual_chain"] is True
    assert api_fv["length"] == len(TRASTUZUMAB_VH) + len(TRASTUZUMAB_VL)


def test_background_pipeline_job_queue_polling_and_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    registered_paths = {getattr(route, "path", None) for route in app.routes}
    for expected in ("/api/jobs/pipeline", "/api/jobs/{job_id}", "/api/jobs/{job_id}/cancel"):
        assert expected in registered_paths

    temp_pipeline = DrugDiscoveryPipeline(runs_dir=tmp_path)
    monkeypatch.setattr(app_main, "_pipeline", temp_pipeline)

    # 1. Submit job via synchronous POST /api/jobs/pipeline and poll GET /api/jobs/{job_id} to completion
    queued = submit_pipeline_job(
        PipelineRequest(
            project_name="Async-Job-Queue-Test",
            seed_smiles=SEED_KRAS_SMILES,
            num_candidates=3,
            md_top_k=1,
            use_bionemo_nim=False,
            ask_claude_analysis=False,
        )
    )
    job_id = queued["job_id"]
    assert queued["status"] == "queued"
    assert queued["progress_pct"] == 0

    deadline = time.monotonic() + 30.0
    final_state = get_pipeline_job(job_id)
    while final_state["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        final_state = get_pipeline_job(job_id)

    assert final_state["status"] == "completed", f"Unexpected job state: {final_state}"
    assert final_state["progress_pct"] == 100
    assert final_state["error"] is None
    assert final_state["result"] is not None
    assert final_state["result"]["funnel_counts"]["generated"] == 3
    assert len(final_state["result"]["lead_ranking"]) == 1

    # 2. Verify invalid / missing job_id handling
    with pytest.raises(HTTPException) as bad_job_exc:
        get_pipeline_job("../evil")
    assert bad_job_exc.value.status_code == 400
    with pytest.raises(HTTPException) as missing_job_exc:
        get_pipeline_job("job-nonexistent-00")
    assert missing_job_exc.value.status_code == 404

    # 3. Verify cancel_event cleanly aborts pipeline execution
    cancel_evt = threading.Event()
    cancel_evt.set()
    with pytest.raises(PipelineCancelledError):
        temp_pipeline.run_pipeline(
            PipelineRequest(seed_smiles=SEED_KRAS_SMILES, num_candidates=2, md_top_k=1, use_bionemo_nim=False),
            cancel_event=cancel_evt,
        )

    # Also verify POST /api/jobs/{job_id}/cancel endpoint on a controlled job
    started_evt = threading.Event()
    release_evt = threading.Event()

    class _SlowPipeline:
        def run_pipeline(self, req, progress_callback=None, cancel_event=None):
            if progress_callback:
                progress_callback("generate", 10, "running")
            started_evt.set()
            release_evt.wait(timeout=5.0)
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelledError("cancelled by test")
            return temp_pipeline.run_pipeline(req)

    monkeypatch.setattr(app_main, "_pipeline", _SlowPipeline())
    cancel_queued = submit_pipeline_job(
        PipelineRequest(seed_smiles=SEED_KRAS_SMILES, num_candidates=2, md_top_k=1, use_bionemo_nim=False)
    )
    cancel_job_id = cancel_queued["job_id"]
    assert started_evt.wait(timeout=5.0)
    cancel_resp = cancel_pipeline_job(cancel_job_id)
    assert cancel_resp["job_id"] == cancel_job_id
    release_evt.set()

    deadline = time.monotonic() + 5.0
    cancelled_state = get_pipeline_job(cancel_job_id)
    while cancelled_state["status"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        cancelled_state = get_pipeline_job(cancel_job_id)
    assert cancelled_state["status"] == "cancelled"


def test_agent_modules_6_to_8_tool_triggers_and_local_llm_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = ClaudeScientistAgent()

    # 1. Natural-language trigger for Module 6 blind pocket detection
    pocket_res = agent.chat(
        AgentChatRequest(message="幫我偵測 6OIM 的前 3 個結合口袋", llm_provider="rule"),
        pipeline_runner=None,
    )
    assert "Blind 3D Cavity Detector" in pocket_res.tools_invoked
    assert pocket_res.structured_results is not None
    assert pocket_res.structured_results["module"] == "detect_pockets"
    assert pocket_res.structured_results["count"] >= 1

    # 2. Natural-language trigger for Module 8 biologics (dual-chain VH + VL)
    bio_res = agent.chat(
        AgentChatRequest(
            message=f"請幫我評估這對抗體序列的可開發性與 CDR PTM 風險：\n>VH\n{TRASTUZUMAB_VH}\n>VL\n{TRASTUZUMAB_VL}",
            llm_provider="rule",
        ),
        pipeline_runner=None,
    )
    assert "Biologics Developability Engine" in bio_res.tools_invoked
    assert bio_res.structured_results is not None
    assert bio_res.structured_results["module"] == "biologics"
    assert bio_res.structured_results["biologics_result"]["is_dual_chain"] is True

    # 3. Verify LOCAL_LLM_API_KEY attaches Authorization: Bearer header for OpenAI-compatible endpoints
    claude_agent_mod._local_backend_cache.clear()
    recorded_calls: list[tuple[str, str, dict]] = []

    class _FakeResponse:
        def __init__(self, payload: dict, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def get(self, url: str, **kwargs):
            recorded_calls.append(("GET", url, kwargs))
            return _FakeResponse({"data": [{"id": "gemini-2.5-flash"}]})

        def post(self, url: str, **kwargs):
            recorded_calls.append(("POST", url, kwargs))
            return _FakeResponse({"choices": [{"message": {"content": "Mock OpenAI-compat SAR reply"}}]})

    llm_agent = ClaudeScientistAgent(
        local_base_url="https://mock-openai.example/v1",
        local_model="gemini-2.5-flash",
        local_api_key="sk-local-test-secret",
    )
    monkeypatch.setattr(llm_agent, "_get_client", lambda: _FakeClient())

    reply_text, provider_tag, used_model = llm_agent._call_local_llm("Analyze KRAS G12C selectivity")
    assert reply_text == "Mock OpenAI-compat SAR reply"
    assert provider_tag == "local-llm-openai"
    assert used_model == "gemini-2.5-flash"
    assert len(recorded_calls) == 2
    assert recorded_calls[0][0] == "GET" and recorded_calls[0][1].endswith("/v1/models")
    assert recorded_calls[0][2]["headers"] == {"Authorization": "Bearer sk-local-test-secret"}
    assert recorded_calls[1][0] == "POST" and recorded_calls[1][1].endswith("/v1/chat/completions")
    assert recorded_calls[1][2]["headers"] == {"Authorization": "Bearer sk-local-test-secret"}
    assert llm_agent.get_llm_status()["local_llm_api_key_configured"] is True

    # 4. Frontend static security & contract assertions (zero innerHTML + new UI controls)
    root = Path(__file__).resolve().parent.parent
    app_js = (root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    index_html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert ".innerHTML" not in app_js
    assert ".outerHTML" not in app_js
    assert "insertAdjacentHTML" not in app_js
    assert "/api/targets/upload" in app_js
    assert "/api/jobs/pipeline" in app_js
    assert 'id="pipeline-progress-panel"' in index_html
    assert 'id="btn-vs-export-csv"' in index_html
    assert 'id="bio-light-sequence"' in index_html
    assert 'id="chk-3d-pockets"' in index_html
