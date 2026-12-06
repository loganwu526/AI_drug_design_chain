"""End-to-end tests for the KRAS G12C 8-stage Gene-to-Lead-to-Clinic pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.main import app as orchestrator_app
from orchestrator.graph import workflow
from orchestrator.graph.workflow import ChainWorkflowEngine
from orchestrator.lakehouse.parquet_io import CORE_TABLES


def test_phase1_kras_g12c_e2e_inprocess_engine(tmp_path: Path):
    t0 = time.perf_counter()
    pipeline_root = tmp_path / "inprocess_lake"
    engine = ChainWorkflowEngine(pipeline_root=pipeline_root)

    # Stage 1 -> pause at gate_modality_confirm
    state1 = engine.start_run(
        gene_symbol="KRAS",
        project_name="KRAS-G12C-E2E",
        gwas_variant_id="rs121913529",
        disease_context="Non-Small Cell Lung Cancer (LUAD) - KRAS G12C",
        hardware_profile="phase1-mock",
        execution_backend="inprocess",
        auto_approve=False,
    )
    run_id = state1["run_id"]
    assert state1["status"] == "WAITING_GATE"
    assert state1["pending_gate"] == "gate_modality_confirm"
    assert "stage1_ag2_target" in state1["completed_stages"]
    assert state1["target_dossier"]["ensembl_id"] == "ENSG00000133703"
    assert state1["target_dossier"]["covalent_residue"] == "CYS12"

    # Approve Gate 1 -> Stages 2..6 -> pause at gate_lead_nomination
    state2 = engine.approve_gate(
        run_id=run_id,
        gate_name="gate_modality_confirm",
        approved_by="qa-verifier",
        comment="Confirm covalent KRAS G12C small molecule modality",
    )
    assert state2["status"] == "WAITING_GATE"
    assert state2["pending_gate"] == "gate_lead_nomination"
    for expected_stage in (
        "stage2_cellgemma",
        "stage3_structure_pocket",
        "stage4_unidock_boltz2",
        "stage5_healthy_counter",
        "stage6_admet_txgemma_aizynth",
    ):
        assert expected_stage in state2["completed_stages"]

    assert len(state2["compounds"]) == 4
    assert len(state2["docking_scores"]) == 4
    assert len(state2["healthy_counter_screen"]) == 16  # 4 leads x 4 healthy tissues
    assert {r["cell_state_id"] for r in state2["healthy_counter_screen"]} == {
        "Cardiomyocyte_Healthy",
        "Hepatocyte_Healthy",
        "Renal_Proximal_Tubule",
        "CNS_Astrocyte_Neuron",
    }
    assert len(state2["admet_retrosynth"]) == 4

    # Approve Gate 2 -> Stages 7..8 -> COMPLETED + Lakehouse persistence
    state3 = engine.approve_gate(
        run_id=run_id,
        gate_name="gate_lead_nomination",
        approved_by="qa-verifier",
        comment="Proceed to stateless NHI DDI & Pareto nomination",
    )
    assert state3["status"] == "COMPLETED"
    assert state3["pending_gate"] is None
    assert "stage7_virtual_ddi" in state3["completed_stages"]
    assert "stage8_pareto_lakehouse" in state3["completed_stages"]

    pareto = state3["pareto_frontier"]
    assert len(pareto) == 4
    assert any(row["pareto_rank"] == 1 and row["is_final_nominated"] for row in pareto)
    assert len(state3["ddi_alerts"]) > 0

    # Verify DuckDB + all 8 Parquet files persisted atomically
    lake_info = state3["lakehouse_tables"]
    assert Path(lake_info["duckdb_path"]).exists()
    assert set(lake_info["parquet_files"].keys()) == set(CORE_TABLES)
    for table_name, pq_path in lake_info["parquet_files"].items():
        assert Path(pq_path).exists(), f"Missing Parquet file for {table_name}: {pq_path}"

    # Cross-table federated DuckDB SQL query
    sql_res = engine.lakehouse.query_sql(
        """
        SELECT
            p.mol_id,
            p.pareto_rank,
            p.mpo_score,
            c.canonical_smiles,
            d.binding_energy_kcal,
            a.sa_score,
            a.aizynth_solved
        FROM v_pareto_frontier p
        JOIN v_compounds c ON p.run_id = c.run_id AND p.mol_id = c.mol_id
        JOIN v_docking_scores d ON p.run_id = d.run_id AND p.mol_id = d.mol_id
        JOIN v_admet_retrosynth a ON p.run_id = a.run_id AND p.mol_id = a.mol_id
        WHERE p.run_id = '"""
        + run_id
        + """'
        ORDER BY p.pareto_rank ASC, p.mpo_score DESC
        """
    )
    assert sql_res["row_count"] == 4
    assert sql_res["rows"][0]["pareto_rank"] == 1

    # Non-SELECT SQL must be rejected
    with pytest.raises(ValueError):
        engine.lakehouse.query_sql("DROP TABLE v_runs")
    with pytest.raises(ValueError):
        engine.lakehouse.query_sql("DELETE FROM v_compounds")

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"In-process KRAS E2E exceeded 30s: {elapsed:.2f}s"


def test_phase1_kras_g12c_e2e_api_testclient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    t0 = time.perf_counter()
    api_root = tmp_path / "api_lake"
    monkeypatch.setenv("PIPELINE_ROOT", str(api_root))
    monkeypatch.setattr(workflow, "_ENGINE_INSTANCE", None)

    with TestClient(orchestrator_app) as client:
        health = client.get("/api/chain/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert len(h_json["lakehouse_views"]) == 8

        # Start run with auto_approve=False -> pauses at gate_modality_confirm
        start_resp = client.post(
            "/api/chain/runs",
            json={
                "gene_symbol": "KRAS",
                "gwas_variant_id": "rs121913529",
                "disease_context": "Non-Small Cell Lung Cancer (LUAD) - KRAS G12C",
                "hardware_profile": "phase1-mock",
                "execution_backend": "inprocess",
                "auto_approve": False,
            },
        )
        assert start_resp.status_code == 200
        s1 = start_resp.json()
        run_id = s1["run_id"]
        assert s1["status"] == "WAITING_GATE"
        assert s1["pending_gate"] == "gate_modality_confirm"

        # Approve gate 1 -> pauses at gate_lead_nomination
        gate1_resp = client.post(
            f"/api/chain/runs/{run_id}/approve",
            json={"gate_name": "gate_modality_confirm", "approved_by": "qa-verifier"},
        )
        assert gate1_resp.status_code == 200
        s2 = gate1_resp.json()
        assert s2["status"] == "WAITING_GATE"
        assert s2["pending_gate"] == "gate_lead_nomination"

        # Approve gate 2 -> completes pipeline
        gate2_resp = client.post(
            f"/api/chain/runs/{run_id}/approve",
            json={"gate_name": "gate_lead_nomination", "approved_by": "qa-verifier"},
        )
        assert gate2_resp.status_code == 200
        s3 = gate2_resp.json()
        assert s3["status"] == "COMPLETED"
        assert s3["pending_gate"] is None

        pareto_resp = client.get(f"/api/chain/runs/{run_id}/pareto")
        assert pareto_resp.status_code == 200
        pareto_json = pareto_resp.json()
        assert len(pareto_json["pareto_frontier"]) == 4
        assert pareto_json["pareto_frontier"][0]["pareto_rank"] == 1

        # Cross-table federated DuckDB SQL query via HTTP API
        query_resp = client.post(
            "/api/chain/lakehouse/query",
            json={
                "sql": (
                    "SELECT p.mol_id, p.pareto_rank, p.mpo_score, t.gene_symbol, d.binding_energy_kcal "
                    "FROM v_pareto_frontier p "
                    "JOIN v_targets t ON p.run_id = t.run_id "
                    "JOIN v_docking_scores d ON p.run_id = d.run_id AND p.mol_id = d.mol_id "
                    f"WHERE p.run_id = '{run_id}' ORDER BY p.pareto_rank, p.mpo_score DESC"
                )
            },
        )
        assert query_resp.status_code == 200
        q_json = query_resp.json()
        assert q_json["row_count"] == 4
        assert q_json["rows"][0]["gene_symbol"] == "KRAS"

        # Reject non-SELECT SQL
        bad_sql = client.post(
            "/api/chain/lakehouse/query",
            json={"sql": "DELETE FROM v_runs"},
        )
        assert bad_sql.status_code == 400

        # SSE stream check
        stream_resp = client.get(f"/api/chain/runs/{run_id}/stream")
        assert stream_resp.status_code == 200
        assert "event: stage" in stream_resp.text
        assert "event: state" in stream_resp.text

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"API KRAS E2E exceeded 30s: {elapsed:.2f}s"
