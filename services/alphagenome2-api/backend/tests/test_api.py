"""End-to-end automated API tests for AlphaGenome 2 Drug Target Studio."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.app.main import app
from backend.db.storage import init_db, list_custom_scrna_profiles
from backend.engine.adapter import get_adapter


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory):
    """Provide a TestClient backed by an isolated SQLite database and fast offline HTTP stubs."""
    import httpx
    from backend.services import auth_service, external_apis, structure_service

    db_dir = tmp_path_factory.mktemp("ag2_test_db")
    db_path = db_dir / "alphagenome2_test.db"

    class _OfflineHttpClient:
        def request(self, *args, **kwargs):
            raise httpx.ConnectError("offline test mode")

        def get(self, *args, **kwargs):
            raise httpx.ConnectError("offline test mode")

        def post(self, *args, **kwargs):
            raise httpx.ConnectError("offline test mode")

    offline_stub = _OfflineHttpClient()

    mp = pytest.MonkeyPatch()
    mp.setenv("ALPHAGENOME2_DB_PATH", str(db_path))
    mp.setenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "true")
    mp.setattr(external_apis, "_get_http_client", lambda: offline_stub)
    mp.setattr(structure_service, "_get_struct_client", lambda: offline_stub)
    init_db(db_path)
    auth_service.clear_login_failures()

    adapter = get_adapter()
    adapter.update_config(mode="simulation", api_key="", vertex_project="", jax_checkpoint_path="")

    with TestClient(app) as test_client:
        yield test_client

    auth_service.clear_login_failures()
    adapter.update_config(mode="simulation", api_key="", vertex_project="", jax_checkpoint_path="")
    mp.undo()


def test_health_and_cors(client: TestClient) -> None:
    resp = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "3.0.0"
    assert data["mode"] == "simulation"
    assert data["effective_mode"] == "simulation"


def test_config_get_and_hot_switch(client: TestClient) -> None:
    cfg = client.get("/api/v1/config").json()
    assert cfg["mode"] == "simulation"
    assert cfg["effective_mode"] == "simulation"
    assert set(cfg["available_modes"]) == {"simulation", "cloud_api", "local_jax"}

    # Switch to cloud_api without SDK/key -> graceful degradation to simulation
    resp_cloud = client.post(
        "/api/v1/config",
        json={
            "mode": "cloud_api",
            "api_key": "ag2_demo_secret_token_9876",
            "vertex_project": "ag2-drug-discovery",
        },
    )
    assert resp_cloud.status_code == 200
    cloud_cfg = resp_cloud.json()
    assert cloud_cfg["mode"] == "cloud_api"
    assert cloud_cfg["api_key_configured"] is True
    assert cloud_cfg["api_key_masked"] is not None
    assert "9876" in cloud_cfg["api_key_masked"]
    assert "ag2_demo_secret_token" not in cloud_cfg["api_key_masked"]
    assert cloud_cfg["vertex_project"] == "ag2-drug-discovery"
    if not cloud_cfg["sdk_available"]:
        assert cloud_cfg["effective_mode"] == "simulation"
        assert cloud_cfg["degraded"] is True

    # Switch to local_jax with missing checkpoint path -> graceful degradation
    resp_jax = client.post(
        "/api/v1/config",
        json={"mode": "local_jax", "jax_checkpoint_path": "D:/nonexistent/ag2_ckpt"},
    )
    assert resp_jax.status_code == 200
    jax_cfg = resp_jax.json()
    assert jax_cfg["mode"] == "local_jax"
    assert jax_cfg["effective_mode"] == "simulation"
    assert jax_cfg["degraded"] is True

    # Invalid mode rejected
    resp_bad = client.post("/api/v1/config", json={"mode": "invalid_mode"})
    assert resp_bad.status_code == 422

    # Restore simulation mode
    resp_sim = client.post(
        "/api/v1/config",
        json={"mode": "simulation", "api_key": "", "vertex_project": "", "jax_checkpoint_path": ""},
    )
    assert resp_sim.status_code == 200
    assert resp_sim.json()["degraded"] is False


@pytest.mark.parametrize(
    ("case_id", "gene", "chrom", "pos", "rsid", "cell_state", "direction", "log2_fc", "causal_prob"),
    [
        ("case_ibd_ets2", "ETS2", "chr21", 39099950, "rs2836882", "Inflammatory_Macrophage", "upregulation", 2.84, 0.97),
        ("case_ad_bin1", "BIN1", "chr2", 127135234, "rs6733839", "DAM_Microglia", "upregulation", 1.92, 0.94),
        ("case_t2d_tcf7l2", "TCF7L2", "chr10", 112998590, "rs7903146", "Beta_Cell_Stressed", "downregulation", -1.65, 0.96),
        ("case_io_tox", "TOX", "chr8", 59725400, "rs11780547_enh", "Exhausted_CD8_T_Cell", "upregulation", 2.45, 0.95),
    ],
)
def test_benchmark_cases_detail(
    client: TestClient,
    case_id: str,
    gene: str,
    chrom: str,
    pos: int,
    rsid: str,
    cell_state: str,
    direction: str,
    log2_fc: float,
    causal_prob: float,
) -> None:
    list_resp = client.get("/api/v1/cases")
    assert list_resp.status_code == 200
    case_ids = {item["case_id"] for item in list_resp.json()}
    assert case_id in case_ids
    assert len(case_ids) == 4

    resp = client.get(f"/api/v1/cases/{case_id}")
    assert resp.status_code == 200
    data = resp.json()

    assert data["case_id"] == case_id
    assert data["variant"]["chrom"] == chrom
    assert data["variant"]["pos"] == pos
    assert data["variant"]["rsid"] == rsid
    assert data["window"]["window_size"] == 1_000_000
    assert data["target_gene"]["symbol"] == gene
    assert data["target_gene"]["direction"] == direction
    assert data["target_gene"]["log2_fc"] == pytest.approx(log2_fc, abs=0.01)
    assert data["target_gene"]["causal_prob"] == pytest.approx(causal_prob, abs=0.01)
    assert data["primary_cell_state"]["cell_state_id"] == cell_state

    tracks = data["tracks"]
    assert len(tracks["positions"]) == 120
    for modality in ("rna_seq", "atac_seq", "h3k27ac"):
        assert len(tracks[modality]["ref"]) == 120
        assert len(tracks[modality]["alt"]) == 120
        assert len(tracks[modality]["delta"]) == 120

    assert len(data["genes_in_window"]) >= 1
    assert any(g["symbol"] == gene and g["is_target"] for g in data["genes_in_window"])
    assert len(data["e2g_links"]) >= 1
    assert len(data["cell_state_effects"]) == 24
    assert any(cs["cell_state_id"] == cell_state and cs["is_primary"] for cs in data["cell_state_effects"])


def test_get_case_not_found(client: TestClient) -> None:
    resp = client.get("/api/v1/cases/unknown_benchmark_case")
    assert resp.status_code == 404


def test_predict_variant_custom_queries(client: TestClient) -> None:
    # 1. Curated non-benchmark gene query
    resp_il23r = client.post("/api/v1/predict/variant", json={"query": "IL23R"})
    assert resp_il23r.status_code == 200
    il23r = resp_il23r.json()
    assert il23r["target_gene"]["symbol"] == "IL23R"
    assert len(il23r["tracks"]["positions"]) == 120
    assert len(il23r["cell_state_effects"]) == 24

    # 2. rsID resolution to benchmark case
    resp_rs = client.post("/api/v1/predict/variant", json={"rsid": "rs7903146"})
    assert resp_rs.status_code == 200
    assert resp_rs.json()["case_id"] == "case_t2d_tcf7l2"
    assert resp_rs.json()["target_gene"]["symbol"] == "TCF7L2"

    # 3. Genomic coordinate string query & deterministic repeatability
    payload_coord = {"query": "chr1:55039974:G:T", "gene_symbol": "PCSK9"}
    r1 = client.post("/api/v1/predict/variant", json=payload_coord)
    r2 = client.post("/api/v1/predict/variant", json=payload_coord)
    assert r1.status_code == 200
    assert r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert d1["target_gene"]["symbol"] == "PCSK9"
    assert d1["variant"]["chrom"] == "chr1"
    assert d1["variant"]["pos"] == 55039974
    assert d1["target_gene"]["log2_fc"] == d2["target_gene"]["log2_fc"]
    assert d1["target_gene"]["causal_prob"] == d2["target_gene"]["causal_prob"]

    # 4. Completely novel gene query
    resp_novel = client.post(
        "/api/v1/predict/variant",
        json={"gene_symbol": "NOVELKIN9", "chrom": "chr7", "pos": 140753336, "ref": "A", "alt": "T"},
    )
    assert resp_novel.status_code == 200
    novel = resp_novel.json()
    assert novel["target_gene"]["symbol"] == "NOVELKIN9"
    assert len(novel["cell_state_effects"]) == 24


def test_predict_ism_and_interventions(client: TestClient) -> None:
    # Upregulation target (ETS2): CRISPRi & BaseEdit rescue strongly, CRISPRa fails (contraindicated)
    base_payload = {
        "variant_id": "chr21:39099950:T:C",
        "chrom": "chr21",
        "pos": 39099950,
        "ref": "T",
        "alt": "C",
        "gene_symbol": "ETS2",
        "cell_state_id": "Inflammatory_Macrophage",
        "window_bp": 50,
    }

    resp_ci = client.post("/api/v1/predict/ism", json={**base_payload, "intervention_type": "CRISPRi"})
    assert resp_ci.status_code == 200
    ci = resp_ci.json()
    assert len(ci["sequence_window"]) == 51
    offsets = [p["offset"] for p in ci["sequence_window"]]
    assert offsets[0] == -25 and offsets[-1] == 25
    center = next(p for p in ci["sequence_window"] if p["offset"] == 0)
    assert center["is_variant_pos"] is True
    assert center["ref_base"] == "T"
    assert set(center["scores"].keys()) == {"A", "C", "G", "T"}
    assert len(ci["motif_hits"]) >= 1
    assert ci["perturbation_result"]["rescue_efficiency_pct"] > 70.0
    assert 0.0 <= ci["perturbation_result"]["specificity_index"] <= 1.0

    resp_be = client.post("/api/v1/predict/ism", json={**base_payload, "intervention_type": "BaseEdit"})
    assert resp_be.status_code == 200
    assert resp_be.json()["perturbation_result"]["rescue_efficiency_pct"] > 85.0

    resp_ca = client.post("/api/v1/predict/ism", json={**base_payload, "intervention_type": "CRISPRa"})
    assert resp_ca.status_code == 200
    assert resp_ca.json()["perturbation_result"]["rescue_efficiency_pct"] == 0.0

    # Downregulation target (TCF7L2): CRISPRa rescues, CRISPRi is contraindicated
    tcf_payload = {
        "chrom": "chr10",
        "pos": 112998590,
        "ref": "C",
        "alt": "T",
        "gene_symbol": "TCF7L2",
        "cell_state_id": "Beta_Cell_Stressed",
    }
    resp_tcf_ca = client.post("/api/v1/predict/ism", json={**tcf_payload, "intervention_type": "CRISPRa"})
    assert resp_tcf_ca.status_code == 200
    assert resp_tcf_ca.json()["perturbation_result"]["rescue_efficiency_pct"] > 70.0

    resp_tcf_ci = client.post("/api/v1/predict/ism", json={**tcf_payload, "intervention_type": "CRISPRi"})
    assert resp_tcf_ci.status_code == 200
    assert resp_tcf_ci.json()["perturbation_result"]["rescue_efficiency_pct"] == 0.0


def test_predict_scrna_condition_csv_and_dict(client: TestClient) -> None:
    # Long CSV format targeting Microglia profile
    resp_csv = client.post(
        "/api/v1/predict/scrna-condition",
        json={
            "profile_name": "Patient_AD_Microglia",
            "tissue": "Brain Cortex",
            "gene_symbol": "BIN1",
            "chrom": "chr2",
            "pos": 127135234,
            "ref": "C",
            "alt": "T",
            "csv_text": "gene,expression\nAPOE,9.6\nTREM2,9.2\nP2RY12,3.4\nGFAP,0.4\n",
        },
    )
    assert resp_csv.status_code == 200
    data_csv = resp_csv.json()
    assert data_csv["profile_name"] == "Patient_AD_Microglia"
    assert "APOE" in data_csv["parsed_markers"]
    assert "umap_x" in data_csv["projected_umap"] and "umap_y" in data_csv["projected_umap"]
    assert len(data_csv["matched_reference_states"]) == 24
    sims = [s["cosine_similarity"] for s in data_csv["matched_reference_states"]]
    assert sims == sorted(sims, reverse=True)
    assert data_csv["matched_reference_states"][0]["lineage"] in {"CNS Myeloid", "CNS Glia", "Myeloid"}
    assert data_csv["predicted_target_effect"]["closest_state_id"] == "DAM_Microglia"
    assert data_csv["predicted_target_effect"]["direction"] in {"upregulation", "downregulation"}

    # Wide CSV + marker dictionary targeting Inflammatory Macrophage
    resp_dict = client.post(
        "/api/v1/predict/scrna-condition",
        json={
            "profile_name": "IBD_Biopsy_Macrophage",
            "tissue": "Colon Lamina Propria",
            "gene_symbol": "ETS2",
            "csv_text": "cell_id,SPP1,IL1B,CD14,TNF\ncell_1,9.2,9.0,7.4,7.8\ncell_2,9.4,8.8,7.2,8.0\n",
            "marker_expression": {"SPP1": 9.5, "IL1B": 9.1},
        },
    )
    assert resp_dict.status_code == 200
    data_dict = resp_dict.json()
    assert data_dict["predicted_target_effect"]["closest_state_id"] == "Inflammatory_Macrophage"

    saved_profiles = list_custom_scrna_profiles()
    assert len(saved_profiles) >= 2


def test_druggability_direction_coupling(client: TestClient) -> None:
    # Upregulation: Inhibitors/PROTACs/siRNA recommended; Agonists & CRISPRa contraindicated
    resp_up = client.get(
        "/api/v1/targets/ETS2/druggability",
        params={"direction": "upregulation", "cell_state": "Inflammatory_Macrophage", "causal_prob": 0.97},
    )
    assert resp_up.status_code == 200
    up = resp_up.json()
    assert up["gene_symbol"] == "ETS2"
    assert up["direction"] == "upregulation"
    assert len(up["radar_scores"]) == 6
    for score in up["radar_scores"].values():
        assert 0.0 <= score <= 100.0
    assert 0.0 <= up["overall_priority_score"] <= 100.0
    assert len(up["organ_safety_profile"]) == 4

    up_mods = up["modality_recommendations"]
    assert any(m["priority"] == "Primary" for m in up_mods)
    contraindicated_up = [m["modality"].lower() for m in up_mods if m["priority"] == "Contraindicated"]
    assert any("agonist" in m or "crispra" in m for m in contraindicated_up)

    # Downregulation: Agonists/Stabilizers/CRISPRa/mRNA recommended; Inhibitors/PROTAC/CRISPRi contraindicated
    resp_dn = client.get(
        "/api/v1/targets/TCF7L2/druggability",
        params={"direction": "downregulation", "cell_state": "Beta_Cell_Stressed", "causal_prob": 0.96},
    )
    assert resp_dn.status_code == 200
    dn = resp_dn.json()
    assert dn["gene_symbol"] == "TCF7L2"
    assert dn["direction"] == "downregulation"

    dn_mods = dn["modality_recommendations"]
    primary_dn = [m["modality"].lower() for m in dn_mods if m["priority"] == "Primary"]
    assert any("crispra" in m or "agonist" in m or "stabilizer" in m or "mrna" in m for m in primary_dn)
    contraindicated_dn = [m["modality"].lower() for m in dn_mods if m["priority"] == "Contraindicated"]
    assert any("inhibitor" in m or "protac" in m or "crispri" in m for m in contraindicated_dn)

    # Unknown gene deterministic fallback
    resp_unk = client.get("/api/v1/targets/CUSTOMZ99/druggability")
    assert resp_unk.status_code == 200
    assert resp_unk.json()["gene_symbol"] == "CUSTOMZ99"


def test_batch_vcf_pipeline_and_dossier_export(client: TestClient) -> None:
    # Sample VCF
    sample_resp = client.get("/api/v1/batch/sample-vcf")
    assert sample_resp.status_code == 200
    sample_data = sample_resp.json()
    assert sample_data["variant_count"] == 8
    vcf_text = sample_data["vcf_text"]
    assert "rs2836882" in vcf_text
    assert "rs6733839" in vcf_text
    assert "rs7903146" in vcf_text

    # Submit batch screening job
    submit_resp = client.post(
        "/api/v1/batch/submit",
        json={
            "vcf_text": vcf_text,
            "target_cell_state": "Inflammatory_Macrophage",
            "disease_context": "Inflammatory Bowel Disease",
        },
    )
    assert submit_resp.status_code == 200
    job = submit_resp.json()
    job_id = job["job_id"]
    assert job["status"] == "completed"
    assert job["total_variants"] == 8
    assert job["completed_variants"] == 8
    assert len(job["results"]) == 8

    scores = [r["priority_score"] for r in job["results"]]
    assert scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in job["results"]] == list(range(1, 9))
    for row in job["results"]:
        assert row["gene_symbol"] and row["gene_symbol"] == row["target_gene"]
        assert row["top_modality"] and row["top_modality"] == row["recommended_modality"]

    # List and retrieve persisted job
    jobs_resp = client.get("/api/v1/batch/jobs")
    assert jobs_resp.status_code == 200
    assert any(j["job_id"] == job_id for j in jobs_resp.json())

    job_detail_resp = client.get(f"/api/v1/batch/jobs/{job_id}")
    assert job_detail_resp.status_code == 200
    assert job_detail_resp.json()["job_id"] == job_id

    assert client.get("/api/v1/batch/jobs/missing_job_id").status_code == 404
    assert (
        client.post(
            "/api/v1/batch/submit",
            json={"vcf_text": "#CHROM\tPOS\tID\tREF\tALT\n", "target_cell_state": "Inflammatory_Macrophage"},
        ).status_code
        == 400
    )

    # Export dossier in Markdown, JSON, and CSV
    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()
    drug_data = client.get(
        "/api/v1/targets/ETS2/druggability",
        params={"direction": "upregulation", "cell_state": "Inflammatory_Macrophage", "causal_prob": 0.97},
    ).json()
    ism_data = client.post(
        "/api/v1/predict/ism",
        json={"gene_symbol": "ETS2", "cell_state_id": "Inflammatory_Macrophage", "intervention_type": "CRISPRi"},
    ).json()

    md_resp = client.post(
        "/api/v1/export/dossier",
        json={"case_data": case_data, "druggability_data": drug_data, "ism_data": ism_data, "fmt": "markdown"},
    )
    assert md_resp.status_code == 200
    md_payload = md_resp.json()
    assert md_payload["filename"].endswith(".md")
    assert "ETS2" in md_payload["content"]
    assert "Direction-Coupled Therapeutic Modality" in md_payload["content"]

    json_resp = client.post(
        "/api/v1/export/dossier",
        json={"case_data": case_data, "druggability_data": drug_data, "ism_data": ism_data, "fmt": "json"},
    )
    assert json_resp.status_code == 200
    json_payload = json_resp.json()
    assert json_payload["filename"].endswith(".json")
    parsed_json = json.loads(json_payload["content"])
    assert parsed_json["target_gene"] == "ETS2"

    csv_resp = client.post(
        "/api/v1/export/dossier",
        json={"case_data": case_data, "druggability_data": drug_data, "ism_data": ism_data, "fmt": "csv"},
    )
    assert csv_resp.status_code == 200
    csv_payload = csv_resp.json()
    assert csv_payload["filename"].endswith(".csv")
    csv_rows = list(csv.reader(io.StringIO(csv_payload["content"])))
    assert len(csv_rows) > 5
    assert csv_rows[0][0] == "Section"

    bad_fmt = client.post("/api/v1/export/dossier", json={"case_data": case_data, "fmt": "pdf"})
    assert bad_fmt.status_code == 400


def test_public_readonly_config_lock(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHAGENOME_PUBLIC_READONLY_CONFIG", "true")

    cfg_resp = client.get("/api/v1/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["config_locked"] is True

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["config_locked"] is True

    update_resp = client.post(
        "/api/v1/config",
        json={"mode": "simulation", "api_key": "override_attempt"},
    )
    assert update_resp.status_code == 403


def test_auth_and_workspaces_crud(client: TestClient) -> None:
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "lead.scientist@alphagenome2.org",
            "password": "StrongPassword123!",
            "display_name": "Dr. Lin",
        },
    )
    assert reg.status_code == 200
    reg_data = reg.json()
    assert reg_data["user"]["role"] == "admin"
    token = reg_data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    login = client.post(
        "/api/v1/auth/login",
        json={"email": "lead.scientist@alphagenome2.org", "password": "StrongPassword123!"},
    )
    assert login.status_code == 200

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["user"]["display_name"] == "Dr. Lin"

    ws_list = client.get("/api/v1/workspaces", headers=headers)
    assert ws_list.status_code == 200
    assert len(ws_list.json()) >= 1

    ws_new = client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "IBD Target Cohort", "description": "Team shared workspace", "is_team_shared": True},
    )
    assert ws_new.status_code == 200
    ws_id = ws_new.json()["workspace_id"]

    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()
    saved = client.post(
        f"/api/v1/workspaces/{ws_id}/items",
        headers=headers,
        json={
            "title": "ETS2 Macrophage Candidate",
            "gene_symbol": "ETS2",
            "variant_id": case_data["variant"]["variant_id"],
            "cell_state_id": "Inflammatory_Macrophage",
            "direction": "upregulation",
            "notes": "Priority PROTAC candidate",
            "snapshot": {"prediction": case_data},
        },
    )
    assert saved.status_code == 200
    item_id = saved.json()["item_id"]

    items = client.get(f"/api/v1/workspaces/{ws_id}/items", headers=headers).json()
    assert any(it["item_id"] == item_id for it in items)

    usage = client.get("/api/v1/admin/usage", headers=headers)
    assert usage.status_code == 200
    assert usage.json()["users_count"] >= 1

    deleted = client.delete(f"/api/v1/workspaces/{ws_id}/items/{item_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_shareable_permalink_snapshot(client: TestClient) -> None:
    case_data = client.get("/api/v1/cases/case_ad_bin1").json()
    created = client.post(
        "/api/v1/shares",
        json={
            "title": "AD BIN1 DAM Microglia Study",
            "gene_symbol": "BIN1",
            "variant_id": case_data["variant"]["variant_id"],
            "cell_state_id": "DAM_Microglia",
            "snapshot": {"prediction": case_data},
        },
    )
    assert created.status_code == 200
    share_id = created.json()["share_id"]
    assert created.json()["share_path"] == f"/share/{share_id}"

    fetched1 = client.get(f"/api/v1/shares/{share_id}")
    assert fetched1.status_code == 200
    assert fetched1.json()["gene_symbol"] == "BIN1"
    assert fetched1.json()["view_count"] >= 1

    fetched2 = client.get(f"/api/v1/shares/{share_id}")
    assert fetched2.json()["view_count"] > fetched1.json()["view_count"]


def test_alphafold_structure_and_pdb(client: TestClient) -> None:
    meta_resp = client.get("/api/v1/targets/ETS2/structure")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["gene_symbol"] == "ETS2"
    assert meta["uniprot_id"] == "P15036"
    assert meta["mean_plddt"] > 0
    assert len(meta["domains"]) >= 1

    pdb_resp = client.get("/api/v1/targets/ETS2/structure/pdb")
    assert pdb_resp.status_code == 200
    pdb_data = pdb_resp.json()
    assert "ATOM" in pdb_data["pdb_text"]


def test_h5ad_sample_and_upload_conditioning(client: TestClient) -> None:
    dl = client.get("/api/v1/predict/sample-h5ad")
    assert dl.status_code == 200
    assert len(dl.content) > 500

    up = client.post(
        "/api/v1/predict/scrna-h5ad",
        files={"file": ("sample.h5ad", dl.content, "application/octet-stream")},
        data={
            "gene_symbol": "ETS2",
            "chrom": "chr21",
            "pos": "39099950",
            "ref": "T",
            "alt": "C",
            "selected_cluster": "Inflammatory_Macrophage_Patient",
        },
    )
    assert up.status_code == 200
    payload = up.json()
    assert payload["h5ad_summary"]["n_obs"] == 60
    assert payload["h5ad_summary"]["selected_cluster"] == "Inflammatory_Macrophage_Patient"
    assert len(payload["h5ad_summary"]["clusters"]) == 3
    assert payload["conditioning"]["matched_reference_states"][0]["cell_state_id"] == "Inflammatory_Macrophage"


def test_ai_target_copilot_analysis(client: TestClient) -> None:
    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()
    drug_data = client.get(
        "/api/v1/targets/ETS2/druggability",
        params={"direction": "upregulation", "cell_state": "Inflammatory_Macrophage", "causal_prob": 0.97},
    ).json()
    ism_data = client.post(
        "/api/v1/predict/ism",
        json={"gene_symbol": "ETS2", "cell_state_id": "Inflammatory_Macrophage", "intervention_type": "CRISPRi"},
    ).json()

    resp = client.post(
        "/api/v1/copilot/analyze",
        json={
            "question": "請評估 ETS2 是否適合立項以及濕實驗驗證該怎麼設計？",
            "case_data": case_data,
            "druggability_data": drug_data,
            "ism_data": ism_data,
        },
    )
    assert resp.status_code == 200
    res = resp.json()
    assert res["gene_symbol"] == "ETS2"
    assert "ETS2" in res["answer_markdown"]
    assert len(res["suggested_followups"]) >= 2


def test_guest_rate_limit_and_byok(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "false")
    monkeypatch.setenv("GUEST_RATE_LIMIT_PER_MIN", "2")

    # Reset limiter buckets cleanly for isolated test
    from backend.services.rate_limit import get_rate_limiter
    get_rate_limiter()._hits.clear()

    r1 = client.post("/api/v1/predict/variant", json={"query": "IL23R"})
    r2 = client.post("/api/v1/predict/variant", json={"query": "NOD2"})
    r3 = client.post("/api/v1/predict/variant", json={"query": "JAK1"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429

    # BYOK header uses separate higher-limit bucket (120/min)
    r_byok = client.post(
        "/api/v1/predict/variant",
        json={"query": "PCSK9"},
        headers={"X-AlphaGenome-Api-Key": "AIzaSyTestByokKey12345678901234567890"},
    )
    assert r_byok.status_code == 200


def test_security_headers_cors_and_gzip(client: TestClient) -> None:
    # Disallowed arbitrary Railway subdomain must NOT be reflected by CORS
    resp_evil = client.get(
        "/api/v1/health",
        headers={"Origin": "https://evil-attacker.up.railway.app"},
    )
    assert resp_evil.status_code == 200
    assert resp_evil.headers.get("access-control-allow-origin") is None
    assert resp_evil.headers.get("access-control-allow-credentials") is None

    # Security headers present on responses
    assert resp_evil.headers.get("x-content-type-options") == "nosniff"
    assert resp_evil.headers.get("x-frame-options") == "DENY"
    assert resp_evil.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in (resp_evil.headers.get("permissions-policy") or "")
    csp = resp_evil.headers.get("content-security-policy") or ""
    assert "default-src 'self'" in csp
    assert "3Dmol.org" not in csp

    # GZip compression active for large JSON payloads
    resp_gzip = client.get(
        "/api/v1/cases/case_ibd_ets2",
        headers={"Accept-Encoding": "gzip"},
    )
    assert resp_gzip.status_code == 200
    assert resp_gzip.headers.get("content-encoding") == "gzip"


def test_mocked_live_sdk_success_cached_h3k27ac_and_short_ttl(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import numpy as np

    from backend.db.storage import get_cached_api_response
    from backend.engine import live_sdk

    # 1. Verify H3K27ac track metadata filtering excludes repressive marks
    fake_track = SimpleNamespace(
        metadata=[
            {"histone_mark": "H3K27me3", "assay_title": "ChIP-seq"},
            {"histone_mark": "H3K27ac", "assay_title": "ChIP-seq"},
            {"histone_mark": "H3K9me3", "assay_title": "ChIP-seq"},
            {"histone_mark": "H3K27ac", "biosample_name": "macrophage"},
        ]
    )
    assert live_sdk._select_track_indices(fake_track, mark_filter="H3K27ac") == [1, 3]

    # 2. Mock live SDK call -> first call returns live_api, second call hits cached_live
    call_counter = {"count": 0}
    fake_ref = [1.5 + (i % 5) * 0.1 for i in range(120)]
    fake_alt = [3.2 + (i % 5) * 0.1 for i in range(120)]

    def fake_call_sdk_live(**kwargs):
        call_counter["count"] += 1
        return {
            "ontology_term": "CL:0000235",
            "rna_seq": {"ref": fake_ref, "alt": fake_alt, "delta": [round(a - r, 4) for a, r in zip(fake_alt, fake_ref)]},
            "atac_seq": {"ref": fake_ref, "alt": fake_alt, "delta": [round(a - r, 4) for a, r in zip(fake_alt, fake_ref)]},
            "h3k27ac": {"ref": fake_ref, "alt": fake_alt, "delta": [round(a - r, 4) for a, r in zip(fake_alt, fake_ref)]},
            "measured_log2_fc": 1.12,
            "is_fallback_retry": False,
        }

    monkeypatch.setattr(live_sdk, "is_alphagenome_sdk_installed", lambda refresh=False: True)
    monkeypatch.setattr(live_sdk, "_call_official_sdk", fake_call_sdk_live)

    valid_byok = "AIzaSyMockedLiveSdkTestKey1234567890abcd"
    r1 = client.post(
        "/api/v1/predict/variant",
        json={"gene_symbol": "MOCKLIVE1", "chrom": "chr7", "pos": 55200100, "ref": "A", "alt": "G"},
        headers={"X-AlphaGenome-Api-Key": valid_byok},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["data_provenance"] == "live_api"
    assert d1["inference_mode"] == "cloud_api"
    assert d1["sdk_measured_log2_fc"] == pytest.approx(1.12, abs=0.01)
    assert call_counter["count"] == 1

    # Second identical call hits SQLite cache without invoking _call_sdk_live again
    r2 = client.post(
        "/api/v1/predict/variant",
        json={"gene_symbol": "MOCKLIVE1", "chrom": "chr7", "pos": 55200100, "ref": "A", "alt": "G"},
        headers={"X-AlphaGenome-Api-Key": valid_byok},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["data_provenance"] == "cached_live"
    assert call_counter["count"] == 1

    # 3. Degraded retry result writes short ~300s TTL (not 7 days)
    def fake_degraded_retry(**kwargs):
        return {
            "ontology_term": "UBERON:0000178",
            "rna_seq": {"ref": fake_ref, "alt": fake_alt, "delta": [round(a - r, 4) for a, r in zip(fake_alt, fake_ref)]},
            "atac_seq": None,
            "h3k27ac": None,
            "measured_log2_fc": 0.45,
            "is_fallback_retry": True,
        }

    monkeypatch.setattr(live_sdk, "_call_official_sdk", fake_degraded_retry)
    r_deg = client.post(
        "/api/v1/predict/variant",
        json={"gene_symbol": "MOCKDEGR2", "chrom": "chr9", "pos": 22100500, "ref": "C", "alt": "T"},
        headers={"X-AlphaGenome-Api-Key": valid_byok},
    )
    assert r_deg.status_code == 200
    d_deg = r_deg.json()
    win = d_deg["window"]
    cs_id = d_deg["primary_cell_state"]["cell_state_id"]
    onto = live_sdk.CELL_STATE_ONTOLOGY_DUAL.get(cs_id, {}).get("uberon", "UBERON:0000178")
    ck = f"ag2_live_v3:chr9:22100500:C:T:{cs_id}:{onto}:{win['start']}:{win['end']}:120"
    cached_row = get_cached_api_response(ck)
    assert cached_row is not None and cached_row["expires_at"] is not None
    exp_dt = datetime.fromisoformat(cached_row["expires_at"])
    remaining_sec = (exp_dt - datetime.now(timezone.utc)).total_seconds()
    assert 0 < remaining_sec <= 600

    # 4. ISM live SDK fallback on exception
    monkeypatch.setattr(
        live_sdk,
        "_call_official_ism_sdk",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Simulated SDK timeout")),
    )
    base_ism = {
        "variant_id": "chr21:39099950:T:C",
        "chrom": "chr21",
        "pos": 39099950,
        "ref": "T",
        "alt": "C",
        "gene_symbol": "ETS2",
        "cell_state_id": "Inflammatory_Macrophage",
        "sequence_window": [
            {"offset": 0, "genomic_pos": 39099950, "ref_base": "T", "scores": {"A": 0.1, "C": 0.8, "G": -0.1, "T": 0.0}, "max_abs_score": 0.8, "is_variant_pos": True}
        ],
    }
    ism_out = live_sdk.enrich_ism_with_live_sdk(base_ism, api_key=valid_byok, mode="cloud_api")
    assert ism_out["data_provenance"] == "simulated"
    assert "降級" in ism_out["provenance_detail"] or "模擬" in ism_out["provenance_detail"]


def test_mocked_external_apis_tractability_chembl_batch_and_timeout(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from backend.services import external_apis

    batch_urls_seen: list[str] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)  # type: ignore[arg-type]

        def json(self) -> dict:
            return self._payload

    def fake_get(url: str, params=None, headers=None, **kwargs):
        if "rest.ensembl.org" in url:
            return FakeResponse(200, {"id": "ENSG00000199999", "description": "Mocked Kinase [Source:HGNC]", "seq_region_name": "7", "start": 55100000})
        if "target/search.json" in url:
            return FakeResponse(200, {"targets": [{"target_chembl_id": "CHEMBL99999", "organism": "Homo sapiens"}]})
        if "mechanism.json" in url:
            return FakeResponse(
                200,
                {
                    "mechanisms": [
                        {"molecule_chembl_id": "CHEMBL1001", "mechanism_of_action": "Mock inhibitor", "action_type": "INHIBITOR"},
                        {"molecule_chembl_id": "CHEMBL1002", "mechanism_of_action": "Mock degrader", "action_type": "DEGRADER"},
                    ]
                },
            )
        if "molecule.json" in url:
            batch_urls_seen.append(f"{url}?{params}")
            return FakeResponse(
                200,
                {
                    "molecules": [
                        {"molecule_chembl_id": "CHEMBL1001", "pref_name": "MOCKINIB", "max_phase": 3},
                        {"molecule_chembl_id": "CHEMBL1002", "pref_name": "MOCKTAC", "max_phase": 2},
                    ]
                },
            )
        if "myvariant.info" in url:
            return FakeResponse(200, {"hits": [{"clinvar": {"rcv": [{"clinical_significance": "Pathogenic"}]}}]})
        return FakeResponse(404, {})

    def fake_post(url: str, json=None, headers=None, **kwargs):
        if "opentargets.org" in url:
            return FakeResponse(
                200,
                {
                    "data": {
                        "target": {
                            "id": "ENSG00000199999",
                            "approvedSymbol": "MOCKKIN1",
                            "approvedName": "Mocked Druggable Kinase 1",
                            "tractability": [
                                {"label": "Approved Drug", "modality": "SM", "value": True},
                                {"label": "Clinical Precedence", "modality": "AB", "value": False},
                                {"label": "Literature", "modality": "PR", "value": True},
                            ],
                            "associatedDiseases": {
                                "rows": [{"score": 0.88, "disease": {"id": "EFO_1", "name": "Inflammatory Bowel Disease"}}]
                            },
                        }
                    }
                },
            )
        return FakeResponse(404, {})

    def fake_request(method: str, url: str, params=None, json=None, headers=None, **kwargs):
        if method.upper() == "POST":
            return fake_post(url, json=json, headers=headers, **kwargs)
        return fake_get(url, params=params, headers=headers, **kwargs)

    from types import SimpleNamespace

    external_apis.reset_circuit_breakers()
    monkeypatch.setattr(external_apis, "_get_http_client", lambda: SimpleNamespace(request=fake_request))

    resp = client.get(
        "/api/v1/targets/MOCKKIN1/druggability",
        params={"direction": "upregulation", "cell_state": "Inflammatory_Macrophage", "causal_prob": 0.95},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ensembl_id"] == "ENSG00000199999"
    assert "Live API" in data["data_sources"]["open_targets"]
    assert "Live API" in data["data_sources"]["chembl"]
    assert len(batch_urls_seen) == 1
    assert "molecule_chembl_id__in" in batch_urls_seen[0]
    assert any(c["name"] == "MOCKINIB" for c in data["known_compounds"])

    # Timeout fallback must never raise 500
    def raise_timeout(*args, **kwargs):
        raise httpx.TimeoutException("simulated timeout")

    monkeypatch.setattr(external_apis, "_get_http_client", lambda: SimpleNamespace(request=raise_timeout))

    resp_timeout = client.get("/api/v1/targets/TIMEOUTGENE1/druggability")
    assert resp_timeout.status_code == 200
    assert resp_timeout.json()["gene_symbol"] == "TIMEOUTGENE1"


def test_auth_rbac_negative_matrix_and_logout_revocation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    # 1. Missing / malformed / alg=none forged JWT -> 401
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/workspaces").status_code == 401
    assert client.get("/api/v1/admin/usage").status_code == 401

    forged_header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    forged_payload = base64.urlsafe_b64encode(b'{"sub":"usr_fake","role":"admin","exp":9999999999}').rstrip(b"=").decode()
    forged_jwt = f"{forged_header}.{forged_payload}.fake"
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged_jwt}"}).status_code == 401

    # 2. Duplicate registration -> 400; wrong password -> 401
    dup = client.post(
        "/api/v1/auth/register",
        json={"email": "lead.scientist@alphagenome2.org", "password": "AnotherPassword1!", "display_name": "Dup"},
    )
    assert dup.status_code == 400

    bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "lead.scientist@alphagenome2.org", "password": "WrongPassword!"},
    )
    assert bad_pw.status_code == 401

    # Login as existing admin (created in test_auth_and_workspaces_crud)
    admin_login = client.post(
        "/api/v1/auth/login",
        json={"email": "lead.scientist@alphagenome2.org", "password": "StrongPassword123!"},
    )
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    # Register second user -> researcher role
    res_reg = client.post(
        "/api/v1/auth/register",
        json={"email": "researcher.two@alphagenome2.org", "password": "ResearcherPass123!", "display_name": "Dr. Chen"},
    )
    assert res_reg.status_code == 200
    assert res_reg.json()["user"]["role"] == "researcher"
    res_token = res_reg.json()["access_token"]
    res_headers = {"Authorization": f"Bearer {res_token}"}

    # 3. Researcher cannot access admin usage -> 403
    assert client.get("/api/v1/admin/usage", headers=res_headers).status_code == 403

    # 4. Admin creates private & team-shared workspaces
    priv_ws = client.post(
        "/api/v1/workspaces",
        headers=admin_headers,
        json={"name": "Admin Private WS", "is_team_shared": False},
    ).json()["workspace_id"]
    shared_ws = client.post(
        "/api/v1/workspaces",
        headers=admin_headers,
        json={"name": "Team ReadOnly Shared WS", "is_team_shared": True},
    ).json()["workspace_id"]

    sample_item = {
        "title": "Candidate Snapshot",
        "gene_symbol": "ETS2",
        "variant_id": "chr21:39099950:T:C",
        "cell_state_id": "Inflammatory_Macrophage",
        "direction": "upregulation",
        "notes": "RBAC test",
        "snapshot": {"gene": "ETS2"},
    }

    # Private workspace: researcher cannot read or write -> 403
    assert client.get(f"/api/v1/workspaces/{priv_ws}/items", headers=res_headers).status_code == 403
    assert client.post(f"/api/v1/workspaces/{priv_ws}/items", headers=res_headers, json=sample_item).status_code == 403

    # Team-shared workspace: non-member researcher can read (200) but CANNOT write (403)
    assert client.get(f"/api/v1/workspaces/{shared_ws}/items", headers=res_headers).status_code == 200
    assert client.post(f"/api/v1/workspaces/{shared_ws}/items", headers=res_headers, json=sample_item).status_code == 403

    # Admin grants researcher 'editor' role -> researcher can now write and delete
    grant = client.post(
        f"/api/v1/workspaces/{shared_ws}/members",
        headers=admin_headers,
        json={"email": "researcher.two@alphagenome2.org", "role": "editor"},
    )
    assert grant.status_code == 200
    assert grant.json()["role"] == "editor"

    added = client.post(f"/api/v1/workspaces/{shared_ws}/items", headers=res_headers, json=sample_item)
    assert added.status_code == 200
    added_item_id = added.json()["item_id"]
    assert client.delete(f"/api/v1/workspaces/{shared_ws}/items/{added_item_id}", headers=res_headers).status_code == 200

    # 5. POST /api/v1/config with ALPHAGENOME_REQUIRE_ADMIN_CONFIG=1
    monkeypatch.setenv("ALPHAGENOME_REQUIRE_ADMIN_CONFIG", "1")
    assert client.post("/api/v1/config", json={"mode": "simulation"}).status_code == 401
    assert client.post("/api/v1/config", headers=res_headers, json={"mode": "simulation"}).status_code == 403
    assert client.post("/api/v1/config", headers=admin_headers, json={"mode": "simulation"}).status_code == 200
    monkeypatch.delenv("ALPHAGENOME_REQUIRE_ADMIN_CONFIG", raising=False)

    # 6. Logout revokes JWT -> subsequent /auth/me returns 401
    logout_resp = client.post("/api/v1/auth/logout", headers=res_headers)
    assert logout_resp.status_code == 200
    assert logout_resp.json()["revoked"] is True
    assert client.get("/api/v1/auth/me", headers=res_headers).status_code == 401


def test_h5ad_invalid_oversized_and_cluster_profiles(client: TestClient) -> None:
    # 1. Valid upload includes cluster_profiles for zero-latency cluster switching
    dl = client.get("/api/v1/predict/sample-h5ad")
    up_ok = client.post(
        "/api/v1/predict/scrna-h5ad",
        files={"file": ("sample.h5ad", dl.content, "application/octet-stream")},
        data={"gene_symbol": "ETS2"},
    )
    assert up_ok.status_code == 200
    summary = up_ok.json()["h5ad_summary"]
    assert "cluster_profiles" in summary
    assert len(summary["cluster_profiles"]) == 3

    # 2. Corrupt non-HDF5 bytes -> 400
    up_bad = client.post(
        "/api/v1/predict/scrna-h5ad",
        files={"file": ("corrupt.h5ad", b"not-a-valid-hdf5-file" * 20, "application/octet-stream")},
        data={"gene_symbol": "ETS2"},
    )
    assert up_bad.status_code == 400

    # 3. Oversized >25 MB upload -> 413
    oversized = b"\x00" * (25 * 1024 * 1024 + 1024)
    up_big = client.post(
        "/api/v1/predict/scrna-h5ad",
        files={"file": ("huge.h5ad", oversized, "application/octet-stream")},
        data={"gene_symbol": "ETS2"},
    )
    assert up_big.status_code == 413


def test_shares_payload_limit_ttl_and_rate_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.services.rate_limit import get_rate_limiter

    # 1. Oversized snapshot > 1 MB rejected by Pydantic validation (422)
    big_snapshot = {"blob": "x" * (1024 * 1024 + 2048)}
    resp_big = client.post(
        "/api/v1/shares",
        json={
            "title": "Too Big Share",
            "gene_symbol": "ETS2",
            "variant_id": "chr21:39099950:T:C",
            "cell_state_id": "Inflammatory_Macrophage",
            "snapshot": big_snapshot,
        },
    )
    assert resp_big.status_code == 422

    # Missing share -> 404
    assert client.get("/api/v1/shares/ag2-doesnotexist").status_code == 404

    # 2. Anonymous share gets 30-day TTL & strict 10/min rate limit (429 + Retry-After)
    monkeypatch.setenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "false")
    get_rate_limiter()._hits.clear()

    valid_payload = {
        "title": "Valid Anon Share",
        "gene_symbol": "ETS2",
        "variant_id": "chr21:39099950:T:C",
        "cell_state_id": "Inflammatory_Macrophage",
        "snapshot": {"ok": True},
    }
    for idx in range(10):
        r = client.post("/api/v1/shares", json=valid_payload)
        assert r.status_code == 200, f"request {idx} failed: {r.text}"
        if idx == 0:
            assert r.json().get("expires_at") is not None

    r_limited = client.post("/api/v1/shares", json=valid_payload)
    assert r_limited.status_code == 429
    assert int(r_limited.headers.get("retry-after", "0")) >= 1
    get_rate_limiter()._hits.clear()


def test_spa_api_404_and_path_traversal(client: TestClient) -> None:
    assert client.get("/api/v1/nonexistent_endpoint").status_code == 404
    assert client.get("/api/unknown").status_code == 404

    # Path traversal attempts must never leak .env secrets
    for probe in ("/../../.env", "/..%2F..%2F.env", "/backend/.env"):
        r = client.get(probe)
        assert "ALPHA_GENOME_API_KEY" not in r.text


def test_copilot_multiturn_sse_stream_and_per_cell_state_case(client: TestClient) -> None:
    # Per-cell-state benchmark query
    case_resp = client.get(
        "/api/v1/cases/case_ibd_ets2",
        params={"cell_state_id": "DAM_Microglia"},
    )
    assert case_resp.status_code == 200
    case_data = case_resp.json()
    assert case_data["primary_cell_state"]["cell_state_id"] == "DAM_Microglia"

    # Co-pilot multi-turn with history
    history = [
        {"role": "user", "content": "ETS2 的主要調控方向是什麼？"},
        {"role": "assistant", "content": "ETS2 在發炎性巨噬細胞中呈病理性上調。"},
    ]
    sync_resp = client.post(
        "/api/v1/copilot/analyze",
        json={
            "question": "請根據以上背景補充濕實驗驗證步驟",
            "case_data": case_data,
            "history": history,
        },
    )
    assert sync_resp.status_code == 200
    assert "fallback_reason" in sync_resp.json()

    # Co-pilot SSE stream
    with client.stream(
        "POST",
        "/api/v1/copilot/analyze/stream",
        json={
            "question": "請評估 ETS2 成藥性與脫靶風險",
            "case_data": case_data,
            "history": history,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in (stream_resp.headers.get("content-type") or "")
        body = "".join(stream_resp.iter_text())
        assert "event: meta" in body
        assert "event: chunk" in body
        assert "event: done" in body
        assert "ETS2" in body


def test_batch_jobs_multi_tenant_isolation(client: TestClient) -> None:
    # Register two separate researchers for isolation check
    u_a = client.post(
        "/api/v1/auth/register",
        json={"email": "tenant.a@alphagenome2.org", "password": "PasswordA123!", "display_name": "Tenant A"},
    ).json()
    u_b = client.post(
        "/api/v1/auth/register",
        json={"email": "tenant.b@alphagenome2.org", "password": "PasswordB123!", "display_name": "Tenant B"},
    ).json()
    admin_token = client.post(
        "/api/v1/auth/login",
        json={"email": "lead.scientist@alphagenome2.org", "password": "StrongPassword123!"},
    ).json()["access_token"]

    hdr_a = {"Authorization": f"Bearer {u_a['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {u_b['access_token']}"}
    hdr_admin = {"Authorization": f"Bearer {admin_token}"}

    mini_vcf = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr21\t39099950\trs2836882\tT\tC\t99\tPASS\tGENE=ETS2\n"

    # Tenant A submits a private batch job
    job_a = client.post(
        "/api/v1/batch/submit",
        headers=hdr_a,
        json={"vcf_text": mini_vcf, "target_cell_state": "Inflammatory_Macrophage", "disease_context": "IBD"},
    )
    assert job_a.status_code == 200
    job_a_id = job_a.json()["job_id"]

    # Tenant A & Admin can see job_a
    assert any(j["job_id"] == job_a_id for j in client.get("/api/v1/batch/jobs", headers=hdr_a).json())
    assert any(j["job_id"] == job_a_id for j in client.get("/api/v1/batch/jobs", headers=hdr_admin).json())
    assert client.get(f"/api/v1/batch/jobs/{job_a_id}", headers=hdr_a).status_code == 200
    assert client.get(f"/api/v1/batch/jobs/{job_a_id}", headers=hdr_admin).status_code == 200

    # Tenant B & Anonymous guest CANNOT see job_a in list or fetch by ID (403)
    assert all(j["job_id"] != job_a_id for j in client.get("/api/v1/batch/jobs", headers=hdr_b).json())
    assert all(j["job_id"] != job_a_id for j in client.get("/api/v1/batch/jobs").json())
    assert client.get(f"/api/v1/batch/jobs/{job_a_id}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/v1/batch/jobs/{job_a_id}").status_code == 403


def test_sse_bypasses_gzip_and_emits_error_event(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app import main as main_mod

    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()

    # 1. Even with Accept-Encoding: gzip, SSE stream must NOT be gzip-buffered
    with client.stream(
        "POST",
        "/api/v1/copilot/analyze/stream",
        headers={"Accept-Encoding": "gzip"},
        json={"question": "請簡評 ETS2 靶點", "case_data": case_data},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers.get("content-encoding") is None
        body = "".join(stream_resp.iter_text())
        assert "event: meta" in body and "event: done" in body

    # 2. Exception mid-stream emits sanitized event: error
    def exploding_stream(**kwargs):
        yield {"event": "meta", "data": {"engine": "gemini_live"}}
        raise RuntimeError("Upstream stream crashed")

    monkeypatch.setattr(main_mod, "stream_copilot_answer", exploding_stream)
    with client.stream(
        "POST",
        "/api/v1/copilot/analyze/stream",
        json={"question": "trigger error", "case_data": case_data},
    ) as err_resp:
        assert err_resp.status_code == 200
        err_body = "".join(err_resp.iter_text())
        assert "event: error" in err_body
        assert "copilot_stream_error" in err_body
        assert "Upstream stream crashed" not in err_body


def test_workspace_rbac_member_lifecycle_email_masking_and_crud(client: TestClient) -> None:
    # Create dedicated owner & collaborator & outsider accounts
    owner = client.post(
        "/api/v1/auth/register",
        json={"email": "ws.owner@alphagenome2.org", "password": "OwnerPass123!", "display_name": "WS Owner"},
    ).json()
    collab = client.post(
        "/api/v1/auth/register",
        json={"email": "ws.collab@alphagenome2.org", "password": "CollabPass123!", "display_name": "WS Collab"},
    ).json()
    outsider = client.post(
        "/api/v1/auth/register",
        json={"email": "ws.outsider@alphagenome2.org", "password": "OutsiderPass123!", "display_name": "WS Outsider"},
    ).json()

    hdr_owner = {"Authorization": f"Bearer {owner['access_token']}"}
    hdr_collab = {"Authorization": f"Bearer {collab['access_token']}"}
    hdr_outsider = {"Authorization": f"Bearer {outsider['access_token']}"}

    ws = client.post(
        "/api/v1/workspaces",
        headers=hdr_owner,
        json={"name": "RBAC Lifecycle WS", "description": "Initial", "is_team_shared": True},
    ).json()
    ws_id = ws["workspace_id"]

    # Non-member outsider CANNOT view members even on team-shared workspace (403)
    assert client.get(f"/api/v1/workspaces/{ws_id}/members", headers=hdr_outsider).status_code == 403

    # Owner cannot be demoted or removed (400)
    assert (
        client.post(
            f"/api/v1/workspaces/{ws_id}/members",
            headers=hdr_owner,
            json={"user_id": owner["user"]["user_id"], "role": "viewer"},
        ).status_code
        == 400
    )
    assert (
        client.delete(
            f"/api/v1/workspaces/{ws_id}/members/{owner['user']['user_id']}",
            headers=hdr_owner,
        ).status_code
        == 400
    )

    # Add collaborator as editor
    add_r = client.post(
        f"/api/v1/workspaces/{ws_id}/members",
        headers=hdr_owner,
        json={"email": "ws.collab@alphagenome2.org", "role": "editor"},
    )
    assert add_r.status_code == 200

    # Owner sees emails; non-owner editor sees member list WITHOUT email PII
    owner_members = client.get(f"/api/v1/workspaces/{ws_id}/members", headers=hdr_owner).json()
    assert any(m.get("email") == "ws.collab@alphagenome2.org" for m in owner_members)

    collab_members = client.get(f"/api/v1/workspaces/{ws_id}/members", headers=hdr_collab).json()
    assert len(collab_members) >= 2
    assert all("email" not in m for m in collab_members)

    # Remove collaborator -> subsequent member list & write return 403
    rm_r = client.delete(
        f"/api/v1/workspaces/{ws_id}/members/{collab['user']['user_id']}",
        headers=hdr_owner,
    )
    assert rm_r.status_code == 200
    assert rm_r.json()["removed"] is True
    assert client.get(f"/api/v1/workspaces/{ws_id}/members", headers=hdr_collab).status_code == 403

    # PATCH workspace (non-owner 403, owner 200)
    assert client.patch(f"/api/v1/workspaces/{ws_id}", headers=hdr_collab, json={"name": "Hacked"}).status_code == 403
    patched = client.patch(
        f"/api/v1/workspaces/{ws_id}",
        headers=hdr_owner,
        json={"name": "Renamed WS", "description": "Updated", "is_team_shared": False},
    )
    assert patched.status_code == 200
    assert patched.json()["name"] == "Renamed WS"
    assert patched.json()["is_team_shared"] is False

    # DELETE workspace (non-owner 403, owner 200, then 404)
    assert client.delete(f"/api/v1/workspaces/{ws_id}", headers=hdr_collab).status_code == 403
    del_ws = client.delete(f"/api/v1/workspaces/{ws_id}", headers=hdr_owner)
    assert del_ws.status_code == 200
    assert del_ws.json()["deleted"] is True
    assert client.get(f"/api/v1/workspaces/{ws_id}/items", headers=hdr_owner).status_code == 404


def test_share_delete_authorization(client: TestClient) -> None:
    u1 = client.post(
        "/api/v1/auth/register",
        json={"email": "share.owner@alphagenome2.org", "password": "SharePass123!", "display_name": "Share Owner"},
    ).json()
    u2 = client.post(
        "/api/v1/auth/register",
        json={"email": "share.other@alphagenome2.org", "password": "SharePass123!", "display_name": "Share Other"},
    ).json()
    hdr_u1 = {"Authorization": f"Bearer {u1['access_token']}"}
    hdr_u2 = {"Authorization": f"Bearer {u2['access_token']}"}

    created = client.post(
        "/api/v1/shares",
        headers=hdr_u1,
        json={
            "title": "Owned Share",
            "gene_symbol": "ETS2",
            "variant_id": "chr21:39099950:T:C",
            "cell_state_id": "Inflammatory_Macrophage",
            "snapshot": {"gene": "ETS2"},
        },
    ).json()
    share_id = created["share_id"]

    # Unauthenticated -> 401; another researcher -> 403; owner -> 200
    assert client.delete(f"/api/v1/shares/{share_id}").status_code == 401
    assert client.delete(f"/api/v1/shares/{share_id}", headers=hdr_u2).status_code == 403
    del_resp = client.delete(f"/api/v1/shares/{share_id}", headers=hdr_u1)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/v1/shares/{share_id}").status_code == 404


def test_anonymous_batch_jobs_sql_filter_not_truncated(client: TestClient) -> None:
    user = client.post(
        "/api/v1/auth/register",
        json={"email": "batch.flood@alphagenome2.org", "password": "BatchPass123!", "display_name": "Batch User"},
    ).json()
    hdr_user = {"Authorization": f"Bearer {user['access_token']}"}
    mini_vcf = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr21\t39099950\trs2836882\tT\tC\t99\tPASS\tGENE=ETS2\n"

    # Submit an anonymous job first, then a newer user-owned job
    anon_job_id = client.post(
        "/api/v1/batch/submit",
        json={"vcf_text": mini_vcf, "target_cell_state": "Inflammatory_Macrophage", "disease_context": "IBD"},
    ).json()["job_id"]
    user_job_id = client.post(
        "/api/v1/batch/submit",
        headers=hdr_user,
        json={"vcf_text": mini_vcf, "target_cell_state": "Inflammatory_Macrophage", "disease_context": "IBD"},
    ).json()["job_id"]
    assert user_job_id != anon_job_id

    # With limit=1, anonymous query MUST still return anon_job_id via SQL WHERE owner_user_id IS NULL
    anon_list = client.get("/api/v1/batch/jobs", params={"limit": 1}).json()
    assert len(anon_list) == 1
    assert anon_list[0]["job_id"] == anon_job_id


def test_auth_login_lockout_and_rate_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.services.auth_service import clear_login_failures
    from backend.services.rate_limit import get_rate_limiter

    email = "lockout.test@alphagenome2.org"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "CorrectPassword123!", "display_name": "Lockout Target"},
    )
    clear_login_failures(email)

    # 5 failed password attempts trigger temporary lockout (6th attempt -> 429 even with correct password)
    for _ in range(5):
        r_fail = client.post("/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"})
        assert r_fail.status_code == 401
    r_locked = client.post("/api/v1/auth/login", json={"email": email, "password": "CorrectPassword123!"})
    assert r_locked.status_code == 429
    clear_login_failures(email)

    # Enable rate limit -> >10 login requests/min returns 429 + Retry-After
    monkeypatch.setenv("ALPHAGENOME_DISABLE_RATE_LIMIT", "false")
    get_rate_limiter()._hits.clear()
    for _ in range(10):
        r_ok = client.post("/api/v1/auth/login", json={"email": email, "password": "CorrectPassword123!"})
        assert r_ok.status_code == 200
    r_rl = client.post("/api/v1/auth/login", json={"email": email, "password": "CorrectPassword123!"})
    assert r_rl.status_code == 429
    assert int(r_rl.headers.get("retry-after", "0")) >= 1
    get_rate_limiter()._hits.clear()


def test_deep_health_request_id_and_admin_metrics(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.app import main as main_mod

    # 1. Deep health fields & X-Request-ID echo
    resp = client.get("/api/v1/health", headers={"X-Request-ID": "trace-ag2-999"})
    assert resp.status_code == 200
    assert resp.headers.get("x-request-id") == "trace-ag2-999"
    h = resp.json()
    assert h["db_ok"] is True
    assert h["schema_version"] >= 2
    assert h["disk_free_mb"] > 0

    # 2. DB failure -> 503 degraded health
    monkeypatch.setattr(
        main_mod,
        "check_db_health",
        lambda: {"db_ok": False, "schema_version": 2, "disk_free_mb": 0.0, "error": "simulated db error"},
    )
    resp_503 = client.get("/api/v1/health")
    assert resp_503.status_code == 503
    assert resp_503.json()["status"] == "degraded"
    assert resp_503.json()["db_ok"] is False
    monkeypatch.undo()

    # 3. Admin metrics endpoint RBAC
    assert client.get("/api/v1/admin/metrics").status_code == 401
    admin_token = client.post(
        "/api/v1/auth/login",
        json={"email": "lead.scientist@alphagenome2.org", "password": "StrongPassword123!"},
    ).json()["access_token"]
    metrics_resp = client.get("/api/v1/admin/metrics", headers={"Authorization": f"Bearer {admin_token}"})
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["runtime"]["total_requests"] >= 1
    assert m["database"]["db_ok"] is True


def test_compare_haplotype_and_html_dossier_export(client: TestClient) -> None:
    # 1. POST /api/v1/predict/compare
    cmp_resp = client.post(
        "/api/v1/predict/compare",
        json={
            "queries": [{"query": "ETS2"}, {"query": "IL23R"}, {"query": "TCF7L2"}],
            "cell_state_id": "Inflammatory_Macrophage",
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert len(cmp_data["items"]) == 3
    assert {it["gene_symbol"] for it in cmp_data["items"]} == {"ETS2", "IL23R", "TCF7L2"}

    # 2. POST /api/v1/predict/haplotype
    hap_resp = client.post(
        "/api/v1/predict/haplotype",
        json={
            "variants": [
                {"chrom": "chr21", "pos": 39099950, "ref": "T", "alt": "C", "gene_symbol": "ETS2"},
                {"chrom": "chr21", "pos": 39102500, "ref": "G", "alt": "A", "gene_symbol": "ETS2"},
            ],
            "gene_symbol": "ETS2",
            "cell_state_id": "Inflammatory_Macrophage",
        },
    )
    assert hap_resp.status_code == 200
    hap_data = hap_resp.json()
    assert hap_data["gene_symbol"] == "ETS2"
    assert len(hap_data["individual_log2_fcs"]) == 2
    assert "combined_log2_fc" in hap_data
    assert "epistasis_delta" in hap_data

    # 3. POST /api/v1/export/dossier with fmt="html" -> printable HTMLResponse
    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()
    html_resp = client.post(
        "/api/v1/export/dossier",
        json={"case_data": case_data, "fmt": "html"},
    )
    assert html_resp.status_code == 200
    assert "text/html" in (html_resp.headers.get("content-type") or "")
    assert "<!DOCTYPE html>" in html_resp.text
    assert "ETS2" in html_resp.text


def test_cellgemma_status_and_health_feature(client: TestClient) -> None:
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert "cellgemma_perturbation" in (health_resp.json().get("features") or [])

    status_resp = client.get("/api/v1/cellgemma/status")
    assert status_resp.status_code == 200
    st = status_resp.json()
    assert st["model_name"] == "google/cellgemma-e4b"
    assert st["effective_mode"] == "calibrated_simulation"
    assert "tahoe" in st["available_decoders"]
    assert "k562" in st["available_decoders"]
    assert len(st["presets"]) >= 4


def test_cellgemma_perturb_crispr_and_custom_h5ad_expression(client: TestClient) -> None:
    # 1. Calibrated CRISPR KO validation on ETS2
    r1 = client.post(
        "/api/v1/cellgemma/perturb",
        json={
            "cell_state_id": "Inflammatory_Macrophage",
            "target_gene": "ETS2",
            "target_direction": "upregulation",
            "perturbation_type": "crispr",
            "perturbation_name": "ETS2",
            "decoder": "k562",
            "top_k_genes": 16,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["data_provenance"] == "simulated"
    assert d1["target_gene"] == "ETS2"
    assert d1["target_gene_lfc"] < 0
    assert -100.0 <= d1["disease_reversal_score"] <= 100.0
    assert d1["disease_reversal_score"] > 50.0
    assert d1["cell_sentence_gene_count"] >= 20
    assert len(d1["residual_genes"]) > 5
    assert any(g["sign"] == "-" and g["gene"] == "ETS2" for g in d1["residual_genes"])

    # 2. Custom .h5ad cluster expression dictionary
    r2 = client.post(
        "/api/v1/cellgemma/perturb",
        json={
            "cell_state_id": "Inflammatory_Macrophage",
            "cell_source_label": "patient_colon.h5ad · Cluster_Mac_1",
            "custom_expression": {"SPP1": 9.8, "IL1B": 9.3, "ETS2": 8.1, "GAPDH": 10.5},
            "target_gene": "ETS2",
            "target_direction": "upregulation",
            "perturbation_type": "small_molecule",
            "perturbation_name": "Trametinib",
            "decoder": "tahoe",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert "patient_colon.h5ad" in d2["cell_source_label"]
    assert d2["cell_sentence_preview"].startswith("GAPDH")


def test_cellgemma_screen_ranking_and_limit(client: TestClient) -> None:
    ok_resp = client.post(
        "/api/v1/cellgemma/screen",
        json={
            "cell_state_id": "Inflammatory_Macrophage",
            "target_gene": "ETS2",
            "target_direction": "upregulation",
            "decoder": "tahoe",
            "candidates": [
                {"perturbation_type": "small_molecule", "perturbation_name": "Trametinib"},
                {"perturbation_type": "crispr", "perturbation_name": "ETS2", "decoder": "k562"},
                {"perturbation_type": "small_molecule", "perturbation_name": "Ruxolitinib"},
            ],
        },
    )
    assert ok_resp.status_code == 200
    items = ok_resp.json()["results"]
    assert len(items) == 3
    scores = [it["disease_reversal_score"] for it in items]
    assert scores == sorted(scores, reverse=True)
    assert [it["rank"] for it in items] == [1, 2, 3]

    # Over 10 candidates must fail validation (422)
    too_many = client.post(
        "/api/v1/cellgemma/screen",
        json={
            "cell_state_id": "Inflammatory_Macrophage",
            "candidates": [
                {"perturbation_type": "small_molecule", "perturbation_name": f"Comp_{i}"}
                for i in range(11)
            ],
        },
    )
    assert too_many.status_code in {400, 422}


def test_cellgemma_ssrf_endpoint_blocked_in_production(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RENDER", "true")

    for bad_url in (
        "http://127.0.0.1:8080",
        "https://169.254.169.254/latest",
        "https://localhost:8080",
        "http://public-example.org/worker",
    ):
        resp = client.post(
            "/api/v1/cellgemma/perturb",
            headers={"X-CellGemma-Endpoint": bad_url},
            json={
                "cell_state_id": "Inflammatory_Macrophage",
                "perturbation_type": "crispr",
                "perturbation_name": "ETS2",
            },
        )
        assert resp.status_code == 400, f"Expected SSRF/HTTP block for {bad_url}"


def test_cellgemma_remote_gpu_live_and_cache(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.services import cellgemma_service

    calls = {"count": 0}

    class _FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "model_id": "google/cellgemma-e4b",
                "residual_genes": [
                    {"gene": "ETS2", "sign": "-", "residual_score": -0.95, "predicted_lfc": -2.1},
                    {"gene": "IL1B", "sign": "-", "residual_score": -0.80, "predicted_lfc": -1.7},
                    {"gene": "IL10", "sign": "+", "residual_score": 0.65, "predicted_lfc": 1.3},
                ],
            }

    class _FakeGpuClient:
        def post(self, url, json=None, headers=None):
            calls["count"] += 1
            return _FakeResp()

    monkeypatch.setenv("RENDER", "false")
    monkeypatch.setattr(cellgemma_service, "_get_cellgemma_http_client", lambda: _FakeGpuClient())
    monkeypatch.setattr(
        cellgemma_service,
        "validate_cellgemma_endpoint",
        lambda url: url.strip().rstrip("/"),
    )

    payload = {
        "cell_state_id": "Inflammatory_Macrophage",
        "target_gene": "ETS2",
        "target_direction": "upregulation",
        "perturbation_type": "small_molecule",
        "perturbation_name": "LiveGpuTestDrug",
        "decoder": "tahoe",
    }
    headers = {"X-CellGemma-Endpoint": "https://gpu-worker.example.com", "X-CellGemma-Token": "tok_123"}

    first = client.post("/api/v1/cellgemma/perturb", json=payload, headers=headers)
    assert first.status_code == 200
    assert first.json()["data_provenance"] == "live_gpu"
    assert first.json()["mode"] == "remote_gpu"
    assert calls["count"] == 1

    second = client.post("/api/v1/cellgemma/perturb", json=payload, headers=headers)
    assert second.status_code == 200
    assert second.json()["data_provenance"] == "cached_gpu"
    assert calls["count"] == 1


def test_copilot_includes_cellgemma_perturbation_context(client: TestClient) -> None:
    case_data = client.get("/api/v1/cases/case_ibd_ets2").json()
    cg_data = client.post(
        "/api/v1/cellgemma/perturb",
        json={
            "cell_state_id": "Inflammatory_Macrophage",
            "target_gene": "ETS2",
            "target_direction": "upregulation",
            "perturbation_type": "small_molecule",
            "perturbation_name": "Trametinib",
            "decoder": "tahoe",
        },
    ).json()

    resp = client.post(
        "/api/v1/copilot/analyze",
        json={
            "question": "請評估 ETS2 的 Go/No-Go 立項可行性",
            "case_data": case_data,
            "perturbation_data": cg_data,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Trametinib" in body["answer_markdown"]
    assert "CellGemma" in body["answer_markdown"]
