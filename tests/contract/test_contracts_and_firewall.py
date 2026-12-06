"""Contract tests for Mock Workers, DMZ ag2-client, Stateless Virtual DDI, Auth, MCP Servers, and Firewall Config."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from mcp.server import MCPServer

from workers import load_worker_module

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_file_module(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Mock Workers HTTP TestClient Contracts
# ---------------------------------------------------------------------------


def test_mock_worker_cellgemma_vllm_contract():
    mod = load_worker_module("cellgemma-vllm")
    with TestClient(mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["chat_template_disabled"] is True

        comp = client.post(
            "/v1/completions",
            json={
                "prompt": "CellType: LUAD\nSource: KRAS DUSP6\nMean Global prediction: GAPDH\nTarget:",
                "temperature": 0.7,
                "add_special_tokens": False,
            },
        )
        assert comp.status_code == 200
        body = comp.json()
        assert body["object"] == "text_completion"
        assert len(body["choices"][0]["text"]) > 0

        inf = client.post(
            "/infer",
            json={
                "prompt": "Source: KRAS\nTarget:",
                "perturbation_name": "LEAD-KRAS-01",
                "smiles": "C=CC(=O)N1CCNCC1",
                "decoder": "tahoe",
            },
        )
        assert inf.status_code == 200
        inf_json = inf.json()
        assert len(inf_json["residual_tokens"]) > 0
        assert isinstance(inf_json["predicted_lfc"], dict)
        assert 0.0 <= inf_json["disease_reversal_score"] <= 1.0


def test_mock_worker_boltz2_contract():
    mod = load_worker_module("boltz2-worker")
    with TestClient(mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["offline_msa_enforced"] is True

        res = client.post(
            "/rescore",
            json={
                "job_id": "boltz-test-1",
                "target_gene": "KRAS",
                "items": [
                    {
                        "mol_id": "LEAD-KRAS-01",
                        "smiles": "C=CC(=O)N1CCNCC1",
                        "protein_sequence": "MTEYKLVVVGACGVGKSAL",
                        "yaml_content": "version: 1\nmsa: empty\n",
                        "msa_path": "empty",
                    }
                ],
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["results"]) == 1
        assert data["boltz2_affinity_kcal"] < 0
        assert 0.0 < data["boltz2_iptm"] <= 1.0
        assert data["results"][0]["msa_mode"] == "local_or_empty_offline"


def test_mock_worker_unidock_contract():
    mod = load_worker_module("unidock-worker")
    with TestClient(mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        res = client.post(
            "/screen",
            json={
                "run_id": "run-test",
                "target_name": "KRAS-G12C",
                "pdb_id": "6OIM",
                "covalent_residue": "CYS12",
                "candidates": [
                    {"mol_id": "COV-1", "smiles": "C=CC(=O)N1CCNCC1"},
                    {"mol_id": "NONCOV-1", "smiles": "COc1ccccc1"},
                ],
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["results"]) == 2
        by_id = {r["mol_id"]: r for r in data["results"]}
        assert by_id["COV-1"]["is_covalent"] is True
        assert by_id["COV-1"]["covalent_residue"] == "CYS12"
        assert by_id["NONCOV-1"]["is_covalent"] is False
        assert by_id["COV-1"]["unidock_kcal"] < 0


def test_mock_worker_admet_txgemma_contract():
    mod = load_worker_module("admet-txgemma-worker")
    with TestClient(mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        res = client.post(
            "/predict",
            json={
                "mol_id": "LEAD-KRAS-01",
                "smiles": "C=CC(=O)N1CCN(c2nc(=O)n(-c3c(C)cccc3Cl)c3nc(N4CC(C)CC4)ncc23)CC1",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["admet_endpoints"]) >= 41
        assert "herg_prob" in data["admet_endpoints"]
        assert "cyp3a4_inhib_prob" in data["admet_endpoints"]
        assert "TxGemma-TDC" in data["txgemma_rationale"]


def test_mock_worker_aizynth_contract():
    mod = load_worker_module("aizynth-worker")
    with TestClient(mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        res = client.post(
            "/retrosynth",
            json={
                "mol_id": "LEAD-KRAS-01",
                "smiles": "C=CC(=O)N1CCNCC1",
                "time_limit": 60,
                "max_transforms": 5,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert 1.0 <= data["sa_score"] <= 10.0
        assert isinstance(data["aizynth_solved"], bool)
        assert 1 <= data["aizynth_steps"] <= 5
        assert "tree" in data["aizynth_route_json"]


# ---------------------------------------------------------------------------
# 2. ag2-client DMZ Egress Guard Contract
# ---------------------------------------------------------------------------


def test_ag2_client_dmz_guard_allows_genomics_and_blocks_ip():
    ag2_mod = _load_file_module(
        "ag2_client_dmz_test",
        REPO_ROOT / "services" / "ag2-client" / "server.py",
    )
    with TestClient(ag2_mod.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["dmz_egress_guard"] == "strict_no_smiles_pdb"

        ok_var = client.post(
            "/internal/v1/alphagenome/predict-variant",
            json={
                "gene_symbol": "KRAS",
                "chrom": "chr12",
                "pos": 25245350,
                "ref": "C",
                "alt": "A",
            },
        )
        assert ok_var.status_code == 200
        assert ok_var.json()["gene_symbol"] == "KRAS"
        assert ok_var.json()["external_network_called"] is False

        ok_dossier = client.post(
            "/internal/v1/alphagenome/target-dossier",
            json={"gene_symbol": "KRAS"},
        )
        assert ok_dossier.status_code == 200
        assert ok_dossier.json()["ensembl_id"] == "ENSG00000133703"

        leak_smiles = client.post(
            "/internal/v1/alphagenome/predict-variant",
            json={"gene_symbol": "KRAS", "smiles": "C=CC(=O)N1CCNCC1"},
        )
        assert leak_smiles.status_code == 403
        assert leak_smiles.json()["detail"]["error"] == "IP_LEAK_GUARD_BLOCKED"

        leak_pdb = client.post(
            "/internal/v1/alphagenome/target-dossier",
            json={
                "gene_symbol": "KRAS",
                "metadata": {"pdb_content": "ATOM 1 N MET A 1 ..."},
            },
        )
        assert leak_pdb.status_code == 403
        assert leak_pdb.json()["detail"]["error"] == "IP_LEAK_GUARD_BLOCKED"


# ---------------------------------------------------------------------------
# 3. ddi-graphrag Stateless Virtual Drug DDI Screening Contract
# ---------------------------------------------------------------------------


def test_ddi_graphrag_virtual_screen_stateless_and_alerts():
    ddi_root = str(REPO_ROOT / "services" / "ddi-graphrag")
    if ddi_root not in sys.path:
        sys.path.insert(0, ddi_root)

    from app.database.neo4j_store import kg_store  # type: ignore
    from app.main import app as ddi_app  # type: ignore

    drugs_before = len(kg_store.drugs)
    nodes_before = kg_store.graph.number_of_nodes()
    edges_before = kg_store.graph.number_of_edges()

    with TestClient(ddi_app) as client:
        resp = client.post(
            "/api/ddi/virtual-screen",
            json={
                "mol_id": "VIRTUAL-KRAS-01",
                "smiles": "C=CC(=O)N1CCNCC1",
                "enzyme_modulations": [
                    {"enzyme_id": "CYP3A4", "effect": "inhibitor", "probability": 0.90},
                    {"enzyme_id": "CYP2C9", "effect": "inhibitor", "probability": 0.86},
                    {"enzyme_id": "P-gp", "effect": "inhibitor", "probability": 0.85},
                ],
                "metabolized_by": [
                    {"enzyme_id": "CYP3A4", "role": "primary_substrate", "probability": 0.82},
                ],
                "target_chronic_drug_ids": [],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["stateless"] is True
        assert body["highest_severity"] in {"CONTRAINDICATED", "MAJOR"}
        assert body["ddi_weighted_risk_score"] > 0.0
        assert len(body["alerts"]) > 0
        assert len(body["safe_alternative_ids"]) > 0
        assert {"CYP3A4", "CYP2C9", "P-gp"}.issubset(set(body["evaluated_enzymes"]))

    assert len(kg_store.drugs) == drugs_before
    assert kg_store.graph.number_of_nodes() == nodes_before
    assert kg_store.graph.number_of_edges() == edges_before


# ---------------------------------------------------------------------------
# 4. gateway/auth_middleware.py HS256 JWT Lifecycle
# ---------------------------------------------------------------------------


def test_gateway_auth_middleware_jwt_issue_verify_revoke(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHAIN_AUTH_DEV_MODE", "false")
    monkeypatch.setenv("CHAIN_JWT_SECRET", "unit-test-hs256-secret-key")
    from gateway import auth_middleware

    with TestClient(auth_middleware.app) as client:
        unauth = client.get("/auth/verify")
        assert unauth.status_code == 401

        issued = client.post(
            "/auth/token",
            json={"user_id": "qa-lead", "role": "admin", "ttl_seconds": 600},
        )
        assert issued.status_code == 200
        token = issued.json()["access_token"]
        assert issued.json()["token_type"] == "bearer"

        verified = client.get("/auth/verify", headers={"Authorization": f"Bearer {token}"})
        assert verified.status_code == 200
        assert verified.json()["authenticated"] is True
        assert verified.json()["user_id"] == "qa-lead"
        assert verified.headers["X-Chain-User-Id"] == "qa-lead"
        assert verified.headers["X-Chain-Role"] == "admin"

        revoked = client.post("/auth/revoke", headers={"Authorization": f"Bearer {token}"})
        assert revoked.status_code == 200
        assert revoked.json()["revoked"] is True

        after_revoke = client.get("/auth/verify", headers={"Authorization": f"Bearer {token}"})
        assert after_revoke.status_code == 401


# ---------------------------------------------------------------------------
# 5. Four MCP Servers (MCP 2.0 MCPServer Instances & Core Tool Calls)
# ---------------------------------------------------------------------------


def test_four_mcp_servers_instances_and_core_tools(monkeypatch: pytest.MonkeyPatch):
    from mcp.ag2_mcp import server as ag2_mcp_srv
    from mcp.chain_mcp import server as chain_mcp_srv
    from mcp.ddi_mcp import server as ddi_mcp_srv
    from mcp.docking_mcp import server as docking_mcp_srv

    for srv in (ag2_mcp_srv.mcp, docking_mcp_srv.mcp, ddi_mcp_srv.mcp, chain_mcp_srv.mcp):
        assert isinstance(srv, MCPServer)

    async def _list_tool_names(srv: MCPServer) -> set[str]:
        tools = await srv.list_tools()
        return {t.name for t in tools}

    assert "predict_variant_regulatory_tool" in asyncio.run(_list_tool_names(ag2_mcp_srv.mcp))
    assert "detect_binding_pockets_tool" in asyncio.run(_list_tool_names(docking_mcp_srv.mcp))
    assert "check_virtual_drug_ddi_tool" in asyncio.run(_list_tool_names(ddi_mcp_srv.mcp))
    assert "start_gene_to_lead_run_tool" in asyncio.run(_list_tool_names(chain_mcp_srv.mcp))

    # docking_mcp local module execution + offline safety policy check
    pockets_json = json.loads(docking_mcp_srv.detect_binding_pockets_tool(pdb_id="6OIM", top_k=3))
    assert pockets_json["count"] >= 1
    with pytest.raises(ValueError):
        docking_mcp_srv.rescore_boltz2_tool(
            candidates=[{"mol_id": "M1", "smiles": "CCO"}],
            use_msa_server=True,
        )

    # Mock httpx.Client to test ag2_mcp, ddi_mcp, chain_mcp HTTP wrapper tools deterministically
    class _FakeResp:
        def __init__(self, data: dict[str, Any]):
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._data

    class _FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, path: str, json: dict[str, Any] | None = None):
            return _FakeResp({"ok": True, "endpoint": path, "echo": json or {}})

        def get(self, path: str):
            return _FakeResp({"ok": True, "endpoint": path})

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)

    ag2_out = json.loads(ag2_mcp_srv.predict_variant_regulatory_tool(gene_symbol="KRAS"))
    assert ag2_out["ok"] is True
    assert ag2_out["endpoint"] == "/api/v1/predict/variant"

    ddi_out = json.loads(
        ddi_mcp_srv.check_virtual_drug_ddi_tool(
            mol_id="M1",
            smiles="CCO",
            enzyme_modulations=[{"enzyme_id": "CYP3A4", "effect": "inhibitor", "probability": 0.88}],
        )
    )
    assert ddi_out["ok"] is True
    assert ddi_out["endpoint"] == "/api/ddi/virtual-screen"

    chain_out = json.loads(chain_mcp_srv.start_gene_to_lead_run_tool(gene_symbol="KRAS"))
    assert chain_out["ok"] is True
    assert chain_out["endpoint"] == "/api/chain/runs"


# ---------------------------------------------------------------------------
# 6. Docker Compose Firewall & Offline Env Static Validation
# ---------------------------------------------------------------------------


def test_docker_compose_firewall_offline_and_routing_alignment():
    deploy_dir = REPO_ROOT / "deploy"
    base_compose = yaml.safe_load((deploy_dir / "docker-compose.yml").read_text(encoding="utf-8"))
    mock_compose = yaml.safe_load((deploy_dir / "compose.phase1-mock.yml").read_text(encoding="utf-8"))
    routes = yaml.safe_load((REPO_ROOT / "gateway" / "dynamic_routes.yml").read_text(encoding="utf-8"))

    networks = base_compose["networks"]
    assert networks["internal_net"]["internal"] is True
    assert networks["external_net"]["internal"] is False

    allowed_external = {"ag2-client", "refdata-sync"}
    for svc_name, svc_cfg in base_compose["services"].items():
        svc_nets = set(svc_cfg.get("networks") or [])
        if svc_name in allowed_external:
            assert "external_net" in svc_nets
        else:
            assert "external_net" not in svc_nets, f"{svc_name} must not attach to external_net"
            assert "internal_net" in svc_nets, f"{svc_name} must attach to internal_net"
            env = svc_cfg.get("environment") or {}
            assert str(env.get("HF_HUB_OFFLINE")) == "1", f"{svc_name} missing HF_HUB_OFFLINE=1"

    for svc_name, svc_cfg in mock_compose["services"].items():
        if svc_name == "orchestrator-api":
            continue
        svc_nets = set(svc_cfg.get("networks") or [])
        assert "external_net" not in svc_nets, f"mock {svc_name} must not attach to external_net"
        assert "internal_net" in svc_nets
        env = svc_cfg.get("environment") or {}
        assert str(env.get("HF_HUB_OFFLINE")) == "1", f"mock {svc_name} missing HF_HUB_OFFLINE=1"

    # Gateway dynamic_routes auth-middleware target must exist in docker-compose services
    forward_addr = routes["http"]["middlewares"]["chain-forward-auth"]["forwardAuth"]["address"]
    assert "auth-middleware" in forward_addr
    assert "auth-middleware" in base_compose["services"], (
        "gateway/dynamic_routes.yml routes to 'auth-middleware', which must match service name in deploy/docker-compose.yml"
    )
    assert (deploy_dir / ".env.example").exists(), "deploy/.env.example must exist"
