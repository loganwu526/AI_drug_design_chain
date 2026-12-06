import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database.neo4j_store import kg_store
from app.graphrag.entity_linker import TaiwanNHIEntityLinker
from app.graphrag.retriever import GraphRAGRetriever
from app.main import app


@pytest.fixture()
def restore_kg_after_etl():
    yield
    kg_store.load_curated_dataset(settings.curated_dataset_path)


def test_knowledge_graph_initialization():
    stats = kg_store.get_stats()
    assert len(kg_store.drugs) >= 125
    assert len(kg_store.enzymes) >= 10
    assert len(kg_store.interactions) >= 270
    assert stats["node_counts"]["Drug"] >= 125
    assert stats["node_counts"]["Enzyme"] >= 10
    assert stats["node_counts"]["ATCClass"] >= 20
    assert stats["rel_counts"]["INTERACTS_WITH"] >= 270
    assert "UGT1A1" in kg_store.enzymes
    assert "OCT2" in kg_store.enzymes
    for did in [
        "sacubitril_valsartan",
        "sildenafil",
        "isosorbide_mononitrate",
        "benzbromarone",
        "itraconazole",
        "molnupiravir",
        "fluoxetine",
        "domperidone",
        "pitavastatin",
        "gabapentin",
        "methotrexate",
        "vildagliptin",
    ]:
        assert did in kg_store.drugs
    assert any(m["enzyme"] == "UGT1A1" for m in kg_store.drugs["pitavastatin"]["metabolized_by"])
    assert any(m["enzyme"] == "OCT2" for m in kg_store.drugs["gabapentin"]["metabolized_by"])


def test_v3_taiwan_nhi_brands_pathways_and_alternatives():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        # 1. Verify Taiwan NHI brand entity linking for new v3 drugs
        brand_res = client.post(
            "/api/ddi/check",
            json={"drugs": ["健安心", "威而鋼", "寬胸", "痛風利仙", "適撲諾", "莫納皮拉韋", "百憂解"]},
        )
        assert brand_res.status_code == 200
        resolved_ids = {d["id"] for d in brand_res.json()["resolved_drugs"]}
        assert {
            "sacubitril_valsartan",
            "sildenafil",
            "isosorbide_mononitrate",
            "benzbromarone",
            "itraconazole",
            "molnupiravir",
            "fluoxetine",
        }.issubset(resolved_ids)
        # 威而鋼 + 寬胸 must trigger CONTRAINDICATED nitrate + PDE5i warning
        assert brand_res.json()["highest_severity"] == "CONTRAINDICATED"

        # 2. Paxlovid + Ivabradine -> CONTRAINDICATED + CYP3A4 pathway + Molnupiravir alternative
        covid_res = client.post("/api/ddi/check", json={"drugs": ["倍拉維", "康立來"]})
        assert covid_res.status_code == 200
        c_json = covid_res.json()
        assert c_json["highest_severity"] == "CONTRAINDICATED"
        assert any(p["enzyme_id"] == "CYP3A4" for p in c_json["retrieval"]["mechanistic_pathways"])
        assert any(a["alternative_id"] == "molnupiravir" for a in c_json["retrieval"]["safe_alternatives"])

        # 3. Domperidone + Clarithromycin -> CONTRAINDICATED + Mosapride alternative
        gi_res = client.post("/api/ddi/check", json={"drugs": ["domperidone", "clarithromycin"]})
        assert gi_res.status_code == 200
        g_json = gi_res.json()
        assert g_json["highest_severity"] == "CONTRAINDICATED"
        assert any(a["alternative_id"] == "mosapride" for a in g_json["retrieval"]["safe_alternatives"])

        # 4. Fluoxetine + Nebivolol -> MAJOR + CYP2D6 mechanistic pathway
        cns_cv_res = client.post("/api/ddi/check", json={"drugs": ["百憂解", "耐比洛"]})
        assert cns_cv_res.status_code == 200
        m_json = cns_cv_res.json()
        assert m_json["highest_severity"] == "MAJOR"
        assert any(p["enzyme_id"] == "CYP2D6" for p in m_json["retrieval"]["mechanistic_pathways"])


def test_entity_linker_taiwan_brands_and_nhi_codes():
    linker = TaiwanNHIEntityLinker(kg_store)

    query = "病人目前有吃保栓通、百抑潰、立普妥、開羅理黴素、可邁丁、克他服寧、倍拉維、拜瑞妥、諾和隆、思樂康與撲菌特"
    linked = linker.link_query(query)
    expected = {
        "clopidogrel",
        "omeprazole",
        "atorvastatin",
        "clarithromycin",
        "warfarin",
        "diclofenac",
        "paxlovid",
        "rivaroxaban",
        "repaglinide",
        "quetiapine",
        "baktar",
    }
    assert expected.issubset(set(linked.drug_ids))

    # Test Chinese generic name, English name, and verified Taiwan 10-char NHI codes
    resolved, unresolved = linker.resolve_drug_list(
        ["華法林", "Atorvastatin", "AC44801100", "BC24025100", "BC27735100", "UnknownXYZ"]
    )
    assert resolved == ["warfarin", "atorvastatin", "ibuprofen", "aspirin", "rivaroxaban"]
    assert unresolved == ["UnknownXYZ"]


def test_graphrag_retriever_multihop_pathways_and_alternatives():
    linker = TaiwanNHIEntityLinker(kg_store)
    retriever = GraphRAGRetriever(kg_store)

    # 1. Clopidogrel + Omeprazole (CYP2C19 pathway + Famotidine/Pantoprazole safe alternatives)
    linked_ppi = linker.link_query("吃保栓通可以配胃藥百抑潰嗎？")
    res_ppi = retriever.retrieve(linked_ppi, single_drug_expand=False)
    assert any(
        {d.source_id, d.target_id} == {"clopidogrel", "omeprazole"} and d.severity == "MAJOR"
        for d in res_ppi.direct_interactions
    )
    assert any(
        p.modulator_id == "omeprazole" and p.enzyme_id == "CYP2C19" and p.substrate_id == "clopidogrel"
        for p in res_ppi.mechanistic_pathways
    )
    alt_ids = {alt.alternative_id for alt in res_ppi.safe_alternatives}
    assert {"famotidine", "pantoprazole"}.issubset(alt_ids)
    assert len(res_ppi.cypher_queries) >= 2
    assert any("INTERACTS_WITH" in q.cypher for q in res_ppi.cypher_queries)

    # 2. Clarithromycin + Simvastatin + Colchicine (CYP3A4 / P-gp CONTRAINDICATED + Rosuvastatin alt)
    linked_abx = linker.link_query("開羅理黴素可以跟素果和秋水仙素一起吃嗎？")
    res_abx = retriever.retrieve(linked_abx, single_drug_expand=False)
    assert any(d.severity == "CONTRAINDICATED" for d in res_abx.direct_interactions)
    enzymes_hit = {p.enzyme_id for p in res_abx.mechanistic_pathways}
    assert {"CYP3A4", "P-gp"}.issubset(enzymes_hit)
    assert any(alt.alternative_id == "rosuvastatin" for alt in res_abx.safe_alternatives)

    # 3. CYP2C8 Pathway: Clopidogrel + Repaglinide (保栓通 + 諾和隆)
    linked_cyp2c8 = linker.link_query("吃保栓通和諾和隆安全嗎？")
    res_cyp2c8 = retriever.retrieve(linked_cyp2c8, single_drug_expand=False)
    assert any(
        p.modulator_id == "clopidogrel" and p.enzyme_id == "CYP2C8" and p.substrate_id == "repaglinide"
        for p in res_cyp2c8.mechanistic_pathways
    )

    # 4. Therapeutic duplication (Simvastatin + Atorvastatin)
    linked_dup = linker.link_query("立普妥與素果一起吃")
    res_dup = retriever.retrieve(linked_dup, single_drug_expand=False)
    assert len(res_dup.therapeutic_duplications) >= 1
    assert any("C10AA" in dup.atc_prefix for dup in res_dup.therapeutic_duplications)


def test_fastapi_endpoints(restore_kg_after_etl):
    with TestClient(app) as client:
        # /api/health
        h = client.get("/api/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["graph_stats"]["node_counts"]["Drug"] >= 125

        # /api/drugs
        d_res = client.get("/api/drugs", params={"q": "保栓通"})
        assert d_res.status_code == 200
        drugs_list = d_res.json()
        assert len(drugs_list) == 1
        assert drugs_list[0]["id"] == "clopidogrel"

        # /api/graph
        g_res = client.get("/api/graph", params={"include_types": "Drug,Enzyme", "severity": "CONTRAINDICATED"})
        assert g_res.status_code == 200
        g_json = g_res.json()
        assert len(g_json["nodes"]) >= 125
        assert any(e["severity"] == "CONTRAINDICATED" for e in g_json["edges"])

        # /api/drugs/{drug_id}/subgraph
        sub_res = client.get("/api/drugs/warfarin/subgraph", params={"hops": 1})
        assert sub_res.status_code == 200
        assert any(n["id"] == "warfarin" for n in sub_res.json()["nodes"])

        # /api/ddi/check
        chk_res = client.post(
            "/api/ddi/check",
            json={"drugs": ["倍拉維", "素果", "脈優"]},
        )
        assert chk_res.status_code == 200
        chk_json = chk_res.json()
        assert chk_json["highest_severity"] == "CONTRAINDICATED"
        assert len(chk_json["resolved_drugs"]) == 3
        assert len(chk_json["retrieval"]["direct_interactions"]) >= 2

        # /api/chat
        chat_res = client.post(
            "/api/chat",
            json={
                "message": "長期吃可邁丁 (Warfarin)，最近頭痛可以吃什麼止痛藥？普拿疼還是克他服寧？",
                "history": [],
            },
        )
        assert chat_res.status_code == 200
        chat_json = chat_res.json()
        assert len(chat_json["reply"]) > 50
        assert len(chat_json["retrieval"]["cypher_queries"]) >= 1
        assert any(alt["alternative_id"] == "acetaminophen" for alt in chat_json["retrieval"]["safe_alternatives"])

        # /api/etl/import-csv (sample Taiwan NHI Open Data CSV)
        etl_res = client.post("/api/etl/import-csv", params={"use_sample": "true"})
        assert etl_res.status_code == 200
        etl_json = etl_res.json()
        assert etl_json["drugs_added"] >= 1
        assert etl_json["drugs_added"] + etl_json["drugs_updated"] >= 5
        assert "meloxicam" in etl_json["imported_drug_ids"]

        # /api/graph/reload
        rel_res = client.post("/api/graph/reload")
        assert rel_res.status_code == 200
        assert rel_res.json()["reloaded"] is True
        assert rel_res.json()["graph_stats"]["node_counts"]["Drug"] >= 125
