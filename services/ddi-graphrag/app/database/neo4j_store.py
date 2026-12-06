from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import networkx as nx

from app.config import settings
from app.models import (
    CypherQueryRecord,
    DrugSummary,
    GraphEdge,
    GraphNode,
    InteractionDetail,
    MechanisticPathway,
    Neo4jStatus,
    SafeAlternative,
    SharedAdverseEventRisk,
    SubgraphResponse,
    TherapeuticDuplication,
)

try:
    from neo4j import GraphDatabase
    NEO4J_DRIVER_AVAILABLE = True
except ImportError:
    GraphDatabase = None
    NEO4J_DRIVER_AVAILABLE = False

logger = logging.getLogger(__name__)

SEVERITY_RANK = {
    "CONTRAINDICATED": 1,
    "MAJOR": 2,
    "MODERATE": 3,
    "MINOR": 4,
    "NONE": 5,
}

SEVERITY_ZH_MAP = {
    "CONTRAINDICATED": "禁忌併用",
    "MAJOR": "嚴重交互作用",
    "MODERATE": "中度交互作用",
    "MINOR": "輕度交互作用",
    "NONE": "無明顯交互作用",
}

# Therapeutic equivalence mapping for Graph-verified safe alternative discovery
THERAPEUTIC_EQUIV_GROUPS: dict[str, tuple[str, list[str]]] = {
    "A02B": ("制酸與胃潰瘍預防藥物", ["胃痛", "胃潰瘍", "十二指腸潰瘍", "胃食道逆流", "胃藥", "制酸劑", "消化性潰瘍"]),
    "A03F": ("促腸胃蠕動與止吐劑 (Prokinetics)", ["胃脹", "消化不良", "噁心嘔吐", "止吐", "促蠕動"]),
    "C10AA": ("HMG-CoA 還原酶抑制劑 (Statin 降血脂藥)", ["高血脂", "高膽固醇", "降膽固醇", "血脂藥"]),
    "C10AB": ("纖維酸衍生物降三酸甘油酯藥 (Fibrates)", ["高三酸甘油酯", "高血脂"]),
    "ANALGESIC": ("解熱鎮痛與消炎止痛藥", ["頭痛", "止痛", "疼痛", "關節痛", "關節炎", "發燒", "肌肉痠痛", "止痛藥"]),
    "B01A_OAC": ("口服抗凝血劑 (Warfarin / DOAC)", ["心房顫動", "抗凝血", "靜脈栓塞"]),
    "B01AC": ("抗血小板凝集劑", ["冠心症", "支架", "抗血小板", "中風預防"]),
    "C07": ("Beta 受體阻斷劑", ["高血壓", "心絞痛", "心律不整", "心臟衰竭"]),
    "C09": ("RAAS 降血壓藥 (ACEi / ARB)", ["高血壓", "心臟衰竭", "蛋白尿", "降血壓"]),
    "C08": ("鈣離子通道阻斷劑 (CCB)", ["高血壓", "心絞痛", "降血壓"]),
    "A10B": ("口服降血糖藥", ["糖尿病", "血糖", "降血糖"]),
    "J01": ("抗細菌感染用藥", ["感染", "發炎", "細菌感染", "肺炎", "泌尿道感染"]),
    "J02A": ("全身性抗黴菌藥物", ["灰指甲", "抗黴菌", "念珠菌感染"]),
    "J05_COVID": ("COVID-19 口服抗病毒治療藥物", ["新冠", "COVID-19", "抗病毒"]),
    "N06A": ("抗憂鬱與焦慮調節藥 (SSRI / SNRI / SARI)", ["憂鬱症", "焦慮症", "恐慌症"]),
    "N05_SEDATIVE": ("鎮靜安眠與抗焦慮藥", ["失眠", "焦慮症", "睡不著"]),
    "M04A": ("降尿酸與痛風治療藥物", ["痛風", "高尿酸", "高尿酸血症"]),
    "G04CA": ("攝護腺肥大排尿障礙用藥 (Alpha-1 阻斷劑)", ["良性攝護腺肥大", "排尿困難"]),
    "R06A": ("抗組織胺過敏用藥", ["過敏性鼻炎", "慢性蕁麻疹", "過敏"]),
}


def _resolve_therapeutic_group(atc_code: str, category_zh: str) -> str | None:
    code = (atc_code or "").upper()
    if code.startswith("A02B"):
        return "A02B"
    if code.startswith("A03F"):
        return "A03F"
    if code.startswith("C10AA"):
        return "C10AA"
    if code.startswith("C10AB"):
        return "C10AB"
    if code.startswith(("M01A", "N02B", "N02A")):
        return "ANALGESIC"
    if code.startswith(("B01AA", "B01AE", "B01AF")):
        return "B01A_OAC"
    if code.startswith("B01AC"):
        return "B01AC"
    if code.startswith("C07"):
        return "C07"
    if code.startswith("C09"):
        return "C09"
    if code.startswith("C08"):
        return "C08"
    if code.startswith("A10B"):
        return "A10B"
    if code.startswith("J01"):
        return "J01"
    if code.startswith("J02A"):
        return "J02A"
    if code.startswith(("J05AB18", "J05AE30")):
        return "J05_COVID"
    if code.startswith("N06A"):
        return "N06A"
    if code.startswith(("N05BA", "N05CF", "N03AE")):
        return "N05_SEDATIVE"
    if code.startswith("M04A"):
        return "M04A"
    if code.startswith("G04CA"):
        return "G04CA"
    if code.startswith("R06A"):
        return "R06A"
    if "止痛" in category_zh or "NSAID" in category_zh:
        return "ANALGESIC"
    if "制酸" in category_zh or "胃" in category_zh:
        return "A02B"
    return None


class KnowledgeGraphStore:
    """
    Dual-engine Knowledge Graph Store:
    1. Synchronized in-memory NetworkX property graph mirror (always available immediately).
    2. Live Neo4j 5 Bolt driver integration with schema initialization, batch UNWIND sync,
       and live Cypher read execution whenever Neo4j is connected.
    """

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.drugs: dict[str, dict[str, Any]] = {}
        self.enzymes: dict[str, dict[str, Any]] = {}
        self.interactions: dict[tuple[str, str], dict[str, Any]] = {}

        self.neo4j_uri: str = settings.neo4j_uri
        self.neo4j_user: str = settings.neo4j_user
        self.neo4j_password: str = settings.neo4j_password
        self.neo4j_database: str = settings.neo4j_database
        self._driver: Any = None
        self.neo4j_connected: bool = False
        self.neo4j_error: str | None = None

        self.load_curated_dataset(settings.curated_dataset_path)

    def load_curated_dataset(self, json_path: Path) -> None:
        if not json_path.exists():
            raise FileNotFoundError(f"Curated dataset not found at {json_path}")

        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.graph.clear()
        self.drugs.clear()
        self.enzymes.clear()
        self.interactions.clear()

        for enz in payload.get("enzymes", []):
            self._add_enzyme_node(enz)

        for drug in payload.get("drugs", []):
            self.upsert_drug_record(drug)

        for ddi in payload.get("interactions", []):
            self.upsert_interaction_record(ddi)

        logger.info(
            "Loaded Knowledge Graph mirror: %d nodes, %d edges (%d drugs, %d interactions).",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
            len(self.drugs),
            len(self.interactions),
        )

    def _add_enzyme_node(self, enz: dict[str, Any]) -> str:
        eid = enz["id"]
        self.enzymes[eid] = enz
        node_key = f"enzyme:{eid}"
        self.graph.add_node(
            node_key,
            node_type="Enzyme",
            label=enz.get("name", eid),
            properties={
                "id": eid,
                "name": enz.get("name", eid),
                "name_zh": enz.get("name_zh", eid),
                "type": enz.get("type", "Metabolic Enzyme"),
                "description_zh": enz.get("description_zh", ""),
            },
        )
        return node_key

    def upsert_drug_record(self, drug: dict[str, Any]) -> bool:
        """Insert or update a Drug node and its Enzyme/Condition/ATC relationships in the mirror."""
        did = drug["id"].strip().lower()
        is_new = did not in self.drugs

        normalized = {
            "id": did,
            "name_zh": drug.get("name_zh", did),
            "name_en": drug.get("name_en", did),
            "brand_names_tw": list(dict.fromkeys(drug.get("brand_names_tw", []))),
            "nhi_codes": list(dict.fromkeys(drug.get("nhi_codes", []))),
            "atc_code": drug.get("atc_code", ""),
            "atc_class_zh": drug.get("atc_class_zh", ""),
            "category_zh": drug.get("category_zh", "一般用藥"),
            "indications_zh": list(dict.fromkeys(drug.get("indications_zh", []))),
            "nhi_note": drug.get("nhi_note", ""),
            "dosage_note_zh": drug.get("dosage_note_zh", ""),
            "metabolized_by": drug.get("metabolized_by", []),
            "modulates": drug.get("modulates", []),
        }
        normalized["therapeutic_group"] = _resolve_therapeutic_group(
            normalized["atc_code"], normalized["category_zh"]
        )
        self.drugs[did] = normalized

        self.graph.add_node(
            did,
            node_type="Drug",
            label=f"{normalized['name_zh']}\n({normalized['name_en']})",
            properties={
                "id": did,
                "name_zh": normalized["name_zh"],
                "name_en": normalized["name_en"],
                "brand_names_tw": normalized["brand_names_tw"],
                "brand_names_text": " ".join(normalized["brand_names_tw"]),
                "nhi_codes": normalized["nhi_codes"],
                "nhi_codes_text": " ".join(normalized["nhi_codes"]),
                "atc_code": normalized["atc_code"],
                "atc_class_zh": normalized["atc_class_zh"],
                "category_zh": normalized["category_zh"],
                "indications_zh": normalized["indications_zh"],
                "nhi_note": normalized["nhi_note"],
                "dosage_note_zh": normalized["dosage_note_zh"],
                "therapeutic_group": normalized["therapeutic_group"] or "",
            },
        )

        # Link ATC class node
        atc_code = normalized["atc_code"]
        if atc_code:
            atc_prefix = atc_code[:5] if len(atc_code) >= 5 else atc_code
            atc_node_key = f"atc:{atc_prefix}"
            self.graph.add_node(
                atc_node_key,
                node_type="ATCClass",
                label=f"{atc_prefix}\n{normalized['atc_class_zh'] or atc_prefix}",
                properties={
                    "code": atc_prefix,
                    "name_zh": normalized["atc_class_zh"] or atc_prefix,
                },
            )
            self._add_unique_edge(did, atc_node_key, "BELONGS_TO_CLASS", {"atc_code": atc_code})

        # Link Condition nodes (:TREATS)
        for cond in normalized["indications_zh"]:
            cond_clean = cond.strip()
            if not cond_clean:
                continue
            cond_key = f"cond:{cond_clean}"
            self.graph.add_node(
                cond_key,
                node_type="Condition",
                label=cond_clean,
                properties={"id": cond_clean, "name_zh": cond_clean},
            )
            self._add_unique_edge(did, cond_key, "TREATS", {})

        # Link Enzyme substrate relationships (:METABOLIZED_BY)
        for sub in normalized["metabolized_by"]:
            enz_id = sub["enzyme"]
            if enz_id not in self.enzymes:
                self._add_enzyme_node({"id": enz_id, "name": enz_id, "name_zh": enz_id})
            enz_key = f"enzyme:{enz_id}"
            self._add_unique_edge(
                did,
                enz_key,
                "METABOLIZED_BY",
                {"role": sub.get("role", "substrate")},
            )

        # Link Enzyme modulation relationships (:MODULATES)
        for mod in normalized["modulates"]:
            enz_id = mod["enzyme"]
            if enz_id not in self.enzymes:
                self._add_enzyme_node({"id": enz_id, "name": enz_id, "name_zh": enz_id})
            enz_key = f"enzyme:{enz_id}"
            self._add_unique_edge(
                did,
                enz_key,
                "MODULATES",
                {
                    "effect": mod.get("effect", "inhibitor"),
                    "strength": mod.get("strength", "moderate"),
                },
            )

        return is_new

    def upsert_interaction_record(self, ddi: dict[str, Any]) -> bool:
        """Insert or update an undirected-semantic :INTERACTS_WITH edge between two drugs."""
        src = ddi["source"].strip().lower()
        tgt = ddi["target"].strip().lower()
        if src not in self.drugs or tgt not in self.drugs or src == tgt:
            return False

        a, b = sorted((src, tgt))
        is_new = (a, b) not in self.interactions

        severity = ddi.get("severity", "MODERATE").upper()
        if severity not in SEVERITY_RANK:
            severity = "MODERATE"
        severity_zh = ddi.get("severity_zh") or SEVERITY_ZH_MAP.get(severity, "中度交互作用")
        adverse_events = list(dict.fromkeys(ddi.get("adverse_events", [])))

        record = {
            "source": a,
            "target": b,
            "severity": severity,
            "severity_zh": severity_zh,
            "mechanism_zh": ddi.get("mechanism_zh", ""),
            "clinical_effect_zh": ddi.get("clinical_effect_zh", ""),
            "management_zh": ddi.get("management_zh", ""),
            "adverse_events": adverse_events,
            "evidence_level": ddi.get("evidence_level", "Established"),
        }
        self.interactions[(a, b)] = record

        # Store bidirectional edges or canonical edge in MultiDiGraph; use canonical (a -> b)
        # and handle both directions when reading. Let's update if already exists.
        self._upsert_ddi_edge(a, b, record)

        # Link AdverseEvent nodes (:CAUSES_RISK)
        for ae in adverse_events:
            ae_clean = ae.strip()
            if not ae_clean:
                continue
            ae_key = f"ae:{ae_clean}"
            self.graph.add_node(
                ae_key,
                node_type="AdverseEvent",
                label=ae_clean,
                properties={"id": ae_clean, "name_zh": ae_clean},
            )
            self._add_unique_edge(a, ae_key, "CAUSES_RISK", {"severity": severity})
            self._add_unique_edge(b, ae_key, "CAUSES_RISK", {"severity": severity})

        return is_new

    def _add_unique_edge(self, u: str, v: str, rel_type: str, props: dict[str, Any]) -> None:
        if self.graph.has_edge(u, v):
            for key, data in self.graph[u][v].items():
                if data.get("rel_type") == rel_type:
                    data["properties"].update(props)
                    return
        self.graph.add_edge(u, v, rel_type=rel_type, properties=dict(props))

    def _upsert_ddi_edge(self, u: str, v: str, record: dict[str, Any]) -> None:
        if self.graph.has_edge(u, v):
            for key, data in self.graph[u][v].items():
                if data.get("rel_type") == "INTERACTS_WITH":
                    data["properties"] = dict(record)
                    return
        self.graph.add_edge(u, v, rel_type="INTERACTS_WITH", properties=dict(record))

    # ------------------------------------------------------------------
    # Neo4j Bolt Connection & Synchronization
    # ------------------------------------------------------------------
    def connect_neo4j(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
        auto_sync: bool = True,
    ) -> Neo4jStatus:
        if uri:
            self.neo4j_uri = uri
        if user:
            self.neo4j_user = user
        if password is not None:
            self.neo4j_password = password
        if database:
            self.neo4j_database = database

        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None

        if not NEO4J_DRIVER_AVAILABLE:
            self.neo4j_connected = False
            self.neo4j_error = "neo4j Python driver is not installed."
            return self.get_neo4j_status()

        try:
            self._driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=3.0,
            )
            self._driver.verify_connectivity()
            self.neo4j_connected = True
            self.neo4j_error = None
            if auto_sync:
                self.sync_to_neo4j()
        except Exception as exc:
            self.neo4j_connected = False
            self.neo4j_error = str(exc)
            if self._driver is not None:
                try:
                    self._driver.close()
                except Exception:
                    pass
                self._driver = None
        return self.get_neo4j_status()

    def get_neo4j_status(self) -> Neo4jStatus:
        node_count = None
        rel_count = None
        if self.neo4j_connected and self._driver is not None:
            try:
                with self._driver.session(database=self.neo4j_database) as session:
                    res = session.run(
                        "MATCH (n) WITH count(n) AS nc OPTIONAL MATCH ()-[r]->() RETURN nc, count(r) AS rc"
                    ).single()
                    if res:
                        node_count = res["nc"]
                        rel_count = res["rc"]
            except Exception as exc:
                self.neo4j_connected = False
                self.neo4j_error = str(exc)

        return Neo4jStatus(
            connected=self.neo4j_connected,
            uri=self.neo4j_uri,
            database=self.neo4j_database,
            driver_installed=NEO4J_DRIVER_AVAILABLE,
            node_count_neo4j=node_count,
            rel_count_neo4j=rel_count,
            error=self.neo4j_error,
        )

    def sync_to_neo4j(self) -> dict[str, Any]:
        """Apply schema constraints/indexes and batch-upsert the entire KG into Neo4j."""
        if not self.neo4j_connected or self._driver is None:
            raise RuntimeError("Neo4j is not connected.")

        schema_statements = [
            "CREATE CONSTRAINT drug_id_unique IF NOT EXISTS FOR (d:Drug) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT enzyme_id_unique IF NOT EXISTS FOR (e:Enzyme) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT condition_id_unique IF NOT EXISTS FOR (c:Condition) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT adverse_event_id_unique IF NOT EXISTS FOR (a:AdverseEvent) REQUIRE a.id IS UNIQUE",
            "CREATE CONSTRAINT atc_class_code_unique IF NOT EXISTS FOR (atc:ATCClass) REQUIRE atc.code IS UNIQUE",
            "CREATE INDEX drug_atc_idx IF NOT EXISTS FOR (d:Drug) ON (d.atc_code)",
            "CREATE FULLTEXT INDEX drug_search_ft IF NOT EXISTS FOR (d:Drug) ON EACH [d.name_zh, d.name_en, d.brand_names_text, d.nhi_codes_text]",
        ]

        drugs_payload = [
            {
                "id": d["id"],
                "name_zh": d["name_zh"],
                "name_en": d["name_en"],
                "brand_names_tw": d["brand_names_tw"],
                "brand_names_text": " ".join(d["brand_names_tw"]),
                "nhi_codes": d["nhi_codes"],
                "nhi_codes_text": " ".join(d["nhi_codes"]),
                "atc_code": d["atc_code"],
                "atc_class_zh": d["atc_class_zh"],
                "category_zh": d["category_zh"],
                "indications_zh": d["indications_zh"],
                "nhi_note": d["nhi_note"],
                "dosage_note_zh": d["dosage_note_zh"],
                "therapeutic_group": d.get("therapeutic_group") or "",
            }
            for d in self.drugs.values()
        ]

        enzymes_payload = [
            {
                "id": e["id"],
                "name": e.get("name", e["id"]),
                "name_zh": e.get("name_zh", e["id"]),
                "type": e.get("type", "Metabolic Enzyme"),
                "description_zh": e.get("description_zh", ""),
            }
            for e in self.enzymes.values()
        ]

        conditions_payload = [
            {"id": data["properties"]["id"], "name_zh": data["properties"]["name_zh"]}
            for _, data in self.graph.nodes(data=True)
            if data.get("node_type") == "Condition"
        ]

        aes_payload = [
            {"id": data["properties"]["id"], "name_zh": data["properties"]["name_zh"]}
            for _, data in self.graph.nodes(data=True)
            if data.get("node_type") == "AdverseEvent"
        ]

        atc_payload = [
            {"code": data["properties"]["code"], "name_zh": data["properties"]["name_zh"]}
            for _, data in self.graph.nodes(data=True)
            if data.get("node_type") == "ATCClass"
        ]

        ddi_payload = list(self.interactions.values())

        treats_payload = []
        met_payload = []
        mod_payload = []
        risk_payload = []
        atc_rel_payload = []

        for u, v, data in self.graph.edges(data=True):
            rt = data.get("rel_type")
            props = data.get("properties", {})
            if rt == "TREATS" and v.startswith("cond:"):
                treats_payload.append({"drug_id": u, "cond_id": v.removeprefix("cond:")})
            elif rt == "METABOLIZED_BY" and v.startswith("enzyme:"):
                met_payload.append({"drug_id": u, "enzyme_id": v.removeprefix("enzyme:"), "role": props.get("role", "substrate")})
            elif rt == "MODULATES" and v.startswith("enzyme:"):
                mod_payload.append({
                    "drug_id": u,
                    "enzyme_id": v.removeprefix("enzyme:"),
                    "effect": props.get("effect", "inhibitor"),
                    "strength": props.get("strength", "moderate"),
                })
            elif rt == "CAUSES_RISK" and v.startswith("ae:"):
                risk_payload.append({"drug_id": u, "ae_id": v.removeprefix("ae:"), "severity": props.get("severity", "MODERATE")})
            elif rt == "BELONGS_TO_CLASS" and v.startswith("atc:"):
                atc_rel_payload.append({"drug_id": u, "atc_code": v.removeprefix("atc:")})

        with self._driver.session(database=self.neo4j_database) as session:
            for stmt in schema_statements:
                session.run(stmt)

            session.run(
                """
                UNWIND $rows AS row
                MERGE (d:Drug {id: row.id})
                SET d += row
                """,
                rows=drugs_payload,
            )
            session.run(
                """
                UNWIND $rows AS row
                MERGE (e:Enzyme {id: row.id})
                SET e += row
                """,
                rows=enzymes_payload,
            )
            if conditions_payload:
                session.run(
                    "UNWIND $rows AS row MERGE (c:Condition {id: row.id}) SET c.name_zh = row.name_zh",
                    rows=conditions_payload,
                )
            if aes_payload:
                session.run(
                    "UNWIND $rows AS row MERGE (a:AdverseEvent {id: row.id}) SET a.name_zh = row.name_zh",
                    rows=aes_payload,
                )
            if atc_payload:
                session.run(
                    "UNWIND $rows AS row MERGE (atc:ATCClass {code: row.code}) SET atc.name_zh = row.name_zh",
                    rows=atc_payload,
                )
            if treats_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d:Drug {id: row.drug_id}), (c:Condition {id: row.cond_id})
                    MERGE (d)-[:TREATS]->(c)
                    """,
                    rows=treats_payload,
                )
            if met_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d:Drug {id: row.drug_id}), (e:Enzyme {id: row.enzyme_id})
                    MERGE (d)-[r:METABOLIZED_BY]->(e)
                    SET r.role = row.role
                    """,
                    rows=met_payload,
                )
            if mod_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d:Drug {id: row.drug_id}), (e:Enzyme {id: row.enzyme_id})
                    MERGE (d)-[r:MODULATES]->(e)
                    SET r.effect = row.effect, r.strength = row.strength
                    """,
                    rows=mod_payload,
                )
            if risk_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d:Drug {id: row.drug_id}), (a:AdverseEvent {id: row.ae_id})
                    MERGE (d)-[r:CAUSES_RISK]->(a)
                    SET r.severity = row.severity
                    """,
                    rows=risk_payload,
                )
            if atc_rel_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d:Drug {id: row.drug_id}), (atc:ATCClass {code: row.atc_code})
                    MERGE (d)-[:BELONGS_TO_CLASS]->(atc)
                    """,
                    rows=atc_rel_payload,
                )
            if ddi_payload:
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (d1:Drug {id: row.source}), (d2:Drug {id: row.target})
                    MERGE (d1)-[r:INTERACTS_WITH]->(d2)
                    SET r.severity = row.severity,
                        r.severity_zh = row.severity_zh,
                        r.mechanism_zh = row.mechanism_zh,
                        r.clinical_effect_zh = row.clinical_effect_zh,
                        r.management_zh = row.management_zh,
                        r.adverse_events = row.adverse_events,
                        r.evidence_level = row.evidence_level
                    """,
                    rows=ddi_payload,
                )

        status = self.get_neo4j_status()
        return {
            "synced": True,
            "node_count_neo4j": status.node_count_neo4j,
            "rel_count_neo4j": status.rel_count_neo4j,
        }

    def execute_cypher_read(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if not self.neo4j_connected or self._driver is None:
            return []
        try:
            with self._driver.session(database=self.neo4j_database) as session:
                result = session.run(cypher, **(params or {}))
                return [record.data() for record in result]
        except Exception as exc:
            logger.warning("Neo4j query failed, falling back to local graph mirror: %s", exc)
            self.neo4j_connected = False
            self.neo4j_error = str(exc)
            return []

    # ------------------------------------------------------------------
    # Graph Query & Export Helpers
    # ------------------------------------------------------------------
    def _to_drug_summary(self, d: dict[str, Any]) -> DrugSummary:
        return DrugSummary(
            id=d["id"],
            name_zh=d["name_zh"],
            name_en=d["name_en"],
            brand_names_tw=d.get("brand_names_tw", []),
            nhi_codes=d.get("nhi_codes", []),
            atc_code=d.get("atc_code", ""),
            atc_class_zh=d.get("atc_class_zh", ""),
            category_zh=d.get("category_zh", ""),
            indications_zh=d.get("indications_zh", []),
            nhi_note=d.get("nhi_note", ""),
            dosage_note_zh=d.get("dosage_note_zh", ""),
        )

    def get_drug(self, drug_id: str) -> DrugSummary | None:
        d = self.drugs.get(drug_id.lower())
        return self._to_drug_summary(d) if d else None

    def list_drugs(self, query: str | None = None, category: str | None = None) -> list[DrugSummary]:
        q = (query or "").strip().lower()
        cat = (category or "").strip().lower()
        results: list[DrugSummary] = []

        for d in self.drugs.values():
            if cat and cat not in d.get("category_zh", "").lower():
                continue
            if q:
                haystack = " ".join(
                    [
                        d["id"],
                        d["name_zh"],
                        d["name_en"],
                        " ".join(d.get("brand_names_tw", [])),
                        " ".join(d.get("nhi_codes", [])),
                        d.get("atc_code", ""),
                        d.get("category_zh", ""),
                        " ".join(d.get("indications_zh", [])),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            results.append(self._to_drug_summary(d))
        return results

    def get_stats(self) -> dict[str, Any]:
        node_counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            nt = data.get("node_type", "Unknown")
            node_counts[nt] = node_counts.get(nt, 0) + 1

        rel_counts: dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            rt = data.get("rel_type", "Unknown")
            rel_counts[rt] = rel_counts.get(rt, 0) + 1

        severity_counts: dict[str, int] = {}
        for ddi in self.interactions.values():
            sev = ddi["severity"]
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_counts": node_counts,
            "rel_counts": rel_counts,
            "ddi_severity_counts": severity_counts,
        }

    def get_full_graph(
        self,
        include_types: list[str] | None = None,
        severity_filter: str | None = None,
        search: str | None = None,
    ) -> SubgraphResponse:
        allowed_types = set(include_types) if include_types else {"Drug", "Enzyme", "AdverseEvent"}
        q = (search or "").strip().lower()

        selected_nodes: set[str] = set()
        for nid, data in self.graph.nodes(data=True):
            nt = data.get("node_type")
            if nt not in allowed_types:
                continue
            if q and nt == "Drug":
                d = self.drugs.get(nid, {})
                haystack = " ".join(
                    [nid, d.get("name_zh", ""), d.get("name_en", ""), " ".join(d.get("brand_names_tw", [])), " ".join(d.get("nhi_codes", []))]
                ).lower()
                if q not in haystack:
                    continue
            selected_nodes.add(nid)

        # If search narrowed Drug nodes, pull in their 1-hop neighbors of allowed_types
        if q:
            expanded = set(selected_nodes)
            for nid in list(selected_nodes):
                for nbr in list(self.graph.successors(nid)) + list(self.graph.predecessors(nid)):
                    nt = self.graph.nodes[nbr].get("node_type")
                    if nt in allowed_types:
                        expanded.add(nbr)
            selected_nodes = expanded

        return self._export_subgraph(selected_nodes, severity_filter=severity_filter)

    def get_drug_neighborhood(self, drug_id: str, hops: int = 1) -> SubgraphResponse:
        did = drug_id.lower()
        if did not in self.drugs:
            return SubgraphResponse()

        visited = {did}
        frontier = {did}
        for _ in range(max(1, min(hops, 2))):
            next_frontier: set[str] = set()
            for node in frontier:
                for nbr in list(self.graph.successors(node)) + list(self.graph.predecessors(node)):
                    if nbr not in visited:
                        visited.add(nbr)
                        # Only expand further from Drug or Enzyme nodes
                        if self.graph.nodes[nbr].get("node_type") in {"Drug", "Enzyme"}:
                            next_frontier.add(nbr)
            frontier = next_frontier

        return self._export_subgraph(visited)

    def _export_subgraph(
        self,
        node_ids: set[str],
        severity_filter: str | None = None,
    ) -> SubgraphResponse:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        active_node_ids: set[str] = set()

        sev_filter = severity_filter.upper() if severity_filter and severity_filter != "ALL" else None

        edge_idx = 0
        for u, v, data in self.graph.edges(data=True):
            if u not in node_ids or v not in node_ids:
                continue
            rt = data.get("rel_type", "RELATED")
            props = data.get("properties", {})

            if sev_filter:
                if rt == "INTERACTS_WITH" and props.get("severity") != sev_filter:
                    continue
                if sev_filter in SEVERITY_RANK and rt not in {"INTERACTS_WITH", "MODULATES", "METABOLIZED_BY"}:
                    continue

            edge_idx += 1
            if rt == "INTERACTS_WITH":
                label = props.get("severity_zh", props.get("severity", "交互作用"))
                sev = props.get("severity")
            elif rt == "MODULATES":
                eff = "抑制" if props.get("effect") == "inhibitor" else "誘導"
                label = f"{props.get('strength', '')}{eff}"
                sev = None
            elif rt == "METABOLIZED_BY":
                label = "經此代謝"
                sev = None
            elif rt == "CAUSES_RISK":
                label = "不良反應風險"
                sev = props.get("severity")
            elif rt == "TREATS":
                label = "適應症"
                sev = None
            else:
                label = rt
                sev = None

            edges.append(
                GraphEdge(
                    id=f"e_{edge_idx}_{u}_{v}_{rt}",
                    source=u,
                    target=v,
                    rel_type=rt,
                    label=label,
                    severity=sev,
                    properties=props,
                )
            )
            active_node_ids.add(u)
            active_node_ids.add(v)

        # Include requested Drug/Enzyme nodes even if isolated under a filter
        for nid in node_ids:
            if nid not in self.graph:
                continue
            data = self.graph.nodes[nid]
            nt = data.get("node_type", "Drug")
            if sev_filter and nt != "Drug" and nid not in active_node_ids:
                continue
            nodes.append(
                GraphNode(
                    id=nid,
                    label=data.get("label", nid),
                    node_type=nt,
                    properties=data.get("properties", {}),
                )
            )

        return SubgraphResponse(nodes=nodes, edges=edges)

    # ------------------------------------------------------------------
    # GraphRAG Cypher Queries (Executed on Neo4j if live, else Mirror)
    # ------------------------------------------------------------------
    def query_direct_interactions(
        self,
        drug_ids: list[str],
        single_drug_expand: bool = True,
    ) -> tuple[list[InteractionDetail], CypherQueryRecord]:
        clean_ids = [d.lower() for d in drug_ids if d.lower() in self.drugs]
        if not clean_ids:
            return [], CypherQueryRecord(title="1-Hop DDI Query", cypher="// No matched drug IDs", params={})

        if len(clean_ids) == 1 and single_drug_expand:
            cypher = (
                "MATCH (d1:Drug {id: $drug_id})-[r:INTERACTS_WITH]-(d2:Drug)\n"
                "RETURN d1.id AS source_id, d2.id AS target_id,\n"
                "       r.severity AS severity, r.severity_zh AS severity_zh,\n"
                "       r.mechanism_zh AS mechanism_zh, r.clinical_effect_zh AS clinical_effect_zh,\n"
                "       r.management_zh AS management_zh, r.adverse_events AS adverse_events,\n"
                "       r.evidence_level AS evidence_level\n"
                "ORDER BY CASE r.severity WHEN 'CONTRAINDICATED' THEN 1 WHEN 'MAJOR' THEN 2 WHEN 'MODERATE' THEN 3 ELSE 4 END"
            )
            params: dict[str, Any] = {"drug_id": clean_ids[0]}
            query_title = f"1-Hop 單藥完整交互作用圖譜查詢 ({self.drugs[clean_ids[0]]['name_zh']})"
        else:
            cypher = (
                "MATCH (d1:Drug)-[r:INTERACTS_WITH]-(d2:Drug)\n"
                "WHERE d1.id IN $drug_ids AND d2.id IN $drug_ids AND d1.id < d2.id\n"
                "RETURN d1.id AS source_id, d2.id AS target_id,\n"
                "       r.severity AS severity, r.severity_zh AS severity_zh,\n"
                "       r.mechanism_zh AS mechanism_zh, r.clinical_effect_zh AS clinical_effect_zh,\n"
                "       r.management_zh AS management_zh, r.adverse_events AS adverse_events,\n"
                "       r.evidence_level AS evidence_level\n"
                "ORDER BY CASE r.severity WHEN 'CONTRAINDICATED' THEN 1 WHEN 'MAJOR' THEN 2 WHEN 'MODERATE' THEN 3 ELSE 4 END"
            )
            params = {"drug_ids": clean_ids}
            query_title = "1-Hop 多藥處方交互作用比對查詢 (:INTERACTS_WITH)"

        executed_neo4j = False
        raw_rows: list[dict[str, Any]] = []
        if self.neo4j_connected:
            raw_rows = self.execute_cypher_read(cypher, params)
            executed_neo4j = self.neo4j_connected

        if not executed_neo4j:
            id_set = set(clean_ids)
            for (a, b), rec in self.interactions.items():
                if len(clean_ids) == 1 and single_drug_expand:
                    target = clean_ids[0]
                    if a == target or b == target:
                        other = b if a == target else a
                        raw_rows.append({**rec, "source_id": target, "target_id": other})
                else:
                    if a in id_set and b in id_set:
                        raw_rows.append({**rec, "source_id": a, "target_id": b})

        details: list[InteractionDetail] = []
        for row in raw_rows:
            s_id = row["source_id"]
            t_id = row["target_id"]
            s_drug = self.drugs.get(s_id)
            t_drug = self.drugs.get(t_id)
            if not s_drug or not t_drug:
                continue
            details.append(
                InteractionDetail(
                    source_id=s_id,
                    source_name_zh=s_drug["name_zh"],
                    source_name_en=s_drug["name_en"],
                    source_brands=s_drug.get("brand_names_tw", []),
                    target_id=t_id,
                    target_name_zh=t_drug["name_zh"],
                    target_name_en=t_drug["name_en"],
                    target_brands=t_drug.get("brand_names_tw", []),
                    severity=row.get("severity", "MODERATE"),
                    severity_zh=row.get("severity_zh", "中度交互作用"),
                    mechanism_zh=row.get("mechanism_zh", ""),
                    clinical_effect_zh=row.get("clinical_effect_zh", ""),
                    management_zh=row.get("management_zh", ""),
                    adverse_events=row.get("adverse_events") or [],
                    evidence_level=row.get("evidence_level", "Established"),
                )
            )

        details.sort(key=lambda x: SEVERITY_RANK.get(x.severity, 99))
        return details, CypherQueryRecord(
            title=query_title,
            cypher=cypher,
            params=params,
            executed_on_neo4j=executed_neo4j,
        )

    def query_mechanistic_pathways(self, drug_ids: list[str]) -> tuple[list[MechanisticPathway], CypherQueryRecord]:
        clean_ids = [d.lower() for d in drug_ids if d.lower() in self.drugs]
        if not clean_ids:
            return [], CypherQueryRecord(title="2-Hop CYP450 Pathway Query", cypher="// No matched drug IDs", params={})

        if len(clean_ids) == 1:
            cypher = (
                "MATCH (mod:Drug)-[m:MODULATES]->(e:Enzyme)<-[s:METABOLIZED_BY]-(sub:Drug)\n"
                "WHERE (mod.id = $drug_id OR sub.id = $drug_id) AND mod.id <> sub.id\n"
                "RETURN mod.id AS modulator_id, m.effect AS effect, m.strength AS strength,\n"
                "       e.id AS enzyme_id, e.name AS enzyme_name,\n"
                "       sub.id AS substrate_id, s.role AS substrate_role\n"
                "LIMIT 12"
            )
            params: dict[str, Any] = {"drug_id": clean_ids[0]}
        else:
            cypher = (
                "MATCH (mod:Drug)-[m:MODULATES]->(e:Enzyme)<-[s:METABOLIZED_BY]-(sub:Drug)\n"
                "WHERE mod.id IN $drug_ids AND sub.id IN $drug_ids AND mod.id <> sub.id\n"
                "RETURN mod.id AS modulator_id, m.effect AS effect, m.strength AS strength,\n"
                "       e.id AS enzyme_id, e.name AS enzyme_name,\n"
                "       sub.id AS substrate_id, s.role AS substrate_role"
            )
            params = {"drug_ids": clean_ids}

        executed_neo4j = False
        raw_rows: list[dict[str, Any]] = []
        if self.neo4j_connected:
            raw_rows = self.execute_cypher_read(cypher, params)
            executed_neo4j = self.neo4j_connected

        if not executed_neo4j:
            id_set = set(clean_ids)
            for enz_id, enz_info in self.enzymes.items():
                enz_key = f"enzyme:{enz_id}"
                if enz_key not in self.graph:
                    continue
                modulators: list[tuple[str, dict[str, Any]]] = []
                substrates: list[tuple[str, dict[str, Any]]] = []
                for u, _, data in self.graph.in_edges(enz_key, data=True):
                    if u not in self.drugs:
                        continue
                    if data.get("rel_type") == "MODULATES":
                        modulators.append((u, data.get("properties", {})))
                    elif data.get("rel_type") == "METABOLIZED_BY":
                        substrates.append((u, data.get("properties", {})))

                for mod_id, m_props in modulators:
                    for sub_id, s_props in substrates:
                        if mod_id == sub_id:
                            continue
                        if len(clean_ids) == 1:
                            if mod_id != clean_ids[0] and sub_id != clean_ids[0]:
                                continue
                        else:
                            if mod_id not in id_set or sub_id not in id_set:
                                continue
                        raw_rows.append(
                            {
                                "modulator_id": mod_id,
                                "effect": m_props.get("effect", "inhibitor"),
                                "strength": m_props.get("strength", "moderate"),
                                "enzyme_id": enz_id,
                                "enzyme_name": enz_info.get("name", enz_id),
                                "substrate_id": sub_id,
                                "substrate_role": s_props.get("role", "primary_substrate"),
                            }
                        )

        strength_rank = {"strong": 1, "moderate": 2, "weak": 3}
        pathways: list[MechanisticPathway] = []
        seen: set[tuple[str, str, str]] = set()
        for row in raw_rows:
            key = (row["modulator_id"], row["enzyme_id"], row["substrate_id"])
            if key in seen:
                continue
            seen.add(key)
            mod_drug = self.drugs.get(row["modulator_id"])
            sub_drug = self.drugs.get(row["substrate_id"])
            if not mod_drug or not sub_drug:
                continue

            eff_zh = "抑制" if row["effect"] == "inhibitor" else "誘導"
            str_zh = {"strong": "強效", "moderate": "中度", "weak": "微弱"}.get(row["strength"], "")
            role = row["substrate_role"]
            if role == "prodrug_activation":
                impact_zh = (
                    f"{mod_drug['name_zh']} 為 {row['enzyme_name']} {str_zh}{eff_zh}劑，"
                    f"會影響前驅藥 {sub_drug['name_zh']} 轉化為活性代謝物，導致藥效改變或下降。"
                )
            else:
                direction = "升高（毒性與副作用風險上升）" if row["effect"] == "inhibitor" else "下降（療效可能減弱）"
                impact_zh = (
                    f"{mod_drug['name_zh']} {str_zh}{eff_zh} {row['enzyme_name']}，"
                    f"而 {sub_drug['name_zh']} 主要依賴 {row['enzyme_name']} 清除/轉運，可能使 {sub_drug['name_zh']} 血中濃度{direction}。"
                )

            pathways.append(
                MechanisticPathway(
                    modulator_id=row["modulator_id"],
                    modulator_name_zh=mod_drug["name_zh"],
                    effect=row["effect"],
                    strength=row["strength"],
                    enzyme_id=row["enzyme_id"],
                    enzyme_name=row["enzyme_name"],
                    substrate_id=row["substrate_id"],
                    substrate_name_zh=sub_drug["name_zh"],
                    substrate_role=role,
                    explanation_zh=impact_zh,
                )
            )

        pathways.sort(key=lambda p: strength_rank.get(p.strength, 9))
        if len(clean_ids) == 1:
            pathways = pathways[:10]

        return pathways, CypherQueryRecord(
            title="2-Hop CYP450 / P-gp 代謝機轉路徑推論",
            cypher=cypher,
            params=params,
            executed_on_neo4j=executed_neo4j,
        )

    def query_therapeutic_duplications(self, drug_ids: list[str]) -> tuple[list[TherapeuticDuplication], CypherQueryRecord]:
        clean_ids = [d.lower() for d in drug_ids if d.lower() in self.drugs]
        cypher = (
            "MATCH (d:Drug)-[:BELONGS_TO_CLASS]->(atc:ATCClass)\n"
            "WHERE d.id IN $drug_ids\n"
            "WITH atc, collect(d) AS group_drugs\n"
            "WHERE size(group_drugs) >= 2\n"
            "RETURN atc.code AS atc_prefix, atc.name_zh AS atc_class_zh,\n"
            "       [x IN group_drugs | x.id] AS drug_ids,\n"
            "       [x IN group_drugs | x.name_zh] AS drug_names_zh"
        )
        params = {"drug_ids": clean_ids}
        if len(clean_ids) < 2:
            return [], CypherQueryRecord(title="重複用藥與藥理分類檢查 (:BELONGS_TO_CLASS)", cypher=cypher, params=params)

        executed_neo4j = False
        raw_rows: list[dict[str, Any]] = []
        if self.neo4j_connected:
            raw_rows = self.execute_cypher_read(cypher, params)
            executed_neo4j = self.neo4j_connected

        if not executed_neo4j:
            by_atc: dict[str, list[dict[str, Any]]] = {}
            for did in clean_ids:
                d = self.drugs[did]
                code = d.get("atc_code", "")
                if not code:
                    continue
                prefix = code[:5] if len(code) >= 5 else code
                by_atc.setdefault(prefix, []).append(d)
            for prefix, group in by_atc.items():
                if len(group) >= 2:
                    raw_rows.append(
                        {
                            "atc_prefix": prefix,
                            "atc_class_zh": group[0].get("atc_class_zh") or prefix,
                            "drug_ids": [g["id"] for g in group],
                            "drug_names_zh": [g["name_zh"] for g in group],
                        }
                    )

        dups: list[TherapeuticDuplication] = []
        for row in raw_rows:
            names = " + ".join(row["drug_names_zh"])
            dups.append(
                TherapeuticDuplication(
                    atc_prefix=row["atc_prefix"],
                    atc_class_zh=row["atc_class_zh"],
                    drug_ids=row["drug_ids"],
                    drug_names_zh=row["drug_names_zh"],
                    warning_zh=f"疑似同藥理分類重複用藥（{row['atc_class_zh']} / ATC: {row['atc_prefix']}）：{names}。健保雲端藥歷提示重複開立可能無額外療效且副作用倍增。",
                )
            )

        return dups, CypherQueryRecord(
            title="重複用藥與同藥理分類檢測 (:BELONGS_TO_CLASS)",
            cypher=cypher,
            params=params,
            executed_on_neo4j=executed_neo4j,
        )

    def query_shared_adverse_events(self, drug_ids: list[str]) -> tuple[list[SharedAdverseEventRisk], CypherQueryRecord]:
        clean_ids = [d.lower() for d in drug_ids if d.lower() in self.drugs]
        cypher = (
            "MATCH (d:Drug)-[:CAUSES_RISK]->(ae:AdverseEvent)\n"
            "WHERE d.id IN $drug_ids\n"
            "WITH ae, collect(DISTINCT d) AS risk_drugs\n"
            "WHERE size(risk_drugs) >= 2\n"
            "RETURN ae.name_zh AS adverse_event,\n"
            "       [x IN risk_drugs | x.id] AS drug_ids,\n"
            "       [x IN risk_drugs | x.name_zh] AS drug_names_zh"
        )
        params = {"drug_ids": clean_ids}
        if len(clean_ids) < 2:
            return [], CypherQueryRecord(title="共同不良反應風險疊加分析 (:CAUSES_RISK)", cypher=cypher, params=params)

        executed_neo4j = False
        raw_rows: list[dict[str, Any]] = []
        if self.neo4j_connected:
            raw_rows = self.execute_cypher_read(cypher, params)
            executed_neo4j = self.neo4j_connected

        if not executed_neo4j:
            ae_map: dict[str, list[str]] = {}
            for did in clean_ids:
                for _, v, data in self.graph.out_edges(did, data=True):
                    if data.get("rel_type") == "CAUSES_RISK" and v.startswith("ae:"):
                        ae_name = v.removeprefix("ae:")
                        ae_map.setdefault(ae_name, [])
                        if did not in ae_map[ae_name]:
                            ae_map[ae_name].append(did)
            for ae_name, d_list in ae_map.items():
                if len(d_list) >= 2:
                    raw_rows.append(
                        {
                            "adverse_event": ae_name,
                            "drug_ids": d_list,
                            "drug_names_zh": [self.drugs[x]["name_zh"] for x in d_list],
                        }
                    )

        risks = [
            SharedAdverseEventRisk(
                adverse_event=row["adverse_event"],
                drug_ids=row["drug_ids"],
                drug_names_zh=row["drug_names_zh"],
                warning_zh=f"多藥毒性疊加警訊：「{' + '.join(row['drug_names_zh'])}」同時具「{row['adverse_event']}」風險，請特別留意臨床徵兆與實驗室數值監測。",
            )
            for row in raw_rows
        ]
        return risks, CypherQueryRecord(
            title="共同器官毒性與不良反應疊加查詢 (:CAUSES_RISK)",
            cypher=cypher,
            params=params,
            executed_on_neo4j=executed_neo4j,
        )

    def _pair_has_high_risk(self, drug_a: str, drug_b: str) -> bool:
        a, b = sorted((drug_a, drug_b))
        ddi = self.interactions.get((a, b))
        return bool(ddi and ddi["severity"] in {"CONTRAINDICATED", "MAJOR"})

    def query_safe_alternatives(
        self,
        regimen_drug_ids: list[str],
        direct_interactions: list[InteractionDetail],
        requested_conditions: list[str] | None = None,
    ) -> tuple[list[SafeAlternative], CypherQueryRecord]:
        """
        Hop-3 Graph-Verified Safe Alternative Discovery:
        1. For any CONTRAINDICATED/MAJOR interacting pair in the regimen, search the therapeutic
           equivalence group / shared :Condition nodes for alternative Taiwan NHI drugs that do NOT
           have a CONTRAINDICATED or MAJOR interaction with the remaining drugs in the regimen.
        2. Also, if the user asked about a clinical symptom/condition alongside an existing regimen,
           find safe drugs treating that symptom/condition.
        """
        clean_regimen = [d.lower() for d in regimen_drug_ids if d.lower() in self.drugs]
        cypher = (
            "MATCH (target:Drug {id: $target_id})-[:TREATS|BELONGS_TO_CLASS]->(shared)<-[:TREATS|BELONGS_TO_CLASS]-(alt:Drug)\n"
            "WHERE alt.id <> target.id AND NOT alt.id IN $regimen_ids\n"
            "  AND NOT EXISTS {\n"
            "    MATCH (alt)-[r:INTERACTS_WITH]-(other:Drug)\n"
            "    WHERE other.id IN $other_ids AND r.severity IN ['CONTRAINDICATED', 'MAJOR']\n"
            "  }\n"
            "RETURN DISTINCT alt.id AS alt_id, alt.name_zh AS name_zh, alt.brand_names_tw AS brands"
        )
        sample_target = clean_regimen[0] if clean_regimen else ""
        cypher_record = CypherQueryRecord(
            title="3-Hop 圖譜驗證安全替代用藥推論 (Safe Alternative Traversal)",
            cypher=cypher,
            params={"target_id": sample_target, "regimen_ids": clean_regimen, "other_ids": clean_regimen},
            executed_on_neo4j=self.neo4j_connected,
        )

        alternatives: list[SafeAlternative] = []
        seen_pairs: set[tuple[str, str]] = set()

        # Priority 1: Alternatives for high-risk interacting pairs in a multi-drug check
        problem_drugs: dict[str, set[str]] = {}
        for ddi in direct_interactions:
            if len(clean_regimen) >= 2 and ddi.severity in {"CONTRAINDICATED", "MAJOR"}:
                problem_drugs.setdefault(ddi.source_id, set()).add(ddi.target_id)
                problem_drugs.setdefault(ddi.target_id, set()).add(ddi.source_id)

        for target_id, conflicting_partners in problem_drugs.items():
            target_drug = self.drugs.get(target_id)
            if not target_drug:
                continue
            target_group = target_drug.get("therapeutic_group")
            target_indications = set(target_drug.get("indications_zh", []))
            other_regimen = [d for d in clean_regimen if d != target_id]
            partner_names = "、".join(self.drugs[p]["name_zh"] for p in conflicting_partners if p in self.drugs)

            per_target_alts: list[tuple[int, SafeAlternative]] = []
            for cand_id, cand_drug in self.drugs.items():
                if cand_id == target_id or cand_id in conflicting_partners:
                    continue
                cand_group = cand_drug.get("therapeutic_group")
                shared_inds = sorted(target_indications & set(cand_drug.get("indications_zh", [])))
                if not ((target_group and cand_group == target_group) or shared_inds):
                    continue

                # Graph-verify no CONTRAINDICATED/MAJOR conflict with all other regimen drugs
                if any(self._pair_has_high_risk(cand_id, other_id) for other_id in other_regimen):
                    continue

                if (target_id, cand_id) in seen_pairs:
                    continue
                seen_pairs.add((target_id, cand_id))

                tier = 0 if (target_group and cand_group == target_group) else 1
                per_target_alts.append(
                    (
                        tier,
                        SafeAlternative(
                            for_drug_id=target_id,
                            for_drug_name_zh=target_drug["name_zh"],
                            alternative_id=cand_id,
                            alternative_name_zh=cand_drug["name_zh"],
                            alternative_name_en=cand_drug["name_en"],
                            brand_names_tw=cand_drug.get("brand_names_tw", []),
                            nhi_codes=cand_drug.get("nhi_codes", []),
                            shared_indications=shared_inds or ([THERAPEUTIC_EQUIV_GROUPS[target_group][0]] if target_group else []),
                            reason_zh=(
                                f"經知識圖譜驗證，{cand_drug['name_zh']} ({' / '.join(cand_drug.get('brand_names_tw', [])[:2])}) "
                                f"可替代 {target_drug['name_zh']} 之治療需求，且與 {partner_names} 無禁忌或嚴重交互作用。"
                            ),
                        ),
                    )
                )

            per_target_alts.sort(key=lambda item: item[0])
            alternatives.extend(alt for _, alt in per_target_alts[:4])

        # Priority 2: Condition-based safe medication search (e.g. "吃可邁丁頭痛可以吃什麼止痛藥")
        if requested_conditions:
            req_set = set(requested_conditions)
            matched_groups: set[str] = set()
            for grp, (_, kw_list) in THERAPEUTIC_EQUIV_GROUPS.items():
                if any(kw in cond or cond in kw for cond in req_set for kw in kw_list):
                    matched_groups.add(grp)

            for cand_id, cand_drug in self.drugs.items():
                if cand_id in clean_regimen:
                    continue
                cand_inds = cand_drug.get("indications_zh", [])
                cond_match = any(
                    req in ind or ind in req
                    for req in req_set
                    for ind in cand_inds
                )
                grp_match = cand_drug.get("therapeutic_group") in matched_groups
                if not (cond_match or grp_match):
                    continue
                if any(self._pair_has_high_risk(cand_id, reg_id) for reg_id in clean_regimen):
                    continue

                ref_id = clean_regimen[0] if clean_regimen else cand_id
                if (ref_id, cand_id) in seen_pairs:
                    continue
                seen_pairs.add((ref_id, cand_id))

                reg_names = "、".join(self.drugs[r]["name_zh"] for r in clean_regimen)
                alternatives.append(
                    SafeAlternative(
                        for_drug_id=ref_id,
                        for_drug_name_zh=reg_names or "目標適應症",
                        alternative_id=cand_id,
                        alternative_name_zh=cand_drug["name_zh"],
                        alternative_name_en=cand_drug["name_en"],
                        brand_names_tw=cand_drug.get("brand_names_tw", []),
                        nhi_codes=cand_drug.get("nhi_codes", []),
                        shared_indications=cand_inds[:3],
                        reason_zh=(
                            f"針對「{'/'.join(requested_conditions)}」需求，圖譜比對顯示 {cand_drug['name_zh']} "
                            f"({' / '.join(cand_drug.get('brand_names_tw', [])[:2])}) 與您目前使用之「{reg_names}」無嚴重或禁忌交互作用（仍須留意劑量上限）。"
                            if reg_names
                            else f"可用於「{'/'.join(requested_conditions)}」之健保常用藥。"
                        ),
                    )
                )

        return alternatives[:12], cypher_record


# Singleton store shared across the application
kg_store = KnowledgeGraphStore()
