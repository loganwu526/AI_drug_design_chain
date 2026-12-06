from __future__ import annotations

from app.database.neo4j_store import KnowledgeGraphStore
from app.graphrag.entity_linker import LinkedEntities
from app.models import (
    CypherQueryRecord,
    GraphRAGRetrievalResult,
    SubgraphResponse,
)


class GraphRAGRetriever:
    """
    4-Stage Multi-Hop GraphRAG Retriever:
      1. Hop-1 Direct Drug-Drug Interactions (:INTERACTS_WITH)
      2. Hop-2 Mechanistic CYP450 / P-gp / OATP1B1 Pathways (:MODULATES -> :Enzyme <- :METABOLIZED_BY)
      3. Hop-2 Therapeutic Duplications (:BELONGS_TO_CLASS) & Shared Adverse Events (:CAUSES_RISK)
      4. Hop-3 Graph-Verified Safe Alternatives (:TREATS / therapeutic group without high-risk DDI)
    """

    def __init__(self, store: KnowledgeGraphStore) -> None:
        self.store = store

    def retrieve(
        self,
        linked: LinkedEntities,
        single_drug_expand: bool = True,
    ) -> GraphRAGRetrievalResult:
        drug_ids = linked.drug_ids
        matched_drugs = [
            summary
            for did in drug_ids
            if (summary := self.store.get_drug(did)) is not None
        ]

        cypher_queries: list[CypherQueryRecord] = []

        if not drug_ids and not linked.conditions and not linked.enzymes:
            return GraphRAGRetrievalResult(
                matched_drugs=[],
                matched_conditions=[],
                matched_enzymes=[],
                serialized_context="知識圖譜中未偵測到特定健保藥品或症狀實體。",
            )

        # Stage 1: Direct DDIs
        direct_interactions, q_ddi = self.store.query_direct_interactions(
            drug_ids, single_drug_expand=single_drug_expand
        )
        if drug_ids:
            cypher_queries.append(q_ddi)

        # Stage 2: 2-Hop Mechanistic Enzyme / Transporter Pathways
        mechanistic_pathways, q_mech = self.store.query_mechanistic_pathways(drug_ids)
        if drug_ids:
            cypher_queries.append(q_mech)

        # Stage 3a: Therapeutic Duplications
        duplications, q_dup = self.store.query_therapeutic_duplications(drug_ids)
        if len(drug_ids) >= 2:
            cypher_queries.append(q_dup)

        # Stage 3b: Shared Adverse Event Risks
        shared_aes, q_ae = self.store.query_shared_adverse_events(drug_ids)
        if len(drug_ids) >= 2:
            cypher_queries.append(q_ae)

        # Stage 4: Hop-3 Graph-Verified Safe Alternatives
        safe_alternatives, q_alt = self.store.query_safe_alternatives(
            drug_ids,
            direct_interactions,
            requested_conditions=linked.conditions,
        )
        if safe_alternatives or linked.conditions:
            cypher_queries.append(q_alt)

        # Build retrieved subgraph for visual inspection
        subgraph_node_ids: set[str] = set(drug_ids)
        for ddi in direct_interactions[:12]:
            subgraph_node_ids.add(ddi.source_id)
            subgraph_node_ids.add(ddi.target_id)
            for ae in ddi.adverse_events:
                subgraph_node_ids.add(f"ae:{ae}")
        for pw in mechanistic_pathways[:10]:
            subgraph_node_ids.add(pw.modulator_id)
            subgraph_node_ids.add(pw.substrate_id)
            subgraph_node_ids.add(f"enzyme:{pw.enzyme_id}")
        for alt in safe_alternatives[:6]:
            subgraph_node_ids.add(alt.alternative_id)
        for enz_id in linked.enzymes:
            subgraph_node_ids.add(f"enzyme:{enz_id}")
        for shared in shared_aes:
            subgraph_node_ids.add(f"ae:{shared.adverse_event}")

        subgraph: SubgraphResponse = (
            self.store._export_subgraph(subgraph_node_ids)
            if subgraph_node_ids
            else SubgraphResponse()
        )

        serialized = self._serialize_context(
            matched_drugs=matched_drugs,
            linked=linked,
            direct_interactions=direct_interactions,
            mechanistic_pathways=mechanistic_pathways,
            duplications=duplications,
            shared_aes=shared_aes,
            safe_alternatives=safe_alternatives,
        )

        return GraphRAGRetrievalResult(
            matched_drugs=matched_drugs,
            matched_conditions=linked.conditions,
            matched_enzymes=linked.enzymes,
            direct_interactions=direct_interactions,
            mechanistic_pathways=mechanistic_pathways,
            therapeutic_duplications=duplications,
            shared_adverse_events=shared_aes,
            safe_alternatives=safe_alternatives,
            subgraph=subgraph,
            cypher_queries=cypher_queries,
            serialized_context=serialized,
        )

    def _serialize_context(
        self,
        matched_drugs,
        linked: LinkedEntities,
        direct_interactions,
        mechanistic_pathways,
        duplications,
        shared_aes,
        safe_alternatives,
    ) -> str:
        lines: list[str] = []
        lines.append("### 1. 識別之台灣健保藥品實體 (:Drug)")
        if matched_drugs:
            for d in matched_drugs:
                brands = "、".join(d.brand_names_tw[:4]) or "無"
                codes = ", ".join(d.nhi_codes[:3]) or "無"
                lines.append(
                    f"- **{d.name_zh} ({d.name_en})** | 台灣常見商品名: {brands} | 健保代碼: {codes} | ATC: {d.atc_code} ({d.atc_class_zh})\n"
                    f"  - 適應症: {'、'.join(d.indications_zh)}\n"
                    f"  - 健保與臨床注意: {d.nhi_note} ({d.dosage_note_zh})"
                )
        else:
            lines.append("- 未直接指定特定藥品。")

        if linked.conditions:
            lines.append(f"\n### 2. 臨床症狀/治療需求 (:Condition)\n- {'、'.join(linked.conditions)}")

        lines.append("\n### 3. 圖譜檢索直接藥物交互作用 (:INTERACTS_WITH)")
        if direct_interactions:
            for ddi in direct_interactions[:12]:
                lines.append(
                    f"- **[{ddi.severity_zh} / {ddi.severity}] {ddi.source_name_zh} ({ddi.source_name_en}) × {ddi.target_name_zh} ({ddi.target_name_en})**\n"
                    f"  - 機轉: {ddi.mechanism_zh}\n"
                    f"  - 臨床風險: {ddi.clinical_effect_zh}\n"
                    f"  - 臨床處置建議: {ddi.management_zh}\n"
                    f"  - 相關不良反應節點: {'、'.join(ddi.adverse_events) or '無'}"
                )
        else:
            lines.append("- 在目前比對的藥品組合中，未檢出直接登錄之交互作用邊。")

        if mechanistic_pathways:
            lines.append("\n### 4. 2-Hop CYP450 / P-gp 代謝酵素路徑 (:MODULATES -> :Enzyme <- :METABOLIZED_BY)")
            for pw in mechanistic_pathways[:8]:
                lines.append(f"- **{pw.modulator_name_zh} --[{pw.strength} {pw.effect}]--> {pw.enzyme_name} <--[{pw.substrate_role}]-- {pw.substrate_name_zh}**: {pw.explanation_zh}")

        if duplications:
            lines.append("\n### 5. 健保重複用藥 / 同藥理分類警訊 (:BELONGS_TO_CLASS)")
            for dup in duplications:
                lines.append(f"- {dup.warning_zh}")

        if shared_aes:
            lines.append("\n### 6. 共同不良反應風險疊加 (:CAUSES_RISK)")
            for ae in shared_aes:
                lines.append(f"- {ae.warning_zh}")

        if safe_alternatives:
            lines.append("\n### 7. 知識圖譜驗證之安全替代或可用藥建議 (3-Hop Safe Alternatives)")
            for alt in safe_alternatives:
                brands = "、".join(alt.brand_names_tw[:3])
                codes = ", ".join(alt.nhi_codes[:2])
                lines.append(
                    f"- **建議藥物: {alt.alternative_name_zh} ({alt.alternative_name_en})** "
                    f"[商品名: {brands} | 健保代碼: {codes}] — {alt.reason_zh}"
                )

        return "\n".join(lines)
