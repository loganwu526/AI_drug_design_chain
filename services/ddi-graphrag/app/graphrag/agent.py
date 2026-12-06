from __future__ import annotations

import logging

from app.database.neo4j_store import KnowledgeGraphStore
from app.graphrag.entity_linker import TaiwanNHIEntityLinker
from app.graphrag.ollama_client import OllamaLLMClient
from app.graphrag.retriever import GraphRAGRetriever
from app.models import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一位專業的台灣臨床藥師與健康保險用藥安全顧問 (Taiwan NHI Clinical Pharmacist AI)。
你的任務是嚴格依據「知識圖譜檢索結果 (GraphRAG Context)」回答使用者的藥物交互作用 (DDI)、用藥安全、代謝酵素機轉 (CYP450 / P-gp) 及安全替代用藥問題。

回答規範：
1. 全程使用繁體中文（台灣醫療專業術語，如「健保代碼」、「商品名」、「橫紋肌溶解症」、「消化道出血」、「肝腎功能」）。
2. 嚴格以提供的 GraphRAG 知識圖譜檢索上下文為事實依據，不可憑空捏造圖譜中不存在的健保代碼或未驗證交互作用；若圖譜未收錄該藥物，請明確說明。
3. 回答結構應清晰包含：
   - **交互作用風險等級總結**（清楚標示禁忌併用、嚴重、中度、輕度或無明顯交互作用）
   - **藥理與代謝機轉說明**（如 CYP3A4、CYP2C19、P-gp 抑制或藥效協同）
   - **臨床風險與監測項目**（如 INR、血鉀、肌酸酐、CPK、心電圖 QT 間期）
   - **具體處置與安全替代用藥建議**（優先列出圖譜驗證無高風險之台灣健保替代藥品與商品名）
   - **台灣健保給付/臨床注意事項**
4. 若提問涉及多個藥物，務必逐一分析重要風險組合。
5. 在結尾簡短提醒：實際處方調整請諮詢主治醫師或藥師。"""


class DrugGraphRAGAgent:
    """Orchestrates Entity Linking -> Multi-Hop GraphRAG Retrieval -> Local Ollama Generation."""

    def __init__(self, store: KnowledgeGraphStore) -> None:
        self.store = store
        self.entity_linker = TaiwanNHIEntityLinker(store)
        self.retriever = GraphRAGRetriever(store)
        self.ollama = OllamaLLMClient()

    async def answer(self, request: ChatRequest) -> ChatResponse:
        # Link entities from user message + any active prescription drugs + recent user turns
        recent_user_text = " ".join(
            m.content for m in request.history[-2:] if m.role == "user"
        )
        combined_text = f"{recent_user_text} {request.message}".strip()
        linked = self.entity_linker.link_query(
            combined_text,
            extra_drug_inputs=request.active_drugs,
        )

        # Single-drug expand is helpful when user asks about 1 drug; if 2+ drugs, focus on interactions between them
        retrieval = self.retriever.retrieve(
            linked,
            single_drug_expand=(len(linked.drug_ids) == 1),
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for hist in request.history[-6:]:
            messages.append({"role": hist.role, "content": hist.content})

        grounded_user_prompt = (
            f"### 使用者問題\n{request.message}\n\n"
            f"### GraphRAG 知識圖譜即時檢索上下文 (請嚴格依據以下證據回答)\n"
            f"{retrieval.serialized_context}"
        )
        messages.append({"role": "user", "content": grounded_user_prompt})

        try:
            reply, generator, model_used = await self.ollama.chat_completion(
                messages=messages,
                model_override=request.ollama_model,
            )
        except Exception as exc:
            logger.info("Using GraphRAG clinical synthesizer fallback (%s).", exc)
            reply = self.ollama.synthesize_fallback_response(
                user_query=request.message,
                retrieval=retrieval,
                reason=str(exc),
            )
            generator = "graphrag_synthesizer_fallback"
            model_used = None

        return ChatResponse(
            reply=reply,
            generator=generator,
            model_used=model_used,
            retrieval=retrieval,
        )
