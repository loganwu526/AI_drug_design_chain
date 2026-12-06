from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import settings
from app.models import GraphRAGRetrievalResult, OllamaStatus

logger = logging.getLogger(__name__)


class OllamaLLMClient:
    """
    Async client for Local Ollama (http://localhost:11434) with resilient fallback
    to a structured GraphRAG Clinical Synthesizer when Ollama is not running or
    no model has been pulled yet.
    """

    def __init__(self) -> None:
        self.base_url: str = settings.ollama_base_url.rstrip("/")
        self.active_model: str = settings.ollama_model

    def configure(self, base_url: str | None = None, model: str | None = None) -> None:
        if base_url:
            self.base_url = base_url.strip().rstrip("/")
        if model:
            self.active_model = model.strip()

    async def get_status(self) -> OllamaStatus:
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return OllamaStatus(
                    connected=True,
                    base_url=self.base_url,
                    active_model=self.active_model,
                    available_models=models,
                    error=None,
                )
        except Exception as exc:
            return OllamaStatus(
                connected=False,
                base_url=self.base_url,
                active_model=self.active_model,
                available_models=[],
                error=str(exc),
            )

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        model_override: str | None = None,
        temperature: float = 0.2,
    ) -> tuple[str, str, str | None]:
        """
        Try generating a response via Local Ollama `/api/chat`.
        Returns (reply_text, generator_label, model_used_or_none).
        """
        target_model = (model_override or self.active_model).strip()
        status = await self.get_status()

        if not status.connected:
            raise ConnectionError(f"Ollama 服務未啟動 ({self.base_url})")

        if not status.available_models:
            raise LookupError("Ollama 已連線但尚未下載任何本機模型 (例如 qwen2.5:7b 或 llama3.1)")

        # If configured model isn't installed, pick the first available local model
        chosen_model = target_model
        if target_model not in status.available_models:
            # Also match prefix (e.g. "qwen2.5:7b" vs "qwen2.5:latest")
            prefix = target_model.split(":")[0]
            matched = next((m for m in status.available_models if m.startswith(prefix)), None)
            chosen_model = matched or status.available_models[0]

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("message", {}).get("content", "").strip()
            if not content:
                raise ValueError("Ollama 回傳空白內容")
            return content, "ollama", chosen_model

    @staticmethod
    def synthesize_fallback_response(
        user_query: str,
        retrieval: GraphRAGRetrievalResult,
        reason: str,
    ) -> str:
        """
        Deterministic clinical GraphRAG response builder used when local Ollama is offline,
        ensuring 100% grounded Traditional Chinese pharmacist output without hallucination.
        """
        sections: list[str] = []
        sections.append(
            f"> **系統提示**：目前使用 **GraphRAG 知識圖譜臨床推論引擎（離線合成模式）** 回覆（本機 Ollama 狀態：{reason}）。以下內容完全依據台灣健保藥物交互作用知識圖譜檢索結果生成。"
        )

        if not retrieval.matched_drugs and not retrieval.matched_conditions:
            sections.append(
                "未在您的提問中識別出特定台灣健保藥物名稱、商品名或健保代碼。\n\n"
                "**建議提問方式**：\n"
                "- 直接輸入藥品中文/英文/商品名或健保代碼，例如：「**保栓通 (Clopidogrel) 可以跟百抑潰 (Omeprazole) 一起吃嗎？**」\n"
                "- 詢問共病安全用藥，例如：「**長期吃可邁丁 (Warfarin)，最近頭痛可以吃什麼止痛藥？**」\n"
                "- 查詢 COVID-19 用藥禁忌，例如：「**倍拉維 (Paxlovid) 和慢性病藥立普妥、脈優一起吃安全嗎？**」"
            )
            return "\n\n".join(sections)

        # Identified drugs summary
        if retrieval.matched_drugs:
            drug_lines = ["### 💊 識別之健保用藥實體"]
            for d in retrieval.matched_drugs:
                brands = "、".join(d.brand_names_tw[:3]) or "-"
                codes = ", ".join(d.nhi_codes[:2]) or "-"
                drug_lines.append(
                    f"- **{d.name_zh} ({d.name_en})**｜商品名：`{brands}`｜健保代碼：`{codes}`｜分類：{d.category_zh}"
                )
            sections.append("\n".join(drug_lines))

        # Direct DDIs
        if retrieval.direct_interactions:
            ddi_lines = ["### ⚠️ 知識圖譜檢索：藥物交互作用風險評估"]
            badge_map = {
                "CONTRAINDICATED": "🔴 **【禁忌併用 CONTRAINDICATED】**",
                "MAJOR": "🟠 **【嚴重交互作用 MAJOR】**",
                "MODERATE": "🟡 **【中度交互作用 MODERATE】**",
                "MINOR": "🟢 **【輕度交互作用 MINOR】**",
            }
            for ddi in retrieval.direct_interactions[:8]:
                badge = badge_map.get(ddi.severity, ddi.severity_zh)
                ddi_lines.append(
                    f"1. {badge} **{ddi.source_name_zh}** × **{ddi.target_name_zh}**\n"
                    f"   - **藥理機轉**：{ddi.mechanism_zh}\n"
                    f"   - **臨床風險**：{ddi.clinical_effect_zh}\n"
                    f"   - **臨床處置建議**：{ddi.management_zh}"
                )
            sections.append("\n".join(ddi_lines))
        elif len(retrieval.matched_drugs) >= 2:
            names = "、".join(d.name_zh for d in retrieval.matched_drugs)
            sections.append(
                f"### ✅ 直接交互作用檢查\n在目前知識圖譜中，**{names}** 之間未檢出已登錄的直接藥物交互作用。但仍建議留意 2-Hop 代謝路徑與患者肝腎功能狀況。"
            )

        # 2-Hop Mechanistic CYP Pathways
        if retrieval.mechanistic_pathways:
            pw_lines = ["### 🧬 2-Hop CYP450 / 轉運蛋白代謝機轉關聯"]
            for pw in retrieval.mechanistic_pathways[:5]:
                pw_lines.append(
                    f"- **{pw.modulator_name_zh} → {pw.enzyme_name} → {pw.substrate_name_zh}**：{pw.explanation_zh}"
                )
            sections.append("\n".join(pw_lines))

        # Duplications & Shared AE
        if retrieval.therapeutic_duplications or retrieval.shared_adverse_events:
            warn_lines = ["### 📋 健保重複用藥與毒性疊加警示"]
            for dup in retrieval.therapeutic_duplications:
                warn_lines.append(f"- {dup.warning_zh}")
            for ae in retrieval.shared_adverse_events:
                warn_lines.append(f"- {ae.warning_zh}")
            sections.append("\n".join(warn_lines))

        # Safe alternatives
        if retrieval.safe_alternatives:
            alt_lines = ["### 🛡️ 圖譜驗證安全替代 / 建議用藥選項"]
            for alt in retrieval.safe_alternatives[:5]:
                brands = "、".join(alt.brand_names_tw[:3])
                codes = ", ".join(alt.nhi_codes[:2])
                alt_lines.append(
                    f"- **{alt.alternative_name_zh} ({alt.alternative_name_en})**（商品名：{brands}｜健保代碼：`{codes}`）\n"
                    f"  - {alt.reason_zh}"
                )
            sections.append("\n".join(alt_lines))

        # NHI notes
        nhi_notes = [f"- **{d.name_zh}**：{d.nhi_note}" for d in retrieval.matched_drugs if d.nhi_note]
        if nhi_notes:
            sections.append("### 🏥 台灣健保給付與臨床監測備註\n" + "\n".join(nhi_notes[:4]))

        sections.append(
            "---\n*免責聲明：本 AI 系統之知識圖譜推論僅供醫療藥事參考與衛教輔助，實際處方調整與停藥決策請務必諮詢主治醫師或臨床藥師。*"
        )
        return "\n\n".join(sections)
