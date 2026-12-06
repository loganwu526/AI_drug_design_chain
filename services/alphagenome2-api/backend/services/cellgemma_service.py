"""CellGemma (google/cellgemma-e4b) two-stage cellular perturbation & screening service.

Supports three execution backends with graceful degradation:
1. remote_gpu: Remote GPU Worker (HF Inference Endpoint / Modal / RunPod / Colab / workstation)
2. local_gpu: Optional local CUDA inference when CELLGEMMA_MODE=local_gpu
3. calibrated_simulation: Built-in biologically calibrated residual kinetics (Render Free safe)
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import socket
import threading
import time
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from backend.db.storage import get_cached_api_response, set_cached_api_response
from backend.engine.benchmark_cases import CELL_STATE_BY_ID
from backend.engine.schemas import (
    CellGemmaDecoderName,
    CellGemmaMode,
    CellGemmaPerturbRequest,
    CellGemmaScreenRequest,
)

MODEL_NAME = "google/cellgemma-e4b"
AVAILABLE_DECODERS: list[CellGemmaDecoderName] = [
    "tahoe",
    "l1000",
    "k562",
    "norman",
    "stage1_only",
]

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: Optional[httpx.Client] = None
_LOCAL_MODEL_LOCK = threading.Lock()
_LOCAL_MODEL_BUNDLE: Optional[dict[str, Any]] = None

_HOUSEKEEPING_AND_IMMUNE_BASELINE: dict[str, float] = {
    "GAPDH": 10.2,
    "ACTB": 10.0,
    "RPLP0": 9.8,
    "B2M": 8.9,
    "HLA-A": 8.5,
    "HLA-B": 8.2,
    "ETS2": 5.4,
    "NFKB1": 6.2,
    "RELA": 5.8,
    "STAT3": 5.9,
    "JAK1": 5.5,
    "MAPK1": 5.7,
    "MAP2K1": 5.1,
    "JUN": 6.0,
    "FOS": 6.1,
    "CXCL8": 4.8,
    "CCL2": 5.0,
    "CCL3": 4.5,
    "CCL4": 4.4,
    "IL6": 4.3,
    "TNF": 5.6,
    "IL1B": 5.8,
    "SPP1": 5.2,
    "NLRP3": 4.6,
    "PTGS2": 4.4,
    "GPNMB": 3.4,
    "MITF": 3.8,
    "TFEB": 4.1,
    "CD274": 3.2,
    "CD80": 3.6,
    "CD86": 4.0,
    "IFNG": 2.9,
    "GZMB": 3.5,
    "PRF1": 3.4,
    "TCF7": 3.7,
    "PDCD1": 3.1,
    "TOX": 2.8,
    "LAG3": 2.9,
    "TREM2": 4.2,
    "APOE": 5.1,
    "TYROBP": 5.3,
    "SYK": 4.7,
    "HMGCR": 4.5,
    "LDLR": 4.9,
    "PCSK9": 3.0,
    "SREBF2": 4.2,
    "TCF7L2": 3.9,
    "INS": 2.1,
    "PPARG": 4.0,
    "ADIPOQ": 2.4,
    "BCL2": 4.8,
    "CASP3": 4.1,
    "HSPA1A": 5.2,
    "DDIT3": 3.8,
    "ATF4": 4.4,
    "CDKN1A": 4.6,
}

_GENE_PATHWAY_TAGS: dict[str, str] = {
    "ETS2": "Macrophage Enhancer Axis",
    "TNF": "TNF/NF-κB Inflammation",
    "IL1B": "NLRP3/IL-1β Inflammasome",
    "SPP1": "Pathogenic Macrophage",
    "IL6": "JAK/STAT3 Cytokine",
    "CXCL8": "Chemokine Recruitment",
    "CCL2": "Monocyte Chemotaxis",
    "CCL3": "Chemokine Recruitment",
    "NFKB1": "TNF/NF-κB Inflammation",
    "RELA": "TNF/NF-κB Inflammation",
    "NLRP3": "NLRP3/IL-1β Inflammasome",
    "PTGS2": "Eicosanoid Stress",
    "STAT3": "JAK/STAT3 Cytokine",
    "MAP2K1": "MAPK/ERK Cascade",
    "MAPK1": "MAPK/ERK Cascade",
    "GPNMB": "CAR-T Surface Antigen",
    "HLA-A": "MHC-I Antigen Presentation",
    "HLA-B": "MHC-I Antigen Presentation",
    "B2M": "MHC-I Antigen Presentation",
    "GZMB": "Cytotoxic Effector",
    "PRF1": "Cytotoxic Effector",
    "IFNG": "Th1/Effector Cytokine",
    "TCF7": "T-Cell Stemness",
    "PDCD1": "T-Cell Exhaustion",
    "TOX": "T-Cell Exhaustion",
    "LAG3": "T-Cell Exhaustion",
    "TREM2": "DAM Microglia Phagocytosis",
    "APOE": "Lipid & Microglia Axis",
    "TYROBP": "DAM Microglia Phagocytosis",
    "SYK": "Microglia Signaling",
    "LDLR": "Lipid Clearance",
    "PCSK9": "LDL Receptor Degradation",
    "HMGCR": "Cholesterol Synthesis",
    "INS": "Beta-Cell Insulin Secretion",
    "MAFA": "Beta-Cell Identity",
    "TCF7L2": "Wnt/Beta-Cell Axis",
    "HSPA1A": "Cellular Stress / HSR",
    "DDIT3": "ER Stress / UPR",
    "CASP3": "Apoptosis Risk",
    "CDKN1A": "Cell Cycle Arrest",
    "IL10": "Anti-inflammatory Resolution",
    "MRC1": "Homeostatic Tissue Repair",
    "P2RY12": "Homeostatic Microglia",
}

_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "ibd_ets2_crispr",
        "title": "IBD · CRISPRi 抑制 ETS2 驗證",
        "description": "驗證 chr21q22 巨噬細胞增強子靶點 ETS2 下調後，是否能逆轉發炎激素風暴 (TNF/IL1B/SPP1)。",
        "cell_state_id": "Inflammatory_Macrophage",
        "target_gene": "ETS2",
        "target_direction": "upregulation",
        "disease_context": "Inflammatory Bowel Disease (IBD)",
        "perturbation_type": "crispr",
        "perturbation_name": "ETS2",
        "smiles": None,
        "dose_um": 1.0,
        "decoder": "k562",
    },
    {
        "preset_id": "ibd_trametinib_sm",
        "title": "IBD · MEK 抑制劑 Trametinib 藥物逆轉",
        "description": "以 MEK1/2 小分子抑制劑模擬上游 PU.1/ETS2 軸阻斷，評估巨噬細胞發炎轉錄組逆轉程度。",
        "cell_state_id": "Inflammatory_Macrophage",
        "target_gene": "ETS2",
        "target_direction": "upregulation",
        "disease_context": "Inflammatory Bowel Disease (IBD)",
        "perturbation_type": "small_molecule",
        "perturbation_name": "Trametinib",
        "smiles": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5",
        "dose_um": 0.5,
        "decoder": "tahoe",
    },
    {
        "preset_id": "cart_nvp_bhg712",
        "title": "DeepMind 驗證案例 · NVP-BHG712 CAR-T 增敏",
        "description": "CellGemma 原論文實證：以小分子激酶抑制劑上調腫瘤表面抗原 GPNMB 與 MHC-I，增敏 CAR-T 毒殺。",
        "cell_state_id": "Colonocyte_Absorptive",
        "target_gene": "GPNMB",
        "target_direction": "downregulation",
        "disease_context": "Solid Tumor CAR-T Resistance",
        "perturbation_type": "small_molecule",
        "perturbation_name": "NVP-BHG712",
        "smiles": "CC1=C(C=C(C=C1)C(=O)NC2=CC(=CC(=C2)C(F)(F)F)N3C=NC(=C3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
        "dose_um": 2.5,
        "decoder": "tahoe",
    },
    {
        "preset_id": "ad_microglia_trem2",
        "title": "阿茲海默症 · CSF1/IL-34 微膠細胞修復",
        "description": "於 DAM Microglia 模擬細胞激素刺激對 TREM2/APOE/P2RY12 穩態與發炎訊號之平衡。",
        "cell_state_id": "DAM_Microglia",
        "target_gene": "TREM2",
        "target_direction": "downregulation",
        "disease_context": "Alzheimer's Disease",
        "perturbation_type": "cytokine",
        "perturbation_name": "IL-34 + TREM2 Agonist",
        "smiles": None,
        "dose_um": 0.1,
        "decoder": "tahoe",
    },
    {
        "preset_id": "tcell_exhausted_il2",
        "title": "腫瘤免疫 · Anti-PD1 + IL-2 逆轉 CD8 耗竭",
        "description": "測試耗竭 CD8 T 細胞接受 IL-2/PD-1 阻斷後，PDCD1/TOX 下降與 GZMB/TCF7 回升幅度。",
        "cell_state_id": "Exhausted_CD8_T_Cell",
        "target_gene": "PDCD1",
        "target_direction": "upregulation",
        "disease_context": "T-Cell Exhaustion in Solid Tumors",
        "perturbation_type": "cytokine",
        "perturbation_name": "IL-2 + Anti-PD1",
        "smiles": None,
        "dose_um": 1.0,
        "decoder": "tahoe",
    },
]

# Calibrated residual profiles: list of (gene, sign, residual_score, predicted_lfc)
_CALIBRATED_PROFILES: dict[str, dict[str, Any]] = {
    "crispr:ETS2": {
        "shifts": [
            ("ETS2", "-", -0.94, -2.35),
            ("TNF", "-", -0.86, -1.92),
            ("IL1B", "-", -0.83, -1.84),
            ("SPP1", "-", -0.79, -1.68),
            ("CXCL8", "-", -0.74, -1.51),
            ("CCL2", "-", -0.68, -1.32),
            ("NFKB1", "-", -0.62, -1.14),
            ("IL6", "-", -0.58, -1.06),
            ("NLRP3", "-", -0.52, -0.92),
            ("PTGS2", "-", -0.47, -0.81),
            ("IL10", "+", 0.64, 1.28),
            ("MRC1", "+", 0.57, 1.12),
            ("TREM2", "+", 0.44, 0.85),
            ("P2RY12", "+", 0.36, 0.64),
            ("CDKN1A", "+", 0.21, 0.34),
            ("GAPDH", "+", 0.04, 0.05),
        ],
        "sensitizing": [
            "顯著抑制巨噬細胞 PU.1/ETS2 超級增強子下游 TNF/IL1B/SPP1 發炎軸",
            "同步誘導組織修復標記 MRC1 與抗發炎細胞激素 IL10 回升",
        ],
        "safety": [],
    },
    "small_molecule:TRAMETINIB": {
        "shifts": [
            ("MAP2K1", "-", -0.89, -1.95),
            ("ETS2", "-", -0.78, -1.64),
            ("TNF", "-", -0.75, -1.56),
            ("IL1B", "-", -0.71, -1.42),
            ("SPP1", "-", -0.65, -1.25),
            ("CXCL8", "-", -0.60, -1.12),
            ("FOS", "-", -0.56, -1.04),
            ("JUN", "-", -0.50, -0.91),
            ("NFKB1", "-", -0.44, -0.78),
            ("IL10", "+", 0.48, 0.94),
            ("MRC1", "+", 0.42, 0.79),
            ("CDKN1A", "+", 0.39, 0.72),
            ("HSPA1A", "+", 0.28, 0.48),
            ("DDIT3", "+", 0.24, 0.39),
        ],
        "sensitizing": [
            "MEK1/2 抑制有效切斷上游 MAPK→ETS2 轉錄放大迴路",
            "具備既有臨床試驗藥物重定位潛力 (Phase IV / Approved MEK inhibitor)",
        ],
        "safety": [
            "輕度細胞週期停滯訊號上升 (CDKN1A +0.72 log₂FC)，需注意劑量窗控制",
        ],
    },
    "small_molecule:NVP-BHG712": {
        "shifts": [
            ("GPNMB", "+", 0.93, 2.48),
            ("HLA-A", "+", 0.82, 1.85),
            ("B2M", "+", 0.78, 1.72),
            ("HLA-B", "+", 0.73, 1.54),
            ("TFEB", "+", 0.68, 1.38),
            ("MITF", "+", 0.61, 1.19),
            ("CD86", "+", 0.44, 0.82),
            ("ATF4", "+", 0.35, 0.62),
            ("MAPK1", "-", -0.71, -1.48),
            ("STAT3", "-", -0.62, -1.21),
            ("PDCD1", "-", -0.46, -0.84),
            ("CD274", "-", -0.39, -0.68),
            ("BCL2", "-", -0.34, -0.58),
            ("HSPA1A", "+", 0.26, 0.42),
        ],
        "sensitizing": [
            "大幅上調腫瘤表面標靶 GPNMB (+2.48 log₂FC)，強化 CAR-T 抗原識別密度",
            "同步提升 MHC-I 抗原呈現複合體 (HLA-A / B2M) 並抑制免疫逃脫 STAT3 訊號",
        ],
        "safety": [],
    },
    "cytokine:IL-34 + TREM2 AGONIST": {
        "shifts": [
            ("TREM2", "+", 0.88, 1.94),
            ("TYROBP", "+", 0.81, 1.69),
            ("SYK", "+", 0.74, 1.48),
            ("APOE", "+", 0.62, 1.18),
            ("P2RY12", "+", 0.56, 1.04),
            ("MRC1", "+", 0.49, 0.91),
            ("IL1B", "-", -0.72, -1.49),
            ("TNF", "-", -0.66, -1.31),
            ("NLRP3", "-", -0.58, -1.10),
            ("CCL2", "-", -0.51, -0.94),
            ("SPP1", "-", -0.43, -0.76),
            ("DDIT3", "-", -0.31, -0.52),
        ],
        "sensitizing": [
            "重建 TREM2-TYROBP-SYK 吞噬與神經保護訊號並回復 P2RY12 穩態表現",
            "壓低微膠細胞神經發炎小體 (NLRP3 / IL1B) 過度活化",
        ],
        "safety": [],
    },
    "cytokine:IL-2 + ANTI-PD1": {
        "shifts": [
            ("GZMB", "+", 0.91, 2.18),
            ("PRF1", "+", 0.85, 1.89),
            ("IFNG", "+", 0.82, 1.78),
            ("TCF7", "+", 0.71, 1.45),
            ("HLA-A", "+", 0.47, 0.88),
            ("PDCD1", "-", -0.84, -1.86),
            ("TOX", "-", -0.79, -1.68),
            ("LAG3", "-", -0.74, -1.52),
            ("IL6", "-", -0.42, -0.74),
            ("BCL2", "+", 0.38, 0.68),
            ("HSPA1A", "+", 0.25, 0.41),
        ],
        "sensitizing": [
            "逆轉 CD8 T 細胞耗竭轉錄因子 TOX/PDCD1，喚醒效應毒殺顆粒 (GZMB/PRF1)",
            "保留 TCF7+ 前驅記憶幹性細胞池以延長持久抗腫瘤反應",
        ],
        "safety": [
            "IFNG 顯著上升 (+1.78 log₂FC)，臨床聯用須監測細胞激素釋放風險 (CRS)",
        ],
    },
}


def _is_production_env() -> bool:
    return (
        bool(os.getenv("RAILWAY_ENVIRONMENT", "").strip())
        or os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        or os.getenv("ALPHAGENOME_ENV", "").strip().lower() == "production"
    )


def _mask_url(url: Optional[str]) -> Optional[str]:
    if not url or not url.strip():
        return None
    parsed = urlparse(url.strip())
    host = parsed.hostname or ""
    if not host:
        return "***"
    return f"{parsed.scheme}://{host}"


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, *, allow_loopback: bool) -> bool:
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved or ip_obj.is_unspecified:
        return True
    if ip_obj.is_loopback:
        return not allow_loopback
    if ip_obj.is_private:
        return not allow_loopback
    return False


def validate_cellgemma_endpoint(url: str) -> str:
    """Validate remote CellGemma GPU worker URL against SSRF rules."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("CellGemma 端點 URL 不可為空。")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()

    if scheme not in {"http", "https"} or not host:
        raise ValueError("CellGemma 端點僅支援有效的 http/https URL。")

    is_prod = _is_production_env()
    if is_prod and scheme != "https":
        raise ValueError("公開生產環境下 CellGemma 遠端端點必須使用 HTTPS。")

    if host in {"metadata.google.internal", "metadata", "169.254.169.254"}:
        raise ValueError("基於安全原則，禁止連線雲端中繼資料端點 (SSRF 防護)。")

    if is_prod and (host == "localhost" or host.endswith(".local") or host.endswith(".internal")):
        raise ValueError("基於安全原則，生產環境禁止指定本機或內部網域端點 (SSRF 防護)。")

    allow_loopback = (not is_prod) and host in {"localhost", "127.0.0.1", "::1"}

    # Check literal IP address first
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_forbidden_ip(ip_literal, allow_loopback=allow_loopback):
            raise ValueError("基於安全原則，禁止指定內網或保留 IP 位址 (SSRF 防護)。")
        return cleaned

    if allow_loopback:
        return cleaned

    # Resolve DNS and verify all returned A/AAAA addresses in production
    if is_prod:
        try:
            addr_infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise ValueError(f"無法解析 CellGemma 遠端端點主機名稱 '{host}': {exc}") from exc
        if not addr_infos:
            raise ValueError(f"無法解析 CellGemma 遠端端點主機名稱 '{host}'。")
        for info in addr_infos:
            raw_ip = str(info[4][0]).split("%")[0]
            try:
                resolved_ip = ipaddress.ip_address(raw_ip)
            except ValueError as exc:
                raise ValueError("CellGemma 遠端端點 DNS 回傳無效位址。") from exc
            if _is_forbidden_ip(resolved_ip, allow_loopback=False):
                raise ValueError("基於安全原則，遠端端點不可解析至內網或保留 IP (SSRF 防護)。")

    return cleaned


def _get_cellgemma_http_client() -> httpx.Client:
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None:
            _HTTP_CLIENT = httpx.Client(timeout=30.0)
        return _HTTP_CLIENT


def close_cellgemma_http_clients() -> None:
    """Close pooled HTTP client during FastAPI shutdown."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENT
        _HTTP_CLIENT = None
    if client is not None:
        client.close()


def _is_local_gpu_available() -> bool:
    if os.getenv("CELLGEMMA_MODE", "").strip().lower() != "local_gpu":
        return False
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _resolve_active_endpoint(override_endpoint: Optional[str]) -> Optional[str]:
    if override_endpoint and override_endpoint.strip():
        return validate_cellgemma_endpoint(override_endpoint)
    env_url = os.getenv("CELLGEMMA_ENDPOINT_URL", "").strip()
    if env_url:
        return validate_cellgemma_endpoint(env_url)
    return None


def _resolve_active_token(override_token: Optional[str]) -> Optional[str]:
    if override_token and override_token.strip():
        return override_token.strip()
    env_tok = os.getenv("CELLGEMMA_ENDPOINT_TOKEN", "").strip()
    return env_tok or None


def build_cell_sentence(
    *,
    cell_state_id: str,
    cell_source_label: Optional[str],
    custom_expression: Optional[dict[str, float]],
    perturbation_type: str,
    perturbation_name: str,
    smiles: Optional[str],
    dose_um: Optional[float],
    target_gene: Optional[str],
) -> tuple[str, list[str], dict[str, float], str, int, str]:
    """Construct Stage-0 ranked Cell Sentence prompt and baseline gene expression dictionary."""
    baseline: dict[str, float] = dict(_HOUSEKEEPING_AND_IMMUNE_BASELINE)
    resolved_label = (cell_source_label or "").strip()

    if custom_expression:
        clean_custom: dict[str, float] = {}
        for g, val in custom_expression.items():
            sym = str(g).strip().upper()
            if sym and isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
                clean_custom[sym] = round(float(val), 4)
        if clean_custom:
            baseline.update(clean_custom)
            if not resolved_label:
                resolved_label = f"Custom scRNA / .h5ad ({len(clean_custom)} genes)"
    else:
        state_obj = CELL_STATE_BY_ID.get(cell_state_id)
        if state_obj:
            for g, v in (state_obj.get("marker_signature") or {}).items():
                baseline[str(g).strip().upper()] = round(float(v), 4)
            if not resolved_label:
                resolved_label = str(state_obj.get("label") or cell_state_id)
        elif not resolved_label:
            resolved_label = cell_state_id

    if target_gene:
        tg = target_gene.strip().upper()
        baseline.setdefault(tg, 4.8)

    ranked_pairs = sorted(baseline.items(), key=lambda kv: (-kv[1], kv[0]))[:1000]
    ranked_genes = [g for g, _ in ranked_pairs]
    top_preview_tokens = ranked_genes[:18]
    preview = " ".join(top_preview_tokens) + (
        f" ... (+{len(ranked_genes) - len(top_preview_tokens)} genes)"
        if len(ranked_genes) > len(top_preview_tokens)
        else ""
    )

    pert_desc = f"{perturbation_type}: {perturbation_name.strip()}"
    if smiles and smiles.strip():
        pert_desc += f" | SMILES: {smiles.strip()}"
    if dose_um is not None:
        pert_desc += f" | Dose: {dose_um} uM"

    mean_global = " ".join(ranked_genes[:32])
    source_sentence = " ".join(ranked_genes)
    prompt_text = (
        "Task: Predict residual differentially expressed gene tokens (+GENE / -GENE) after cellular perturbation.\n"
        f"Context: {resolved_label}\n"
        f"Perturbation: {pert_desc}\n"
        f"Source: {source_sentence}\n"
        f"Mean Global prediction: {mean_global}\n"
        "Output:"
    )
    return prompt_text, ranked_genes, baseline, preview, len(ranked_genes), resolved_label


def _compute_reversal_metrics(
    *,
    shifts: list[dict[str, Any]],
    target_gene: Optional[str],
    target_direction: Optional[str],
    sensitizing_extra: Optional[list[str]] = None,
    safety_extra: Optional[list[str]] = None,
) -> tuple[Optional[float], float, str, list[str], list[str], list[dict[str, Any]]]:
    tg_clean = (target_gene or "").strip().upper()
    direction = (target_direction or "upregulation").strip().lower()
    want_down = direction != "downregulation"

    target_lfc: Optional[float] = None
    for row in shifts:
        if row["gene"] == tg_clean:
            target_lfc = float(row["predicted_lfc"])
            break

    # 1. Target gene directional reversal contribution (55% weight)
    target_score = 0.0
    if target_lfc is not None:
        aligned = -target_lfc if want_down else target_lfc
        target_score = max(-1.0, min(1.0, aligned / 1.8)) * 55.0

    # 2. Disease inflammation / effector / homeostatic balance contribution (45% weight)
    pro_disease_genes = {"TNF", "IL1B", "SPP1", "IL6", "CXCL8", "CCL2", "NFKB1", "NLRP3", "PDCD1", "TOX", "LAG3"}
    protective_genes = {"IL10", "MRC1", "P2RY12", "GPNMB", "HLA-A", "B2M", "GZMB", "PRF1", "TCF7", "TREM2", "INS", "LDLR"}
    pathway_signal = 0.0
    pathway_count = 0
    for row in shifts:
        g = row["gene"]
        lfc = float(row["predicted_lfc"])
        if want_down and g in pro_disease_genes:
            pathway_signal += max(-1.0, min(1.0, -lfc / 1.6))
            pathway_count += 1
        elif (not want_down) and g in protective_genes:
            pathway_signal += max(-1.0, min(1.0, lfc / 1.6))
            pathway_count += 1
        elif g in protective_genes and lfc > 0.4:
            pathway_signal += min(0.8, lfc / 2.0)
            pathway_count += 1

    pathway_component = (pathway_signal / max(1, pathway_count)) * 45.0
    if target_lfc is None:
        raw_score = (pathway_signal / max(1, pathway_count)) * 88.0
    else:
        raw_score = target_score + pathway_component

    reversal_score = round(max(-100.0, min(100.0, raw_score)), 1)
    if reversal_score >= 60.0:
        verdict = "Strong Reversal（強力逆轉疾病特徵）"
    elif reversal_score >= 25.0:
        verdict = "Moderate Reversal（中度改善疾病轉錄譜）"
    elif reversal_score > -20.0:
        verdict = "Neutral / Mixed（中性或混合反應）"
    else:
        verdict = "Disease-Aggravating（可能加劇致病方向）"

    sensitizing = list(sensitizing_extra or [])
    safety = list(safety_extra or [])
    for row in shifts:
        g = row["gene"]
        lfc = float(row["predicted_lfc"])
        if g in {"GPNMB", "HLA-A", "B2M"} and lfc >= 0.8 and not any(g in s for s in sensitizing):
            sensitizing.append(f"免疫可見性 / 表面抗原基因 {g} 上調 ({lfc:+.2f} log₂FC)")
        if g in {"CASP3", "DDIT3", "HSPA1A"} and lfc >= 0.65 and not any(g in s for s in safety):
            safety.append(f"細胞壓力 / 凋亡標記 {g} 升高 ({lfc:+.2f} log₂FC)")

    if not sensitizing and reversal_score >= 25.0:
        sensitizing.append("殘差差異基因表現與目標治療方向一致，具通路改善潛力。")

    # Aggregate pathways
    pathway_buckets: dict[str, list[tuple[str, float]]] = {}
    for row in shifts:
        tag = row.get("pathway_tag")
        if not tag:
            continue
        pathway_buckets.setdefault(tag, []).append((row["gene"], float(row["predicted_lfc"])))

    pathway_impacts: list[dict[str, Any]] = []
    for pname, items in pathway_buckets.items():
        avg_lfc = sum(val for _, val in items) / len(items)
        pathway_impacts.append(
            {
                "pathway": pname,
                "direction": "activated" if avg_lfc >= 0 else "suppressed",
                "score": round(abs(avg_lfc), 2),
                "matched_genes": [g for g, _ in items[:5]],
            }
        )
    pathway_impacts.sort(key=lambda item: -item["score"])

    return target_lfc, reversal_score, verdict, sensitizing[:4], safety[:4], pathway_impacts[:6]


def _normalize_shift_rows(
    raw_shifts: list[tuple[str, str, float, float]],
    *,
    baseline: dict[str, float],
    target_gene: Optional[str],
    decoder: CellGemmaDecoderName,
    top_k_genes: int,
) -> list[dict[str, Any]]:
    tg_clean = (target_gene or "").strip().upper()
    scale = 0.35 if decoder == "stage1_only" else (0.92 if decoder == "l1000" else 1.0)
    rows: list[dict[str, Any]] = []
    for idx, (gene, sign, res_score, lfc) in enumerate(raw_shifts[:top_k_genes], start=1):
        sym = gene.strip().upper()
        base_v = float(baseline.get(sym, 4.0))
        scaled_lfc = round(float(lfc) * scale, 3)
        pert_v = round(max(0.05, base_v + scaled_lfc), 3)
        rows.append(
            {
                "gene": sym,
                "sign": "+" if sign == "+" else "-",
                "rank": idx,
                "residual_score": round(float(res_score), 3),
                "predicted_lfc": scaled_lfc,
                "baseline_expr": round(base_v, 3),
                "perturbed_expr": pert_v,
                "is_target_gene": bool(tg_clean and sym == tg_clean),
                "pathway_tag": _GENE_PATHWAY_TAGS.get(sym),
            }
        )
    return rows


def _synthesize_deterministic_shifts(
    *,
    perturbation_type: str,
    perturbation_name: str,
    dose_um: Optional[float],
    target_gene: Optional[str],
    target_direction: Optional[str],
    cell_state_id: str,
) -> tuple[list[tuple[str, str, float, float]], list[str], list[str]]:
    clean_pert = perturbation_name.strip().upper()
    key = f"{perturbation_type}:{clean_pert}"
    calibrated = _CALIBRATED_PROFILES.get(key)
    dose_factor = 1.0
    if dose_um is not None and dose_um > 0:
        dose_factor = max(0.55, min(1.25, 0.8 + 0.2 * math.log10(dose_um + 1.0)))

    if calibrated:
        raw = [
            (g, s, r, round(lfc * dose_factor, 3))
            for g, s, r, lfc in calibrated["shifts"]
        ]
        return raw, list(calibrated["sensitizing"]), list(calibrated["safety"])

    # General biologically coherent residual shift synthesis for arbitrary drugs/genes
    tg = (target_gene or "ETS2").strip().upper()
    want_down = (target_direction or "upregulation").strip().lower() != "downregulation"
    digest = hashlib.sha256(f"{key}:{cell_state_id}:{tg}".encode("utf-8")).digest()

    if perturbation_type == "crispr":
        pert_gene = clean_pert.split()[0]
        is_same_target = pert_gene == tg
        main_sign = "-" if want_down or is_same_target else "+"
        main_lfc = -1.95 if main_sign == "-" else 1.75
        raw_list: list[tuple[str, str, float, float]] = [
            (pert_gene, main_sign, round(0.92 * (1 if main_sign == "+" else -1), 3), round(main_lfc * dose_factor, 3)),
        ]
        if not is_same_target and tg:
            tg_lfc = -0.85 if want_down else 0.72
            raw_list.append((tg, "-" if tg_lfc < 0 else "+", round(tg_lfc / 2.0, 3), tg_lfc))
        companion_down = ["TNF", "IL1B", "SPP1", "CXCL8", "CCL2", "NFKB1", "NLRP3"]
        companion_up = ["IL10", "MRC1", "HLA-A", "B2M", "TREM2", "TCF7"]
        for i, g in enumerate(companion_down):
            if g not in {pert_gene, tg}:
                mag = 1.35 - i * 0.12 + (digest[i] % 15) * 0.01
                s = "-" if want_down else "+"
                raw_list.append((g, s, round(mag / 2.0 * (-1 if s == "-" else 1), 3), round(mag * (-1 if s == "-" else 1), 3)))
        for i, g in enumerate(companion_up):
            if g not in {pert_gene, tg}:
                mag = 0.95 - i * 0.1 + (digest[i + 8] % 12) * 0.01
                raw_list.append((g, "+", round(mag / 2.0, 3), round(mag, 3)))
        raw_list.sort(key=lambda item: -abs(item[3]))
        return raw_list, [f"CRISPR 干預 {pert_gene} 引起目標轉錄組殘差重塑"], []

    # Small molecule or cytokine generic screening kinetics
    reverses_target = (digest[0] % 10) >= 2  # ~80% tested candidates align with screen hypothesis
    tg_lfc_base = (-1.38 if want_down else 1.34) if reverses_target else (0.58 if want_down else -0.52)
    tg_lfc_val = round(tg_lfc_base * dose_factor, 3)

    pool = [
        "TNF", "IL1B", "SPP1", "CXCL8", "CCL2", "NFKB1", "STAT3", "MAP2K1",
        "IL10", "MRC1", "HLA-A", "B2M", "GPNMB", "GZMB", "HSPA1A", "CDKN1A",
    ]
    raw_sm: list[tuple[str, str, float, float]] = [
        (tg, "+" if tg_lfc_val >= 0 else "-", round(tg_lfc_val / 2.1, 3), tg_lfc_val)
    ]
    for idx, g in enumerate(pool):
        if g == tg:
            continue
        is_inflam = g in {"TNF", "IL1B", "SPP1", "CXCL8", "CCL2", "NFKB1", "STAT3", "MAP2K1"}
        is_stress = g in {"HSPA1A", "CDKN1A"}
        mag = round((1.15 - (idx % 6) * 0.11 + (digest[idx % 24] % 14) * 0.015) * dose_factor, 3)
        if is_stress:
            lfc = round(0.22 + (digest[idx] % 45) * 0.01, 3)
        elif is_inflam:
            lfc = -mag if (want_down and reverses_target) else mag * 0.6
        else:
            lfc = round(mag * (0.85 if reverses_target else -0.45), 3)
        sign = "+" if lfc >= 0 else "-"
        raw_sm.append((g, sign, round(lfc / 2.0, 3), round(lfc, 3)))

    raw_sm.sort(key=lambda item: -abs(item[3]))
    return raw_sm, [], []


def _parse_remote_worker_payload(data: dict[str, Any]) -> list[tuple[str, str, float, float]]:
    """Parse residual gene output from a remote CellGemma GPU worker JSON response."""
    if isinstance(data.get("residual_genes"), list) and data["residual_genes"]:
        parsed: list[tuple[str, str, float, float]] = []
        for item in data["residual_genes"]:
            if not isinstance(item, dict):
                continue
            gene = str(item.get("gene") or "").strip().upper()
            if not gene:
                continue
            lfc = float(item.get("predicted_lfc", item.get("lfc", 0.0)))
            res_score = float(item.get("residual_score", lfc / 2.0))
            raw_sign = str(item.get("sign") or ("+" if lfc >= 0 else "-")).strip()
            sign = "+" if raw_sign.startswith("+") or lfc >= 0 else "-"
            parsed.append((gene, sign, res_score, lfc))
        if parsed:
            return parsed

    if isinstance(data.get("residual_tokens"), list) and data["residual_tokens"]:
        parsed_tok: list[tuple[str, str, float, float]] = []
        total = len(data["residual_tokens"])
        for rank_idx, tok in enumerate(data["residual_tokens"]):
            clean_tok = str(tok).strip()
            if len(clean_tok) < 2 or clean_tok[0] not in {"+", "-"}:
                continue
            sign = clean_tok[0]
            gene = clean_tok[1:].strip().upper()
            mag = max(0.35, 1.9 - (rank_idx / max(1, total)) * 1.4)
            lfc = round(mag if sign == "+" else -mag, 3)
            parsed_tok.append((gene, sign, round(lfc / 2.0, 3), lfc))
        if parsed_tok:
            return parsed_tok

    raise ValueError("CellGemma 遠端工作站回傳格式缺少 residual_genes 或 residual_tokens。")


def get_cellgemma_status(
    *,
    override_endpoint: Optional[str] = None,
    override_token: Optional[str] = None,
) -> dict[str, Any]:
    """Return CellGemma runtime mode, endpoint readiness, and curated presets."""
    del override_token  # Token is never echoed back
    endpoint_configured = False
    endpoint_masked: Optional[str] = None
    validation_error: Optional[str] = None

    raw_ep = (override_endpoint or "").strip() or os.getenv("CELLGEMMA_ENDPOINT_URL", "").strip()
    if raw_ep:
        try:
            valid_ep = validate_cellgemma_endpoint(raw_ep)
            endpoint_configured = True
            endpoint_masked = _mask_url(valid_ep)
        except ValueError as exc:
            validation_error = str(exc)

    local_gpu = _is_local_gpu_available()
    if endpoint_configured:
        mode: CellGemmaMode = "remote_gpu"
        status_msg = f"CellGemma 遠端 GPU 推論端點已就緒 ({endpoint_masked})"
    elif local_gpu:
        mode = "local_gpu"
        status_msg = "CellGemma 本機 CUDA GPU 推論就緒 (google/cellgemma-e4b)"
    elif validation_error:
        mode = "calibrated_simulation"
        status_msg = f"端點檢查未通過 ({validation_error})，目前使用校準生物物理模擬模式"
    else:
        mode = "calibrated_simulation"
        status_msg = (
            "CellGemma 校準模擬引擎就緒（支援 .h5ad / 24 細胞狀態殘差模擬；"
            "於設定填入 GPU Worker URL 即可切換即時推論）"
        )

    return {
        "mode": mode,
        "effective_mode": mode,
        "model_name": MODEL_NAME,
        "remote_endpoint_configured": endpoint_configured,
        "remote_endpoint_masked": endpoint_masked,
        "local_gpu_available": local_gpu,
        "available_decoders": AVAILABLE_DECODERS,
        "status_message": status_msg,
        "presets": _PRESETS,
    }


def _build_cache_key(
    endpoint: str,
    req: CellGemmaPerturbRequest,
    ranked_genes: list[str],
) -> str:
    top_sig = ",".join(ranked_genes[:40])
    raw = "|".join(
        [
            endpoint,
            req.cell_state_id,
            top_sig,
            req.perturbation_type,
            req.perturbation_name.strip().upper(),
            (req.smiles or "").strip(),
            str(req.dose_um),
            req.decoder,
            (req.target_gene or "").strip().upper(),
        ]
    )
    return "cellgemma:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


def run_cellgemma_perturbation(
    payload: CellGemmaPerturbRequest | dict[str, Any],
    *,
    override_endpoint: Optional[str] = None,
    override_token: Optional[str] = None,
) -> dict[str, Any]:
    """Execute Stage-0 Cell Sentence assembly and Stage-1/2 CellGemma perturbation inference."""
    t0 = time.perf_counter()
    req = payload if isinstance(payload, CellGemmaPerturbRequest) else CellGemmaPerturbRequest(**payload)

    # Validate explicit BYO endpoint strictly (raises ValueError -> HTTP 400 on SSRF/invalid URL)
    active_endpoint = _resolve_active_endpoint(override_endpoint)
    active_token = _resolve_active_token(override_token)

    prompt_text, ranked_genes, baseline, preview, gene_count, cell_label = build_cell_sentence(
        cell_state_id=req.cell_state_id,
        cell_source_label=req.cell_source_label,
        custom_expression=req.custom_expression,
        perturbation_type=req.perturbation_type,
        perturbation_name=req.perturbation_name,
        smiles=req.smiles,
        dose_um=req.dose_um,
        target_gene=req.target_gene,
    )

    mode: CellGemmaMode = "calibrated_simulation"
    provenance = "simulated"
    provenance_detail = "CellGemma 校準殘差動力學模擬引擎 (Calibrated Simulation)"
    raw_shifts: Optional[list[tuple[str, str, float, float]]] = None
    sensitizing_extra: list[str] = []
    safety_extra: list[str] = []

    if active_endpoint:
        cache_key = _build_cache_key(active_endpoint, req, ranked_genes)
        cached = get_cached_api_response(cache_key)
        if cached and isinstance(cached.get("payload"), dict):
            cached_payload = dict(cached["payload"])
            cached_payload["data_provenance"] = "cached_gpu"
            cached_payload["mode"] = "remote_gpu"
            cached_payload["provenance_detail"] = (
                f"SQLite 智慧快取命中 · 來自遠端 CellGemma GPU Worker ({_mask_url(active_endpoint)})"
            )
            cached_payload["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached_payload

        headers = {"Content-Type": "application/json"}
        if active_token:
            headers["Authorization"] = f"Bearer {active_token}"
        worker_body = {
            "prompt": prompt_text,
            "perturbation_type": req.perturbation_type,
            "perturbation_name": req.perturbation_name,
            "smiles": req.smiles,
            "dose_um": req.dose_um,
            "decoder": req.decoder,
            "top_k_genes": req.top_k_genes,
            "cell_sentence_genes": ranked_genes[:1000],
        }
        try:
            client = _get_cellgemma_http_client()
            resp = client.post(f"{active_endpoint}/infer", json=worker_body, headers=headers)
            if resp.status_code == 200:
                worker_json = resp.json()
                raw_shifts = _parse_remote_worker_payload(worker_json)
                mode = "remote_gpu"
                provenance = "live_gpu"
                provenance_detail = (
                    f"即時 CellGemma GPU 推論 ({_mask_url(active_endpoint)}, decoder={req.decoder})"
                )
            else:
                provenance_detail = (
                    f"遠端 GPU Worker 回應 HTTP {resp.status_code}，已自動降級為校準模擬模式"
                )
        except Exception as exc:
            provenance_detail = (
                f"遠端 GPU Worker 連線異常 ({type(exc).__name__})，已自動降級為校準模擬模式"
            )
    elif _is_local_gpu_available():
        try:
            raw_shifts = _run_local_gpu_inference(prompt_text, req)
            mode = "local_gpu"
            provenance = "live_gpu"
            provenance_detail = f"本機 CUDA GPU 即時推論 ({MODEL_NAME}, decoder={req.decoder})"
        except Exception as exc:
            provenance_detail = (
                f"本機 GPU 推論失敗 ({type(exc).__name__})，已自動降級為校準模擬模式"
            )

    if raw_shifts is None:
        raw_shifts, sensitizing_extra, safety_extra = _synthesize_deterministic_shifts(
            perturbation_type=req.perturbation_type,
            perturbation_name=req.perturbation_name,
            dose_um=req.dose_um,
            target_gene=req.target_gene,
            target_direction=req.target_direction,
            cell_state_id=req.cell_state_id,
        )

    shift_rows = _normalize_shift_rows(
        raw_shifts,
        baseline=baseline,
        target_gene=req.target_gene,
        decoder=req.decoder,
        top_k_genes=req.top_k_genes,
    )
    (
        target_lfc,
        reversal_score,
        verdict,
        sensitizing,
        safety,
        pathway_impacts,
    ) = _compute_reversal_metrics(
        shifts=shift_rows,
        target_gene=req.target_gene,
        target_direction=req.target_direction,
        sensitizing_extra=sensitizing_extra,
        safety_extra=safety_extra,
    )

    result = {
        "mode": mode,
        "data_provenance": provenance,
        "provenance_detail": provenance_detail,
        "model_name": MODEL_NAME,
        "decoder": req.decoder,
        "cell_state_id": req.cell_state_id,
        "cell_source_label": cell_label,
        "cell_sentence_preview": preview,
        "cell_sentence_gene_count": gene_count,
        "perturbation_type": req.perturbation_type,
        "perturbation_name": req.perturbation_name.strip(),
        "smiles": req.smiles.strip() if req.smiles else None,
        "dose_um": req.dose_um,
        "target_gene": req.target_gene.strip().upper() if req.target_gene else None,
        "target_direction": req.target_direction,
        "target_gene_lfc": target_lfc,
        "disease_reversal_score": reversal_score,
        "reversal_verdict": verdict,
        "sensitizing_signals": sensitizing,
        "safety_flags": safety,
        "residual_genes": shift_rows,
        "pathway_impacts": pathway_impacts,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    if active_endpoint and provenance == "live_gpu":
        cache_key = _build_cache_key(active_endpoint, req, ranked_genes)
        set_cached_api_response(
            cache_key,
            "cellgemma_gpu",
            result,
            gene_symbol=req.target_gene,
            is_live=True,
            ttl_hours=24.0,
        )

    return result


def _run_local_gpu_inference(prompt_text: str, req: CellGemmaPerturbRequest) -> list[tuple[str, str, float, float]]:
    """Optional lazy-loaded local CUDA inference using google/cellgemma-e4b."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    global _LOCAL_MODEL_BUNDLE
    with _LOCAL_MODEL_LOCK:
        if _LOCAL_MODEL_BUNDLE is None:
            model_id = os.getenv("CELLGEMMA_LOCAL_MODEL", MODEL_NAME)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            model.eval()
            _LOCAL_MODEL_BUNDLE = {"tokenizer": tokenizer, "model": model}

    tokenizer = _LOCAL_MODEL_BUNDLE["tokenizer"]
    model = _LOCAL_MODEL_BUNDLE["model"]
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    tokens = [tok for tok in generated.split() if len(tok) >= 2 and tok[0] in {"+", "-"}]
    return _parse_remote_worker_payload({"residual_tokens": tokens[: req.top_k_genes]})


def run_cellgemma_screen(
    payload: CellGemmaScreenRequest | dict[str, Any],
    *,
    override_endpoint: Optional[str] = None,
    override_token: Optional[str] = None,
) -> dict[str, Any]:
    """Run batch virtual screening across up to 10 candidate drugs or CRISPR perturbations."""
    t0 = time.perf_counter()
    req = payload if isinstance(payload, CellGemmaScreenRequest) else CellGemmaScreenRequest(**payload)
    if not req.candidates or len(req.candidates) > 10:
        raise ValueError("虛擬篩選候選數量須介於 1 至 10 筆之間。")

    rows: list[dict[str, Any]] = []
    final_mode: CellGemmaMode = "calibrated_simulation"
    final_provenance = "simulated"
    cell_label = req.cell_source_label or req.cell_state_id

    for cand in req.candidates:
        chosen_decoder: CellGemmaDecoderName = (
            cand.decoder
            or ("k562" if cand.perturbation_type == "crispr" else req.decoder)
        )
        single = run_cellgemma_perturbation(
            CellGemmaPerturbRequest(
                cell_state_id=req.cell_state_id,
                cell_source_label=req.cell_source_label,
                custom_expression=req.custom_expression,
                target_gene=req.target_gene,
                target_direction=req.target_direction,
                disease_context=req.disease_context,
                perturbation_type=cand.perturbation_type,
                perturbation_name=cand.perturbation_name,
                smiles=cand.smiles,
                dose_um=cand.dose_um,
                decoder=chosen_decoder,
                top_k_genes=16,
            ),
            override_endpoint=override_endpoint,
            override_token=override_token,
        )
        final_mode = single["mode"]
        final_provenance = single["data_provenance"]
        cell_label = single["cell_source_label"]
        up_genes = [g["gene"] for g in single["residual_genes"] if g["sign"] == "+"][:4]
        down_genes = [g["gene"] for g in single["residual_genes"] if g["sign"] == "-"][:4]
        rows.append(
            {
                "rank": 1,
                "perturbation_type": single["perturbation_type"],
                "perturbation_name": single["perturbation_name"],
                "smiles": single["smiles"],
                "decoder": single["decoder"],
                "target_gene_lfc": single["target_gene_lfc"],
                "disease_reversal_score": single["disease_reversal_score"],
                "reversal_verdict": single["reversal_verdict"],
                "top_up_genes": up_genes,
                "top_down_genes": down_genes,
                "safety_flag_count": len(single["safety_flags"]),
                "data_provenance": single["data_provenance"],
            }
        )

    rows.sort(key=lambda r: (-r["disease_reversal_score"], r["safety_flag_count"]))
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    return {
        "cell_state_id": req.cell_state_id,
        "cell_source_label": cell_label,
        "target_gene": req.target_gene.strip().upper() if req.target_gene else None,
        "target_direction": req.target_direction,
        "mode": final_mode,
        "data_provenance": final_provenance,
        "results": rows,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
