"""Deterministic zero-GPU mock worker for CellGemma-e4b (:8000)."""

from __future__ import annotations

import hashlib
import os
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_ID = os.getenv("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")

app = FastAPI(title="CellGemma Mock Worker", version="1.0.0")

_ONCO_INFLAM_DOWN_GENES = [
    "TNF",
    "IL1B",
    "IL6",
    "CXCL8",
    "CCL2",
    "NFKB1",
    "STAT3",
    "KRAS",
    "EGFR",
    "JAK1",
    "MAPK1",
    "ETS2",
    "MYC",
    "CCND1",
    "MKI67",
]
_PROTECTIVE_UP_GENES = ["IL10", "TP53", "CDKN1A", "GAPDH", "ACTB", "B2M", "DUSP1"]
_HEALTHY_TISSUE_STATES = (
    "CARDIOMYOCYTE_HEALTHY",
    "HEPATOCYTE_HEALTHY",
    "RENAL_PROXIMAL_TUBULE",
    "CNS_ASTROCYTE_NEURON",
)


class CompletionRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = Field(..., min_length=1)
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    add_special_tokens: bool = False
    skip_special_tokens: bool = False


class InferRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    perturbation_type: str = "small_molecule"
    perturbation_name: str = ""
    smiles: str | None = None
    dose_um: float = 1.0
    decoder: str = "tahoe"
    top_k_genes: int = Field(default=20, ge=1, le=100)
    cell_sentence_genes: list[str] = Field(default_factory=list)
    cell_state: str = "Disease_Baseline"


def _seed_int(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    return int(digest[:12], 16)


def _validate_prompt_safety(prompt: str) -> None:
    for forbidden in ("<start_of_turn>", "<end_of_turn>", "<|think|>"):
        if forbidden in prompt:
            raise ValueError(f"Prompt contains forbidden tag: {forbidden}")


def run_mock_cellgemma(payload: dict[str, Any]) -> dict[str, Any]:
    """Pure Python deterministic CellGemma completion & ExpressionDecoder simulation."""
    prompt = str(payload.get("prompt") or "Source: KRAS GAPDH\nTarget:")
    _validate_prompt_safety(prompt)

    smiles = str(payload.get("smiles") or "").strip()
    pert_name = str(payload.get("perturbation_name") or "").strip()
    decoder = str(payload.get("decoder") or "tahoe").strip()
    top_k = max(4, min(100, int(payload.get("top_k_genes") or 20)))
    cell_state = str(payload.get("cell_state") or "Disease_Baseline").strip()

    seed_key = f"{smiles}|{pert_name}|{decoder}|{cell_state}|{prompt[:120]}"
    h = _seed_int(seed_key)

    upper_ctx = f"{cell_state} {pert_name} {prompt[:300]}".upper()
    is_healthy_counter = any(st in upper_ctx for st in _HEALTHY_TISSUE_STATES)

    tokens: list[str] = []
    # Deterministic stress behavior: high-alert structural motifs trigger moderate CASP3/DDIT3 in mock
    has_stress_motif = ("[N+](=O)[O-]" in smiles) or ("S(=O)(=O)Cl" in smiles) or (len(smiles) > 95)

    if is_healthy_counter:
        base_genes = ["GAPDH", "ACTB", "B2M", "RPLP0", "BCL2", "IL10", "HSPA1A", "ATF4", "CASP3", "DDIT3"]
        for i, g in enumerate(base_genes):
            if g in {"CASP3", "DDIT3"}:
                sign = "+" if (has_stress_motif or ((h >> (i + 3)) % 17 == 0)) else "-"
            elif g in {"HSPA1A", "ATF4"}:
                sign = "+" if has_stress_motif else "-"
            else:
                sign = "+" if ((h + i) % 3 != 0) else "-"
            tokens.append(f"{sign}{g}")
    else:
        for i, g in enumerate(_ONCO_INFLAM_DOWN_GENES):
            if len(tokens) >= top_k - 4:
                break
            sign = "-" if ((h + i) % 7 != 0) else "+"
            tokens.append(f"{sign}{g}")
        for i, g in enumerate(_PROTECTIVE_UP_GENES):
            if len(tokens) >= top_k - 2:
                break
            tokens.append(f"+{g}")
        tokens.append("+CASP3" if has_stress_motif else "-CASP3")
        tokens.append("+DDIT3" if has_stress_motif else "-DDIT3")

    tokens = tokens[:top_k]
    total = max(1, len(tokens))
    decoder_scale = {
        "tahoe": 1.0,
        "l1000": 0.92,
        "k562": 0.96,
        "norman": 1.04,
        "stage1_only": 0.85,
    }.get(decoder, 1.0)

    residual_genes: list[dict[str, Any]] = []
    predicted_lfc: dict[str, float] = {}
    for idx, tok in enumerate(tokens):
        sign = tok[0]
        gene = tok[1:]
        jitter = ((h >> (idx % 16)) & 0xF) * 0.025
        mag = round(max(0.25, (1.85 - (idx / total) * 1.25 + jitter) * decoder_scale), 3)
        if is_healthy_counter and gene in {"CASP3", "DDIT3"} and not has_stress_motif and sign == "+":
            mag = 0.42
        elif is_healthy_counter and gene in {"CASP3", "DDIT3"} and has_stress_motif and sign == "+":
            mag = 1.48
        lfc = mag if sign == "+" else -mag
        predicted_lfc[gene] = lfc
        residual_genes.append(
            {
                "gene": gene,
                "sign": sign,
                "residual_score": round(lfc / 2.0, 3),
                "predicted_lfc": lfc,
            }
        )

    down_hits = sum(1 for g in ("TNF", "IL1B", "IL6", "KRAS", "EGFR", "JAK1", "ETS2") if predicted_lfc.get(g, 0.0) < 0)
    up_hits = sum(1 for g in ("IL10", "TP53", "CDKN1A") if predicted_lfc.get(g, 0.0) > 0)
    reversal_score = round(min(0.98, max(0.25, 0.45 + down_hits * 0.06 + up_hits * 0.04)), 4)

    return {
        "model_id": MODEL_ID,
        "decoder": decoder,
        "cell_state": cell_state,
        "completion_text": " ".join(tokens),
        "residual_tokens": tokens,
        "residual_genes": residual_genes,
        "predicted_lfc": predicted_lfc,
        "disease_reversal_score": reversal_score,
        "chat_template_disabled": True,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "cellgemma-vllm-mock",
        "model_id": MODEL_ID,
        "mode": "cpu_mock",
        "chat_template_disabled": True,
    }


@app.post("/v1/completions")
def v1_completions(req: CompletionRequest) -> dict[str, Any]:
    res = run_mock_cellgemma(req.model_dump())
    return {
        "id": f"cmpl-mock-{_seed_int(req.prompt) % 1000000:06d}",
        "object": "text_completion",
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "text": res["completion_text"],
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(req.prompt.split()),
            "completion_tokens": len(res["residual_tokens"]),
            "total_tokens": len(req.prompt.split()) + len(res["residual_tokens"]),
        },
    }


@app.post("/infer")
def infer(req: InferRequest) -> dict[str, Any]:
    return run_mock_cellgemma(req.model_dump())
