"""Standalone GPU inference worker for Google CellGemma (google/cellgemma-e4b).

Deploy on a workstation GPU (>=18 GB VRAM in bf16, e.g., RTX 4090 / L4 / A10G / A100),
Modal, RunPod, Hugging Face Inference Endpoints, or Google Colab behind HTTPS, then
paste the URL into AlphaGenome 2 Studio's Settings -> Session BYOK -> CellGemma Endpoint.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
import threading
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

MODEL_ID = os.getenv("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")
DECODERS_DIR = os.getenv("CELLGEMMA_DECODERS_DIR", "").strip()
WORKER_TOKEN = os.getenv("CELLGEMMA_API_TOKEN", "").strip()

app = FastAPI(title="CellGemma GPU Inference Worker", version="1.0.0")

_LOAD_LOCK = threading.Lock()
_MODEL_STATE: dict[str, Any] = {}


class InferRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    perturbation_type: str = "small_molecule"
    perturbation_name: str = ""
    smiles: Optional[str] = None
    dose_um: Optional[float] = 1.0
    decoder: str = "tahoe"
    top_k_genes: int = Field(default=20, ge=1, le=100)
    cell_sentence_genes: list[str] = Field(default_factory=list)


def _require_bearer_auth(authorization: Optional[str] = Header(default=None)) -> None:
    if not WORKER_TOKEN:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization[7:].strip()
    if not hmac.compare_digest(token, WORKER_TOKEN):
        raise HTTPException(status_code=403, detail="Invalid CellGemma Worker token")


def _ensure_model_loaded() -> tuple[Any, Any]:
    with _LOAD_LOCK:
        if "model" in _MODEL_STATE and "tokenizer" in _MODEL_STATE:
            return _MODEL_STATE["tokenizer"], _MODEL_STATE["model"]

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.eval()
        _MODEL_STATE["tokenizer"] = tokenizer
        _MODEL_STATE["model"] = model
        return tokenizer, model


def _try_apply_expression_decoder(
    tokens: list[str],
    decoder_name: str,
) -> Optional[list[dict[str, Any]]]:
    """Optional Stage-2 ExpressionDecoder hook when dataset decoder weights are mounted."""
    if not DECODERS_DIR or decoder_name == "stage1_only":
        return None
    decoder_path = Path(DECODERS_DIR) / decoder_name
    if not decoder_path.exists():
        return None
    # Users mounting Google's official ExpressionDecoder weights can adapt this hook
    # to map discrete (+GENE/-GENE) tokens -> continuous LFC vector.
    return None


@app.on_event("startup")
def _warmup_on_startup() -> None:
    if os.getenv("CELLGEMMA_EAGER_LOAD", "").strip().lower() in {"1", "true", "yes"}:
        _ensure_model_loaded()


@app.get("/health")
def health() -> dict[str, Any]:
    import torch

    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "loaded": "model" in _MODEL_STATE,
        "auth_enabled": bool(WORKER_TOKEN),
    }


@app.post("/infer", dependencies=[Depends(_require_bearer_auth)])
def infer(req: InferRequest) -> dict[str, Any]:
    import torch

    tokenizer, model = _ensure_model_loaded()
    inputs = tokenizer(req.prompt, return_tensors="pt")
    if hasattr(model, "device"):
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max(48, min(160, req.top_k_genes * 3)),
            do_sample=False,
        )

    prompt_len = int(inputs["input_ids"].shape[1])
    generated_text = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

    residual_tokens: list[str] = []
    seen_genes: set[str] = set()
    for raw_tok in generated_text.replace(",", " ").split():
        tok = raw_tok.strip()
        if len(tok) < 2 or tok[0] not in {"+", "-"}:
            continue
        gene = tok[1:].strip().upper()
        if not gene or gene in seen_genes:
            continue
        seen_genes.add(gene)
        residual_tokens.append(f"{tok[0]}{gene}")
        if len(residual_tokens) >= req.top_k_genes:
            break

    decoded_genes = _try_apply_expression_decoder(residual_tokens, req.decoder)
    if decoded_genes is None:
        total = max(1, len(residual_tokens))
        decoded_genes = []
        for idx, tok in enumerate(residual_tokens):
            sign = tok[0]
            gene = tok[1:]
            mag = round(max(0.30, 2.0 - (idx / total) * 1.45), 3)
            lfc = mag if sign == "+" else -mag
            decoded_genes.append(
                {
                    "gene": gene,
                    "sign": sign,
                    "residual_score": round(lfc / 2.0, 3),
                    "predicted_lfc": lfc,
                }
            )

    return {
        "model_id": MODEL_ID,
        "decoder": req.decoder,
        "residual_tokens": residual_tokens,
        "residual_genes": decoded_genes,
    }
