"""Production synchronous FastAPI worker for CellGemma-e4b (:8000).

Enforces raw Gemma-4 completion parameters (``add_special_tokens=False``,
``do_sample=True``, ``temperature=0.7``, ``max_new_tokens=8192``) and rejects
``<|think|>`` / ``<start_of_turn>`` / ``<end_of_turn>`` tags on both input and output.
Lazily integrates ``CELLGEMMA_VLLM_UPSTREAM_URL`` or local ``vllm`` / ``transformers``,
gracefully falling back to ``mock_server.run_mock_cellgemma`` + ``ExpressionDecoder``.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from expression_decoder import ExpressionDecoder, validate_no_forbidden_tags  # noqa: E402

MODEL_ID = os.getenv("CELLGEMMA_MODEL_ID", os.getenv("MODEL_NAME", "google/cellgemma-e4b"))
MAX_NEW_TOKENS_CAP = 8192

app = FastAPI(title="CellGemma-e4b Production Worker", version="2.0.0")

_DECODER_CACHE: dict[str, ExpressionDecoder] = {}
_LOCAL_ENGINE: dict[str, Any] = {"backend": None, "engine": None, "tokenizer": None}


def _load_mock_module() -> Any:
    mod_name = "cellgemma_vllm_mock_server_fallback"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    mock_path = _HERE / "mock_server.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(mock_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load mock_server from {mock_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_decoder(decoder_name: str) -> ExpressionDecoder:
    key = (decoder_name or "tahoe").strip().lower()
    if key not in _DECODER_CACHE:
        _DECODER_CACHE[key] = ExpressionDecoder(decoder=key)
    return _DECODER_CACHE[key]


def _seed_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12], 16)


def _enforce_prompt_safety(prompt: str) -> str:
    try:
        return validate_no_forbidden_tags(prompt, context="prompt")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _enforce_output_safety(text: str) -> str:
    try:
        return validate_no_forbidden_tags(text, context="completion_output")
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class CompletionRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=MAX_NEW_TOKENS_CAP, ge=1, le=MAX_NEW_TOKENS_CAP)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS_CAP, ge=1, le=MAX_NEW_TOKENS_CAP)
    temperature: float = 0.7
    top_p: float = 0.95
    do_sample: bool = True
    add_special_tokens: bool = False
    skip_special_tokens: bool = False


class InferRequest(BaseModel):
    prompt: str | None = None
    pert_id: str | None = None
    gene_symbol: str | None = None
    cell_state_id: str | None = None
    perturbation_type: str = "small_molecule"
    perturbation_name: str = ""
    smiles: str | None = None
    dose_um: float = 1.0
    decoder: str = "tahoe"
    top_k_genes: int = Field(default=20, ge=1, le=100)
    cell_sentence_genes: list[str] = Field(default_factory=list)
    cell_state: str = "Disease_Baseline"
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS_CAP, ge=1, le=MAX_NEW_TOKENS_CAP)
    temperature: float = 0.7
    do_sample: bool = True
    add_special_tokens: bool = False


def _canonical_sampling_params(requested_max_tokens: int | None = None) -> dict[str, Any]:
    effective_max = min(MAX_NEW_TOKENS_CAP, max(1, int(requested_max_tokens or MAX_NEW_TOKENS_CAP)))
    return {
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_new_tokens": effective_max,
    }


def _try_upstream_vllm(prompt: str, sampling: dict[str, Any]) -> str | None:
    upstream = os.getenv("CELLGEMMA_VLLM_UPSTREAM_URL", "").strip().rstrip("/")
    if not upstream:
        return None
    timeout = float(os.getenv("CELLGEMMA_HTTP_TIMEOUT", "60.0"))
    payload = {
        "model": MODEL_ID,
        "prompt": prompt,
        "max_tokens": sampling["max_new_tokens"],
        "temperature": 0.7,
        "top_p": 0.95,
        "add_special_tokens": False,
        "skip_special_tokens": False,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{upstream}/v1/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Upstream vLLM returned empty choices")
    text = str(choices[0].get("text") or "").strip()
    return _enforce_output_safety(text)


def _try_local_model(prompt: str, sampling: dict[str, Any]) -> tuple[str | None, str | None]:
    """Lazily load local vLLM or Transformers model strictly offline when enabled."""
    if os.getenv("CELLGEMMA_ENABLE_LOCAL_MODEL", "0") != "1":
        return None, None

    model_path = os.getenv("CELLGEMMA_MODEL_PATH", MODEL_ID)
    if _LOCAL_ENGINE["engine"] is None:
        try:
            from vllm import LLM  # type: ignore

            _LOCAL_ENGINE["engine"] = LLM(
                model=model_path,
                dtype=os.getenv("PRECISION", "bfloat16"),
                gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.18")),
                max_model_len=int(os.getenv("MAX_MODEL_LEN", "8192")),
                trust_remote_code=False,
            )
            _LOCAL_ENGINE["backend"] = "local_vllm"
        except Exception:
            try:
                import torch  # type: ignore
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

                tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
                dtype = torch.bfloat16 if os.getenv("PRECISION", "bf16").lower() in {"bf16", "bfloat16"} else torch.float16
                mdl = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    local_files_only=True,
                    torch_dtype=dtype,
                    device_map="auto",
                )
                _LOCAL_ENGINE["tokenizer"] = tok
                _LOCAL_ENGINE["engine"] = mdl
                _LOCAL_ENGINE["backend"] = "local_transformers"
            except Exception:
                return None, None

    backend = _LOCAL_ENGINE["backend"]
    if backend == "local_vllm":
        from vllm import SamplingParams  # type: ignore

        sp = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            max_tokens=sampling["max_new_tokens"],
            skip_special_tokens=False,
        )
        outputs = _LOCAL_ENGINE["engine"].generate([prompt], sp)
        raw_text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        return _enforce_output_safety(raw_text), "local_vllm"

    if backend == "local_transformers":
        tok = _LOCAL_ENGINE["tokenizer"]
        mdl = _LOCAL_ENGINE["engine"]
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
        if hasattr(mdl, "device"):
            inputs = {k: v.to(mdl.device) for k, v in inputs.items()}
        out_ids = mdl.generate(
            **inputs,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            max_new_tokens=sampling["max_new_tokens"],
        )
        prompt_len = inputs["input_ids"].shape[-1]
        raw_text = tok.decode(out_ids[0][prompt_len:], skip_special_tokens=False)
        return _enforce_output_safety(raw_text), "local_transformers"

    return None, None


def _generate_completion(prompt: str, infer_meta: dict[str, Any], max_tokens: int) -> tuple[str, str, dict[str, Any]]:
    _enforce_prompt_safety(prompt)
    sampling = _canonical_sampling_params(max_tokens)

    try:
        upstream_text = _try_upstream_vllm(prompt, sampling)
        if upstream_text is not None:
            return upstream_text, "upstream_vllm", sampling
    except HTTPException:
        raise
    except Exception:
        pass

    local_text, local_backend = _try_local_model(prompt, sampling)
    if local_text is not None and local_backend is not None:
        return local_text, local_backend, sampling

    mock_mod = _load_mock_module()
    mock_payload = dict(infer_meta)
    mock_payload["prompt"] = prompt
    mock_res = mock_mod.run_mock_cellgemma(mock_payload)
    completion_text = _enforce_output_safety(str(mock_res.get("completion_text") or ""))
    return completion_text, "cpu_mock_fallback", sampling


def _resolve_infer_prompt(req: InferRequest) -> tuple[str, str, str]:
    cell_state = (req.cell_state_id or req.cell_state or "Disease_Baseline").strip()
    pert_name = (req.perturbation_name or req.pert_id or req.gene_symbol or "CANDIDATE").strip()
    if req.prompt and req.prompt.strip():
        return _enforce_prompt_safety(req.prompt), cell_state, pert_name

    gene = (req.gene_symbol or "KRAS").strip().upper()
    src_genes = " ".join(req.cell_sentence_genes) if req.cell_sentence_genes else f"{gene} GAPDH ACTB"
    lines = [
        f"CellState: {cell_state}",
        f"PerturbationType: {req.perturbation_type}",
        f"Perturbation: {pert_name}",
        f"Dose_uM: {req.dose_um:.3f}",
    ]
    if req.smiles:
        lines.append(f"SMILES: {req.smiles}")
    lines.extend([f"Source: {src_genes}", "Mean Global prediction: GAPDH ACTB B2M", "Target:"])
    return _enforce_prompt_safety("\n".join(lines)), cell_state, pert_name


@app.get("/health")
def health() -> dict[str, Any]:
    upstream = os.getenv("CELLGEMMA_VLLM_UPSTREAM_URL", "").strip()
    mode = "upstream_vllm" if upstream else (_LOCAL_ENGINE["backend"] or "cpu_mock_fallback")
    return {
        "status": "ok",
        "service": "cellgemma-vllm",
        "model_id": MODEL_ID,
        "mode": mode,
        "chat_template_disabled": True,
        "enforced_sampling": _canonical_sampling_params(),
        "forbidden_tags": ["<|think|>", "<start_of_turn>", "<end_of_turn>"],
        "loaded_decoders": sorted(_DECODER_CACHE.keys()),
    }


@app.post("/v1/completions")
def v1_completions(req: CompletionRequest) -> dict[str, Any]:
    requested_tokens = min(req.max_tokens, req.max_new_tokens, MAX_NEW_TOKENS_CAP)
    completion_text, backend_mode, sampling = _generate_completion(
        req.prompt,
        {"prompt": req.prompt, "decoder": "tahoe"},
        max_tokens=requested_tokens,
    )
    prompt_tokens = len(req.prompt.split())
    completion_tokens = len(completion_text.split())
    return {
        "id": f"cmpl-cellgemma-{_seed_int(req.prompt) % 1000000:06d}",
        "object": "text_completion",
        "model": req.model or MODEL_ID,
        "backend_mode": backend_mode,
        "chat_template_disabled": True,
        "sampling_params": sampling,
        "choices": [
            {
                "index": 0,
                "text": completion_text,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@app.post("/infer")
def infer(req: InferRequest) -> dict[str, Any]:
    prompt, cell_state, pert_name = _resolve_infer_prompt(req)
    completion_text, backend_mode, sampling = _generate_completion(
        prompt,
        {
            "prompt": prompt,
            "perturbation_type": req.perturbation_type,
            "perturbation_name": pert_name,
            "smiles": req.smiles,
            "dose_um": req.dose_um,
            "decoder": req.decoder,
            "top_k_genes": req.top_k_genes,
            "cell_state": cell_state,
        },
        max_tokens=req.max_new_tokens,
    )
    decoder = _get_decoder(req.decoder)
    decoded = decoder.decode(
        completion_text,
        cell_state=cell_state,
        target_gene=req.gene_symbol,
    )
    return {
        "model_id": MODEL_ID,
        "backend_mode": backend_mode,
        "decoder": decoded["decoder"],
        "weights_source": decoded["weights_source"],
        "cell_state": cell_state,
        "completion_text": completion_text,
        "residual_tokens": decoded["residual_tokens"],
        "residual_genes": decoded["residual_genes"],
        "predicted_lfc": decoded["predicted_lfc"],
        "target_gene_lfc": decoded["target_gene_lfc"],
        "top_residual_genes": decoded["predicted_lfc"],
        "disease_reversal_score": decoded["disease_reversal_score"],
        "stress_genes_lfc": decoded["stress_genes_lfc"],
        "stress_flag": decoded["stress_flag"],
        "warnings": decoded["warnings"],
        "safety_flags": decoded["safety_flags"],
        "sampling_params": sampling,
        "chat_template_disabled": True,
    }


@app.post("/admin/unload")
def admin_unload() -> dict[str, Any]:
    """Clear cached decoders/models and release CUDA cache if torch was loaded."""
    cleared_decoders = len(_DECODER_CACHE)
    _DECODER_CACHE.clear()
    was_model_loaded = _LOCAL_ENGINE["engine"] is not None
    _LOCAL_ENGINE["engine"] = None
    _LOCAL_ENGINE["tokenizer"] = None
    _LOCAL_ENGINE["backend"] = None
    gc.collect()

    cuda_cleared = False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
                if hasattr(torch_mod.cuda, "ipc_collect"):
                    torch_mod.cuda.ipc_collect()
                cuda_cleared = True
        except Exception:
            pass

    return {
        "status": "unloaded",
        "service": "cellgemma-vllm",
        "cleared_decoders": cleared_decoders,
        "model_unloaded": was_model_loaded,
        "cuda_cache_cleared": cuda_cleared,
    }
