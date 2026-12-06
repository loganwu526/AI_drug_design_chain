"""Production synchronous FastAPI worker for ADMET-AI (41+ endpoints) + TxGemma (:8003).

Lazily imports ``admet_ai`` (isolating ``chemprop>=2.2``) and ``TxGemma``
(``txgemma-9b`` BF16 on Spark / ``txgemma-2b`` 4-bit on RTX 12-16GB), always
building the Adapter 4 Therapeutics Data Commons (TDC) prompt and gracefully
falling back to ``mock_server.run_mock_admet_txgemma`` when heavy ML deps or
local model weights are unavailable.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TXGEMMA_MODEL = os.getenv("TXGEMMA_MODEL", "txgemma-9b").strip()
PRECISION = os.getenv("PRECISION", "bf16").strip()
QUANTIZATION = os.getenv("QUANTIZATION", "none").strip()

app = FastAPI(title="ADMET-AI + TxGemma Production Worker", version="2.0.0")

_MODEL_STATE: dict[str, Any] = {
    "admet_model": None,
    "admet_attempted": False,
    "txgemma_model": None,
    "txgemma_tokenizer": None,
    "txgemma_attempted": False,
}


def _load_mock_module() -> Any:
    mod_name = "admet_txgemma_mock_server_fallback"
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


def _build_tdc_prompt(smiles: str, endpoints: dict[str, Any]) -> str:
    try:
        from libs.adapters.adapter4_docking_admet_retro import build_txgemma_tdc_prompt

        return build_txgemma_tdc_prompt(smiles=smiles, endpoints=endpoints)
    except Exception:
        ep = endpoints or {}
        return (
            "Instructions: Evaluate small-molecule ADME-Tox liability using TDC endpoints.\n"
            f"Context: Drug SMILES={smiles}\n"
            f"Endpoints: ESOL_LogS={float(ep.get('esol_logs', -3.0)):.2f}, "
            f"HIA={float(ep.get('hia_prob', 0.5)):.3f}, "
            f"BBB={float(ep.get('bbb_prob', 0.0)):.3f}, "
            f"hERG={float(ep.get('herg_prob', 0.0)):.3f}, "
            f"DILI={float(ep.get('dili_prob', 0.0)):.3f}, "
            f"AMES={float(ep.get('ames_prob', 0.0)):.3f}, "
            f"CYP3A4_Inhib={float(ep.get('cyp3a4_inhib_prob', 0.0)):.3f}.\n"
            "Question: Summarize primary safety liabilities, metabolic clearance flags, and medicinal chemistry optimization advice.\n"
            "Answer:"
        )


def _check_admet_ai_importable() -> bool:
    return importlib.util.find_spec("admet_ai") is not None


def _get_admet_ai_model() -> Any | None:
    if _MODEL_STATE["admet_model"] is not None:
        return _MODEL_STATE["admet_model"]
    if _MODEL_STATE["admet_attempted"]:
        return None
    _MODEL_STATE["admet_attempted"] = True
    if os.getenv("ADMET_ENABLE_LOCAL_MODEL", "1") != "1":
        return None
    try:
        from admet_ai import ADMETModel  # type: ignore

        _MODEL_STATE["admet_model"] = ADMETModel()
        return _MODEL_STATE["admet_model"]
    except Exception:
        return None


def _resolve_txgemma_repo_id(model_name: str) -> str:
    custom = os.getenv("TXGEMMA_MODEL_PATH", "").strip()
    if custom:
        return custom
    normalized = (model_name or "txgemma-9b").strip().lower()
    if "2b" in normalized:
        return "google/txgemma-2b-predict"
    if "27b" in normalized:
        return "google/txgemma-27b-predict"
    return "google/txgemma-9b-predict"


def _get_txgemma_pipeline() -> tuple[Any | None, Any | None]:
    if _MODEL_STATE["txgemma_model"] is not None and _MODEL_STATE["txgemma_tokenizer"] is not None:
        return _MODEL_STATE["txgemma_model"], _MODEL_STATE["txgemma_tokenizer"]
    if _MODEL_STATE["txgemma_attempted"]:
        return None, None
    _MODEL_STATE["txgemma_attempted"] = True
    if os.getenv("TXGEMMA_ENABLE_LOCAL_MODEL", "0") != "1":
        return None, None

    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        model_id = _resolve_txgemma_repo_id(TXGEMMA_MODEL)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        kwargs: dict[str, Any] = {"local_files_only": True, "device_map": "auto"}
        if QUANTIZATION.lower() in {"4bit", "nf4", "bitsandbytes"}:
            from transformers import BitsAndBytesConfig  # type: ignore

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if PRECISION.lower() == "bf16" else torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16 if PRECISION.lower() in {"bf16", "bfloat16"} else torch.float16

        mdl = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        _MODEL_STATE["txgemma_model"] = mdl
        _MODEL_STATE["txgemma_tokenizer"] = tok
        return mdl, tok
    except Exception:
        return None, None


def _compute_endpoints_with_admet_ai(smiles: str, mock_mod: Any) -> tuple[dict[str, Any], str]:
    base_endpoints = dict(mock_mod._compute_41_endpoints(smiles))
    admet_model = _get_admet_ai_model()
    if admet_model is None or not smiles:
        return base_endpoints, "rdkit_mock_fallback"

    try:
        preds = admet_model.predict(smiles=smiles)
        if isinstance(preds, dict):
            key_map = {
                "hERG": "herg_prob",
                "DILI": "dili_prob",
                "AMES": "ames_prob",
                "ClinTox": "clintox_prob",
                "BBB_Martins": "bbb_prob",
                "HIA_Hou": "hia_prob",
                "Bioavailability_Ma": "bioavailability_f20",
                "Pgp_Broccatelli": "pgp_inhib_prob",
                "CYP1A2_Veith": "cyp1a2_inhib_prob",
                "CYP2C9_Veith": "cyp2c9_inhib_prob",
                "CYP2C19_Veith": "cyp2c19_inhib_prob",
                "CYP2D6_Veith": "cyp2d6_inhib_prob",
                "CYP3A4_Veith": "cyp3a4_inhib_prob",
                "CYP2C9_Substrate_CarbonMangels": "cyp2c9_substrate_prob",
                "CYP2D6_Substrate_CarbonMangels": "cyp2d6_substrate_prob",
                "CYP3A4_Substrate_CarbonMangels": "cyp3a4_substrate_prob",
                "Solubility_AqSolDB": "esol_logs",
            }
            for src_key, dst_key in key_map.items():
                if src_key in preds and preds[src_key] is not None:
                    base_endpoints[dst_key] = round(float(preds[src_key]), 4)
            return base_endpoints, "admet_ai"
    except Exception:
        pass
    return base_endpoints, "rdkit_mock_fallback"


def _run_txgemma_rationale(mol_id: str, prompt: str, endpoints: dict[str, Any], mock_mod: Any) -> tuple[str, str]:
    mdl, tok = _get_txgemma_pipeline()
    if mdl is not None and tok is not None:
        try:
            inputs = tok(prompt, return_tensors="pt")
            if hasattr(mdl, "device"):
                inputs = {k: v.to(mdl.device) for k, v in inputs.items()}
            out_ids = mdl.generate(**inputs, max_new_tokens=256, do_sample=False)
            prompt_len = inputs["input_ids"].shape[-1]
            decoded = tok.decode(out_ids[0][prompt_len:], skip_special_tokens=True).strip()
            if decoded:
                return f"TxGemma-TDC ({TXGEMMA_MODEL}) assessment for {mol_id}: {decoded}", "txgemma_local"
        except Exception:
            pass
    return mock_mod._build_rationale(mol_id, endpoints), "txgemma_mock_fallback"


class AdmetPredictRequest(BaseModel):
    mol_id: str = "MOL-1"
    smiles: str = ""
    txgemma_prompt: str = ""
    items: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health() -> dict[str, Any]:
    admet_loaded = _MODEL_STATE["admet_model"] is not None
    tx_loaded = _MODEL_STATE["txgemma_model"] is not None
    return {
        "status": "ok",
        "service": "admet-txgemma-worker",
        "txgemma_model": TXGEMMA_MODEL,
        "precision": PRECISION,
        "quantization": QUANTIZATION,
        "admet_ai_importable": _check_admet_ai_importable(),
        "admet_ai_loaded": admet_loaded,
        "txgemma_loaded": tx_loaded,
        "mode": "real_gpu" if (admet_loaded or tx_loaded) else "cpu_mock_fallback",
    }


@app.post("/predict")
def predict(req: AdmetPredictRequest) -> dict[str, Any]:
    mock_mod = _load_mock_module()
    items = list(req.items or [])
    if not items:
        items = [
            {
                "mol_id": req.mol_id or "MOL-1",
                "smiles": req.smiles or "",
                "txgemma_prompt": req.txgemma_prompt or "",
            }
        ]

    results: list[dict[str, Any]] = []
    admet_backend = "rdkit_mock_fallback"
    tx_backend = "txgemma_mock_fallback"

    for idx, it in enumerate(items):
        mol_id = str(it.get("mol_id") or f"MOL-{idx + 1}")
        smiles = str(it.get("smiles") or "").strip()
        endpoints, admet_backend = _compute_endpoints_with_admet_ai(smiles, mock_mod)
        tdc_prompt = str(it.get("txgemma_prompt") or req.txgemma_prompt or "").strip()
        if not tdc_prompt:
            tdc_prompt = _build_tdc_prompt(smiles, endpoints)
        rationale, tx_backend = _run_txgemma_rationale(mol_id, tdc_prompt, endpoints, mock_mod)
        results.append(
            {
                "mol_id": mol_id,
                "smiles": smiles,
                "endpoint_count": len(endpoints),
                "admet_endpoints": endpoints,
                "txgemma_prompt": tdc_prompt,
                "txgemma_rationale": rationale,
            }
        )

    first = results[0] if results else {}
    return {
        "service": "admet-txgemma-worker",
        "mode": f"{admet_backend}+{tx_backend}",
        "txgemma_model": TXGEMMA_MODEL,
        "rdkit_available": bool(getattr(mock_mod, "_RDKIT_AVAILABLE", False)),
        "results": results,
        "mol_id": first.get("mol_id"),
        "smiles": first.get("smiles"),
        "admet_endpoints": first.get("admet_endpoints", {}),
        "txgemma_prompt": first.get("txgemma_prompt", ""),
        "txgemma_rationale": first.get("txgemma_rationale", ""),
    }


@app.post("/admin/unload")
def admin_unload() -> dict[str, Any]:
    """Unload ADMET-AI and TxGemma models and clear CUDA cache if loaded."""
    unloaded_admet = _MODEL_STATE["admet_model"] is not None
    unloaded_tx = _MODEL_STATE["txgemma_model"] is not None
    _MODEL_STATE["admet_model"] = None
    _MODEL_STATE["admet_attempted"] = False
    _MODEL_STATE["txgemma_model"] = None
    _MODEL_STATE["txgemma_tokenizer"] = None
    _MODEL_STATE["txgemma_attempted"] = False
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
        "service": "admet-txgemma-worker",
        "unloaded_admet_ai": unloaded_admet,
        "unloaded_txgemma": unloaded_tx,
        "cuda_cache_cleared": cuda_cleared,
    }
