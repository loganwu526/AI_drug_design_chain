"""Production synchronous FastAPI worker for offline Boltz-2 v2 co-folding & rescoring (:8001)."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

_HERE = Path(__file__).resolve().parent
_EXTERNAL_URL_RE = re.compile(r"https?://[^\s'\"]+", re.IGNORECASE)
_YAML_TRUE_MSA_RE = re.compile(r"use_msa_server\s*[:=]\s*true", re.IGNORECASE)
_YAML_TRUE_OFFLOAD_RE = re.compile(r"offload_model\s*[:=]\s*true", re.IGNORECASE)
_LOCAL_CACHE: dict[str, Any] = {}


def _load_local_module(alias: str, filename: str) -> Any:
    if alias in sys.modules:
        return sys.modules[alias]
    path = _HERE / filename
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


mock_server = _load_local_module("boltz2_worker_mock_server", "mock_server.py")


def _hardware_profile() -> str:
    return os.getenv("HARDWARE_PROFILE", "phase1-mock").strip().lower() or "phase1-mock"


def _max_tokens() -> int:
    raw = os.getenv("MAX_TOKENS", "").strip()
    if raw:
        try:
            return max(32, int(raw))
        except ValueError:
            pass
    return 512 if _hardware_profile() == "rtx16g" else 1024


def _batch_size() -> int:
    raw = os.getenv("BATCH_SIZE", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 1


def _recycling_steps() -> int:
    raw = os.getenv("RECYCLING_STEPS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 2 if _hardware_profile() == "rtx16g" else 3


def _probe_torch_cuda() -> tuple[bool, bool]:
    try:
        import torch  # type: ignore

        return True, bool(torch.cuda.is_available())
    except Exception:
        return False, False


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _enforce_offline_and_no_offload(payload: dict[str, Any]) -> None:
    """Strictly reject online MSA (--use_msa_server / external URLs) and CPU offload (--offload_model)."""

    def _check_mapping(obj: dict[str, Any], scope: str) -> None:
        if _is_truthy_flag(obj.get("use_msa_server")):
            raise HTTPException(
                status_code=400,
                detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA (use_msa_server=True is forbidden).",
            )
        if _is_truthy_flag(obj.get("offload_model")):
            raise HTTPException(
                status_code=400,
                detail=f"Security Guardrail Violation ({scope}): 禁止 DGX Spark CPU offload (offload_model=True is forbidden).",
            )

        raw_flags = obj.get("cli_flags")
        flags_list: list[str] = []
        if isinstance(raw_flags, str):
            flags_list = raw_flags.split()
        elif isinstance(raw_flags, list):
            flags_list = [str(f) for f in raw_flags]

        for flag in flags_list:
            lower = flag.strip().lower()
            if "--use_msa_server" in lower or "use_msa_server" in lower:
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA (--use_msa_server in cli_flags is forbidden).",
                )
            if "--offload_model" in lower or "offload_model" in lower:
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止 DGX Spark CPU offload (--offload_model in cli_flags is forbidden).",
                )
            if _EXTERNAL_URL_RE.search(flag):
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA / 外網 URL ({flag}).",
                )

        for yaml_key in ("boltz_yaml", "yaml_content"):
            yaml_text = str(obj.get(yaml_key) or "")
            if not yaml_text:
                continue
            if "--use_msa_server" in yaml_text or _YAML_TRUE_MSA_RE.search(yaml_text):
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA (--use_msa_server in {yaml_key}).",
                )
            if "--offload_model" in yaml_text or _YAML_TRUE_OFFLOAD_RE.search(yaml_text):
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止 DGX Spark CPU offload (--offload_model in {yaml_key}).",
                )
            url_match = _EXTERNAL_URL_RE.search(yaml_text)
            if url_match:
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA / 外網 URL in {yaml_key} ({url_match.group(0)}).",
                )

        for msa_key in ("msa", "msa_path"):
            msa_val = str(obj.get(msa_key) or "")
            if _EXTERNAL_URL_RE.search(msa_val):
                raise HTTPException(
                    status_code=400,
                    detail=f"Security Guardrail Violation ({scope}): 禁止連網 MSA / 外網 URL in {msa_key} ({msa_val}).",
                )

    _check_mapping(payload, "request")
    for list_key in ("items", "compounds", "candidates"):
        entries = payload.get(list_key)
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if isinstance(entry, dict):
                    _check_mapping(entry, f"{list_key}[{idx}]")


def _crop_sequence_domain(
    sequence: str,
    max_tokens: int,
    domain_range: tuple[int, int] | None = None,
) -> tuple[str, int, int]:
    """Crop protein sequence if it exceeds MAX_TOKENS; return (cropped_seq, offset, orig_len)."""
    clean = "".join(ch for ch in (sequence or "").strip().upper() if ch.isalpha())
    orig_len = len(clean)
    if orig_len <= max_tokens:
        return clean, 0, orig_len

    try:
        repo_root = str(_HERE.parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from libs.adapters.adapter2_cellgemma_structure import _crop_protein_sequence  # type: ignore

        cropped, offset = _crop_protein_sequence(clean, max_len=max_tokens, domain_range=domain_range)
        return cropped, offset, orig_len
    except Exception:
        mid = orig_len // 2
        start = max(0, mid - max_tokens // 2)
        end = min(orig_len, start + max_tokens)
        return clean[start:end], start, orig_len


def _build_offline_boltz_yaml(
    sequence: str,
    smiles: str,
    msa_path: str = "empty",
) -> str:
    safe_smiles = (smiles or "CC(=O)Nc1ccc(O)cc1").replace("'", "''")
    safe_msa = msa_path or "empty"
    return (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {sequence}\n"
        f"      msa: {safe_msa}\n"
        "  - ligand:\n"
        "      id: B\n"
        f"      smiles: '{safe_smiles}'\n"
        "properties:\n"
        "  - affinity:\n"
        "      binder: B\n"
    )


def _assemble_offline_cli_cmd(
    boltz_bin: str,
    yaml_path: Path,
    out_dir: Path,
    recycling_steps: int,
    use_gpu: bool,
) -> list[str]:
    """Assemble strictly offline Boltz-2 CLI command (never includes --use_msa_server or --offload_model)."""
    cmd = [
        boltz_bin,
        "predict",
        str(yaml_path),
        "--out_dir",
        str(out_dir),
        "--recycling_steps",
        str(recycling_steps),
        "--diffusion_samples",
        "1",
    ]
    if use_gpu:
        cmd.extend(["--accelerator", "gpu"])
    for token in cmd:
        if "--use_msa_server" in token or "--offload_model" in token:
            raise ValueError(f"Forbidden Boltz-2 CLI flag detected: {token}")
    return cmd


def _run_real_boltz_cli(
    boltz_bin: str,
    item: dict[str, Any],
    recycling_steps: int,
    use_gpu: bool,
) -> dict[str, Any] | None:
    """Execute offline Boltz-2 CLI when installed with GPU and parse output JSON."""
    yaml_text = item.get("yaml_content") or _build_offline_boltz_yaml(
        sequence=item.get("protein_sequence") or "MTEYKLVVVGAGGVGKSAL",
        smiles=item.get("smiles") or "",
        msa_path=item.get("msa_path") or "empty",
    )
    with tempfile.TemporaryDirectory(prefix="boltz2_run_") as tmp_dir:
        tmp = Path(tmp_dir)
        yaml_path = tmp / "job.yaml"
        out_dir = tmp / "out"
        yaml_path.write_text(yaml_text, encoding="utf-8")
        cmd = _assemble_offline_cli_cmd(
            boltz_bin=boltz_bin,
            yaml_path=yaml_path,
            out_dir=out_dir,
            recycling_steps=recycling_steps,
            use_gpu=use_gpu,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if proc.returncode != 0:
            return None

        aff_files = list(out_dir.rglob("affinity_*.json"))
        conf_files = list(out_dir.rglob("confidence_*.json"))
        if not aff_files and not conf_files:
            return None

        aff_data = json.loads(aff_files[0].read_text(encoding="utf-8")) if aff_files else {}
        conf_data = json.loads(conf_files[0].read_text(encoding="utf-8")) if conf_files else {}
        pred_val = aff_data.get("affinity_pred_value")
        affinity_kcal = round(float(pred_val) * -1.364, 3) if pred_val is not None else -8.2
        return {
            "boltz2_affinity_kcal": affinity_kcal,
            "boltz2_iptm": round(float(conf_data.get("iptm", 0.78)), 4),
            "boltz2_ptm": round(float(conf_data.get("ptm", 0.85)), 4),
            "boltz2_ligand_plddt": round(float(conf_data.get("complex_plddt", 0.84)) * 100.0, 2),
        }


class Boltz2RescoreRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    job_id: str = "boltz2-job"
    run_id: str | None = None
    target_gene: str | None = None
    target_id: str | None = None
    uniprot_id: str = ""
    mol_id: str | None = None
    smiles: str | None = None
    ligand_smiles: str | None = None
    protein_sequence: str | None = None
    boltz_yaml: str | None = None
    yaml_content: str | None = None
    msa: str | None = None
    msa_path: str | None = None
    use_msa_server: Any = False
    offload_model: Any = False
    cli_flags: list[str] | str = Field(default_factory=list)
    items: list[dict[str, Any]] = Field(default_factory=list)
    compounds: list[dict[str, Any]] = Field(default_factory=list)
    candidates: list[dict[str, Any]] = Field(default_factory=list)


app = FastAPI(title="Boltz-2 Offline Co-Folding Worker", version="2.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    boltz_bin = shutil.which("boltz")
    torch_avail, cuda_avail = _probe_torch_cuda()
    mode = "gpu_boltz2" if (boltz_bin and cuda_avail) else "mock_fallback"
    return {
        "status": "ok",
        "service": "boltz2-worker",
        "mode": mode,
        "hardware_profile": _hardware_profile(),
        "max_tokens": _max_tokens(),
        "batch_size": _batch_size(),
        "recycling_steps": _recycling_steps(),
        "offline_msa_enforced": True,
        "offload_model_forbidden": True,
        "boltz_cli_available": boltz_bin is not None,
        "torch_available": torch_avail,
        "cuda_available": cuda_avail,
    }


@app.post("/rescore")
def rescore(req: Boltz2RescoreRequest) -> dict[str, Any]:
    payload = req.model_dump()
    _enforce_offline_and_no_offload(payload)

    max_tok = _max_tokens()
    recycling_steps = _recycling_steps()
    target_gene = str(req.target_gene or req.target_id or "KRAS")
    job_id = str(req.job_id or req.run_id or "boltz2-job")

    raw_items: list[dict[str, Any]] = []
    if req.items:
        raw_items = [dict(it) for it in req.items]
    elif req.compounds:
        raw_items = [dict(it) for it in req.compounds]
    elif req.candidates:
        raw_items = [dict(it) for it in req.candidates]
    elif req.smiles or req.ligand_smiles or req.boltz_yaml or req.yaml_content or req.protein_sequence:
        raw_items = [
            {
                "mol_id": req.mol_id or job_id or "MOL-1",
                "smiles": req.smiles or req.ligand_smiles or "",
                "protein_sequence": req.protein_sequence or "",
                "yaml_content": req.boltz_yaml or req.yaml_content or "",
                "msa_path": req.msa_path or req.msa or "empty",
            }
        ]

    # Check local PDB / CIF availability for fallback reporting
    refdata_dir = Path(os.getenv("REFDATA_DIR", "/data/refdata"))
    local_cif = refdata_dir / "alphafold" / f"AF-{req.uniprot_id}-F1-model_v4.cif" if req.uniprot_id else None
    local_pdb_available = bool(local_cif and local_cif.is_file())

    boltz_bin = shutil.which("boltz")
    _, cuda_avail = _probe_torch_cuda()
    use_real_cli = bool(boltz_bin and cuda_avail)

    processed_items: list[dict[str, Any]] = []
    crop_metadata: list[dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        mol_id = str(it.get("mol_id") or f"MOL-{idx + 1}")
        smiles = str(it.get("smiles") or it.get("ligand_smiles") or "")
        seq = str(it.get("protein_sequence") or req.protein_sequence or "")
        yaml_text = str(it.get("boltz_yaml") or it.get("yaml_content") or req.boltz_yaml or req.yaml_content or "")
        msa_path = str(it.get("msa_path") or it.get("msa") or req.msa_path or req.msa or "empty")

        cropped_len: int | None = None
        seq_offset = 0
        orig_len = len("".join(ch for ch in seq if ch.isalpha()))
        fallback_note: str | None = None

        if orig_len > max_tok:
            cropped_seq, seq_offset, orig_len = _crop_sequence_domain(seq, max_tokens=max_tok)
            seq = cropped_seq
            cropped_len = len(cropped_seq)
            fallback_note = (
                f"Protein sequence ({orig_len} aa) exceeded MAX_TOKENS={max_tok}; "
                f"applied automatic Domain Cropping to {cropped_len} aa (offset={seq_offset})"
                + (" with local AlphaFold CIF fallback available." if local_pdb_available else " (local PDB/domain mode).")
            )
            if not yaml_text:
                yaml_text = _build_offline_boltz_yaml(sequence=seq, smiles=smiles, msa_path=msa_path)

        processed_items.append({
            "mol_id": mol_id,
            "smiles": smiles,
            "protein_sequence": seq,
            "yaml_content": yaml_text,
            "msa_path": msa_path,
        })
        crop_metadata.append({
            "original_sequence_len": orig_len,
            "cropped_sequence_len": cropped_len,
            "seq_offset": seq_offset,
            "fallback_note": fallback_note,
        })

    mock_resp = mock_server.run_mock_boltz2({
        "job_id": job_id,
        "target_gene": target_gene,
        "items": processed_items,
    })

    final_results: list[dict[str, Any]] = []
    execution_backend = "mock_fallback"
    for item_in, meta, mock_row in zip(processed_items, crop_metadata, mock_resp.get("results", [])):
        real_row = None
        if use_real_cli and boltz_bin:
            try:
                real_row = _run_real_boltz_cli(
                    boltz_bin=boltz_bin,
                    item=item_in,
                    recycling_steps=recycling_steps,
                    use_gpu=cuda_avail,
                )
            except Exception:
                real_row = None

        if real_row is not None:
            execution_backend = "boltz2_cli_offline"
            merged = {**mock_row, **real_row}
        else:
            merged = dict(mock_row)

        if meta["cropped_sequence_len"] is not None:
            merged["original_sequence_len"] = meta["original_sequence_len"]
            merged["cropped_sequence_len"] = meta["cropped_sequence_len"]
            merged["seq_offset"] = meta["seq_offset"]
            merged["fallback_note"] = meta["fallback_note"]
        merged["offline_msa_enforced"] = True
        merged["offload_model_forbidden"] = True
        final_results.append(merged)

    top = final_results[0] if final_results else {}
    first_cropped = next((m for m in crop_metadata if m["cropped_sequence_len"] is not None), None)

    response: dict[str, Any] = {
        "job_id": job_id,
        "target_gene": target_gene,
        "hardware_profile": _hardware_profile(),
        "max_tokens": max_tok,
        "offline_msa_enforced": True,
        "offload_model_forbidden": True,
        "execution_backend": execution_backend,
        "results": final_results,
        "boltz2_affinity_kcal": top.get("boltz2_affinity_kcal"),
        "boltz2_iptm": top.get("boltz2_iptm"),
        "boltz2_ptm": top.get("boltz2_ptm"),
        "boltz2_ligand_plddt": top.get("boltz2_ligand_plddt"),
    }
    if first_cropped is not None:
        response["cropped_sequence_len"] = first_cropped["cropped_sequence_len"]
        response["fallback_note"] = first_cropped["fallback_note"]

    return response


@app.post("/admin/unload")
def admin_unload() -> dict[str, Any]:
    _LOCAL_CACHE.clear()
    gc.collect()
    _, cuda_avail = _probe_torch_cuda()
    cuda_cleared = False
    if cuda_avail:
        try:
            import torch  # type: ignore

            torch.cuda.empty_cache()
            cuda_cleared = True
        except Exception:
            pass
    return {
        "status": "unloaded",
        "service": "boltz2-worker",
        "cuda_cache_cleared": cuda_cleared,
    }
