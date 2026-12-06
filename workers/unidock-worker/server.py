"""Production synchronous FastAPI worker for Uni-Dock GPU docking (:8002)."""

from __future__ import annotations

import gc
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
_VALID_SEARCH_MODES = frozenset({"fast", "balance", "detail", "exhaustive"})
_SAFE_PDB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_RECEPTOR_CACHE: dict[str, dict[str, Any]] = {}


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


prep_pipeline = _load_local_module("unidock_worker_prep_pipeline", "prep_pipeline.py")
mock_server = _load_local_module("unidock_worker_mock_server", "mock_server.py")


def _hardware_profile() -> str:
    return os.getenv("HARDWARE_PROFILE", "phase1-mock").strip().lower() or "phase1-mock"


def _max_batch_size() -> int:
    raw = os.getenv("MAX_BATCH_SIZE", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 10000 if _hardware_profile() == "spark" else 2000


def _default_search_mode() -> str:
    raw = os.getenv("SEARCH_MODE", "").strip().lower()
    if raw in _VALID_SEARCH_MODES:
        return raw
    return "balance" if _hardware_profile() == "spark" else "fast"


def _find_docking_cli() -> tuple[str | None, str | None]:
    for name in ("unidock", "unidock2"):
        found = shutil.which(name)
        if found:
            return found, "unidock"
    vina = shutil.which("vina")
    if vina:
        return vina, "vina"
    return None, None


def _resolve_local_pdb(pdb_id: str | None) -> str | None:
    cleaned = (pdb_id or "").strip().upper()
    if not cleaned or not _SAFE_PDB_ID_RE.fullmatch(cleaned):
        return None
    refdata_dir = Path(os.getenv("REFDATA_DIR", "/data/refdata"))
    candidates = [
        refdata_dir / "pdb" / f"{cleaned}.pdb",
        _HERE.parents[1] / "services" / "docking-studio" / "data" / "targets" / f"{cleaned}.pdb",
    ]
    for path in candidates:
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return None


def _run_real_unidock_cli(
    cli_path: str,
    cli_kind: str,
    receptor_pdbqt: str,
    prepared_ligands: list[dict[str, Any]],
    center: tuple[float, float, float],
    box_size: tuple[float, float, float],
    search_mode: str,
) -> dict[str, float]:
    """Execute real Uni-Dock or Vina CLI in a temporary workspace; return {mol_id: kcal}."""
    scores: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="unidock_run_") as tmp_dir:
        tmp = Path(tmp_dir)
        rec_path = tmp / "receptor.pdbqt"
        rec_path.write_text(receptor_pdbqt, encoding="utf-8")
        out_dir = tmp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        ligand_files: list[tuple[str, Path]] = []
        for lig in prepared_ligands:
            sdf = lig.get("sdf_block") or ""
            if not sdf.strip():
                continue
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", lig["mol_id"]).strip("._") or "lig"
            lig_path = tmp / f"{safe_id}.sdf"
            lig_path.write_text(sdf, encoding="utf-8")
            ligand_files.append((lig["mol_id"], lig_path))

        if not ligand_files:
            return {}

        if cli_kind == "unidock":
            idx_file = tmp / "ligands.txt"
            idx_file.write_text("\n".join(str(p) for _, p in ligand_files) + "\n", encoding="utf-8")
            ud_mode = "detail" if search_mode == "exhaustive" else search_mode
            cmd = [
                cli_path,
                "--receptor", str(rec_path),
                "--ligand_index", str(idx_file),
                "--dir", str(out_dir),
                "--center_x", str(center[0]),
                "--center_y", str(center[1]),
                "--center_z", str(center[2]),
                "--size_x", str(box_size[0]),
                "--size_y", str(box_size[1]),
                "--size_z", str(box_size[2]),
                "--search_mode", ud_mode,
                "--num_modes", "1",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
            if proc.returncode != 0:
                return {}
            for mol_id, lig_path in ligand_files:
                out_sdf = out_dir / f"{lig_path.stem}_out.sdf"
                out_pdbqt = out_dir / f"{lig_path.stem}_out.pdbqt"
                text = ""
                if out_sdf.is_file():
                    text = out_sdf.read_text(encoding="utf-8", errors="replace")
                elif out_pdbqt.is_file():
                    text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"(?:REMARK VINA RESULT:|ENERGY=|docking_score>)\s*(-?\d+\.\d+)", text)
                if m:
                    scores[mol_id] = round(float(m.group(1)), 3)
        elif cli_kind == "vina":
            exhaustiveness = {"fast": "4", "balance": "8", "detail": "16", "exhaustive": "24"}.get(search_mode, "8")
            for mol_id, lig_path in ligand_files[:20]:
                out_pdbqt = out_dir / f"{lig_path.stem}_out.pdbqt"
                cmd = [
                    cli_path,
                    "--receptor", str(rec_path),
                    "--ligand", str(lig_path),
                    "--center_x", str(center[0]),
                    "--center_y", str(center[1]),
                    "--center_z", str(center[2]),
                    "--size_x", str(box_size[0]),
                    "--size_y", str(box_size[1]),
                    "--size_z", str(box_size[2]),
                    "--exhaustiveness", exhaustiveness,
                    "--num_modes", "1",
                    "--out", str(out_pdbqt),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
                if proc.returncode == 0 and out_pdbqt.is_file():
                    text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
                    m = re.search(r"REMARK VINA RESULT:\s*(-?\d+\.\d+)", text)
                    if m:
                        scores[mol_id] = round(float(m.group(1)), 3)
    return scores


class UniDockScreenRequest(BaseModel):
    run_id: str = ""
    target_name: str | None = None
    target_id: str | None = None
    pdb_id: str = "6OIM"
    pdb_content: str | None = None
    receptor_pdbqt: str | None = None
    receptor_pdbqt_path: str | None = None
    chains: list[str] | None = None
    covalent_residue: str | None = None
    center: list[float] | None = None
    pocket_center: list[float] | None = None
    box_size: list[float] = Field(default_factory=lambda: [22.0, 22.0, 22.0])
    candidates: list[dict[str, Any] | str] = Field(default_factory=list)
    compounds: list[dict[str, Any] | str] = Field(default_factory=list)
    ligands: list[dict[str, Any] | str] = Field(default_factory=list)
    smiles_list: list[str] = Field(default_factory=list)
    consensus_pockets: list[dict[str, Any]] = Field(default_factory=list)
    ph: float = 7.4
    search_mode: str | None = None
    top_k: int | None = None


app = FastAPI(title="Uni-Dock GPU Screening Worker", version="2.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    cli_path, cli_kind = _find_docking_cli()
    caps = prep_pipeline.probe_prep_capabilities()
    if cli_kind == "unidock":
        mode = "gpu_unidock"
    elif cli_kind == "vina":
        mode = "cpu_vina"
    else:
        mode = "rdkit_mock_fallback"
    return {
        "status": "ok",
        "service": "unidock-worker",
        "mode": mode,
        "hardware_profile": _hardware_profile(),
        "max_batch_size": _max_batch_size(),
        "search_mode": _default_search_mode(),
        "unidock_cli_available": cli_kind == "unidock",
        "vina_cli_available": cli_kind == "vina",
        "cli_path": cli_path,
        **caps,
    }


@app.post("/screen")
def screen(req: UniDockScreenRequest) -> dict[str, Any]:
    max_batch = _max_batch_size()
    search_mode = (req.search_mode or _default_search_mode()).strip().lower()
    if search_mode not in _VALID_SEARCH_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid search_mode '{search_mode}'. Allowed: {sorted(_VALID_SEARCH_MODES)}",
        )

    raw_candidates: list[dict[str, Any] | str] = []
    if req.candidates:
        raw_candidates = list(req.candidates)
    elif req.compounds:
        raw_candidates = list(req.compounds)
    elif req.ligands:
        raw_candidates = list(req.ligands)
    elif req.smiles_list:
        raw_candidates = [{"mol_id": f"LIG-{i + 1}", "smiles": s} for i, s in enumerate(req.smiles_list)]

    if len(raw_candidates) > max_batch:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(raw_candidates)} exceeds MAX_BATCH_SIZE={max_batch} for profile '{_hardware_profile()}'",
        )

    try:
        prepared_ligands = prep_pipeline.prepare_ligands_for_unidock(raw_candidates, ph=req.ph)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prep_by_id = {item["mol_id"]: item for item in prepared_ligands}
    explicit_center = req.center or req.pocket_center
    pockets = list(req.consensus_pockets or [])
    receptor_pdbqt = (req.receptor_pdbqt or "").strip()
    receptor_prep_info: dict[str, Any] | None = None

    if not receptor_pdbqt and req.receptor_pdbqt_path:
        rec_path = Path(req.receptor_pdbqt_path)
        if rec_path.is_file():
            receptor_pdbqt = rec_path.read_text(encoding="utf-8", errors="replace")

    pdb_text = req.pdb_content if (req.pdb_content and req.pdb_content.strip()) else _resolve_local_pdb(req.pdb_id)
    if pdb_text and (not pockets or not receptor_pdbqt):
        try:
            receptor_prep_info = prep_pipeline.prepare_receptor_for_unidock(
                pdb_content=pdb_text,
                chains=req.chains,
                pocket_center=explicit_center,
            )
            if not receptor_pdbqt:
                receptor_pdbqt = receptor_prep_info.get("receptor_pdbqt", "")
            if not pockets:
                pockets = list(receptor_prep_info.get("consensus_pockets") or [])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    target_name = req.target_name or req.target_id or "KRAS-G12C"
    center_tuple = (
        (float(explicit_center[0]), float(explicit_center[1]), float(explicit_center[2]))
        if explicit_center and len(explicit_center) == 3
        else (
            tuple(float(v) for v in pockets[0]["center"])
            if pockets and len(pockets[0].get("center", [])) == 3
            else (12.4, -4.8, 18.2)
        )
    )
    box_tuple = (
        (float(req.box_size[0]), float(req.box_size[1]), float(req.box_size[2]))
        if len(req.box_size) == 3
        else (22.0, 22.0, 22.0)
    )

    cli_path, cli_kind = _find_docking_cli()
    cli_scores: dict[str, float] = {}
    execution_backend = "mock_fallback_with_rdkit_prep"
    if cli_path and cli_kind and receptor_pdbqt and any(lig.get("sdf_block") for lig in prepared_ligands):
        try:
            cli_scores = _run_real_unidock_cli(
                cli_path=cli_path,
                cli_kind=cli_kind,
                receptor_pdbqt=receptor_pdbqt,
                prepared_ligands=prepared_ligands,
                center=center_tuple,
                box_size=box_tuple,
                search_mode=search_mode,
            )
            if cli_scores:
                execution_backend = f"{cli_kind}_cli"
        except Exception:
            cli_scores = {}

    mock_payload = {
        "run_id": req.run_id,
        "target_name": target_name,
        "pdb_id": req.pdb_id,
        "covalent_residue": req.covalent_residue,
        "center": list(center_tuple),
        "box_size": list(box_tuple),
        "consensus_pockets": pockets,
        "candidates": [
            {
                "mol_id": lig["mol_id"],
                "smiles": lig["protonated_smiles_ph74"] or lig["canonical_smiles"],
            }
            for lig in prepared_ligands
        ],
    }
    base_res = mock_server.run_mock_unidock(mock_payload)

    enriched_results: list[dict[str, Any]] = []
    for row in base_res.get("results", []):
        mid = row["mol_id"]
        prep_item = prep_by_id.get(mid, {})
        real_score = cli_scores.get(mid)
        enriched_row = {
            **row,
            "canonical_smiles": prep_item.get("canonical_smiles", row.get("smiles", "")),
            "protonated_smiles_ph74": prep_item.get("protonated_smiles_ph74", row.get("protonated_smiles_ph74", "")),
            "has_3d_conformer": bool(prep_item.get("sdf_block")),
            "prep_backend": prep_item.get("prep_backend", "mock"),
            "unidock_kcal": real_score if real_score is not None else row["unidock_kcal"],
            "scoring_backend": cli_kind if real_score is not None else "mock_unidock",
        }
        enriched_results.append(enriched_row)

    enriched_results.sort(key=lambda r: float(r["unidock_kcal"]))
    if req.top_k is not None and req.top_k > 0:
        enriched_results = enriched_results[: req.top_k]

    return {
        "run_id": req.run_id,
        "target_name": target_name,
        "pdb_id": req.pdb_id,
        "covalent_residue": req.covalent_residue,
        "search_mode": search_mode,
        "max_batch_size": max_batch,
        "execution_backend": execution_backend,
        "receptor_prep_backend": receptor_prep_info["prep_backend"] if receptor_prep_info else "none",
        "consensus_pockets": base_res.get("consensus_pockets", pockets),
        "results": enriched_results,
    }


@app.post("/admin/unload")
def admin_unload() -> dict[str, Any]:
    _RECEPTOR_CACHE.clear()
    gc.collect()
    cuda_cleared = False
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            cuda_cleared = True
    except Exception:
        pass
    return {
        "status": "unloaded",
        "service": "unidock-worker",
        "cuda_cache_cleared": cuda_cleared,
    }
