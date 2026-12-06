"""Production synchronous CPU worker for SA Score + AiZynthFinder retrosynthesis (:8004).

Computes RDKit ``sascorer`` (flagging ``sa_warning=True`` when ``sa_score > 6.0``),
lazily imports ``aizynthfinder.aizynthfinder.AiZynthFinder``, enforces
``max_transforms <= 5`` and ``time_limit <= 60`` seconds, and gracefully falls
back to ``mock_server.run_mock_aizynth`` when AiZynthFinder or offline stock/policy
assets are absent.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
MAX_TRANSFORMS_CAP = 5
TIME_LIMIT_CAP_SEC = 60

app = FastAPI(title="AiZynthFinder CPU Production Worker", version="2.0.0")

_FINDER_CACHE: dict[str, Any] = {"finder": None, "config_path": None}


def _load_mock_module() -> Any:
    mod_name = "aizynth_mock_server_fallback"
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


def _default_config_path() -> Path:
    explicit = os.getenv("AIZYNTH_CONFIG_PATH", "").strip()
    if explicit:
        return Path(explicit)
    refdata_dir = Path(os.getenv("REFDATA_DIR", "/data/refdata"))
    return refdata_dir / "aizynth" / "config.yml"


def _aizynth_importable() -> bool:
    return importlib.util.find_spec("aizynthfinder") is not None


def _offline_stock_ready(config_path: Path) -> bool:
    if not config_path.exists():
        return False
    ref_az_dir = config_path.parent
    # Verify actual stock/model artifacts exist alongside config.yml
    has_stock = any(ref_az_dir.glob("*.hdf5")) or any(ref_az_dir.glob("*.csv*"))
    has_model = any(ref_az_dir.glob("*.onnx"))
    return has_stock and has_model


def _get_aizynth_finder(config_path: Path, stock_name: str, time_limit: int, max_transforms: int) -> Any | None:
    if not _aizynth_importable() or not _offline_stock_ready(config_path):
        return None
    try:
        from aizynthfinder.aizynthfinder import AiZynthFinder  # type: ignore

        finder = _FINDER_CACHE.get("finder")
        if finder is None or _FINDER_CACHE.get("config_path") != str(config_path):
            finder = AiZynthFinder(configfile=str(config_path))
            _FINDER_CACHE["finder"] = finder
            _FINDER_CACHE["config_path"] = str(config_path)

        finder.config.search.time_limit = time_limit
        finder.config.search.max_transforms = max_transforms
        if stock_name:
            finder.stock.select(stock_name)
        finder.expansion_policy.select("uspto")
        return finder
    except Exception:
        return None


class RetrosynthRequest(BaseModel):
    mol_id: str = "MOL-1"
    smiles: str = Field(..., min_length=1)
    time_limit: int = 60
    max_transforms: int = 5
    stock: str = "zinc"


def _clamp_limits(time_limit: int, max_transforms: int) -> tuple[int, int, bool]:
    eff_time = max(1, min(TIME_LIMIT_CAP_SEC, int(time_limit)))
    eff_transforms = max(1, min(MAX_TRANSFORMS_CAP, int(max_transforms)))
    clamped = (eff_time != int(time_limit)) or (eff_transforms != int(max_transforms))
    return eff_time, eff_transforms, clamped


@app.get("/health")
def health() -> dict[str, Any]:
    mock_mod = _load_mock_module()
    cfg_path = _default_config_path()
    az_importable = _aizynth_importable()
    stock_ready = _offline_stock_ready(cfg_path)
    return {
        "status": "ok",
        "service": "aizynth-worker",
        "mode": "aizynthfinder_cpu" if (az_importable and stock_ready) else "cpu_mock_fallback",
        "rdkit_available": bool(getattr(mock_mod, "_RDKIT_AVAILABLE", False)),
        "sascorer_available": getattr(mock_mod, "_SASCORER", None) is not None,
        "aizynthfinder_importable": az_importable,
        "offline_stock_ready": stock_ready,
        "config_path": str(cfg_path),
        "limits": {
            "max_transforms_cap": MAX_TRANSFORMS_CAP,
            "time_limit_cap_sec": TIME_LIMIT_CAP_SEC,
        },
    }


@app.post("/retrosynth")
def retrosynth(req: RetrosynthRequest) -> dict[str, Any]:
    mock_mod = _load_mock_module()
    smiles = req.smiles.strip()
    eff_time, eff_transforms, limits_clamped = _clamp_limits(req.time_limit, req.max_transforms)

    sa_score = float(mock_mod._compute_sa_score(smiles))
    sa_warning = sa_score > 6.0

    cfg_path = _default_config_path()
    finder = _get_aizynth_finder(cfg_path, req.stock, eff_time, eff_transforms)
    if finder is not None:
        t0 = time.monotonic()
        try:
            finder.target_smiles = smiles
            finder.tree_search()
            elapsed = time.monotonic() - t0
            finder.build_routes()
            stats = finder.extract_statistics()
            solved = bool(stats.get("is_solved", False))
            steps = min(eff_transforms, int(stats.get("number_of_steps", 0) or 0))
            timed_out = (elapsed >= eff_time) and not solved
            route_dict = finder.routes.dict_with_extra() if len(finder.routes) > 0 else {}
            return {
                "mol_id": req.mol_id,
                "smiles": smiles,
                "mode": "aizynthfinder_cpu",
                "sa_score": sa_score,
                "sa_warning": sa_warning,
                "aizynth_solved": solved,
                "aizynth_steps": steps,
                "timeout": timed_out,
                "elapsed_sec": round(elapsed, 3),
                "max_transforms_used": eff_transforms,
                "time_limit_used": eff_time,
                "limits_clamped": limits_clamped,
                "aizynth_route_json": {
                    "solved": solved,
                    "num_steps": steps,
                    "stock": req.stock,
                    "tree": route_dict,
                },
            }
        except Exception:
            pass

    mock_res = mock_mod.run_mock_aizynth(
        {
            "mol_id": req.mol_id,
            "smiles": smiles,
            "time_limit": eff_time,
            "max_transforms": eff_transforms,
            "stock": req.stock,
        }
    )
    mock_sa = float(mock_res.get("sa_score", sa_score))
    return {
        "mol_id": mock_res["mol_id"],
        "smiles": mock_res["smiles"],
        "mode": "cpu_mock_fallback",
        "sa_score": mock_sa,
        "sa_warning": mock_sa > 6.0,
        "aizynth_solved": bool(mock_res["aizynth_solved"]),
        "aizynth_steps": min(eff_transforms, int(mock_res["aizynth_steps"])),
        "timeout": False,
        "max_transforms_used": eff_transforms,
        "time_limit_used": eff_time,
        "limits_clamped": limits_clamped,
        "aizynth_route_json": mock_res["aizynth_route_json"],
    }
