"""Zero-GPU Phase 1 mock worker loaders for in-process orchestrator execution."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

_WORKERS_ROOT = Path(__file__).resolve().parent
_LOADED_MODULES: dict[str, ModuleType] = {}


def load_worker_module(worker_dir_name: str) -> ModuleType:
    """Dynamically load a hyphenated worker's mock_server.py module."""
    if worker_dir_name in _LOADED_MODULES:
        return _LOADED_MODULES[worker_dir_name]

    module_path = _WORKERS_ROOT / worker_dir_name / "mock_server.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Mock worker module not found: {module_path}")

    safe_name = f"workers_{worker_dir_name.replace('-', '_')}_mock_server"
    spec = importlib.util.spec_from_file_location(safe_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[safe_name] = mod
    spec.loader.exec_module(mod)
    _LOADED_MODULES[worker_dir_name] = mod
    return mod


def run_mock_cellgemma(payload: dict[str, Any]) -> dict[str, Any]:
    return load_worker_module("cellgemma-vllm").run_mock_cellgemma(payload)


def run_mock_boltz2(payload: dict[str, Any]) -> dict[str, Any]:
    return load_worker_module("boltz2-worker").run_mock_boltz2(payload)


def run_mock_unidock(payload: dict[str, Any]) -> dict[str, Any]:
    return load_worker_module("unidock-worker").run_mock_unidock(payload)


def run_mock_admet_txgemma(payload: dict[str, Any]) -> dict[str, Any]:
    return load_worker_module("admet-txgemma-worker").run_mock_admet_txgemma(payload)


def run_mock_aizynth(payload: dict[str, Any]) -> dict[str, Any]:
    return load_worker_module("aizynth-worker").run_mock_aizynth(payload)


__all__ = [
    "load_worker_module",
    "run_mock_admet_txgemma",
    "run_mock_aizynth",
    "run_mock_boltz2",
    "run_mock_cellgemma",
    "run_mock_unidock",
]
