from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from orchestrator.graph.workflow import get_workflow_engine
from orchestrator.tasks.gpu_lifecycle import GPULifecycleController

try:
    from celery import Celery

    CELERY_AVAILABLE = True
except ImportError:
    Celery = None
    CELERY_AVAILABLE = False

REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
HARDWARE_PROFILE = os.environ.get("HARDWARE_PROFILE", "phase1-mock")

_EXECUTOR = ThreadPoolExecutor(
    max_workers=1 if HARDWARE_PROFILE == "rtx16g" else 4,
    thread_name_prefix="chain-task",
)
_TASK_LOCK = threading.RLock()
_LOCAL_TASKS: dict[str, dict[str, Any]] = {}

if CELERY_AVAILABLE and Celery is not None:
    celery_app = Celery(
        "ai_drug_design_chain",
        broker=REDIS_URL,
        backend=REDIS_URL,
    )
    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        worker_concurrency=1 if HARDWARE_PROFILE == "rtx16g" else 4,
        worker_prefetch_multiplier=1,
    )
else:
    celery_app = None


def _execute_run_job(task_id: str, params: dict[str, Any]) -> dict[str, Any]:
    with _TASK_LOCK:
        _LOCAL_TASKS[task_id]["status"] = "RUNNING"
    controller = GPULifecycleController(hardware_profile=params.get("hardware_profile", HARDWARE_PROFILE))
    controller.acquire_worker("orchestrator-pipeline")
    try:
        engine = get_workflow_engine()
        result = engine.start_run(**params)
        with _TASK_LOCK:
            _LOCAL_TASKS[task_id]["status"] = "SUCCESS"
            _LOCAL_TASKS[task_id]["result"] = result
        return result
    except Exception as exc:
        with _TASK_LOCK:
            _LOCAL_TASKS[task_id]["status"] = "FAILURE"
            _LOCAL_TASKS[task_id]["error"] = str(exc)
        raise
    finally:
        controller.release_worker("orchestrator-pipeline")


def submit_chain_run_task(params: dict[str, Any]) -> dict[str, Any]:
    """Submit a pipeline run asynchronously via Celery if available, else ThreadPoolExecutor."""
    task_id = f"task_{uuid.uuid4().hex[:12]}"
    with _TASK_LOCK:
        _LOCAL_TASKS[task_id] = {
            "task_id": task_id,
            "backend": "celery" if (CELERY_AVAILABLE and os.environ.get("USE_CELERY_BROKER") == "1") else "threadpool",
            "status": "PENDING",
            "result": None,
            "error": None,
        }
    future: Future[dict[str, Any]] = _EXECUTOR.submit(_execute_run_job, task_id, params)
    with _TASK_LOCK:
        _LOCAL_TASKS[task_id]["_future"] = future
    return {
        "task_id": task_id,
        "backend": _LOCAL_TASKS[task_id]["backend"],
        "status": _LOCAL_TASKS[task_id]["status"],
    }


def get_task_status(task_id: str) -> dict[str, Any]:
    with _TASK_LOCK:
        entry = _LOCAL_TASKS.get(task_id)
        if not entry:
            raise KeyError(f"Task not found: {task_id}")
        return {
            "task_id": entry["task_id"],
            "backend": entry["backend"],
            "status": entry["status"],
            "error": entry["error"],
            "run_id": entry["result"]["run_id"] if isinstance(entry.get("result"), dict) else None,
        }
