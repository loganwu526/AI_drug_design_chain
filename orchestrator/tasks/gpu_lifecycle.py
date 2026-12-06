from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

logger = logging.getLogger(__name__)

SPARK_RESIDENT_MEMORY_GB: dict[str, float] = {
    "cellgemma-vllm": 18.0,
    "admet-ai": 1.5,
    "system": 10.0,
}

SPARK_BATCH_MEMORY_GB: dict[str, float] = {
    "boltz2-worker": 45.0,
    "unidock-worker": 6.0,
    "admet-txgemma-worker": 20.0,
    "aizynth-worker": 4.0,
}

GPU_MANAGED_WORKERS: frozenset[str] = frozenset(
    {
        "cellgemma-vllm",
        "boltz2-worker",
        "unidock-worker",
        "admet-txgemma-worker",
    }
)

WORKER_CONTAINER_MAP: dict[str, dict[str, str]] = {
    "cellgemma-vllm": {"rtx16g": "chain-cellgemma-rtx16g", "spark": "chain-cellgemma-spark"},
    "boltz2-worker": {"rtx16g": "chain-boltz2-rtx16g", "spark": "chain-boltz2-spark"},
    "unidock-worker": {"rtx16g": "chain-unidock-rtx16g", "spark": "chain-unidock-spark"},
    "admet-txgemma-worker": {
        "rtx16g": "chain-admet-txgemma-rtx16g",
        "spark": "chain-admet-txgemma-spark",
    },
    "aizynth-worker": {"rtx16g": "chain-aizynth-rtx16g", "spark": "chain-aizynth-spark"},
}

WORKER_URL_ENV_DEFAULTS: dict[str, tuple[str, str]] = {
    "cellgemma-vllm": ("CELLGEMMA_URL", "http://cellgemma-vllm:8000"),
    "boltz2-worker": ("BOLTZ2_URL", "http://boltz2-worker:8001"),
    "unidock-worker": ("UNIDOCK_URL", "http://unidock-worker:8002"),
    "admet-txgemma-worker": ("ADMET_TXGEMMA_URL", "http://admet-txgemma-worker:8003"),
    "aizynth-worker": ("AIZYNTH_URL", "http://aizynth-worker:8004"),
}


def query_gpu_memory_gb() -> tuple[float, float]:
    """Query (total_gb, free_gb) via nvidia-smi. Returns (0.0, 0.0) on failure or no GPU."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return (0.0, 0.0)
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                total_mib = float(parts[0])
                free_mib = float(parts[1])
                return (round(total_mib / 1024.0, 3), round(free_mib / 1024.0, 3))
    except Exception:
        return (0.0, 0.0)
    return (0.0, 0.0)


def _normalize_docker_proxy_url(raw_host: str | None) -> str:
    host = (raw_host or "").strip()
    if not host:
        return "http://docker-socket-proxy:2375"
    if host.startswith("tcp://"):
        host = "http://" + host[len("tcp://") :]
    elif not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


@dataclass
class GPUStagePlan:
    hardware_profile: str
    active_worker: str
    concurrency: int
    memory_guard_gb: float
    offload_model_forbidden: bool
    requires_stop_and_start: bool
    min_free_vram_gb: float


class GPULifecycleController:
    """
    GPU lifecycle & memory guard controller differentiating dual hardware profiles:
      - spark (DGX Spark GB10 128GB unified memory, sm_121, forbid --offload_model, MEMORY_GUARD_GB=95)
      - rtx16g (Windows 11 WSL2 RTX 4070 SUPER 12GB / 4070 Ti Super 16GB, concurrency=1, dynamic Stop-and-Start)
      - phase1-mock (zero-GPU deterministic mock workers)
    """

    def __init__(
        self,
        hardware_profile: str = "phase1-mock",
        *,
        docker_control_enabled: bool | None = None,
        docker_proxy_url: str | None = None,
        http_client: Any | None = None,
        vram_probe: Callable[[], tuple[float, float]] | None = None,
        min_free_vram_gb: float | None = None,
        memory_guard_gb: float | None = None,
        poll_interval_sec: float = 0.5,
        vram_poll_attempts: int = 3,
        health_poll_attempts: int = 10,
    ) -> None:
        self.hardware_profile = hardware_profile
        self.memory_guard_gb = (
            float(memory_guard_gb)
            if memory_guard_gb is not None
            else float(os.environ.get("MEMORY_GUARD_GB", "95.0"))
        )
        self.min_free_vram_gb = (
            float(min_free_vram_gb)
            if min_free_vram_gb is not None
            else float(os.environ.get("RTX16G_MIN_FREE_VRAM_GB", "10.5"))
        )
        self.active_gpu_worker: str | None = None
        self.active_batch_workers: list[str] = []
        self.resident_memory_gb: dict[str, float] = dict(SPARK_RESIDENT_MEMORY_GB)
        self.batch_memory_gb: dict[str, float] = dict(SPARK_BATCH_MEMORY_GB)

        raw_docker_host = docker_proxy_url or os.environ.get("DOCKER_HOST", "")
        self.docker_proxy_url = _normalize_docker_proxy_url(raw_docker_host)
        if docker_control_enabled is not None:
            self.docker_control_enabled = bool(docker_control_enabled)
        else:
            env_flag = os.environ.get("DOCKER_CONTROL_ENABLED", "").strip().lower()
            if env_flag in {"1", "true", "yes", "on"}:
                self.docker_control_enabled = True
            elif env_flag in {"0", "false", "no", "off"}:
                self.docker_control_enabled = False
            else:
                self.docker_control_enabled = (
                    hardware_profile == "rtx16g"
                    and raw_docker_host.strip().startswith(("http://", "https://", "tcp://"))
                )

        self._http_client = http_client
        self._vram_probe = vram_probe or query_gpu_memory_gb
        self.poll_interval_sec = float(poll_interval_sec)
        self.vram_poll_attempts = max(1, int(vram_poll_attempts))
        self.health_poll_attempts = max(1, int(health_poll_attempts))

    def _get_worker_url(self, worker_name: str) -> str:
        env_key, default_url = WORKER_URL_ENV_DEFAULTS.get(
            worker_name, ("", f"http://{worker_name}:8000")
        )
        if env_key:
            return os.environ.get(env_key, default_url).rstrip("/")
        return default_url.rstrip("/")

    def _get_container_name(self, worker_name: str) -> str:
        mapping = WORKER_CONTAINER_MAP.get(worker_name, {})
        if self.hardware_profile in mapping:
            return mapping[self.hardware_profile]
        return f"chain-{worker_name}"

    def estimate_spark_memory_gb(self, additional_worker: str | None = None) -> float:
        """Estimate resident + active batch worker memory usage on DGX Spark."""
        resident_total = sum(self.resident_memory_gb.values())
        batch_workers = list(self.active_batch_workers)
        if (
            additional_worker
            and additional_worker not in self.resident_memory_gb
            and additional_worker not in batch_workers
        ):
            batch_workers.append(additional_worker)
        batch_total = sum(self.batch_memory_gb.get(w, 0.0) for w in batch_workers)
        return round(resident_total + batch_total, 3)

    def _run_with_client(self, fn: Callable[[Any], Any]) -> Any:
        if self._http_client is not None:
            return fn(self._http_client)
        with httpx.Client(timeout=15.0) as client:
            return fn(client)

    def _unload_worker_http(self, client: Any, worker_name: str) -> bool:
        worker_url = self._get_worker_url(worker_name)
        try:
            resp = client.post(f"{worker_url}/admin/unload")
            return int(resp.status_code) < 400
        except Exception as exc:
            logger.warning("Failed to unload worker %s via %s/admin/unload: %s", worker_name, worker_url, exc)
            return False

    def _docker_post(self, client: Any, path: str, *, allow_not_modified: bool = True) -> None:
        url = f"{self.docker_proxy_url}{path}"
        resp = client.post(url)
        status = int(resp.status_code)
        if allow_not_modified and status in {304, 404}:
            return
        resp.raise_for_status()

    def _wait_for_free_vram(self) -> tuple[float, float, str | None]:
        total_gb = 0.0
        free_gb = 0.0
        for attempt in range(self.vram_poll_attempts):
            total_gb, free_gb = self._vram_probe()
            if free_gb >= self.min_free_vram_gb:
                return total_gb, free_gb, None
            if attempt < self.vram_poll_attempts - 1 and self.poll_interval_sec > 0:
                time.sleep(self.poll_interval_sec)

        warning = (
            f"Free VRAM {free_gb:.2f} GB below threshold {self.min_free_vram_gb:.2f} GB "
            f"(total={total_gb:.2f} GB) after {self.vram_poll_attempts} probes"
        )
        logger.warning(warning)
        return total_gb, free_gb, warning

    def _wait_for_worker_health(self, client: Any, worker_name: str) -> bool:
        worker_url = self._get_worker_url(worker_name)
        last_err: str | None = None
        for attempt in range(self.health_poll_attempts):
            try:
                resp = client.get(f"{worker_url}/health")
                if int(resp.status_code) == 200:
                    return True
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            if attempt < self.health_poll_attempts - 1 and self.poll_interval_sec > 0:
                time.sleep(self.poll_interval_sec)
        raise RuntimeError(
            f"Worker {worker_name} failed /health check at {worker_url}/health "
            f"after {self.health_poll_attempts} attempts ({last_err})"
        )

    def plan_for_worker(self, worker_name: str) -> GPUStagePlan:
        if self.hardware_profile == "spark":
            return GPUStagePlan(
                hardware_profile="spark",
                active_worker=worker_name,
                concurrency=4,
                memory_guard_gb=self.memory_guard_gb,
                offload_model_forbidden=True,
                requires_stop_and_start=False,
                min_free_vram_gb=24.0,
            )
        if self.hardware_profile == "rtx16g":
            is_gpu_worker = worker_name in GPU_MANAGED_WORKERS
            return GPUStagePlan(
                hardware_profile="rtx16g",
                active_worker=worker_name,
                concurrency=1,
                memory_guard_gb=16.0,
                offload_model_forbidden=True,
                requires_stop_and_start=is_gpu_worker,
                min_free_vram_gb=self.min_free_vram_gb,
            )
        return GPUStagePlan(
            hardware_profile="phase1-mock",
            active_worker=worker_name,
            concurrency=4,
            memory_guard_gb=0.0,
            offload_model_forbidden=True,
            requires_stop_and_start=False,
            min_free_vram_gb=0.0,
        )

    def acquire_worker(
        self,
        worker_name: str,
        offload_model: bool = False,
    ) -> dict[str, Any]:
        if offload_model:
            raise ValueError("FORBID_OFFLOAD_MODEL")

        plan = self.plan_for_worker(worker_name)
        previous = self.active_gpu_worker
        previous_stopped: str | None = None
        evicted_workers: list[str] = []
        vram_total_gb: float | None = None
        vram_free_gb: float | None = None
        vram_warning: str | None = None
        docker_control_executed = False
        health_ready = True

        if plan.hardware_profile == "spark":
            estimated = self.estimate_spark_memory_gb(worker_name)
            while estimated > self.memory_guard_gb:
                candidates = [w for w in self.active_batch_workers if w != worker_name]
                if not candidates:
                    raise RuntimeError(
                        f"SPARK_MEMORY_GUARD_EXCEEDED: {estimated:.2f} GB > {self.memory_guard_gb:.2f} GB for {worker_name}"
                    )
                victim = max(candidates, key=lambda w: self.batch_memory_gb.get(w, 0.0))
                self.active_batch_workers.remove(victim)
                evicted_workers.append(victim)
                if self.docker_control_enabled or self._http_client is not None:
                    self._run_with_client(lambda client, v=victim: self._unload_worker_http(client, v))
                estimated = self.estimate_spark_memory_gb(worker_name)

            if (
                worker_name in self.batch_memory_gb
                and worker_name not in self.resident_memory_gb
                and worker_name not in self.active_batch_workers
            ):
                self.active_batch_workers.append(worker_name)
            self.active_gpu_worker = worker_name
            estimated_after = self.estimate_spark_memory_gb()

            return {
                "status": "acquired",
                "hardware_profile": plan.hardware_profile,
                "previous_worker_stopped": evicted_workers[0] if evicted_workers else None,
                "evicted_workers": evicted_workers,
                "active_worker": worker_name,
                "active_workers": list(self.active_batch_workers),
                "concurrency": plan.concurrency,
                "memory_guard_gb": plan.memory_guard_gb,
                "estimated_memory_gb": estimated_after,
                "offload_model_forbidden": plan.offload_model_forbidden,
                "docker_control_executed": False,
                "health_ready": True,
            }

        if plan.hardware_profile == "rtx16g":
            if not plan.requires_stop_and_start:
                return {
                    "status": "acquired",
                    "hardware_profile": plan.hardware_profile,
                    "previous_worker_stopped": None,
                    "evicted_workers": [],
                    "active_worker": worker_name,
                    "active_gpu_worker": self.active_gpu_worker,
                    "concurrency": plan.concurrency,
                    "memory_guard_gb": plan.memory_guard_gb,
                    "min_free_vram_gb": plan.min_free_vram_gb,
                    "offload_model_forbidden": plan.offload_model_forbidden,
                    "docker_control_executed": False,
                    "health_ready": True,
                }

            previous_stopped = previous if (previous and previous != worker_name) else None
            if self.docker_control_enabled:
                def _perform_rtx_swap(client: Any) -> None:
                    nonlocal vram_total_gb, vram_free_gb, vram_warning, health_ready
                    if previous_stopped:
                        self._unload_worker_http(client, previous_stopped)
                        prev_container = self._get_container_name(previous_stopped)
                        self._docker_post(client, f"/containers/{prev_container}/stop")

                    if previous != worker_name:
                        vram_total_gb, vram_free_gb, vram_warning = self._wait_for_free_vram()
                        target_container = self._get_container_name(worker_name)
                        self._docker_post(client, f"/containers/{target_container}/start")

                    health_ready = self._wait_for_worker_health(client, worker_name)

                self._run_with_client(_perform_rtx_swap)
                docker_control_executed = True

            self.active_gpu_worker = worker_name
            return {
                "status": "acquired",
                "hardware_profile": plan.hardware_profile,
                "previous_worker_stopped": previous_stopped,
                "evicted_workers": [previous_stopped] if previous_stopped else [],
                "active_worker": worker_name,
                "concurrency": plan.concurrency,
                "memory_guard_gb": plan.memory_guard_gb,
                "min_free_vram_gb": plan.min_free_vram_gb,
                "vram_total_gb": vram_total_gb,
                "free_vram_gb": vram_free_gb,
                "vram_warning": vram_warning,
                "offload_model_forbidden": plan.offload_model_forbidden,
                "docker_control_executed": docker_control_executed,
                "health_ready": health_ready,
            }

        self.active_gpu_worker = worker_name
        return {
            "status": "acquired",
            "hardware_profile": plan.hardware_profile,
            "previous_worker_stopped": None,
            "evicted_workers": [],
            "active_worker": worker_name,
            "concurrency": plan.concurrency,
            "memory_guard_gb": plan.memory_guard_gb,
            "offload_model_forbidden": plan.offload_model_forbidden,
            "docker_control_executed": False,
            "health_ready": True,
        }

    def release_worker(
        self,
        worker_name: str,
        *,
        stop_container: bool = False,
    ) -> dict[str, Any]:
        docker_stopped = False
        if worker_name in self.active_batch_workers:
            self.active_batch_workers.remove(worker_name)

        if self.active_gpu_worker == worker_name:
            if (
                stop_container
                and self.hardware_profile == "rtx16g"
                and self.docker_control_enabled
                and worker_name in GPU_MANAGED_WORKERS
            ):
                def _stop_target(client: Any) -> None:
                    self._unload_worker_http(client, worker_name)
                    container = self._get_container_name(worker_name)
                    self._docker_post(client, f"/containers/{container}/stop")

                self._run_with_client(_stop_target)
                docker_stopped = True
            self.active_gpu_worker = None

        return {
            "status": "released",
            "hardware_profile": self.hardware_profile,
            "released_worker": worker_name,
            "docker_stopped": docker_stopped,
            "estimated_memory_gb": self.estimate_spark_memory_gb()
            if self.hardware_profile == "spark"
            else None,
        }
