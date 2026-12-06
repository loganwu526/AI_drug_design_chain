"""Execution backend abstraction: Local Windows/Native, Docker/WSL2, and Remote HPC Slurm."""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from core.models import ExecutionMode

LOCAL_VINA_BIN = Path(__file__).resolve().parent.parent / "bin" / "vina.exe"

_CAPABILITIES_TTL_SECONDS = 30.0
_capabilities_lock = threading.Lock()
_capabilities_cache: dict[str, Any] = {"expires_at": 0.0, "packages": None, "binaries": None}


def _sanitize_identifier(value: str, fallback: str, allow_dot: bool = True) -> str:
    pattern = r"[^A-Za-z0-9._-]+" if allow_dot else r"[^A-Za-z0-9_-]+"
    cleaned = re.sub(pattern, "_", (value or "").strip()).strip("._-")
    return cleaned[:64] or fallback


def _sanitize_posix_path(value: str, fallback: str = "/scratch/bionemo_jobs") -> str:
    cleaned = re.sub(r"[\r\n\x00]+", "", (value or "").strip())
    return cleaned or fallback


def check_capabilities(force_refresh: bool = False) -> dict[str, Any]:
    """Inspect locally available scientific libraries, CLI binaries, and API keys (with 30s TTL cache)."""
    now = time.monotonic()
    with _capabilities_lock:
        if (
            not force_refresh
            and _capabilities_cache["packages"] is not None
            and _capabilities_cache["binaries"] is not None
            and now < float(_capabilities_cache["expires_at"])
        ):
            pkg_status = dict(_capabilities_cache["packages"])
            binaries = dict(_capabilities_cache["binaries"])
        else:
            packages = [
                "rdkit",
                "openmm",
                "openfe",
                "admet_ai",
                "vina",
                "meeko",
                "anthropic",
                "mcp",
                "fastapi",
                "numpy",
                "scipy",
            ]
            pkg_status = {pkg: importlib.util.find_spec(pkg) is not None for pkg in packages}
            pkg_status["rdkit_3d_mmff"] = pkg_status["rdkit"]
            pkg_status["numpy_langevin_md"] = pkg_status["numpy"]
            pkg_status["mmgbsa_alchemical_fep"] = pkg_status["numpy"] and pkg_status["rdkit"]
            binaries = {
                "vina": (os.name == "nt" and LOCAL_VINA_BIN.exists()) or (shutil.which("vina") is not None),
                "autodock_gpu": shutil.which("autodock_gpu_128wi") is not None,
                "gmx": shutil.which("gmx") is not None,
                "docker": shutil.which("docker") is not None,
                "ssh": shutil.which("ssh") is not None,
            }
            _capabilities_cache["packages"] = dict(pkg_status)
            _capabilities_cache["binaries"] = dict(binaries)
            _capabilities_cache["expires_at"] = now + _CAPABILITIES_TTL_SECONDS

    api_keys = {
        "anthropic_api_key": bool(os.getenv("ANTHROPIC_API_KEY")),
        "ngc_api_key": bool(os.getenv("NGC_API_KEY") or os.getenv("NVIDIA_API_KEY")),
    }
    return {
        "packages": pkg_status,
        "binaries": binaries,
        "api_keys": api_keys,
        "supported_execution_modes": [m.value for m in ExecutionMode],
    }


class ExecutionManager:
    """Manages local execution, Docker/WSL2 container commands, and Remote HPC Slurm scripts."""

    def __init__(self, mode: ExecutionMode = ExecutionMode.LOCAL) -> None:
        self.mode = mode
        self.hpc_host = _sanitize_identifier(os.getenv("HPC_SSH_HOST", "hpc-gpu.example.org"), "hpc-gpu.example.org")
        self.hpc_user = _sanitize_identifier(os.getenv("HPC_SSH_USER", "researcher"), "researcher", allow_dot=False)
        self.hpc_work_dir = _sanitize_posix_path(os.getenv("HPC_WORK_DIR", "/scratch/bionemo_jobs"))
        self.hpc_partition = _sanitize_identifier(os.getenv("HPC_PARTITION", "gpu-a100"), "gpu-a100")
        self.hpc_account = _sanitize_identifier(os.getenv("HPC_ACCOUNT", "drug_discovery"), "drug_discovery")

    def build_docker_command(self, stage: str, args: dict[str, Any]) -> str:
        """Build a reproducible shell-escaped Docker Compose worker command for WSL2/Linux execution."""
        safe_stage = re.sub(r"[^A-Za-z0-9_-]+", "", (stage or "").strip()) or "run-workflow"
        parts: list[str] = []
        for k, v in args.items():
            if v is None:
                continue
            flag = re.sub(r"[^a-z0-9-]+", "-", str(k).strip().lower().replace("_", "-")).strip("-")
            if not flag:
                continue
            parts.append(f"--{flag} {shlex.quote(str(v))}")
        serialized = " ".join(parts)
        return f"docker compose -f deploy/docker-compose.yml run --rm worker python cli.py {safe_stage} {serialized}".strip()

    def build_slurm_script(
        self,
        job_name: str,
        command: str,
        gpus: int = 1,
        cpus: int = 8,
        mem_gb: int = 32,
        walltime: str = "04:00:00",
    ) -> str:
        """Render a ready-to-submit Slurm GPU batch script for Remote HPC clusters."""
        safe_job = _sanitize_identifier(job_name, "bionemo_job")
        safe_gpus = max(0, int(gpus))
        safe_cpus = max(1, int(cpus))
        safe_mem_gb = max(1, int(mem_gb))
        safe_walltime = walltime.strip() if re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", (walltime or "").strip()) else "04:00:00"
        safe_work_dir = self.hpc_work_dir
        quoted_work_dir = shlex.quote(safe_work_dir)
        safe_command = " ".join((command or "").splitlines()).strip()

        return f"""#!/bin/bash
#SBATCH --job-name={safe_job}
#SBATCH --account={self.hpc_account}
#SBATCH --partition={self.hpc_partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={safe_cpus}
#SBATCH --gres=gpu:{safe_gpus}
#SBATCH --mem={safe_mem_gb}G
#SBATCH --time={safe_walltime}
#SBATCH --output={safe_work_dir}/logs/{safe_job}_%j.out
#SBATCH --error={safe_work_dir}/logs/{safe_job}_%j.err

set -euo pipefail
mkdir -p {quoted_work_dir}/logs
cd {quoted_work_dir}

# Activate micromamba / conda BioNeMo open-source chemistry environment
if command -v micromamba >/dev/null 2>&1; then
    eval "$(micromamba shell hook --shell bash)"
    micromamba activate bionemo-drug-discovery
elif command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate bionemo-drug-discovery
fi

export OMP_NUM_THREADS={safe_cpus}
export OPENMM_DEFAULT_PLATFORM=CUDA

echo "[HPC] Starting {safe_job} on $(hostname) at $(date)"
{safe_command}
echo "[HPC] Completed {safe_job} at $(date)"
"""

    def build_ssh_dispatch_command(self, job_script_name: str) -> str:
        """Return the shell-escaped SSH + sbatch submission command for Remote HPC mode."""
        safe_script = _sanitize_identifier(Path(job_script_name).name, "job.sh")
        remote_target = f"{self.hpc_user}@{self.hpc_host}"
        remote_script_path = f"{self.hpc_work_dir.rstrip('/')}/{safe_script}"
        remote_sbatch = shlex.quote(f"sbatch {shlex.quote(remote_script_path)}")
        return (
            f"scp {shlex.quote(safe_script)} {shlex.quote(remote_target + ':' + remote_script_path)} && "
            f"ssh {shlex.quote(remote_target)} {remote_sbatch}"
        )

    def wrap_stage_artifact(
        self,
        stage: str,
        native_available: bool,
        command_preview: str,
        docker_args: dict[str, Any],
    ) -> dict[str, Any]:
        """Return standardized execution metadata for a pipeline stage."""
        docker_cmd = self.build_docker_command(stage, docker_args)
        slurm_script = self.build_slurm_script(job_name=f"bionemo_{stage}", command=command_preview)

        if self.mode == ExecutionMode.LOCAL:
            backend_used = "local-native" if native_available else "local-python-engine"
        elif self.mode == ExecutionMode.DOCKER:
            backend_used = "docker-wsl2-ready"
        else:
            backend_used = "remote-hpc-slurm-ready"

        return {
            "execution_mode": self.mode.value,
            "backend_used": backend_used,
            "native_binary_detected": native_available,
            "docker_command": docker_cmd,
            "slurm_command": self.build_ssh_dispatch_command(f"{stage}.sh"),
            "slurm_script_preview": slurm_script,
        }
