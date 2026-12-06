"""NVIDIA BioNeMo NIM Microservices client (MolMIM, DiffDock, ESMFold, Boltz-2)."""

from __future__ import annotations

import os
import threading
from typing import Any

import httpx


def _truncate_pdb_on_lines(protein_pdb: str, max_chars: int = 120_000) -> str:
    """Trim oversized PDB payloads strictly on complete line boundaries (never mid-record)."""
    text = (protein_pdb or "").strip()
    if len(text) <= max_chars:
        return text

    kept: list[str] = []
    total = 0
    for line in text.splitlines():
        if not line.startswith(("ATOM", "HETATM", "TER", "END", "HEADER", "CRYST1")):
            continue
        add_len = len(line) + 1
        if total + add_len + 4 > max_chars:
            break
        kept.append(line)
        total += add_len

    if kept and not kept[-1].startswith("END"):
        kept.append("END")
    return "\n".join(kept)


class BioNeMoClient:
    """Client for NVIDIA BioNeMo NIM cloud or self-hosted endpoints with local open-source fallback."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self._api_key_override = api_key
        self._base_url_override = base_url.rstrip("/") if base_url else None
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None

    @property
    def api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override
        return os.getenv("NGC_API_KEY") or os.getenv("NVIDIA_API_KEY") or ""

    @api_key.setter
    def api_key(self, value: str) -> None:
        self._api_key_override = value

    @property
    def base_url(self) -> str:
        if self._base_url_override is not None:
            return self._base_url_override
        return (
            os.getenv("BIONEMO_LOCAL_NIM_URL")
            or os.getenv("BIONEMO_BASE_URL")
            or "https://health.api.nvidia.com/v1/biology"
        ).rstrip("/")

    @base_url.setter
    def base_url(self, value: str) -> None:
        self._base_url_override = value.rstrip("/")

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) or bool(os.getenv("BIONEMO_LOCAL_NIM_URL"))

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    timeout=30.0,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
            return self._client

    def close(self) -> None:
        with self._client_lock:
            if self._client is not None and not self._client.is_closed:
                self._client.close()
                self._client = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def molmim_generate(
        self,
        seed_smiles: str,
        num_molecules: int = 5,
        temperature: float = 1.0,
        min_similarity: float = 0.45,
    ) -> dict[str, Any]:
        """Call NVIDIA BioNeMo MolMIM controlled molecule generation endpoint."""
        if not self.is_configured:
            return {
                "status": "fallback",
                "reason": "NGC_API_KEY / BIONEMO_LOCAL_NIM_URL not set; using local REINVENT4/DiffSBDD generator",
                "molecules": [],
            }

        url = f"{self.base_url}/nvidia/molmim/generate"
        payload = {
            "smi": seed_smiles,
            "num_molecules": num_molecules,
            "algorithm": "CMA-ES",
            "property_name": "QED",
            "min_similarity": min_similarity,
            "scaled_radius": temperature,
        }
        try:
            resp = self._get_client().post(url, json=payload, headers=self._headers(), timeout=20.0)
            resp.raise_for_status()
            data = resp.json()
            generated = [item.get("smiles") for item in data.get("generated", []) if item.get("smiles")]
            return {"status": "live_nim", "molecules": generated, "raw": data}
        except Exception as exc:
            return {"status": "fallback", "reason": str(exc), "molecules": []}

    def diffdock_predict(
        self,
        protein_pdb: str,
        ligand_smiles: str,
        num_poses: int = 5,
    ) -> dict[str, Any]:
        """Call NVIDIA BioNeMo DiffDock molecular docking microservice."""
        if not self.is_configured:
            return {
                "status": "fallback",
                "reason": "NGC_API_KEY not set; using local CovDocker + AutoDock Vina engines",
                "confidence": None,
            }

        cleaned_pdb = _truncate_pdb_on_lines(protein_pdb)
        if not cleaned_pdb:
            return {
                "status": "fallback",
                "reason": "Empty protein PDB provided to DiffDock; using local docking engines",
                "confidence": None,
            }

        url = f"{self.base_url}/mit/diffdock"
        payload = {
            "protein": cleaned_pdb,
            "ligand": ligand_smiles,
            "ligand_file_type": "smi",
            "num_poses": num_poses,
            "time_divisions": 20,
            "steps": 18,
        }
        try:
            resp = self._get_client().post(url, json=payload, headers=self._headers(), timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
            confidences = data.get("position_confidence", [])
            top_conf = float(confidences[0]) if confidences else None
            poses = data.get("ligand_positions") or data.get("trajectory") or []
            return {"status": "live_nim", "confidence": top_conf, "poses": poses, "raw": data}
        except Exception as exc:
            return {"status": "fallback", "reason": str(exc), "confidence": None}

    def esmfold_predict(self, sequence: str) -> dict[str, Any]:
        """Call NVIDIA BioNeMo ESMFold protein folding microservice."""
        if not self.is_configured:
            return {
                "status": "fallback",
                "reason": "NGC_API_KEY not set; using target PDB pocket coordinates",
                "pdb": None,
            }

        url = f"{self.base_url}/nvidia/esmfold"
        try:
            resp = self._get_client().post(url, json={"sequence": sequence}, headers=self._headers(), timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
            pdbs = data.get("pdbs", [])
            return {"status": "live_nim", "pdb": pdbs[0] if pdbs else None}
        except Exception as exc:
            return {"status": "fallback", "reason": str(exc), "pdb": None}
