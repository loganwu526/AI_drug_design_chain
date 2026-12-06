"""Anthropic Claude Scientist Agent (Brain) orchestrating BioNeMo & Open-Source Drug Discovery Modules."""

from __future__ import annotations

import inspect
import json
import logging
import os
import queue
import re
import threading
import time
from typing import Any, Callable, Iterator

import httpx
from rdkit import Chem

from core.models import AgentChatRequest, AgentChatResponse, PipelineReport, PipelineRequest, TargetConfig
from modules.biologics import analyze_biologic_sequence
from modules.docking import run_docking_suite
from modules.free_energy import FreeEnergyCalculator
from modules.generative import SkeletonGenerator
from modules.md_simulation import MDSimulator
from modules.pharmacophore import extract_pharmacophore
from modules.pocket_detection import detect_binding_pockets
from modules.screening import ADMEScreener

logger = logging.getLogger(__name__)

LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "").strip()

_DEFAULT_TRASTUZUMAB_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
_DEFAULT_TRASTUZUMAB_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
_STANDARD_AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")
_PDB_ID_STOPWORDS = frozenset({
    "FILE", "TEXT", "DATA", "BLOCK", "CONTENT", "POCKET", "POCKETS",
    "FORMAT", "UPLOAD", "STRUCTURE", "PROTEIN", "TARGET", "RECEPTOR",
})

_LOCAL_BACKEND_TTL_SECONDS = 15.0
_local_backend_lock = threading.Lock()
_local_backend_cache: dict[str, tuple[float, str, list[str]]] = {}

TARGET_PRESETS: dict[str, dict[str, Any]] = {
    "KRAS-G12C": {
        "pdb_id": "6OIM",
        "covalent_residue": "CYS12",
        "seed_smiles": "C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
        "keywords": ("kras", "g12c", "6oim", "cys12"),
    },
    "EGFR-T790M": {
        "pdb_id": "4I24",
        "covalent_residue": "CYS797",
        "seed_smiles": "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        "keywords": ("egfr", "t790m", "4i24", "cys797"),
    },
    "SARS-CoV-2-Mpro": {
        "pdb_id": "6LU7",
        "covalent_residue": "CYS145",
        "seed_smiles": "N#CC(=Cc1ccc(O)cc1)C(=O)N1CCN(c2ncc3ncccn23)CC1",
        "keywords": ("mpro", "sars-cov-2", "sars", "6lu7", "cys145"),
    },
    "BCR-ABL": {
        "pdb_id": "2HYY",
        "covalent_residue": None,
        "seed_smiles": "Cc1nc(Nc2ccc(N3CCN(C)CC3)cc2)cc2nc(-c3cccnc3)[nH]c12",
        "keywords": ("bcr-abl", "bcr", "abl", "2hyy", "imatinib"),
    },
}

SYSTEM_PROMPT = """You are the Anthropic Claude Science Orchestrator paired with NVIDIA BioNeMo and an 8-module open-source computational drug discovery suite:
1. Docking: CovDocker (covalent docking to Cys/Ser/Lys) & AutoDock Vina/GPU & BioNeMo DiffDock.
2. Skeleton Generative: REINVENT 4, DiffSBDD, BioNeMo MolMIM.
3. Screening (Solubility & ADME): ADMET-AI + RDKit Delaney ESOL LogS, Lipinski, CYP450, hERG/Ames/DILI.
4. MD Simulation: OpenMM + GROMACS explicit solvent dynamics (RMSD, H-bond occupancy, pocket stability).
5. Binding Affinity & Free Energy: OpenFE Alchemical FEP + MM-GBSA/MM-PBSA + covalent kinetics (Ki, kinact, kinact/Ki).
6. Pocket Detection, 3D Pharmacophore & 2D Interaction Diagram: Blind 3D cavity detection, multi-conformer 3D pharmacophore extraction/screening, and 2D ligand-receptor interaction mapping.
7. High-Throughput Virtual Screening: SDF/CSV/SMI compound library parsing and multi-stage ADME/pharmacophore/docking funnel.
8. Biologics & Antibody Developability: VH+VL dual-chain physicochemical analysis, CDR1-3 PTM liability scanning, 7-mer SAP aggregation profiling, viscosity, and humanness scoring.

Respond concisely with actionable medicinal chemistry and biologics engineering insights, highlighting warhead reactivity, ADME tradeoffs, MD stability, CDR/PTM liabilities, and next optimization steps. Reply in the user's language (Traditional Chinese if asked in Chinese)."""

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "generate_scaffolds",
        "description": "Module 2: Generate novel molecular scaffolds or analogs around a seed SMILES using REINVENT4/RDKit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "seed_smiles": {"type": "string", "description": "Seed ligand SMILES string."},
                "mode": {
                    "type": "string",
                    "enum": ["scaffold_hopping", "r_group", "linker", "bionemo_molmim", "covalent_focused", "de_novo"],
                    "description": "Generative design mode.",
                },
                "num_candidates": {"type": "integer", "minimum": 1, "maximum": 30, "description": "Number of candidates."},
                "preserve_warhead": {"type": "boolean", "description": "Preserve covalent warhead motif."},
            },
            "required": ["seed_smiles"],
        },
    },
    {
        "name": "screen_adme",
        "description": "Module 3: Predict aqueous solubility (Delaney ESOL LogS, mg/mL) and ADME-Tox (HIA, BBB, CYP450, hERG, Ames, DILI).",
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles": {"type": "string", "description": "Single ligand SMILES string to screen."},
                "smiles_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional batch of SMILES strings to screen.",
                },
                "adme_min_score": {"type": "number", "description": "Minimum ADME score threshold (0-100)."},
                "min_esol_logs": {"type": "number", "description": "Minimum ESOL LogS threshold."},
            },
        },
    },
    {
        "name": "dock_molecule",
        "description": "Module 1: Run covalent (CovDocker) and/or non-covalent (AutoDock Vina) molecular docking.",
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles": {"type": "string", "description": "Ligand SMILES string."},
                "target_name": {"type": "string", "description": "Target protein name (e.g. KRAS-G12C)."},
                "pdb_id": {"type": "string", "description": "RCSB PDB ID (e.g. 6OIM)."},
                "covalent_residue": {"type": ["string", "null"], "description": "Nucleophilic residue like CYS12, or null."},
                "engines": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Docking engines e.g. ['CovDocker', 'AutoDock-Vina'].",
                },
            },
            "required": ["smiles"],
        },
    },
    {
        "name": "run_md_simulation",
        "description": "Module 4: Run OpenMM or GROMACS explicit-solvent MD complex stability simulation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles": {"type": "string", "description": "Ligand SMILES string."},
                "target_name": {"type": "string"},
                "pdb_id": {"type": "string"},
                "covalent_residue": {"type": ["string", "null"]},
                "duration_ns": {"type": "number", "minimum": 1.0, "maximum": 500.0},
                "temperature_k": {"type": "number", "minimum": 100.0, "maximum": 600.0},
                "engine": {"type": "string", "enum": ["OpenMM", "GROMACS"]},
            },
            "required": ["smiles"],
        },
    },
    {
        "name": "calculate_free_energy",
        "description": "Module 5: Calculate OpenFE ABFE + MM-GBSA binding free energy, Kd, IC50, and covalent kinact/KI.",
        "input_schema": {
            "type": "object",
            "properties": {
                "smiles": {"type": "string", "description": "Ligand SMILES string."},
                "target_name": {"type": "string"},
                "pdb_id": {"type": "string"},
                "covalent_residue": {"type": ["string", "null"]},
                "duration_ns": {"type": "number", "minimum": 1.0, "maximum": 500.0},
            },
            "required": ["smiles"],
        },
    },
    {
        "name": "detect_binding_pockets",
        "description": "Module 6: Blind 3D binding pocket cavity detection on a receptor PDB ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pdb_id": {"type": "string", "description": "Target PDB ID (e.g. 6OIM, 4I24, 6LU7)."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Top K pockets to return."},
            },
            "required": ["pdb_id"],
        },
    },
    {
        "name": "analyze_pharmacophore",
        "description": "Module 6: Extract 3D pharmacophore features from a reference ligand and optionally screen candidates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reference_smiles": {"type": "string", "description": "Reference ligand SMILES."},
                "candidate_smiles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional candidate SMILES list to screen.",
                },
                "min_fit_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["reference_smiles"],
        },
    },
    {
        "name": "analyze_biologics",
        "description": "Module 8: Analyze antibody/protein sequence developability (VH/VL, MW, pI, GRAVY, CDR PTM, SAP, viscosity).",
        "input_schema": {
            "type": "object",
            "properties": {
                "sequence": {"type": "string", "description": "Primary or VH amino acid sequence."},
                "light_chain_sequence": {"type": ["string", "null"], "description": "Optional VL amino acid sequence."},
                "name": {"type": "string"},
                "is_antibody": {"type": "boolean"},
            },
            "required": ["sequence"],
        },
    },
]


def _to_anthropic_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["input_schema"],
        }
        for t in AGENT_TOOL_SCHEMAS
    ]


def _to_openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in AGENT_TOOL_SCHEMAS
    ]


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _normalize_history(history: list[dict[str, str]] | None, max_turns: int = 12) -> list[dict[str, str]]:
    """Sanitize conversation history into alternating user/assistant turns compatible with Anthropic & OpenAI."""
    cleaned: list[dict[str, str]] = []
    for item in (history or [])[-max_turns:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n\n{content}"
        else:
            cleaned.append({"role": role, "content": content})
    while cleaned and cleaned[0]["role"] == "assistant":
        cleaned.pop(0)
    return cleaned


def _extract_smiles_from_message(message: str) -> str | None:
    """Extract and validate a SMILES string from natural-language user input via RDKit."""
    candidates: list[str] = []
    for m in re.finditer(r"(?:smiles\s*[:=]\s*|[`'\"])([A-Za-z0-9@+\-\[\]\(\)\\/%=#$:.]+)", message, re.IGNORECASE):
        candidates.append(m.group(1))
    for tok in re.findall(r"[A-Za-z0-9@+\-\[\]\(\)\\/%=#$:.]{4,}", message):
        if any(ch in tok for ch in "=#()[]123456789/\\@"):
            candidates.append(tok)

    seen: set[str] = set()
    for raw in candidates:
        cand = raw.strip(".,;:!?`'\"")
        if not cand or cand in seen or len(cand) < 3:
            continue
        seen.add(cand)
        if cand.isalpha():
            continue
        mol = Chem.MolFromSmiles(cand)
        if mol is not None and mol.GetNumHeavyAtoms() >= 3:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    return None


def _extract_protein_sequences_from_message(message: str) -> tuple[str | None, str | None]:
    """Extract up to two valid protein/antibody amino acid sequences (heavy, optional light) from user text."""
    text = message or ""
    sequences: list[str] = []

    # 1. Parse FASTA records if present
    if ">" in text:
        blocks = re.split(r"(?m)^>[^\n]*\n?", text)
        for blk in blocks[1:]:
            cleaned = re.sub(r"[^A-Za-z]", "", blk).upper()
            if len(cleaned) >= 20 and set(cleaned).issubset(_STANDARD_AA_SET):
                sequences.append(cleaned)

    # 2. Extract explicit labeled sequences (VH/VL/重鏈/輕鏈) or standalone >=20 AA uppercase tokens
    if not sequences:
        for tok in re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{20,}\b", text):
            if tok not in sequences:
                sequences.append(tok)

    if len(sequences) >= 2:
        return sequences[0], sequences[1]
    if len(sequences) == 1:
        return sequences[0], None
    return None, None


def _detect_target_from_message(message: str, ctx: dict[str, Any] | None = None) -> tuple[str, str, str | None, str]:
    """Resolve target name, PDB ID, covalent residue, and default seed SMILES."""
    msg_lower = message.lower()
    for t_name, cfg in TARGET_PRESETS.items():
        if any(kw in msg_lower for kw in cfg["keywords"]):
            return t_name, cfg["pdb_id"], cfg["covalent_residue"], cfg["seed_smiles"]

    pdb_match = re.search(r"\bpdb(?:[_\s-]?id)?\s*[:=]?\s*([A-Za-z0-9_-]{4,32})\b", message, re.IGNORECASE)
    if pdb_match:
        cand_pdb = pdb_match.group(1).upper()
        if cand_pdb not in _PDB_ID_STOPWORDS:
            kras = TARGET_PRESETS["KRAS-G12C"]
            return cand_pdb, cand_pdb, None, kras["seed_smiles"]

    if ctx and isinstance(ctx.get("target"), dict):
        tgt = ctx["target"]
        t_name = str(tgt.get("target_name") or "KRAS-G12C")
        pdb_id = str(tgt.get("pdb_id") or "6OIM")
        cov_res = tgt.get("covalent_residue")
        leads = ctx.get("lead_ranking") or []
        seed_smi = (
            str(leads[0].get("smiles"))
            if leads and isinstance(leads[0], dict) and leads[0].get("smiles")
            else TARGET_PRESETS.get(t_name, TARGET_PRESETS["KRAS-G12C"])["seed_smiles"]
        )
        return t_name, pdb_id, cov_res, seed_smi

    kras = TARGET_PRESETS["KRAS-G12C"]
    return "KRAS-G12C", kras["pdb_id"], kras["covalent_residue"], kras["seed_smiles"]


class ClaudeScientistAgent:
    """Agentic brain using Anthropic Messages API or Local LLM (Ollama / OpenAI-compatible) with SAR fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        local_base_url: str | None = None,
        local_model: str | None = None,
        local_api_key: str | None = None,
    ) -> None:
        self._api_key_override = api_key
        self._model_override = model
        self._local_base_url_override = local_base_url.rstrip("/") if local_base_url else None
        self._local_model_override = local_model
        self._local_api_key_override = local_api_key.strip() if local_api_key is not None else None
        self._client_lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._last_error: str | None = None
        self._last_summary_meta: tuple[str, str] | None = None

    @property
    def api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override
        return os.getenv("ANTHROPIC_API_KEY", "")

    @api_key.setter
    def api_key(self, value: str) -> None:
        self._api_key_override = value

    @property
    def model(self) -> str:
        if self._model_override is not None:
            return self._model_override
        return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

    @model.setter
    def model(self, value: str) -> None:
        self._model_override = value

    @property
    def local_base_url(self) -> str:
        if self._local_base_url_override is not None:
            return self._local_base_url_override
        return os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11434").rstrip("/")

    @local_base_url.setter
    def local_base_url(self, value: str) -> None:
        self._local_base_url_override = value.rstrip("/")

    @property
    def local_model(self) -> str:
        if self._local_model_override is not None:
            return self._local_model_override
        return os.getenv("LOCAL_LLM_MODEL", "")

    @local_model.setter
    def local_model(self, value: str) -> None:
        self._local_model_override = value

    @property
    def local_api_key(self) -> str:
        if self._local_api_key_override is not None:
            return self._local_api_key_override
        env_key = os.getenv("LOCAL_LLM_API_KEY")
        if env_key is not None:
            return env_key.strip()
        return LOCAL_LLM_API_KEY

    @local_api_key.setter
    def local_api_key(self, value: str) -> None:
        self._local_api_key_override = value.strip()

    def _local_openai_headers(self) -> dict[str, str]:
        key = self.local_api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    @property
    def is_live(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._http_client is None or self._http_client.is_closed:
                self._http_client = httpx.Client(
                    timeout=30.0,
                    limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
                )
            return self._http_client

    def close(self) -> None:
        with self._client_lock:
            if self._http_client is not None and not self._http_client.is_closed:
                self._http_client.close()
                self._http_client = None

    def _detect_local_backend(self, force_refresh: bool = False) -> tuple[str, list[str]]:
        """Detect running local LLM server (Ollama or OpenAI-compatible) with 15s TTL cache."""
        base_url = self.local_base_url
        openai_headers = self._local_openai_headers()
        cache_key = f"{base_url}|{'auth' if openai_headers else 'anon'}"
        now = time.monotonic()
        with _local_backend_lock:
            cached = _local_backend_cache.get(cache_key)
            if not force_refresh and cached is not None and now < cached[0]:
                return cached[1], list(cached[2])

        backend = "none"
        models: list[str] = []
        client = self._get_client()

        # 1. Try OpenAI-compatible /v1/models if URL ends with /v1
        if base_url.endswith("/v1"):
            try:
                get_kwargs: dict[str, Any] = {"timeout": 2.5}
                if openai_headers:
                    get_kwargs["headers"] = openai_headers
                resp = client.get(f"{base_url}/models", **get_kwargs)
                if resp.status_code == 200:
                    models = [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
                    if not models and self.local_model:
                        models = [self.local_model]
                    backend = "openai-compat"
            except Exception as exc:
                logger.debug("Local OpenAI-compat probe failed on %s: %s", base_url, exc)
        else:
            # 2. Try Ollama /api/tags
            try:
                resp = client.get(f"{base_url}/api/tags", timeout=2.5)
                if resp.status_code == 200:
                    models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                    backend = "ollama"
            except Exception as exc:
                logger.debug("Local Ollama probe failed on %s: %s", base_url, exc)

            # 3. Fallback: try OpenAI-compatible /v1/models on the same base URL
            if backend == "none":
                try:
                    get_kwargs = {"timeout": 2.0}
                    if openai_headers:
                        get_kwargs["headers"] = openai_headers
                    resp = client.get(f"{base_url}/v1/models", **get_kwargs)
                    if resp.status_code == 200:
                        models = [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
                        if not models and self.local_model:
                            models = [self.local_model]
                        backend = "openai-compat"
                except Exception as exc:
                    logger.debug("Local /v1/models fallback probe failed on %s: %s", base_url, exc)

        with _local_backend_lock:
            _local_backend_cache[cache_key] = (time.monotonic() + _LOCAL_BACKEND_TTL_SECONDS, backend, list(models))

        return backend, models

    def _pick_local_model(self, models: list[str], requested_model: str | None = None) -> str:
        if requested_model:
            return requested_model
        if self.local_model:
            return self.local_model
        # Prefer text/reasoning models over vision-only models if available
        for preferred in ("gemma4:e4b", "qwen2.5", "llama3", "mistral", "gemma"):
            for m in models:
                if preferred in m.lower() and "moondream" not in m.lower():
                    return m
        return models[0] if models else "gemma4:e4b"

    def get_llm_status(self) -> dict[str, Any]:
        backend, models = self._detect_local_backend()
        default_local = self._pick_local_model(models) if models else (self.local_model or "gemma4:e4b")
        return {
            "anthropic_configured": self.is_live,
            "anthropic_model": self.model,
            "local_llm_available": backend != "none" and len(models) > 0,
            "local_llm_backend": backend,
            "local_llm_url": self.local_base_url,
            "local_llm_api_key_configured": bool(self.local_api_key),
            "local_models": models,
            "default_local_model": default_local,
        }

    def _build_messages(
        self,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        msgs = _normalize_history(history)
        prompt_clean = user_prompt.strip()
        if msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"] == prompt_clean:
            return msgs
        if msgs and msgs[-1]["role"] == "user":
            msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{prompt_clean}"
        else:
            msgs.append({"role": "user", "content": prompt_clean})
        return msgs

    @staticmethod
    def _accumulate_tool_trace(tool_trace: dict[str, Any] | None, exec_res: dict[str, Any]) -> None:
        if tool_trace is None:
            return
        invoked_list = tool_trace.setdefault("tools_invoked", [])
        for label in exec_res.get("tools_invoked", []):
            if label not in invoked_list:
                invoked_list.append(label)

        structured = tool_trace.setdefault("structured_results", {})
        calls = structured.setdefault("tool_calls", [])
        calls.append({"tool": exec_res.get("tool"), "result": exec_res.get("structured", {})})
        for k, v in (exec_res.get("structured") or {}).items():
            if k == "module" and "module" in structured and structured["module"] != v:
                structured["module"] = "multi_tool"
            else:
                structured[k] = v

    @staticmethod
    def _postprocess_tool_trace(tool_trace: dict[str, Any]) -> dict[str, Any] | None:
        sr = tool_trace.get("structured_results")
        if not sr:
            return None
        return sr

    def _execute_tool_call(
        self,
        name: str,
        args: dict[str, Any],
        req: AgentChatRequest,
        pipeline_runner: Any | None = None,
    ) -> dict[str, Any]:
        """Execute one of the 8 discovery module tools synchronously and return summary + structured output."""
        args = dict(args or {})
        default_t_name, default_pdb, default_cov, default_smi = _detect_target_from_message(
            req.message, req.pipeline_context
        )
        target_name = str(args.get("target_name") or default_t_name)
        pdb_id = str(args.get("pdb_id") or default_pdb)
        cov_res = args.get("covalent_residue", default_cov)
        if cov_res is not None:
            cov_res = str(cov_res).strip() or None
        target_cfg = TargetConfig(target_name=target_name, pdb_id=pdb_id, covalent_residue=cov_res)

        try:
            if name == "generate_scaffolds":
                seed_smi = str(args.get("seed_smiles") or _extract_smiles_from_message(req.message) or default_smi)
                mode = str(args.get("mode") or "scaffold_hopping")
                num_cand = max(1, min(30, int(args.get("num_candidates", 5))))
                preserve_wh = bool(args.get("preserve_warhead", bool(cov_res)))
                generator = getattr(pipeline_runner, "generator", None) or SkeletonGenerator()
                mols = generator.generate(
                    seed_smiles=seed_smi,
                    mode=mode,
                    num_candidates=num_cand,
                    preserve_warhead=preserve_wh,
                )
                dumped = [m.model_dump() for m in mols]
                structured = {
                    "module": "generate",
                    "target": target_cfg.model_dump(),
                    "generated_molecules": dumped,
                }
                return {
                    "tool": name,
                    "tools_invoked": ["REINVENT4 / RDKit-Reaction"],
                    "summary": f"Generated {len(mols)} molecules ({mode}) from {seed_smi}",
                    "structured": structured,
                    "llm_payload": {"count": len(mols), "molecules": dumped[:6]},
                }

            if name == "screen_adme":
                adme_min = float(args.get("adme_min_score", 45.0))
                min_logs = float(args.get("min_esol_logs", -6.5))
                raw_list = args.get("smiles_list")
                pairs: list[tuple[str, str]] = []
                if isinstance(raw_list, list) and raw_list:
                    for idx, smi in enumerate(raw_list[:20], start=1):
                        if smi:
                            pairs.append((f"MOL-{idx:03d}", str(smi)))
                else:
                    smi = str(args.get("smiles") or _extract_smiles_from_message(req.message) or default_smi)
                    pairs.append(("MOL-001", smi))
                screener = ADMEScreener(adme_min_score=adme_min, min_esol_logs=min_logs)
                adme_list = screener.screen_batch(pairs)
                dumped = [r.model_dump() for r in adme_list]
                structured = {"module": "screen", "adme_results": dumped}
                return {
                    "tool": name,
                    "tools_invoked": ["ADMET-AI + RDKit ESOL"],
                    "summary": f"Screened {len(dumped)} molecule(s) for ESOL LogS & ADME-Tox",
                    "structured": structured,
                    "llm_payload": {"adme_results": dumped},
                }

            if name == "dock_molecule":
                smi = str(args.get("smiles") or _extract_smiles_from_message(req.message) or default_smi)
                engines = args.get("engines")
                if not isinstance(engines, list) or not engines:
                    engines = ["CovDocker", "AutoDock-Vina"] if cov_res else ["AutoDock-Vina"]
                poses = run_docking_suite(
                    mol_id="MOL-001",
                    smiles=smi,
                    target=target_cfg,
                    engines=[str(e) for e in engines],
                    execution_mode=req.execution_mode,
                )
                dumped = [p.model_dump() for p in poses]
                compact = [{k: v for k, v in p.items() if k != "pdb_block"} for p in dumped]
                structured = {
                    "module": "dock",
                    "target": target_cfg.model_dump(),
                    "docking_poses": dumped,
                }
                return {
                    "tool": name,
                    "tools_invoked": [p.engine for p in poses],
                    "summary": f"Docked {smi} into {pdb_id} with {', '.join(p.engine for p in poses)}",
                    "structured": structured,
                    "llm_payload": {"target": target_cfg.model_dump(), "poses": compact},
                }

            if name == "run_md_simulation":
                smi = str(args.get("smiles") or _extract_smiles_from_message(req.message) or default_smi)
                duration_ns = max(1.0, min(500.0, float(args.get("duration_ns", 20.0))))
                temp_k = max(100.0, min(600.0, float(args.get("temperature_k", 310.0))))
                engine = str(args.get("engine") or "OpenMM")
                dock_engines = ["CovDocker"] if cov_res else ["AutoDock-Vina"]
                poses = run_docking_suite(
                    mol_id="MOL-001",
                    smiles=smi,
                    target=target_cfg,
                    engines=dock_engines,
                    execution_mode=req.execution_mode,
                )
                md_sim = getattr(pipeline_runner, "md_sim", None) or MDSimulator()
                md_res = md_sim.simulate(
                    pose=poses[0],
                    duration_ns=duration_ns,
                    temperature_k=temp_k,
                    engine=engine,
                    execution_mode=req.execution_mode,
                )
                dumped = md_res.model_dump()
                compact = {
                    k: v
                    for k, v in dumped.items()
                    if k not in ("openmm_script", "slurm_script", "execution_artifact")
                }
                structured = {
                    "module": "md",
                    "target": target_cfg.model_dump(),
                    "md_results": [dumped],
                }
                return {
                    "tool": name,
                    "tools_invoked": [poses[0].engine, f"{engine} MD"],
                    "summary": f"Simulated {duration_ns} ns {engine} MD (LigRMSD={md_res.mean_ligand_rmsd_a} Å)",
                    "structured": structured,
                    "llm_payload": compact,
                }

            if name == "calculate_free_energy":
                smi = str(args.get("smiles") or _extract_smiles_from_message(req.message) or default_smi)
                duration_ns = max(1.0, min(500.0, float(args.get("duration_ns", 20.0))))
                dock_engines = ["CovDocker"] if cov_res else ["AutoDock-Vina"]
                poses = run_docking_suite(
                    mol_id="MOL-001",
                    smiles=smi,
                    target=target_cfg,
                    engines=dock_engines,
                    execution_mode=req.execution_mode,
                )
                md_sim = getattr(pipeline_runner, "md_sim", None) or MDSimulator()
                md_res = md_sim.simulate(pose=poses[0], duration_ns=duration_ns, execution_mode=req.execution_mode)
                fe_calc = getattr(pipeline_runner, "fe_calc", None) or FreeEnergyCalculator()
                fe_res = fe_calc.calculate(pose=poses[0], md_result=md_res, execution_mode=req.execution_mode)
                dumped = fe_res.model_dump()
                compact = {k: v for k, v in dumped.items() if k != "execution_artifact"}
                structured = {
                    "module": "free_energy",
                    "target": target_cfg.model_dump(),
                    "free_energy_results": [dumped],
                }
                return {
                    "tool": name,
                    "tools_invoked": [poses[0].engine, "OpenMM MD", "OpenFE ABFE + MM-GBSA"],
                    "summary": f"Computed ΔG(FEP)={fe_res.dg_fep_kcal} kcal/mol, Kd={fe_res.predicted_kd_nm} nM",
                    "structured": structured,
                    "llm_payload": compact,
                }

            if name == "detect_binding_pockets":
                top_k = max(1, min(20, int(args.get("top_k", 5))))
                pockets = detect_binding_pockets(pdb_id=pdb_id, top_k=top_k)
                structured = {
                    "module": "detect_pockets",
                    "pdb_id": pdb_id,
                    "count": len(pockets),
                    "pockets": pockets,
                }
                return {
                    "tool": name,
                    "tools_invoked": ["Blind 3D Cavity Detector"],
                    "summary": f"Detected {len(pockets)} pockets on {pdb_id}",
                    "structured": structured,
                    "llm_payload": {"pdb_id": pdb_id, "pockets": pockets[:5]},
                }

            if name == "analyze_pharmacophore":
                ref_smi = str(args.get("reference_smiles") or _extract_smiles_from_message(req.message) or default_smi)
                pharma = extract_pharmacophore(ref_smi)
                cand_list = args.get("candidate_smiles")
                screening_results: list[dict[str, Any]] = []
                if isinstance(cand_list, list) and cand_list:
                    from modules.pharmacophore import screen_pharmacophore

                    cands = [{"mol_id": f"CAND-{i:03d}", "smiles": str(s)} for i, s in enumerate(cand_list[:50], start=1)]
                    screening_results = screen_pharmacophore(
                        reference_smiles=ref_smi,
                        candidates=cands,
                        min_fit_score=float(args.get("min_fit_score", 0.4)),
                    )
                structured = {
                    "module": "pharmacophore",
                    "reference_smiles": ref_smi,
                    "pharmacophore": pharma,
                    "screening_results": screening_results,
                }
                return {
                    "tool": name,
                    "tools_invoked": ["RDKit 3D Pharmacophore"],
                    "summary": f"Extracted {pharma.get('total_features', 0)} 3D pharmacophore features",
                    "structured": structured,
                    "llm_payload": {
                        "total_features": pharma.get("total_features"),
                        "feature_counts": pharma.get("feature_counts"),
                        "screening_results": screening_results[:10],
                    },
                }

            if name == "analyze_biologics":
                ext_h, ext_l = _extract_protein_sequences_from_message(req.message)
                seq = str(args.get("sequence") or ext_h or _DEFAULT_TRASTUZUMAB_VH)
                light_seq = args.get("light_chain_sequence")
                if light_seq is None and args.get("sequence") is None:
                    light_seq = ext_l
                seq_name = str(args.get("name") or "Agent-Biologic-Candidate")
                is_ab = bool(args.get("is_antibody", True))
                sig = inspect.signature(analyze_biologic_sequence)
                bio_kwargs: dict[str, Any] = {
                    "sequence": seq,
                    "name": seq_name,
                    "is_antibody": is_ab,
                }
                if "light_chain_sequence" in sig.parameters and light_seq:
                    bio_kwargs["light_chain_sequence"] = str(light_seq)
                bio_res = analyze_biologic_sequence(**bio_kwargs)
                compact = {
                    k: v
                    for k, v in bio_res.items()
                    if k not in ("hydropathy_profile", "sasa_3d_profile")
                }
                structured = {"module": "biologics", "biologics_result": bio_res}
                return {
                    "tool": name,
                    "tools_invoked": ["Biologics Developability Engine"],
                    "summary": f"Biologics score {bio_res.get('developability_score')}/100 ({bio_res.get('developability_grade')})",
                    "structured": structured,
                    "llm_payload": compact,
                }

            return {
                "tool": name,
                "tools_invoked": [],
                "summary": f"Unknown tool '{name}'",
                "structured": {},
                "llm_payload": {"error": f"Unknown tool '{name}'"},
            }
        except Exception as exc:
            logger.warning("Tool execution error (%s): %s", name, exc)
            return {
                "tool": name,
                "tools_invoked": [],
                "summary": f"Tool '{name}' failed: {exc}",
                "structured": {},
                "llm_payload": {"error": str(exc)},
            }

    def _call_local_llm(
        self,
        user_prompt: str,
        requested_model: str | None = None,
        history: list[dict[str, str]] | None = None,
        *,
        req: AgentChatRequest | None = None,
        use_tools: bool = False,
        tool_trace: dict[str, Any] | None = None,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
        pipeline_runner: Any | None = None,
    ) -> tuple[str | None, str, str]:
        """Call local LLM via Ollama /api/chat or OpenAI-compatible /v1/chat/completions with optional tool-calling loop."""
        backend, models = self._detect_local_backend()
        if backend == "none":
            return None, "none", requested_model or self.local_model or "none"

        chosen_model = self._pick_local_model(models, requested_model)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}] + self._build_messages(
            user_prompt, history
        )
        client = self._get_client()
        tools_enabled = bool(use_tools and req is not None)
        openai_tools = _to_openai_tools() if tools_enabled else None

        if not tools_enabled:
            for attempt in range(2):
                try:
                    if backend == "ollama":
                        resp = client.post(
                            f"{self.local_base_url}/api/chat",
                            json={"model": chosen_model, "messages": messages, "stream": False},
                            timeout=90.0,
                        )
                        resp.raise_for_status()
                        text = resp.json().get("message", {}).get("content", "").strip()
                        self._last_error = None
                        return (text or None), "local-llm-ollama", chosen_model

                    chat_url = (
                        f"{self.local_base_url}/chat/completions"
                        if self.local_base_url.endswith("/v1")
                        else f"{self.local_base_url}/v1/chat/completions"
                    )
                    post_kwargs: dict[str, Any] = {
                        "json": {"model": chosen_model, "messages": messages, "temperature": 0.3},
                        "timeout": 90.0,
                    }
                    openai_headers = self._local_openai_headers()
                    if openai_headers:
                        post_kwargs["headers"] = openai_headers
                    resp = client.post(chat_url, **post_kwargs)
                    resp.raise_for_status()
                    choices = resp.json().get("choices", [])
                    text = choices[0].get("message", {}).get("content", "").strip() if choices else ""
                    self._last_error = None
                    return (text or None), "local-llm-openai", chosen_model
                except httpx.HTTPStatusError as exc:
                    self._last_error = f"Local LLM HTTP {exc.response.status_code}"
                    logger.warning("Local LLM HTTP error (%s): %s", chosen_model, exc)
                    if exc.response.status_code in (429, 502, 503) and attempt == 0:
                        time.sleep(0.4)
                        continue
                    return None, backend, chosen_model
                except Exception as exc:
                    self._last_error = f"Local LLM error: {exc}"
                    logger.warning("Local LLM call failed (%s): %s", chosen_model, exc)
                    return None, backend, chosen_model
            return None, backend, chosen_model

        # Multi-step tool-calling loop (max 4 steps)
        provider_tag = "local-llm-ollama" if backend == "ollama" else "local-llm-openai"
        for step in range(4):
            allow_tools_now = openai_tools is not None and step < 3
            try:
                if backend == "ollama":
                    body: dict[str, Any] = {"model": chosen_model, "messages": messages, "stream": False}
                    if allow_tools_now:
                        body["tools"] = openai_tools
                    resp = client.post(f"{self.local_base_url}/api/chat", json=body, timeout=90.0)
                    if resp.status_code in (400, 404, 422, 501) and allow_tools_now:
                        openai_tools = None
                        body.pop("tools", None)
                        resp = client.post(f"{self.local_base_url}/api/chat", json=body, timeout=90.0)
                    resp.raise_for_status()
                    msg = resp.json().get("message", {}) or {}
                else:
                    chat_url = (
                        f"{self.local_base_url}/chat/completions"
                        if self.local_base_url.endswith("/v1")
                        else f"{self.local_base_url}/v1/chat/completions"
                    )
                    body = {"model": chosen_model, "messages": messages, "temperature": 0.3}
                    if allow_tools_now:
                        body["tools"] = openai_tools
                        body["tool_choice"] = "auto"
                    post_kwargs = {"json": body, "timeout": 90.0}
                    openai_headers = self._local_openai_headers()
                    if openai_headers:
                        post_kwargs["headers"] = openai_headers
                    resp = client.post(chat_url, **post_kwargs)
                    if resp.status_code in (400, 404, 422, 501) and allow_tools_now:
                        openai_tools = None
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
                        post_kwargs["json"] = body
                        resp = client.post(chat_url, **post_kwargs)
                    resp.raise_for_status()
                    choices = resp.json().get("choices", [])
                    msg = choices[0].get("message", {}) if choices else {}

                tool_calls = msg.get("tool_calls") or []
                content_text = str(msg.get("content") or "").strip()
                if not tool_calls or not allow_tools_now:
                    self._last_error = None
                    return (content_text or None), provider_tag, chosen_model

                messages.append({"role": "assistant", "content": content_text, "tool_calls": tool_calls})
                for idx, tc in enumerate(tool_calls):
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "").strip()
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict):
                        fn_args = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            fn_args = json.loads(raw_args)
                        except Exception:
                            fn_args = {}
                    else:
                        fn_args = {}

                    if event_callback is not None:
                        event_callback("tool_start", {"tool": fn_name, "args": fn_args})
                    exec_res = self._execute_tool_call(fn_name, fn_args, req, pipeline_runner=pipeline_runner)
                    self._accumulate_tool_trace(tool_trace, exec_res)
                    if event_callback is not None:
                        event_callback(
                            "tool_result",
                            {
                                "tool": fn_name,
                                "tools_invoked": exec_res["tools_invoked"],
                                "summary": exec_res["summary"],
                            },
                        )
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "content": json.dumps(exec_res["llm_payload"], ensure_ascii=False),
                    }
                    if tc.get("id"):
                        tool_msg["tool_call_id"] = tc["id"]
                    else:
                        tool_msg["tool_call_id"] = f"call_{step}_{idx}"
                    messages.append(tool_msg)
            except httpx.HTTPStatusError as exc:
                self._last_error = f"Local LLM HTTP {exc.response.status_code}"
                logger.warning("Local LLM tool-calling HTTP error (%s): %s", chosen_model, exc)
                return None, backend, chosen_model
            except Exception as exc:
                self._last_error = f"Local LLM error: {exc}"
                logger.warning("Local LLM tool-calling failed (%s): %s", chosen_model, exc)
                return None, backend, chosen_model

        return None, backend, chosen_model

    @staticmethod
    def _format_pipeline_context(ctx: dict[str, Any] | None) -> str:
        if not ctx:
            return ""
        target = ctx.get("target") or {}
        leads = (ctx.get("lead_ranking") or [])[:5]
        adme_list = (ctx.get("adme_results") or [])[:5]
        md_list = (ctx.get("md_results") or [])[:5]
        fe_list = (ctx.get("free_energy_results") or [])[:5]
        funnel = ctx.get("funnel_counts") or {}

        if not any([target, leads, adme_list, md_list, fe_list, funnel]):
            return ""

        lines: list[str] = []
        if target:
            lines.append(
                f"Current Dashboard Target: {target.get('target_name', 'N/A')} "
                f"(PDB: {target.get('pdb_id', 'N/A')}, Covalent: {target.get('covalent_residue', 'None')}, "
                f"Center: {target.get('binding_site_center', 'Crystal Auto')})"
            )
        if funnel:
            lines.append(f"Pipeline Funnel Counts: {funnel}")

        if leads:
            lines.append("Top Lead Ranking:")
            for lead in leads:
                lines.append(
                    f"- Rank #{lead.get('rank')} {lead.get('mol_id')}: SMILES={lead.get('smiles')}, "
                    f"Warhead={lead.get('warhead_type')}, CovDock={lead.get('covdocker_kcal')} kcal/mol, "
                    f"AutoDock={lead.get('autodock_kcal')} kcal/mol, ADME={lead.get('adme_score')}/100, "
                    f"LogS={lead.get('esol_logs')}, MD_RMSD={lead.get('md_ligand_rmsd_a')} A, "
                    f"Stab={lead.get('pocket_stability_score')}/100, dG_FEP={lead.get('dg_fep_kcal')} kcal/mol, "
                    f"Kd={lead.get('predicted_kd_nm')} nM, kinact/Ki={lead.get('kinact_ki_m_inv_s_inv')}, "
                    f"Score={lead.get('overall_lead_score')}/100"
                )

        if adme_list:
            lines.append("ADME & Toxicity Details:")
            for a in adme_list:
                cyp = a.get("cyp_inhibition") or {}
                high_cyp = [k for k, v in cyp.items() if isinstance(v, (int, float)) and v >= 0.45]
                alerts = a.get("pains_alerts") or []
                lines.append(
                    f"- {a.get('mol_id')}: MW={a.get('mw')}, LogP={a.get('logp')}, TPSA={a.get('tpsa')}, "
                    f"LogS={a.get('esol_logs')} ({a.get('solubility_class')}, {a.get('solubility_mg_ml')} mg/mL), "
                    f"HIA={a.get('hia_prob')}, BBB={a.get('bbb_prob')}, hERG={a.get('herg_risk')}, "
                    f"Ames={a.get('ames_prob')}, DILI={a.get('dili_prob')}, "
                    f"HighCYP={high_cyp or 'None'}, PAINS={alerts or 'None'}"
                )

        if md_list:
            lines.append("MD Stability Details:")
            for m in md_list:
                lines.append(
                    f"- {m.get('mol_id')} ({m.get('engine')}, {m.get('duration_ns')} ns): "
                    f"ProtRMSD={m.get('mean_protein_rmsd_a')} A, LigRMSD={m.get('mean_ligand_rmsd_a')} A, "
                    f"Drift={m.get('ligand_rmsd_drift_a')} A, HBondOcc={m.get('hbond_occupancy')}, "
                    f"Stability={m.get('pocket_stability_score')}/100"
                )

        if fe_list:
            lines.append("Free Energy & Residue Hotspots:")
            for fe in fe_list:
                decomp = fe.get("per_residue_decomposition") or {}
                top_hotspots = ", ".join(f"{k}:{v}" for k, v in list(decomp.items())[:5])
                lines.append(
                    f"- {fe.get('mol_id')}: dG_FEP={fe.get('dg_fep_kcal')} +/- {fe.get('dg_fep_uncertainty_kcal')} kcal/mol, "
                    f"MM-GBSA={fe.get('dg_mmgbsa_kcal')} (vdW={fe.get('vdw_term_kcal')}, Elec={fe.get('elec_term_kcal')}, "
                    f"Pol={fe.get('polar_solvation_kcal')}, SASA={fe.get('nonpolar_sasa_kcal')}, -TdS={fe.get('entropy_tds_kcal')}), "
                    f"Hotspots=[{top_hotspots}]"
                )

        return "\n".join(lines)

    def _call_llm(
        self,
        user_prompt: str,
        llm_provider: str = "auto",
        local_model: str | None = None,
        history: list[dict[str, str]] | None = None,
        *,
        req: AgentChatRequest | None = None,
        use_tools: bool = False,
        tool_trace: dict[str, Any] | None = None,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
        pipeline_runner: Any | None = None,
    ) -> tuple[str | None, str, str]:
        """Dispatch prompt to Anthropic Claude or Local LLM according to llm_provider."""
        if llm_provider == "rule":
            return None, "claude-science-local-orchestrator", f"{self.model} (local-reasoning-mode)"

        if llm_provider == "anthropic":
            text = self._call_anthropic(
                user_prompt,
                history=history,
                req=req,
                use_tools=use_tools,
                tool_trace=tool_trace,
                event_callback=event_callback,
                pipeline_runner=pipeline_runner,
            )
            if text:
                return text, "anthropic-live", self.model
            return None, "anthropic-unavailable", self.model

        if llm_provider == "local":
            text, provider_tag, used_model = self._call_local_llm(
                user_prompt,
                requested_model=local_model,
                history=history,
                req=req,
                use_tools=use_tools,
                tool_trace=tool_trace,
                event_callback=event_callback,
                pipeline_runner=pipeline_runner,
            )
            if text:
                return text, provider_tag, used_model
            return None, "local-llm-unavailable", used_model

        # auto: try Anthropic if key configured, otherwise try Local LLM
        if self.is_live:
            text = self._call_anthropic(
                user_prompt,
                history=history,
                req=req,
                use_tools=use_tools,
                tool_trace=tool_trace,
                event_callback=event_callback,
                pipeline_runner=pipeline_runner,
            )
            if text:
                return text, "anthropic-live", self.model

        text, provider_tag, used_model = self._call_local_llm(
            user_prompt,
            requested_model=local_model,
            history=history,
            req=req,
            use_tools=use_tools,
            tool_trace=tool_trace,
            event_callback=event_callback,
            pipeline_runner=pipeline_runner,
        )
        if text:
            return text, provider_tag, used_model

        return None, "claude-science-local-orchestrator", f"{self.model} (local-reasoning-mode)"

    def _call_anthropic(
        self,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
        *,
        req: AgentChatRequest | None = None,
        use_tools: bool = False,
        tool_trace: dict[str, Any] | None = None,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
        pipeline_runner: Any | None = None,
    ) -> str | None:
        if not self.api_key:
            return None
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        messages: list[dict[str, Any]] = list(self._build_messages(user_prompt, history))
        client = self._get_client()
        tools_enabled = bool(use_tools and req is not None)
        anthropic_tools = _to_anthropic_tools() if tools_enabled else None

        if not tools_enabled:
            payload = {
                "model": self.model,
                "max_tokens": 1536,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            }
            for attempt in range(2):
                try:
                    resp = client.post(
                        "https://api.anthropic.com/v1/messages",
                        json=payload,
                        headers=headers,
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    blocks = data.get("content", [])
                    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                    self._last_error = None
                    return "\n".join(texts).strip() or None
                except httpx.HTTPStatusError as exc:
                    self._last_error = f"Anthropic HTTP {exc.response.status_code}"
                    logger.warning("Anthropic API HTTP error: %s", exc)
                    if exc.response.status_code in (429, 502, 503, 529) and attempt == 0:
                        time.sleep(0.4)
                        continue
                    return None
                except Exception as exc:
                    self._last_error = f"Anthropic error: {exc}"
                    logger.warning("Anthropic API call failed: %s", exc)
                    return None
            return None

        # Multi-step tool-calling loop (max 4 steps)
        for step in range(4):
            allow_tools_now = anthropic_tools is not None and step < 3
            payload = {
                "model": self.model,
                "max_tokens": 1536,
                "system": SYSTEM_PROMPT,
                "messages": messages,
            }
            if allow_tools_now:
                payload["tools"] = anthropic_tools

            try:
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    json=payload,
                    headers=headers,
                    timeout=30.0,
                )
                if resp.status_code in (400, 422) and allow_tools_now:
                    anthropic_tools = None
                    payload.pop("tools", None)
                    resp = client.post(
                        "https://api.anthropic.com/v1/messages",
                        json=payload,
                        headers=headers,
                        timeout=30.0,
                    )
                resp.raise_for_status()
                data = resp.json()
                blocks = data.get("content", [])
                texts = [b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text")]
                tool_uses = [b for b in blocks if b.get("type") == "tool_use"]

                if not tool_uses or not allow_tools_now:
                    self._last_error = None
                    return "\n".join(texts).strip() or None

                messages.append({"role": "assistant", "content": blocks})
                tool_result_blocks: list[dict[str, Any]] = []
                for idx, tb in enumerate(tool_uses):
                    t_name = str(tb.get("name") or "").strip()
                    t_args = tb.get("input") if isinstance(tb.get("input"), dict) else {}
                    t_id = str(tb.get("id") or f"toolu_{step}_{idx}")
                    if event_callback is not None:
                        event_callback("tool_start", {"tool": t_name, "args": t_args})
                    exec_res = self._execute_tool_call(t_name, t_args, req, pipeline_runner=pipeline_runner)
                    self._accumulate_tool_trace(tool_trace, exec_res)
                    if event_callback is not None:
                        event_callback(
                            "tool_result",
                            {
                                "tool": t_name,
                                "tools_invoked": exec_res["tools_invoked"],
                                "summary": exec_res["summary"],
                            },
                        )
                    tool_result_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": t_id,
                            "content": json.dumps(exec_res["llm_payload"], ensure_ascii=False),
                        }
                    )
                messages.append({"role": "user", "content": tool_result_blocks})
            except httpx.HTTPStatusError as exc:
                self._last_error = f"Anthropic HTTP {exc.response.status_code}"
                logger.warning("Anthropic API tool-calling HTTP error: %s", exc)
                return None
            except Exception as exc:
                self._last_error = f"Anthropic error: {exc}"
                logger.warning("Anthropic API tool-calling failed: %s", exc)
                return None
        return None

    def summarize_pipeline(
        self,
        report: PipelineReport,
        llm_provider: str = "auto",
        local_model: str | None = None,
    ) -> str:
        """Generate medicinal chemistry SAR & BioNeMo workflow synthesis using unified _call_llm()."""
        top_leads = report.lead_ranking[:3]
        lead_lines = "\n".join(
            f"- Rank #{lead.rank} {lead.mol_id}: SMILES={lead.smiles}, Warhead={lead.warhead_type or 'Non-covalent'}, "
            f"CovDock={lead.covdocker_kcal} kcal/mol, AutoDock={lead.autodock_kcal} kcal/mol, "
            f"ADME={lead.adme_score}/100 (LogS={lead.esol_logs}), MD_LigRMSD={lead.md_ligand_rmsd_a} A, "
            f"dG_FEP={lead.dg_fep_kcal} kcal/mol (Kd={lead.predicted_kd_nm} nM)"
            for lead in top_leads
        )
        prompt = (
            f"Target: {report.target.target_name} (PDB {report.target.pdb_id}, Covalent={report.target.covalent_residue})\n"
            f"Funnel: {report.funnel_counts}\n"
            f"Top Ranked Leads:\n{lead_lines}\n"
            "Provide a concise SAR analysis, warhead/ADME tradeoff review, MD stability assessment, and 2 concrete optimization recommendations."
        )
        live_text, provider_tag, used_model = self._call_llm(
            prompt,
            llm_provider=llm_provider,
            local_model=local_model,
        )
        if live_text:
            self._last_summary_meta = (provider_tag, used_model)
            return live_text

        self._last_summary_meta = ("claude-science-local-orchestrator", f"{self.model} (local-reasoning-mode)")
        if not top_leads:
            return "Pipeline completed, but no candidates passed the configured ADME/solubility filters. Consider relaxing `min_esol_logs` or `adme_min_score`."

        best = top_leads[0]
        cov_note = (
            f"共價彈頭 `{best.warhead_type}` 與 `{report.target.covalent_residue}` 形成穩定共價鍵結合 (CovDock={best.covdocker_kcal} kcal/mol, k_inact/K_I={best.kinact_ki_m_inv_s_inv} M^-1 s^-1)。"
            if best.covdocker_kcal is not None and best.warhead_type
            else f"非共價結合親和力表現佳 (AutoDock={best.autodock_kcal} kcal/mol)。"
        )
        return (
            f"### Anthropic Claude + BioNeMo SAR 分析摘要\n"
            f"- **最佳候選先導化合物**: `{best.mol_id}` (綜合評分 **{best.overall_lead_score}/100**)，預測結合自由能 **ΔG(FEP) = {best.dg_fep_kcal} kcal/mol** ($K_d$ ≈ **{best.predicted_kd_nm} nM**)。\n"
            f"- **對接與結合模式**: {cov_note}\n"
            f"- **溶解度與 ADME 評估**: ADME 評分 **{best.adme_score}/100**，ESOL LogS = **{best.esol_logs}** ({best.solubility_mg_ml} mg/mL)。\n"
            f"- **MD 動力學穩定度**: OpenMM 模擬顯示配體平均 RMSD 為 **{best.md_ligand_rmsd_a} Å**，口袋穩定性 **{best.pocket_stability_score}/100**。\n"
            f"- **下一步優化建議**: 建議針對 `{best.mol_id}` 的溶劑暴露區引入極性 Morpholine 或 Azetidine 片段以進一步提升水溶性，並對 Top-2 候選物執行 100 ns GPU 延長 MD 與 OpenFE RBFE 相對自由能微擾驗證。"
        )

    @staticmethod
    def _classify_intent(message: str, extracted_smiles: str | None) -> str:
        """Distinguish explicit computation/tool requests from explanatory/analytical Q&A across Modules 1–8."""
        msg_lower = message.lower()
        heavy_seq, _ = _extract_protein_sequences_from_message(message)

        explanatory_cues = (
            "為什麼", "為何", "什麼是", "原理", "機制", "差別", "差異", "優缺點",
            "解釋", "說明", "介紹", "意味著", "代表什麼", "是否適合", "如何運作",
            "why ", "what is ", "what are ", "how does ", "how do ", "explain ",
            "describe ", "difference between", "tell me about",
        )
        imperative_verbs = (
            "執行", "啟動", "運行", "跑一下", "跑一次", "開始", "幫我", "請幫",
            "計算", "運算", "進行", "設計", "生成", "產生", "篩選",
            "偵測", "探測", "尋找", "找一下", "擷取", "提取", "分析", "評估", "掃描", "檢查",
            "run ", "execute ", "launch ", "start ", "compute ", "calculate ",
            "predict ", "generate ", "design ", "perform ", "simulate ",
            "detect ", "find ", "extract ", "analyze ", "analyse ", "assess ", "evaluate ", "scan ",
        )
        strong_launch_verbs = (
            "執行", "啟動", "運行", "跑一下", "跑一次", "幫我跑", "幫我算",
            "幫我生成", "幫我產生", "幫我篩選", "幫我對接", "幫我設計",
            "幫我偵測", "幫我分析", "幫我評估", "幫我擷取", "幫我提取",
            "run ", "execute ", "launch ", "start ",
        )

        has_explanatory = any(cue in msg_lower for cue in explanatory_cues)
        has_strong_launch = any(v in msg_lower for v in strong_launch_verbs)
        has_imperative = has_strong_launch or any(v in msg_lower for v in imperative_verbs)

        if has_explanatory and not has_strong_launch:
            return "qa"

        full_pipeline_cues = (
            "完整", "管線", "全流程", "端到端", "5 階段", "5階段", "五階段",
            "pipeline", "workflow", "end-to-end", "full run",
        )
        if any(cue in msg_lower for cue in full_pipeline_cues) and (has_imperative or "pipeline" in msg_lower or "管線" in msg_lower):
            return "full_pipeline"

        stage_hits: list[str] = []
        if any(
            k in msg_lower
            for k in (
                "口袋", "結合口袋", "結合位點", "盲探測", "空腔",
                "binding pocket", "binding site", "blind pocket", "detect pocket", "pocket detection", "cavity",
            )
        ):
            stage_hits.append("detect_pockets")
        if any(k in msg_lower for k in ("藥效團", "藥效特徵", "pharmacophore")):
            stage_hits.append("pharmacophore")
        if (
            heavy_seq is not None
            or any(
                k in msg_lower
                for k in (
                    "抗體", "生物製劑", "蛋白序列", "可開發性", "聚集傾向", "人源化", "黏度風險",
                    "biologics", "antibody", "developability", "humanness", "ptm", "trastuzumab", "sap",
                )
            )
            or bool(re.search(r"\b(?:cdr|vh|vl|mab|igg)\b", msg_lower))
        ):
            stage_hits.append("biologics")

        if any(k in msg_lower for k in ("骨架", "生成", "產生", "類似物", "scaffold", "r_group", "r-group", "linker", "molmim", "reinvent", "de novo", "de_novo", "設計")):
            stage_hits.append("generate")
        adme_specific = any(k in msg_lower for k in ("adme", "溶解度", "esol", "logs", "毒性", "herg", "ames", "cyp", "solubility"))
        if adme_specific or (
            any(k in msg_lower for k in ("篩選", "screen"))
            and "pharmacophore" not in stage_hits
            and "biologics" not in stage_hits
        ):
            stage_hits.append("screen")
        if any(k in msg_lower for k in ("對接", "covdocker", "autodock", "vina", "diffdock", "docking")) or re.search(r"\bdock\b", msg_lower):
            stage_hits.append("dock")
        if any(k in msg_lower for k in ("分子動力學", "md模擬", "md 模擬", "openmm", "gromacs", "軌跡", "dynamics", "simulation")) or re.search(r"\bmd\b", msg_lower):
            stage_hits.append("md")
        if any(k in msg_lower for k in ("自由能", "fep", "mm-gbsa", "mmgbsa", "openfe", "親和力", "kinact", "free energy", "binding energy", "abfe")):
            stage_hits.append("free_energy")

        if not has_imperative:
            # Allow explicit single-module action when user provides SMILES or AA sequence with polite cue
            if heavy_seq is not None and ("biologics" in stage_hits):
                return "biologics"
            if extracted_smiles and stage_hits and any(w in msg_lower for w in ("請", "幫", "對 ", "針對")):
                return "full_pipeline" if len(stage_hits) >= 2 else stage_hits[0]
            return "qa"

        # Biologics / Pocket / Pharmacophore take precedence over small-molecule full_pipeline when requested
        if "biologics" in stage_hits and not any(k in stage_hits for k in ("dock", "md", "free_energy")):
            return "biologics"
        if "detect_pockets" in stage_hits and not any(k in stage_hits for k in ("generate", "dock", "md", "free_energy")):
            return "detect_pockets"
        if "pharmacophore" in stage_hits and not any(k in stage_hits for k in ("generate", "dock", "md", "free_energy")):
            return "pharmacophore"

        if len(stage_hits) >= 2:
            return "full_pipeline"
        if len(stage_hits) == 1:
            stage = stage_hits[0]
            if stage == "generate" and ("抑制劑" in msg_lower or "inhibitor" in msg_lower) and "骨架" not in msg_lower and "類似物" not in msg_lower:
                return "full_pipeline"
            return stage

        if "抑制劑" in msg_lower or "inhibitor" in msg_lower:
            return "full_pipeline"
        return "qa"

    def _run_single_module(
        self,
        intent: str,
        message: str,
        target_name: str,
        pdb_id: str,
        cov_res: str | None,
        smiles: str,
        req: AgentChatRequest,
        pipeline_runner: Any,
    ) -> tuple[str, list[str], dict[str, Any]]:
        """Execute a single targeted discovery module (Modules 1–8) and format a concise summary."""
        msg_lower = message.lower()
        target_cfg = TargetConfig(target_name=target_name, pdb_id=pdb_id, covalent_residue=cov_res)

        num_match = re.search(r"\b([1-9]|[12][0-9]|30)\s*(?:個|candidates?|molecules?|analogs?|種)\b", msg_lower)
        num_candidates = int(num_match.group(1)) if num_match else 5
        dur_match = re.search(r"\b(\d+(?:\.\d+)?)\s*ns\b", msg_lower)
        duration_ns = max(1.0, min(500.0, float(dur_match.group(1)))) if dur_match else 20.0

        if intent == "detect_pockets":
            topk_match = re.search(r"(?:top\s*|前\s*)([1-9]|1[0-9]|20)", msg_lower)
            top_k = int(topk_match.group(1)) if topk_match else 5
            pockets = detect_binding_pockets(pdb_id=pdb_id, top_k=top_k)
            lines = "\n".join(
                f"- **{p['pocket_id']}**: 中心 `{p['center']}` Å，體積 `{p['volume_a3']} Å³`，成藥性 `{p['druggability_score']}`"
                + (
                    f"，親核殘基 `{', '.join(p.get('nucleophilic_residues', [])[:4])}`"
                    if p.get("nucleophilic_residues")
                    else ""
                )
                for p in pockets[:5]
            )
            reply = (
                f"已完成 **Module 6 自動結合口袋偵測 (Blind Pocket Detection)**（Target: `{target_name}`, PDB `{pdb_id}`，共偵測 {len(pockets)} 個候選口袋）：\n\n"
                f"{lines or '- 未偵測到顯著凹腔口袋。'}"
            )
            return reply, ["Blind 3D Cavity Detector"], {
                "module": "detect_pockets",
                "pdb_id": pdb_id,
                "count": len(pockets),
                "pockets": pockets,
            }

        if intent == "pharmacophore":
            pharma = extract_pharmacophore(smiles)
            counts = pharma.get("feature_counts", {})
            count_summary = ", ".join(f"{k}: {v}" for k, v in counts.items() if v)
            feats = pharma.get("features", [])
            feat_lines = "\n".join(
                f"- `{f.get('id', 'F')}` **{f.get('family')}** ({f.get('type')}): 座標 `({f.get('x')}, {f.get('y')}, {f.get('z')})`"
                for f in feats[:6]
            )
            reply = (
                f"已完成 **Module 6 3D 藥效團特徵擷取**（SMILES: `{smiles}`，共 {len(feats)} 個 3D 特徵）：\n\n"
                f"- **特徵分佈**: {count_summary or '無顯著特徵'}\n"
                f"{feat_lines}"
            )
            return reply, ["RDKit 3D Pharmacophore"], {
                "module": "pharmacophore",
                "reference_smiles": smiles,
                "pharmacophore": pharma,
            }

        if intent == "biologics":
            heavy_seq, light_seq = _extract_protein_sequences_from_message(message)
            used_default = False
            if heavy_seq is None:
                heavy_seq = _DEFAULT_TRASTUZUMAB_VH
                used_default = True
                if any(k in msg_lower for k in ("雙鏈", "vh+vl", "vl", "輕鏈", "light chain", "dual")):
                    light_seq = _DEFAULT_TRASTUZUMAB_VL

            is_antibody = not any(k in msg_lower for k in ("非抗體", "一般蛋白", "enzyme", "non-antibody"))
            seq_name = "Trastuzumab-Fv" if (used_default and light_seq) else (
                "Trastuzumab-VH" if used_default else "Agent-Biologic-Candidate"
            )
            sig = inspect.signature(analyze_biologic_sequence)
            bio_kwargs: dict[str, Any] = {
                "sequence": heavy_seq,
                "name": seq_name,
                "is_antibody": is_antibody,
            }
            if "light_chain_sequence" in sig.parameters and light_seq:
                bio_kwargs["light_chain_sequence"] = light_seq
            bio_res = analyze_biologic_sequence(**bio_kwargs)
            ptm_sum = bio_res.get("ptm_summary") or {}
            cdr_ptm = ptm_sum.get("cdr_ptm_count")
            cdr_note = f"（其中 CDR 區熱點 `{cdr_ptm}` 處）" if cdr_ptm is not None else ""
            chain_mode = "VH+VL 雙鏈 Fv" if bio_res.get("is_dual_chain") else "單鏈序列"
            top_recs = "\n".join(f"- {rec}" for rec in (bio_res.get("engineering_recommendations") or [])[:3])
            reply = (
                f"已完成 **Module 8 生物製劑／抗體可開發性評估**（`{bio_res.get('name')}`，{chain_mode}，長度 `{bio_res.get('length')}` aa）：\n\n"
                f"- **可開發性綜合評分**: `{bio_res.get('developability_score')}/100`（等級 **{bio_res.get('developability_grade')}**）\n"
                f"- **理化性質**: MW=`{bio_res.get('mw_kda')} kDa`, pI=`{bio_res.get('isoelectric_point')}`, pH 7.4 淨電荷=`{bio_res.get('net_charge_ph74')}`, GRAVY=`{bio_res.get('gravy')}`\n"
                f"- **PTM 與聚集風險**: PTM 總計 `{ptm_sum.get('total', 0)}` 處（高風險 `{ptm_sum.get('high', 0)}`）{cdr_note}，SAP 聚集評分=`{bio_res.get('sap_score')}`，黏度風險=`{bio_res.get('viscosity_risk')}`，人源化=`{bio_res.get('humanness_score')}`\n"
                + (f"\n**工程優化建議**：\n{top_recs}" if top_recs else "")
            )
            return reply, ["Biologics Developability Engine"], {
                "module": "biologics",
                "biologics_result": bio_res,
            }

        if intent == "generate":
            generator = getattr(pipeline_runner, "generator", None) or SkeletonGenerator()
            mode = "covalent_focused" if "共價" in msg_lower or "covalent" in msg_lower else (
                "r_group" if "r-group" in msg_lower or "r_group" in msg_lower else "scaffold_hopping"
            )
            mols = generator.generate(
                seed_smiles=smiles,
                mode=mode,
                num_candidates=num_candidates,
                preserve_warhead=bool(cov_res),
            )
            lines = "\n".join(
                f"- `{m.mol_id}` ({m.warhead_type or 'Non-covalent'}): QED={m.qed}, SA={m.sa_score}, Sim={m.tanimoto_similarity}, SMILES=`{m.smiles}`"
                for m in mols[:5]
            )
            reply = (
                f"已完成 **Module 2 骨架生成**（Target: `{target_name}`, Mode: `{mode}`, 共 {len(mols)} 個候選分子）：\n\n"
                f"{lines}"
            )
            return reply, ["REINVENT4 / RDKit-Reaction"], {
                "module": "generate",
                "target": target_cfg.model_dump(),
                "generated_molecules": [m.model_dump() for m in mols],
            }

        if intent == "screen":
            screener = ADMEScreener()
            adme_list = screener.screen_batch([("MOL-001", smiles)])
            a = adme_list[0]
            reply = (
                f"已完成 **Module 3 溶解度與 ADME-Tox 篩選**（SMILES: `{smiles}`）：\n\n"
                f"- **ESOL LogS**: `{a.esol_logs}`（{a.solubility_mg_ml} mg/mL，分類 `{a.solubility_class}`）\n"
                f"- **ADME 評分**: `{a.adme_score}/100`（通過篩選: `{a.passed_filter}`，Lipinski 違規: `{a.lipinski_violations}`）\n"
                f"- **滲透性與風險**: HIA=`{a.hia_prob}`, BBB=`{a.bbb_prob}`, hERG=`{a.herg_risk}`, Ames=`{a.ames_prob}`, DILI=`{a.dili_prob}`"
            )
            return reply, ["ADMET-AI + RDKit ESOL"], {
                "module": "screen",
                "adme_results": [r.model_dump() for r in adme_list],
            }

        if intent == "dock":
            engines = ["CovDocker", "AutoDock-Vina"] if cov_res else ["AutoDock-Vina"]
            poses = run_docking_suite(
                mol_id="MOL-001",
                smiles=smiles,
                target=target_cfg,
                engines=engines,
                execution_mode=req.execution_mode,
            )
            lines = "\n".join(
                f"- **{p.engine}** (`{p.pose_id}`): 結合能 `{p.binding_energy_kcal} kcal/mol`, 共價=`{p.is_covalent}`"
                + (f" ({p.warhead_type}, {p.covalent_bond_distance_a} Å)" if p.covalent_bond_distance_a else "")
                for p in poses
            )
            reply = (
                f"已完成 **Module 1 分子對接**（Target: `{target_name}`, PDB `{pdb_id}`, 共價殘基 `{cov_res or 'None'}`）：\n\n"
                f"{lines}"
            )
            return reply, [p.engine for p in poses], {
                "module": "dock",
                "target": target_cfg.model_dump(),
                "docking_poses": [p.model_dump() for p in poses],
            }

        engines = ["CovDocker"] if cov_res else ["AutoDock-Vina"]
        poses = run_docking_suite(
            mol_id="MOL-001",
            smiles=smiles,
            target=target_cfg,
            engines=engines,
            execution_mode=req.execution_mode,
        )
        md_sim = getattr(pipeline_runner, "md_sim", None) or MDSimulator()
        md_res = md_sim.simulate(pose=poses[0], duration_ns=duration_ns, execution_mode=req.execution_mode)

        if intent == "md":
            reply = (
                f"已完成 **Module 4 分子動力學模擬**（Target: `{target_name}`, Pose: `{poses[0].pose_id}`, {duration_ns} ns）：\n\n"
                f"- **配體平均 RMSD**: `{md_res.mean_ligand_rmsd_a} Å`（漂移 `{md_res.ligand_rmsd_drift_a} Å`）\n"
                f"- **受體蛋白 RMSD**: `{md_res.mean_protein_rmsd_a} Å`\n"
                f"- **氫鍵佔有率 / 口袋穩定度**: `{md_res.hbond_occupancy}` / `{md_res.pocket_stability_score}/100`"
            )
            return reply, [poses[0].engine, "OpenMM MD"], {
                "module": "md",
                "target": target_cfg.model_dump(),
                "md_results": [md_res.model_dump()],
            }

        fe_calc = getattr(pipeline_runner, "fe_calc", None) or FreeEnergyCalculator()
        fe_res = fe_calc.calculate(pose=poses[0], md_result=md_res, execution_mode=req.execution_mode)
        reply = (
            f"已完成 **Module 5 結合自由能與動力學計算**（Target: `{target_name}`, Pose: `{poses[0].pose_id}`）：\n\n"
            f"- **ΔG (OpenFE FEP)**: `{fe_res.dg_fep_kcal} ± {fe_res.dg_fep_uncertainty_kcal} kcal/mol`\n"
            f"- **ΔG (MM-GBSA)**: `{fe_res.dg_mmgbsa_kcal} kcal/mol`（預測 $K_d$ ≈ `{fe_res.predicted_kd_nm} nM`）\n"
            + (
                f"- **共價動力學**: $K_I$=`{fe_res.ki_reversible_nm} nM`, $k_{{inact}}$=`{fe_res.kinact_s_inv} s^-1`, $k_{{inact}}/K_I$=`{fe_res.kinact_ki_m_inv_s_inv} M^-1 s^-1`"
                if fe_res.kinact_ki_m_inv_s_inv is not None
                else ""
            )
        )
        return reply, [poses[0].engine, "OpenMM MD", "OpenFE ABFE + MM-GBSA"], {
            "module": "free_energy",
            "target": target_cfg.model_dump(),
            "free_energy_results": [fe_res.model_dump()],
        }

    def _run_chat_core(
        self,
        req: AgentChatRequest,
        pipeline_runner: Any | None = None,
        event_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> AgentChatResponse:
        """Core chat orchestration supporting native multi-step tool calling with rule-based fallback."""
        if event_callback is not None:
            event_callback("status", {"stage": "analyzing", "message": "正在解析科學問題與評估模組工具..."})

        extracted_smiles = _extract_smiles_from_message(req.message)
        intent = self._classify_intent(req.message, extracted_smiles)
        target_name, pdb_id, cov_res, default_smiles = _detect_target_from_message(
            req.message, req.pipeline_context
        )
        effective_smiles = extracted_smiles or default_smiles

        if intent == "full_pipeline" and pipeline_runner is not None:
            tools_invoked = [
                "BioNeMo-MolMIM / REINVENT4",
                "ADMET-AI + RDKit ESOL",
                "CovDocker + AutoDock-Vina",
                "OpenMM MD",
                "OpenFE ABFE + MM-GBSA",
            ]
            if event_callback is not None:
                event_callback("tool_start", {"tool": "full_pipeline", "args": {"target": target_name, "pdb_id": pdb_id}})

            msg_lower = req.message.lower()
            num_match = re.search(r"\b([1-9]|[12][0-9]|30)\s*(?:個|candidates?|molecules?|analogs?|種)\b", msg_lower)
            num_candidates = int(num_match.group(1)) if num_match else 5
            dur_match = re.search(r"\b(\d+(?:\.\d+)?)\s*ns\b", msg_lower)
            md_duration = max(1.0, min(500.0, float(dur_match.group(1)))) if dur_match else 50.0

            dock_engines = ["CovDocker", "AutoDock-Vina"] if cov_res else ["AutoDock-Vina"]
            pipe_req = PipelineRequest(
                project_name=f"Claude-Agent-{target_name}",
                seed_smiles=effective_smiles,
                execution_mode=req.execution_mode,
                num_candidates=num_candidates,
                md_duration_ns=md_duration,
                md_top_k=min(2, num_candidates),
                docking_engines=dock_engines,
                llm_provider=req.llm_provider,
                local_model=req.local_model,
            )
            pipe_req.target.target_name = target_name
            pipe_req.target.pdb_id = pdb_id
            pipe_req.target.covalent_residue = cov_res

            report = pipeline_runner.run_pipeline(pipe_req)
            structured = report.model_dump()

            if event_callback is not None:
                event_callback(
                    "tool_result",
                    {
                        "tool": "full_pipeline",
                        "tools_invoked": tools_invoked,
                        "summary": f"Completed 5-stage pipeline for {target_name} ({report.run_id})",
                    },
                )

            claude_agent = getattr(pipeline_runner, "claude", self)
            provider_tag, used_model = (
                getattr(claude_agent, "_last_summary_meta", None)
                or self._last_summary_meta
                or ("claude-science-local-orchestrator", f"{self.model} (local-reasoning-mode)")
            )
            reply = (
                f"已透過 **Anthropic Claude Orchestrator + BioNeMo 平台** 自動串接執行 5 大開源模組"
                f"（Target: `{target_name}`, PDB `{pdb_id}`, 共價殘基 `{cov_res or 'None'}`）：\n\n"
                f"{report.claude_sar_summary}"
            )
            return AgentChatResponse(
                reply=reply,
                provider=provider_tag,
                model=used_model,
                tools_invoked=tools_invoked,
                structured_results=structured,
            )

        # Native LLM multi-step tool calling when provider is active and not explicitly forced to 'rule'
        llm_may_run = False
        if req.llm_provider == "anthropic":
            llm_may_run = self.is_live
        elif req.llm_provider == "local":
            llm_may_run = True
        elif req.llm_provider == "auto":
            if self.is_live:
                llm_may_run = True
            else:
                backend, models = self._detect_local_backend()
                llm_may_run = backend != "none" and len(models) > 0

        if llm_may_run and req.llm_provider != "rule":
            ctx_text = self._format_pipeline_context(req.pipeline_context)
            full_prompt = (
                f"{ctx_text}\n\nResearcher Question: {req.message}"
                if ctx_text
                else req.message
            )
            tool_trace: dict[str, Any] = {"tools_invoked": [], "structured_results": {}}
            live_reply, provider_tag, used_model = self._call_llm(
                full_prompt,
                llm_provider=req.llm_provider,
                local_model=req.local_model,
                history=req.history,
                req=req,
                use_tools=True,
                tool_trace=tool_trace,
                event_callback=event_callback,
                pipeline_runner=pipeline_runner,
            )
            if live_reply:
                invoked = tool_trace.get("tools_invoked") or []
                sr = self._postprocess_tool_trace(tool_trace)
                if invoked or intent == "qa":
                    return AgentChatResponse(
                        reply=live_reply,
                        provider=provider_tag,
                        model=used_model,
                        tools_invoked=invoked,
                        structured_results=sr if sr is not None else req.pipeline_context,
                    )

        # Rule-based single-module execution fallback
        if intent in ("generate", "screen", "dock", "md", "free_energy", "detect_pockets", "pharmacophore", "biologics"):
            if event_callback is not None:
                event_callback("tool_start", {"tool": intent, "args": {"target": target_name, "pdb_id": pdb_id}})
            reply, tools_invoked, structured = self._run_single_module(
                intent=intent,
                message=req.message,
                target_name=target_name,
                pdb_id=pdb_id,
                cov_res=cov_res,
                smiles=effective_smiles,
                req=req,
                pipeline_runner=pipeline_runner,
            )
            if event_callback is not None:
                event_callback(
                    "tool_result",
                    {"tool": intent, "tools_invoked": tools_invoked, "summary": f"Completed module {intent}"},
                )
            return AgentChatResponse(
                reply=reply,
                provider="claude-science-local-orchestrator",
                model=f"{self.model} (tool-execution)",
                tools_invoked=tools_invoked,
                structured_results=structured,
            )

        ctx_text = self._format_pipeline_context(req.pipeline_context)
        full_prompt = (
            f"{ctx_text}\n\nResearcher Question: {req.message}"
            if ctx_text
            else req.message
        )
        live_reply, provider_tag, used_model = self._call_llm(
            full_prompt,
            llm_provider=req.llm_provider,
            local_model=req.local_model,
            history=req.history,
        )
        if live_reply:
            return AgentChatResponse(
                reply=live_reply,
                provider=provider_tag,
                model=used_model,
                tools_invoked=[],
                structured_results=req.pipeline_context,
            )

        unavailable_hint = ""
        if req.llm_provider == "local":
            detail = f"（{self._last_error}）" if self._last_error else ""
            unavailable_hint = f"\n\n> ⚠️ 無法連線至本機 / OpenAI 相容 LLM 伺服器{detail}（預設 `{self.local_base_url}`），請確認服務已啟動或 `LOCAL_LLM_API_KEY` 已正確設定。"
        elif req.llm_provider == "anthropic":
            detail = f"（{self._last_error}）" if self._last_error else ""
            unavailable_hint = f"\n\n> ⚠️ 無法連線至 Anthropic API 或未偵測到有效的 `ANTHROPIC_API_KEY`{detail}，請確認 `.env` 設定。"

        fallback_reply = (
            "我是 **Anthropic Claude + NVIDIA BioNeMo 藥物開發科學助手**。目前平台已完整串接 **8 大開源計算模組**：\n"
            "1. **Docking (對接)**：`CovDocker`（Cys/Ser/Lys 共價彈頭對接）與 `AutoDock Vina / GPU`（非共價）\n"
            "2. **Skeleton Generative (骨架生成)**：`REINVENT 4 / DiffSBDD` 與 `BioNeMo MolMIM`\n"
            "3. **Screening (溶解度與 ADME 篩選)**：`ADMET-AI + RDKit`（ESOL LogS、HIA、BBB、CYP450、hERG/Ames）\n"
            "4. **MD (分子動力學)**：`OpenMM / GROMACS` 顯式溶劑平衡與 RMSD 軌跡穩定性驗證\n"
            "5. **Free Energy (親和力與自由能)**：`OpenFE ABFE` + `MM-GBSA` + 共價動力學 $k_{\\text{inact}}/K_I$\n"
            "6. **Pocket & 3D Pharmacophore (口袋偵測與藥效團)**：盲 3D 口袋偵測、多構象 3D 藥效團比對與 2D 交互作用圖\n"
            "7. **Virtual Screening (虛擬篩選)**：SDF/CSV/SMI 化合物庫多階段高通量篩選與平行對接\n"
            "8. **Biologics (生物製劑／抗體可開發性)**：VH+VL 雙鏈分析、CDR 區段 PTM 熱點、7-mer SAP 聚集與人源化評分\n\n"
            "您可以直接輸入例如：*「幫我偵測 6OIM 的結合口袋」*、*「擷取這個分子的 3D 藥效團」*、*「評估這段抗體序列的可開發性」*，或 *「針對 KRAS G12C 設計共價抑制劑並執行完整管線」*。"
            + unavailable_hint
        )
        return AgentChatResponse(
            reply=fallback_reply,
            provider="claude-science-local-orchestrator",
            model=f"{self.model} (local-reasoning-mode)",
            tools_invoked=[],
            structured_results=None,
        )

    def chat(self, req: AgentChatRequest, pipeline_runner: Any = None) -> AgentChatResponse:
        """Handle interactive natural-language scientific requests and invoke pipeline/module tools if needed."""
        return self._run_chat_core(req, pipeline_runner=pipeline_runner, event_callback=None)

    def chat_stream(self, req: AgentChatRequest, pipeline_runner: Any | None = None) -> Iterator[str]:
        """Synchronous SSE generator streaming status, tool_start, tool_result, token, and done events."""
        ev_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
        result_holder: dict[str, Any] = {}

        def _on_event(ev_type: str, payload: dict[str, Any]) -> None:
            ev_queue.put((ev_type, payload))

        def _worker() -> None:
            try:
                resp = self._run_chat_core(req, pipeline_runner=pipeline_runner, event_callback=_on_event)
                result_holder["response"] = resp
            except Exception as exc:
                result_holder["error"] = exc
            finally:
                ev_queue.put(None)

        worker_thread = threading.Thread(target=_worker, name="agent-sse-worker", daemon=True)
        worker_thread.start()

        while True:
            item = ev_queue.get()
            if item is None:
                break
            yield _sse_event(item[0], item[1])

        worker_thread.join(timeout=1.0)
        if "error" in result_holder:
            err = result_holder["error"]
            yield _sse_event("status", {"stage": "error", "message": str(err)})
            err_resp = AgentChatResponse(
                reply=f"Agent 執行過程發生錯誤：{err}",
                provider="claude-science-local-orchestrator",
                model=f"{self.model} (error)",
                tools_invoked=[],
                structured_results=None,
            )
            yield _sse_event("done", err_resp.model_dump())
            return

        resp: AgentChatResponse = result_holder["response"]
        text = resp.reply or ""
        chunk_size = 32
        for idx in range(0, len(text), chunk_size):
            yield _sse_event("token", {"text": text[idx : idx + chunk_size]})
        yield _sse_event("done", resp.model_dump())
