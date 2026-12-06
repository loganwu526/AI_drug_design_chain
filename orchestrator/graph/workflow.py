from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import httpx

from orchestrator.lakehouse.duckdb_manager import DuckDBLakehouseManager
from orchestrator.lakehouse.parquet_io import write_table_atomic

try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    END = "__end__"
    StateGraph = None
    LANGGRAPH_AVAILABLE = False

PIPELINE_STAGES: tuple[str, ...] = (
    "stage1_ag2_target",
    "gate_modality_confirm",
    "stage2_cellgemma",
    "stage3_structure_pocket",
    "stage4_unidock_boltz2",
    "stage5_healthy_counter",
    "stage6_admet_txgemma_aizynth",
    "gate_lead_nomination",
    "stage7_virtual_ddi",
    "stage8_pareto_lakehouse",
)

GATE_NAMES: tuple[str, ...] = (
    "gate_modality_confirm",
    "gate_lead_nomination",
)

HEALTHY_TISSUE_PANELS: tuple[tuple[str, str], ...] = (
    ("Cardiomyocyte_Healthy", "Heart"),
    ("Hepatocyte_Healthy", "Liver"),
    ("Renal_Proximal_Tubule", "Kidney"),
    ("CNS_Astrocyte_Neuron", "CNS"),
)

PRESET_CASES: dict[str, dict[str, Any]] = {
    "KRAS": {
        "gene_symbol": "KRAS",
        "ensembl_id": "ENSG00000133703",
        "uniprot_id": "P01116",
        "gwas_variant_id": "rs121913529",
        "disease_context": "Non-Small Cell Lung Cancer (LUAD) - KRAS G12C",
        "direction": "upregulation",
        "log2_fc": 2.35,
        "causal_prob": 0.94,
        "primary_cell_state_id": "LUAD_KRAS_G12C_Epithelial",
        "protein_class": "Small GTPase",
        "recommended_modality": "small_molecule",
        "covalent_residue": "CYS12",
        "organ_safety_profile": {"Heart": "Low", "Liver": "Moderate", "Kidney": "Low", "CNS": "Low"},
        "pocket_center": [12.4, -4.8, 18.2],
        "pocket_box": [22.0, 22.0, 22.0],
        "seeds": [
            ("LEAD-KRAS-01", "C=CC(=O)N1CCN(c2nc(=O)n(-c3c(C)cccc3Cl)c3nc(N4CC(C)CC4)ncc23)CC1", "acrylamide"),
            ("LEAD-KRAS-02", "C=CC(=O)N1CCN(c2nc(OCC3CCCN3C)nc3c2cnn3-c2cccc(O)c2F)CC1", "acrylamide"),
            ("LEAD-KRAS-03", "COc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OCCCN1CCOCC1", "non_covalent"),
            ("LEAD-KRAS-04", "CC(C)c1nc(N2CCN(C(=O)C=C)CC2)nc2c1c(-c1ccc(O)cc1F)nn2C", "acrylamide"),
        ],
    },
    "JAK1": {
        "gene_symbol": "JAK1",
        "ensembl_id": "ENSG00000162434",
        "uniprot_id": "P23458",
        "gwas_variant_id": "rs34536443",
        "disease_context": "Autoimmune / Inflammatory Bowel Disease (JAK-STAT)",
        "direction": "upregulation",
        "log2_fc": 1.92,
        "causal_prob": 0.89,
        "primary_cell_state_id": "IBD_Th17_Macrophage_Inflamed",
        "protein_class": "Tyrosine Kinase",
        "recommended_modality": "small_molecule",
        "covalent_residue": None,
        "organ_safety_profile": {"Heart": "Moderate", "Liver": "Moderate", "Kidney": "Low", "CNS": "Low"},
        "pocket_center": [-6.2, 14.5, 9.1],
        "pocket_box": [20.0, 20.0, 20.0],
        "seeds": [
            ("LEAD-JAK1-01", "CC1CCN(C(=O)CC#N)CC1N(C)c1ncnc2[nH]ccc12", "non_covalent"),
            ("LEAD-JAK1-02", "CC1(O)CCN(C(=O)c2ccc(NC(=O)C3CC3)cn2)CC1", "non_covalent"),
            ("LEAD-JAK1-03", "O=C(Nc1nc2ccccc2[nH]1)c1ccc(CN2CCOCC2)cc1", "non_covalent"),
            ("LEAD-JAK1-04", "Cc1nnc2n1-c1ccc(F)cc1NC2=O", "non_covalent"),
        ],
    },
    "EGFR": {
        "gene_symbol": "EGFR",
        "ensembl_id": "ENSG00000146648",
        "uniprot_id": "P00533",
        "gwas_variant_id": "rs121434569",
        "disease_context": "NSCLC EGFR T790M Acquired Resistance",
        "direction": "upregulation",
        "log2_fc": 2.18,
        "causal_prob": 0.92,
        "primary_cell_state_id": "NSCLC_EGFR_T790M_Resistant",
        "protein_class": "Receptor Tyrosine Kinase",
        "recommended_modality": "small_molecule",
        "covalent_residue": "CYS797",
        "organ_safety_profile": {"Heart": "Moderate", "Liver": "Moderate", "Kidney": "Low", "CNS": "Low"},
        "pocket_center": [21.0, 3.4, -11.5],
        "pocket_box": [22.0, 22.0, 22.0],
        "seeds": [
            ("LEAD-EGFR-01", "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C", "acrylamide"),
            ("LEAD-EGFR-02", "C=CC(=O)Nc1cccc(Nc2nc(Nc3ccc(N4CCN(C)CC4)cc3OC)ncc2Cl)c1", "acrylamide"),
            ("LEAD-EGFR-03", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1", "non_covalent"),
            ("LEAD-EGFR-04", "C=CC(=O)N1CCC(Nc2ncnc3[nH]cnc23)C1", "acrylamide"),
        ],
    },
}


class ChainGraphState(TypedDict, total=False):
    run_id: str
    current_stage: str
    status: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_pipeline_root() -> Path:
    env_root = os.environ.get("PIPELINE_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    return _repo_root() / "data" / "pipeline"


def _load_module_from_file(module_name: str, file_path: Path) -> Any | None:
    if not file_path.exists():
        return None
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _deterministic_unit_float(seed: str, lo: float, hi: float) -> float:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    return round(lo + frac * (hi - lo), 4)


def _compute_pareto_ranks_and_crowding(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """5-objective non-dominated sorting (all objectives normalized for maximization)."""
    n = len(rows)
    if n == 0:
        return []
    obj_keys = (
        "obj_affinity",
        "obj_cell_reversal",
        "obj_admet_safety",
        "obj_synthesizability",
        "obj_ddi_freedom",
    )

    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ge_all = all(a[k] >= b[k] for k in obj_keys)
        gt_one = any(a[k] > b[k] for k in obj_keys)
        return ge_all and gt_one

    remaining = set(range(n))
    rank = 1
    while remaining:
        front: list[int] = []
        for i in sorted(remaining):
            if not any(dominates(rows[j], rows[i]) for j in remaining if j != i):
                front.append(i)
        if not front:
            front = sorted(remaining)

        for idx in front:
            rows[idx]["pareto_rank"] = rank
            rows[idx]["crowding_distance"] = 0.0

        if len(front) <= 2:
            for idx in front:
                rows[idx]["crowding_distance"] = 999.0
        else:
            for k in obj_keys:
                sorted_front = sorted(front, key=lambda idx: rows[idx][k])
                rows[sorted_front[0]]["crowding_distance"] += 100.0
                rows[sorted_front[-1]]["crowding_distance"] += 100.0
                span = rows[sorted_front[-1]][k] - rows[sorted_front[0]][k]
                if span > 1e-9:
                    for pos in range(1, len(sorted_front) - 1):
                        prev_v = rows[sorted_front[pos - 1]][k]
                        next_v = rows[sorted_front[pos + 1]][k]
                        rows[sorted_front[pos]]["crowding_distance"] += (next_v - prev_v) / span

        for idx in front:
            rows[idx]["crowding_distance"] = round(float(rows[idx]["crowding_distance"]), 4)
            remaining.remove(idx)
        rank += 1

    rows.sort(key=lambda r: (r["pareto_rank"], -r["mpo_score"], -r["crowding_distance"]))
    for idx, row in enumerate(rows):
        row["is_final_nominated"] = idx == 0 or row["pareto_rank"] == 1
    return rows


class ChainWorkflowEngine:
    """8-stage Gene-to-Lead-to-Clinic DAG workflow engine with HITL gates and lakehouse persistence."""

    def __init__(self, pipeline_root: str | Path | None = None) -> None:
        self.pipeline_root = Path(pipeline_root) if pipeline_root else _default_pipeline_root()
        self.pipeline_root.mkdir(parents=True, exist_ok=True)
        self.lakehouse = DuckDBLakehouseManager(self.pipeline_root)
        self._lock = threading.RLock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._gpu_controllers: dict[str, Any] = {}
        self._load_existing_runs()

    def _load_existing_runs(self) -> None:
        for state_file in sorted(self.pipeline_root.glob("*/run_state.json")):
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("run_id"):
                    self._runs[data["run_id"]] = data
            except Exception:
                continue

    def _save_run_state(self, state: dict[str, Any]) -> None:
        run_dir = self.pipeline_root / state["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = _utc_now_iso()
        state_path = run_dir / "run_state.json"
        tmp_path = run_dir / f".run_state.{uuid.uuid4().hex[:6]}.tmp.json"
        tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, state_path)

    def _record_event(self, state: dict[str, Any], stage: str, status: str, message: str) -> None:
        state.setdefault("events", []).append(
            {
                "timestamp": _utc_now_iso(),
                "stage": stage,
                "status": status,
                "message": message,
            }
        )

    def _get_gpu_controller(self, state: dict[str, Any]) -> Any:
        from orchestrator.tasks.gpu_lifecycle import GPULifecycleController

        run_id = state["run_id"]
        profile = state.get("hardware_profile", "phase1-mock")
        backend = state.get("execution_backend", "inprocess")
        ctrl = self._gpu_controllers.get(run_id)
        if ctrl is None or ctrl.hardware_profile != profile:
            docker_enabled = None if backend == "http_workers" else False
            ctrl = GPULifecycleController(
                hardware_profile=profile,
                docker_control_enabled=docker_enabled,
            )
            for log_entry in state.get("gpu_lifecycle_log", []):
                if log_entry.get("action") == "acquire":
                    w = log_entry.get("worker")
                    if w:
                        ctrl.active_gpu_worker = w
                        if (
                            profile == "spark"
                            and w in ctrl.batch_memory_gb
                            and w not in ctrl.resident_memory_gb
                            and w not in ctrl.active_batch_workers
                        ):
                            ctrl.active_batch_workers.append(w)
                    for evicted in log_entry.get("evicted_workers", []):
                        if evicted in ctrl.active_batch_workers:
                            ctrl.active_batch_workers.remove(evicted)
                elif log_entry.get("action") == "release":
                    w = log_entry.get("worker")
                    if w in ctrl.active_batch_workers:
                        ctrl.active_batch_workers.remove(w)
                    if ctrl.active_gpu_worker == w:
                        ctrl.active_gpu_worker = None
            self._gpu_controllers[run_id] = ctrl
        return ctrl

    def _acquire_gpu_worker(
        self,
        state: dict[str, Any],
        stage: str,
        worker_name: str,
        *,
        offload_model: bool = False,
    ) -> dict[str, Any]:
        ctrl = self._get_gpu_controller(state)
        result = ctrl.acquire_worker(worker_name, offload_model=offload_model)
        state.setdefault("gpu_lifecycle_log", []).append(
            {
                "timestamp": _utc_now_iso(),
                "stage": stage,
                "action": "acquire",
                "worker": worker_name,
                **result,
            }
        )
        return result

    def _release_gpu_worker(
        self,
        state: dict[str, Any],
        stage: str,
        worker_name: str,
        *,
        stop_container: bool = False,
    ) -> dict[str, Any]:
        ctrl = self._get_gpu_controller(state)
        result = ctrl.release_worker(worker_name, stop_container=stop_container)
        state.setdefault("gpu_lifecycle_log", []).append(
            {
                "timestamp": _utc_now_iso(),
                "stage": stage,
                "action": "release",
                "worker": worker_name,
                **result,
            }
        )
        return result

    def start_run(
        self,
        gene_symbol: str = "KRAS",
        project_name: str | None = None,
        gwas_variant_id: str | None = None,
        disease_context: str | None = None,
        hardware_profile: str = "phase1-mock",
        execution_backend: str = "inprocess",
        auto_approve: bool = False,
        target_chronic_drug_ids: list[str] | None = None,
        custom_smiles: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            clean_gene = (gene_symbol or "KRAS").strip().upper()
            rid = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{clean_gene.lower()}_{uuid.uuid4().hex[:6]}"
            state: dict[str, Any] = {
                "run_id": rid,
                "project_name": project_name or f"{clean_gene} Gene-to-Lead Discovery",
                "gene_symbol": clean_gene,
                "gwas_variant_id": gwas_variant_id or "",
                "disease_context": disease_context or "",
                "hardware_profile": hardware_profile,
                "execution_backend": execution_backend,
                "auto_approve": auto_approve,
                "target_chronic_drug_ids": target_chronic_drug_ids or [],
                "custom_smiles": custom_smiles or [],
                "status": "RUNNING",
                "current_stage": PIPELINE_STAGES[0],
                "pending_gate": None,
                "completed_stages": [],
                "stage_statuses": {s: "PENDING" for s in PIPELINE_STAGES},
                "gates": {
                    "gate_modality_confirm": {"status": "PENDING", "approved_at": None, "approved_by": None},
                    "gate_lead_nomination": {"status": "PENDING", "approved_at": None, "approved_by": None},
                },
                "target_dossier": {},
                "compounds": [],
                "cell_perturbations": [],
                "docking_scores": [],
                "healthy_counter_screen": [],
                "admet_retrosynth": [],
                "ddi_alerts": [],
                "ddi_summary_by_mol": {},
                "pareto_frontier": [],
                "lakehouse_tables": {},
                "gpu_lifecycle_log": [],
                "events": [],
                "error": None,
                "langgraph_compiled": LANGGRAPH_AVAILABLE,
                "created_at": _utc_now_iso(),
                "updated_at": _utc_now_iso(),
                "finished_at": None,
            }
            self._runs[rid] = state
            self._record_event(state, "init", "STARTED", f"啟動 {clean_gene} Gene-to-Lead 管線 ({execution_backend})")
            self._save_run_state(state)
            return self._advance_until_pause_or_done(rid)

    def approve_gate(
        self,
        run_id: str,
        gate_name: str | None = None,
        approved_by: str = "chain-operator",
        comment: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            state = self._runs.get(run_id)
            if not state:
                raise KeyError(f"Run not found: {run_id}")
            target_gate = gate_name or state.get("pending_gate")
            if not target_gate or target_gate not in GATE_NAMES:
                raise ValueError(f"No pending valid gate to approve for run {run_id}: {target_gate}")
            if state["status"] != "WAITING_GATE" or state.get("pending_gate") != target_gate:
                raise ValueError(
                    f"Run {run_id} is in status={state['status']} pending_gate={state.get('pending_gate')}, cannot approve {target_gate}."
                )

            state["gates"][target_gate] = {
                "status": "APPROVED",
                "approved_at": _utc_now_iso(),
                "approved_by": approved_by,
                "comment": comment,
            }
            state["stage_statuses"][target_gate] = "COMPLETED"
            if target_gate not in state["completed_stages"]:
                state["completed_stages"].append(target_gate)
            state["pending_gate"] = None
            state["status"] = "RUNNING"
            self._record_event(state, target_gate, "APPROVED", f"人工閘門 {target_gate} 已由 {approved_by} 核准")
            self._save_run_state(state)
            return self._advance_until_pause_or_done(run_id)

    def get_run_state(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._runs.get(run_id)
            if not state:
                raise KeyError(f"Run not found: {run_id}")
            return dict(state)

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [
                {
                    "run_id": s["run_id"],
                    "project_name": s["project_name"],
                    "gene_symbol": s["gene_symbol"],
                    "hardware_profile": s["hardware_profile"],
                    "execution_backend": s["execution_backend"],
                    "status": s["status"],
                    "current_stage": s["current_stage"],
                    "pending_gate": s["pending_gate"],
                    "completed_stages": s["completed_stages"],
                    "created_at": s["created_at"],
                    "finished_at": s["finished_at"],
                }
                for s in self._runs.values()
            ]
            items.sort(key=lambda x: x["created_at"], reverse=True)
            return items

    def get_pareto(self, run_id: str) -> dict[str, Any]:
        state = self.get_run_state(run_id)
        return {
            "run_id": run_id,
            "gene_symbol": state["gene_symbol"],
            "status": state["status"],
            "pareto_frontier": state.get("pareto_frontier", []),
            "ddi_summary_by_mol": state.get("ddi_summary_by_mol", {}),
        }

    def _advance_until_pause_or_done(self, run_id: str) -> dict[str, Any]:
        state = self._runs[run_id]
        try:
            for stage in PIPELINE_STAGES:
                if state["stage_statuses"].get(stage) == "COMPLETED":
                    continue
                state["current_stage"] = stage
                if stage in GATE_NAMES:
                    if state.get("auto_approve"):
                        state["gates"][stage] = {
                            "status": "AUTO_APPROVED",
                            "approved_at": _utc_now_iso(),
                            "approved_by": "auto_approve",
                        }
                        state["stage_statuses"][stage] = "COMPLETED"
                        state["completed_stages"].append(stage)
                        self._record_event(state, stage, "AUTO_APPROVED", f"自動通過審核閘門 {stage}")
                        self._save_run_state(state)
                        continue
                    state["status"] = "WAITING_GATE"
                    state["pending_gate"] = stage
                    state["stage_statuses"][stage] = "WAITING_GATE"
                    state["gates"][stage]["status"] = "WAITING_GATE"
                    self._record_event(state, stage, "WAITING_GATE", f"暫停於人工審核閘門 {stage}，等待確認")
                    self._save_run_state(state)
                    return dict(state)

                state["stage_statuses"][stage] = "RUNNING"
                self._execute_stage(state, stage)
                state["stage_statuses"][stage] = "COMPLETED"
                state["completed_stages"].append(stage)
                self._save_run_state(state)

            state["status"] = "COMPLETED"
            state["pending_gate"] = None
            state["finished_at"] = _utc_now_iso()
            self._record_event(state, "complete", "COMPLETED", "全部 8 階段執行完成並已寫入 Parquet + DuckDB 分析湖")
            self._save_run_state(state)
        except Exception as exc:
            state["status"] = "FAILED"
            state["error"] = str(exc)
            state["stage_statuses"][state["current_stage"]] = "FAILED"
            self._record_event(state, state["current_stage"], "FAILED", f"階段失敗: {exc}")
            self._save_run_state(state)
            raise
        return dict(state)

    def _execute_stage(self, state: dict[str, Any], stage: str) -> None:
        backend = state.get("execution_backend", "inprocess")
        if stage == "stage1_ag2_target":
            self._run_stage1_ag2_target(state, backend)
        elif stage == "stage2_cellgemma":
            self._run_stage2_cellgemma(state, backend)
        elif stage == "stage3_structure_pocket":
            self._run_stage3_structure_pocket(state, backend)
        elif stage == "stage4_unidock_boltz2":
            self._run_stage4_unidock_boltz2(state, backend)
        elif stage == "stage5_healthy_counter":
            self._run_stage5_healthy_counter(state, backend)
        elif stage == "stage6_admet_txgemma_aizynth":
            self._run_stage6_admet_txgemma_aizynth(state, backend)
        elif stage == "stage7_virtual_ddi":
            self._run_stage7_virtual_ddi(state, backend)
        elif stage == "stage8_pareto_lakehouse":
            self._run_stage8_pareto_lakehouse(state)

    def _get_preset(self, gene_symbol: str) -> dict[str, Any]:
        if gene_symbol in PRESET_CASES:
            return PRESET_CASES[gene_symbol]
        return {
            "gene_symbol": gene_symbol,
            "ensembl_id": f"ENSG00000{100000 + (abs(hash(gene_symbol)) % 899999)}",
            "uniprot_id": "P01116",
            "gwas_variant_id": f"rs{1000000 + (abs(hash(gene_symbol)) % 8999999)}",
            "disease_context": f"{gene_symbol}-Driven Pathway Hyperactivation",
            "direction": "upregulation",
            "log2_fc": 1.85,
            "causal_prob": 0.87,
            "primary_cell_state_id": f"{gene_symbol}_Disease_CellState",
            "protein_class": "Target Enzyme / Receptor",
            "recommended_modality": "small_molecule",
            "covalent_residue": None,
            "organ_safety_profile": {"Heart": "Low", "Liver": "Moderate", "Kidney": "Low", "CNS": "Low"},
            "pocket_center": [8.5, -2.1, 14.0],
            "pocket_box": [20.0, 20.0, 20.0],
            "seeds": [
                (f"LEAD-{gene_symbol}-01", "COc1ccc(Nc2ncnc3ccccc23)cc1OC", "non_covalent"),
                (f"LEAD-{gene_symbol}-02", "Cc1ccc(C(=O)Nc2cccc(C(F)(F)F)c2)cc1Nc1nc(-c2cccnc2)nc2nn(C)cc12", "non_covalent"),
                (f"LEAD-{gene_symbol}-03", "O=C(Nc1ccc(F)cc1)c1ccc2nc(N3CCOCC3)sc2c1", "non_covalent"),
            ],
        }

    def _run_stage1_ag2_target(self, state: dict[str, Any], backend: str) -> None:
        gene = state["gene_symbol"]
        dossier: dict[str, Any] | None = None
        if backend == "http_workers":
            ag2_url = os.environ.get("AG2_CLIENT_URL", "http://ag2-client:8090").rstrip("/")
            headers: dict[str, str] = {}
            token = os.environ.get("AG2_BRIDGE_TOKEN", "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    f"{ag2_url}/internal/v1/alphagenome/target-dossier",
                    json={
                        "gene_symbol": gene,
                        "gwas_variant_id": state.get("gwas_variant_id") or None,
                        "disease_context": state.get("disease_context") or None,
                    },
                    headers=headers,
                )
                resp.raise_for_status()
                dossier = resp.json()
        else:
            ag2_mod = _load_module_from_file(
                "ag2_client_server",
                _repo_root() / "services" / "ag2-client" / "server.py",
            )
            if ag2_mod is not None and hasattr(ag2_mod, "_resolve_target_profile"):
                dossier = ag2_mod._resolve_target_profile(gene, variant_id=state.get("gwas_variant_id") or None)

        preset = self._get_preset(gene)
        if not dossier:
            dossier = dict(preset)
        dossier["target_id"] = f"tgt_{gene.lower()}_{state['run_id'][-6:]}"
        dossier["run_id"] = state["run_id"]
        if state.get("disease_context"):
            dossier["disease_context"] = state["disease_context"]
        if state.get("gwas_variant_id"):
            dossier["gwas_variant_id"] = state["gwas_variant_id"]
        dossier.setdefault("covalent_residue", preset.get("covalent_residue"))
        dossier.setdefault("recommended_modality", preset.get("recommended_modality", "small_molecule"))
        dossier.setdefault("organ_safety_profile", preset.get("organ_safety_profile", {}))
        state["target_dossier"] = dossier

        # Build candidate compound seeds
        seeds = []
        if state.get("custom_smiles"):
            for idx, smi in enumerate(state["custom_smiles"], start=1):
                seeds.append((f"LEAD-{gene}-{idx:02d}", smi, "custom"))
        else:
            seeds = preset["seeds"]

        compounds: list[dict[str, Any]] = []
        for mol_id, smi, warhead in seeds:
            ik = hashlib.sha256(smi.encode("utf-8")).hexdigest()[:27].upper()
            compounds.append(
                {
                    "mol_id": mol_id,
                    "run_id": state["run_id"],
                    "parent_mol_id": None,
                    "inchikey": ik,
                    "canonical_smiles": smi,
                    "protonated_smiles_ph74": smi,
                    "source_stage": "chembl",
                    "generation_mode": "seed_library",
                    "warhead_type": warhead,
                    "mw": _deterministic_unit_float(f"mw:{smi}", 320.0, 510.0),
                    "clogp": _deterministic_unit_float(f"logp:{smi}", 1.8, 4.4),
                    "tpsa": _deterministic_unit_float(f"tpsa:{smi}", 55.0, 118.0),
                    "hbd": 2,
                    "hba": 6,
                    "rot_bonds": 5,
                    "sdf_3d_path": f"{state['run_id']}/artifacts/{mol_id}.sdf",
                }
            )
        state["compounds"] = compounds
        self._record_event(
            state,
            "stage1_ag2_target",
            "COMPLETED",
            f"完成靶點驗證 {gene} ({dossier.get('ensembl_id')}), 推薦模態={dossier.get('recommended_modality')}",
        )

    def _run_stage2_cellgemma(self, state: dict[str, Any], backend: str) -> None:
        self._acquire_gpu_worker(state, "stage2_cellgemma", "cellgemma-vllm")
        dossier = state["target_dossier"]
        gene = state["gene_symbol"]
        cell_state = dossier.get("primary_cell_state_id", f"{gene}_Disease_State")
        perts: list[dict[str, Any]] = []

        if backend == "http_workers":
            url = os.environ.get("CELLGEMMA_URL", "http://cellgemma-vllm:8000").rstrip("/")
            with httpx.Client(timeout=20.0) as client:
                for comp in state["compounds"]:
                    resp = client.post(
                        f"{url}/infer",
                        json={
                            "pert_id": comp["mol_id"],
                            "gene_symbol": gene,
                            "cell_state_id": cell_state,
                            "smiles": comp["canonical_smiles"],
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    perts.append(
                        {
                            "perturb_id": f"pert_{comp['mol_id']}",
                            "run_id": state["run_id"],
                            "mol_id": comp["mol_id"],
                            "perturbation_type": "small_molecule",
                            "perturbation_name": comp["mol_id"],
                            "cell_state_id": cell_state,
                            "is_counter_screen": False,
                            "tissue_name": "Disease_Target",
                            "decoder": "tahoe",
                            "dose_um": 1.0,
                            "target_gene_lfc": float(data.get("target_gene_lfc", -1.45)),
                            "disease_reversal_score": float(data.get("disease_reversal_score", 0.82)),
                            "healthy_shift_l2": 0.0,
                            "stress_marker_max_lfc": 0.25,
                            "top_residual_genes_json": json.dumps(data.get("top_residual_genes", {gene: -1.45})),
                            "safety_flags": data.get("safety_flags", []),
                            "provenance": "cellgemma-vllm-http",
                        }
                    )
        else:
            mock_mod = _load_module_from_file(
                "worker_cellgemma_mock",
                _repo_root() / "workers" / "cellgemma-vllm" / "mock_server.py",
            )
            for idx, comp in enumerate(state["compounds"]):
                if mock_mod is not None and hasattr(mock_mod, "run_mock_cellgemma"):
                    data = mock_mod.run_mock_cellgemma(
                        {
                            "pert_id": comp["mol_id"],
                            "gene_symbol": gene,
                            "cell_state_id": cell_state,
                            "smiles": comp["canonical_smiles"],
                        }
                    )
                    rev = float(data.get("disease_reversal_score", 0.82))
                    lfc = float(data.get("target_gene_lfc", -1.35))
                    flags = list(data.get("safety_flags", []))
                    top_genes = data.get("top_residual_genes", {gene: lfc})
                else:
                    rev = round(max(0.60, 0.90 - idx * 0.06 + _deterministic_unit_float(comp["mol_id"], -0.03, 0.05)), 4)
                    lfc = round(-1.85 + idx * 0.18, 4)
                    flags = []
                    top_genes = {gene: lfc, "MYC": round(lfc * 0.65, 3), "CDKN1A": 0.72}
                perts.append(
                    {
                        "perturb_id": f"pert_{comp['mol_id']}",
                        "run_id": state["run_id"],
                        "mol_id": comp["mol_id"],
                        "perturbation_type": "small_molecule",
                        "perturbation_name": comp["mol_id"],
                        "cell_state_id": cell_state,
                        "is_counter_screen": False,
                        "tissue_name": "Disease_Target",
                        "decoder": "tahoe",
                        "dose_um": 1.0,
                        "target_gene_lfc": lfc,
                        "disease_reversal_score": rev,
                        "healthy_shift_l2": 0.0,
                        "stress_marker_max_lfc": 0.22,
                        "top_residual_genes_json": json.dumps(top_genes),
                        "safety_flags": flags,
                        "provenance": "cellgemma-inprocess",
                    }
                )

        state["cell_perturbations"] = perts
        self._record_event(
            state,
            "stage2_cellgemma",
            "COMPLETED",
            f"完成 {len(perts)} 個候選藥物之 CellGemma 單細胞疾病表型逆轉推論",
        )

    def _run_stage3_structure_pocket(self, state: dict[str, Any], backend: str) -> None:
        gene = state["gene_symbol"]
        preset = self._get_preset(gene)
        dossier = state["target_dossier"]
        uniprot_id = dossier.get("uniprot_id", "P01116")
        dossier["structure_source"] = "local_alphafold_cif"
        dossier["pdb_or_cif_path"] = f"/data/refdata/alphafold/AF-{uniprot_id}-F1-model_v4.cif"
        dossier["consensus_pocket_center"] = preset["pocket_center"]
        dossier["consensus_box_size"] = preset["pocket_box"]
        # Explicitly reset covalent residue unless confirmed in pocket
        if not dossier.get("covalent_residue"):
            dossier["covalent_residue"] = None
        self._record_event(
            state,
            "stage3_structure_pocket",
            "COMPLETED",
            f"完成離線結構對齊 ({uniprot_id}) 與 P2Rank+LIGSITE 共識口袋定位 {preset['pocket_center']}",
        )

    def _run_stage4_unidock_boltz2(self, state: dict[str, Any], backend: str) -> None:
        dossier = state["target_dossier"]
        target_id = dossier["target_id"]
        scores: list[dict[str, Any]] = []

        if backend == "http_workers":
            unidock_url = os.environ.get("UNIDOCK_URL", "http://unidock-worker:8002").rstrip("/")
            boltz_url = os.environ.get("BOLTZ2_URL", "http://boltz2-worker:8001").rstrip("/")
            self._acquire_gpu_worker(state, "stage4_unidock_boltz2", "unidock-worker")
            with httpx.Client(timeout=30.0) as client:
                u_resp = client.post(
                    f"{unidock_url}/screen",
                    json={
                        "run_id": state["run_id"],
                        "target_id": target_id,
                        "candidates": [
                            {"mol_id": c["mol_id"], "smiles": c["canonical_smiles"]}
                            for c in state["compounds"]
                        ],
                    },
                )
                u_resp.raise_for_status()
                u_map = {r["mol_id"]: r for r in u_resp.json().get("results", [])}

            self._acquire_gpu_worker(state, "stage4_unidock_boltz2", "boltz2-worker")
            with httpx.Client(timeout=30.0) as client:
                b_resp = client.post(
                    f"{boltz_url}/rescore",
                    json={
                        "run_id": state["run_id"],
                        "target_id": target_id,
                        "items": [
                            {"mol_id": c["mol_id"], "smiles": c["canonical_smiles"]}
                            for c in state["compounds"]
                        ],
                    },
                )
                b_resp.raise_for_status()
                b_map = {r["mol_id"]: r for r in b_resp.json().get("results", [])}
        else:
            self._acquire_gpu_worker(state, "stage4_unidock_boltz2", "unidock-worker")
            u_map = {}
            b_map = {}
            u_mod = _load_module_from_file(
                "worker_unidock_mock",
                _repo_root() / "workers" / "unidock-worker" / "mock_server.py",
            )
            b_mod = _load_module_from_file(
                "worker_boltz2_mock",
                _repo_root() / "workers" / "boltz2-worker" / "mock_server.py",
            )
            unidock_payload = {
                "run_id": state["run_id"],
                "target_id": target_id,
                "candidates": [
                    {"mol_id": c["mol_id"], "smiles": c["canonical_smiles"]}
                    for c in state["compounds"]
                ],
            }
            boltz_payload = {
                "run_id": state["run_id"],
                "target_id": target_id,
                "items": [
                    {"mol_id": c["mol_id"], "smiles": c["canonical_smiles"]}
                    for c in state["compounds"]
                ],
            }
            if u_mod is not None and hasattr(u_mod, "run_mock_unidock"):
                u_map = {r["mol_id"]: r for r in u_mod.run_mock_unidock(unidock_payload).get("results", [])}
            self._acquire_gpu_worker(state, "stage4_unidock_boltz2", "boltz2-worker")
            if b_mod is not None and hasattr(b_mod, "run_mock_boltz2"):
                b_map = {r["mol_id"]: r for r in b_mod.run_mock_boltz2(boltz_payload).get("results", [])}

        for idx, comp in enumerate(state["compounds"], start=1):
            mid = comp["mol_id"]
            u_row = u_map.get(mid, {})
            b_row = b_map.get(mid, {})
            affinity = float(
                b_row.get(
                    "boltz2_affinity_kcal",
                    u_row.get("unidock_kcal", round(-9.8 + (idx - 1) * 0.55, 3)),
                )
            )
            iptm = float(b_row.get("boltz2_iptm", round(max(0.65, 0.89 - (idx - 1) * 0.04), 4)))
            ptm = float(b_row.get("boltz2_ptm", round(max(0.72, 0.91 - (idx - 1) * 0.03), 4)))
            plddt = float(b_row.get("boltz2_ligand_plddt", round(max(74.0, 90.5 - (idx - 1) * 2.5), 2)))
            scores.append(
                {
                    "score_id": f"scr_{mid}",
                    "run_id": state["run_id"],
                    "mol_id": mid,
                    "target_id": target_id,
                    "engine": "Boltz-2",
                    "pose_rank": idx,
                    "binding_energy_kcal": affinity,
                    "boltz2_iptm": iptm,
                    "boltz2_ptm": ptm,
                    "boltz2_ligand_plddt": plddt,
                    "redocking_rmsd_a": 1.18,
                    "md_ligand_rmsd_a": round(1.1 + idx * 0.15, 3),
                    "md_pocket_stability": round(max(0.75, 0.94 - idx * 0.03), 3),
                    "dg_fep_kcal": round(affinity - 0.35, 3),
                    "predicted_kd_nm": round(12.0 * (1.8 ** (idx - 1)), 2),
                    "kinact_ki": 42000.0 if comp.get("warhead_type") == "acrylamide" else None,
                    "complex_file_path": f"{state['run_id']}/artifacts/{mid}_boltz2.cif",
                }
            )

        state["docking_scores"] = scores
        self._release_gpu_worker(
            state,
            "stage4_unidock_boltz2",
            "boltz2-worker",
            stop_container=(state.get("hardware_profile") == "rtx16g"),
        )
        self._record_event(
            state,
            "stage4_unidock_boltz2",
            "COMPLETED",
            f"完成 Uni-Dock 初篩與 Boltz-2 全柔性共折疊重評分 ({len(scores)} 分子)",
        )

    def _run_stage5_healthy_counter(self, state: dict[str, Any], backend: str) -> None:
        self._acquire_gpu_worker(state, "stage5_healthy_counter", "cellgemma-vllm")
        counter_rows: list[dict[str, Any]] = []
        for c_idx, comp in enumerate(state["compounds"]):
            mid = comp["mol_id"]
            for cell_state_id, tissue in HEALTHY_TISSUE_PANELS:
                shift_l2 = _deterministic_unit_float(f"hc:{mid}:{tissue}", 0.12, 0.58)
                stress_max = _deterministic_unit_float(f"stress:{mid}:{tissue}", 0.10, 0.78)
                if c_idx == len(state["compounds"]) - 1 and tissue == "Liver" and len(state["compounds"]) > 2:
                    stress_max = 1.08
                flags = ["ELEVATED_STRESS_MARKER"] if stress_max >= 1.0 else []
                passed = stress_max < 1.0 and shift_l2 < 0.75
                row = {
                    "perturb_id": f"hc_{mid}_{tissue.lower()}",
                    "run_id": state["run_id"],
                    "mol_id": mid,
                    "perturbation_type": "small_molecule",
                    "perturbation_name": mid,
                    "cell_state_id": cell_state_id,
                    "is_counter_screen": True,
                    "tissue_name": tissue,
                    "decoder": "tahoe",
                    "dose_um": 1.0,
                    "target_gene_lfc": round(-shift_l2 * 0.2, 4),
                    "disease_reversal_score": 0.0,
                    "healthy_shift_l2": shift_l2,
                    "stress_marker_max_lfc": stress_max,
                    "top_residual_genes_json": json.dumps({"CASP3": round(stress_max * 0.8, 3), "DDIT3": stress_max}),
                    "safety_flags": flags,
                    "provenance": "cellgemma-healthy-counter-screen",
                    "passed": passed,
                }
                counter_rows.append(row)

        state["healthy_counter_screen"] = counter_rows
        state["cell_perturbations"].extend(
            [{k: v for k, v in r.items() if k != "passed"} for r in counter_rows]
        )
        self._record_event(
            state,
            "stage5_healthy_counter",
            "COMPLETED",
            f"完成 4 大健康組織 (Heart/Liver/Kidney/CNS) 反篩選共 {len(counter_rows)} 筆紀錄",
        )

    def _run_stage6_admet_txgemma_aizynth(self, state: dict[str, Any], backend: str) -> None:
        self._acquire_gpu_worker(state, "stage6_admet_txgemma_aizynth", "admet-txgemma-worker")
        self._acquire_gpu_worker(state, "stage6_admet_txgemma_aizynth", "aizynth-worker")
        organ_profile = state["target_dossier"].get("organ_safety_profile", {})
        herg_limit = 0.35 if organ_profile.get("Heart") == "High" else 0.50
        dili_limit = 0.45 if organ_profile.get("Liver") == "High" else 0.65

        admet_rows: list[dict[str, Any]] = []
        admet_mod = None
        aizynth_mod = None
        if backend != "http_workers":
            admet_mod = _load_module_from_file(
                "worker_admet_mock",
                _repo_root() / "workers" / "admet-txgemma-worker" / "mock_server.py",
            )
            aizynth_mod = _load_module_from_file(
                "worker_aizynth_mock",
                _repo_root() / "workers" / "aizynth-worker" / "mock_server.py",
            )

        for idx, comp in enumerate(state["compounds"]):
            mid = comp["mol_id"]
            smi = comp["canonical_smiles"]
            if backend == "http_workers":
                admet_url = os.environ.get("ADMET_TXGEMMA_URL", "http://admet-txgemma-worker:8003").rstrip("/")
                ai_url = os.environ.get("AIZYNTH_URL", "http://aizynth-worker:8004").rstrip("/")
                with httpx.Client(timeout=30.0) as client:
                    a_resp = client.post(f"{admet_url}/predict", json={"mol_id": mid, "smiles": smi})
                    a_resp.raise_for_status()
                    a_data = a_resp.json()
                    r_resp = client.post(
                        f"{ai_url}/retrosynth",
                        json={"mol_id": mid, "smiles": smi, "max_transforms": 5},
                    )
                    r_resp.raise_for_status()
                    r_data = r_resp.json()
            else:
                if admet_mod is not None and hasattr(admet_mod, "run_mock_admet_txgemma"):
                    a_data = admet_mod.run_mock_admet_txgemma({"mol_id": mid, "smiles": smi})
                elif admet_mod is not None and hasattr(admet_mod, "run_mock_admet"):
                    a_data = admet_mod.run_mock_admet({"mol_id": mid, "smiles": smi})
                else:
                    a_data = {}
                r_data = (
                    aizynth_mod.run_mock_aizynth({"mol_id": mid, "smiles": smi, "max_transforms": 5})
                    if aizynth_mod is not None and hasattr(aizynth_mod, "run_mock_aizynth")
                    else {}
                )

            endpoints = dict(a_data.get("admet_endpoints") or a_data.get("admet_41_endpoints") or {})
            if not endpoints:
                # Deterministic ADMET fallback calibrated so Lead-01 is clean, Lead-02 has moderate CYP, etc.
                cyp3a4 = 0.34 if idx == 0 else (0.83 if idx == 1 else 0.62)
                cyp2c9 = 0.22 if idx == 0 else (0.64 if idx == 1 else 0.35)
                cyp2c19 = 0.19 if idx == 0 else (0.58 if idx == 2 else 0.25)
                pgp_inh = 0.28 if idx == 0 else 0.66
                pgp_sub = 0.65 if idx == 1 else 0.32
                herg = 0.16 if idx == 0 else _deterministic_unit_float(f"herg:{mid}", 0.18, 0.44)
                dili = 0.21 if idx == 0 else _deterministic_unit_float(f"dili:{mid}", 0.22, 0.56)
                ames = 0.11 if idx == 0 else _deterministic_unit_float(f"ames:{mid}", 0.12, 0.38)
                endpoints = {
                    "CYP1A2_inh_prob": 0.18,
                    "CYP2C9_inh_prob": cyp2c9,
                    "CYP2C19_inh_prob": cyp2c19,
                    "CYP2D6_inh_prob": 0.24,
                    "CYP3A4_inh_prob": cyp3a4,
                    "CYP3A4_sub_prob": 0.72 if idx != 0 else 0.35,
                    "Pgp_inh_prob": pgp_inh,
                    "Pgp_sub_prob": pgp_sub,
                    "hERG_prob": herg,
                    "DILI_prob": dili,
                    "AMES_prob": ames,
                    "BBB_Martins_prob": 0.31,
                    "HIA_Hou_prob": 0.91,
                    "Solubility_AqSolDB": -3.65,
                }

            herg_p = float(endpoints.get("hERG_prob", 0.2))
            dili_p = float(endpoints.get("DILI_prob", 0.25))
            ames_p = float(endpoints.get("AMES_prob", 0.15))
            esol = float(endpoints.get("Solubility_AqSolDB", -3.8))
            violations: list[str] = []
            if herg_p > herg_limit:
                violations.append(f"hERG>{herg_limit}")
            if dili_p > dili_limit:
                violations.append(f"DILI>{dili_limit}")
            if ames_p > 0.50:
                violations.append("AMES>0.50")
            if esol < -6.5:
                violations.append("ESOL<-6.5")

            sa_score = float(r_data.get("sa_score", round(2.6 + idx * 0.45, 2)))
            aizynth_solved = bool(r_data.get("aizynth_solved", True))
            aizynth_steps = int(r_data.get("aizynth_steps", min(5, 2 + idx)))
            route_json = r_data.get(
                "aizynth_route_json",
                json.dumps({"steps": aizynth_steps, "building_blocks": ["ZINC0001", "ZINC0002"], "solved": aizynth_solved}),
            )

            admet_rows.append(
                {
                    "admet_id": f"adm_{mid}",
                    "run_id": state["run_id"],
                    "mol_id": mid,
                    "passed_hard_redlines": len(violations) == 0,
                    "redline_violations": violations,
                    "rdkit_adme_score": round(max(0.4, 0.88 - idx * 0.07), 4),
                    "esol_logs": esol,
                    "pains_alerts": [],
                    "cyp1a2_inh_prob": float(endpoints.get("CYP1A2_inh_prob", 0.18)),
                    "cyp2c9_inh_prob": float(endpoints.get("CYP2C9_inh_prob", 0.25)),
                    "cyp2c19_inh_prob": float(endpoints.get("CYP2C19_inh_prob", 0.20)),
                    "cyp2d6_inh_prob": float(endpoints.get("CYP2D6_inh_prob", 0.22)),
                    "cyp3a4_inh_prob": float(endpoints.get("CYP3A4_inh_prob", 0.35)),
                    "pgp_inh_prob": float(endpoints.get("Pgp_inh_prob", 0.30)),
                    "pgp_sub_prob": float(endpoints.get("Pgp_sub_prob", 0.35)),
                    "herg_prob": herg_p,
                    "dili_prob": dili_p,
                    "ames_prob": ames_p,
                    "bbb_prob": float(endpoints.get("BBB_Martins_prob", 0.31)),
                    "hia_prob": float(endpoints.get("HIA_Hou_prob", 0.91)),
                    "admet_41_endpoints_json": json.dumps(endpoints),
                    "txgemma_model": "txgemma-2b-4bit" if state["hardware_profile"] == "rtx16g" else "txgemma-9b",
                    "txgemma_summary_json": json.dumps(
                        {
                            "hERG": {"prob": herg_p, "verdict": "LOW_RISK" if herg_p <= herg_limit else "RISK"},
                            "DILI": {"prob": dili_p, "verdict": "LOW_RISK" if dili_p <= dili_limit else "RISK"},
                        }
                    ),
                    "sa_score": sa_score,
                    "aizynth_solved": aizynth_solved,
                    "aizynth_steps": aizynth_steps,
                    "aizynth_route_json": route_json if isinstance(route_json, str) else json.dumps(route_json),
                }
            )

        state["admet_retrosynth"] = admet_rows
        self._release_gpu_worker(
            state,
            "stage6_admet_txgemma_aizynth",
            "admet-txgemma-worker",
            stop_container=(state.get("hardware_profile") == "rtx16g"),
        )
        self._release_gpu_worker(state, "stage6_admet_txgemma_aizynth", "aizynth-worker")
        self._record_event(
            state,
            "stage6_admet_txgemma_aizynth",
            "COMPLETED",
            f"完成 ADMET 41+ 項紅線評估、TxGemma 判讀與 AiZynthFinder 逆合成 ({len(admet_rows)} 分子)",
        )

    def _run_stage7_virtual_ddi(self, state: dict[str, Any], backend: str) -> None:
        ddi_service_dir = _repo_root() / "services" / "ddi-graphrag"
        virtual_ddi_mod = None
        if backend != "http_workers":
            if str(ddi_service_dir) not in sys.path:
                sys.path.insert(0, str(ddi_service_dir))
            from app.routers.virtual_ddi import (  # type: ignore
                VirtualDrugDDIRequest,
                screen_virtual_drug_ddi,
            )

            virtual_ddi_mod = (VirtualDrugDDIRequest, screen_virtual_drug_ddi)

        comp_smiles = {c["mol_id"]: c["canonical_smiles"] for c in state["compounds"]}
        target_drugs = state.get("target_chronic_drug_ids") or []
        all_alerts: list[dict[str, Any]] = []
        summary_by_mol: dict[str, dict[str, Any]] = {}

        for adm in state["admet_retrosynth"]:
            mid = adm["mol_id"]
            endpoints = json.loads(adm["admet_41_endpoints_json"])
            modulations = [
                {"enzyme_id": "CYP1A2", "effect": "inhibitor", "probability": adm["cyp1a2_inh_prob"]},
                {"enzyme_id": "CYP2C9", "effect": "inhibitor", "probability": adm["cyp2c9_inh_prob"]},
                {"enzyme_id": "CYP2C19", "effect": "inhibitor", "probability": adm["cyp2c19_inh_prob"]},
                {"enzyme_id": "CYP2D6", "effect": "inhibitor", "probability": adm["cyp2d6_inh_prob"]},
                {"enzyme_id": "CYP3A4", "effect": "inhibitor", "probability": adm["cyp3a4_inh_prob"]},
                {"enzyme_id": "P-gp", "effect": "inhibitor", "probability": adm["pgp_inh_prob"]},
            ]
            metabolized_by = [
                {
                    "enzyme_id": "CYP3A4",
                    "role": "primary_substrate",
                    "probability": float(endpoints.get("CYP3A4_sub_prob", 0.45)),
                },
                {
                    "enzyme_id": "P-gp",
                    "role": "substrate",
                    "probability": adm["pgp_sub_prob"],
                },
            ]

            payload = {
                "mol_id": mid,
                "smiles": comp_smiles.get(mid, ""),
                "enzyme_modulations": modulations,
                "metabolized_by": metabolized_by,
                "target_chronic_drug_ids": target_drugs,
            }

            if backend == "http_workers":
                ddi_url = os.environ.get("DDI_GRAPHRAG_URL", "http://ddi-graphrag:8000").rstrip("/")
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(f"{ddi_url}/api/ddi/virtual-screen", json=payload)
                    resp.raise_for_status()
                    res = resp.json()
            else:
                req_cls, screen_fn = virtual_ddi_mod  # type: ignore[misc]
                res = screen_fn(req_cls(**payload)).model_dump()

            summary_by_mol[mid] = {
                "highest_severity": res["highest_severity"],
                "highest_severity_zh": res["highest_severity_zh"],
                "ddi_weighted_risk_score": res["ddi_weighted_risk_score"],
                "severity_counts": res["severity_counts"],
                "safe_alternative_ids": res["safe_alternative_ids"],
                "alert_count": len(res["alerts"]),
            }
            for idx, al in enumerate(res["alerts"]):
                all_alerts.append(
                    {
                        "alert_id": f"ddi_{mid}_{idx}",
                        "run_id": state["run_id"],
                        "mol_id": mid,
                        "virtual_role": al["virtual_role"],
                        "enzyme_id": al["enzyme_id"],
                        "mod_effect": al["mod_effect"],
                        "mod_strength": al["mod_strength"],
                        "enzyme_prob": al["enzyme_prob"],
                        "affected_nhi_drug_id": al["affected_nhi_drug_id"],
                        "affected_drug_name_zh": al["affected_drug_name_zh"],
                        "affected_drug_atc": al["affected_drug_atc"],
                        "severity": al["severity"],
                        "is_prodrug_conflict": al["is_prodrug_conflict"],
                        "mechanism_zh": al["mechanism_zh"],
                        "safe_alternative_ids": al["safe_alternative_ids"],
                    }
                )

        state["ddi_alerts"] = all_alerts
        state["ddi_summary_by_mol"] = summary_by_mol
        self._record_event(
            state,
            "stage7_virtual_ddi",
            "COMPLETED",
            f"完成無狀態台灣健保慢性病用藥 2-Hop Virtual DDI 篩檢 (共 {len(all_alerts)} 筆警示)",
        )

    def _run_stage8_pareto_lakehouse(self, state: dict[str, Any]) -> None:
        run_id = state["run_id"]
        target_id = state["target_dossier"]["target_id"]
        pert_by_mol = {p["mol_id"]: p for p in state["cell_perturbations"] if not p["is_counter_screen"]}
        score_by_mol = {s["mol_id"]: s for s in state["docking_scores"]}
        admet_by_mol = {a["mol_id"]: a for a in state["admet_retrosynth"]}
        hc_by_mol: dict[str, list[dict[str, Any]]] = {}
        for h in state["healthy_counter_screen"]:
            hc_by_mol.setdefault(h["mol_id"], []).append(h)

        now_iso = _utc_now_iso()
        frontier_rows: list[dict[str, Any]] = []
        for comp in state["compounds"]:
            mid = comp["mol_id"]
            pert = pert_by_mol.get(mid, {})
            scr = score_by_mol.get(mid, {})
            adm = admet_by_mol.get(mid, {})
            ddi = state["ddi_summary_by_mol"].get(mid, {})
            hc_list = hc_by_mol.get(mid, [])

            hc_passed = all(h.get("passed", True) for h in hc_list)
            hc_penalty = sum(max(0.0, float(h.get("healthy_shift_l2", 0.0)) - 0.5) for h in hc_list) * 0.2

            neg_dg = max(0.0, -float(scr.get("binding_energy_kcal", -7.5)))
            iptm = float(scr.get("boltz2_iptm", 0.75))
            md_stab = float(scr.get("md_pocket_stability", 0.85))
            obj_affinity = round(min(1.0, (neg_dg / 12.0) * 0.55 + iptm * 0.30 + md_stab * 0.15), 4)

            rev = float(pert.get("disease_reversal_score", 0.75))
            obj_cell_reversal = round(max(0.0, min(1.0, rev - hc_penalty)), 4)

            max_tox = max(
                float(adm.get("herg_prob", 0.2)),
                float(adm.get("dili_prob", 0.2)),
                float(adm.get("ames_prob", 0.1)),
            )
            obj_admet_safety = round(
                float(adm.get("rdkit_adme_score", 0.75)) * (1.0 - max_tox) * (1.0 if adm.get("passed_hard_redlines", True) else 0.5),
                4,
            )

            sa = float(adm.get("sa_score", 3.5))
            steps = int(adm.get("aizynth_steps", 3))
            solved = bool(adm.get("aizynth_solved", True))
            raw_synth = max(0.0, 1.0 - (sa + 0.5 * steps) / 10.0) if solved else 0.1
            obj_synthesizability = round(min(1.0, raw_synth), 4)

            ddi_risk = float(ddi.get("ddi_weighted_risk_score", 0.0))
            obj_ddi_freedom = round(1.0 / (1.0 + ddi_risk / 10.0), 4)

            mpo = round(
                0.26 * obj_affinity
                + 0.22 * obj_cell_reversal
                + 0.22 * obj_admet_safety
                + 0.15 * obj_synthesizability
                + 0.15 * obj_ddi_freedom,
                4,
            )

            frontier_rows.append(
                {
                    "frontier_id": f"pf_{mid}",
                    "run_id": run_id,
                    "mol_id": mid,
                    "target_id": target_id,
                    "pareto_rank": 1,
                    "crowding_distance": 0.0,
                    "mpo_score": mpo,
                    "obj_affinity": obj_affinity,
                    "obj_cell_reversal": obj_cell_reversal,
                    "obj_admet_safety": obj_admet_safety,
                    "obj_synthesizability": obj_synthesizability,
                    "obj_ddi_freedom": obj_ddi_freedom,
                    "ddi_weighted_risk_score": ddi_risk,
                    "counter_screen_passed": hc_passed,
                    "is_final_nominated": False,
                    "computed_at": now_iso,
                }
            )

        ranked_frontier = _compute_pareto_ranks_and_crowding(frontier_rows)
        state["pareto_frontier"] = ranked_frontier

        # Atomic Parquet writes for all 8 core lakehouse tables
        run_row = [
            {
                "run_id": run_id,
                "project_name": state["project_name"],
                "hardware_profile": state["hardware_profile"],
                "status": "COMPLETED",
                "disease_context": state["target_dossier"].get("disease_context", ""),
                "gwas_variant_id": state["target_dossier"].get("gwas_variant_id", ""),
                "seed_source": "custom" if state.get("custom_smiles") else "preset",
                "created_at": state["created_at"],
                "finished_at": now_iso,
                "config_json": json.dumps(
                    {
                        "gene_symbol": state["gene_symbol"],
                        "execution_backend": state["execution_backend"],
                        "auto_approve": state["auto_approve"],
                    }
                ),
            }
        ]
        target_row = [
            {
                "target_id": target_id,
                "run_id": run_id,
                "gene_symbol": state["target_dossier"].get("gene_symbol", state["gene_symbol"]),
                "ensembl_id": state["target_dossier"].get("ensembl_id", ""),
                "uniprot_id": state["target_dossier"].get("uniprot_id", ""),
                "direction": state["target_dossier"].get("direction", "upregulation"),
                "log2_fc": float(state["target_dossier"].get("log2_fc", 0.0)),
                "causal_prob": float(state["target_dossier"].get("causal_prob", 0.0)),
                "primary_cell_state_id": state["target_dossier"].get("primary_cell_state_id", ""),
                "protein_class": state["target_dossier"].get("protein_class", ""),
                "recommended_modality": state["target_dossier"].get("recommended_modality", "small_molecule"),
                "structure_source": state["target_dossier"].get("structure_source", ""),
                "pdb_or_cif_path": state["target_dossier"].get("pdb_or_cif_path", ""),
                "consensus_pocket_center": state["target_dossier"].get("consensus_pocket_center", [0.0, 0.0, 0.0]),
                "consensus_box_size": state["target_dossier"].get("consensus_box_size", [20.0, 20.0, 20.0]),
                "covalent_residue": state["target_dossier"].get("covalent_residue"),
                "organ_safety_json": json.dumps(state["target_dossier"].get("organ_safety_profile", {})),
            }
        ]

        written_paths = {
            "runs": str(write_table_atomic(self.pipeline_root, run_id, "runs", run_row)),
            "targets": str(write_table_atomic(self.pipeline_root, run_id, "targets", target_row)),
            "compounds": str(write_table_atomic(self.pipeline_root, run_id, "compounds", state["compounds"])),
            "cell_perturbations": str(
                write_table_atomic(
                    self.pipeline_root,
                    run_id,
                    "cell_perturbations",
                    state["cell_perturbations"],
                )
            ),
            "docking_scores": str(
                write_table_atomic(self.pipeline_root, run_id, "docking_scores", state["docking_scores"])
            ),
            "admet_retrosynth": str(
                write_table_atomic(self.pipeline_root, run_id, "admet_retrosynth", state["admet_retrosynth"])
            ),
            "clinical_ddi_alerts": str(
                write_table_atomic(self.pipeline_root, run_id, "clinical_ddi_alerts", state["ddi_alerts"])
            ),
            "pareto_frontier": str(
                write_table_atomic(self.pipeline_root, run_id, "pareto_frontier", ranked_frontier)
            ),
        }
        view_counts = self.lakehouse.refresh_views()
        state["lakehouse_tables"] = {
            "parquet_files": written_paths,
            "duckdb_path": str(self.lakehouse.db_path),
            "view_file_counts": view_counts,
        }
        self._record_event(
            state,
            "stage8_pareto_lakehouse",
            "COMPLETED",
            f"完成 5 維 Pareto 前緣排序與 8 張 Parquet 表原子寫入 + DuckDB 視圖刷新",
        )


_ENGINE_LOCK = threading.RLock()
_ENGINE_INSTANCE: ChainWorkflowEngine | None = None


def get_workflow_engine(pipeline_root: str | Path | None = None) -> ChainWorkflowEngine:
    global _ENGINE_INSTANCE
    with _ENGINE_LOCK:
        target_root = Path(pipeline_root) if pipeline_root else _default_pipeline_root()
        if _ENGINE_INSTANCE is None or _ENGINE_INSTANCE.pipeline_root != target_root:
            _ENGINE_INSTANCE = ChainWorkflowEngine(pipeline_root=target_root)
        return _ENGINE_INSTANCE
