"""End-to-End Drug Discovery DAG Orchestrator connecting Modules 1–5, BioNeMo NIM, and Claude."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import inspect
import logging
from pathlib import Path
import re
import shlex
import threading
from typing import Any, Callable
import uuid

from core.bionemo_client import BioNeMoClient
from core.claude_agent import ClaudeScientistAgent
from core.executor import ExecutionManager
from core.models import (
    ADMEResult,
    DockingPose,
    FreeEnergyResult,
    LeadSummary,
    MDSimulationResult,
    PipelineReport,
    PipelineRequest,
)
from core.storage import DATA_RUNS_DIR, RunStorage, _SAFE_RUN_ID_RE, _summarize_report
from modules.chem_utils import prepare_receptor_pocket
from modules.docking import run_docking_suite
from modules.free_energy import FreeEnergyCalculator
from modules.generative import SkeletonGenerator
from modules.md_simulation import MDSimulator
from modules.screening import ADMEScreener

logger = logging.getLogger(__name__)

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows"


class PipelineCancelledError(RuntimeError):
    """Raised when a running discovery pipeline is cancelled via cancel_event."""


def _prepare_pocket_pdb_for_nim(req: PipelineRequest) -> str:
    """Extract pocket PDB lines respecting binding_site_center when supported by chem_utils."""
    try:
        sig = inspect.signature(prepare_receptor_pocket)
        kwargs: dict[str, Any] = {
            "pdb_id": req.target.pdb_id,
            "covalent_residue": req.target.covalent_residue,
        }
        if "center_override" in sig.parameters and req.target.binding_site_center is not None:
            kwargs["center_override"] = list(req.target.binding_site_center)
        pocket = prepare_receptor_pocket(**kwargs)
        return "\n".join(pocket.get("pocket_pdb_lines", []))
    except Exception as exc:
        logger.warning("Failed to prepare pocket PDB for BioNeMo DiffDock: %s", exc)
        return ""


class DrugDiscoveryPipeline:
    """Orchestrates the 5 computational drug discovery stages into a unified workflow."""

    def __init__(
        self,
        runs_dir: Path | None = None,
        max_memory_runs: int = 30,
        database_url: str | None = None,
    ) -> None:
        self.generator = SkeletonGenerator()
        self.bionemo = BioNeMoClient()
        self.md_sim = MDSimulator()
        self.fe_calc = FreeEnergyCalculator()
        self.claude = ClaudeScientistAgent()
        self._runs_dir = runs_dir or DATA_RUNS_DIR
        self._storage = RunStorage(runs_dir=self._runs_dir, database_url=database_url)
        self._max_memory_runs = max(1, max_memory_runs)
        self._runs_lock = threading.Lock()
        self._recent_reports: OrderedDict[str, PipelineReport] = OrderedDict()

    def _save_report(self, report: PipelineReport) -> None:
        """Persist report in memory LRU cache and RunStorage (SQLite/PostgreSQL + JSON)."""
        with self._runs_lock:
            self._recent_reports[report.run_id] = report
            self._recent_reports.move_to_end(report.run_id)
            while len(self._recent_reports) > self._max_memory_runs:
                self._recent_reports.popitem(last=False)

        self._storage.save_run(report)

    def get_run(self, run_id: str) -> PipelineReport | None:
        """Retrieve a full PipelineReport by run_id (memory first, then RunStorage)."""
        clean_id = (run_id or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
            return None

        with self._runs_lock:
            cached = self._recent_reports.get(clean_id)
            if cached is not None:
                return cached

        report = self._storage.get_run(clean_id)
        if report is None:
            return None

        with self._runs_lock:
            self._recent_reports[report.run_id] = report
            self._recent_reports.move_to_end(report.run_id)
            while len(self._recent_reports) > self._max_memory_runs:
                self._recent_reports.popitem(last=False)
        return report

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return newest-first run summaries from memory and RunStorage."""
        bounded = max(1, int(limit))
        summaries: dict[str, dict[str, Any]] = {}
        with self._runs_lock:
            for rep in self._recent_reports.values():
                summaries[rep.run_id] = _summarize_report(rep)

        for item in self._storage.list_runs(limit=max(bounded, 100)):
            rid = str(item.get("run_id", ""))
            if rid and rid not in summaries:
                summaries[rid] = item

        ordered = sorted(summaries.values(), key=lambda item: str(item.get("created_at", "")), reverse=True)
        return ordered[:bounded]

    def delete_run(self, run_id: str) -> bool:
        """Delete a persisted run from memory cache and RunStorage."""
        clean_id = (run_id or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
            return False

        mem_removed = False
        with self._runs_lock:
            if clean_id in self._recent_reports:
                self._recent_reports.pop(clean_id, None)
                mem_removed = True

        storage_removed = self._storage.delete_run(clean_id)
        return bool(mem_removed or storage_removed)

    def compare_runs(self, run_a: str, run_b: str) -> dict[str, Any]:
        """Compare two persisted pipeline runs by run_id."""
        return self._storage.compare_runs(run_a, run_b)

    def _build_backend_scripts(
        self,
        req: PipelineRequest,
        top_smiles: str,
        md_results: list[MDSimulationResult],
    ) -> dict[str, str]:
        """Build accurate, shell-escaped Docker & Slurm command previews matching target & execution_mode."""
        exec_mgr = ExecutionManager(req.execution_mode)
        mode_val = req.execution_mode.value
        slug = re.sub(r"[^a-z0-9]+", "_", req.target.target_name.lower()).strip("_")
        candidate_yamls = [
            WORKFLOWS_DIR / f"{slug}_covalent_discovery.yaml",
            WORKFLOWS_DIR / f"{slug}.yaml",
        ]
        matched_yaml = next((p for p in candidate_yamls if p.is_file()), None)

        if matched_yaml is not None and req.target.target_name.upper() == "KRAS-G12C":
            rel_yaml = f"workflows/{matched_yaml.name}"
            docker_command = exec_mgr.build_docker_command(
                "run-workflow",
                {"config": rel_yaml, "mode": mode_val},
            )
            slurm_cmd = f"python cli.py run-workflow {shlex.quote(rel_yaml)} --mode {shlex.quote(mode_val)}"
        else:
            dock_args: dict[str, Any] = {
                "smiles": top_smiles,
                "target": req.target.target_name,
                "pdb_id": req.target.pdb_id,
                "mode": mode_val,
            }
            if req.target.covalent_residue:
                dock_args["covalent_residue"] = req.target.covalent_residue
            docker_command = exec_mgr.build_docker_command("dock", dock_args)
            cov_flag = (
                f" --covalent-residue {shlex.quote(req.target.covalent_residue)}"
                if req.target.covalent_residue
                else ""
            )
            slurm_cmd = (
                f"python cli.py dock --smiles {shlex.quote(top_smiles)} "
                f"--target {shlex.quote(req.target.target_name)} "
                f"--pdb-id {shlex.quote(req.target.pdb_id)}{cov_flag} "
                f"--mode {shlex.quote(mode_val)}"
            )

        return {
            "docker_command": docker_command,
            "slurm_batch_script": exec_mgr.build_slurm_script(
                job_name=req.project_name.lower().replace(" ", "_"),
                command=slurm_cmd,
            ),
            "top_openmm_script": md_results[0].openmm_script if md_results else "",
        }

    def run_pipeline(
        self,
        req: PipelineRequest,
        progress_callback: Callable[[str, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PipelineReport:
        """Execute Modules 2 -> 3 -> 1 -> 4 -> 5 sequentially with funnel filtering and optional progress/cancel hooks."""
        run_id = f"run-{uuid.uuid4().hex[:8]}"
        nim_provenance: dict[str, Any] = {
            "molmim": "disabled",
            "diffdock": "disabled",
            "esmfold": "disabled",
        }

        def _check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelledError("Pipeline execution was cancelled")

        def _emit_progress(stage: str, pct: int, message: str) -> None:
            _check_cancel()
            if progress_callback is not None:
                try:
                    progress_callback(stage, pct, message)
                except Exception as exc:
                    logger.debug("Progress callback ignored error at %s (%s%%): %s", stage, pct, exc)

        # --- Stage A (Module 2): Skeleton Generation ---
        _emit_progress("generate", 10, "階段 1/5：骨架生成與 BioNeMo MolMIM")
        molmim_smiles: list[str] = []
        if req.use_bionemo_nim:
            nim_resp = self.bionemo.molmim_generate(
                seed_smiles=req.seed_smiles,
                num_molecules=max(2, req.num_candidates // 2),
            )
            molmim_smiles = nim_resp.get("molecules", [])
            nim_provenance["molmim"] = nim_resp.get("status", "fallback")

        gen_mode = req.generation_mode.value if isinstance(req.generation_mode, Enum) else str(req.generation_mode)
        preserve_warhead = bool(req.target.covalent_residue)
        generated = self.generator.generate(
            seed_smiles=req.seed_smiles,
            mode=gen_mode,
            num_candidates=req.num_candidates,
            preserve_warhead=preserve_warhead,
            external_smiles=molmim_smiles,
        )

        # --- Stage B (Module 3): Solubility & ADME Screening ---
        _emit_progress("adme", 30, "階段 2/5：溶解度與 ADME-Tox 篩選")
        screener = ADMEScreener(
            adme_min_score=req.adme_min_score,
            min_esol_logs=req.min_esol_logs,
        )
        adme_results: list[ADMEResult] = screener.screen_batch([(m.mol_id, m.smiles) for m in generated])
        passed_adme = [a for a in adme_results if a.passed_filter]
        dock_candidates = passed_adme if passed_adme else adme_results[: min(3, len(adme_results))]

        # Optional BioNeMo ESMFold / pocket PDB preparation for DiffDock
        nim_protein_pdb = ""
        if req.use_bionemo_nim and self.bionemo.is_configured:
            if req.target.protein_sequence:
                esm_resp = self.bionemo.esmfold_predict(req.target.protein_sequence)
                nim_provenance["esmfold"] = esm_resp.get("status", "fallback")
                nim_protein_pdb = esm_resp.get("pdb") or ""
            if not nim_protein_pdb and dock_candidates:
                nim_protein_pdb = _prepare_pocket_pdb_for_nim(req)

        # --- Stage C (Module 1): Parallel Docking (CovDocker + AutoDock Vina + DiffDock) ---
        _emit_progress("docking", 55, f"階段 3/5：分子對接（{len(dock_candidates)} 個候選分子平行運算）")
        docking_poses: list[DockingPose] = []
        best_pose_by_mol: dict[str, DockingPose] = {}
        cov_score_by_mol: dict[str, float] = {}
        vina_score_by_mol: dict[str, float] = {}

        def _dock_single_candidate(adme_item: ADMEResult) -> tuple[list[DockingPose], str | None]:
            if cancel_event is not None and cancel_event.is_set():
                return [], None
            diffdock_conf: float | None = None
            diffdock_status: str | None = None
            if req.use_bionemo_nim and self.bionemo.is_configured:
                dd = self.bionemo.diffdock_predict(protein_pdb=nim_protein_pdb, ligand_smiles=adme_item.smiles)
                diffdock_conf = dd.get("confidence")
                diffdock_status = dd.get("status", "fallback")
            elif req.use_bionemo_nim:
                diffdock_status = "fallback"

            poses = run_docking_suite(
                mol_id=adme_item.mol_id,
                smiles=adme_item.smiles,
                target=req.target,
                engines=req.docking_engines,
                execution_mode=req.execution_mode,
                diffdock_confidence=diffdock_conf,
            )
            return poses, diffdock_status

        if dock_candidates:
            max_workers = min(2, len(dock_candidates))
            with ThreadPoolExecutor(max_workers=max_workers) as dock_pool:
                submitted = [
                    (adme, dock_pool.submit(_dock_single_candidate, adme))
                    for adme in dock_candidates
                ]
                for adme, fut in submitted:
                    _check_cancel()
                    try:
                        poses, dd_status = fut.result()
                    except Exception as exc:
                        logger.warning("Docking failed for candidate %s (%s): %s", adme.mol_id, adme.smiles, exc)
                        continue
                    if dd_status is not None:
                        nim_provenance["diffdock"] = dd_status
                    if not poses:
                        continue
                    docking_poses.extend(poses)
                    for p in poses:
                        if p.engine == "CovDocker":
                            cov_score_by_mol[adme.mol_id] = p.binding_energy_kcal
                        elif "AutoDock" in p.engine:
                            vina_score_by_mol[adme.mol_id] = p.binding_energy_kcal
                    best_pose = min(poses, key=lambda p: p.binding_energy_kcal)
                    best_pose_by_mol[adme.mol_id] = best_pose

        ranked_poses = sorted(best_pose_by_mol.values(), key=lambda p: p.binding_energy_kcal)
        top_poses = ranked_poses[: req.md_top_k]

        # --- Stage D (Module 4): Molecular Dynamics (OpenMM / GROMACS) ---
        _emit_progress("md", 78, f"階段 4/5：MD 分子動力學模擬（Top {len(top_poses)} 候選）")
        md_results: list[MDSimulationResult] = []
        md_by_mol: dict[str, MDSimulationResult] = {}
        for pose in top_poses:
            _check_cancel()
            md_res = self.md_sim.simulate(
                pose=pose,
                duration_ns=req.md_duration_ns,
                temperature_k=req.md_temperature_k,
                execution_mode=req.execution_mode,
            )
            md_results.append(md_res)
            md_by_mol[pose.mol_id] = md_res

        # --- Stage E (Module 5): Binding Affinity & Free Energy (OpenFE + MM-GBSA) ---
        _emit_progress("free_energy", 92, "階段 5/5：結合自由能計算與 SAR 摘要")
        fe_results: list[FreeEnergyResult] = []
        fe_by_mol: dict[str, FreeEnergyResult] = {}
        for pose in top_poses:
            _check_cancel()
            fe_res = self.fe_calc.calculate(
                pose=pose,
                md_result=md_by_mol.get(pose.mol_id),
                execution_mode=req.execution_mode,
            )
            fe_results.append(fe_res)
            fe_by_mol[pose.mol_id] = fe_res

        # --- Lead Ranking Synthesis ---
        adme_map = {a.mol_id: a for a in adme_results}
        raw_leads: list[LeadSummary] = []
        for pose in top_poses:
            adme = adme_map[pose.mol_id]
            md_res = md_by_mol[pose.mol_id]
            fe_res = fe_by_mol[pose.mol_id]

            affinity_pts = min(45.0, max(5.0, abs(fe_res.dg_fep_kcal) * 3.3))
            adme_pts = adme.adme_score * 0.30
            md_pts = md_res.pocket_stability_score * 0.25
            overall = round(min(99.5, affinity_pts + adme_pts + md_pts), 1)

            raw_leads.append(
                LeadSummary(
                    rank=1,
                    mol_id=pose.mol_id,
                    smiles=pose.smiles,
                    warhead_type=pose.warhead_type,
                    adme_score=adme.adme_score,
                    solubility_mg_ml=adme.solubility_mg_ml,
                    esol_logs=adme.esol_logs,
                    covdocker_kcal=cov_score_by_mol.get(pose.mol_id),
                    autodock_kcal=vina_score_by_mol.get(pose.mol_id),
                    md_ligand_rmsd_a=md_res.mean_ligand_rmsd_a,
                    pocket_stability_score=md_res.pocket_stability_score,
                    dg_fep_kcal=fe_res.dg_fep_kcal,
                    predicted_kd_nm=fe_res.predicted_kd_nm,
                    kinact_ki_m_inv_s_inv=fe_res.kinact_ki_m_inv_s_inv,
                    overall_lead_score=overall,
                )
            )

        raw_leads.sort(key=lambda x: x.overall_lead_score, reverse=True)
        for idx, item in enumerate(raw_leads, start=1):
            item.rank = idx

        top_smiles = raw_leads[0].smiles if raw_leads else req.seed_smiles
        backend_scripts = self._build_backend_scripts(req, top_smiles, md_results)

        report = PipelineReport(
            run_id=run_id,
            project_name=req.project_name,
            execution_mode=req.execution_mode,
            target=req.target,
            funnel_counts={
                "generated": len(generated),
                "adme_screened": len(adme_results),
                "adme_passed": len(passed_adme),
                "docked_poses": len(docking_poses),
                "md_simulated": len(md_results),
                "free_energy_ranked": len(fe_results),
            },
            generated_molecules=generated,
            adme_results=adme_results,
            docking_poses=docking_poses,
            md_results=md_results,
            free_energy_results=fe_results,
            lead_ranking=raw_leads,
            backend_scripts=backend_scripts,
            nim_provenance=nim_provenance,
        )

        _check_cancel()
        if req.ask_claude_analysis:
            report.claude_sar_summary = self.claude.summarize_pipeline(
                report,
                llm_provider=req.llm_provider,
                local_model=req.local_model,
            )

        self._save_report(report)
        _emit_progress("completed", 100, "完成：5 階段管線與 SAR 報告已產出")
        return report
