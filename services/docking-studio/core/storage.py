"""Persistent storage backend (SQLite + JSON compat, optional PostgreSQL) for pipeline runs."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

from core.models import PipelineReport

logger = logging.getLogger(__name__)

DATA_RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    project_name TEXT NOT NULL,
    target_name TEXT NOT NULL,
    pdb_id TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    top_lead_id TEXT,
    top_lead_score REAL,
    funnel_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_created_at ON pipeline_runs (created_at DESC);
"""

_PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    project_name TEXT NOT NULL,
    target_name TEXT NOT NULL,
    pdb_id TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    top_lead_id TEXT,
    top_lead_score DOUBLE PRECISION,
    funnel_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_created_at ON pipeline_runs (created_at DESC);
"""


def _summarize_report(report: PipelineReport) -> dict[str, Any]:
    """Build lightweight metadata summary for a PipelineReport."""
    top_lead = report.lead_ranking[0] if report.lead_ranking else None
    return {
        "run_id": report.run_id,
        "created_at": report.created_at,
        "project_name": report.project_name,
        "target_name": report.target.target_name,
        "pdb_id": report.target.pdb_id,
        "execution_mode": report.execution_mode.value,
        "funnel_counts": dict(report.funnel_counts),
        "top_lead_id": top_lead.mol_id if top_lead else None,
        "top_lead_score": top_lead.overall_lead_score if top_lead else None,
    }


def _summarize_json_dict(raw: dict[str, Any], fallback_run_id: str) -> dict[str, Any]:
    """Build summary dict from raw JSON report dictionary without full Pydantic validation."""
    leads = raw.get("lead_ranking") or []
    top_lead = leads[0] if leads and isinstance(leads[0], dict) else {}
    tgt = raw.get("target") or {}
    return {
        "run_id": raw.get("run_id", fallback_run_id),
        "created_at": raw.get("created_at", ""),
        "project_name": raw.get("project_name", ""),
        "target_name": tgt.get("target_name", ""),
        "pdb_id": tgt.get("pdb_id", ""),
        "execution_mode": raw.get("execution_mode", "local"),
        "funnel_counts": raw.get("funnel_counts") or {},
        "top_lead_id": top_lead.get("mol_id"),
        "top_lead_score": top_lead.get("overall_lead_score"),
    }


def _extract_molecule_map(report: PipelineReport) -> dict[str, str]:
    """Map unique SMILES -> representative mol_id from lead_ranking and generated_molecules."""
    smiles_to_id: dict[str, str] = {}
    for lead in report.lead_ranking:
        smi = (lead.smiles or "").strip()
        if smi and smi not in smiles_to_id:
            smiles_to_id[smi] = lead.mol_id
    for gen in report.generated_molecules:
        smi = (gen.smiles or "").strip()
        if smi and smi not in smiles_to_id:
            smiles_to_id[smi] = gen.mol_id
    return smiles_to_id


def _lead_snapshot(report: PipelineReport) -> dict[str, Any] | None:
    if not report.lead_ranking:
        return None
    top = report.lead_ranking[0]
    return {
        "mol_id": top.mol_id,
        "smiles": top.smiles,
        "warhead_type": top.warhead_type,
        "overall_lead_score": top.overall_lead_score,
        "dg_fep_kcal": top.dg_fep_kcal,
        "adme_score": top.adme_score,
        "predicted_kd_nm": top.predicted_kd_nm,
        "pocket_stability_score": top.pocket_stability_score,
    }


class RunStorage:
    """Thread-safe persistence manager for PipelineReport using SQLite (or PostgreSQL) + JSON mirror."""

    def __init__(self, runs_dir: Path | None = None, database_url: str | None = None) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir is not None else DATA_RUNS_DIR
        raw_db_url = database_url if database_url is not None else os.getenv("DATABASE_URL", "")
        self.database_url = (raw_db_url or "").strip()
        self._lock = threading.Lock()
        self._backend = "sqlite"
        self._pg_driver: str | None = None
        self._pg_mod: Any = None
        self._sqlite_conn: sqlite3.Connection | None = None
        self._pg_conn: Any = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.database_url.lower().startswith(("postgresql://", "postgres://")):
            for mod_name in ("psycopg", "psycopg2"):
                try:
                    mod = __import__(mod_name)
                    conn = mod.connect(self.database_url)
                    with conn.cursor() as cur:
                        for stmt in _PG_SCHEMA_SQL.strip().split(";"):
                            stmt_clean = stmt.strip()
                            if stmt_clean:
                                cur.execute(stmt_clean)
                    conn.commit()
                    self._backend = "postgres"
                    self._pg_driver = mod_name
                    self._pg_mod = mod
                    self._pg_conn = conn
                    return
                except Exception as exc:
                    logger.warning("PostgreSQL backend unavailable via %s, falling back to SQLite: %s", mod_name, exc)

        self._backend = "sqlite"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        db_path = self.runs_dir / "aidocking.db"
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        conn.executescript(_SQLITE_SCHEMA_SQL)
        conn.commit()
        self._sqlite_conn = conn

    def close(self) -> None:
        with self._lock:
            if self._sqlite_conn is not None:
                try:
                    self._sqlite_conn.close()
                except Exception:
                    pass
                self._sqlite_conn = None
            if self._pg_conn is not None:
                try:
                    self._pg_conn.close()
                except Exception:
                    pass
                self._pg_conn = None

    def _ensure_sqlite_conn(self) -> sqlite3.Connection:
        if self._sqlite_conn is None:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            db_path = self.runs_dir / "aidocking.db"
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.executescript(_SQLITE_SCHEMA_SQL)
            conn.commit()
            self._sqlite_conn = conn
        return self._sqlite_conn

    def _ensure_pg_conn(self) -> Any:
        if self._pg_conn is None or getattr(self._pg_conn, "closed", False):
            self._pg_conn = self._pg_mod.connect(self.database_url)
        return self._pg_conn

    def _upsert_db_locked(self, report: PipelineReport) -> None:
        top_lead = report.lead_ranking[0] if report.lead_ranking else None
        params = (
            report.run_id,
            report.created_at,
            report.project_name,
            report.target.target_name,
            report.target.pdb_id,
            report.execution_mode.value,
            top_lead.mol_id if top_lead else None,
            float(top_lead.overall_lead_score) if top_lead else None,
            json.dumps(report.funnel_counts, ensure_ascii=False),
            report.model_dump_json(),
        )
        if self._backend == "postgres":
            conn = self._ensure_pg_conn()
            sql = (
                "INSERT INTO pipeline_runs "
                "(run_id, created_at, project_name, target_name, pdb_id, execution_mode, "
                "top_lead_id, top_lead_score, funnel_json, report_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (run_id) DO UPDATE SET "
                "created_at = EXCLUDED.created_at, "
                "project_name = EXCLUDED.project_name, "
                "target_name = EXCLUDED.target_name, "
                "pdb_id = EXCLUDED.pdb_id, "
                "execution_mode = EXCLUDED.execution_mode, "
                "top_lead_id = EXCLUDED.top_lead_id, "
                "top_lead_score = EXCLUDED.top_lead_score, "
                "funnel_json = EXCLUDED.funnel_json, "
                "report_json = EXCLUDED.report_json"
            )
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()
            return

        conn = self._ensure_sqlite_conn()
        sql = (
            "INSERT INTO pipeline_runs "
            "(run_id, created_at, project_name, target_name, pdb_id, execution_mode, "
            "top_lead_id, top_lead_score, funnel_json, report_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(run_id) DO UPDATE SET "
            "created_at = excluded.created_at, "
            "project_name = excluded.project_name, "
            "target_name = excluded.target_name, "
            "pdb_id = excluded.pdb_id, "
            "execution_mode = excluded.execution_mode, "
            "top_lead_id = excluded.top_lead_id, "
            "top_lead_score = excluded.top_lead_score, "
            "funnel_json = excluded.funnel_json, "
            "report_json = excluded.report_json"
        )
        conn.execute(sql, params)
        conn.commit()

    def save_run(self, report: PipelineReport) -> None:
        """Persist PipelineReport to both JSON file (compat) and SQLite/PostgreSQL."""
        clean_id = (report.run_id or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
            raise ValueError(f"Invalid run_id '{report.run_id}'")

        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.runs_dir / f"{clean_id}.json"
            out_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to write run JSON %s: %s", clean_id, exc)

        try:
            with self._lock:
                self._upsert_db_locked(report)
        except Exception as exc:
            logger.warning("Failed to persist run %s to %s database: %s", clean_id, self._backend, exc)

    def get_run(self, run_id: str) -> PipelineReport | None:
        """Fetch PipelineReport from DB first; fallback to legacy JSON and backfill index."""
        clean_id = (run_id or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
            return None

        report_json: str | None = None
        try:
            with self._lock:
                if self._backend == "postgres":
                    conn = self._ensure_pg_conn()
                    with conn.cursor() as cur:
                        cur.execute("SELECT report_json FROM pipeline_runs WHERE run_id = %s", (clean_id,))
                        row = cur.fetchone()
                        if row:
                            report_json = row[0]
                else:
                    conn = self._ensure_sqlite_conn()
                    cur = conn.execute("SELECT report_json FROM pipeline_runs WHERE run_id = ?", (clean_id,))
                    row = cur.fetchone()
                    if row is not None:
                        report_json = row["report_json"]
        except Exception as exc:
            logger.warning("Failed to query run %s from %s database: %s", clean_id, self._backend, exc)

        if report_json:
            try:
                return PipelineReport.model_validate_json(report_json)
            except Exception as exc:
                logger.warning("Corrupted DB report_json for %s: %s", clean_id, exc)

        json_path = self.runs_dir / f"{clean_id}.json"
        if not json_path.is_file():
            return None
        try:
            report = PipelineReport.model_validate_json(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load run JSON %s: %s", clean_id, exc)
            return None

        try:
            with self._lock:
                self._upsert_db_locked(report)
        except Exception as exc:
            logger.debug("Failed to backfill run %s into DB: %s", clean_id, exc)
        return report

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Merge SQLite/PostgreSQL summaries with unindexed JSON files, sorted newest-first."""
        summaries: dict[str, dict[str, Any]] = {}
        try:
            with self._lock:
                if self._backend == "postgres":
                    conn = self._ensure_pg_conn()
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT run_id, created_at, project_name, target_name, pdb_id, "
                            "execution_mode, funnel_json, top_lead_id, top_lead_score "
                            "FROM pipeline_runs ORDER BY created_at DESC"
                        )
                        rows = cur.fetchall()
                    for r in rows:
                        funnel = json.loads(r[6]) if r[6] else {}
                        summaries[r[0]] = {
                            "run_id": r[0],
                            "created_at": r[1],
                            "project_name": r[2],
                            "target_name": r[3],
                            "pdb_id": r[4],
                            "execution_mode": r[5],
                            "funnel_counts": funnel,
                            "top_lead_id": r[7],
                            "top_lead_score": r[8],
                        }
                else:
                    conn = self._ensure_sqlite_conn()
                    cur = conn.execute(
                        "SELECT run_id, created_at, project_name, target_name, pdb_id, "
                        "execution_mode, funnel_json, top_lead_id, top_lead_score "
                        "FROM pipeline_runs ORDER BY created_at DESC"
                    )
                    for r in cur.fetchall():
                        funnel = json.loads(r["funnel_json"]) if r["funnel_json"] else {}
                        summaries[r["run_id"]] = {
                            "run_id": r["run_id"],
                            "created_at": r["created_at"],
                            "project_name": r["project_name"],
                            "target_name": r["target_name"],
                            "pdb_id": r["pdb_id"],
                            "execution_mode": r["execution_mode"],
                            "funnel_counts": funnel,
                            "top_lead_id": r["top_lead_id"],
                            "top_lead_score": r["top_lead_score"],
                        }
        except Exception as exc:
            logger.warning("Failed to list runs from %s database: %s", self._backend, exc)

        if self.runs_dir.is_dir():
            for file_path in sorted(
                self.runs_dir.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                run_id = file_path.stem
                if run_id in summaries or not _SAFE_RUN_ID_RE.fullmatch(run_id):
                    continue
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                    summaries[run_id] = _summarize_json_dict(raw, run_id)
                except Exception as exc:
                    logger.debug("Skipping unreadable run file %s: %s", file_path, exc)

        ordered = sorted(summaries.values(), key=lambda item: str(item.get("created_at", "")), reverse=True)
        return ordered[: max(1, int(limit))]

    def delete_run(self, run_id: str) -> bool:
        """Delete a run from both SQLite/PostgreSQL and JSON file on disk."""
        clean_id = (run_id or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_id):
            return False

        db_deleted = False
        try:
            with self._lock:
                if self._backend == "postgres":
                    conn = self._ensure_pg_conn()
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM pipeline_runs WHERE run_id = %s", (clean_id,))
                        db_deleted = cur.rowcount > 0
                    conn.commit()
                else:
                    conn = self._ensure_sqlite_conn()
                    cur = conn.execute("DELETE FROM pipeline_runs WHERE run_id = ?", (clean_id,))
                    db_deleted = cur.rowcount > 0
                    conn.commit()
        except Exception as exc:
            logger.warning("Failed to delete run %s from %s database: %s", clean_id, self._backend, exc)

        json_deleted = False
        json_path = self.runs_dir / f"{clean_id}.json"
        if json_path.is_file():
            try:
                json_path.unlink()
                json_deleted = True
            except Exception as exc:
                logger.warning("Failed to delete JSON file for run %s: %s", clean_id, exc)

        return bool(db_deleted or json_deleted)

    def compare_runs(self, run_a: str, run_b: str) -> dict[str, Any]:
        """Compare two persisted pipeline runs across target, funnel, Top-1 lead deltas, and molecule sets."""
        clean_a = (run_a or "").strip()
        clean_b = (run_b or "").strip()
        if not _SAFE_RUN_ID_RE.fullmatch(clean_a) or not _SAFE_RUN_ID_RE.fullmatch(clean_b):
            raise ValueError("Invalid run_id format for comparison")

        rep_a = self.get_run(clean_a)
        if rep_a is None:
            raise ValueError(f"Run '{clean_a}' not found")
        rep_b = self.get_run(clean_b)
        if rep_b is None:
            raise ValueError(f"Run '{clean_b}' not found")

        funnel_keys = list(dict.fromkeys(list(rep_a.funnel_counts.keys()) + list(rep_b.funnel_counts.keys())))
        funnel_diff: dict[str, dict[str, int]] = {}
        for k in funnel_keys:
            va = int(rep_a.funnel_counts.get(k, 0))
            vb = int(rep_b.funnel_counts.get(k, 0))
            funnel_diff[k] = {"run_a": va, "run_b": vb, "delta": vb - va}

        lead_a = rep_a.lead_ranking[0] if rep_a.lead_ranking else None
        lead_b = rep_b.lead_ranking[0] if rep_b.lead_ranking else None

        delta_score = (
            round(lead_b.overall_lead_score - lead_a.overall_lead_score, 3)
            if lead_a and lead_b
            else None
        )
        delta_dg_fep = (
            round(lead_b.dg_fep_kcal - lead_a.dg_fep_kcal, 3)
            if lead_a and lead_b
            else None
        )
        delta_adme = (
            round(lead_b.adme_score - lead_a.adme_score, 3)
            if lead_a and lead_b
            else None
        )

        map_a = _extract_molecule_map(rep_a)
        map_b = _extract_molecule_map(rep_b)
        set_a = set(map_a.keys())
        set_b = set(map_b.keys())
        common_smi = sorted(set_a & set_b)
        unique_a_smi = sorted(set_a - set_b)
        unique_b_smi = sorted(set_b - set_a)
        union_count = len(set_a | set_b)

        return {
            "run_a": _summarize_report(rep_a),
            "run_b": _summarize_report(rep_b),
            "target_comparison": {
                "target_a": rep_a.target.target_name,
                "target_b": rep_b.target.target_name,
                "pdb_a": rep_a.target.pdb_id,
                "pdb_b": rep_b.target.pdb_id,
                "same_target": rep_a.target.target_name == rep_b.target.target_name,
                "same_pdb": rep_a.target.pdb_id.upper() == rep_b.target.pdb_id.upper(),
            },
            "funnel_diff": funnel_diff,
            "top_lead_a": _lead_snapshot(rep_a),
            "top_lead_b": _lead_snapshot(rep_b),
            "delta_score": delta_score,
            "delta_dg_fep": delta_dg_fep,
            "delta_adme": delta_adme,
            "common_smiles": common_smi,
            "unique_to_a_smiles": unique_a_smi,
            "unique_to_b_smiles": unique_b_smi,
            "common_molecules": [
                {"smiles": s, "mol_id_a": map_a[s], "mol_id_b": map_b[s]} for s in common_smi
            ],
            "unique_to_a": [{"mol_id": map_a[s], "smiles": s} for s in unique_a_smi],
            "unique_to_b": [{"mol_id": map_b[s], "smiles": s} for s in unique_b_smi],
            "jaccard_similarity": round(len(common_smi) / union_count, 4) if union_count else 0.0,
        }
