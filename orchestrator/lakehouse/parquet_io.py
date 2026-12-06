from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

CORE_TABLES: tuple[str, ...] = (
    "runs",
    "targets",
    "cell_perturbations",
    "compounds",
    "docking_scores",
    "admet_retrosynth",
    "clinical_ddi_alerts",
    "pareto_frontier",
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "runs": pa.schema(
        [
            ("run_id", pa.string()),
            ("project_name", pa.string()),
            ("hardware_profile", pa.string()),
            ("status", pa.string()),
            ("disease_context", pa.string()),
            ("gwas_variant_id", pa.string()),
            ("seed_source", pa.string()),
            ("created_at", pa.string()),
            ("finished_at", pa.string()),
            ("config_json", pa.string()),
        ]
    ),
    "targets": pa.schema(
        [
            ("target_id", pa.string()),
            ("run_id", pa.string()),
            ("gene_symbol", pa.string()),
            ("ensembl_id", pa.string()),
            ("uniprot_id", pa.string()),
            ("direction", pa.string()),
            ("log2_fc", pa.float64()),
            ("causal_prob", pa.float64()),
            ("primary_cell_state_id", pa.string()),
            ("protein_class", pa.string()),
            ("recommended_modality", pa.string()),
            ("structure_source", pa.string()),
            ("pdb_or_cif_path", pa.string()),
            ("consensus_pocket_center", pa.list_(pa.float64())),
            ("consensus_box_size", pa.list_(pa.float64())),
            ("covalent_residue", pa.string()),
            ("organ_safety_json", pa.string()),
        ]
    ),
    "compounds": pa.schema(
        [
            ("mol_id", pa.string()),
            ("run_id", pa.string()),
            ("parent_mol_id", pa.string()),
            ("inchikey", pa.string()),
            ("canonical_smiles", pa.string()),
            ("protonated_smiles_ph74", pa.string()),
            ("source_stage", pa.string()),
            ("generation_mode", pa.string()),
            ("warhead_type", pa.string()),
            ("mw", pa.float64()),
            ("clogp", pa.float64()),
            ("tpsa", pa.float64()),
            ("hbd", pa.int64()),
            ("hba", pa.int64()),
            ("rot_bonds", pa.int64()),
            ("sdf_3d_path", pa.string()),
        ]
    ),
    "cell_perturbations": pa.schema(
        [
            ("perturb_id", pa.string()),
            ("run_id", pa.string()),
            ("mol_id", pa.string()),
            ("perturbation_type", pa.string()),
            ("perturbation_name", pa.string()),
            ("cell_state_id", pa.string()),
            ("is_counter_screen", pa.bool_()),
            ("tissue_name", pa.string()),
            ("decoder", pa.string()),
            ("dose_um", pa.float64()),
            ("target_gene_lfc", pa.float64()),
            ("disease_reversal_score", pa.float64()),
            ("healthy_shift_l2", pa.float64()),
            ("stress_marker_max_lfc", pa.float64()),
            ("top_residual_genes_json", pa.string()),
            ("safety_flags", pa.list_(pa.string())),
            ("provenance", pa.string()),
        ]
    ),
    "docking_scores": pa.schema(
        [
            ("score_id", pa.string()),
            ("run_id", pa.string()),
            ("mol_id", pa.string()),
            ("target_id", pa.string()),
            ("engine", pa.string()),
            ("pose_rank", pa.int64()),
            ("binding_energy_kcal", pa.float64()),
            ("boltz2_iptm", pa.float64()),
            ("boltz2_ptm", pa.float64()),
            ("boltz2_ligand_plddt", pa.float64()),
            ("redocking_rmsd_a", pa.float64()),
            ("md_ligand_rmsd_a", pa.float64()),
            ("md_pocket_stability", pa.float64()),
            ("dg_fep_kcal", pa.float64()),
            ("predicted_kd_nm", pa.float64()),
            ("kinact_ki", pa.float64()),
            ("complex_file_path", pa.string()),
        ]
    ),
    "admet_retrosynth": pa.schema(
        [
            ("admet_id", pa.string()),
            ("run_id", pa.string()),
            ("mol_id", pa.string()),
            ("passed_hard_redlines", pa.bool_()),
            ("redline_violations", pa.list_(pa.string())),
            ("rdkit_adme_score", pa.float64()),
            ("esol_logs", pa.float64()),
            ("pains_alerts", pa.list_(pa.string())),
            ("cyp1a2_inh_prob", pa.float64()),
            ("cyp2c9_inh_prob", pa.float64()),
            ("cyp2c19_inh_prob", pa.float64()),
            ("cyp2d6_inh_prob", pa.float64()),
            ("cyp3a4_inh_prob", pa.float64()),
            ("pgp_inh_prob", pa.float64()),
            ("pgp_sub_prob", pa.float64()),
            ("herg_prob", pa.float64()),
            ("dili_prob", pa.float64()),
            ("ames_prob", pa.float64()),
            ("bbb_prob", pa.float64()),
            ("hia_prob", pa.float64()),
            ("admet_41_endpoints_json", pa.string()),
            ("txgemma_model", pa.string()),
            ("txgemma_summary_json", pa.string()),
            ("sa_score", pa.float64()),
            ("aizynth_solved", pa.bool_()),
            ("aizynth_steps", pa.int64()),
            ("aizynth_route_json", pa.string()),
        ]
    ),
    "clinical_ddi_alerts": pa.schema(
        [
            ("alert_id", pa.string()),
            ("run_id", pa.string()),
            ("mol_id", pa.string()),
            ("virtual_role", pa.string()),
            ("enzyme_id", pa.string()),
            ("mod_effect", pa.string()),
            ("mod_strength", pa.string()),
            ("enzyme_prob", pa.float64()),
            ("affected_nhi_drug_id", pa.string()),
            ("affected_drug_name_zh", pa.string()),
            ("affected_drug_atc", pa.string()),
            ("severity", pa.string()),
            ("is_prodrug_conflict", pa.bool_()),
            ("mechanism_zh", pa.string()),
            ("safe_alternative_ids", pa.list_(pa.string())),
        ]
    ),
    "pareto_frontier": pa.schema(
        [
            ("frontier_id", pa.string()),
            ("run_id", pa.string()),
            ("mol_id", pa.string()),
            ("target_id", pa.string()),
            ("pareto_rank", pa.int64()),
            ("crowding_distance", pa.float64()),
            ("mpo_score", pa.float64()),
            ("obj_affinity", pa.float64()),
            ("obj_cell_reversal", pa.float64()),
            ("obj_admet_safety", pa.float64()),
            ("obj_synthesizability", pa.float64()),
            ("obj_ddi_freedom", pa.float64()),
            ("ddi_weighted_risk_score", pa.float64()),
            ("counter_screen_passed", pa.bool_()),
            ("is_final_nominated", pa.bool_()),
            ("computed_at", pa.string()),
        ]
    ),
}


def resolve_table_parquet_path(
    pipeline_root: str | Path,
    run_id: str,
    table_name: str,
    partition: str | None = None,
) -> Path:
    if table_name not in TABLE_SCHEMAS:
        raise ValueError(f"Unsupported lakehouse table: {table_name}")
    root = Path(pipeline_root) / run_id
    if table_name == "runs":
        return root / "runs.parquet"
    if partition:
        safe_part = partition.strip("/\\")
        return root / table_name / safe_part / "part-0.parquet"
    return root / table_name / "part-0.parquet"


def _coerce_value(val: Any, field_type: pa.DataType) -> Any:
    if val is None:
        return None
    if pa.types.is_string(field_type):
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False)
        return str(val)
    if pa.types.is_boolean(field_type):
        return bool(val)
    if pa.types.is_integer(field_type):
        return int(val)
    if pa.types.is_floating(field_type):
        return float(val)
    if pa.types.is_list(field_type):
        elem_type = field_type.value_type
        if not isinstance(val, (list, tuple)):
            val = [val]
        return [_coerce_value(x, elem_type) for x in val]
    return val


def _normalize_records(records: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    columns: dict[str, list[Any]] = {field.name: [] for field in schema}
    for row in records:
        for field in schema:
            raw_val = row.get(field.name)
            columns[field.name].append(_coerce_value(raw_val, field.type))
    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def write_table_atomic(
    pipeline_root: str | Path,
    run_id: str,
    table_name: str,
    records: list[dict[str, Any]],
    partition: str | None = None,
) -> Path:
    """Atomically write a lakehouse table as ZSTD-compressed Parquet via .tmp.parquet + os.replace."""
    schema = TABLE_SCHEMAS[table_name]
    target_path = resolve_table_parquet_path(pipeline_root, run_id, table_name, partition=partition)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    table = _normalize_records(records, schema)
    tmp_path = target_path.with_name(f".{target_path.stem}.{uuid.uuid4().hex[:8]}.tmp.parquet")
    try:
        pq.write_table(table, tmp_path, compression="ZSTD")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target_path


def read_table_records(
    pipeline_root: str | Path,
    run_id: str,
    table_name: str,
) -> list[dict[str, Any]]:
    """Read all parquet files belonging to a run's table."""
    if table_name not in TABLE_SCHEMAS:
        raise ValueError(f"Unsupported lakehouse table: {table_name}")
    root = Path(pipeline_root) / run_id
    if table_name == "runs":
        path = root / "runs.parquet"
        return pq.read_table(path).to_pylist() if path.exists() else []
    table_dir = root / table_name
    if not table_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for pfile in sorted(table_dir.rglob("*.parquet")):
        if ".tmp.parquet" in pfile.name:
            continue
        rows.extend(pq.read_table(pfile).to_pylist())
    return rows
