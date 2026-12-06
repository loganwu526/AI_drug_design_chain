"""High-Throughput Compound Library Virtual Screening (SDF / CSV / SMI + ADME + Pharmacophore + Docking)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from core.models import ExecutionMode, TargetConfig
from modules.chem_utils import detect_covalent_warhead_mol
from modules.docking import run_docking_suite
from modules.screening import ADMEScreener

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

_SMILES_HEADERS = {"smiles", "smi", "canonical_smiles", "isomeric_smiles", "structure", "mol_smiles"}
_ID_HEADERS = {"mol_id", "id", "name", "compound_id", "title", "cid", "cmpd_id", "ligand_id"}
_EXPORT_CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "mol_id",
    "smiles",
    "composite_score",
    "docking_kcal",
    "adme_score",
    "esol_logs",
    "solubility_class",
    "lipinski_violations",
    "passed_adme",
    "pharmacophore_fit",
    "is_covalent",
    "warhead_type",
    "pains_alerts",
    "docking_error",
)


def export_hits_csv(hits: list[dict[str, Any]]) -> str:
    """Serialize ranked virtual screening hit dictionaries into an RFC 4180 CSV string."""
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(_EXPORT_CSV_COLUMNS)
    for hit in hits:
        row: list[Any] = []
        for col in _EXPORT_CSV_COLUMNS:
            val = hit.get(col)
            if val is None:
                row.append("")
            elif isinstance(val, list):
                row.append("; ".join(str(x) for x in val))
            else:
                row.append(val)
        writer.writerow(row)
    return buf.getvalue()


def _canonicalize_smiles(raw_smiles: str) -> str | None:
    """Validate and canonicalize a SMILES string using RDKit."""
    text = (raw_smiles or "").strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _unique_mol_id(raw_id: str | None, index: int, seen_ids: set[str]) -> str:
    """Return a clean, unique compound identifier."""
    base = (raw_id or "").strip() or f"CMPD-{index:04d}"
    candidate = base
    suffix = 2
    while candidate in seen_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    seen_ids.add(candidate)
    return candidate


def parse_compound_library(
    content: str,
    file_format: str = "csv",
    max_compounds: int = 100,
) -> list[dict[str, str]]:
    """Parse an SDF, CSV, or SMI compound library into validated [{mol_id, smiles}] records.

    Args:
        content: Raw text content of the SDF, CSV, or SMI file.
        file_format: Format identifier ("sdf", "csv", "smi", with or without leading dot).
        max_compounds: Maximum number of valid compounds to return (minimum 1).

    Returns:
        List of dicts with keys "mol_id" and "smiles", containing only RDKit-valid structures.
    """
    if max_compounds < 1:
        raise ValueError("max_compounds must be at least 1")

    fmt = (file_format or "csv").strip().lower().lstrip(".")
    if fmt in {"smiles", "txt"}:
        fmt = "smi"
    if fmt not in {"sdf", "csv", "smi"}:
        raise ValueError(f"Unsupported compound library format '{file_format}'. Expected 'sdf', 'csv', or 'smi'.")

    if not content or not content.strip():
        return []

    parsed: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    if fmt == "sdf":
        stream = io.BytesIO(content.encode("utf-8", errors="ignore"))
        supplier = Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=True)
        for idx, mol in enumerate(supplier, start=1):
            if len(parsed) >= max_compounds:
                break
            if mol is None or mol.GetNumAtoms() == 0:
                continue
            try:
                smi = Chem.MolToSmiles(mol, canonical=True)
            except Exception:
                continue
            if not smi:
                continue

            raw_id = ""
            if mol.HasProp("_Name"):
                raw_id = mol.GetProp("_Name").strip()
            if not raw_id:
                for prop_key in ("mol_id", "ID", "id", "Name", "name", "COMPOUND_ID", "CID"):
                    if mol.HasProp(prop_key):
                        val = mol.GetProp(prop_key).strip()
                        if val:
                            raw_id = val
                            break
            mol_id = _unique_mol_id(raw_id, idx, seen_ids)
            parsed.append({"mol_id": mol_id, "smiles": smi})

    elif fmt == "csv":
        lines = [ln for ln in content.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            return []

        sample = "\n".join(lines[:5])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel

        reader = csv.reader(io.StringIO("\n".join(lines)), dialect)
        rows = [row for row in reader if any(cell.strip() for cell in row)]
        if not rows:
            return []

        first_row_lower = [c.strip().lower().lstrip("\ufeff") for c in rows[0]]
        smiles_col: int | None = None
        id_col: int | None = None

        for col_idx, header in enumerate(first_row_lower):
            if smiles_col is None and header in _SMILES_HEADERS:
                smiles_col = col_idx
            elif id_col is None and header in _ID_HEADERS:
                id_col = col_idx

        has_header = smiles_col is not None or id_col is not None
        data_rows = rows[1:] if has_header else rows

        # Fallback: infer which column holds valid SMILES if header was absent or non-standard
        if smiles_col is None and data_rows:
            for col_idx in range(len(data_rows[0])):
                if _canonicalize_smiles(data_rows[0][col_idx]) is not None:
                    smiles_col = col_idx
                    break
            if smiles_col is None:
                smiles_col = 0
            if id_col is None and len(data_rows[0]) > 1:
                id_col = 1 if smiles_col == 0 else 0

        for idx, row in enumerate(data_rows, start=1):
            if len(parsed) >= max_compounds:
                break
            if smiles_col is None or smiles_col >= len(row):
                continue
            smi = _canonicalize_smiles(row[smiles_col])
            if smi is None:
                continue
            raw_id = row[id_col].strip() if (id_col is not None and id_col < len(row)) else ""
            mol_id = _unique_mol_id(raw_id, idx, seen_ids)
            parsed.append({"mol_id": mol_id, "smiles": smi})

    else:  # smi
        for idx, raw_line in enumerate(content.splitlines(), start=1):
            if len(parsed) >= max_compounds:
                break
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            smi = _canonicalize_smiles(parts[0])
            if smi is None:
                continue
            raw_id = parts[1] if len(parts) > 1 else ""
            mol_id = _unique_mol_id(raw_id, idx, seen_ids)
            parsed.append({"mol_id": mol_id, "smiles": smi})

    return parsed


def _compute_pharmacophore_fits(
    reference_smiles: str,
    valid_compounds: list[dict[str, str]],
) -> dict[str, float]:
    """Compute pharmacophore fit scores (0.0-1.0) using modules.pharmacophore with safe Morgan fallback."""
    ref_mol = Chem.MolFromSmiles(reference_smiles)
    if ref_mol is None:
        raise ValueError(f"Invalid reference_pharmacophore_smiles: {reference_smiles}")

    try:
        from modules.pharmacophore import screen_pharmacophore

        pharma_results = screen_pharmacophore(
            reference_smiles=reference_smiles,
            candidates=valid_compounds,
            min_fit_score=0.0,
        )
        fit_map: dict[str, float] = {}
        for item in pharma_results:
            score = float(item.get("fit_score", 0.0))
            mid = item.get("mol_id")
            smi = item.get("smiles")
            if mid:
                fit_map[str(mid)] = round(max(0.0, min(1.0, score)), 3)
            if smi and str(smi) not in fit_map:
                fit_map[str(smi)] = round(max(0.0, min(1.0, score)), 3)
        return fit_map
    except ImportError:
        # Fallback when modules/pharmacophore.py is not yet present: Morgan Tanimoto similarity
        ref_fp = _MORGAN_GEN.GetFingerprint(ref_mol)
        fit_map = {}
        for comp in valid_compounds:
            mol = Chem.MolFromSmiles(comp["smiles"])
            if mol is None:
                continue
            fp = _MORGAN_GEN.GetFingerprint(mol)
            sim = float(DataStructs.TanimotoSimilarity(ref_fp, fp))
            fit_map[comp["mol_id"]] = round(max(0.0, min(1.0, sim)), 3)
        return fit_map


def run_virtual_screening(
    compounds: list[dict[str, str]],
    target: TargetConfig,
    min_adme_score: float = 40.0,
    min_esol_logs: float = -6.5,
    max_lipinski: int = 1,
    dock_top_k: int = 5,
    reference_pharmacophore_smiles: str | None = None,
    docking_engines: list[str] | None = None,
    execution_mode: ExecutionMode = ExecutionMode.LOCAL,
) -> dict[str, Any]:
    """Run a 3-stage virtual screening funnel: ADME/ESOL/PAINS -> Pharmacophore (optional) -> Docking.

    Args:
        compounds: List of compound dicts with "mol_id" and "smiles".
        target: TargetConfig specifying the receptor PDB and binding site.
        min_adme_score: Minimum ADME score (0-100) to pass Stage 1.
        min_esol_logs: Minimum Delaney ESOL LogS to pass Stage 1.
        max_lipinski: Maximum allowed Lipinski Rule-of-5 violations.
        dock_top_k: Number of top-ranked ADME-passing hits to dock in Stage 3.
        reference_pharmacophore_smiles: Optional reference ligand SMILES for Stage 2 pharmacophore fitting.
        docking_engines: Docking engine list (defaults to ["CovDocker", "AutoDock-Vina"]).
        execution_mode: Execution mode for docking stage.

    Returns:
        Dictionary containing screening funnel counts, ranked hits table, and top docked pose summaries.
    """
    if not compounds:
        raise ValueError("compounds list must not be empty")
    if dock_top_k < 0:
        raise ValueError("dock_top_k must be >= 0")

    total_input = len(compounds)
    valid_compounds: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(compounds, start=1):
        raw_smi = entry.get("smiles") or entry.get("SMILES") or ""
        canonical = _canonicalize_smiles(str(raw_smi))
        if canonical is None:
            continue
        raw_id = entry.get("mol_id") or entry.get("id") or entry.get("name") or ""
        mol_id = _unique_mol_id(str(raw_id), idx, seen_ids)
        valid_compounds.append({"mol_id": mol_id, "smiles": canonical})

    if not valid_compounds:
        raise ValueError("No valid SMILES structures found in input compound library.")

    # Stage 1: Batch ADME, ESOL solubility, Lipinski, PAINS/Brenk screening
    screener = ADMEScreener(adme_min_score=min_adme_score, min_esol_logs=min_esol_logs)
    adme_map: dict[str, Any] = {}
    warhead_map: dict[str, str | None] = {}
    passed_adme_ids: set[str] = set()

    for comp in valid_compounds:
        mid = comp["mol_id"]
        smi = comp["smiles"]
        res = screener.screen_one(mid, smi)
        adme_map[mid] = res

        mol = Chem.MolFromSmiles(smi)
        wh_name, _ = detect_covalent_warhead_mol(mol) if mol is not None else (None, 0.0)
        warhead_map[mid] = wh_name

        if (
            res.adme_score >= min_adme_score
            and res.esol_logs >= min_esol_logs
            and res.lipinski_violations <= max_lipinski
        ):
            passed_adme_ids.add(mid)

    # Stage 2 (Optional): 3D/2D Pharmacophore fit scoring
    ref_smi = (reference_pharmacophore_smiles or "").strip() or None
    pharma_fit_map: dict[str, float] = {}
    if ref_smi is not None:
        pharma_fit_map = _compute_pharmacophore_fits(ref_smi, valid_compounds)

    # Pre-rank ADME-passing compounds to select top_k for Stage 3 docking
    def _pre_dock_key(comp: dict[str, str]) -> float:
        mid = comp["mol_id"]
        adme_val = float(adme_map[mid].adme_score)
        if ref_smi is not None:
            pfit = pharma_fit_map.get(mid, pharma_fit_map.get(comp["smiles"], 0.0))
            return 0.70 * adme_val + 30.0 * pfit
        return adme_val

    adme_passing_list = [c for c in valid_compounds if c["mol_id"] in passed_adme_ids]
    adme_passing_list.sort(key=_pre_dock_key, reverse=True)
    to_dock = adme_passing_list[:dock_top_k] if dock_top_k > 0 else []

    # Stage 3: Parallel AutoDock Vina / CovDocker docking with per-molecule fault tolerance
    engines = docking_engines or ["CovDocker", "AutoDock-Vina"]
    docked_best_pose: dict[str, Any] = {}
    docking_error_map: dict[str, str] = {}
    docking_errors: list[dict[str, str]] = []
    top_poses: list[dict[str, Any]] = []

    def _dock_single_compound(comp: dict[str, str]) -> tuple[str, str, Any | None, str | None]:
        mid = comp["mol_id"]
        smi = comp["smiles"]
        try:
            poses = run_docking_suite(
                mol_id=mid,
                smiles=smi,
                target=target,
                engines=engines,
                execution_mode=execution_mode,
            )
            if not poses:
                return mid, smi, None, None
            best_pose = min(poses, key=lambda p: p.binding_energy_kcal)
            return mid, smi, best_pose, None
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            return mid, smi, None, err_msg

    if to_dock:
        max_workers = min(3, max(1, len(to_dock)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_dock_single_compound, comp) for comp in to_dock]
            for fut in futures:
                mid, smi, best_pose, err_msg = fut.result()
                if err_msg is not None:
                    docking_error_map[mid] = err_msg
                    docking_errors.append(
                        {
                            "mol_id": mid,
                            "smiles": smi,
                            "error": err_msg,
                        }
                    )
                    continue
                if best_pose is None:
                    continue
                docked_best_pose[mid] = best_pose
                top_poses.append(
                    {
                        "pose_id": best_pose.pose_id,
                        "mol_id": best_pose.mol_id,
                        "smiles": best_pose.smiles,
                        "engine": best_pose.engine,
                        "binding_energy_kcal": best_pose.binding_energy_kcal,
                        "is_covalent": best_pose.is_covalent,
                        "covalent_residue": best_pose.covalent_residue,
                        "warhead_type": best_pose.warhead_type,
                        "covalent_bond_distance_a": best_pose.covalent_bond_distance_a,
                        "interacting_residues": best_pose.interacting_residues,
                        "pdb_block": best_pose.pdb_block,
                    }
                )

    # Assemble unified hits table and composite scoring
    hits: list[dict[str, Any]] = []
    for comp in valid_compounds:
        mid = comp["mol_id"]
        smi = comp["smiles"]
        adme_res = adme_map[mid]
        passed_adme = mid in passed_adme_ids
        pfit = (
            pharma_fit_map.get(mid, pharma_fit_map.get(smi, 0.0))
            if ref_smi is not None
            else None
        )
        pose = docked_best_pose.get(mid)

        if pose is not None:
            docking_kcal: float | None = round(float(pose.binding_energy_kcal), 3)
            is_covalent = bool(pose.is_covalent)
            warhead_type = pose.warhead_type if is_covalent else warhead_map[mid]
            dock_pts = max(0.0, min(100.0, (-docking_kcal - 3.0) * 10.0))
            if pfit is not None:
                composite = 0.45 * dock_pts + 0.35 * adme_res.adme_score + 0.20 * (pfit * 100.0)
            else:
                composite = 0.55 * dock_pts + 0.45 * adme_res.adme_score
        else:
            docking_kcal = None
            is_covalent = False
            warhead_type = warhead_map[mid]
            base_score = (
                0.65 * adme_res.adme_score + 0.35 * (pfit * 100.0)
                if pfit is not None
                else adme_res.adme_score
            )
            composite = base_score * (0.50 if passed_adme else 0.35)

        hits.append(
            {
                "rank": 0,
                "mol_id": mid,
                "smiles": smi,
                "adme_score": round(float(adme_res.adme_score), 1),
                "esol_logs": round(float(adme_res.esol_logs), 3),
                "solubility_class": adme_res.solubility_class,
                "lipinski_violations": int(adme_res.lipinski_violations),
                "pains_alerts": list(adme_res.pains_alerts),
                "passed_adme": passed_adme,
                "pharmacophore_fit": round(float(pfit), 3) if pfit is not None else None,
                "docking_kcal": docking_kcal,
                "docking_error": docking_error_map.get(mid),
                "is_covalent": is_covalent,
                "warhead_type": warhead_type,
                "composite_score": round(max(0.0, min(100.0, composite)), 2),
            }
        )

    hits.sort(key=lambda h: (h["docking_kcal"] is not None, h["composite_score"]), reverse=True)
    for rank_idx, hit in enumerate(hits, start=1):
        hit["rank"] = rank_idx

    top_poses.sort(key=lambda p: p["binding_energy_kcal"])

    return {
        "target_name": target.target_name,
        "pdb_id": target.pdb_id,
        "funnel": {
            "total_input": total_input,
            "valid_smiles": len(valid_compounds),
            "passed_adme": len(passed_adme_ids),
            "docked_hits": len(top_poses),
            "docking_failed": len(docking_errors),
        },
        "filters": {
            "min_adme_score": min_adme_score,
            "min_esol_logs": min_esol_logs,
            "max_lipinski": max_lipinski,
            "dock_top_k": dock_top_k,
            "reference_pharmacophore_smiles": ref_smi,
        },
        "hits": hits,
        "top_poses": top_poses,
        "docking_errors": docking_errors,
    }
