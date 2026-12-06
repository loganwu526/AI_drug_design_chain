"""Docking Redocking Validation Engine (Real-Space Co-Crystal RMSD & Traffic-Light Status)."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdMolAlign
from scipy.optimize import linear_sum_assignment

from core.models import ExecutionMode, TargetConfig
from modules import chem_utils
from modules.chem_utils import DATA_TARGETS_DIR, SOLVENT_AND_COFACTORS, _parse_resi_parts
from modules.docking import run_docking_suite

# Canonical bound-ligand SMILES for built-in RCSB targets where PDB HETATM lacks bond orders
_BUILTIN_TARGET_LIGAND_SMILES: dict[tuple[str, str], str] = {
    ("6OIM", "MOV"): "CCC(=O)N1CCN(c2nc(=O)n(-c3c(C)ccnc3C(C)C)c3nc(-c4c(O)cccc4F)c(F)cc23)[C@H](C)C1",
    ("4I24", "1C9"): "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1NC(=O)CCCN",
    ("6LU7", "PJE"): "N[C@H](C=CC=O)C[C@@H]1CCNC1=O",
    ("2HYY", "STI"): "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
}


def _load_pdb_source(pdb_id: str, pdb_content: str | None) -> tuple[str, str]:
    """Validate pdb_id and load PDB text from pdb_content or local data/targets."""
    cleaned_id = (pdb_id or "").strip().upper()
    if any(tok in cleaned_id for tok in ("/", "\\", "..")):
        raise ValueError(f"Invalid PDB ID: {pdb_id}")

    if pdb_content and pdb_content.strip():
        return (cleaned_id or "CUSTOM"), pdb_content

    if not cleaned_id:
        raise ValueError("Either 'pdb_id' or 'pdb_content' must be provided.")

    pdb_path: Path = DATA_TARGETS_DIR / f"{cleaned_id}.pdb"
    if not pdb_path.exists():
        raise ValueError(f"PDB structure '{cleaned_id}' not found in {DATA_TARGETS_DIR}")
    return cleaned_id, pdb_path.read_text(encoding="utf-8", errors="replace")


def _infer_element(ln: str, aname: str) -> str:
    """Infer normalized heavy-atom element symbol from a PDB ATOM/HETATM line."""
    raw_elem = ln[76:78].strip() if len(ln) >= 78 else ""
    if raw_elem:
        alpha = "".join(ch for ch in raw_elem if ch.isalpha())
        if alpha:
            return alpha[:1].upper() + alpha[1:].lower()
    alpha_name = "".join(ch for ch in aname.lstrip("0123456789") if ch.isalpha())
    return (alpha_name[:1].upper() if alpha_name else "C")


def _extract_cocrystal_ligand(
    pdb_text: str,
    ligand_resname: str | None = None,
) -> dict[str, Any]:
    """Locate and extract the primary co-crystal HETATM ligand (>= 6 heavy atoms)."""
    req_resn = ligand_resname.strip().upper() if ligand_resname and ligand_resname.strip() else None
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    serial_to_group: dict[int, tuple[str, str, str]] = {}
    conect_lines: list[str] = []

    for ln in pdb_text.splitlines():
        if ln.startswith("ENDMDL") and groups:
            break
        if ln.startswith("CONECT"):
            conect_lines.append(ln)
            continue
        if not ln.startswith("HETATM") or len(ln) < 54:
            continue
        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue
        resn = ln[17:20].strip().upper()
        if resn in SOLVENT_AND_COFACTORS:
            continue
        if req_resn and resn != req_resn:
            continue

        aname = ln[12:16].strip()
        elem = _infer_element(ln, aname)
        if elem in ("H", "D") or aname.startswith("H"):
            continue

        try:
            serial = int(ln[6:11].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        _, _, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
        key = (resn, chain, resi_full)
        groups.setdefault(key, []).append({
            "serial": serial,
            "elem": elem,
            "x": x,
            "y": y,
            "z": z,
            "line": ln,
        })
        serial_to_group[serial] = key

    candidates = [(k, atoms) for k, atoms in groups.items() if len(atoms) >= 6]
    if not candidates:
        detail = f" matching '{req_resn}'" if req_resn else ""
        raise ValueError(f"No valid co-crystal HETATM ligand (>= 6 heavy atoms){detail} found in PDB.")

    # Prefer largest heavy-atom count, tie-breaking toward Chain A
    best_key, best_atoms = max(candidates, key=lambda kv: (len(kv[1]), kv[0][1] == "A"))
    resn, chain, resi = best_key
    coords = np.array([[a["x"], a["y"], a["z"]] for a in best_atoms], dtype=np.float64)
    center = coords.mean(axis=0)

    lig_serials = {a["serial"] for a in best_atoms}
    lig_lines = [a["line"] for a in best_atoms]
    for cln in conect_lines:
        nums: list[int] = []
        for tok in cln[6:].split():
            try:
                nums.append(int(tok))
            except ValueError:
                pass
        if nums and nums[0] in lig_serials and all(n in lig_serials for n in nums[1:]):
            lig_lines.append(cln)
    lig_lines.append("END")

    return {
        "resname": resn,
        "chain": chain,
        "resi": resi,
        "atoms": best_atoms,
        "coords": coords,
        "elements": [a["elem"] for a in best_atoms],
        "center": [round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)],
        "pdb_block": "\n".join(lig_lines) + "\n",
    }


def _resolve_reference_smiles(
    pdb_id: str,
    lig_resname: str,
    crystal_ligand_pdb: str,
    reference_smiles: str | None,
) -> str:
    """Resolve and validate reference SMILES from caller override, built-in template, or PDB HETATM."""
    if reference_smiles and reference_smiles.strip():
        mol = Chem.MolFromSmiles(reference_smiles.strip())
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid reference_smiles: {reference_smiles}")
        return Chem.MolToSmiles(mol)

    raw_mol = Chem.MolFromPDBBlock(crystal_ligand_pdb, removeHs=True)

    # Check curated built-in target ligand SMILES when PDB lacks bond orders
    preset_smi = _BUILTIN_TARGET_LIGAND_SMILES.get((pdb_id, lig_resname))
    if preset_smi:
        tmpl = Chem.MolFromSmiles(preset_smi)
        if tmpl is not None:
            if raw_mol is None:
                return Chem.MolToSmiles(tmpl)
            try:
                assigned = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.Mol(raw_mol))
                return Chem.MolToSmiles(assigned)
            except Exception:
                if raw_mol.GetNumAtoms() == tmpl.GetNumAtoms():
                    return Chem.MolToSmiles(tmpl)

    if raw_mol is not None and raw_mol.GetNumAtoms() >= 6:
        # Attempt 3D geometry bond-order perception if PDB has no unsaturated/aromatic bonds
        has_multiple = any(b.GetBondTypeAsDouble() > 1.0 for b in raw_mol.GetBonds())
        if not has_multiple:
            try:
                probe = Chem.MolFromPDBBlock(crystal_ligand_pdb, removeHs=True, sanitize=False)
                if probe is not None:
                    rdDetermineBonds.DetermineBonds(probe, charge=0)
                    Chem.SanitizeMol(probe)
                    return Chem.MolToSmiles(probe)
            except Exception:
                pass
        return Chem.MolToSmiles(raw_mol)

    raise ValueError(
        f"Could not infer valid SMILES from co-crystal ligand '{lig_resname}' in {pdb_id}; "
        "please supply reference_smiles explicitly."
    )


def _extract_docked_ligand_data(pose_pdb_block: str) -> tuple[str, np.ndarray, list[str]]:
    """Extract docked ligand HETATM PDB block, 3D coordinates, and element symbols."""
    het_lines: list[str] = []
    coords: list[list[float]] = []
    elems: list[str] = []
    het_serials: set[int] = set()
    conect_lines: list[str] = []

    for ln in pose_pdb_block.splitlines():
        if ln.startswith("HETATM") and len(ln) >= 54:
            aname = ln[12:16].strip()
            elem = _infer_element(ln, aname)
            if elem in ("H", "D") or aname.startswith("H"):
                continue
            try:
                serial = int(ln[6:11].strip())
                x = float(ln[30:38])
                y = float(ln[38:46])
                z = float(ln[46:54])
            except ValueError:
                continue
            het_serials.add(serial)
            het_lines.append(ln)
            coords.append([x, y, z])
            elems.append(elem)
        elif ln.startswith("CONECT"):
            conect_lines.append(ln)

    for cln in conect_lines:
        nums: list[int] = []
        for tok in cln[6:].split():
            try:
                nums.append(int(tok))
            except ValueError:
                pass
        if nums and nums[0] in het_serials and all(n in het_serials for n in nums[1:]):
            het_lines.append(cln)
    het_lines.append("END")

    coords_arr = np.array(coords, dtype=np.float64) if coords else np.zeros((0, 3), dtype=np.float64)
    return "\n".join(het_lines) + "\n", coords_arr, elems


def _compute_real_space_rmsd(
    crystal_ligand_pdb: str,
    crystal_coords: np.ndarray,
    crystal_elems: list[str],
    docked_ligand_pdb: str,
    docked_coords: np.ndarray,
    docked_elems: list[str],
    reference_smiles: str,
) -> float:
    """Compute real-space symmetry-aware RMSD in the protein receptor coordinate frame."""
    # 1. Preferred: RDKit symmetry-aware in-place CalcRMS (no superposition)
    try:
        tmpl = Chem.MolFromSmiles(reference_smiles)
        cryst_mol = Chem.MolFromPDBBlock(crystal_ligand_pdb, removeHs=True)
        dock_mol = Chem.MolFromPDBBlock(docked_ligand_pdb, removeHs=True)
        if tmpl is not None and cryst_mol is not None and dock_mol is not None:
            cryst_typed = AllChem.AssignBondOrdersFromTemplate(tmpl, cryst_mol)
            dock_typed = AllChem.AssignBondOrdersFromTemplate(tmpl, dock_mol)
            if cryst_typed.GetNumAtoms() == dock_typed.GetNumAtoms():
                rms = float(rdMolAlign.CalcRMS(dock_typed, cryst_typed))
                if math.isfinite(rms):
                    return round(rms, 3)
    except Exception:
        pass

    if len(crystal_coords) == 0 or len(docked_coords) == 0:
        return 99.9

    # 2. Fallback: Optimal 1-to-1 Hungarian matching in real space (preserving protein coordinate frame)
    diff = docked_coords[:, None, :] - crystal_coords[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)

    if len(docked_coords) == len(crystal_coords):
        cost = dist2.copy()
        for i, ei in enumerate(docked_elems):
            for j, ej in enumerate(crystal_elems):
                if ei != ej:
                    cost[i, j] += 1e6
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_d2 = dist2[row_ind, col_ind]
        return round(float(math.sqrt(float(np.mean(matched_d2)))), 3)

    # 3. Unequal atom counts fallback: symmetric heavy-atom nearest-neighbor RMSD in real space
    d2_a = np.min(dist2, axis=1)
    d2_b = np.min(dist2, axis=0)
    sym_msd = 0.5 * (float(np.mean(d2_a)) + float(np.mean(d2_b)))
    return round(float(math.sqrt(max(0.0, sym_msd))), 3)


def _dock_with_optional_custom_pdb(
    pdb_code: str,
    pdb_text: str,
    pdb_content_supplied: bool,
    smiles: str,
    center: tuple[float, float, float],
    execution_mode: ExecutionMode,
) -> Any:
    """Run non-covalent AutoDock Vina docking using either local target PDB or temporary custom PDB."""
    target_path = DATA_TARGETS_DIR / f"{pdb_code}.pdb"
    needs_temp = bool(
        pdb_content_supplied
        and (not target_path.exists() or target_path.read_text(encoding="utf-8", errors="replace") != pdb_text)
    )

    if not needs_temp:
        target = TargetConfig(
            target_name=pdb_code,
            pdb_id=pdb_code,
            binding_site_center=center,
            covalent_residue=None,
        )
        return run_docking_suite(
            mol_id="REDOCK",
            smiles=smiles,
            target=target,
            engines=["AutoDock-Vina"],
            execution_mode=execution_mode,
        )

    DATA_TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    temp_id = f"RDK_{uuid.uuid4().hex[:8].upper()}"
    temp_pdb = DATA_TARGETS_DIR / f"{temp_id}.pdb"
    try:
        temp_pdb.write_text(pdb_text, encoding="utf-8")
        target = TargetConfig(
            target_name=pdb_code,
            pdb_id=temp_id,
            binding_site_center=center,
            covalent_residue=None,
        )
        return run_docking_suite(
            mol_id="REDOCK",
            smiles=smiles,
            target=target,
            engines=["AutoDock-Vina"],
            execution_mode=execution_mode,
        )
    finally:
        for leftover in DATA_TARGETS_DIR.glob(f"{temp_id}*"):
            try:
                leftover.unlink()
            except OSError:
                pass
        with chem_utils._POCKET_CACHE_LOCK:
            stale_keys = [k for k in chem_utils._POCKET_CACHE if k and k[0] == temp_id]
            for k in stale_keys:
                chem_utils._POCKET_CACHE.pop(k, None)


def run_redocking_validation(
    pdb_id: str = "6OIM",
    pdb_content: str | None = None,
    ligand_resname: str | None = None,
    reference_smiles: str | None = None,
    execution_mode: ExecutionMode = ExecutionMode.LOCAL,
) -> dict[str, Any]:
    """Validate docking accuracy by redocking a co-crystal ligand and measuring real-space RMSD.

    Thresholds:
      - ``rmsd_a < 2.0`` -> ``"pass"``
      - ``2.0 <= rmsd_a <= 3.0`` -> ``"warning"``
      - ``rmsd_a > 3.0`` -> ``"fail"``
    """
    pdb_code, pdb_text = _load_pdb_source(pdb_id, pdb_content)
    crystal = _extract_cocrystal_ligand(pdb_text, ligand_resname=ligand_resname)
    resolved_smiles = _resolve_reference_smiles(
        pdb_id=pdb_code,
        lig_resname=crystal["resname"],
        crystal_ligand_pdb=crystal["pdb_block"],
        reference_smiles=reference_smiles,
    )

    center_tuple = (
        float(crystal["center"][0]),
        float(crystal["center"][1]),
        float(crystal["center"][2]),
    )
    poses = _dock_with_optional_custom_pdb(
        pdb_code=pdb_code,
        pdb_text=pdb_text,
        pdb_content_supplied=bool(pdb_content and pdb_content.strip()),
        smiles=resolved_smiles,
        center=center_tuple,
        execution_mode=execution_mode,
    )
    if not poses:
        raise RuntimeError(f"AutoDock-Vina returned no poses for redocking validation on {pdb_code}.")

    pose = poses[0]
    docked_lig_pdb, docked_coords, docked_elems = _extract_docked_ligand_data(pose.pdb_block)
    rmsd_a = _compute_real_space_rmsd(
        crystal_ligand_pdb=crystal["pdb_block"],
        crystal_coords=crystal["coords"],
        crystal_elems=crystal["elements"],
        docked_ligand_pdb=docked_lig_pdb,
        docked_coords=docked_coords,
        docked_elems=docked_elems,
        reference_smiles=resolved_smiles,
    )

    if rmsd_a < 2.0:
        status = "pass"
    elif rmsd_a <= 3.0:
        status = "warning"
    else:
        status = "fail"

    return {
        "pdb_id": pdb_code,
        "ligand_resname": crystal["resname"],
        "reference_smiles": resolved_smiles,
        "crystal_center": crystal["center"],
        "rmsd_a": rmsd_a,
        "status": status,
        "docking_score_kcal": round(float(pose.binding_energy_kcal), 3),
        "crystal_ligand_pdb": crystal["pdb_block"],
        "redocked_pdb": pose.pdb_block,
    }
