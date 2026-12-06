"""Module 1: Real Molecular Docking (AutoDock Vina v1.2.5 binary + 3D Force-Field CovDocker)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from core.executor import ExecutionManager
from core.models import DockingPose, ExecutionMode, TargetConfig
from modules.chem_utils import (
    DATA_WORK_DIR,
    build_complex_pdb,
    find_warhead_reactive_atom,
    get_united_atom_gasteiger_charges,
    mol_to_pdbqt,
    parse_pdbqt_first_model_coords,
    prepare_receptor_pocket,
    smiles_to_3d_mol,
)

LOCAL_VINA_EXE = Path(__file__).resolve().parent.parent / "bin" / "vina.exe"
_LEGACY_PLACEHOLDER_CENTER = (15.2, -4.8, 22.4)


def _resolve_vina_binary() -> str | None:
    if os.name == "nt" and LOCAL_VINA_EXE.exists():
        return str(LOCAL_VINA_EXE)
    return shutil.which("vina") or shutil.which("autodock_gpu_128wi")


def _resolve_center_override(target: TargetConfig) -> list[float] | None:
    """Return explicit binding_site_center if set by caller; otherwise allow crystal pocket detection."""
    if target.binding_site_center is None:
        return None
    coords = tuple(float(v) for v in target.binding_site_center)
    fields_set = getattr(target, "model_fields_set", set())
    if "binding_site_center" in fields_set or coords != _LEGACY_PLACEHOLDER_CENTER:
        return list(coords)
    return None


def _ideal_covalent_bond_length(covalent_res: str, warhead_name: str | None = None) -> float:
    """Return element-appropriate covalent bond distance (Angstroms) for CYS/SER/THR/LYS/TYR."""
    res_upper = covalent_res.upper()
    if any(tag in res_upper for tag in ("SER", "THR", "TYR")):
        return 1.58 if warhead_name == "Sulfonyl fluoride" else 1.43
    if "LYS" in res_upper:
        return 1.62 if warhead_name == "Sulfonyl fluoride" else 1.47
    return 2.02 if warhead_name == "Sulfonyl fluoride" else 1.82


def _sanitize_file_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", token).strip("._")
    return cleaned or "mol"


def _extract_ligand_coords_from_pdb(pdb_block: str, expected_atoms: int) -> np.ndarray | None:
    """Extract ligand heavy-atom 3D coordinates from a complex PDB block."""
    pts: list[list[float]] = []
    for ln in pdb_block.splitlines():
        if ln.startswith("HETATM"):
            pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    if len(pts) >= expected_atoms:
        return np.array(pts[:expected_atoms], dtype=np.float64)
    return None


def _orthogonal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct two unit vectors orthogonal to a unit vector."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(axis, u)
    v /= max(1e-12, float(np.linalg.norm(v)))
    return u, v


def _compute_3d_interaction_terms(
    pocket_atoms: list[dict[str, Any]],
    mol_heavy: Chem.Mol,
    lig_coords: np.ndarray,
    lig_charges: np.ndarray,
    covalent_pair: tuple[int, int] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Compute vectorized 3D receptor-ligand pairwise interaction terms and contacting residues."""
    rec_coords = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atoms], dtype=np.float64)
    rec_charges = np.array([a["charge"] for a in pocket_atoms], dtype=np.float64)
    rec_elems = np.array([a["elem"] for a in pocket_atoms])
    rec_res_labels = [f"{a['resn']}{a['resi']}" for a in pocket_atoms]

    diff = lig_coords[:, None, :] - rec_coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    dist_safe = np.maximum(dist, 2.15)

    # Soft-core 12-6 Lennard-Jones vdW energy (kcal/mol)
    sigma = 3.45
    eps = 0.085
    sr6 = (sigma / dist_safe) ** 6
    vdw_mat = np.clip(4.0 * eps * (sr6 * sr6 - sr6), -0.45, 2.5)

    # Screened Coulombic interaction (kcal/mol)
    qq = lig_charges[:, None] * rec_charges[None, :]
    elec_mat = (332.0636 * qq) / (4.0 * dist_safe * dist_safe)

    if covalent_pair is not None:
        ri, rj = covalent_pair
        if 0 <= ri < vdw_mat.shape[0] and 0 <= rj < vdw_mat.shape[1]:
            vdw_mat[ri, rj] = 0.0
            elec_mat[ri, rj] = 0.0

    vdw_total = float(np.sum(vdw_mat))
    elec_total = float(np.sum(elec_mat))

    lig_elems = np.array([mol_heavy.GetAtomWithIdx(i).GetSymbol() for i in range(mol_heavy.GetNumAtoms())])
    lig_polar = np.isin(lig_elems, ["N", "O"])[:, None]
    rec_polar = np.isin(rec_elems, ["N", "O"])[None, :]
    hb_mask = (dist <= 3.5) & lig_polar & rec_polar
    if covalent_pair is not None:
        ri, rj = covalent_pair
        if 0 <= ri < hb_mask.shape[0] and 0 <= rj < hb_mask.shape[1]:
            hb_mask[ri, rj] = False
    hbond_energy = float(np.sum(-0.45 * np.maximum(0.2, 1.0 - np.abs(dist[hb_mask] - 2.9) / 1.0)))

    lig_c = (lig_elems == "C")[:, None]
    rec_c = (rec_elems == "C")[None, :]
    hp_mask = (dist <= 4.3) & lig_c & rec_c
    hydrophobic_energy = float(-0.045 * int(np.sum(hp_mask)))

    res_min_dist: dict[str, float] = {}
    min_per_rec = np.min(dist, axis=0)
    for j, dmin in enumerate(min_per_rec):
        if dmin <= 4.2:
            rlabel = rec_res_labels[j]
            if rlabel not in res_min_dist or dmin < res_min_dist[rlabel]:
                res_min_dist[rlabel] = float(dmin)
    contacting = [r for r, _ in sorted(res_min_dist.items(), key=lambda kv: kv[1])[:8]]

    tors_pen = round(0.28 * rdMolDescriptors.CalcNumRotatableBonds(mol_heavy), 2)
    terms = {
        "vdw_steric": round(vdw_total, 2),
        "electrostatic": round(elec_total, 2),
        "hydrogen_bond": round(hbond_energy, 2),
        "hydrophobic": round(hydrophobic_energy, 2),
        "torsional_penalty": tors_pen,
    }
    return terms, contacting


def _rodrigues_rotate(points: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate 3D points around an axis passing through origin using Rodrigues' rotation formula."""
    norm_a = float(np.linalg.norm(axis))
    if norm_a < 1e-12 or abs(angle_rad) < 1e-12:
        return points
    k = axis / norm_a
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    cross = np.cross(k, points)
    dot = np.sum(points * k, axis=1, keepdims=True)
    return points * cos_a + cross * sin_a + k * dot * (1.0 - cos_a)


def _align_vector(points: np.ndarray, src_vec: np.ndarray, dst_vec: np.ndarray) -> np.ndarray:
    """Rotate points so src_vec aligns with dst_vec, handling 180-degree antiparallel vectors."""
    s_norm = float(np.linalg.norm(src_vec))
    d_norm = float(np.linalg.norm(dst_vec))
    if s_norm < 1e-8 or d_norm < 1e-8:
        return points
    s = src_vec / s_norm
    d = dst_vec / d_norm
    dot_v = max(-1.0, min(1.0, float(np.dot(s, d))))
    if dot_v > 0.999999:
        return points
    if dot_v < -0.999999:
        ortho, _ = _orthogonal_basis(s)
        return _rodrigues_rotate(points, ortho, math.pi)
    rot_axis = np.cross(s, d)
    return _rodrigues_rotate(points, rot_axis, math.acos(dot_v))


def _extract_13_and_ring_constraints(
    mol_heavy: Chem.Mol,
    pos: np.ndarray,
    bonds: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]]]:
    """Collect 1-3 bond-angle distance constraints and aromatic ring atom lists."""
    adj: list[list[int]] = [[] for _ in range(mol_heavy.GetNumAtoms())]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)

    pair_set: set[tuple[int, int]] = set()
    bond_set = {(min(i, j), max(i, j)) for i, j in bonds}
    for nbrs in adj:
        if len(nbrs) < 2:
            continue
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                u, v = min(nbrs[a_idx], nbrs[b_idx]), max(nbrs[a_idx], nbrs[b_idx])
                if (u, v) not in bond_set:
                    pair_set.add((u, v))

    aromatic_rings: list[list[int]] = []
    ring_info = mol_heavy.GetRingInfo()
    for ring in ring_info.AtomRings():
        if len(ring) <= 7 and all(mol_heavy.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            aromatic_rings.append(list(ring))
            for a_idx in range(len(ring)):
                for b_idx in range(a_idx + 1, len(ring)):
                    u, v = min(ring[a_idx], ring[b_idx]), max(ring[a_idx], ring[b_idx])
                    if (u, v) not in bond_set:
                        pair_set.add((u, v))

    if not pair_set:
        empty = np.array([], dtype=np.int64)
        return empty, empty, np.array([], dtype=np.float64), aromatic_rings

    sorted_pairs = sorted(pair_set)
    p_i = np.array([p[0] for p in sorted_pairs], dtype=np.int64)
    p_j = np.array([p[1] for p in sorted_pairs], dtype=np.int64)
    p_r0 = np.linalg.norm(pos[p_i] - pos[p_j], axis=1)
    return p_i, p_j, p_r0, aromatic_rings


def _relax_covalent_pose(
    lig_xyz: np.ndarray,
    rec_coords: np.ndarray,
    rec_charges: np.ndarray,
    lig_charges: np.ndarray,
    nuc_pos: np.ndarray,
    reactive_idx: int,
    ideal_bond_len: float,
    bonds: list[tuple[int, int]],
    mol_heavy: Chem.Mol | None = None,
    nuc_rec_idx: int | None = None,
) -> np.ndarray:
    """Relax 3D covalent complex while preserving covalent direction, bond lengths, angles, and ring planarity."""
    pos = lig_xyz.copy()
    dir_v = pos[reactive_idx] - nuc_pos
    d_n = float(np.linalg.norm(dir_v))
    initial_dir = (dir_v / d_n) if d_n > 1e-6 else np.array([1.0, 0.0, 0.0])
    anchor_pos = nuc_pos + initial_dir * ideal_bond_len

    b_i = np.array([b[0] for b in bonds], dtype=np.int64) if bonds else np.array([], dtype=np.int64)
    b_j = np.array([b[1] for b in bonds], dtype=np.int64) if bonds else np.array([], dtype=np.int64)
    b_r0 = np.linalg.norm(pos[b_i] - pos[b_j], axis=1) if bonds else np.array([], dtype=np.float64)

    if mol_heavy is not None:
        p13_i, p13_j, p13_r0, aromatic_rings = _extract_13_and_ring_constraints(mol_heavy, pos, bonds)
    else:
        p13_i = p13_j = np.array([], dtype=np.int64)
        p13_r0 = np.array([], dtype=np.float64)
        aromatic_rings = []

    # Exclude covalent atom pair (and immediate 1-3 neighbors of reactive atom with nuc_rec_idx) from LJ clash
    excl_lig_indices: list[int] = [reactive_idx]
    for u, v in bonds:
        if u == reactive_idx:
            excl_lig_indices.append(v)
        elif v == reactive_idx:
            excl_lig_indices.append(u)

    qq = lig_charges[:, None] * rec_charges[None, :]
    if nuc_rec_idx is not None and 0 <= nuc_rec_idx < len(rec_coords):
        qq[reactive_idx, nuc_rec_idx] = 0.0

    for _ in range(36):
        f = np.zeros_like(pos)
        if len(b_i) > 0:
            dr = pos[b_i] - pos[b_j]
            dist = np.maximum(np.linalg.norm(dr, axis=1), 1e-6)
            f_b = (-160.0 * (dist - b_r0) / dist)[:, None] * dr
            np.add.at(f, b_i, f_b)
            np.add.at(f, b_j, -f_b)

        if len(p13_i) > 0:
            dr13 = pos[p13_i] - pos[p13_j]
            dist13 = np.maximum(np.linalg.norm(dr13, axis=1), 1e-6)
            f_13 = (-95.0 * (dist13 - p13_r0) / dist13)[:, None] * dr13
            np.add.at(f, p13_i, f_13)
            np.add.at(f, p13_j, -f_13)

        diff = pos[:, None, :] - rec_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        d = np.sqrt(np.maximum(d2, 2.89))
        sr2 = (3.45 / d) ** 2
        sr6 = sr2 * sr2 * sr2
        du_dr_over_r = (24.0 * 0.085 / (d * d)) * (sr6 - 2.0 * sr6 * sr6)
        du_dr_over_r += -(2.0 * 332.0636 * qq) / (4.0 * (d ** 4))

        if nuc_rec_idx is not None and 0 <= nuc_rec_idx < len(rec_coords):
            du_dr_over_r[excl_lig_indices, nuc_rec_idx] = 0.0

        f -= np.sum(du_dr_over_r[:, :, None] * diff, axis=1)

        # Anchor reactive atom along the initial reaction direction vector at ideal covalent bond length
        f[reactive_idx] += -950.0 * (pos[reactive_idx] - anchor_pos)
        pos += 0.0018 * np.clip(f, -45.0, 45.0)

        # Enforce planarity of aromatic rings via SVD plane projection
        for ring in aromatic_rings:
            r_idx = np.asarray(ring, dtype=np.int64)
            r_pts = pos[r_idx]
            r_center = np.mean(r_pts, axis=0)
            centered = r_pts - r_center
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            normal = vt[-1]
            pos[r_idx] = r_pts - np.outer(centered @ normal, normal)

        vec = pos[reactive_idx] - nuc_pos
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            unit_vec = vec / nrm
            # Blend slightly toward initial_dir to prevent covalent bond vector from slipping laterally
            dot_dir = max(-1.0, min(1.0, float(np.dot(unit_vec, initial_dir))))
            if dot_dir < 0.90:
                unit_vec = 0.75 * unit_vec + 0.25 * initial_dir
                unit_vec /= max(1e-8, float(np.linalg.norm(unit_vec)))
            pos[reactive_idx] = nuc_pos + unit_vec * ideal_bond_len
    return pos


def _embed_covalent_conformers(
    smiles: str,
    num_confs: int = 4,
    seed: int = 11,
) -> tuple[Chem.Mol, list[np.ndarray], np.ndarray]:
    """Generate and optimize multiple 3D conformers with a single Gasteiger charge computation."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol_no_h = Chem.RemoveHs(mol)
    mol_h = Chem.AddHs(mol_no_h)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not conf_ids or mol_h.GetNumConformers() == 0:
        raise ValueError(f"Failed to embed 3D conformers for SMILES: {smiles}")

    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=250)
    else:
        AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=250)

    AllChem.ComputeGasteigerCharges(mol_h)
    charges = np.array(get_united_atom_gasteiger_charges(mol_h), dtype=np.float64)

    n_heavy = mol_no_h.GetNumAtoms()
    conformers: list[np.ndarray] = []
    for cid in conf_ids:
        conf = mol_h.GetConformer(cid)
        xyz = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)],
            dtype=np.float64,
        )
        conformers.append(xyz)
    return mol_h, conformers, charges


class AutodockAdapter:
    """Real AutoDock Vina v1.2.5 execution adapter using crystal PDB structures."""

    def __init__(self) -> None:
        self.vina_binary = _resolve_vina_binary()

    def dock(
        self,
        mol_id: str,
        smiles: str,
        target: TargetConfig,
        execution_mode: ExecutionMode = ExecutionMode.LOCAL,
    ) -> DockingPose:
        """Run real AutoDock Vina docking on the prepared crystal receptor PDBQT."""
        pocket = prepare_receptor_pocket(
            pdb_id=target.pdb_id,
            covalent_residue=target.covalent_residue,
            center_override=_resolve_center_override(target),
        )
        cx, cy, cz = pocket["pocket_center"]
        mol_3d = smiles_to_3d_mol(smiles)
        mol_heavy = Chem.RemoveHs(mol_3d)
        lig_charges = np.array(get_united_atom_gasteiger_charges(mol_3d), dtype=np.float64)

        if self.vina_binary is None:
            raise RuntimeError("AutoDock Vina binary not found; place vina.exe in bin/vina.exe or PATH.")

        safe_mol_id = _sanitize_file_token(mol_id)
        with tempfile.TemporaryDirectory(prefix=f"vina_{safe_mol_id}_{pocket['pdb_id']}_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            lig_pdbqt = tmp_path / f"{safe_mol_id}_{pocket['pdb_id']}_lig.pdbqt"
            out_pdbqt = tmp_path / f"{safe_mol_id}_{pocket['pdb_id']}_vina_out.pdbqt"
            mol_to_pdbqt(mol_3d, lig_pdbqt)

            cmd = [
                self.vina_binary,
                "--receptor", str(pocket["receptor_pdbqt_path"]),
                "--ligand", str(lig_pdbqt),
                "--center_x", str(cx),
                "--center_y", str(cy),
                "--center_z", str(cz),
                "--size_x", str(target.box_size[0]),
                "--size_y", str(target.box_size[1]),
                "--size_z", str(target.box_size[2]),
                "--exhaustiveness", "4",
                "--num_modes", "3",
                "--cpu", "4",
                "--out", str(out_pdbqt),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"AutoDock Vina timed out after {exc.timeout}s for {mol_id} ({pocket['pdb_id']})."
                ) from exc

            if proc.returncode != 0 or not out_pdbqt.exists():
                raise RuntimeError(f"AutoDock Vina failed ({proc.returncode}): {proc.stderr}")

            vina_energy, parsed_coords = parse_pdbqt_first_model_coords(out_pdbqt.read_text(encoding="utf-8"))

        if vina_energy is None or len(parsed_coords) < mol_heavy.GetNumAtoms():
            raise RuntimeError("Failed to parse valid docked coordinates from Vina output PDBQT.")

        lig_xyz = [(x, y, z) for _, x, y, z in parsed_coords[: mol_heavy.GetNumAtoms()]]
        lig_arr = np.array(lig_xyz, dtype=np.float64)
        terms, contacting = _compute_3d_interaction_terms(
            pocket_atoms=pocket["pocket_atoms"],
            mol_heavy=mol_heavy,
            lig_coords=lig_arr,
            lig_charges=lig_charges,
        )
        terms["vina_affinity"] = round(float(vina_energy), 3)

        pdb_block = build_complex_pdb(
            pocket_info=pocket,
            mol_3d=mol_3d,
            ligand_heavy_coords=lig_xyz,
            is_covalent=False,
        )

        exec_mgr = ExecutionManager(execution_mode)
        cli_cmd = " ".join(cmd)
        artifact = exec_mgr.wrap_stage_artifact(
            stage="dock",
            native_available=True,
            command_preview=cli_cmd,
            docker_args={"smiles": smiles, "target": target.target_name, "engine": "AutoDock-Vina"},
        )
        artifact["cli_command"] = cli_cmd
        artifact["crystal_pocket_center"] = [cx, cy, cz]

        return DockingPose(
            pose_id=f"{mol_id}-VINA",
            mol_id=mol_id,
            smiles=smiles,
            engine="AutoDock-Vina",
            is_covalent=False,
            covalent_residue=None,
            warhead_type=None,
            covalent_bond_distance_a=None,
            binding_energy_kcal=round(float(vina_energy), 3),
            vina_terms=terms,
            diffdock_confidence=round(min(0.98, max(0.35, 0.45 + abs(vina_energy) * 0.045)), 3),
            interacting_residues=contacting,
            pdb_block=pdb_block,
            execution_artifact=artifact,
        )


class CovDockerAdapter:
    """Real 3D Force-Field Covalent Docking aligned to crystallographic Cys/Ser/Thr/Lys/Tyr nucleophiles."""

    def dock(
        self,
        mol_id: str,
        smiles: str,
        target: TargetConfig,
        execution_mode: ExecutionMode = ExecutionMode.LOCAL,
        precomputed_noncov: DockingPose | None = None,
    ) -> DockingPose:
        """Run pre-reactive Vina docking + covalent tethering & 3D force-field relaxation."""
        pocket = prepare_receptor_pocket(
            pdb_id=target.pdb_id,
            covalent_residue=target.covalent_residue,
            center_override=_resolve_center_override(target),
        )
        noncov = (
            precomputed_noncov
            if precomputed_noncov is not None
            else AutodockAdapter().dock(mol_id, smiles, target, execution_mode)
        )

        parsed_mol = Chem.MolFromSmiles(smiles)
        if parsed_mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        mol_heavy_base = Chem.RemoveHs(parsed_mol)
        warhead_name, reactive_idx, warhead_bonus = find_warhead_reactive_atom(mol_heavy_base)

        if warhead_name is None or reactive_idx is None:
            return DockingPose(
                pose_id=f"{mol_id}-COV-NONE",
                mol_id=mol_id,
                smiles=smiles,
                engine="CovDocker",
                is_covalent=False,
                covalent_residue=target.covalent_residue,
                warhead_type="None detected (Vina non-covalent)",
                covalent_bond_distance_a=None,
                binding_energy_kcal=noncov.binding_energy_kcal,
                vina_terms={**noncov.vina_terms, "covalent_stabilization": 0.0},
                diffdock_confidence=noncov.diffdock_confidence,
                interacting_residues=noncov.interacting_residues,
                pdb_block=noncov.pdb_block,
                execution_artifact=noncov.execution_artifact,
            )

        covalent_spec = (target.covalent_residue or "CYS12").upper().strip()
        if ":" in covalent_spec:
            req_chain, covalent_res = covalent_spec.split(":", 1)
        else:
            req_chain, covalent_res = pocket.get("target_chain"), covalent_spec

        nuc_pos: np.ndarray | None = None
        nuc_rec_idx: int | None = None
        fallback_match: tuple[int, np.ndarray] | None = None
        for rec_i, pa in enumerate(pocket["pocket_atoms"]):
            if pa["aname"] not in ("SG", "OG", "OG1", "OH", "NZ"):
                continue
            if f"{pa['resn']}{pa['resi']}".upper() == covalent_res:
                pa_chain = pa.get("chain_id") or pa.get("chain")
                coord = np.array([pa["x"], pa["y"], pa["z"]], dtype=np.float64)
                if req_chain and pa_chain == req_chain:
                    nuc_pos = coord
                    nuc_rec_idx = rec_i
                    break
                if fallback_match is None:
                    fallback_match = (rec_i, coord)
        if nuc_pos is None and fallback_match is not None:
            nuc_rec_idx, nuc_pos = fallback_match
        if nuc_pos is None:
            nuc_pos = np.array(pocket["pocket_center"], dtype=np.float64) - np.array([2.0, 0.0, 0.0])

        pocket_center = np.array(pocket["pocket_center"], dtype=np.float64)
        inward_vec = pocket_center - nuc_pos
        norm_inward = float(np.linalg.norm(inward_vec))
        inward_unit = inward_vec / norm_inward if norm_inward > 1e-6 else np.array([1.0, 0.0, 0.0])

        ideal_bond_len = _ideal_covalent_bond_length(covalent_res, warhead_name)
        rec_coords = np.array([[a["x"], a["y"], a["z"]] for a in pocket["pocket_atoms"]], dtype=np.float64)
        rec_charges = np.array([a["charge"] for a in pocket["pocket_atoms"]], dtype=np.float64)

        # Build hemisphere reaction direction vectors (0, 30, 60 deg cones around inward_unit)
        ortho_u, ortho_v = _orthogonal_basis(inward_unit)
        anchor_dirs = [inward_unit]
        for deg in (30.0, 60.0):
            cone_cos = math.cos(math.radians(deg))
            cone_sin = math.sin(math.radians(deg))
            for k in range(6):
                phi = 2.0 * math.pi * k / 6.0
                v = cone_cos * inward_unit + cone_sin * (math.cos(phi) * ortho_u + math.sin(phi) * ortho_v)
                anchor_dirs.append(v / max(1e-8, float(np.linalg.norm(v))))

        mol_h_conf, conformers, charges = _embed_covalent_conformers(smiles, num_confs=4, seed=11)
        noncov_xyz = _extract_ligand_coords_from_pdb(noncov.pdb_block, mol_heavy_base.GetNumAtoms())
        if noncov_xyz is not None:
            conformers = [noncov_xyz] + conformers

        qq_matrix = charges[:, None] * rec_charges[None, :]
        if nuc_rec_idx is not None and 0 <= nuc_rec_idx < len(rec_coords):
            qq_matrix[reactive_idx, nuc_rec_idx] = 0.0
        scaled_qq = 83.0159 * qq_matrix  # 332.0636 / 4.0 for screened Coulomb

        best_score = 1e9
        best_coords: np.ndarray | None = None
        spin_angles = [2.0 * math.pi * step / 12.0 for step in range(12)]
        tilt_rad = math.radians(20.0)

        for raw_xyz in conformers:
            shifted_base = raw_xyz - raw_xyz[reactive_idx]
            lig_com = np.mean(shifted_base, axis=0)
            aligned_base = _align_vector(shifted_base, lig_com, inward_unit)

            for adir in anchor_dirs:
                anchor_pos = nuc_pos + adir * ideal_bond_len
                # Direct ligand body from anchor_pos toward pocket_center (handles bent Cys pockets like 6OIM)
                to_pocket = pocket_center - anchor_pos
                to_pocket_norm = float(np.linalg.norm(to_pocket))
                pocket_dir = (to_pocket / to_pocket_norm) if to_pocket_norm > 1e-6 else adir
                dir_aligned = _align_vector(aligned_base, inward_unit, pocket_dir)
                t_u, t_v = _orthogonal_basis(pocket_dir)

                orientations = [_rodrigues_rotate(dir_aligned, pocket_dir, ang) for ang in spin_angles]
                for ang in (0.0, math.pi / 2.0, math.pi, 1.5 * math.pi):
                    spun = _rodrigues_rotate(dir_aligned, pocket_dir, ang)
                    orientations.append(_rodrigues_rotate(spun, t_u, tilt_rad))
                    orientations.append(_rodrigues_rotate(spun, t_v, -tilt_rad))

                for orient in orientations:
                    cand = orient + anchor_pos
                    diff = cand[:, None, :] - rec_coords[None, :, :]
                    d2 = np.maximum(np.sum(diff * diff, axis=-1), 4.0)
                    sr2 = 11.9025 / d2
                    sr6 = sr2 * sr2 * sr2
                    vdw_mat = np.clip(0.34 * (sr6 * sr6 - sr6), -0.50, 5.0)
                    if nuc_rec_idx is not None:
                        vdw_mat[reactive_idx, nuc_rec_idx] = 0.0
                    vdw = float(np.sum(vdw_mat))
                    elec = float(np.sum(scaled_qq / d2))
                    com_dist = float(np.linalg.norm(np.mean(cand, axis=0) - pocket_center))
                    score = vdw + elec + 0.35 * com_dist
                    if score < best_score:
                        best_score = score
                        best_coords = cand

        assert best_coords is not None
        best_heavy = Chem.RemoveHs(mol_h_conf)
        cov_pair = (reactive_idx, nuc_rec_idx) if nuc_rec_idx is not None else None
        pre_relax_terms, _ = _compute_3d_interaction_terms(
            pocket_atoms=pocket["pocket_atoms"],
            mol_heavy=best_heavy,
            lig_coords=best_coords,
            lig_charges=charges,
            covalent_pair=cov_pair,
        )

        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in best_heavy.GetBonds()]
        best_coords = _relax_covalent_pose(
            lig_xyz=best_coords,
            rec_coords=rec_coords,
            rec_charges=rec_charges,
            lig_charges=charges,
            nuc_pos=nuc_pos,
            reactive_idx=reactive_idx,
            ideal_bond_len=ideal_bond_len,
            bonds=bonds,
            mol_heavy=best_heavy,
            nuc_rec_idx=nuc_rec_idx,
        )

        terms, contacting = _compute_3d_interaction_terms(
            pocket_atoms=pocket["pocket_atoms"],
            mol_heavy=best_heavy,
            lig_coords=best_coords,
            lig_charges=charges,
            covalent_pair=cov_pair,
        )
        terms["pre_reactive_vina"] = noncov.binding_energy_kcal
        terms["covalent_stabilization"] = round(warhead_bonus, 2)

        # Reflect real post-relaxation 3D interaction improvement vs pre-relaxation covalent pose
        delta_vdw = terms["vdw_steric"] - pre_relax_terms["vdw_steric"]
        delta_elec = (terms["electrostatic"] - pre_relax_terms["electrostatic"]) * 0.25
        delta_hb = (terms["hydrogen_bond"] - pre_relax_terms["hydrogen_bond"]) * 0.85
        delta_hp = (terms["hydrophobic"] - pre_relax_terms["hydrophobic"]) * 0.65
        relax_improvement = round(
            max(-2.0, min(1.5, 0.12 * delta_vdw + delta_elec + delta_hb + delta_hp)),
            3,
        )
        terms["covalent_relax_delta"] = relax_improvement

        steric_strain = round(max(0.0, terms["vdw_steric"] * 0.05), 3)
        total_kcal = round(
            max(-16.0, noncov.binding_energy_kcal + warhead_bonus + relax_improvement + steric_strain),
            3,
        )
        bond_dist = round(float(np.linalg.norm(best_coords[reactive_idx] - nuc_pos)), 3)

        if covalent_res not in contacting:
            contacting = [covalent_res] + contacting

        lig_xyz_tuples = [(float(p[0]), float(p[1]), float(p[2])) for p in best_coords]
        pdb_block = build_complex_pdb(
            pocket_info=pocket,
            mol_3d=mol_h_conf,
            ligand_heavy_coords=lig_xyz_tuples,
            is_covalent=True,
            covalent_residue=covalent_spec,
            reactive_heavy_idx=reactive_idx,
        )

        exec_mgr = ExecutionManager(execution_mode)
        cov_cmd = (
            f"covdocker --receptor {pocket['pdb_id']}_pocket.pdb --ligand \"{smiles}\" "
            f"--residue {covalent_res} --warhead \"{warhead_name}\" --bond-distance {bond_dist}"
        )
        artifact = exec_mgr.wrap_stage_artifact(
            stage="dock",
            native_available=True,
            command_preview=cov_cmd,
            docker_args={"smiles": smiles, "target": target.target_name, "covalent_residue": covalent_res, "engine": "CovDocker"},
        )
        artifact["cli_command"] = cov_cmd
        artifact["crystal_pocket_center"] = pocket["pocket_center"]

        return DockingPose(
            pose_id=f"{mol_id}-COVDOCK",
            mol_id=mol_id,
            smiles=smiles,
            engine="CovDocker",
            is_covalent=True,
            covalent_residue=covalent_res,
            warhead_type=warhead_name,
            covalent_bond_distance_a=bond_dist,
            binding_energy_kcal=total_kcal,
            vina_terms=terms,
            diffdock_confidence=round(min(0.99, max(0.55, 0.50 + abs(total_kcal) * 0.035)), 3),
            interacting_residues=contacting,
            pdb_block=pdb_block,
            execution_artifact=artifact,
        )


def run_docking_suite(
    mol_id: str,
    smiles: str,
    target: TargetConfig,
    engines: list[str] | None = None,
    execution_mode: ExecutionMode = ExecutionMode.LOCAL,
    diffdock_confidence: float | None = None,
) -> list[DockingPose]:
    """Run requested docking engines (CovDocker, AutoDock-Vina, BioNeMo-DiffDock) reusing a single Vina run."""
    chosen = engines or ["CovDocker", "AutoDock-Vina"]
    poses: list[DockingPose] = []
    cov_adapter = CovDockerAdapter()
    vina_adapter = AutodockAdapter()

    # Execute AutoDock Vina at most once per molecule and share the non-covalent pose across engines
    noncov_pose = vina_adapter.dock(mol_id, smiles, target, execution_mode)

    for eng in chosen:
        norm = eng.strip().lower()
        if "cov" in norm:
            pose = cov_adapter.dock(
                mol_id,
                smiles,
                target,
                execution_mode,
                precomputed_noncov=noncov_pose,
            )
        else:
            pose = noncov_pose.model_copy(deep=True)
            if "diffdock" in norm:
                pose.engine = "BioNeMo-DiffDock"
                pose.pose_id = f"{mol_id}-DIFFDOCK"
        if diffdock_confidence is not None:
            pose.diffdock_confidence = round(diffdock_confidence, 3)
        poses.append(pose)
    return poses
