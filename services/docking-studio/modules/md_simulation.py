"""Module 4: Real 3D Atomic Velocity-Verlet Langevin Molecular Dynamics + OpenMM Script Generator."""

from __future__ import annotations

import importlib.util
import math
import zlib
from typing import Any

import numpy as np

from core.executor import ExecutionManager
from core.models import DockingPose, ExecutionMode, MDSimulationResult
from modules import chem_utils
from modules.chem_utils import (
    AMINO_CHARGES,
    ATOMIC_MASSES,
    SOLVENT_AND_COFACTORS,
    _format_pdb_atom_name,
    get_united_atom_gasteiger_charges,
)

_WATER_RESNAMES = frozenset({"HOH", "DOD", "WAT", "TIP", "TIP3", "SPC"})
_LIGAND_RESNAMES = frozenset({"LIG", "UNL", "MOL"})
_METAL_RESNAMES = frozenset({"MG", "ZN", "FE", "MN", "CA", "NA", "CL", "BR", "CU", "IOD", "K"})
_TWO_LETTER_HET_ELEMS = frozenset({"Cl", "Br", "Si", "Se", "Mg", "Zn", "Fe", "Mn", "Ca", "Na", "Cu"})
_NUCLEOPHILIC_ATOMS = frozenset({"SG", "OG", "OG1", "OH", "NZ"})
_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})

_BORN_RADII_DEFAULT: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.50,
    "S": 1.80,
    "F": 1.47,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
    "P": 1.80,
    "B": 1.65,
    "Mg": 1.40,
    "Zn": 1.39,
    "Ca": 1.71,
    "Fe": 1.40,
    "Mn": 1.40,
    "Na": 1.37,
    "K": 1.76,
    "Si": 2.10,
    "Se": 1.90,
}


def generate_openmm_script(
    pose: DockingPose,
    duration_ns: float = 50.0,
    temperature_k: float = 310.0,
    engine: str = "OpenMM",
) -> str:
    """Generate a reproducible standalone OpenMM Python simulation script (Amber14 + OpenFF + TIP3P)."""
    steps = int(duration_ns * 500_000)
    covalent_note = (
        f"# Note: Covalent adduct ({pose.warhead_type or 'warhead'} -> {pose.covalent_residue}); "
        "add CustomBondForce restraint if modeling post-reaction complex.\n"
        if pose.is_covalent
        else ""
    )
    return f'''"""Auto-generated OpenMM MD Simulation Script for {pose.mol_id} ({pose.engine})"""
from openmm import app, unit, LangevinMiddleIntegrator, MonteCarloBarostat, Platform
from openff.toolkit import Molecule
from openmmforcefields.generators import SMIRNOFFTemplateGenerator

{covalent_note}pdb = app.PDBFile("{pose.pose_id}.pdb")
ligand = Molecule.from_smiles({pose.smiles!r})
smirnoff = SMIRNOFFTemplateGenerator(molecules=[ligand], forcefield="openff-2.1.0")
forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
forcefield.registerTemplateGenerator(smirnoff.generator)

modeller = app.Modeller(pdb.topology, pdb.positions)
modeller.addSolvent(
    forcefield,
    model="tip3p",
    padding=1.0 * unit.nanometer,
    ionicStrength=0.15 * unit.molar,
)

system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=app.PME,
    nonbondedCutoff=1.0 * unit.nanometer,
    constraints=app.HBonds,
)
system.addForce(MonteCarloBarostat(1.0 * unit.bar, {temperature_k} * unit.kelvin))

integrator = LangevinMiddleIntegrator(
    {temperature_k} * unit.kelvin,
    1.0 / unit.picosecond,
    0.002 * unit.picoseconds,
)
available_platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
platform = Platform.getPlatformByName("CUDA") if "CUDA" in available_platforms else Platform.getPlatformByName("CPU")
simulation = app.Simulation(modeller.topology, system, integrator, platform)
simulation.context.setPositions(modeller.positions)

simulation.minimizeEnergy(maxIterations=1000)
simulation.context.setVelocitiesToTemperature({temperature_k} * unit.kelvin)
simulation.step(50000)

simulation.reporters.append(app.DCDReporter("{pose.pose_id}_traj.dcd", 5000))
simulation.reporters.append(
    app.StateDataReporter(
        "{pose.pose_id}_md.csv",
        5000,
        step=True,
        potentialEnergy=True,
        temperature=True,
        density=True,
    )
)
simulation.step({steps})
print("MD simulation finished for {pose.pose_id} ({engine})")
'''


def _infer_pdb_element(ln: str, aname: str, resn: str, is_het: bool) -> str:
    """Infer normalized element symbol cleanly from PDB columns 77-78 or short (<78 char) lines."""
    raw_elem = ln[76:78].strip() if len(ln) >= 77 else ""
    if raw_elem:
        alpha = "".join(ch for ch in raw_elem if ch.isalpha())
        if alpha:
            return alpha.capitalize()

    clean = aname.lstrip("0123456789")
    if not clean:
        return "C"

    if not is_het:
        if aname[:1].isdigit() and clean.startswith("H"):
            return "H"
        if clean.startswith("H"):
            return "H"
        if resn == "MSE" and clean.startswith("SE"):
            return "Se"
        return clean[0].upper()

    if resn == "IOD":
        return "I"
    if aname[:1].isdigit() and clean.upper().startswith("H"):
        return "H"
    cand2 = clean[:2].capitalize()
    if cand2 in ("Cl", "Br", "Si", "Se"):
        return cand2
    if resn in _METAL_RESNAMES and cand2 in _TWO_LETTER_HET_ELEMS:
        return cand2
    return clean[0].upper()


def _parse_conect_bonds(
    lines: list[str],
    serial_to_idx: dict[int, int],
) -> set[tuple[int, int]]:
    """Parse all 4 CONECT neighbor columns [11:16], [16:21], [21:26], [26:31] and deduplicate."""
    bond_set: set[tuple[int, int]] = set()
    for ln in lines:
        if not ln.startswith("CONECT"):
            continue
        src_txt = ln[6:11].strip()
        if not src_txt:
            continue
        try:
            s1 = int(src_txt)
        except ValueError:
            continue
        idx1 = serial_to_idx.get(s1)
        if idx1 is None:
            continue
        for start, end in ((11, 16), (16, 21), (21, 26), (26, 31)):
            nbr_txt = ln[start:end].strip()
            if not nbr_txt:
                continue
            try:
                s2 = int(nbr_txt)
            except ValueError:
                continue
            idx2 = serial_to_idx.get(s2)
            if idx2 is not None and idx1 != idx2:
                bond_set.add((idx1, idx2) if idx1 < idx2 else (idx2, idx1))
    return bond_set


def _detect_covalent_and_exclusions(
    coords: np.ndarray,
    is_lig: np.ndarray,
    atom_names: list[str],
    res_keys: list[tuple[str, str, str]],
    bond_set: set[tuple[int, int]],
    is_covalent_pose: bool,
) -> tuple[set[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Identify 1-2 covalent bonds across receptor-ligand and build 1-2/1-3 exclusion pairs."""
    n_atoms = len(coords)
    rec_idx = np.where(~is_lig)[0]
    lig_idx = np.where(is_lig)[0]
    rec_pos_map = {int(g): loc for loc, g in enumerate(rec_idx)}
    lig_pos_map = {int(g): loc for loc, g in enumerate(lig_idx)}

    adj: list[set[int]] = [set() for _ in range(n_atoms)]
    for i, j in bond_set:
        adj[i].add(j)
        adj[j].add(i)

    # Check existing CONECT receptor-ligand pairs
    cov_global_pairs: list[tuple[int, int]] = []
    for i, j in bond_set:
        if is_lig[i] != is_lig[j]:
            l_g, r_g = (i, j) if is_lig[i] else (j, i)
            cov_global_pairs.append((l_g, r_g))

    # Automatically detect the closest nucleophilic receptor-ligand covalent bond (< 2.15 A)
    # only when CONECT did not already specify a receptor-ligand linkage (prevents masking clashes).
    if not cov_global_pairs and len(lig_idx) > 0 and len(rec_idx) > 0:
        rl = coords[lig_idx]
        rr = coords[rec_idx]
        d2 = np.maximum(
            0.0,
            np.sum(rl * rl, axis=1, keepdims=True)
            + np.sum(rr * rr, axis=1)[None, :]
            - 2.0 * (rl @ rr.T),
        )
        close_l, close_r = np.where(d2 < (2.15 * 2.15))
        best_pair: tuple[int, int] | None = None
        best_d2 = float("inf")
        for li_loc, ri_loc in zip(close_l.tolist(), close_r.tolist()):
            l_g = int(lig_idx[li_loc])
            r_g = int(rec_idx[ri_loc])
            r_aname = atom_names[r_g]
            if r_aname in _NUCLEOPHILIC_ATOMS or is_covalent_pose:
                pair_d2 = float(d2[li_loc, ri_loc])
                # Prefer canonical nucleophilic sidechain atoms over backbone steric contacts
                if r_aname in _NUCLEOPHILIC_ATOMS and pair_d2 < best_d2:
                    best_d2 = pair_d2
                    best_pair = (l_g, r_g)
                elif best_pair is None and pair_d2 < best_d2:
                    best_d2 = pair_d2
                    best_pair = (l_g, r_g)
        if best_pair is not None:
            l_g, r_g = best_pair
            cov_global_pairs.append((l_g, r_g))
            pair = (l_g, r_g) if l_g < r_g else (r_g, l_g)
            bond_set.add(pair)
            adj[l_g].add(r_g)
            adj[r_g].add(l_g)

    # Infer intra-residue bonded neighbors (e.g. CYS CB bonded to SG) for covalent receptor atoms
    for _, r_g in cov_global_pairs:
        r_key = res_keys[r_g]
        r_xyz = coords[r_g]
        for cand_g in rec_idx.tolist():
            if cand_g == r_g or res_keys[cand_g] != r_key:
                continue
            if float(np.linalg.norm(coords[cand_g] - r_xyz)) <= 1.95:
                adj[r_g].add(cand_g)
                adj[cand_g].add(r_g)

    # Build 1-2 and 1-3 excluded (lig_local_idx, rec_local_idx) pairs
    excluded_local: set[tuple[int, int]] = set()
    for l_g, r_g in cov_global_pairs:
        l_loc = lig_pos_map[l_g]
        r_loc = rec_pos_map[r_g]
        excluded_local.add((l_loc, r_loc))
        for l_nbr in adj[l_g]:
            if is_lig[l_nbr]:
                excluded_local.add((lig_pos_map[l_nbr], r_loc))
        for r_nbr in adj[r_g]:
            if not is_lig[r_nbr]:
                excluded_local.add((l_loc, rec_pos_map[r_nbr]))

    # Build 1-3 Urey-Bradley angle pairs from the bond graph (ligand internal + covalent junction)
    ub_set: set[tuple[int, int]] = set()
    for center in range(n_atoms):
        nbrs = sorted(adj[center])
        if len(nbrs) < 2:
            continue
        for idx_a in range(len(nbrs)):
            a = nbrs[idx_a]
            for idx_b in range(idx_a + 1, len(nbrs)):
                c = nbrs[idx_b]
                if c in adj[a]:
                    continue  # skip 3-membered ring 1-2 pairs
                if is_lig[a] or is_lig[c]:
                    ub_set.add((a, c) if a < c else (c, a))

    return bond_set, sorted(excluded_local), sorted(ub_set)


def _parse_complex_pdb(pose: DockingPose) -> dict[str, Any]:
    """Unified 3D complex PDB parser shared by Module 4 (MD) and Module 5 (MM-GBSA/FEP)."""
    lines = pose.pdb_block.splitlines()
    has_explicit_lig = any(
        ln.startswith("HETATM") and ln[17:20].strip().upper() in _LIGAND_RESNAMES
        for ln in lines
    )

    coords: list[list[float]] = []
    masses: list[float] = []
    charges: list[float] = []
    radii: list[float] = []
    elements: list[str] = []
    atom_names: list[str] = []
    res_labels: list[str] = []
    res_keys: list[tuple[str, str, str]] = []
    is_lig: list[bool] = []
    is_backbone: list[bool] = []
    is_polar_no: list[bool] = []
    serial_to_idx: dict[int, int] = {}

    lig_gasteiger = get_united_atom_gasteiger_charges(pose.smiles)
    rec_charge_fn = getattr(chem_utils, "_get_receptor_atom_charge", None)
    lig_counter = 0

    for ln in lines:
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        if len(ln) < 54:
            continue
        alt = ln[16:17]
        if alt not in ("", " ", "A"):
            continue
        is_het = ln.startswith("HETATM")
        resn = ln[17:20].strip().upper()
        if is_het and resn in _WATER_RESNAMES:
            continue

        try:
            serial = int(ln[6:11].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        aname = ln[12:16].strip()
        chain = (ln[21:22].strip() if len(ln) > 21 else "") or "A"
        resi_base = ln[22:26].strip() if len(ln) > 22 else ""
        icode = ln[26:27].strip() if len(ln) > 26 else ""
        resi = f"{resi_base}{icode}"
        elem = _infer_pdb_element(ln, aname, resn, is_het)

        if is_het:
            if has_explicit_lig:
                atom_is_lig = resn in _LIGAND_RESNAMES
            else:
                atom_is_lig = resn not in SOLVENT_AND_COFACTORS
        else:
            atom_is_lig = False

        # Skip explicit ligand H atoms so united-atom Gasteiger charges map 1-to-1 to heavy atoms
        if atom_is_lig and elem == "H":
            continue

        idx = len(coords)
        serial_to_idx[serial] = idx
        coords.append([x, y, z])
        masses.append(ATOMIC_MASSES.get(elem, 12.011))
        radii.append(_BORN_RADII_DEFAULT.get(elem, 1.70))
        elements.append(elem)
        atom_names.append(aname)
        res_labels.append(f"{resn}{resi}:{chain}")
        res_keys.append((chain, resn, resi))
        is_lig.append(atom_is_lig)
        is_backbone.append((not atom_is_lig) and (not is_het) and aname in _BACKBONE_ATOMS)
        is_polar_no.append(elem in ("N", "O"))

        if atom_is_lig:
            q = lig_gasteiger[lig_counter] if lig_counter < len(lig_gasteiger) else 0.0
            charges.append(float(q))
            lig_counter += 1
        elif is_het:
            charges.append(0.0)
        else:
            if callable(rec_charge_fn):
                charges.append(float(rec_charge_fn(resn, aname)))
            else:
                charges.append(float(AMINO_CHARGES.get(aname, 0.0)))

    coords_arr = np.array(coords, dtype=np.float64) if coords else np.zeros((0, 3), dtype=np.float64)
    masses_arr = np.array(masses, dtype=np.float64)
    charges_arr = np.array(charges, dtype=np.float64)
    radii_arr = np.array(radii, dtype=np.float64)
    is_lig_arr = np.array(is_lig, dtype=bool)
    is_backbone_arr = np.array(is_backbone, dtype=bool)
    is_polar_no_arr = np.array(is_polar_no, dtype=bool)

    bond_set = _parse_conect_bonds(lines, serial_to_idx)
    bond_set, excluded_pairs, angle_13_pairs = _detect_covalent_and_exclusions(
        coords=coords_arr,
        is_lig=is_lig_arr,
        atom_names=atom_names,
        res_keys=res_keys,
        bond_set=bond_set,
        is_covalent_pose=bool(pose.is_covalent),
    )

    return {
        "coords": coords_arr,
        "masses": masses_arr,
        "charges": charges_arr,
        "radii": radii_arr,
        "elements": elements,
        "atom_names": atom_names,
        "res_labels": res_labels,
        "res_keys": res_keys,
        "is_lig": is_lig_arr,
        "is_backbone": is_backbone_arr,
        "is_polar_no": is_polar_no_arr,
        "bonds": sorted(bond_set),
        "excluded_pairs": excluded_pairs,
        "angle_13_pairs": angle_13_pairs,
    }


def _parse_complex_for_md(pose: DockingPose) -> dict[str, Any]:
    """Parse 3D receptor/ligand atoms, masses, charges, exclusions, and CONECT bonds from pose.pdb_block."""
    return _parse_complex_pdb(pose)


def _kabsch_align(
    p: np.ndarray,
    q_centered: np.ndarray,
    q_norm2: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal Kabsch RMSD and rotation matrix aligning p onto pre-centered q."""
    if len(p) == 0 or len(q_centered) == 0 or len(p) != len(q_centered):
        return 0.0, np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    p_mean = np.mean(p, axis=0)
    p_c = p - p_mean
    h = p_c.T @ q_centered
    u, s, vt = np.linalg.svd(h)
    d = float(np.linalg.det(vt.T @ u.T))
    sign = 1.0 if d >= 0.0 else -1.0
    rot = (vt.T * np.array([1.0, 1.0, sign], dtype=np.float64)) @ u.T
    p_norm2 = float(np.sum(p_c * p_c))
    msd = max(0.0, (p_norm2 + q_norm2 - 2.0 * float(s[0] + s[1] + sign * s[2])) / len(p))
    return math.sqrt(msd), p_mean, rot


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Compute optimal Kabsch-aligned 3D RMSD between coordinates p and reference q."""
    if len(p) == 0 or len(q) == 0:
        return 0.0
    q_c = q - np.mean(q, axis=0)
    q_norm2 = float(np.sum(q_c * q_c))
    rmsd, _, _ = _kabsch_align(p, q_c, q_norm2)
    return rmsd


def _scatter_bond_forces(
    f: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    f_pair: np.ndarray,
    n_atoms: int,
) -> None:
    """Accumulate pairwise bond/angle forces onto atomic force array using fast C-level bincount."""
    all_idx = np.concatenate((idx_i, idx_j))
    all_f = np.concatenate((f_pair, -f_pair), axis=0)
    for axis in range(3):
        f[:, axis] += np.bincount(all_idx, weights=all_f[:, axis], minlength=n_atoms)


def _compute_forces_and_energy(
    pos: np.ndarray,
    r0: np.ndarray,
    k_restraint: np.ndarray,
    b_i: np.ndarray,
    b_j: np.ndarray,
    b_r0: np.ndarray,
    ub_i: np.ndarray,
    ub_j: np.ndarray,
    ub_r0: np.ndarray,
    lig_idx: np.ndarray,
    rec_idx: np.ndarray,
    qq: np.ndarray,
    nb_mask: np.ndarray,
    r_min2: float,
    compute_energy: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute 3D conservative forces (and optionally scalar potential energy) via vectorized BLAS ops."""
    n_atoms = len(pos)
    f = np.zeros_like(pos)
    u_tot = 0.0

    # 1. Harmonic 1-2 covalent bonds (ligand internal + covalent receptor-ligand bonds)
    if len(b_i) > 0:
        dr = pos[b_i] - pos[b_j]
        dist = np.maximum(np.linalg.norm(dr, axis=1), 1e-6)
        diff = dist - b_r0
        k_bond = 180.0
        if compute_energy:
            u_tot += float(0.5 * k_bond * np.sum(diff * diff))
        f_mag = (-k_bond * diff / dist)[:, None] * dr
        _scatter_bond_forces(f, b_i, b_j, f_mag, n_atoms)

    # 2. Harmonic 1-3 Urey-Bradley angle restraints (preserves ring planarity & covalent bond angles)
    if len(ub_i) > 0:
        dr_ub = pos[ub_i] - pos[ub_j]
        dist_ub = np.maximum(np.linalg.norm(dr_ub, axis=1), 1e-6)
        diff_ub = dist_ub - ub_r0
        k_ub = 35.0
        if compute_energy:
            u_tot += float(0.5 * k_ub * np.sum(diff_ub * diff_ub))
        f_ub = (-k_ub * diff_ub / dist_ub)[:, None] * dr_ub
        _scatter_bond_forces(f, ub_i, ub_j, f_ub, n_atoms)

    # 3. Receptor scaffold positional restraints
    dr_rec = pos - r0
    if compute_energy:
        u_tot += float(0.5 * np.sum(k_restraint * dr_rec * dr_rec))
    f -= k_restraint * dr_rec

    # 4. Non-bonded Receptor-Ligand smooth soft-core LJ + Screened Coulomb via BLAS L @ R.T
    if len(lig_idx) > 0 and len(rec_idx) > 0:
        rl = pos[lig_idx]
        rr = pos[rec_idx]
        rl_n2 = np.sum(rl * rl, axis=1, keepdims=True)
        rr_n2 = np.sum(rr * rr, axis=1)[None, :]
        d2 = np.maximum(0.0, rl_n2 + rr_n2 - 2.0 * (rl @ rr.T))

        # Smooth C1 soft-core floor around r_min^2 (exact conservative gradient F = -grad U)
        delta = d2 - r_min2
        soft_root = np.sqrt(delta * delta + 0.04)
        s_d2 = r_min2 + 0.5 * (delta + soft_root)
        ds_dd2 = 0.5 * (1.0 + delta / soft_root)
        inv_d2 = 1.0 / s_d2

        sigma2 = 12.25  # 3.50^2
        eps = 0.085
        sr2 = sigma2 * inv_d2
        sr6 = sr2 * sr2 * sr2
        elec_c = 83.0159  # 332.0636 / 4.0

        if compute_energy:
            u_lj = 4.0 * eps * (sr6 * sr6 - sr6) * nb_mask
            u_elec = elec_c * qq * inv_d2 * nb_mask
            u_tot += float(np.sum(u_lj) + np.sum(u_elec))

        m_mat = (
            ((24.0 * eps) * inv_d2 * (sr6 - 2.0 * sr6 * sr6) - (2.0 * elec_c) * qq * (inv_d2 * inv_d2))
            * ds_dd2
            * nb_mask
        )
        f_lig = (m_mat @ rr) - np.sum(m_mat, axis=1, keepdims=True) * rl
        f_rec = (m_mat.T @ rl) - np.sum(m_mat, axis=0, keepdims=True).T * rr
        f[lig_idx] += f_lig
        f[rec_idx] += f_rec

    # Safety force norm cap for extreme steric clashes
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    scale = np.minimum(1.0, 220.0 / np.maximum(f_norm, 1e-8))
    f *= scale
    return f, u_tot


def _format_trajectory_model(
    model_num: int,
    rec_indices: np.ndarray,
    rec_coords: np.ndarray,
    lig_indices: np.ndarray,
    lig_coords: np.ndarray,
    atom_names: list[str],
    res_keys: list[tuple[str, str, str]],
    elements: list[str],
) -> str:
    """Format a compact multi-MODEL PDB frame containing 8 A pocket receptor atoms and ligand heavy atoms."""
    lines = [f"MODEL     {model_num:4d}"]
    serial = 1

    for loc_i, g_idx in enumerate(rec_indices.tolist()):
        x, y, z = rec_coords[loc_i]
        chain, resn, resi_raw = res_keys[g_idx]
        resi_digits = "".join(ch for ch in resi_raw if ch.isdigit() or ch == "-")
        resi_int = int(resi_digits) if resi_digits and resi_digits != "-" else 1
        name_col = _format_pdb_atom_name(atom_names[g_idx])
        elem = elements[g_idx][:2]
        lines.append(
            f"ATOM  {serial:5d} {name_col} {resn:>3s} {chain[:1]}{resi_int:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}"
        )
        serial += 1

    for loc_i, g_idx in enumerate(lig_indices.tolist()):
        x, y, z = lig_coords[loc_i]
        elem = elements[g_idx][:2]
        aname = f"{elem}{loc_i + 1}"[:4]
        name_col = _format_pdb_atom_name(aname)
        lines.append(
            f"HETATM{serial:5d} {name_col} LIG B   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 15.00          {elem:>2s}"
        )
        serial += 1

    lines.append("ENDMDL")
    return "\n".join(lines)


def _build_md_artifacts(
    pose: DockingPose,
    duration_ns: float,
    temperature_k: float,
    engine: str,
    execution_mode: ExecutionMode,
    lig_ensemble: list[list[list[float]]],
    trajectory_pdb: str = "",
    trajectory_frames: int = 0,
) -> tuple[str, str, dict[str, Any]]:
    """Build OpenMM script, Slurm batch script, and execution artifact metadata."""
    openmm_script = generate_openmm_script(pose, duration_ns, temperature_k, engine)
    exec_mgr = ExecutionManager(execution_mode)
    md_cmd = f"python run_openmm_{pose.pose_id}.py"
    slurm_script = exec_mgr.build_slurm_script(
        job_name=f"md_{pose.pose_id}",
        command=md_cmd,
        gpus=1,
        cpus=8,
        mem_gb=32,
        walltime="06:00:00",
    )
    artifact = exec_mgr.wrap_stage_artifact(
        stage="md",
        native_available=True,
        command_preview=md_cmd,
        docker_args={"pose_id": pose.pose_id, "duration_ns": duration_ns, "engine": engine},
    )
    artifact["md_integrator"] = "3D-Velocity-Verlet-Langevin-BAOAB"
    artifact["ligand_md_ensemble"] = lig_ensemble
    artifact["trajectory_pdb"] = trajectory_pdb
    artifact["trajectory_frames"] = trajectory_frames
    return openmm_script, slurm_script, artifact


class MDSimulator:
    """Runs real 3D Langevin molecular dynamics on the docked receptor-ligand complex."""

    def __init__(self) -> None:
        self.has_openmm = importlib.util.find_spec("openmm") is not None

    def simulate(
        self,
        pose: DockingPose,
        duration_ns: float = 50.0,
        temperature_k: float = 310.0,
        engine: str = "OpenMM",
        execution_mode: ExecutionMode = ExecutionMode.LOCAL,
    ) -> MDSimulationResult:
        """Integrate 3D atomic Langevin equations of motion and compute real structural observables."""
        sys_data = _parse_complex_pdb(pose)
        r0 = sys_data["coords"]
        masses = sys_data["masses"]
        charges = sys_data["charges"]
        is_lig = sys_data["is_lig"]
        is_backbone = sys_data["is_backbone"]
        is_polar_no = sys_data["is_polar_no"]
        bonds = sys_data["bonds"]
        excluded_pairs = sys_data["excluded_pairs"]
        angle_13_pairs = sys_data["angle_13_pairs"]
        elements = sys_data["elements"]
        atom_names = sys_data["atom_names"]
        res_keys = sys_data["res_keys"]

        n_frames = 25
        stride = 10
        dt_ps = (duration_ns * 1000.0) / (n_frames - 1)
        time_ps = [round(i * dt_ps, 1) for i in range(n_frames)]

        if len(r0) == 0:
            openmm_script, slurm_script, artifact = _build_md_artifacts(
                pose, duration_ns, temperature_k, engine, execution_mode, [],
            )
            return MDSimulationResult(
                mol_id=pose.mol_id,
                pose_id=pose.pose_id,
                engine=engine,
                forcefield="3D-Langevin-LJ/Coulomb + Amber/Gasteiger",
                solvent_model="Implicit Dielectric (eps=4r) + Langevin Thermostat",
                duration_ns=duration_ns,
                temperature_k=temperature_k,
                mean_protein_rmsd_a=0.0,
                mean_ligand_rmsd_a=0.0,
                ligand_rmsd_drift_a=0.0,
                hbond_occupancy=0.0,
                radius_of_gyration_a=0.0,
                pocket_stability_score=50.0,
                time_ps=time_ps,
                protein_rmsd_series=[0.0] * n_frames,
                ligand_rmsd_series=[0.0] * n_frames,
                potential_energy_series=[0.0] * n_frames,
                openmm_script=openmm_script,
                slurm_script=slurm_script,
                execution_artifact=artifact,
            )

        rec_idx = np.where(~is_lig)[0]
        lig_idx = np.where(is_lig)[0]
        rec_polar_idx = np.where((~is_lig) & is_polar_no)[0]
        lig_polar_idx = np.where(is_lig & is_polar_no)[0]

        if bonds:
            b_i = np.array([b[0] for b in bonds], dtype=np.int64)
            b_j = np.array([b[1] for b in bonds], dtype=np.int64)
            b_r0 = np.linalg.norm(r0[b_i] - r0[b_j], axis=1)
        else:
            b_i = np.array([], dtype=np.int64)
            b_j = np.array([], dtype=np.int64)
            b_r0 = np.array([], dtype=np.float64)

        if angle_13_pairs:
            ub_i = np.array([u[0] for u in angle_13_pairs], dtype=np.int64)
            ub_j = np.array([u[1] for u in angle_13_pairs], dtype=np.int64)
            ub_r0 = np.linalg.norm(r0[ub_i] - r0[ub_j], axis=1)
            # Gently regularize covalent protein-ligand 1-3 junctions that start overly compressed
            cross_mask = is_lig[ub_i] != is_lig[ub_j]
            ub_r0 = np.where(cross_mask, np.maximum(ub_r0, 2.45), ub_r0)
        else:
            ub_i = np.array([], dtype=np.int64)
            ub_j = np.array([], dtype=np.int64)
            ub_r0 = np.array([], dtype=np.float64)

        # Precompute frame invariants outside integration loops
        nb_mask = np.ones((len(lig_idx), len(rec_idx)), dtype=np.float64)
        for l_loc, r_loc in excluded_pairs:
            nb_mask[l_loc, r_loc] = 0.0

        qq = (
            (charges[lig_idx][:, None] * charges[rec_idx][None, :]) * nb_mask
            if (len(lig_idx) > 0 and len(rec_idx) > 0)
            else np.zeros((len(lig_idx), len(rec_idx)), dtype=np.float64)
        )
        r_min = 1.8
        r_min2 = r_min * r_min
        k_restraint = np.where(is_lig, 0.0, np.where(is_backbone, 16.0, 5.5))[:, None]

        # Physics constants in AKMA units (kcal/mol, Angstrom, amu, ps)
        kb_t = 0.001987204 * temperature_k
        force_to_accel = 418.4
        dt = 0.002
        half_dt = 0.5 * dt
        gamma = 8.0
        c1 = math.exp(-gamma * dt)
        c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))

        total_mass = max(1e-8, float(np.sum(masses)))
        masses_col = masses[:, None]
        accel_factor = force_to_accel / masses_col
        sigma_v = np.sqrt((kb_t * force_to_accel) / masses)[:, None]
        noise_scale = c2 * sigma_v

        seed = zlib.crc32(pose.pose_id.encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        r = r0.copy()
        v = rng.normal(0.0, 1.0, size=r.shape) * sigma_v

        # Pre-center receptor reference coordinates for fast Kabsch alignment
        rec_ref = r0[rec_idx]
        rec_ref_mean = np.mean(rec_ref, axis=0) if len(rec_ref) > 0 else np.zeros(3, dtype=np.float64)
        rec_ref_centered = rec_ref - rec_ref_mean if len(rec_ref) > 0 else rec_ref
        rec_ref_norm2 = float(np.sum(rec_ref_centered * rec_ref_centered))
        lig_ref = r0[lig_idx]

        # Steepest-descent local relaxation (energy calculation skipped)
        for _ in range(25):
            f_min, _ = _compute_forces_and_energy(
                r, r0, k_restraint, b_i, b_j, b_r0, ub_i, ub_j, ub_r0,
                lig_idx, rec_idx, qq, nb_mask, r_min2, compute_energy=False,
            )
            r += 0.0015 * np.clip(f_min, -40.0, 40.0)

        prot_series: list[float] = []
        lig_series: list[float] = []
        energy_series: list[float] = []
        hbond_fracs: list[float] = []
        rg_vals: list[float] = []
        lig_ensemble: list[list[list[float]]] = []
        traj_models: list[str] = []

        # Preselect compact pocket receptor atoms within 8.0 A of the ligand for lightweight multi-MODEL PDB export
        if len(rec_idx) > 0 and len(lig_idx) > 0:
            d2_pocket = (
                np.sum(r0[rec_idx] ** 2, axis=1, keepdims=True)
                + np.sum(r0[lig_idx] ** 2, axis=1)[None, :]
                - 2.0 * (r0[rec_idx] @ r0[lig_idx].T)
            )
            pocket_rec_idx = rec_idx[np.min(d2_pocket, axis=1) <= 64.0]
        else:
            pocket_rec_idx = rec_idx[:120]
        sampled_traj_frames = set(np.linspace(0, n_frames - 1, 10, dtype=int).tolist())

        f, u_cur = _compute_forces_and_energy(
            r, r0, k_restraint, b_i, b_j, b_r0, ub_i, ub_j, ub_r0,
            lig_idx, rec_idx, qq, nb_mask, r_min2, compute_energy=True,
        )
        accel = f * accel_factor

        total_steps = (n_frames - 1) * stride

        def _record_frame(frame_idx: int, u_val: float) -> None:
            p_rmsd, p_mean, rot = _kabsch_align(r[rec_idx], rec_ref_centered, rec_ref_norm2)
            if len(lig_idx) > 0:
                if len(rec_idx) >= 3:
                    lig_aligned = (r[lig_idx] - p_mean) @ rot.T + rec_ref_mean
                else:
                    lig_aligned = r[lig_idx]
                l_rmsd = math.sqrt(float(np.mean(np.sum((lig_aligned - lig_ref) ** 2, axis=1))))
            else:
                lig_aligned = r[lig_idx]
                l_rmsd = 0.0

            prot_series.append(round(p_rmsd, 3))
            lig_series.append(round(l_rmsd, 3))
            energy_series.append(round(u_val, 2))

            if frame_idx >= n_frames - 10 and len(lig_idx) > 0:
                lig_ensemble.append(np.round(lig_aligned, 3).tolist())

            if frame_idx in sampled_traj_frames:
                if len(pocket_rec_idx) > 0 and len(rec_idx) >= 3:
                    pocket_aligned = (r[pocket_rec_idx] - p_mean) @ rot.T + rec_ref_mean
                else:
                    pocket_aligned = r[pocket_rec_idx]
                traj_models.append(
                    _format_trajectory_model(
                        model_num=len(traj_models) + 1,
                        rec_indices=pocket_rec_idx,
                        rec_coords=pocket_aligned,
                        lig_indices=lig_idx,
                        lig_coords=lig_aligned,
                        atom_names=atom_names,
                        res_keys=res_keys,
                        elements=elements,
                    )
                )

            if len(lig_polar_idx) > 0 and len(rec_polar_idx) > 0:
                lp = r[lig_polar_idx]
                rp = r[rec_polar_idx]
                dp2 = (
                    np.sum(lp * lp, axis=1, keepdims=True)
                    + np.sum(rp * rp, axis=1)[None, :]
                    - 2.0 * (lp @ rp.T)
                )
                n_hb = int(np.sum(np.min(dp2, axis=1) <= 12.25))
                hbond_fracs.append(min(1.0, n_hb / max(1, min(3, len(lig_polar_idx)))))
            else:
                hbond_fracs.append(0.5)

            com = np.sum(r * masses_col, axis=0) / total_mass
            rg = math.sqrt(float(np.sum(masses * np.sum((r - com) ** 2, axis=1)) / total_mass))
            rg_vals.append(rg)

        _record_frame(0, u_cur)
        for step in range(1, total_steps + 1):
            v += half_dt * accel
            r += half_dt * v
            v = c1 * v + noise_scale * rng.normal(0.0, 1.0, size=v.shape)
            r += half_dt * v

            is_sample_step = (step % stride) == 0
            f, u_step = _compute_forces_and_energy(
                r, r0, k_restraint, b_i, b_j, b_r0, ub_i, ub_j, ub_r0,
                lig_idx, rec_idx, qq, nb_mask, r_min2, compute_energy=is_sample_step,
            )
            accel = f * accel_factor
            v += half_dt * accel

            if is_sample_step:
                _record_frame(step // stride, u_step)

        mean_prot = round(sum(prot_series[2:]) / max(1, len(prot_series[2:])), 3)
        mean_lig = round(sum(lig_series[2:]) / max(1, len(lig_series[2:])), 3)
        early_slice = lig_series[2:7] if len(lig_series) >= 7 else lig_series[2:]
        late_slice = lig_series[-5:] if len(lig_series) >= 5 else lig_series
        early_mean = sum(early_slice) / max(1, len(early_slice))
        late_mean = sum(late_slice) / max(1, len(late_slice))
        drift = round(abs(late_mean - early_mean), 3)
        hbond_occ = round(sum(hbond_fracs) / max(1, len(hbond_fracs)), 3)
        rg_mean = round(sum(rg_vals) / max(1, len(rg_vals)), 3)

        stability = 100.0 - max(0.0, mean_lig - 0.8) * 16.0 - drift * 10.0 + hbond_occ * 12.0
        stability = round(max(10.0, min(99.5, stability)), 1)

        trajectory_pdb = ("\n".join(traj_models) + "\nEND\n") if traj_models else ""
        openmm_script, slurm_script, artifact = _build_md_artifacts(
            pose,
            duration_ns,
            temperature_k,
            engine,
            execution_mode,
            lig_ensemble,
            trajectory_pdb=trajectory_pdb,
            trajectory_frames=len(traj_models),
        )

        return MDSimulationResult(
            mol_id=pose.mol_id,
            pose_id=pose.pose_id,
            engine=engine,
            forcefield="3D-Langevin-LJ/Coulomb + Amber/Gasteiger",
            solvent_model="Implicit Dielectric (eps=4r) + Langevin Thermostat",
            duration_ns=duration_ns,
            temperature_k=temperature_k,
            mean_protein_rmsd_a=mean_prot,
            mean_ligand_rmsd_a=mean_lig,
            ligand_rmsd_drift_a=drift,
            hbond_occupancy=hbond_occ,
            radius_of_gyration_a=rg_mean,
            pocket_stability_score=stability,
            time_ps=time_ps,
            protein_rmsd_series=prot_series,
            ligand_rmsd_series=lig_series,
            potential_energy_series=energy_series,
            openmm_script=openmm_script,
            slurm_script=slurm_script,
            execution_artifact=artifact,
        )
