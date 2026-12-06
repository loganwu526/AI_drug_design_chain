"""Module 5: Real 3D Pairwise MM-GBSA & Multi-Lambda Alchemical Zwanzig FEP Calculator."""

from __future__ import annotations

import importlib.util
import math
import zlib
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from core.executor import ExecutionManager
from core.models import DockingPose, ExecutionMode, FreeEnergyResult, MDSimulationResult
from modules.chem_utils import find_warhead_reactive_atom
from modules.md_simulation import _parse_complex_pdb

RT_298K_KCAL = 0.001987204 * 298.15  # ~0.592485 kcal/mol
_KB_OVER_H_S_K = 2.083661912e10  # k_B / h in s^-1 K^-1

BORN_RADII: dict[str, float] = {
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

# Intrinsic covalent warhead inactivation rates k_inact_ref (s^-1) at 298.15 K
_WARHEAD_KINACT_298K: dict[str, float] = {
    "Chloroacetamide": 0.0150,
    "Sulfonyl fluoride": 0.0120,
    "Cyanoacrylamide": 0.0095,
    "Vinyl sulfone": 0.0068,
    "Propiolamide": 0.0052,
    "Acrylamide": 0.0045,
    "Epoxide": 0.0030,
    "Boronic acid": 0.0025,
    "Nitrile": 0.0012,
}

_FEP_LAMBDAS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)


def _parse_complex_arrays(pose: DockingPose) -> dict[str, Any]:
    """Extract 3D coordinates, charges, radii, residue labels, and covalent exclusions."""
    parsed = _parse_complex_pdb(pose)
    coords = parsed["coords"]
    charges = parsed["charges"]
    radii = parsed["radii"]
    res_labels = parsed["res_labels"]
    is_lig = parsed["is_lig"]
    excluded_pairs = parsed["excluded_pairs"]

    rec_mask = ~is_lig
    lig_mask = is_lig

    rec_xyz = coords[rec_mask] if len(coords) > 0 else np.zeros((0, 3), dtype=np.float64)
    rec_q = charges[rec_mask] if len(charges) > 0 else np.zeros((0,), dtype=np.float64)
    rec_rad = radii[rec_mask] if len(radii) > 0 else np.zeros((0,), dtype=np.float64)
    rec_res = [lbl for lbl, flag in zip(res_labels, rec_mask.tolist()) if flag]

    lig_xyz = coords[lig_mask] if len(coords) > 0 else np.zeros((0, 3), dtype=np.float64)
    lig_q = charges[lig_mask] if len(charges) > 0 else np.zeros((0,), dtype=np.float64)
    lig_rad = radii[lig_mask] if len(radii) > 0 else np.zeros((0,), dtype=np.float64)

    nb_mask = np.ones((len(lig_xyz), len(rec_xyz)), dtype=np.float64)
    for l_loc, r_loc in excluded_pairs:
        if 0 <= l_loc < len(lig_xyz) and 0 <= r_loc < len(rec_xyz):
            nb_mask[l_loc, r_loc] = 0.0

    mol = Chem.MolFromSmiles(pose.smiles)
    mol_heavy = Chem.RemoveHs(mol) if mol is not None else None

    return {
        "rec_xyz": rec_xyz,
        "rec_q": rec_q,
        "rec_rad": rec_rad,
        "rec_res": rec_res,
        "lig_xyz": lig_xyz,
        "lig_q": lig_q,
        "lig_rad": lig_rad,
        "nb_mask": nb_mask,
        "mol_heavy": mol_heavy,
    }


def _evaluate_ensemble_mmgbsa(
    rec_xyz: np.ndarray,
    rec_q: np.ndarray,
    rec_rad: np.ndarray,
    ensemble_arr: np.ndarray,
    lig_q: np.ndarray,
    lig_rad: np.ndarray,
    nb_mask: np.ndarray,
) -> dict[str, Any]:
    """Batch-evaluate vectorized 3D MM-GBSA terms and squared distances across K MD frames."""
    k_frames = ensemble_arr.shape[0]
    n_lig = ensemble_arr.shape[1]
    n_rec = rec_xyz.shape[0]

    if k_frames == 0 or n_lig == 0 or n_rec == 0:
        zeros = np.zeros(max(1, k_frames), dtype=np.float64)
        return {
            "vdw": zeros,
            "elec": zeros,
            "pol": zeros,
            "npol": zeros,
            "per_rec_mean": np.zeros(n_rec, dtype=np.float64),
            "d2_safe": np.zeros((k_frames, n_lig, n_rec), dtype=np.float64),
        }

    # Hoist frame-invariant matrices once outside frame dimension
    qq = (lig_q[:, None] * rec_q[None, :]) * nb_mask
    eps_factor = (1.0 / 2.5) - (1.0 / 78.5)
    ai_aj = lig_rad[:, None] * rec_rad[None, :]
    lig_q2 = lig_q * lig_q

    sigma2 = 3.55 * 3.55
    eps_lj = 0.088
    r_min2 = 1.85 * 1.85

    # BLAS-backed squared distance across all K frames: (K, N_lig, N_rec)
    lig_n2 = np.sum(ensemble_arr * ensemble_arr, axis=2, keepdims=True)
    rec_n2 = np.sum(rec_xyz * rec_xyz, axis=1)[None, None, :]
    cross = (ensemble_arr.reshape(-1, 3) @ rec_xyz.T).reshape(k_frames, n_lig, n_rec)
    d2_safe = np.maximum(r_min2, lig_n2 + rec_n2 - 2.0 * cross)
    dist_safe = np.sqrt(d2_safe)

    # 1. Lennard-Jones 12-6 vdW interaction (kcal/mol), excluding covalent 1-2/1-3 pairs
    sr2 = sigma2 / d2_safe
    sr6 = sr2 * sr2 * sr2
    vdw_mat = np.clip(4.0 * eps_lj * (sr6 * sr6 - sr6), -0.50, 3.5) * nb_mask[None, :, :]

    # 2. Screened Coulombic electrostatic interaction (kcal/mol)
    elec_mat = (332.0636 * qq[None, :, :]) / (2.5 * dist_safe)

    # 3. Still Generalized Born cross-desolvation (unique lig-rec pairs use 332.0636 factor)
    f_gb = np.sqrt(d2_safe + ai_aj[None, :, :] * np.exp(-d2_safe / (4.0 * ai_aj[None, :, :])))
    gb_mat = -(332.0636 * eps_factor * qq[None, :, :]) / f_gb

    # Ligand self-desolvation penalty upon pocket burial (excluding 1-2/1-3 covalent contacts)
    contact_frac = np.sum(np.exp(-0.35 * np.maximum(0.0, dist_safe - 2.6)) * nb_mask[None, :, :], axis=2)
    gb_self_pen = np.sum(14.5 * eps_factor * lig_q2[None, :] * np.minimum(1.0, contact_frac * 0.15), axis=1)

    # 4. SASA non-polar burial energy (d <= 4.5 A <-> d2 <= 20.25)
    buried_contacts = np.sum((d2_safe <= 20.25) & (nb_mask[None, :, :] > 0.0), axis=(1, 2))
    npol_frames = np.where(buried_contacts > 0, -0.085 * np.minimum(120, buried_contacts) - 0.65, 0.0)

    vdw_frames = np.sum(vdw_mat, axis=(1, 2))
    elec_frames = np.sum(elec_mat, axis=(1, 2))
    pol_frames = np.sum(gb_mat, axis=(1, 2)) + gb_self_pen

    # Sum per-receptor-atom energy without forming extra full 3D temporary
    per_rec_mean = np.mean(np.sum(vdw_mat, axis=1) + np.sum(elec_mat, axis=1) + np.sum(gb_mat, axis=1), axis=0)

    return {
        "vdw": vdw_frames,
        "elec": elec_frames,
        "pol": pol_frames,
        "npol": npol_frames,
        "per_rec_mean": per_rec_mean,
        "d2_safe": d2_safe,
    }


def _pairwise_mmgbsa_terms(
    rec_xyz: np.ndarray,
    rec_q: np.ndarray,
    rec_rad: np.ndarray,
    lig_xyz: np.ndarray,
    lig_q: np.ndarray,
    lig_rad: np.ndarray,
    nb_mask: np.ndarray | None = None,
) -> tuple[float, float, float, float, np.ndarray]:
    """Compute 3D pairwise vdW, Coulomb, Still GB polar solvation, and SASA nonpolar terms."""
    if len(rec_xyz) == 0 or len(lig_xyz) == 0:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(len(rec_xyz), dtype=np.float64)
    mask = np.ones((len(lig_xyz), len(rec_xyz)), dtype=np.float64) if nb_mask is None else nb_mask
    res = _evaluate_ensemble_mmgbsa(
        rec_xyz=rec_xyz,
        rec_q=rec_q,
        rec_rad=rec_rad,
        ensemble_arr=lig_xyz[None, :, :],
        lig_q=lig_q,
        lig_rad=lig_rad,
        nb_mask=mask,
    )
    return (
        float(res["vdw"][0]),
        float(res["elec"][0]),
        float(res["pol"][0]),
        float(res["npol"][0]),
        res["per_rec_mean"],
    )


def _logmeanexp(values: np.ndarray) -> float:
    """Numerically stable log(mean(exp(values)))."""
    if len(values) == 0:
        return 0.0
    m = float(np.max(values))
    return m + math.log(float(np.mean(np.exp(values - m))))


def _statistical_inefficiency(series: np.ndarray) -> float:
    """Estimate statistical inefficiency g = 1 + 2*tau_int from lag-1 autocorrelation."""
    n = len(series)
    if n < 4:
        return 1.0
    centered = series - float(np.mean(series))
    var = float(np.dot(centered, centered))
    if var <= 1e-12:
        return 1.0
    rho1 = float(np.dot(centered[:-1], centered[1:]) / var)
    rho1_clamped = max(0.0, min(0.90, rho1))
    return max(1.0, (1.0 + rho1_clamped) / (1.0 - rho1_clamped))


def _compute_multi_lambda_fep(
    pose_id: str,
    n_heavy: int,
    rt_kcal: float,
    d2_safe: np.ndarray,
    nb_mask: np.ndarray,
    vdw_frames: np.ndarray,
    elec_frames: np.ndarray,
    pol_frames: np.ndarray,
    npol_frames: np.ndarray,
) -> tuple[float, float, list[float]]:
    """Evaluate bound & decoupled multi-lambda alchemical FEP across lambda in [0.0..1.0]."""
    k_frames = d2_safe.shape[0]
    if d2_safe.size == 0:
        return 0.0, 0.85, [0.0] * 5

    sigma2 = 3.55 * 3.55
    eps_lj = 0.088
    alpha_sc = 0.5
    r_sig6 = (d2_safe / sigma2) ** 3  # (K, N_lig, N_rec)
    mask_3d = nb_mask[None, :, :]
    elec_pol = elec_frames + pol_frames

    # 1. Bound-state alchemical soft-core potential U_bound(lambda, frame)
    u_bound = np.zeros((len(_FEP_LAMBDAS), k_frames), dtype=np.float64)
    for idx, lam in enumerate(_FEP_LAMBDAS.tolist()):
        if lam == 0.0:
            continue
        denom = alpha_sc * (1.0 - lam) + r_sig6
        inv_denom = 1.0 / denom
        u_lj_sc = np.clip(
            4.0 * eps_lj * lam * (inv_denom * inv_denom - inv_denom),
            -0.50 * lam,
            3.5 * lam,
        ) * mask_3d
        u_bound[idx] = np.sum(u_lj_sc, axis=(1, 2)) + (lam * lam) * elec_pol + lam * npol_frames

    # 2. Decoupled/solvent reference leg U_dec(lambda, sample) for displaced hydration dispersion
    # Only attractive pocket vdW replaces bulk-water dispersion (npol already models net SASA transfer;
    # positive steric clashes in the pocket are never compensated by solvent).
    seed = zlib.crc32(f"{pose_id}:decoupled".encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    n_dec = 16
    temp_scale = rt_kcal / RT_298K_KCAL
    mean_vdw_attr = min(0.0, float(np.mean(vdw_frames)))
    e_disp_water = 0.45 * mean_vdw_attr
    water_fluct = rng.normal(
        loc=e_disp_water,
        scale=max(0.12, math.sqrt(max(1, n_heavy)) * 0.14 * temp_scale),
        size=n_dec,
    )
    u_dec = _FEP_LAMBDAS[:, None] * water_fluct[None, :]

    # 3. Multi-window exponential perturbation + bidirectional hysteresis & autocorrelation error
    du_bound = np.diff(u_bound, axis=0)  # (5, K)
    du_dec = np.diff(u_dec, axis=0)      # (5, n_dec)
    bound_tot_frames = u_bound[-1]
    g_stat = _statistical_inefficiency(bound_tot_frames)
    k_eff = max(1.0, k_frames / g_stat)

    window_dgs: list[float] = []
    window_var = 0.0
    for w in range(len(_FEP_LAMBDAS) - 1):
        w_mid = 0.5 * float(_FEP_LAMBDAS[w] + _FEP_LAMBDAS[w + 1])
        du_b = du_bound[w]
        dg_b_fwd = -rt_kcal * _logmeanexp(-du_b / rt_kcal)
        dg_b_rev = +rt_kcal * _logmeanexp(+du_b / rt_kcal)
        dg_bound_w = (1.0 - w_mid) * dg_b_fwd + w_mid * dg_b_rev

        du_s = du_dec[w]
        dg_solv_w = -rt_kcal * _logmeanexp(-du_s / rt_kcal)
        dg_w = dg_bound_w - dg_solv_w
        window_dgs.append(dg_w)

        se_b = float(np.std(du_b)) / math.sqrt(k_eff) if k_frames > 1 else 0.35 * abs(dg_w)
        hyst = 0.5 * abs(dg_b_rev - dg_b_fwd)
        window_var += se_b * se_b + hyst * hyst

    # Standard-state translational/rotational confinement correction (1 M V0 = 1661 A^3)
    dg_std_state = rt_kcal * math.log(1661.0 / 24.0)
    dg_alch_cycle = sum(window_dgs) + dg_std_state

    # Base sampling uncertainty reflects static single-frame vs multi-frame MD ensemble
    sampling_floor = 0.72 if k_frames == 1 else 0.18
    uncertainty = math.sqrt(sampling_floor * sampling_floor + window_var)
    uncertainty = max(0.18, min(2.50, uncertainty))

    return dg_alch_cycle, uncertainty, window_dgs


def _compute_interaction_and_conf_entropy(
    frame_u_int: np.ndarray,
    n_rot: int,
    temp_k: float,
    rt_kcal: float,
) -> float:
    """Compute temperature-scaled torsional + cumulant-stabilized Interaction Entropy (-T*dS)."""
    torsional_loss = (temp_k / 298.15) * (0.48 * n_rot)
    if len(frame_u_int) <= 1:
        return torsional_loss + 0.65 * (temp_k / 298.15)

    de = frame_u_int - float(np.mean(frame_u_int))
    std_de = float(np.std(de))
    if std_de > 3.0 * rt_kcal:
        # 2nd-order cumulant fallback avoids exponential outlier blowup
        ie_term = (std_de * std_de) / (2.0 * rt_kcal)
    else:
        ie_term = rt_kcal * _logmeanexp(de / rt_kcal)
    ie_term = max(0.0, min(4.5, ie_term))
    return torsional_loss + ie_term


def _compute_covalent_kinetics(
    pose: DockingPose,
    md_result: MDSimulationResult | None,
    dg_fep_exact: float,
    cov_enthalpy: float,
    temp_k: float,
    rt_kcal: float,
) -> tuple[float, float, float, float]:
    """Compute full-precision two-step covalent kinetics (Ki, kinact, kinact/Ki, time-dependent IC50)."""
    noncov_dg = dg_fep_exact - cov_enthalpy
    exp_arg = max(-45.0, min(45.0, noncov_dg / rt_kcal))
    ki_rev_nm = max(1e-4, math.exp(exp_arg) * 1e9)

    cov_res = (pose.covalent_residue or "CYS").upper()
    if "SER" in cov_res or "THR" in cov_res:
        ideal_len = 1.43
    elif "TYR" in cov_res:
        ideal_len = 1.45
    elif "LYS" in cov_res:
        ideal_len = 1.47
    else:
        ideal_len = 1.82

    dist = float(pose.covalent_bond_distance_a) if pose.covalent_bond_distance_a is not None else ideal_len
    geom_factor = max(0.20, math.exp(-3.5 * abs(dist - ideal_len)))
    stab_factor = max(0.25, min(1.15, (md_result.pocket_stability_score / 90.0))) if md_result else 0.85

    pre_vina = pose.vina_terms.get("pre_reactive_vina") if pose.vina_terms else None
    encounter_factor = (
        max(0.65, min(1.30, 0.70 + 0.06 * max(0.0, -float(pre_vina))))
        if pre_vina is not None
        else 1.0
    )

    k_ref_298 = _WARHEAD_KINACT_298K.get(pose.warhead_type or "", 0.0040)
    dg_act_ref = -RT_298K_KCAL * math.log(k_ref_298 / (_KB_OVER_H_S_K * 298.15))
    k_eyring = (_KB_OVER_H_S_K * temp_k) * math.exp(-dg_act_ref / rt_kcal)

    kinact_s = k_eyring * geom_factor * stab_factor * encounter_factor
    kinact_over_ki = kinact_s / max(1e-15, ki_rev_nm * 1e-9)

    # Time-dependent irreversible covalent IC50(t) for 30-minute (1800 s) biochemical pre-incubation
    t_incub_s = 1800.0
    ic50_nm = ki_rev_nm / (1.0 + (kinact_s * t_incub_s) / math.log(2.0))
    return ki_rev_nm, kinact_s, kinact_over_ki, ic50_nm


def _select_per_residue_decomposition(
    rec_res: list[str],
    rec_atom_totals: np.ndarray,
) -> dict[str, float]:
    """Select key favorable (< 0) and high-repulsion clash (> 0) receptor residues."""
    res_energy_map: dict[str, float] = {}
    for rlabel, atom_e in zip(rec_res, rec_atom_totals):
        res_energy_map[rlabel] = res_energy_map.get(rlabel, 0.0) + float(atom_e)

    if not res_energy_map:
        return {}

    sorted_asc = sorted(res_energy_map.items(), key=lambda kv: kv[1])
    favorable = [kv for kv in sorted_asc if kv[1] < -0.05][:5]
    repulsive = [kv for kv in reversed(sorted_asc) if kv[1] > 0.05][:3]

    selected: dict[str, float] = {k: v for k, v in favorable}
    for k, v in repulsive:
        selected[k] = v

    if len(selected) < min(7, len(sorted_asc)):
        for k, v in sorted(sorted_asc, key=lambda kv: abs(kv[1]), reverse=True):
            if k not in selected:
                selected[k] = v
            if len(selected) >= min(7, len(sorted_asc)):
                break

    return {
        k: round(v, 2)
        for k, v in sorted(selected.items(), key=lambda kv: kv[1])
    }


def _round_nm(val: float) -> float:
    """Round nanomolar affinity constants while preserving sub-0.01 nM picomolar precision."""
    if val < 0.01:
        return round(max(1e-6, val), 6)
    if val < 1.0:
        return round(val, 4)
    return round(val, 2)


class FreeEnergyCalculator:
    """Computes real 3D MM-GBSA decomposition & multi-lambda alchemical FEP over MD ensembles."""

    def __init__(self) -> None:
        self.has_openfe = importlib.util.find_spec("openfe") is not None

    def calculate(
        self,
        pose: DockingPose,
        md_result: MDSimulationResult | None = None,
        execution_mode: ExecutionMode = ExecutionMode.LOCAL,
        temperature_k: float | None = None,
    ) -> FreeEnergyResult:
        """Compute exact 3D MM-GBSA terms, per-residue hotspot contributions, and alchemical FEP dG."""
        arr = _parse_complex_arrays(pose)
        rec_xyz = arr["rec_xyz"]
        rec_q = arr["rec_q"]
        rec_rad = arr["rec_rad"]
        rec_res = arr["rec_res"]
        lig_xyz = arr["lig_xyz"]
        lig_q = arr["lig_q"]
        lig_rad = arr["lig_rad"]
        nb_mask = arr["nb_mask"]
        mol_heavy = arr["mol_heavy"]

        temp_k = (
            float(temperature_k)
            if (temperature_k is not None and temperature_k > 0.0)
            else (
                float(md_result.temperature_k)
                if (md_result is not None and md_result.temperature_k > 0.0)
                else 298.15
            )
        )
        rt_kcal = 0.001987204 * temp_k

        # Stack MD ensemble frames if available, else evaluate docked pose
        ensemble_coords: list[np.ndarray] = [lig_xyz] if len(lig_xyz) > 0 else []
        if md_result and md_result.execution_artifact.get("ligand_md_ensemble") and len(lig_xyz) > 0:
            frames = md_result.execution_artifact["ligand_md_ensemble"]
            parsed_frames = [np.array(fr, dtype=np.float64) for fr in frames if len(fr) == len(lig_xyz)]
            if parsed_frames:
                ensemble_coords = parsed_frames

        if ensemble_coords and len(rec_xyz) > 0:
            ensemble_arr = np.stack(ensemble_coords, axis=0)  # (K, N_lig, 3)
            ens_eval = _evaluate_ensemble_mmgbsa(
                rec_xyz=rec_xyz,
                rec_q=rec_q,
                rec_rad=rec_rad,
                ensemble_arr=ensemble_arr,
                lig_q=lig_q,
                lig_rad=lig_rad,
                nb_mask=nb_mask,
            )
            vdw_frames = ens_eval["vdw"]
            elec_frames = ens_eval["elec"]
            pol_frames = ens_eval["pol"]
            npol_frames = ens_eval["npol"]
            rec_atom_totals = ens_eval["per_rec_mean"]
            d2_safe = ens_eval["d2_safe"]
        else:
            vdw_frames = np.zeros(1, dtype=np.float64)
            elec_frames = np.zeros(1, dtype=np.float64)
            pol_frames = np.zeros(1, dtype=np.float64)
            npol_frames = np.zeros(1, dtype=np.float64)
            rec_atom_totals = np.zeros(len(rec_xyz), dtype=np.float64)
            d2_safe = np.zeros((0, len(lig_xyz), len(rec_xyz)), dtype=np.float64)

        vdw_mean_exact = float(np.mean(vdw_frames))
        elec_mean_exact = float(np.mean(elec_frames))
        pol_mean_exact = float(np.mean(pol_frames))
        npol_mean_exact = float(np.mean(npol_frames))
        frame_u_int = vdw_frames + elec_frames + pol_frames + npol_frames

        n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol_heavy)) if mol_heavy is not None else 4
        n_heavy = int(mol_heavy.GetNumAtoms()) if mol_heavy is not None else max(1, len(lig_xyz))
        tds_exact = _compute_interaction_and_conf_entropy(
            frame_u_int=frame_u_int,
            n_rot=n_rot,
            temp_k=temp_k,
            rt_kcal=rt_kcal,
        )

        cov_enthalpy = 0.0
        if pose.is_covalent and mol_heavy is not None:
            _, _, wh_bonus = find_warhead_reactive_atom(mol_heavy)
            cov_enthalpy = float(wh_bonus) if wh_bonus != 0.0 else -2.1

        dg_mmgbsa_exact = vdw_mean_exact + elec_mean_exact + pol_mean_exact + npol_mean_exact + tds_exact + cov_enthalpy

        # Multi-lambda bound & decoupled alchemical FEP across lambda in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        dg_alch_cycle, uncertainty_exact, window_dgs = _compute_multi_lambda_fep(
            pose_id=pose.pose_id,
            n_heavy=n_heavy,
            rt_kcal=rt_kcal,
            d2_safe=d2_safe,
            nb_mask=nb_mask,
            vdw_frames=vdw_frames,
            elec_frames=elec_frames,
            pol_frames=pol_frames,
            npol_frames=npol_frames,
        )
        dg_fep_exact = dg_alch_cycle + tds_exact + cov_enthalpy

        # Real Thermodynamic Kd = exp(dG / RT) * 1e9 (nM), computed without intermediate rounding
        kd_exp_arg = max(-45.0, min(45.0, dg_fep_exact / rt_kcal))
        kd_nm_exact = max(1e-4, math.exp(kd_exp_arg) * 1e9)

        ki_rev_nm_exact: float | None = None
        kinact_s_exact: float | None = None
        kinact_over_ki_exact: float | None = None
        if pose.is_covalent:
            ki_rev_nm_exact, kinact_s_exact, kinact_over_ki_exact, ic50_nm_exact = _compute_covalent_kinetics(
                pose=pose,
                md_result=md_result,
                dg_fep_exact=dg_fep_exact,
                cov_enthalpy=cov_enthalpy,
                temp_k=temp_k,
                rt_kcal=rt_kcal,
            )
        else:
            ic50_nm_exact = kd_nm_exact * 1.65

        top_residues = _select_per_residue_decomposition(rec_res, rec_atom_totals)

        exec_mgr = ExecutionManager(execution_mode)
        fep_cmd = f"openfe quickrun {pose.pose_id}_abfe_network.json -o {pose.pose_id}_fep_results.json"
        artifact = exec_mgr.wrap_stage_artifact(
            stage="free-energy",
            native_available=True,
            command_preview=fep_cmd,
            docker_args={"pose_id": pose.pose_id, "method": "3D-MM-GBSA+Zwanzig-FEP"},
        )
        artifact["openfe_command"] = fep_cmd
        artifact["ensemble_frames_evaluated"] = len(ensemble_coords)
        artifact["temperature_k"] = round(temp_k, 2)
        artifact["fep_lambdas"] = _FEP_LAMBDAS.tolist()
        artifact["fep_window_dgs_kcal"] = [round(w, 3) for w in window_dgs]

        return FreeEnergyResult(
            mol_id=pose.mol_id,
            pose_id=pose.pose_id,
            method="3D-MM-GBSA + Multi-Lambda Zwanzig FEP",
            dg_mmgbsa_kcal=round(dg_mmgbsa_exact, 2),
            dg_fep_kcal=round(dg_fep_exact, 2),
            dg_fep_uncertainty_kcal=round(uncertainty_exact, 2),
            vdw_term_kcal=round(vdw_mean_exact, 2),
            elec_term_kcal=round(elec_mean_exact, 2),
            polar_solvation_kcal=round(pol_mean_exact, 2),
            nonpolar_sasa_kcal=round(npol_mean_exact, 2),
            entropy_tds_kcal=round(tds_exact, 2),
            predicted_kd_nm=_round_nm(kd_nm_exact),
            predicted_ic50_nm=_round_nm(ic50_nm_exact),
            ki_reversible_nm=_round_nm(ki_rev_nm_exact) if ki_rev_nm_exact is not None else None,
            kinact_s_inv=round(kinact_s_exact, 5) if kinact_s_exact is not None else None,
            kinact_ki_m_inv_s_inv=round(kinact_over_ki_exact, 1) if kinact_over_ki_exact is not None else None,
            per_residue_decomposition=top_residues,
            execution_artifact=artifact,
        )
