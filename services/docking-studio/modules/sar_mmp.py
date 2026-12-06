"""SAR Analytics: R-Group Decomposition, Matched Molecular Pairs (MMP), MPO Re-ranking, and VS Enrichment."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFMCS, rdMMPA, rdRGroupDecomposition
from rdkit.Chem.Scaffolds import MurckoScaffold

DEFAULT_MPO_WEIGHTS: dict[str, float] = {
    "affinity": 0.40,
    "adme": 0.25,
    "md": 0.20,
    "solubility": 0.05,
    "bbb": 0.05,
    "herg_safety": 0.05,
}
_MPO_KEYS: tuple[str, ...] = tuple(DEFAULT_MPO_WEIGHTS.keys())


def _compute_esol_logs(mol: Chem.Mol) -> float:
    """Compute Delaney (2004) ESOL LogS deterministically from an RDKit Mol."""
    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    rot = int(Lipinski.NumRotatableBonds(mol))
    heavy = max(1, int(mol.GetNumHeavyAtoms()))
    aromatic_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    aromatic_proportion = aromatic_atoms / heavy
    return round(0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74 * aromatic_proportion, 3)


def _try_rgd(core_mol: Chem.Mol, valid_mols: list[Chem.Mol]) -> tuple[list[dict[str, str]], list[int]]:
    """Run RDKit RGroupDecompose safely and return (matched_dicts, unmatched_indices)."""
    if core_mol is None or core_mol.GetNumAtoms() == 0 or not valid_mols:
        return [], list(range(len(valid_mols)))
    try:
        params = rdRGroupDecomposition.RGroupDecompositionParameters()
        params.removeHydrogensPostMatch = True
        matched, unmatched = rdRGroupDecomposition.RGroupDecompose([core_mol], valid_mols, asSmiles=True)
        return matched, list(unmatched)
    except Exception:
        return [], list(range(len(valid_mols)))


def _infer_common_core(valid_mols: list[Chem.Mol]) -> tuple[Chem.Mol | None, str]:
    """Infer the shared chemical core via Murcko scaffold frequency and RDKit FindMCS."""
    if not valid_mols:
        return None, ""

    # 1. Most frequent non-empty Murcko scaffold
    murcko_counts: Counter[str] = Counter()
    murcko_mols: dict[str, Chem.Mol] = {}
    for mol in valid_mols:
        try:
            scaff = MurckoScaffold.GetScaffoldForMol(mol)
            if scaff is not None and scaff.GetNumAtoms() >= 3:
                smi = Chem.MolToSmiles(scaff)
                murcko_counts[smi] += 1
                murcko_mols.setdefault(smi, scaff)
        except Exception:
            continue

    best_murcko_mol: Chem.Mol | None = None
    best_murcko_smi = ""
    if murcko_counts:
        best_murcko_smi, _ = murcko_counts.most_common(1)[0]
        best_murcko_mol = murcko_mols[best_murcko_smi]

    if len(valid_mols) == 1:
        if best_murcko_mol is not None:
            return best_murcko_mol, best_murcko_smi
        return valid_mols[0], Chem.MolToSmiles(valid_mols[0])

    # 2. Maximum Common Substructure across series (falling back to first two molecules)
    mcs_core: Chem.Mol | None = None
    mcs_smi = ""
    subset = valid_mols[: min(len(valid_mols), 15)]
    for sample in (subset, valid_mols[:2]):
        try:
            mcs = rdFMCS.FindMCS(
                sample,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=2,
            )
            if mcs is not None and mcs.numAtoms >= 4 and mcs.smartsString:
                cand = Chem.MolFromSmarts(mcs.smartsString)
                if cand is not None:
                    mcs_core = cand
                    mcs_smi = mcs.smartsString
                    break
        except Exception:
            continue

    # Evaluate both candidates and pick the one matching more molecules with clean R-groups
    candidates: list[tuple[Chem.Mol, str]] = []
    if mcs_core is not None:
        candidates.append((mcs_core, mcs_smi))
    if best_murcko_mol is not None:
        candidates.append((best_murcko_mol, best_murcko_smi))

    best_choice: tuple[int, int, int, Chem.Mol, str] | None = None
    for cand_mol, cand_smi in candidates:
        matched, unmatched = _try_rgd(cand_mol, valid_mols)
        n_matched = len(valid_mols) - len(unmatched)
        r_cols = {k for row in matched for k in row.keys() if k != "Core"}
        score = (n_matched, 1 if len(r_cols) >= 1 else 0, cand_mol.GetNumAtoms())
        if best_choice is None or score[:3] > best_choice[:3]:
            best_choice = (score[0], score[1], score[2], cand_mol, cand_smi)

    if best_choice is not None and best_choice[0] > 0:
        return best_choice[3], best_choice[4]
    if best_murcko_mol is not None:
        return best_murcko_mol, best_murcko_smi
    if mcs_core is not None:
        return mcs_core, mcs_smi
    return valid_mols[0], Chem.MolToSmiles(valid_mols[0])


def analyze_rgroup_decomposition(
    molecules: list[dict[str, Any]],
    core_smiles: str | None = None,
) -> dict[str, Any]:
    """Perform RDKit R-Group Decomposition across a molecular series.

    Automatically infers the shared core via ``MurckoScaffold.GetScaffoldForMol`` and
    ``rdFMCS.FindMCS`` when ``core_smiles`` is omitted, and gracefully degrades for
    single-molecule or structurally diverse inputs.
    """
    if not molecules:
        return {
            "core_smiles": "",
            "r_columns": [],
            "rows": [],
            "unmatched_count": 0,
        }

    parsed_entries: list[dict[str, Any]] = []
    valid_mols: list[Chem.Mol] = []
    invalid_count = 0

    for idx, item in enumerate(molecules, start=1):
        mol_id = str(item.get("mol_id") or item.get("id") or f"MOL-{idx:03d}")
        smi = str(item.get("smiles") or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            invalid_count += 1
            continue
        valid_idx = len(valid_mols)
        valid_mols.append(mol)
        parsed_entries.append({
            "valid_idx": valid_idx,
            "mol_id": mol_id,
            "smiles": Chem.MolToSmiles(mol),
            "dg_fep_kcal": item.get("dg_fep_kcal"),
            "adme_score": item.get("adme_score"),
            "docking_kcal": item.get("docking_kcal"),
        })

    if not valid_mols:
        return {
            "core_smiles": "",
            "r_columns": [],
            "rows": [],
            "unmatched_count": invalid_count,
        }

    if core_smiles and core_smiles.strip():
        raw_core = core_smiles.strip()
        core_mol = Chem.MolFromSmiles(raw_core)
        if core_mol is None:
            core_mol = Chem.MolFromSmarts(raw_core)
        if core_mol is None:
            raise ValueError(f"Invalid core_smiles / SMARTS: {core_smiles}")
        resolved_core_smi = Chem.MolToSmiles(core_mol) if Chem.MolFromSmiles(raw_core) else raw_core
    else:
        core_mol, resolved_core_smi = _infer_common_core(valid_mols)

    matched_list, unmatched_indices = _try_rgd(core_mol, valid_mols) if core_mol is not None else ([], list(range(len(valid_mols))))
    unmatched_set = set(unmatched_indices)

    # Align matched_list back to valid_mols indices (RGroupDecompose skips unmatched indices)
    matched_by_idx: dict[int, dict[str, str]] = {}
    m_cursor = 0
    for v_idx in range(len(valid_mols)):
        if v_idx in unmatched_set:
            continue
        if m_cursor < len(matched_list):
            matched_by_idx[v_idx] = matched_list[m_cursor]
            m_cursor += 1

    r_cols_set: set[str] = set()
    decomposed_cores: list[str] = []
    for rec in matched_by_idx.values():
        for k, v in rec.items():
            if k == "Core":
                if v:
                    decomposed_cores.append(v)
            else:
                r_cols_set.add(k)

    def _r_sort_key(col: str) -> tuple[int, str]:
        if col.startswith("R") and col[1:].isdigit():
            return (int(col[1:]), col)
        return (9999, col)

    r_columns = sorted(r_cols_set, key=_r_sort_key)
    final_core_smiles = decomposed_cores[0] if decomposed_cores else resolved_core_smi

    rows: list[dict[str, Any]] = []
    for entry in parsed_entries:
        v_idx = entry["valid_idx"]
        rec = matched_by_idx.get(v_idx)
        matched_flag = rec is not None
        r_groups = {col: rec.get(col, "[H]") for col in r_columns} if rec is not None else {}
        row: dict[str, Any] = {
            "mol_id": entry["mol_id"],
            "smiles": entry["smiles"],
            "matched": matched_flag,
            "core": rec.get("Core", final_core_smiles) if rec is not None else None,
            "r_groups": r_groups,
        }
        if entry["dg_fep_kcal"] is not None:
            row["dg_fep_kcal"] = float(entry["dg_fep_kcal"])
        if entry["adme_score"] is not None:
            row["adme_score"] = float(entry["adme_score"])
        if entry["docking_kcal"] is not None:
            row["docking_kcal"] = float(entry["docking_kcal"])
        rows.append(row)

    return {
        "core_smiles": final_core_smiles,
        "r_columns": r_columns,
        "rows": rows,
        "unmatched_count": invalid_count + len(unmatched_set),
    }


def _heavy_count_from_frag(frag_smiles: str) -> int:
    """Count non-dummy heavy atoms in a fragmented SMILES string."""
    mol = Chem.MolFromSmiles(frag_smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 0)


def _canonicalize_frag(frag_smiles: str) -> str:
    """Canonicalize a fragment SMILES if valid."""
    mol = Chem.MolFromSmiles(frag_smiles)
    return Chem.MolToSmiles(mol) if mol is not None else frag_smiles


def _optional_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def analyze_matched_molecular_pairs(
    molecules: list[dict[str, Any]],
    max_pairs: int = 30,
) -> list[dict[str, Any]]:
    """Identify Matched Molecular Pairs (MMPs) via RDKit ``rdMMPA.FragmentMol`` (1-2 cuts).

    Computes structural transformations (``R_A >> R_B``) and property deltas
    (``delta_dg_fep``, ``delta_adme_score``, ``delta_esol_logs``, ``delta_docking_kcal``).
    """
    max_pairs = max(1, int(max_pairs))
    mol_records: list[dict[str, Any]] = []
    core_index: dict[str, list[tuple[int, str, int]]] = defaultdict(list)

    for idx, item in enumerate(molecules, start=1):
        mol_id = str(item.get("mol_id") or item.get("id") or f"MOL-{idx:03d}")
        smi = str(item.get("smiles") or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() < 2:
            continue

        esol = _optional_float(item.get("esol_logs"))
        if esol is None:
            esol = _compute_esol_logs(mol)

        rec_idx = len(mol_records)
        mol_records.append({
            "mol_id": mol_id,
            "smiles": Chem.MolToSmiles(mol),
            "heavy": mol.GetNumHeavyAtoms(),
            "dg_fep_kcal": _optional_float(item.get("dg_fep_kcal")),
            "adme_score": _optional_float(item.get("adme_score")),
            "esol_logs": esol,
            "docking_kcal": _optional_float(item.get("docking_kcal")),
        })

        seen_core_rg: set[tuple[str, str]] = set()
        for cuts in (1, 2):
            try:
                frags = rdMMPA.FragmentMol(mol, maxCuts=cuts, resultsAsMols=False)
            except Exception:
                continue
            for core_raw, chains_raw in frags:
                if not core_raw:
                    # 1-cut fragmentation encodes both halves in chains_raw as 'A.B'
                    parts = chains_raw.split(".")
                    if len(parts) != 2:
                        continue
                    for c_part, r_part in ((parts[0], parts[1]), (parts[1], parts[0])):
                        c_heavy = _heavy_count_from_frag(c_part)
                        r_heavy = _heavy_count_from_frag(r_part)
                        if c_heavy < 3 or c_heavy < r_heavy:
                            continue
                        c_can = _canonicalize_frag(c_part)
                        r_can = _canonicalize_frag(r_part)
                        key = (c_can, r_can)
                        if key not in seen_core_rg:
                            seen_core_rg.add(key)
                            core_index[c_can].append((rec_idx, r_can, c_heavy))
                else:
                    c_heavy = _heavy_count_from_frag(core_raw)
                    r_heavy = _heavy_count_from_frag(chains_raw)
                    if c_heavy < 4 or c_heavy < r_heavy:
                        continue
                    c_can = _canonicalize_frag(core_raw)
                    r_can = _canonicalize_frag(chains_raw)
                    key = (c_can, r_can)
                    if key not in seen_core_rg:
                        seen_core_rg.add(key)
                        core_index[c_can].append((rec_idx, r_can, c_heavy))

    # Deduplicate pairs keeping the transformation with the largest shared core
    best_by_mol_pair: dict[tuple[int, int], tuple[int, dict[str, Any]]] = {}
    for core_smi, entries in core_index.items():
        if len(entries) < 2:
            continue
        for i in range(len(entries)):
            idx_a, rg_a, core_heavy = entries[i]
            for j in range(i + 1, len(entries)):
                idx_b, rg_b, _ = entries[j]
                if idx_a == idx_b or rg_a == rg_b:
                    continue
                if idx_a > idx_b:
                    a_idx, a_rg, b_idx, b_rg = idx_b, rg_b, idx_a, rg_a
                else:
                    a_idx, a_rg, b_idx, b_rg = idx_a, rg_a, idx_b, rg_b

                pair_key = (a_idx, b_idx)
                existing = best_by_mol_pair.get(pair_key)
                if existing is not None and existing[0] >= core_heavy:
                    continue

                ma = mol_records[a_idx]
                mb = mol_records[b_idx]
                delta_fep = (
                    round(mb["dg_fep_kcal"] - ma["dg_fep_kcal"], 4)
                    if ma["dg_fep_kcal"] is not None and mb["dg_fep_kcal"] is not None
                    else None
                )
                delta_adme = (
                    round(mb["adme_score"] - ma["adme_score"], 3)
                    if ma["adme_score"] is not None and mb["adme_score"] is not None
                    else None
                )
                delta_esol = round(mb["esol_logs"] - ma["esol_logs"], 4)
                delta_dock = (
                    round(mb["docking_kcal"] - ma["docking_kcal"], 4)
                    if ma["docking_kcal"] is not None and mb["docking_kcal"] is not None
                    else None
                )

                pair_entry = {
                    "mol_id_a": ma["mol_id"],
                    "mol_id_b": mb["mol_id"],
                    "smiles_a": ma["smiles"],
                    "smiles_b": mb["smiles"],
                    "core_smiles": core_smi,
                    "r_group_a": a_rg,
                    "r_group_b": b_rg,
                    "transformation": f"{a_rg} >> {b_rg}",
                    "core_heavy_atoms": core_heavy,
                    "delta_dg_fep": delta_fep,
                    "delta_adme_score": delta_adme,
                    "delta_esol_logs": delta_esol,
                    "delta_docking_kcal": delta_dock,
                }
                best_by_mol_pair[pair_key] = (core_heavy, pair_entry)

    pairs = [item[1] for item in best_by_mol_pair.values()]
    pairs.sort(
        key=lambda p: (
            abs(p["delta_dg_fep"]) if p["delta_dg_fep"] is not None else -1.0,
            abs(p["delta_docking_kcal"]) if p["delta_docking_kcal"] is not None else -1.0,
            abs(p["delta_adme_score"]) if p["delta_adme_score"] is not None else -1.0,
            p["core_heavy_atoms"],
        ),
        reverse=True,
    )
    return pairs[:max_pairs]


def _normalize_mpo_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Normalize MPO weights across the 6 supported criteria."""
    if not weights:
        raw = dict(DEFAULT_MPO_WEIGHTS)
    else:
        raw = {k: max(0.0, float(weights.get(k, 0.0))) for k in _MPO_KEYS}
        if sum(raw.values()) <= 0.0:
            raw = dict(DEFAULT_MPO_WEIGHTS)
    total = sum(raw.values())
    return {k: raw[k] / total for k in _MPO_KEYS}


def recompute_mpo_ranking(
    leads: list[dict[str, Any]],
    adme_results: list[dict[str, Any]] | None = None,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Recompute Multi-Parameter Optimization (MPO) score (0-100) and ranking for leads."""
    if not leads:
        return []

    norm_weights = _normalize_mpo_weights(weights)
    adme_by_id: dict[str, dict[str, Any]] = {}
    for adme in adme_results or []:
        mid = str(adme.get("mol_id") or "").strip()
        if mid:
            adme_by_id[mid] = adme

    scored: list[dict[str, Any]] = []
    for lead in leads:
        item = dict(lead)
        mid = str(item.get("mol_id") or "").strip()
        adme_extra = adme_by_id.get(mid, {})

        # 1. Affinity component (0..100)
        dg_fep = _optional_float(item.get("dg_fep_kcal"))
        if dg_fep is None:
            dg_fep = _optional_float(item.get("covdocker_kcal"))
        if dg_fep is None:
            dg_fep = _optional_float(item.get("autodock_kcal"))
        if dg_fep is None:
            dg_fep = _optional_float(item.get("docking_kcal"))
        if dg_fep is not None:
            aff_score = min(100.0, max(0.0, (-dg_fep) * 7.5))
        else:
            aff_score = 50.0

        # 2. ADME score component (0..100)
        adme_val = _optional_float(item.get("adme_score"))
        if adme_val is None:
            adme_val = _optional_float(adme_extra.get("adme_score"))
        adme_comp = min(100.0, max(0.0, adme_val if adme_val is not None else 50.0))

        # 3. MD pocket stability component (0..100)
        md_val = _optional_float(item.get("pocket_stability_score"))
        md_comp = min(100.0, max(0.0, md_val if md_val is not None else 50.0))

        # 4. Solubility component (ESOL LogS -7..0 mapped to 0..100)
        esol_val = _optional_float(item.get("esol_logs"))
        if esol_val is None:
            esol_val = _optional_float(adme_extra.get("esol_logs"))
        sol_comp = min(100.0, max(0.0, ((esol_val + 7.0) / 7.0) * 100.0)) if esol_val is not None else 50.0

        # 5. BBB penetration component (0..100)
        bbb_val = _optional_float(item.get("bbb_prob"))
        if bbb_val is None:
            bbb_val = _optional_float(adme_extra.get("bbb_prob"))
        bbb_comp = min(100.0, max(0.0, bbb_val * 100.0)) if bbb_val is not None else 50.0

        # 6. hERG safety component (1 - herg_risk) * 100
        herg_val = _optional_float(item.get("herg_risk"))
        if herg_val is None:
            herg_val = _optional_float(adme_extra.get("herg_risk"))
        herg_comp = min(100.0, max(0.0, (1.0 - herg_val) * 100.0)) if herg_val is not None else 50.0

        mpo_score = round(
            min(
                100.0,
                max(
                    0.0,
                    norm_weights["affinity"] * aff_score
                    + norm_weights["adme"] * adme_comp
                    + norm_weights["md"] * md_comp
                    + norm_weights["solubility"] * sol_comp
                    + norm_weights["bbb"] * bbb_comp
                    + norm_weights["herg_safety"] * herg_comp,
                ),
            ),
            2,
        )

        item["mpo_score"] = mpo_score
        item["mpo_weights"] = {k: round(v, 4) for k, v in norm_weights.items()}
        item["mpo_components"] = {
            "affinity": round(aff_score, 2),
            "adme": round(adme_comp, 2),
            "md": round(md_comp, 2),
            "solubility": round(sol_comp, 2),
            "bbb": round(bbb_comp, 2),
            "herg_safety": round(herg_comp, 2),
        }
        scored.append(item)

    scored.sort(
        key=lambda x: (
            float(x["mpo_score"]),
            float(_optional_float(x.get("overall_lead_score")) or 0.0),
        ),
        reverse=True,
    )
    for idx, entry in enumerate(scored, start=1):
        entry["rank"] = idx
    return scored


def compute_enrichment_metrics(
    hits: list[dict[str, Any]],
    active_ids: list[str],
) -> dict[str, Any]:
    """Compute ROC curve, ROC-AUC, and Enrichment Factors (EF 1%, 5%, 10%) for ranked hits."""
    normalized_actives = {
        str(aid).strip().lower()
        for aid in active_ids
        if str(aid).strip()
    }
    total_compounds = len(hits)
    total_actives = len(normalized_actives)

    if total_compounds == 0 or total_actives == 0:
        return {
            "roc_curve": [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}] if total_compounds > 0 else [],
            "roc_auc": 0.0,
            "ef_1pct": 0.0,
            "ef_5pct": 0.0,
            "ef_10pct": 0.0,
            "total_actives": total_actives,
            "found_actives": 0,
            "total_compounds": total_compounds,
        }

    flags: list[int] = []
    found_set: set[str] = set()
    for hit in hits:
        mid = str(hit.get("mol_id") or hit.get("id") or "").strip().lower()
        is_active = 1 if (mid and mid in normalized_actives) else 0
        if is_active:
            found_set.add(mid)
        flags.append(is_active)

    positives = sum(flags)
    negatives = total_compounds - positives

    if positives == 0:
        return {
            "roc_curve": [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 0.0}],
            "roc_auc": 0.0,
            "ef_1pct": 0.0,
            "ef_5pct": 0.0,
            "ef_10pct": 0.0,
            "total_actives": total_actives,
            "found_actives": 0,
            "total_compounds": total_compounds,
        }

    roc_curve: list[dict[str, float]] = [{"fpr": 0.0, "tpr": 0.0}]
    tp = 0
    fp = 0
    for flag in flags:
        if flag == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / positives
        fpr = (fp / negatives) if negatives > 0 else 0.0
        roc_curve.append({"fpr": round(fpr, 6), "tpr": round(tpr, 6)})

    if negatives == 0:
        roc_auc = 1.0
    else:
        area = 0.0
        for i in range(1, len(roc_curve)):
            dx = roc_curve[i]["fpr"] - roc_curve[i - 1]["fpr"]
            avg_y = 0.5 * (roc_curve[i]["tpr"] + roc_curve[i - 1]["tpr"])
            area += dx * avg_y
        roc_auc = round(min(1.0, max(0.0, area)), 4)

    baseline_rate = positives / total_compounds

    def _calc_ef(fraction: float) -> float:
        top_n = max(1, math.ceil(total_compounds * fraction))
        hits_in_top = sum(flags[:top_n])
        rate_in_top = hits_in_top / top_n
        return round(rate_in_top / baseline_rate, 4)

    return {
        "roc_curve": roc_curve,
        "roc_auc": roc_auc,
        "ef_1pct": _calc_ef(0.01),
        "ef_5pct": _calc_ef(0.05),
        "ef_10pct": _calc_ef(0.10),
        "total_actives": total_actives,
        "found_actives": len(found_set),
        "total_compounds": total_compounds,
    }
