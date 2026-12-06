"""3D Pharmacophore extraction, screening, and 2D ligand-receptor interaction diagram engine."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, rdDepictor
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D

from modules.chem_utils import DATA_TARGETS_DIR, SOLVENT_AND_COFACTORS, _parse_resi_parts, smiles_to_3d_mol
from modules.pocket_detection import detect_binding_pockets

PHARMACOPHORE_FAMILIES: tuple[str, ...] = (
    "Donor",
    "Acceptor",
    "Aromatic",
    "Hydrophobe",
    "PosIonizable",
    "NegIonizable",
)

_FDEF_PATH = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
_FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(_FDEF_PATH)

_INTERACTION_PRIORITY: dict[str, int] = {
    "covalent": 0,
    "salt_bridge": 1,
    "hbond": 2,
    "halogen": 3,
    "pi_stacking": 4,
    "hydrophobic": 5,
}

_ACIDIC_RECEPTOR_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}
_BASIC_RECEPTOR_ATOMS: dict[str, set[str]] = {
    "LYS": {"NZ"},
    "ARG": {"NE", "NH1", "NH2"},
    "HIS": {"ND1", "NE2"},
    "HIP": {"ND1", "NE2"},
}
_AROMATIC_RESIDUE_RING_ATOMS: dict[str, set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HID": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIE": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIP": {"CG", "ND1", "CD2", "CE1", "NE2"},
}
_HYDROPHOBIC_RESIDUES = frozenset({
    "ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR", "CYS",
})
_COVALENT_RECEPTOR_ATOMS: dict[str, set[str]] = {
    "CYS": {"SG"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "LYS": {"NZ"},
    "HIS": {"ND1", "NE2"},
    "HID": {"ND1", "NE2"},
    "HIE": {"ND1", "NE2"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}

_DIST_BINS = np.linspace(0.0, 16.0, 9)  # 8 bins of 2.0 A width


def _extract_features_from_mol(mol_3d_heavy: Chem.Mol, conf_id: int = -1) -> list[dict[str, Any]]:
    """Run RDKit BaseFeatures factory on a 3D heavy-atom RDKit Mol (specific conformer)."""
    raw_feats = _FEATURE_FACTORY.GetFeaturesForMol(mol_3d_heavy, confId=conf_id)
    features: list[dict[str, Any]] = []
    feat_idx = 1
    for feat in raw_feats:
        family = feat.GetFamily()
        if family not in PHARMACOPHORE_FAMILIES:
            continue
        pos = feat.GetPos()
        atom_indices = [int(a) for a in feat.GetAtomIds()]
        features.append({
            "id": f"F{feat_idx}",
            "family": family,
            "type": feat.GetType(),
            "atom_indices": atom_indices,
            "x": round(float(pos.x), 3),
            "y": round(float(pos.y), 3),
            "z": round(float(pos.z), 3),
        })
        feat_idx += 1
    return features


def _embed_multiconf_heavy(
    smiles: str,
    num_confs: int = 5,
    seed: int = 42,
) -> tuple[Chem.Mol, list[int]]:
    """Generate a multi-conformer 3D heavy-atom RDKit Mol using ETKDGv3 with safe single-conformer fallback."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")

    n_confs = max(1, min(int(num_confs), 20))
    if n_confs > 1:
        try:
            mol_h = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
            if not conf_ids:
                params.useRandomCoords = True
                conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
            if conf_ids:
                try:
                    if AllChem.MMFFHasAllMoleculeParams(mol_h):
                        AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=300)
                    else:
                        AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=300)
                except Exception:
                    pass
                mol_heavy = Chem.RemoveHs(mol_h)
                heavy_conf_ids = [c.GetId() for c in mol_heavy.GetConformers()]
                if heavy_conf_ids:
                    return mol_heavy, heavy_conf_ids
        except Exception:
            pass

    # Safe fallback to canonical single-conformer 3D embedding
    mol_3d = smiles_to_3d_mol(smiles, seed=seed)
    mol_heavy = Chem.RemoveHs(mol_3d)
    heavy_conf_ids = [c.GetId() for c in mol_heavy.GetConformers()]
    if not heavy_conf_ids:
        raise ValueError(f"Failed to embed 3D conformer for SMILES: {smiles}")
    return mol_heavy, heavy_conf_ids


def _build_distance_histogram(features: list[dict[str, Any]]) -> dict[tuple[str, str], np.ndarray]:
    """Build per-(family_a, family_b) 3D distance histograms for pharmacophore comparison."""
    hists: dict[tuple[str, str], np.ndarray] = {}
    n = len(features)
    for i in range(n):
        fi = features[i]
        pi = np.array([fi["x"], fi["y"], fi["z"]], dtype=np.float64)
        for j in range(i + 1, n):
            fj = features[j]
            pj = np.array([fj["x"], fj["y"], fj["z"]], dtype=np.float64)
            dist = float(np.linalg.norm(pi - pj))
            key = (fi["family"], fj["family"]) if fi["family"] <= fj["family"] else (fj["family"], fi["family"])
            if key not in hists:
                hists[key] = np.zeros(len(_DIST_BINS) - 1, dtype=np.float64)
            bin_idx = int(min(len(_DIST_BINS) - 2, max(0, math.floor(dist / 2.0))))
            hists[key][bin_idx] += 1.0
    return hists


def _histogram_cosine_similarity(
    hist_a: dict[tuple[str, str], np.ndarray],
    hist_b: dict[tuple[str, str], np.ndarray],
) -> float:
    """Compute cosine similarity across all (family_a, family_b) 3D distance histograms."""
    if not hist_a or not hist_b:
        return 0.0
    all_keys = set(hist_a.keys()) | set(hist_b.keys())
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for key in all_keys:
        va = hist_a.get(key)
        vb = hist_b.get(key)
        if va is not None:
            norm_a += float(np.dot(va, va))
        if vb is not None:
            norm_b += float(np.dot(vb, vb))
        if va is not None and vb is not None:
            dot += float(np.dot(va, vb))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, dot / (math.sqrt(norm_a) * math.sqrt(norm_b)))))


def extract_pharmacophore(smiles: str) -> dict[str, Any]:
    """Extract 3D chemical pharmacophore features from SMILES using ETKDGv3 + RDKit BaseFeatures.

    Args:
        smiles: Input ligand SMILES string.

    Returns:
        Dictionary containing canonical ``smiles``, ``features`` list, ``feature_counts``,
        ``total_features``, and ``distance_matrix_summary``.
    """
    mol_3d = smiles_to_3d_mol(smiles)
    mol_heavy = Chem.RemoveHs(mol_3d)
    canonical = Chem.MolToSmiles(mol_heavy)

    features = _extract_features_from_mol(mol_heavy)
    feature_counts: dict[str, int] = {fam: 0 for fam in PHARMACOPHORE_FAMILIES}
    for feat in features:
        feature_counts[feat["family"]] += 1

    # Compute pairwise 3D distance summary
    pair_entries: list[dict[str, Any]] = []
    dists: list[float] = []
    n = len(features)
    for i in range(n):
        fi = features[i]
        for j in range(i + 1, n):
            fj = features[j]
            d = math.sqrt(
                (fi["x"] - fj["x"]) ** 2
                + (fi["y"] - fj["y"]) ** 2
                + (fi["z"] - fj["z"]) ** 2
            )
            dists.append(d)
            pair_entries.append({
                "from_id": fi["id"],
                "to_id": fj["id"],
                "pair": f"{fi['family']}-{fj['family']}",
                "distance": round(d, 3),
                "_diff_family": fi["family"] != fj["family"],
            })

    # Prioritize heterotypic pairs in informative 2.5 - 12.0 A pharmacophore range
    pair_entries.sort(
        key=lambda e: (not e["_diff_family"], abs(e["distance"] - 5.5))
    )
    top_pairs = [
        {k: v for k, v in entry.items() if not k.startswith("_")}
        for entry in pair_entries[:12]
    ]

    if dists:
        dist_summary = {
            "pair_count": len(dists),
            "min_distance": round(min(dists), 3),
            "max_distance": round(max(dists), 3),
            "mean_distance": round(sum(dists) / len(dists), 3),
            "top_pairs": top_pairs,
        }
    else:
        dist_summary = {
            "pair_count": 0,
            "min_distance": 0.0,
            "max_distance": 0.0,
            "mean_distance": 0.0,
            "top_pairs": [],
        }

    return {
        "smiles": canonical,
        "features": features,
        "feature_counts": feature_counts,
        "total_features": len(features),
        "distance_matrix_summary": dist_summary,
    }


def screen_pharmacophore(
    reference_smiles: str,
    candidates: list[dict[str, str]],
    min_fit_score: float = 0.4,
    num_confs: int = 5,
) -> list[dict[str, Any]]:
    """Screen candidate molecules against a reference 3D/2D pharmacophore hypothesis.

    Generates up to ``num_confs`` 3D conformers per candidate via ETKDGv3 (falling back to
    single-conformer embedding on failure), evaluates each conformer's 3D pairwise distance
    histogram similarity against the reference pharmacophore, and retains the best conformer.
    """
    n_confs = max(1, min(int(num_confs), 20))
    ref_mol_3d = smiles_to_3d_mol(reference_smiles)
    ref_heavy = Chem.RemoveHs(ref_mol_3d)
    ref_features = _extract_features_from_mol(ref_heavy)
    ref_counts: dict[str, int] = {fam: 0 for fam in PHARMACOPHORE_FAMILIES}
    for feat in ref_features:
        ref_counts[feat["family"]] += 1
    ref_total = max(1, sum(ref_counts.values()))
    ref_hist = _build_distance_histogram(ref_features)
    ref_fp = Generate.Gen2DFingerprint(ref_heavy, Gobbi_Pharm2D.factory)

    results: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates, start=1):
        mol_id = str(cand.get("mol_id") or cand.get("id") or cand.get("name") or f"CAND-{idx:03d}")
        cand_smiles = str(cand.get("smiles") or "").strip()

        if not cand_smiles:
            results.append({
                "mol_id": mol_id,
                "smiles": cand_smiles,
                "fit_score": 0.0,
                "feature_coverage": 0.0,
                "distance_similarity": 0.0,
                "fp_similarity": 0.0,
                "matched_features": [],
                "feature_counts": {fam: 0 for fam in PHARMACOPHORE_FAMILIES},
                "passed": False,
                "best_conformer_idx": None,
                "conformers_evaluated": 0,
            })
            continue

        try:
            cand_heavy, conf_ids = _embed_multiconf_heavy(cand_smiles, num_confs=n_confs, seed=42)
            cand_canonical = Chem.MolToSmiles(cand_heavy)
            best_conf_idx = 0
            best_distance_sim = -1.0
            best_features: list[dict[str, Any]] = []

            for c_pos, cid in enumerate(conf_ids):
                feats = _extract_features_from_mol(cand_heavy, conf_id=cid)
                hist = _build_distance_histogram(feats)
                dist_sim = _histogram_cosine_similarity(ref_hist, hist)
                if dist_sim > best_distance_sim:
                    best_distance_sim = dist_sim
                    best_conf_idx = c_pos
                    best_features = feats

            if best_distance_sim < 0.0:
                best_distance_sim = 0.0
        except Exception:
            results.append({
                "mol_id": mol_id,
                "smiles": cand_smiles,
                "fit_score": 0.0,
                "feature_coverage": 0.0,
                "distance_similarity": 0.0,
                "fp_similarity": 0.0,
                "matched_features": [],
                "feature_counts": {fam: 0 for fam in PHARMACOPHORE_FAMILIES},
                "passed": False,
                "best_conformer_idx": None,
                "conformers_evaluated": 0,
            })
            continue

        cand_counts: dict[str, int] = {fam: 0 for fam in PHARMACOPHORE_FAMILIES}
        for feat in best_features:
            cand_counts[feat["family"]] += 1

        # 1. Feature count coverage
        matched_count = sum(min(ref_counts[fam], cand_counts[fam]) for fam in PHARMACOPHORE_FAMILIES)
        feature_coverage = matched_count / ref_total
        matched_families = [
            fam for fam in PHARMACOPHORE_FAMILIES
            if ref_counts[fam] > 0 and cand_counts[fam] > 0
        ]

        # 2. Best 3D pairwise distance histogram cosine similarity across conformers
        distance_similarity = best_distance_sim

        # 3. RDKit 2D pharmacophore fingerprint Tanimoto similarity
        cand_fp = Generate.Gen2DFingerprint(cand_heavy, Gobbi_Pharm2D.factory)
        fp_similarity = float(DataStructs.TanimotoSimilarity(ref_fp, cand_fp))

        fit_score = round(
            min(1.0, max(0.0, 0.40 * feature_coverage + 0.35 * distance_similarity + 0.25 * fp_similarity)),
            4,
        )

        results.append({
            "mol_id": mol_id,
            "smiles": cand_canonical,
            "fit_score": fit_score,
            "feature_coverage": round(feature_coverage, 4),
            "distance_similarity": round(distance_similarity, 4),
            "fp_similarity": round(fp_similarity, 4),
            "matched_features": matched_families,
            "feature_counts": cand_counts,
            "passed": fit_score >= min_fit_score,
            "best_conformer_idx": best_conf_idx,
            "conformers_evaluated": len(conf_ids),
        })

    results.sort(key=lambda r: (r["fit_score"], r["feature_coverage"]), reverse=True)
    return results


def _parse_complex_pdb(pdb_block: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[tuple[int, int]]]:
    """Parse receptor ATOM records, ligand HETATM records, and CONECT pairs from a complex PDB block."""
    receptor_atoms: list[dict[str, Any]] = []
    ligand_atoms: list[dict[str, Any]] = []
    conect_pairs: set[tuple[int, int]] = set()

    for ln in pdb_block.splitlines():
        if ln.startswith("CONECT"):
            tokens = ln[6:].split()
            nums: list[int] = []
            for tok in tokens:
                try:
                    nums.append(int(tok))
                except ValueError:
                    pass
            if len(nums) >= 2:
                src = nums[0]
                for dst in nums[1:]:
                    pair = (min(src, dst), max(src, dst))
                    conect_pairs.add(pair)
            continue

        if not ln.startswith(("ATOM", "HETATM")) or len(ln) < 54:
            continue

        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue

        aname = ln[12:16].strip()
        elem = ln[76:78].strip() if len(ln) >= 78 else ""
        if not elem:
            elem = "".join(ch for ch in aname if ch.isalpha())[:2]
        elem_norm = elem[:1].upper() + elem[1:].lower() if elem else "C"
        if elem_norm in ("H", "D") or aname.startswith("H"):
            continue

        try:
            serial = int(ln[6:11].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        resn = ln[17:20].strip().upper()
        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        _, _, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
        res_label = f"{chain}:{resn}{resi_full}"

        rec = {
            "serial": serial,
            "aname": aname,
            "elem": elem_norm,
            "resn": resn,
            "chain": chain,
            "resi": resi_full,
            "res_label": res_label,
            "x": x,
            "y": y,
            "z": z,
        }

        if ln.startswith("ATOM"):
            receptor_atoms.append(rec)
        elif resn not in SOLVENT_AND_COFACTORS:
            ligand_atoms.append(rec)

    return receptor_atoms, ligand_atoms, conect_pairs


def _layout_residues_ring(
    residue_records: list[dict[str, Any]],
    lig_coords_2d: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Place interacting residues neatly around the 2D ligand without overlap."""
    if not residue_records:
        return []

    if lig_coords_2d:
        lig_radius = max(math.hypot(x, y) for x, y in lig_coords_2d)
    else:
        lig_radius = 1.5
    ring_radius = max(3.6, lig_radius + 2.6)

    # Compute preferred angle for each residue from the centroid of its contacted ligand atoms
    enriched: list[tuple[float, dict[str, Any]]] = []
    for rec in residue_records:
        idxs = rec.pop("_lig_atom_idxs", [])
        if idxs and lig_coords_2d:
            mx = sum(lig_coords_2d[i][0] for i in idxs if 0 <= i < len(lig_coords_2d)) / len(idxs)
            my = sum(lig_coords_2d[i][1] for i in idxs if 0 <= i < len(lig_coords_2d)) / len(idxs)
            angle = math.atan2(my, mx) if (abs(mx) > 1e-6 or abs(my) > 1e-6) else 0.0
        else:
            angle = 0.0
        enriched.append((angle, rec))

    # Sort by preferred angle and enforce uniform non-overlapping angular separation
    enriched.sort(key=lambda item: item[0])
    n = len(enriched)
    min_sep = (2.0 * math.pi) / max(n, 1)
    angles = [item[0] for item in enriched]

    if n > 1:
        # Spread angles around the circle while preserving angular order
        base = angles[0]
        spread: list[float] = []
        for i in range(n):
            target_ang = base + i * min_sep
            # Blend preferred angle with uniform spacing to prevent clumping
            blended = 0.35 * angles[i] + 0.65 * target_ang
            spread.append(blended)
        # Guarantee minimum separation between adjacent nodes
        for i in range(1, n):
            if spread[i] - spread[i - 1] < min_sep * 0.72:
                spread[i] = spread[i - 1] + min_sep * 0.72
        angles = spread

    placed: list[dict[str, Any]] = []
    for ang, (_, rec) in zip(angles, enriched):
        x = round(ring_radius * math.cos(ang), 3)
        y = round(ring_radius * math.sin(ang), 3)
        deg = round((math.degrees(ang) % 360.0), 1)
        placed.append({
            **rec,
            "x": x,
            "y": y,
            "angle_deg": deg,
        })
    return placed


def analyze_2d_interactions(pdb_block: str, smiles: str) -> dict[str, Any]:
    """Detect 3D protein-ligand intermolecular interactions and generate a 2D interaction layout.

    Detects:
      - ``covalent`` (<= 2.2 A or CONECT record)
      - ``salt_bridge`` (<= 4.0 A between oppositely ionizable groups)
      - ``hbond`` (<= 3.5 A between polar N/O/S atoms)
      - ``halogen`` (<= 3.7 A between Cl/Br/I and receptor O/N/S)
      - ``pi_stacking`` (<= 5.0 A between aromatic ring centroids)
      - ``hydrophobic`` (<= 4.2 A between nonpolar carbon/sulfur contacts)

    Returns 2D ligand atom coordinates, bonds, surrounding residue ring coordinates,
    interaction lines, and summary counts for frontend SVG rendering.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    canonical = Chem.MolToSmiles(mol)

    # Generate 2D ligand coordinates centered at origin
    rdDepictor.Compute2DCoords(mol)
    conf2d = mol.GetConformer()
    n_heavy = mol.GetNumAtoms()

    raw_xy = [(float(conf2d.GetAtomPosition(i).x), float(conf2d.GetAtomPosition(i).y)) for i in range(n_heavy)]
    cx = sum(p[0] for p in raw_xy) / max(1, n_heavy)
    cy = sum(p[1] for p in raw_xy) / max(1, n_heavy)
    centered_xy = [(round(p[0] - cx, 3), round(p[1] - cy, 3)) for p in raw_xy]

    ligand_atoms_2d: list[dict[str, Any]] = []
    for i in range(n_heavy):
        atom = mol.GetAtomWithIdx(i)
        ligand_atoms_2d.append({
            "idx": i,
            "symbol": atom.GetSymbol(),
            "x": centered_xy[i][0],
            "y": centered_xy[i][1],
            "formal_charge": int(atom.GetFormalCharge()),
            "is_aromatic": bool(atom.GetIsAromatic()),
        })

    ligand_bonds_2d: list[dict[str, Any]] = []
    for bond in mol.GetBonds():
        order = 1.5 if bond.GetIsAromatic() else float(bond.GetBondTypeAsDouble())
        ligand_bonds_2d.append({
            "begin_idx": int(bond.GetBeginAtomIdx()),
            "end_idx": int(bond.GetEndAtomIdx()),
            "order": order,
            "is_aromatic": bool(bond.GetIsAromatic()),
        })

    # Identify ligand chemical roles via RDKit BaseFeatures (2D-compatible topology matching)
    pos_ion_idxs: set[int] = set()
    neg_ion_idxs: set[int] = set()
    for feat in _FEATURE_FACTORY.GetFeaturesForMol(mol):
        fam = feat.GetFamily()
        if fam == "PosIonizable":
            pos_ion_idxs.update(int(a) for a in feat.GetAtomIds())
        elif fam == "NegIonizable":
            neg_ion_idxs.update(int(a) for a in feat.GetAtomIds())
    for i in range(n_heavy):
        fc = mol.GetAtomWithIdx(i).GetFormalCharge()
        if fc > 0:
            pos_ion_idxs.add(i)
        elif fc < 0:
            neg_ion_idxs.add(i)

    # Identify ligand aromatic rings
    lig_aromatic_rings: list[list[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            lig_aromatic_rings.append(list(ring))

    receptor_atoms, lig_pdb_atoms, conect_pairs = _parse_complex_pdb(pdb_block)

    interactions: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, int, str]] = set()  # (type, lig_idx, res_label)

    if receptor_atoms and lig_pdb_atoms:
        # Map ligand PDB atoms to RDKit heavy atom indices (order-matched when counts align)
        n_map = min(len(lig_pdb_atoms), n_heavy)
        lig_coords_3d = np.array(
            [[lig_pdb_atoms[i]["x"], lig_pdb_atoms[i]["y"], lig_pdb_atoms[i]["z"]] for i in range(n_map)],
            dtype=np.float64,
        )
        rec_coords_3d = np.array(
            [[ra["x"], ra["y"], ra["z"]] for ra in receptor_atoms],
            dtype=np.float64,
        )

        # Pairwise distance matrix (n_map x n_rec)
        diff = lig_coords_3d[:, None, :] - rec_coords_3d[None, :, :]
        dist_mat = np.sqrt(np.sum(diff * diff, axis=2))

        # 1. Covalent bonds (<= 2.2 A to nucleophilic receptor atom, or explicit CONECT record)
        covalent_res_atoms: set[tuple[int, int]] = set()
        for li in range(n_map):
            l_ser = lig_pdb_atoms[li]["serial"]
            l_sym = mol.GetAtomWithIdx(li).GetSymbol()
            close_recs = np.where(dist_mat[li] <= 2.2)[0]
            for ri in close_recs:
                ra = receptor_atoms[ri]
                if ra["aname"] not in _COVALENT_RECEPTOR_ATOMS.get(ra["resn"], set()):
                    continue
                d = float(dist_mat[li, ri])
                covalent_res_atoms.add((li, int(ri)))
                key = ("covalent", li, ra["res_label"])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    interactions.append({
                        "type": "covalent",
                        "ligand_atom_idx": li,
                        "ligand_atom_symbol": l_sym,
                        "residue": ra["res_label"],
                        "receptor_atom": ra["aname"],
                        "distance": round(d, 3),
                    })
            # Also check explicit CONECT between receptor and ligand
            for ri, ra in enumerate(receptor_atoms):
                pair = (min(l_ser, ra["serial"]), max(l_ser, ra["serial"]))
                if pair in conect_pairs and (li, ri) not in covalent_res_atoms:
                    d = float(dist_mat[li, ri])
                    covalent_res_atoms.add((li, ri))
                    key = ("covalent", li, ra["res_label"])
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        interactions.append({
                            "type": "covalent",
                            "ligand_atom_idx": li,
                            "ligand_atom_symbol": l_sym,
                            "residue": ra["res_label"],
                            "receptor_atom": ra["aname"],
                            "distance": round(d, 3),
                        })

        # 2. Salt bridges (<= 4.0 A), Hydrogen bonds (<= 3.5 A), Halogen bonds (<= 3.7 A)
        best_hydrophobic_per_res: dict[str, tuple[float, int, str, str]] = {}

        for li in range(n_map):
            l_atom = mol.GetAtomWithIdx(li)
            l_sym = l_atom.GetSymbol()
            is_polar_lig = l_sym in ("N", "O", "S")
            is_halogen_lig = l_sym in ("Cl", "Br", "I")
            is_nonpolar_lig = (
                l_sym == "C"
                and not any(nbr.GetSymbol() in ("N", "O") for nbr in l_atom.GetNeighbors())
            ) or (l_sym == "C" and l_atom.GetIsAromatic())

            close_recs = np.where(dist_mat[li] <= 4.2)[0]
            for ri in close_recs:
                if (li, int(ri)) in covalent_res_atoms:
                    continue
                ra = receptor_atoms[ri]
                d = float(dist_mat[li, ri])
                r_resn = ra["resn"]
                r_aname = ra["aname"]
                r_elem = ra["elem"]
                r_label = ra["res_label"]

                # Salt bridge
                if d <= 4.0:
                    is_sb = (
                        (li in pos_ion_idxs and r_aname in _ACIDIC_RECEPTOR_ATOMS.get(r_resn, set()))
                        or (li in neg_ion_idxs and r_aname in _BASIC_RECEPTOR_ATOMS.get(r_resn, set()))
                    )
                    if is_sb:
                        key = ("salt_bridge", li, r_label)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            interactions.append({
                                "type": "salt_bridge",
                                "ligand_atom_idx": li,
                                "ligand_atom_symbol": l_sym,
                                "residue": r_label,
                                "receptor_atom": r_aname,
                                "distance": round(d, 3),
                            })
                        continue

                # Hydrogen bond
                if d <= 3.5 and is_polar_lig and r_elem in ("N", "O", "S"):
                    key = ("hbond", li, r_label)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        interactions.append({
                            "type": "hbond",
                            "ligand_atom_idx": li,
                            "ligand_atom_symbol": l_sym,
                            "residue": r_label,
                            "receptor_atom": r_aname,
                            "distance": round(d, 3),
                        })
                    continue

                # Halogen bond
                if d <= 3.7 and is_halogen_lig and r_elem in ("O", "N", "S"):
                    key = ("halogen", li, r_label)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        interactions.append({
                            "type": "halogen",
                            "ligand_atom_idx": li,
                            "ligand_atom_symbol": l_sym,
                            "residue": r_label,
                            "receptor_atom": r_aname,
                            "distance": round(d, 3),
                        })
                    continue

                # Hydrophobic contact (keep closest per residue to avoid clutter)
                if d <= 4.2 and is_nonpolar_lig and r_elem == "C" and r_resn in _HYDROPHOBIC_RESIDUES:
                    prev = best_hydrophobic_per_res.get(r_label)
                    if prev is None or d < prev[0]:
                        best_hydrophobic_per_res[r_label] = (d, li, l_sym, r_aname)

        # 3. Pi-stacking (<= 5.0 A between aromatic ring centroids)
        rec_ring_coords: dict[str, list[np.ndarray]] = defaultdict(list)
        rec_ring_atom_name: dict[str, str] = {}
        for ra in receptor_atoms:
            ring_names = _AROMATIC_RESIDUE_RING_ATOMS.get(ra["resn"])
            if ring_names and ra["aname"] in ring_names:
                rec_ring_coords[ra["res_label"]].append(np.array([ra["x"], ra["y"], ra["z"]], dtype=np.float64))
                rec_ring_atom_name.setdefault(ra["res_label"], ra["aname"])

        for lig_ring in lig_aromatic_rings:
            valid_idxs = [i for i in lig_ring if i < n_map]
            if len(valid_idxs) < 5:
                continue
            lig_centroid = lig_coords_3d[valid_idxs].mean(axis=0)
            for r_label, pts in rec_ring_coords.items():
                if len(pts) < 5:
                    continue
                rec_centroid = np.mean(pts, axis=0)
                d = float(np.linalg.norm(lig_centroid - rec_centroid))
                if d <= 5.0:
                    # Anchor line to the ligand ring atom closest to the receptor ring centroid
                    anchor_idx = min(
                        valid_idxs,
                        key=lambda i: float(np.linalg.norm(lig_coords_3d[i] - rec_centroid)),
                    )
                    key = ("pi_stacking", anchor_idx, r_label)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        interactions.append({
                            "type": "pi_stacking",
                            "ligand_atom_idx": anchor_idx,
                            "ligand_atom_symbol": mol.GetAtomWithIdx(anchor_idx).GetSymbol(),
                            "residue": r_label,
                            "receptor_atom": rec_ring_atom_name.get(r_label, "CG"),
                            "distance": round(d, 3),
                        })

        # Add best hydrophobic contact per residue (skip residues already having stronger specific interactions if > 14 total)
        for r_label, (d, li, l_sym, r_aname) in sorted(best_hydrophobic_per_res.items(), key=lambda kv: kv[1][0]):
            key = ("hydrophobic", li, r_label)
            if key not in seen_pairs:
                seen_pairs.add(key)
                interactions.append({
                    "type": "hydrophobic",
                    "ligand_atom_idx": li,
                    "ligand_atom_symbol": l_sym,
                    "residue": r_label,
                    "receptor_atom": r_aname,
                    "distance": round(d, 3),
                })

    # Sort interactions by chemical priority then distance
    interactions.sort(key=lambda x: (_INTERACTION_PRIORITY.get(x["type"], 99), x["distance"]))

    # Aggregate residue metadata for 2D ring placement
    res_meta_lookup: dict[str, dict[str, str]] = {}
    for ra in receptor_atoms:
        res_meta_lookup.setdefault(
            ra["res_label"],
            {"chain": ra["chain"], "resn": ra["resn"], "resi": ra["resi"]},
        )

    res_agg: dict[str, dict[str, Any]] = {}
    for inter in interactions:
        r_label = inter["residue"]
        if r_label not in res_agg:
            meta = res_meta_lookup.get(r_label, {"chain": "A", "resn": "RES", "resi": "0"})
            res_agg[r_label] = {
                "residue": r_label,
                "chain": meta["chain"],
                "resn": meta["resn"],
                "resi": meta["resi"],
                "primary_type": inter["type"],
                "min_distance": inter["distance"],
                "interaction_types": [inter["type"]],
                "_lig_atom_idxs": [inter["ligand_atom_idx"]],
            }
        else:
            entry = res_agg[r_label]
            if inter["type"] not in entry["interaction_types"]:
                entry["interaction_types"].append(inter["type"])
            if _INTERACTION_PRIORITY.get(inter["type"], 99) < _INTERACTION_PRIORITY.get(entry["primary_type"], 99):
                entry["primary_type"] = inter["type"]
            if inter["distance"] < entry["min_distance"]:
                entry["min_distance"] = inter["distance"]
            entry["_lig_atom_idxs"].append(inter["ligand_atom_idx"])

    residues_2d = _layout_residues_ring(list(res_agg.values()), centered_xy)

    summary = {k: 0 for k in _INTERACTION_PRIORITY}
    for inter in interactions:
        itype = inter["type"]
        if itype in summary:
            summary[itype] += 1

    return {
        "smiles": canonical,
        "ligand_atoms": ligand_atoms_2d,
        "ligand_bonds": ligand_bonds_2d,
        "residues": residues_2d,
        "interactions": interactions,
        "summary": summary,
        "total_interactions": len(interactions),
    }


_RECEPTOR_DONOR_SIDECHAIN: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "LYS": {"NZ"},
    "TRP": {"NE1"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "HID": {"ND1", "NE2"},
    "HIE": {"ND1", "NE2"},
    "HIP": {"ND1", "NE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
}
_RECEPTOR_ACCEPTOR_SIDECHAIN: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
    "ASN": {"OD1"},
    "GLN": {"OE1"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "HIS": {"ND1", "NE2"},
    "HID": {"ND1", "NE2"},
    "HIE": {"ND1", "NE2"},
}
_RECEPTOR_HYDROPHOBE_RESIDUES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PRO"})
_BACKBONE_ATOMS_SET = frozenset({"N", "CA", "C", "O", "OXT"})


def _load_receptor_pdb_text(pdb_id: str | None, pdb_content: str | None) -> tuple[str, str]:
    """Resolve PDB text from raw pdb_content or local data/targets/{pdb_id}.pdb."""
    if pdb_content and pdb_content.strip():
        label = pdb_id.strip().upper() if pdb_id and pdb_id.strip() else "CUSTOM"
        return label, pdb_content
    if not pdb_id or not pdb_id.strip():
        raise ValueError("Either 'pdb_id' or 'pdb_content' must be provided.")
    cleaned = pdb_id.strip().upper()
    if any(ch in cleaned for ch in ("/", "\\", "..")):
        raise ValueError(f"Invalid PDB ID: {pdb_id}")
    pdb_path: Path = DATA_TARGETS_DIR / f"{cleaned}.pdb"
    if not pdb_path.exists():
        raise ValueError(f"PDB structure '{cleaned}' not found in {DATA_TARGETS_DIR}")
    return cleaned, pdb_path.read_text(encoding="utf-8", errors="replace")


def extract_receptor_pharmacophore(
    pdb_id: str | None = None,
    pdb_content: str | None = None,
    pocket_center: list[float] | None = None,
    radius: float = 8.0,
) -> dict[str, Any]:
    """Derive a ligand-complementary 3D receptor pharmacophore around a binding pocket."""
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be a positive finite number.")

    resolved_id, pdb_text = _load_receptor_pdb_text(pdb_id, pdb_content)

    if pocket_center is None:
        pockets = detect_binding_pockets(pdb_id=pdb_id, pdb_content=pdb_content, top_k=1)
        if not pockets:
            raise ValueError(f"No binding pocket detected for structure '{resolved_id}'.")
        center_arr = np.array(pockets[0]["center"], dtype=np.float64)
    else:
        if len(pocket_center) != 3 or not all(math.isfinite(float(v)) for v in pocket_center):
            raise ValueError(f"Invalid pocket_center: {pocket_center!r}")
        center_arr = np.array([float(v) for v in pocket_center], dtype=np.float64)

    receptor_atoms, _, _ = _parse_complex_pdb(pdb_text)
    if not receptor_atoms:
        raise ValueError(f"No protein ATOM records found in structure '{resolved_id}'.")

    raw_features: list[dict[str, Any]] = []
    ring_atoms_by_res: dict[str, list[np.ndarray]] = defaultdict(list)
    hydro_atoms_by_res: dict[str, list[np.ndarray]] = defaultdict(list)

    r2_cutoff = radius * radius

    for ra in receptor_atoms:
        pos = np.array([ra["x"], ra["y"], ra["z"]], dtype=np.float64)
        resn = ra["resn"]
        aname = ra["aname"]
        r_label = ra["res_label"]

        ring_names = _AROMATIC_RESIDUE_RING_ATOMS.get(resn)
        if ring_names and aname in ring_names:
            ring_atoms_by_res[r_label].append(pos)

        diff = pos - center_arr
        dist2 = float(np.dot(diff, diff))
        if dist2 > r2_cutoff:
            continue
        dist = math.sqrt(dist2)

        # Receptor H-bond donor -> complementary ligand Acceptor
        is_rec_donor = (aname == "N" and resn != "PRO") or (
            aname in _RECEPTOR_DONOR_SIDECHAIN.get(resn, set())
        )
        if is_rec_donor:
            raw_features.append({
                "family": "Acceptor",
                "type": "ReceptorComplement-Acceptor",
                "receptor_residue": r_label,
                "receptor_atom": aname,
                "x": ra["x"],
                "y": ra["y"],
                "z": ra["z"],
                "_dist": dist,
            })

        # Receptor H-bond acceptor -> complementary ligand Donor
        is_rec_acceptor = (aname == "O") or (
            aname in _RECEPTOR_ACCEPTOR_SIDECHAIN.get(resn, set())
        )
        if is_rec_acceptor:
            raw_features.append({
                "family": "Donor",
                "type": "ReceptorComplement-Donor",
                "receptor_residue": r_label,
                "receptor_atom": aname,
                "x": ra["x"],
                "y": ra["y"],
                "z": ra["z"],
                "_dist": dist,
            })

        # Receptor anionic sidechain (ASP/GLU) -> complementary ligand PosIonizable
        if aname in _ACIDIC_RECEPTOR_ATOMS.get(resn, set()):
            raw_features.append({
                "family": "PosIonizable",
                "type": "ReceptorComplement-PosIonizable",
                "receptor_residue": r_label,
                "receptor_atom": aname,
                "x": ra["x"],
                "y": ra["y"],
                "z": ra["z"],
                "_dist": dist,
            })

        # Receptor cationic sidechain (LYS/ARG) -> complementary ligand NegIonizable
        if resn in ("LYS", "ARG") and aname in _BASIC_RECEPTOR_ATOMS.get(resn, set()):
            raw_features.append({
                "family": "NegIonizable",
                "type": "ReceptorComplement-NegIonizable",
                "receptor_residue": r_label,
                "receptor_atom": aname,
                "x": ra["x"],
                "y": ra["y"],
                "z": ra["z"],
                "_dist": dist,
            })

        # Hydrophobic sidechain atoms -> complementary ligand Hydrophobe (aggregated per residue)
        if resn in _RECEPTOR_HYDROPHOBE_RESIDUES and aname not in _BACKBONE_ATOMS_SET and ra["elem"] in ("C", "S"):
            hydro_atoms_by_res[r_label].append(pos)

    # Aromatic ring centroids within radius -> complementary ligand Aromatic
    for r_label, pts in ring_atoms_by_res.items():
        if len(pts) < 5:
            continue
        centroid = np.mean(pts, axis=0)
        dist = float(np.linalg.norm(centroid - center_arr))
        if dist <= radius:
            raw_features.append({
                "family": "Aromatic",
                "type": "ReceptorComplement-Aromatic",
                "receptor_residue": r_label,
                "receptor_atom": "RING",
                "x": float(centroid[0]),
                "y": float(centroid[1]),
                "z": float(centroid[2]),
                "_dist": dist,
            })

    # Hydrophobic residue sidechain centroids -> complementary ligand Hydrophobe
    for r_label, pts in hydro_atoms_by_res.items():
        centroid = np.mean(pts, axis=0)
        dist = float(np.linalg.norm(centroid - center_arr))
        raw_features.append({
            "family": "Hydrophobe",
            "type": "ReceptorComplement-Hydrophobe",
            "receptor_residue": r_label,
            "receptor_atom": "SIDECHAIN",
            "x": float(centroid[0]),
            "y": float(centroid[1]),
            "z": float(centroid[2]),
            "_dist": dist,
        })

    # Deduplicate spatially redundant features of the same family (prioritizing closer pocket anchors)
    raw_features.sort(key=lambda f: (f["_dist"], f["family"], f["receptor_residue"]))
    kept: list[dict[str, Any]] = []
    kept_coords_by_family: dict[str, list[np.ndarray]] = defaultdict(list)

    for feat in raw_features:
        fam = feat["family"]
        min_sep = 2.0 if fam == "Hydrophobe" else 1.5
        pt = np.array([feat["x"], feat["y"], feat["z"]], dtype=np.float64)
        too_close = any(
            float(np.linalg.norm(pt - prev)) < min_sep
            for prev in kept_coords_by_family[fam]
        )
        if too_close:
            continue
        kept_coords_by_family[fam].append(pt)
        kept.append({
            "id": f"RF{len(kept) + 1}",
            "family": fam,
            "type": feat["type"],
            "receptor_residue": feat["receptor_residue"],
            "receptor_atom": feat["receptor_atom"],
            "x": round(feat["x"], 3),
            "y": round(feat["y"], 3),
            "z": round(feat["z"], 3),
        })

    feature_counts: dict[str, int] = {fam: 0 for fam in PHARMACOPHORE_FAMILIES}
    for feat in kept:
        feature_counts[feat["family"]] += 1

    return {
        "pdb_id": resolved_id,
        "pocket_center": [round(float(c), 3) for c in center_arr],
        "radius": round(radius, 3),
        "features": kept,
        "feature_counts": feature_counts,
        "total_features": len(kept),
    }
