"""Blind protein binding-pocket detection engine using 3D grid cavity analysis and cKDTree."""

from __future__ import annotations

import copy
import hashlib
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from modules.chem_utils import DATA_TARGETS_DIR, _parse_resi_parts

_HYDROPHOBIC_RESIDUES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"})
_POLAR_RESIDUES = frozenset({
    "SER", "THR", "ASN", "GLN", "TYR", "CYS",
    "ASP", "GLU", "LYS", "ARG", "HIS", "HID", "HIE", "HIP",
})
_NUCLEOPHILIC_RESIDUES = frozenset({"CYS", "SER", "LYS"})

_POCKET_DETECT_CACHE_MAX_SIZE = 64
_POCKET_DETECT_CACHE: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
_POCKET_DETECT_CACHE_LOCK = threading.Lock()


def clear_pocket_detect_cache() -> None:
    """Clear the thread-safe in-memory binding pocket detection cache."""
    with _POCKET_DETECT_CACHE_LOCK:
        _POCKET_DETECT_CACHE.clear()


def _store_pocket_cache(cache_key: tuple[Any, ...], results: list[dict[str, Any]]) -> None:
    """Store a deep copy of pocket detection results in the bounded LRU cache."""
    with _POCKET_DETECT_CACHE_LOCK:
        _POCKET_DETECT_CACHE[cache_key] = copy.deepcopy(results)
        _POCKET_DETECT_CACHE.move_to_end(cache_key)
        while len(_POCKET_DETECT_CACHE) > _POCKET_DETECT_CACHE_MAX_SIZE:
            _POCKET_DETECT_CACHE.popitem(last=False)


def _resolve_pdb_source(
    pdb_id: str | None,
    pdb_content: str | None,
    top_k: int,
) -> tuple[tuple[Any, ...], str | None, Path | None]:
    """Resolve PDB input source and build a cache key without unnecessary disk reads."""
    if pdb_content and pdb_content.strip():
        digest = hashlib.sha256(pdb_content.encode("utf-8", errors="replace")).hexdigest()
        return ("content", digest, top_k), pdb_content, None

    if not pdb_id or not pdb_id.strip():
        raise ValueError("Either 'pdb_id' or 'pdb_content' must be provided for pocket detection.")

    cleaned = pdb_id.strip().upper()
    if any(ch in cleaned for ch in ("/", "\\", "..")):
        raise ValueError(f"Invalid PDB ID: {pdb_id}")

    pdb_path: Path = DATA_TARGETS_DIR / f"{cleaned}.pdb"
    if not pdb_path.exists():
        raise ValueError(f"PDB structure '{cleaned}' not found in {DATA_TARGETS_DIR}")

    st = pdb_path.stat()
    cache_key = ("pdb_id", cleaned, st.st_mtime_ns, st.st_size, top_k)
    return cache_key, None, pdb_path


def _load_pdb_text(pdb_id: str | None, pdb_content: str | None) -> str:
    """Resolve PDB text from direct content or local data/targets/{pdb_id}.pdb."""
    if pdb_content and pdb_content.strip():
        return pdb_content

    if not pdb_id or not pdb_id.strip():
        raise ValueError("Either 'pdb_id' or 'pdb_content' must be provided for pocket detection.")

    cleaned = pdb_id.strip().upper()
    if any(ch in cleaned for ch in ("/", "\\", "..")):
        raise ValueError(f"Invalid PDB ID: {pdb_id}")

    pdb_path: Path = DATA_TARGETS_DIR / f"{cleaned}.pdb"
    if not pdb_path.exists():
        raise ValueError(f"PDB structure '{cleaned}' not found in {DATA_TARGETS_DIR}")

    return pdb_path.read_text(encoding="utf-8", errors="replace")


def _parse_protein_heavy_atoms(pdb_text: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Parse protein ATOM heavy-atom coordinates and residue metadata from a PDB string."""
    coords: list[tuple[float, float, float]] = []
    atoms: list[dict[str, Any]] = []

    for ln in pdb_text.splitlines():
        if ln.startswith("ENDMDL") and coords:
            break
        if not ln.startswith("ATOM"):
            continue
        if len(ln) < 54:
            continue

        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue

        aname = ln[12:16].strip()
        elem = ln[76:78].strip() if len(ln) >= 78 else ""
        if not elem:
            elem = "".join(ch for ch in aname if ch.isalpha())[:1].upper()
        if elem.upper() in ("H", "D") or aname.startswith("H"):
            continue

        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        resn = ln[17:20].strip().upper()
        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        resi_num, _, resi_full = _parse_resi_parts(
            ln[22:26],
            ln[26] if len(ln) > 26 else "",
        )
        res_label = f"{chain}:{resn}{resi_full}"

        coords.append((x, y, z))
        atoms.append({
            "chain": chain,
            "resn": resn,
            "resi": resi_full,
            "resi_num": resi_num,
            "res_label": res_label,
            "aname": aname,
            "elem": elem.upper(),
        })

    if len(coords) < 10:
        raise ValueError(
            f"Insufficient protein heavy atoms ({len(coords)}) parsed from PDB input; "
            "at least 10 ATOM records are required."
        )

    return np.asarray(coords, dtype=np.float64), atoms


# 7 canonical axes (3 Cartesian + 4 body diagonals) for Protein-Solvent-Protein (PSP) ray enclosure
_PSP_AXES = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)
_PSP_AXES /= np.linalg.norm(_PSP_AXES, axis=1, keepdims=True)


def _compute_psp_burial(
    candidate_points: np.ndarray,
    atom_coords: np.ndarray,
    tree: cKDTree,
    radius: float = 10.5,
    cylinder_radius: float = 2.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute LIGSITE-style Protein-Solvent-Protein (PSP) burial counts (0..7) and local atom density."""
    n_pts = len(candidate_points)
    psp_counts = np.zeros(n_pts, dtype=np.int32)
    neighbor_counts = np.zeros(n_pts, dtype=np.int32)
    cyl_r2 = cylinder_radius * cylinder_radius

    neighbors_list = tree.query_ball_point(candidate_points, r=radius)
    for i, idxs in enumerate(neighbors_list):
        cnt = len(idxs)
        neighbor_counts[i] = cnt
        if cnt < 4:
            continue
        diffs = atom_coords[idxs] - candidate_points[i]  # (M, 3)
        dist2 = np.sum(diffs * diffs, axis=1)  # (M,)
        # Project neighbor vectors onto all 7 axes: (M, 7)
        proj = diffs @ _PSP_AXES.T
        perp2 = dist2[:, None] - proj * proj
        in_cyl = perp2 <= cyl_r2
        has_pos = np.any(in_cyl & (proj > 1.5), axis=0)
        has_neg = np.any(in_cyl & (proj < -1.5), axis=0)
        psp_counts[i] = int(np.sum(has_pos & has_neg))

    return psp_counts, neighbor_counts


def _score_druggability(
    volume_a3: float,
    mean_psp: float,
    hydrophobic_ratio: float,
    polar_ratio: float,
    n_residues: int,
) -> float:
    """Compute a 0.0-1.0 druggability score combining volume, PSP burial, and hydrophobic/polar balance."""
    # Volume score: ideal druggable cavity is ~200-1500 A^3
    if volume_a3 <= 0:
        vol_score = 0.0
    elif volume_a3 < 250.0:
        vol_score = min(1.0, volume_a3 / 250.0) * 0.85
    elif volume_a3 <= 1500.0:
        vol_score = 0.85 + 0.15 * (1.0 - abs(volume_a3 - 650.0) / 850.0)
    else:
        vol_score = max(0.45, 1.0 - (volume_a3 - 1500.0) / 3500.0)

    # Enclosure score: fraction of 7 PSP axes bracketed on both sides by protein atoms
    enclosure_score = min(1.0, max(0.0, (mean_psp - 1.5) / 4.5))

    # Hydrophobic/polar balance: best around 0.45 hydrophobic + meaningful polar anchor presence
    hydro_balance = max(0.0, 1.0 - abs(hydrophobic_ratio - 0.48) / 0.52)
    polar_bonus = 1.0 if polar_ratio >= 0.2 else polar_ratio / 0.2
    chem_score = 0.7 * hydro_balance + 0.3 * polar_bonus

    # Residue count coverage
    res_score = min(1.0, n_residues / 14.0)

    raw = 0.34 * vol_score + 0.34 * enclosure_score + 0.22 * chem_score + 0.10 * res_score
    return round(float(min(0.99, max(0.05, raw))), 4)


def detect_binding_pockets(
    pdb_id: str | None = None,
    pdb_content: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Detect candidate ligand-binding pockets via ligand-free 3D grid cavity analysis.

    Args:
        pdb_id: Local PDB identifier (loads ``data/targets/{pdb_id}.pdb``).
        pdb_content: Raw PDB file text (takes precedence over ``pdb_id`` if provided).
        top_k: Maximum number of ranked pockets to return.

    Returns:
        List of ranked pocket dictionaries with center, box_size, volume_a3,
        druggability_score, hydrophobic_ratio, polar_ratio, nucleophilic_residues,
        and pocket residues.
    """
    top_k = max(1, min(int(top_k), 20))
    cache_key, inline_pdb_text, pdb_path = _resolve_pdb_source(pdb_id, pdb_content, top_k)

    with _POCKET_DETECT_CACHE_LOCK:
        cached = _POCKET_DETECT_CACHE.get(cache_key)
        if cached is not None:
            _POCKET_DETECT_CACHE.move_to_end(cache_key)
            return copy.deepcopy(cached)

    pdb_text = (
        inline_pdb_text
        if inline_pdb_text is not None
        else (pdb_path.read_text(encoding="utf-8", errors="replace") if pdb_path is not None else _load_pdb_text(pdb_id, pdb_content))
    )
    atom_coords, atom_meta = _parse_protein_heavy_atoms(pdb_text)

    tree = cKDTree(atom_coords)

    # Construct 3D bounding box around protein heavy atoms
    mins = atom_coords.min(axis=0) - 2.0
    maxs = atom_coords.max(axis=0) + 2.0
    spans = np.maximum(maxs - mins, 3.0)

    # Choose grid spacing (~1.5 A default, scaling up gracefully for very large assemblies)
    grid_step = 1.5
    est_points = float(np.prod(np.ceil(spans / grid_step) + 1.0))
    if est_points > 220_000:
        scale = (est_points / 220_000.0) ** (1.0 / 3.0)
        grid_step = round(min(3.0, grid_step * scale), 2)

    xs = np.arange(mins[0], maxs[0] + grid_step * 0.5, grid_step)
    ys = np.arange(mins[1], maxs[1] + grid_step * 0.5, grid_step)
    zs = np.arange(mins[2], maxs[2] + grid_step * 0.5, grid_step)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_points = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    # Stage 1: Shell points within 3.0 - 5.5 A of the nearest protein heavy atom
    nearest_dist, _ = tree.query(grid_points, k=1)
    shell_mask = (nearest_dist >= 3.0) & (nearest_dist <= 5.5)
    shell_points = grid_points[shell_mask]

    if len(shell_points) == 0:
        # Fallback for tiny synthetic structures
        shell_mask = (nearest_dist >= 2.2) & (nearest_dist <= 6.5)
        shell_points = grid_points[shell_mask]
        if len(shell_points) == 0:
            _store_pocket_cache(cache_key, [])
            return []

    # Stage 2: Burial / enclosure filtering via 7-axis Protein-Solvent-Protein (PSP) ray casting
    psp_counts, nbr_counts = _compute_psp_burial(shell_points, atom_coords, tree, radius=10.5)

    cavity_mask = (psp_counts >= 4) & (nbr_counts >= 20)
    if int(cavity_mask.sum()) < 10:
        cavity_mask = (psp_counts >= 3) & (nbr_counts >= 14)
    if int(cavity_mask.sum()) < 6:
        cavity_mask = (psp_counts >= 2) & (nbr_counts >= 8)
    if int(cavity_mask.sum()) == 0:
        cavity_mask = nbr_counts >= max(1, int(np.percentile(nbr_counts, 80)))

    cavity_points = shell_points[cavity_mask]
    cavity_psp = psp_counts[cavity_mask]

    if len(cavity_points) == 0:
        _store_pocket_cache(cache_key, [])
        return []

    # Stage 3: Connected-component clustering of cavity grid points (6-face / 18-edge neighborhood)
    cavity_tree = cKDTree(cavity_points)
    connect_radius = grid_step * 1.55
    pairs = cavity_tree.query_pairs(r=connect_radius, output_type="ndarray")

    n_cav = len(cavity_points)
    if len(pairs) > 0:
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_cav, n_cav))
        n_comp, labels = connected_components(adj, directed=False)
    else:
        n_comp = n_cav
        labels = np.arange(n_cav, dtype=np.int32)

    voxel_vol = grid_step ** 3
    min_cluster_pts = 4 if n_cav >= 12 else 1

    raw_pockets: list[dict[str, Any]] = []
    for comp_id in range(n_comp):
        idx = np.where(labels == comp_id)[0]
        if len(idx) < min_cluster_pts:
            continue

        pts = cavity_points[idx]
        mean_psp = float(cavity_psp[idx].mean())
        center = pts.mean(axis=0)
        pt_span = pts.max(axis=0) - pts.min(axis=0)
        box_size = [
            round(float(min(36.0, max(16.0, pt_span[d] + 10.0))), 2)
            for d in range(3)
        ]
        volume_a3 = round(float(len(idx) * voxel_vol), 2)

        # Find all lining protein residues within 5.0 A of any point in this cavity
        lining_lists = tree.query_ball_point(pts, r=5.0)
        lining_atom_idxs: set[int] = set()
        for lst in lining_lists:
            lining_atom_idxs.update(lst)

        res_map: dict[tuple[str, int, str], tuple[str, str]] = {}
        for a_idx in lining_atom_idxs:
            meta = atom_meta[a_idx]
            key = (meta["chain"], int(meta["resi_num"]), meta["resi"])
            res_map[key] = (meta["res_label"], meta["resn"])

        sorted_keys = sorted(res_map.keys())
        residues = [res_map[k][0] for k in sorted_keys]
        res_names = [res_map[k][1] for k in sorted_keys]

        n_res = len(residues)
        n_hydro = sum(1 for rn in res_names if rn in _HYDROPHOBIC_RESIDUES)
        n_polar = sum(1 for rn in res_names if rn in _POLAR_RESIDUES)
        hydro_ratio = round(n_hydro / n_res, 4) if n_res else 0.0
        polar_ratio = round(n_polar / n_res, 4) if n_res else 0.0

        nuc_residues = [
            res_map[k][0]
            for k in sorted_keys
            if res_map[k][1] in _NUCLEOPHILIC_RESIDUES
        ]

        druggability = _score_druggability(
            volume_a3=volume_a3,
            mean_psp=mean_psp,
            hydrophobic_ratio=hydro_ratio,
            polar_ratio=polar_ratio,
            n_residues=n_res,
        )

        # Combined ranking key favoring druggable, well-sized pockets
        rank_score = druggability * 0.65 + min(1.0, math.log1p(volume_a3) / math.log1p(1200.0)) * 0.35

        raw_pockets.append({
            "_rank_score": rank_score,
            "center": [round(float(center[0]), 3), round(float(center[1]), 3), round(float(center[2]), 3)],
            "box_size": box_size,
            "volume_a3": volume_a3,
            "druggability_score": druggability,
            "hydrophobic_ratio": hydro_ratio,
            "polar_ratio": polar_ratio,
            "nucleophilic_residues": nuc_residues,
            "residues": residues,
            "grid_point_count": int(len(idx)),
        })

    raw_pockets.sort(key=lambda p: (p["_rank_score"], p["volume_a3"]), reverse=True)

    results: list[dict[str, Any]] = []
    for rank_idx, pocket in enumerate(raw_pockets[:top_k], start=1):
        pocket.pop("_rank_score", None)
        results.append({
            "pocket_id": f"POCKET-{rank_idx}",
            "rank": rank_idx,
            **pocket,
        })

    _store_pocket_cache(cache_key, results)
    return results
