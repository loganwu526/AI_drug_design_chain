"""Ligand standardization/protonation, receptor PDB cleaning, and 2D SVG depiction."""

from __future__ import annotations

import math
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import EnumerateStereoisomers, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.spatial import cKDTree

from modules.chem_utils import DATA_TARGETS_DIR, _parse_resi_parts

_SAFE_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# Aliphatic 1/2/3 deg amines (excludes amides, sulfonamides, phosphoramides, amidines, anilines, aromatic N, imines, N-O/N-halogen)
_ALIPHATIC_AMINE_SMARTS = Chem.MolFromSmarts(
    "[NX3;+0;H2,H1,H0;!$(NC=[O,S,N]);!$(NS=O);!$(NP=O);!$(N-[a]);!$([n]);!$(N=[*]);!$(N#[*]);!$(N-[O,N,F,Cl,Br,I])]"
)
_CARBOXYLIC_OH_SMARTS = Chem.MolFromSmarts("[OX2H1;$(O-[CX3](=O)[#6,#1])]")
_SULFONIC_OH_SMARTS = Chem.MolFromSmarts("[OX2H1;$(O-[SX4](=O)(=O)[#6])]")

_WATER_RESNAMES = frozenset({"HOH", "DOD", "WAT", "H2O", "SOL"})
_METAL_RESNAMES = frozenset({
    "MG", "ZN", "CA", "FE", "FE2", "MN", "NA", "K", "CU", "CU1", "CO", "NI",
    "CD", "HG", "PT", "AU", "AG", "BA", "SR", "LI", "CS", "RB", "AL", "GA",
    "CR", "V", "MO", "W", "PB", "SM", "GD", "YB", "EU", "TB",
})
_METAL_ELEMENTS = frozenset({
    "MG", "ZN", "CA", "FE", "MN", "NA", "K", "CU", "CO", "NI",
    "CD", "HG", "PT", "AU", "AG", "BA", "SR", "LI", "CS", "RB", "AL", "GA",
    "CR", "V", "MO", "W", "PB", "SM", "GD", "YB", "EU", "TB",
})

_SVG_CACHE_MAX_SIZE = 256
_SVG_CACHE: OrderedDict[tuple[str, int, int, bool], str] = OrderedDict()
_SVG_CACHE_LOCK = threading.Lock()
_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>\s*", re.IGNORECASE)


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _apply_smarts_charge(
    mol: Chem.Mol,
    rw: Chem.RWMol,
    pattern: Chem.Mol | None,
    charge: int,
) -> int:
    """Set formal charge on matching neutral atoms and reset explicit/implicit H flags for clean sanitization."""
    if pattern is None:
        return 0
    changed = 0
    for match in mol.GetSubstructMatches(pattern):
        atom = rw.GetAtomWithIdx(match[0])
        if atom.GetFormalCharge() == 0:
            atom.SetFormalCharge(charge)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            changed += 1
    return changed


def _protonate_mol_for_ph(mol: Chem.Mol, ph: float) -> tuple[Chem.Mol, int, int]:
    """Apply rule-based protonation (+1 aliphatic amines) and deprotonation (-1 COOH/SO3H) for target pH."""
    rw = Chem.RWMol(mol)
    n_prot = _apply_smarts_charge(mol, rw, _ALIPHATIC_AMINE_SMARTS, 1) if ph <= 9.5 else 0
    n_deprot = 0
    if ph >= 4.5:
        n_deprot += _apply_smarts_charge(mol, rw, _CARBOXYLIC_OH_SMARTS, -1)
    if ph >= 2.0:
        n_deprot += _apply_smarts_charge(mol, rw, _SULFONIC_OH_SMARTS, -1)

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out, n_prot, n_deprot


def prepare_ligand(
    smiles: str,
    ph: float = 7.4,
    enumerate_stereoisomers: bool = False,
    max_isomers: int = 8,
) -> dict[str, Any]:
    """Standardize, desalt, neutralize, canonicalize tautomer, protonate for pH, and optionally enumerate stereoisomers."""
    raw_smiles = (smiles or "").strip()
    if not raw_smiles:
        raise ValueError("SMILES must be a non-empty string")
    if not isinstance(ph, (int, float)) or not math.isfinite(float(ph)) or not (0.0 <= float(ph) <= 14.0):
        raise ValueError(f"pH must be a finite number between 0.0 and 14.0 (got {ph!r})")

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {raw_smiles}")

    ph_val = float(ph)
    clamped_isomers = _clamp_int(max_isomers, 1, 16)
    changes: list[str] = []

    # 1. Desalt / keep largest fragment
    lfc = rdMolStandardize.LargestFragmentChooser()
    mol_largest = lfc.choose(mol)
    desalted_smiles = Chem.MolToSmiles(mol_largest, isomericSmiles=True)
    if mol_largest.GetNumAtoms() < mol.GetNumAtoms() or "." in raw_smiles:
        changes.append("desalted: retained largest molecular fragment")

    # 2. Neutralize formal charges
    uncharger = rdMolStandardize.Uncharger()
    mol_uncharged = uncharger.uncharge(mol_largest)
    standardized_smiles = Chem.MolToSmiles(mol_uncharged, isomericSmiles=True)
    if standardized_smiles != desalted_smiles:
        changes.append("uncharged: neutralized formal charges")

    # 3. Canonical tautomer
    taut_enum = rdMolStandardize.TautomerEnumerator()
    mol_taut = taut_enum.Canonicalize(mol_uncharged)
    tautomer_smiles = Chem.MolToSmiles(mol_taut, isomericSmiles=True)
    if tautomer_smiles != standardized_smiles:
        changes.append("tautomer: canonicalized to preferred tautomer")

    # 4. pH-aware protonation / deprotonation
    mol_prot, n_prot, n_deprot = _protonate_mol_for_ph(mol_taut, ph_val)
    protonated_smiles = Chem.MolToSmiles(mol_prot, isomericSmiles=True)
    formal_charge = int(Chem.GetFormalCharge(mol_prot))
    if n_prot > 0:
        changes.append(f"protonated {n_prot} aliphatic amine(s) at pH {ph_val:g}")
    if n_deprot > 0:
        changes.append(f"deprotonated {n_deprot} acidic group(s) at pH {ph_val:g}")

    # 5. Optional stereoisomer enumeration (on neutral canonical tautomer to avoid N-inversion artifacts)
    stereoisomers: list[str] = []
    if enumerate_stereoisomers:
        opts = EnumerateStereoisomers.StereoEnumerationOptions(
            tryEmbedding=False,
            unique=True,
            maxIsomers=clamped_isomers,
        )
        seen: set[str] = set()
        for iso in EnumerateStereoisomers.EnumerateStereoisomers(mol_taut, options=opts):
            iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
            if iso_smi not in seen:
                seen.add(iso_smi)
                stereoisomers.append(iso_smi)
            if len(stereoisomers) >= clamped_isomers:
                break
        if len(stereoisomers) > 1:
            changes.append(f"stereoisomers: enumerated {len(stereoisomers)} isomer(s)")

    return {
        "input_smiles": raw_smiles,
        "standardized_smiles": standardized_smiles,
        "tautomer_smiles": tautomer_smiles,
        "protonated_smiles": protonated_smiles,
        "formal_charge_ph74": formal_charge,
        "ph": ph_val,
        "stereoisomers": stereoisomers,
        "changes": changes,
    }


def _load_receptor_pdb(pdb_id: str | None, pdb_content: str | None) -> tuple[str, str]:
    """Resolve PDB text and identifier from pdb_content or local DATA_TARGETS_DIR."""
    if pdb_content and pdb_content.strip():
        resolved_id = (pdb_id or "CUSTOM").strip().upper() or "CUSTOM"
        return resolved_id, pdb_content

    raw_id = (pdb_id or "").strip()
    if (
        not raw_id
        or ".." in raw_id
        or "/" in raw_id
        or "\\" in raw_id
        or "\x00" in raw_id
        or not _SAFE_TARGET_ID_RE.fullmatch(raw_id)
    ):
        raise ValueError(f"Invalid or missing pdb_id: {pdb_id!r}")

    clean_id = raw_id.upper()
    targets_root = DATA_TARGETS_DIR.resolve()
    pdb_path: Path = (targets_root / f"{clean_id}.pdb").resolve()
    if pdb_path.parent != targets_root:
        raise ValueError(f"Unsafe pdb_id path: {pdb_id!r}")
    if not pdb_path.is_file():
        exact_path = (targets_root / f"{raw_id}.pdb").resolve()
        if exact_path.parent == targets_root and exact_path.is_file():
            pdb_path = exact_path
        else:
            raise ValueError(f"PDB structure '{clean_id}' not found in {DATA_TARGETS_DIR}")

    return clean_id, pdb_path.read_text(encoding="utf-8", errors="replace")


def _extract_pdb_element(ln: str, aname: str) -> str:
    elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
    if elem:
        return elem
    return "".join(ch for ch in aname if ch.isalpha())[:2].upper()


def _parse_pdb_coords(ln: str) -> tuple[float, float, float] | None:
    """Parse XYZ coordinates from standard PDB fixed columns with whitespace fallback."""
    try:
        return float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
    except ValueError:
        tokens = ln[27:60].split()
        if len(tokens) >= 3:
            try:
                return float(tokens[0]), float(tokens[1]), float(tokens[2])
            except ValueError:
                return None
        return None


def prepare_receptor(
    pdb_id: str | None = None,
    pdb_content: str | None = None,
    chains: list[str] | None = None,
    keep_metals: bool = True,
    keep_waters_within_a: float = 0.0,
    remove_ligands: bool = True,
) -> dict[str, Any]:
    """Inspect and clean a receptor PDB by chain, metal ions, crystallographic waters, and ligands."""
    if (
        not isinstance(keep_waters_within_a, (int, float))
        or not math.isfinite(float(keep_waters_within_a))
        or float(keep_waters_within_a) < 0.0
    ):
        raise ValueError(
            f"keep_waters_within_a must be a non-negative finite number (got {keep_waters_within_a!r})"
        )

    water_cutoff = float(keep_waters_within_a)
    resolved_id, raw_text = _load_receptor_pdb(pdb_id, pdb_content)

    available_chains_set: set[str] = set()
    detected_metals_set: set[str] = set()
    detected_ligands_set: set[str] = set()
    water_res_ids: set[tuple[str, str, str]] = set()

    parsed_records: list[dict[str, Any]] = []
    for ln in raw_text.splitlines():
        if ln.startswith("ENDMDL") and parsed_records:
            break
        if not ln.startswith(("ATOM", "HETATM")) or len(ln) < 54:
            continue

        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue

        coords = _parse_pdb_coords(ln)
        if coords is None:
            continue
        x, y, z = coords

        rec_type = "ATOM" if ln.startswith("ATOM") else "HETATM"
        aname = ln[12:16].strip()
        resn = ln[17:20].strip().upper()
        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        _, _, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
        elem = _extract_pdb_element(ln, aname)

        if rec_type == "ATOM":
            available_chains_set.add(chain)
            kind = "protein"
        elif resn in _WATER_RESNAMES:
            water_res_ids.add((chain, resn, resi_full))
            kind = "water"
        elif resn in _METAL_RESNAMES or (elem in _METAL_ELEMENTS and resn == elem):
            detected_metals_set.add(resn)
            kind = "metal"
        else:
            detected_ligands_set.add(resn)
            kind = "ligand"

        parsed_records.append({
            "kind": kind,
            "chain": chain,
            "resn": resn,
            "res_key": (chain, resn, resi_full),
            "elem": elem,
            "coord": (x, y, z),
            "line": ln,
        })

    available_chains = sorted(available_chains_set)
    if not available_chains:
        raise ValueError(f"No valid protein ATOM records found in PDB '{resolved_id}'")

    if chains is not None:
        requested = [str(c).strip() for c in chains if str(c).strip()]
        kept_chains = [c for c in available_chains if c in set(requested)]
        if not kept_chains:
            raise ValueError(
                f"None of requested chains {requested} found in available chains {available_chains}"
            )
    else:
        kept_chains = list(available_chains)

    kept_chain_set = set(kept_chains)

    # Build cKDTree over kept protein heavy atoms when retaining proximal waters
    kept_water_keys: set[tuple[str, str, str]] = set()
    if water_cutoff > 0.0:
        protein_coords = [
            rec["coord"]
            for rec in parsed_records
            if rec["kind"] == "protein"
            and rec["chain"] in kept_chain_set
            and rec["elem"] not in ("H", "D")
        ]
        if protein_coords:
            tree = cKDTree(np.asarray(protein_coords, dtype=np.float64))
            water_records = [
                rec
                for rec in parsed_records
                if rec["kind"] == "water" and rec["elem"] not in ("H", "D")
            ]
            if water_records:
                w_coords = np.asarray([rec["coord"] for rec in water_records], dtype=np.float64)
                dists, _ = tree.query(w_coords, k=1)
                for rec, dist in zip(water_records, dists):
                    if float(dist) <= water_cutoff:
                        kept_water_keys.add(rec["res_key"])

    out_lines: list[str] = [f"REMARK   1 PREPARED RECEPTOR {resolved_id}"]
    kept_atom_count = 0
    for rec in parsed_records:
        kind = rec["kind"]
        keep_rec = False
        if kind == "protein":
            keep_rec = rec["chain"] in kept_chain_set
        elif kind == "metal":
            keep_rec = bool(keep_metals) and (rec["chain"] in kept_chain_set)
        elif kind == "ligand":
            keep_rec = (not remove_ligands) and (rec["chain"] in kept_chain_set)
        elif kind == "water":
            keep_rec = rec["res_key"] in kept_water_keys

        if keep_rec:
            out_lines.append(rec["line"])
            kept_atom_count += 1

    out_lines.append("END")
    cleaned_pdb = "\n".join(out_lines) + "\n"

    return {
        "pdb_id": resolved_id,
        "available_chains": available_chains,
        "kept_chains": kept_chains,
        "detected_metals": sorted(detected_metals_set),
        "detected_ligands": sorted(detected_ligands_set),
        "water_count_before": len(water_res_ids),
        "water_count_kept": len(kept_water_keys),
        "atom_count": kept_atom_count,
        "cleaned_pdb": cleaned_pdb,
    }


def smiles_to_svg(
    smiles: str,
    width: int = 240,
    height: int = 160,
    dark_mode: bool = True,
) -> str:
    """Render a 2D chemical structure SVG via RDKit MolDraw2DSVG with a thread-safe LRU cache."""
    raw_smiles = (smiles or "").strip()
    if not raw_smiles:
        raise ValueError("SMILES must be a non-empty string")
    if width <= 0 or height <= 0:
        raise ValueError(f"SVG dimensions must be positive (got width={width}, height={height})")

    w = _clamp_int(width, 64, 1200)
    h = _clamp_int(height, 64, 1200)
    dark = bool(dark_mode)
    cache_key = (raw_smiles, w, h, dark)

    with _SVG_CACHE_LOCK:
        cached = _SVG_CACHE.get(cache_key)
        if cached is not None:
            _SVG_CACHE.move_to_end(cache_key)
            return cached

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {raw_smiles}")

    mol_draw = Chem.Mol(mol)
    try:
        rdDepictor.SetPreferCoordGen(True)
    except Exception:
        pass
    rdDepictor.Compute2DCoords(mol_draw)

    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    dopts = drawer.drawOptions()
    if dark:
        if hasattr(rdMolDraw2D, "SetDarkMode"):
            rdMolDraw2D.SetDarkMode(dopts)
        dopts.clearBackground = False
    else:
        dopts.clearBackground = True
        dopts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))

    dopts.bondLineWidth = 1.6
    dopts.padding = 0.08

    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol_draw)
    drawer.FinishDrawing()
    svg = _XML_DECL_RE.sub("", drawer.GetDrawingText()).strip()

    with _SVG_CACHE_LOCK:
        _SVG_CACHE[cache_key] = svg
        _SVG_CACHE.move_to_end(cache_key)
        while len(_SVG_CACHE) > _SVG_CACHE_MAX_SIZE:
            _SVG_CACHE.popitem(last=False)

    return svg
