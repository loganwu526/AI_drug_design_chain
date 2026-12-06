"""Production receptor and ligand preparation pipeline for Uni-Dock GPU screening.

All heavy cheminformatics / structural packages (pdbfixer, meeko, dimorphite_dl,
nvmolkit, p2rank CLI) are lazily imported or probed at call time with clean
pure-RDKit / pure-Python fallbacks so Windows/CPU test environments work 100%.
"""

from __future__ import annotations

import csv
import io
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Lazy-cached optional module probes (never fail at module import)
_WATER_RESNAMES = frozenset({"HOH", "DOD", "WAT", "H2O", "SOL"})
_METAL_RESNAMES = frozenset({
    "MG", "ZN", "CA", "FE", "FE2", "MN", "NA", "K", "CU", "CU1", "CO", "NI",
    "CD", "HG", "PT", "AU", "AG", "BA", "SR", "LI", "CS", "RB", "AL", "GA",
})
_NUCLEOPHILIC_RESIDUES = frozenset({"CYS", "SER", "LYS"})

_BACKBONE_CHARGES: dict[str, float] = {
    "N": -0.20, "CA": 0.10, "C": 0.55, "O": -0.45, "OXT": -0.65,
}
_RESIDUE_SIDECHAIN_CHARGES: dict[tuple[str, str], float] = {
    ("SER", "CB"): 0.18, ("SER", "OG"): -0.18,
    ("THR", "CB"): 0.18, ("THR", "OG1"): -0.18,
    ("TYR", "CZ"): 0.18, ("TYR", "OH"): -0.18,
    ("CYS", "CB"): 0.08, ("CYS", "SG"): -0.08,
    ("ASP", "CG"): 0.40, ("ASP", "OD1"): -0.70, ("ASP", "OD2"): -0.70,
    ("GLU", "CD"): 0.40, ("GLU", "OE1"): -0.70, ("GLU", "OE2"): -0.70,
    ("LYS", "CE"): 0.35, ("LYS", "NZ"): 0.65,
    ("ARG", "NE"): 0.10, ("ARG", "CZ"): 0.30, ("ARG", "NH1"): 0.30, ("ARG", "NH2"): 0.30,
}


def _import_rdkit() -> tuple[Any, Any, Any, Any] | tuple[None, None, None, None]:
    try:
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import AllChem, rdMolDescriptors  # type: ignore
        from rdkit.Chem.MolStandardize import rdMolStandardize  # type: ignore

        return Chem, AllChem, rdMolDescriptors, rdMolStandardize
    except Exception:
        return None, None, None, None


def _import_pdbfixer() -> tuple[Any, Any] | tuple[None, None]:
    try:
        from openmm.app import PDBFile  # type: ignore
        from pdbfixer import PDBFixer  # type: ignore

        return PDBFixer, PDBFile
    except Exception:
        return None, None


def _import_meeko() -> tuple[Any, Any] | tuple[None, None]:
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore

        return MoleculePreparation, PDBQTWriterLegacy
    except Exception:
        return None, None


def _import_dimorphite() -> Any | None:
    try:
        import dimorphite_dl  # type: ignore

        return dimorphite_dl
    except Exception:
        return None


def _import_nvmolkit() -> Any | None:
    try:
        import nvmolkit  # type: ignore

        return nvmolkit
    except Exception:
        return None


def _find_p2rank_cli() -> str | None:
    return shutil.which("prank") or shutil.which("p2rank")


def probe_prep_capabilities() -> dict[str, Any]:
    """Report availability of optional receptor/ligand preparation backends."""
    Chem, _, _, _ = _import_rdkit()
    PDBFixer, _ = _import_pdbfixer()
    MoleculePreparation, _ = _import_meeko()
    return {
        "rdkit_available": Chem is not None,
        "pdbfixer_available": PDBFixer is not None,
        "meeko_available": MoleculePreparation is not None,
        "dimorphite_dl_available": _import_dimorphite() is not None,
        "nvmolkit_available": _import_nvmolkit() is not None,
        "p2rank_cli_available": _find_p2rank_cli() is not None,
    }


def _parse_resi_parts(resi_raw: str, icode_raw: str = "") -> tuple[int, str, str]:
    resi_clean = resi_raw.strip()
    icode = icode_raw.strip()
    m = re.match(r"^(-?\d+)([A-Za-z]?)$", resi_clean)
    if m:
        num = int(m.group(1))
        if not icode and m.group(2):
            icode = m.group(2)
    else:
        digits = re.search(r"-?\d+", resi_clean)
        num = int(digits.group(0)) if digits else 0
    return num, icode[:1], f"{resi_clean}{icode}"


def _format_pdb_atom_name(aname: str) -> str:
    clean = aname[:4]
    return f" {clean:<3s}" if len(clean) < 4 else f"{clean:<4s}"


def _receptor_autodock_type(atom_name: str, res_name: str, elem: str) -> str:
    if elem == "C":
        if res_name in ("PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP") and atom_name not in ("CA", "C", "CB"):
            return "A"
        return "C"
    if elem == "N":
        if res_name in ("HIS", "HID", "HIE") and atom_name in ("ND1", "NE2"):
            return "NA"
        return "N"
    if elem == "O":
        return "OA"
    if elem == "S":
        return "SA" if atom_name == "SG" else "S"
    return (elem or "C")[:2]


def _clean_pdb_pure_python(
    pdb_content: str,
    chains: list[str] | None = None,
    keep_metals: bool = True,
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Filter PDB ATOM records by chain, remove waters/ligands, and extract atom metadata."""
    requested_chains = {str(c).strip() for c in (chains or []) if str(c).strip()}
    available_chains: set[str] = set()
    records: list[dict[str, Any]] = []

    for ln in pdb_content.splitlines():
        if ln.startswith("ENDMDL") and records:
            break
        if not ln.startswith(("ATOM", "HETATM")) or len(ln) < 54:
            continue
        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue

        rec_type = "ATOM" if ln.startswith("ATOM") else "HETATM"
        aname = ln[12:16].strip()
        resn = ln[17:20].strip().upper()
        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not elem:
            elem = "".join(ch for ch in aname if ch.isalpha())[:2].upper()
        if elem in ("H", "D") or aname.startswith("H"):
            continue

        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        if rec_type == "ATOM":
            available_chains.add(chain)
            kind = "protein"
        elif resn in _WATER_RESNAMES:
            kind = "water"
        elif resn in _METAL_RESNAMES:
            kind = "metal"
        else:
            kind = "ligand"

        if kind == "water" or kind == "ligand":
            continue
        if kind == "metal" and not keep_metals:
            continue

        resi_num, icode, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
        records.append({
            "kind": kind,
            "aname": aname,
            "resn": resn,
            "chain": chain,
            "resi": resi_full,
            "resi_num": resi_num,
            "icode": icode,
            "res_label": f"{chain}:{resn}{resi_full}",
            "x": x,
            "y": y,
            "z": z,
            "elem": elem[:2] or "C",
            "line": ln,
        })

    if not available_chains:
        raise ValueError("No valid protein ATOM records found in pdb_content.")

    if requested_chains:
        kept_chains = sorted(ch for ch in available_chains if ch in requested_chains)
        if not kept_chains:
            raise ValueError(
                f"None of requested chains {sorted(requested_chains)} found in available chains {sorted(available_chains)}"
            )
    else:
        kept_chains = sorted(available_chains)

    kept_set = set(kept_chains)
    filtered = [r for r in records if r["chain"] in kept_set]
    cleaned_lines = ["REMARK   1 PREPARED RECEPTOR FOR UNIDOCK"]
    cleaned_lines.extend(r["line"] for r in filtered)
    cleaned_lines.append("END")
    return "\n".join(cleaned_lines) + "\n", kept_chains, filtered


def _pdb_atoms_to_pdbqt(atoms: list[dict[str, Any]]) -> str:
    """Convert cleaned receptor atom records to AutoDock/Uni-Dock PDBQT text."""
    lines: list[str] = []
    for serial, atom in enumerate(atoms, start=1):
        aname = atom["aname"]
        resn = atom["resn"]
        chain = atom["chain"]
        resi_int = int(atom["resi_num"])
        icode_col = atom["icode"] or " "
        x, y, z = atom["x"], atom["y"], atom["z"]
        elem = atom["elem"][:1] if len(atom["elem"]) > 1 and atom["elem"] not in ("MG", "ZN", "CA", "FE", "MN", "CL", "BR") else atom["elem"]
        chg = _BACKBONE_CHARGES.get(aname, _RESIDUE_SIDECHAIN_CHARGES.get((resn, aname), 0.0))
        ad_type = _receptor_autodock_type(aname, resn, elem)
        name_col = _format_pdb_atom_name(aname)
        lines.append(
            f"ATOM  {serial:5d} {name_col} {resn:>3s} {chain}{resi_int:4d}{icode_col}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    {chg:6.3f} {ad_type:<2s}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _run_p2rank_cli(p2rank_bin: str, pdb_text: str) -> list[dict[str, Any]]:
    """Invoke P2Rank CLI when installed in container and parse predictions CSV."""
    pockets: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="p2rank_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        pdb_file = tmp_path / "receptor.pdb"
        out_dir = tmp_path / "out"
        pdb_file.write_text(pdb_text, encoding="utf-8")
        proc = subprocess.run(
            [p2rank_bin, "predict", "-f", str(pdb_file), "-o", str(out_dir)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if proc.returncode != 0:
            return []
        csv_files = list(out_dir.glob("*_predictions.csv"))
        if not csv_files:
            return []
        with csv_files[0].open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                clean_row = {k.strip(): (v.strip() if v is not None else "") for k, v in row.items() if k}
                try:
                    cx = float(clean_row["center_x"])
                    cy = float(clean_row["center_y"])
                    cz = float(clean_row["center_z"])
                except (KeyError, ValueError):
                    continue
                score = float(clean_row.get("probability") or clean_row.get("score") or 0.75)
                if score > 1.0:
                    score = min(0.99, score / 20.0)
                raw_res = clean_row.get("residue_ids", "")
                residues = [r.strip().upper() for r in re.split(r"[\s,;]+", raw_res) if r.strip()]
                pockets.append({
                    "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
                    "box_size": [22.0, 22.0, 22.0],
                    "druggability_score": round(min(1.0, max(0.0, score)), 4),
                    "residues": residues,
                })
    return pockets


def _detect_ligsite_pockets(pdb_text: str, atoms: list[dict[str, Any]], top_k: int = 5) -> tuple[list[dict[str, Any]], bool]:
    """Detect binding pockets via docking-studio LIGSITE engine or geometric fallback."""
    if len(atoms) >= 10:
        docking_studio_root = Path(__file__).resolve().parents[2] / "services" / "docking-studio"
        if docking_studio_root.is_dir():
            ds_str = str(docking_studio_root)
            if ds_str not in sys.path:
                sys.path.insert(0, ds_str)
            try:
                from modules.pocket_detection import detect_binding_pockets  # type: ignore

                pockets = detect_binding_pockets(pdb_content=pdb_text, top_k=top_k)
                if pockets:
                    return pockets, True
            except Exception:
                pass

    # Deterministic geometric fallback for minimal PDB snippets or missing scipy
    xs = [a["x"] for a in atoms]
    ys = [a["y"] for a in atoms]
    zs = [a["z"] for a in atoms]
    cx = round(sum(xs) / len(xs), 3)
    cy = round(sum(ys) / len(ys), 3)
    cz = round(sum(zs) / len(zs), 3)
    residues = list(dict.fromkeys(a["res_label"] for a in atoms))
    nucs = [
        a["res_label"]
        for a in atoms
        if a["resn"] in _NUCLEOPHILIC_RESIDUES
    ]
    nucs = list(dict.fromkeys(nucs))
    return [
        {
            "pocket_id": "LIGSITE-1",
            "center": [cx, cy, cz],
            "box_size": [22.0, 22.0, 22.0],
            "druggability_score": 0.72,
            "nucleophilic_residues": nucs,
            "residues": residues,
        }
    ], False


def _merge_consensus_pockets(
    p2rank_pockets: list[dict[str, Any]],
    ligsite_pockets: list[dict[str, Any]],
    pocket_center: tuple[float, float, float] | list[float] | None = None,
) -> list[dict[str, Any]]:
    """Combine P2Rank and LIGSITE pockets into consensus pocket dicts."""
    merged: list[dict[str, Any]] = []
    try:
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from libs.adapters.adapter3_structure_docking import compute_consensus_pockets  # type: ignore

        cp_list = compute_consensus_pockets(p2rank_pockets, ligsite_pockets)
        merged = [cp.model_dump() for cp in cp_list]
    except Exception:
        source = p2rank_pockets or ligsite_pockets
        for idx, p in enumerate(source, start=1):
            c = p.get("center", [0.0, 0.0, 0.0])
            b = p.get("box_size", [22.0, 22.0, 22.0])
            res = [str(r).upper() for r in (p.get("residues") or [])]
            nucs = list(p.get("nucleophilic_residues") or [r for r in res if any(n in r for n in _NUCLEOPHILIC_RESIDUES)])
            merged.append({
                "pocket_id": f"CONSENSUS-{idx}",
                "center": [round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)],
                "box_size": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2)],
                "consensus_score": round(float(p.get("druggability_score") or 0.72), 4),
                "nucleophilic_residues": nucs,
                "residues": res,
            })

    if pocket_center is not None and len(pocket_center) == 3:
        explicit = [
            round(float(pocket_center[0]), 3),
            round(float(pocket_center[1]), 3),
            round(float(pocket_center[2]), 3),
        ]
        # Inherit nucleophilic residues from the closest detected pocket if within 10 A
        best_nucs: list[str] = []
        best_res: list[str] = []
        best_dist = float("inf")
        for pk in merged:
            pc = pk.get("center", [0.0, 0.0, 0.0])
            dist = math.sqrt(sum((explicit[i] - float(pc[i])) ** 2 for i in range(3)))
            if dist < best_dist:
                best_dist = dist
                best_nucs = list(pk.get("nucleophilic_residues") or [])
                best_res = list(pk.get("residues") or [])
        explicit_pocket = {
            "pocket_id": "CONSENSUS-EXPLICIT",
            "center": explicit,
            "box_size": [22.0, 22.0, 22.0],
            "consensus_score": 0.95,
            "nucleophilic_residues": best_nucs if best_dist <= 12.0 else [],
            "residues": best_res if best_dist <= 12.0 else [],
        }
        merged = [explicit_pocket] + merged

    return merged


def prepare_receptor_for_unidock(
    pdb_content: str,
    chains: list[str] | None = None,
    pocket_center: tuple[float, float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Prepare a receptor PDB for Uni-Dock docking.

    Prioritizes lazy-imported ``pdbfixer.PDBFixer``, ``meeko.MoleculePreparation``,
    and ``p2rank`` CLI when available; gracefully falls back to pure Python/RDKit
    receptor cleaning, united-atom PDBQT conversion, and LIGSITE cavity consensus.
    """
    if not pdb_content or not pdb_content.strip():
        raise ValueError("pdb_content must be a non-empty PDB string.")

    cleaned_pdb, kept_chains, parsed_atoms = _clean_pdb_pure_python(pdb_content, chains=chains)
    receptor_backend = "python_rdkit_clean"
    pdbfixer_used = False

    PDBFixer, PDBFile = _import_pdbfixer()
    if PDBFixer is not None and PDBFile is not None:
        try:
            fixer = PDBFixer(pdbfile=io.StringIO(cleaned_pdb))
            fixer.findMissingResidues()
            fixer.findNonstandardResidues()
            fixer.replaceNonstandardResidues()
            fixer.removeHeterogens(keepWater=False)
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()
            fixer.addMissingHydrogens(7.4)
            fixed_buf = io.StringIO()
            PDBFile.writeFile(fixer.topology, fixer.positions, fixed_buf)
            fixed_text = fixed_buf.getvalue()
            if "ATOM" in fixed_text:
                cleaned_pdb = fixed_text
                _, kept_chains, parsed_atoms = _clean_pdb_pure_python(cleaned_pdb, chains=kept_chains)
                receptor_backend = "pdbfixer"
                pdbfixer_used = True
        except Exception:
            pass

    pdbqt_backend = "python_autodock_pdbqt"
    receptor_pdbqt = ""
    meeko_used = False

    Chem, _, _, _ = _import_rdkit()
    MoleculePreparation, PDBQTWriterLegacy = _import_meeko()
    if Chem is not None and MoleculePreparation is not None and PDBQTWriterLegacy is not None:
        try:
            rec_mol = Chem.MolFromPDBBlock(cleaned_pdb, removeHs=False, sanitize=False)
            if rec_mol is not None:
                prep = MoleculePreparation()
                setups = prep.prepare(rec_mol)
                if setups:
                    pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(setups[0])
                    if is_ok and pdbqt_str.strip():
                        receptor_pdbqt = pdbqt_str
                        pdbqt_backend = "meeko"
                        meeko_used = True
        except Exception:
            receptor_pdbqt = ""

    if not receptor_pdbqt:
        receptor_pdbqt = _pdb_atoms_to_pdbqt(parsed_atoms)

    p2rank_pockets: list[dict[str, Any]] = []
    p2rank_used = False
    p2rank_bin = _find_p2rank_cli()
    if p2rank_bin:
        try:
            p2rank_pockets = _run_p2rank_cli(p2rank_bin, cleaned_pdb)
            p2rank_used = len(p2rank_pockets) > 0
        except Exception:
            p2rank_pockets = []

    ligsite_pockets, ligsite_used = _detect_ligsite_pockets(cleaned_pdb, parsed_atoms, top_k=5)
    consensus_pockets = _merge_consensus_pockets(
        p2rank_pockets=p2rank_pockets,
        ligsite_pockets=ligsite_pockets,
        pocket_center=pocket_center,
    )

    return {
        "cleaned_pdb": cleaned_pdb,
        "receptor_pdbqt": receptor_pdbqt,
        "consensus_pockets": consensus_pockets,
        "kept_chains": kept_chains,
        "atom_count": len(parsed_atoms),
        "prep_backend": f"{receptor_backend}+{pdbqt_backend}",
        "backends": {
            "pdbfixer": pdbfixer_used,
            "meeko": meeko_used,
            "p2rank": p2rank_used,
            "ligsite": ligsite_used,
        },
    }


def _protonate_rdkit_rules(Chem: Any, mol: Any, ph: float) -> tuple[Any, str]:
    """Built-in RDKit SMARTS rule-based pH 7.4 protonation (aliphatic amines + carboxylic/sulfonic acids)."""
    amine_pat = Chem.MolFromSmarts(
        "[NX3;+0;H2,H1,H0;!$(NC=[O,S,N]);!$(NS=O);!$(NP=O);!$(N-[a]);!$([n]);!$(N=[*]);!$(N#[*]);!$(N-[O,N,F,Cl,Br,I])]"
    )
    acid_pat = Chem.MolFromSmarts("[OX2H1;$(O-[CX3](=O)[#6,#1])]")
    sulf_pat = Chem.MolFromSmarts("[OX2H1;$(O-[SX4](=O)(=O)[#6])]")

    rw = Chem.RWMol(mol)
    if ph <= 9.5 and amine_pat is not None:
        for match in mol.GetSubstructMatches(amine_pat):
            atom = rw.GetAtomWithIdx(match[0])
            if atom.GetFormalCharge() == 0:
                atom.SetFormalCharge(1)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)
    if ph >= 4.5 and acid_pat is not None:
        for match in mol.GetSubstructMatches(acid_pat):
            atom = rw.GetAtomWithIdx(match[0])
            if atom.GetFormalCharge() == 0:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)
    if ph >= 2.0 and sulf_pat is not None:
        for match in mol.GetSubstructMatches(sulf_pat):
            atom = rw.GetAtomWithIdx(match[0])
            if atom.GetFormalCharge() == 0:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out, Chem.MolToSmiles(out, isomericSmiles=True)


def _protonate_with_dimorphite(dimorphite_mod: Any, smiles: str, ph: float) -> str | None:
    """Safely invoke dimorphite_dl across v1/v2 APIs if installed."""
    try:
        if hasattr(dimorphite_mod, "protonate_smiles"):
            variants = dimorphite_mod.protonate_smiles(
                smiles,
                ph_min=max(0.0, ph - 0.3),
                ph_max=min(14.0, ph + 0.3),
                max_variants=8,
            )
            if variants:
                return str(variants[0]).strip()
        if hasattr(dimorphite_mod, "DimorphiteDL"):
            runner = dimorphite_mod.DimorphiteDL(
                min_ph=max(0.0, ph - 0.3),
                max_ph=min(14.0, ph + 0.3),
                max_variants=8,
            )
            variants = runner.protonate(smiles)
            if variants:
                return str(variants[0]).strip()
    except Exception:
        return None
    return None


def _generate_3d_sdf(Chem: Any, AllChem: Any, mol: Any, seed: int) -> tuple[str, str]:
    """Generate 3D SDF block via nvmolkit GPU (when available) or RDKit ETKDGv3."""
    mol_h = Chem.AddHs(mol)
    nvmolkit = _import_nvmolkit()
    if nvmolkit is not None:
        try:
            # Support nvmolkit conformer embedding API when CUDA GPU is present
            if hasattr(nvmolkit, "embedMolecules"):
                nvmolkit.embedMolecules([mol_h])
                if mol_h.GetNumConformers() > 0:
                    return Chem.MolToMolBlock(mol_h) + "$$$$\n", "nvmolkit"
        except Exception:
            pass

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0 or mol_h.GetNumConformers() == 0:
        return "", "rdkit_no_3d"

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass
    return Chem.MolToMolBlock(mol_h) + "$$$$\n", "rdkit_etkdgv3"


def prepare_ligands_for_unidock(
    candidates: list[dict[str, Any] | str],
    ph: float = 7.4,
) -> list[dict[str, Any]]:
    """Standardize, desalt, protonate at pH 7.4, and embed 3D conformers for ligands."""
    if not isinstance(ph, (int, float)) or not math.isfinite(float(ph)) or not (0.0 <= float(ph) <= 14.0):
        raise ValueError(f"pH must be between 0.0 and 14.0 (got {ph!r})")
    ph_val = float(ph)

    Chem, AllChem, _, rdMolStandardize = _import_rdkit()
    dimorphite_mod = _import_dimorphite()
    prepared: list[dict[str, Any]] = []

    for idx, raw_item in enumerate(candidates or []):
        if isinstance(raw_item, str):
            mol_id = f"LIG-{idx + 1}"
            raw_smiles = raw_item.strip()
        else:
            mol_id = str(raw_item.get("mol_id") or f"LIG-{idx + 1}")
            raw_smiles = str(
                raw_item.get("smiles")
                or raw_item.get("canonical_smiles")
                or raw_item.get("ligand_smiles")
                or ""
            ).strip()

        if not raw_smiles:
            continue

        if Chem is None:
            prepared.append({
                "mol_id": mol_id,
                "canonical_smiles": raw_smiles,
                "protonated_smiles_ph74": raw_smiles,
                "sdf_block": "",
                "prep_backend": "python_fallback_no_rdkit",
            })
            continue

        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            prepared.append({
                "mol_id": mol_id,
                "canonical_smiles": raw_smiles,
                "protonated_smiles_ph74": raw_smiles,
                "sdf_block": "",
                "prep_backend": "invalid_smiles_fallback",
            })
            continue

        # 1. Desalt, neutralize, and canonicalize tautomer
        mol_largest = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol_uncharged = rdMolStandardize.Uncharger().uncharge(mol_largest)
        mol_canon = rdMolStandardize.TautomerEnumerator().Canonicalize(mol_uncharged)
        canonical_smiles = Chem.MolToSmiles(mol_canon, isomericSmiles=True)

        # 2. pH 7.4 protonation: dimorphite_dl if installed, else built-in RDKit rules
        prot_backend = "rdkit_ph74_rules"
        prot_mol = None
        prot_smiles = canonical_smiles
        if dimorphite_mod is not None:
            dim_smi = _protonate_with_dimorphite(dimorphite_mod, canonical_smiles, ph_val)
            if dim_smi:
                candidate_mol = Chem.MolFromSmiles(dim_smi)
                if candidate_mol is not None:
                    prot_mol = candidate_mol
                    prot_smiles = Chem.MolToSmiles(candidate_mol, isomericSmiles=True)
                    prot_backend = "dimorphite_dl"

        if prot_mol is None:
            try:
                prot_mol, prot_smiles = _protonate_rdkit_rules(Chem, mol_canon, ph_val)
            except Exception:
                prot_mol = mol_canon
                prot_smiles = canonical_smiles

        # 3. 3D conformer generation: nvmolkit GPU if available, else RDKit ETKDGv3
        sdf_block, conf_backend = _generate_3d_sdf(Chem, AllChem, prot_mol, seed=42 + idx)

        prepared.append({
            "mol_id": mol_id,
            "canonical_smiles": canonical_smiles,
            "protonated_smiles_ph74": prot_smiles,
            "sdf_block": sdf_block,
            "prep_backend": f"{prot_backend}+{conf_backend}",
        })

    return prepared
