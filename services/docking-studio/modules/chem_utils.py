"""Real RDKit cheminformatics, crystal PDB pocket extraction, and AutoDock PDBQT preparation."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, QED, rdFingerprintGenerator, rdMolDescriptors

DATA_TARGETS_DIR = Path(__file__).resolve().parent.parent / "data" / "targets"
DATA_WORK_DIR = Path(__file__).resolve().parent.parent / "data" / "work"

SOLVENT_AND_COFACTORS = {
    "HOH", "DOD", "SO4", "PO4", "EDO", "GOL", "DMS", "ACT", "PEG", "PGE",
    "CL", "NA", "MG", "ZN", "CA", "K", "MN", "FE", "BR", "IOD", "FMT",
    "GDP", "GTP", "GNP", "GCP", "ATP", "ADP", "AMP", "MPD", "TRS", "MES",
}

# Warhead name, SMARTS pattern, reactive atom index inside pattern, covalent reaction stabilization (kcal/mol)
WARHEAD_SMARTS: list[tuple[str, str, int, float]] = [
    ("Cyanoacrylamide", "[#7]#[#6]-[#6](=[#6])-[#6](=O)-[#7]", 3, -2.15),
    ("Acrylamide", "[CX3;H2,H1]=[CX3]-C(=O)-[NX3]", 0, -2.35),
    ("Propiolamide", "[CX2]#[CX2]-C(=O)-[NX3]", 0, -2.10),
    ("Chloroacetamide", "[Cl]-[CH2]-C(=O)-[N]", 1, -2.50),
    ("Vinyl sulfone", "[CX3;H2,H1]=[CX3]-S(=O)(=O)", 0, -2.20),
    ("Sulfonyl fluoride", "[F]-S(=O)(=O)", 1, -2.05),
    ("Epoxide", "[C]1-O-[C]1", 0, -1.95),
    ("Boronic acid", "[B]([OX2H])[OX2H]", 0, -1.80),
    ("Nitrile", "[CX2;!$(C-[c])]#[NX1]", 0, -1.35),
]

_COMPILED_WARHEADS: list[tuple[str, Chem.Mol, int, float]] = [
    (name, pat, pat_idx, bonus)
    for name, smarts, pat_idx, bonus in WARHEAD_SMARTS
    if (pat := Chem.MolFromSmarts(smarts)) is not None
]

_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Pre-build PAINS + BRENK RDKit filter catalog
_FILTER_PARAMS = FilterCatalog.FilterCatalogParams()
_FILTER_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_FILTER_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_MEDCHEM_CATALOG = FilterCatalog.FilterCatalog(_FILTER_PARAMS)

# Balanced united-atom partial charges (preserved as atom-name dict for downstream compatibility)
AMINO_CHARGES: dict[str, float] = {
    "N": -0.20, "CA": 0.10, "C": 0.55, "O": -0.45, "OXT": -0.65,
    "CB": 0.08, "CG": 0.25, "CD": 0.25, "CE": 0.25, "CZ": 0.25,
    "SG": -0.08, "OG": -0.18, "OG1": -0.18, "OH": -0.18,
    "NZ": 0.65, "NE": 0.10, "NH1": 0.30, "NH2": 0.30,
    "NE1": 0.05, "NE2": 0.00, "ND1": -0.10, "ND2": 0.10,
    "OD1": -0.45, "OD2": -0.55, "OE1": -0.45, "OE2": -0.55,
    "SD": -0.10,
}

# Residue-specific united-atom partial charges keeping neutral sidechains exact at 0.0 and ionized at +/-1.0
_RESIDUE_SIDECHAIN_CHARGES: dict[tuple[str, str], float] = {
    # Neutral polar residues (sidechain sum = 0.0)
    ("SER", "CB"): 0.18, ("SER", "OG"): -0.18,
    ("THR", "CB"): 0.18, ("THR", "OG1"): -0.18,
    ("TYR", "CZ"): 0.18, ("TYR", "OH"): -0.18,
    ("CYS", "CB"): 0.08, ("CYS", "SG"): -0.08,
    ("MET", "CG"): 0.05, ("MET", "SD"): -0.10, ("MET", "CE"): 0.05,
    ("ASN", "CG"): 0.35, ("ASN", "OD1"): -0.45, ("ASN", "ND2"): 0.10,
    ("GLN", "CD"): 0.35, ("GLN", "OE1"): -0.45, ("GLN", "NE2"): 0.10,
    ("HIS", "CG"): 0.05, ("HIS", "ND1"): -0.15, ("HIS", "CE1"): 0.20, ("HIS", "NE2"): -0.15, ("HIS", "CD2"): 0.05,
    ("HID", "CG"): 0.05, ("HID", "ND1"): 0.05, ("HID", "CE1"): 0.15, ("HID", "NE2"): -0.30, ("HID", "CD2"): 0.05,
    ("HIE", "CG"): 0.05, ("HIE", "ND1"): -0.30, ("HIE", "CE1"): 0.15, ("HIE", "NE2"): 0.05, ("HIE", "CD2"): 0.05,
    ("TRP", "CD1"): 0.05, ("TRP", "NE1"): 0.05, ("TRP", "CE2"): -0.10,
    # Charged acidic residues (sidechain sum = -1.0)
    ("ASP", "CG"): 0.40, ("ASP", "OD1"): -0.70, ("ASP", "OD2"): -0.70,
    ("GLU", "CD"): 0.40, ("GLU", "OE1"): -0.70, ("GLU", "OE2"): -0.70,
    # Charged basic residues (sidechain sum = +1.0)
    ("LYS", "CE"): 0.35, ("LYS", "NZ"): 0.65,
    ("ARG", "NE"): 0.10, ("ARG", "CZ"): 0.30, ("ARG", "NH1"): 0.30, ("ARG", "NH2"): 0.30,
    ("HIP", "CG"): 0.15, ("HIP", "ND1"): 0.25, ("HIP", "CE1"): 0.25, ("HIP", "NE2"): 0.25, ("HIP", "CD2"): 0.10,
}

_BACKBONE_CHARGES: dict[str, float] = {
    "N": -0.20, "CA": 0.10, "C": 0.55, "O": -0.45, "OXT": -0.65,
}

ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "P": 30.974, "S": 32.06, "Cl": 35.45, "Br": 79.904, "I": 126.904,
}

_NUCLEOPHILIC_ATOM_NAMES = ("SG", "OG", "OG1", "OH", "NZ")
_POCKET_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_POCKET_CACHE_LOCK = threading.Lock()


def _get_receptor_atom_charge(res_name: str, atom_name: str) -> float:
    """Return balanced residue-aware united-atom partial charge."""
    if atom_name in _BACKBONE_CHARGES:
        return _BACKBONE_CHARGES[atom_name]
    return _RESIDUE_SIDECHAIN_CHARGES.get((res_name, atom_name), 0.0)


def _format_pdb_atom_name(aname: str) -> str:
    """Format a PDB/PDBQT 4-char atom name field (1-3 chars start at col 14; 4 chars at col 13)."""
    clean = aname[:4]
    return f" {clean:<3s}" if len(clean) < 4 else f"{clean:<4s}"


def _parse_resi_parts(resi_raw: str, icode_raw: str = "") -> tuple[int, str, str]:
    """Parse PDB residue sequence number and insertion code safely even for non-numeric IDs."""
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
    full_id = f"{resi_clean}{icode}"
    return num, icode[:1], full_id


def detect_covalent_warhead_mol(mol: Chem.Mol) -> tuple[str | None, float]:
    """Detect reactive electrophilic covalent warhead on a pre-parsed RDKit Mol."""
    if mol is None:
        return None, 0.0
    for name, pat, _, bonus in _COMPILED_WARHEADS:
        if mol.HasSubstructMatch(pat):
            return name, bonus
    return None, 0.0


def detect_covalent_warhead(smiles: str) -> tuple[str | None, float]:
    """Detect reactive electrophilic covalent warhead using precompiled RDKit SMARTS."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, 0.0
    return detect_covalent_warhead_mol(mol)


def find_warhead_reactive_atom(mol: Chem.Mol) -> tuple[str | None, int | None, float]:
    """Return (warhead_name, heavy_atom_idx, reaction_bonus) for the electrophilic center."""
    if mol is None:
        return None, None, 0.0
    for name, pat, pat_idx, bonus in _COMPILED_WARHEADS:
        matches = mol.GetSubstructMatches(pat)
        if matches:
            return name, int(matches[0][pat_idx]), bonus
    return None, None, 0.0


def compute_descriptors_from_mol(mol: Chem.Mol) -> dict[str, Any]:
    """Compute real physicochemical and topological RDKit descriptors from a parsed Mol."""
    return {
        "valid": True,
        "smiles_canonical": Chem.MolToSmiles(mol),
        "mw": round(float(Descriptors.MolWt(mol)), 3),
        "logp": round(float(Crippen.MolLogP(mol)), 4),
        "mol_mr": round(float(Crippen.MolMR(mol)), 3),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "labute_asa": round(float(rdMolDescriptors.CalcLabuteASA(mol)), 3),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "aliphatic_rings": int(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "heteroatoms": int(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        "fsp3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 4),
        "bertz_ct": round(float(Descriptors.BertzCT(mol)), 2),
        "qed": round(float(QED.qed(mol)), 4),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "total_atoms": int(mol.GetNumAtoms(onlyExplicit=False)),
        "backend": "rdkit",
    }


def compute_descriptors(smiles: str) -> dict[str, Any]:
    """Compute real physicochemical and topological RDKit descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return compute_descriptors_from_mol(mol)


def detect_pains_brenk_alerts_mol(mol: Chem.Mol) -> list[str]:
    """Run real RDKit PAINS + Brenk FilterCatalog substructure matching on a parsed Mol."""
    if mol is None:
        return ["Invalid SMILES"]
    alerts: list[str] = []
    for entry in _MEDCHEM_CATALOG.GetMatches(mol):
        desc = entry.GetDescription()
        if desc not in alerts:
            alerts.append(desc)
    return alerts


def detect_pains_brenk_alerts(smiles: str) -> list[str]:
    """Run real RDKit PAINS + Brenk FilterCatalog substructure matching."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ["Invalid SMILES"]
    return detect_pains_brenk_alerts_mol(mol)


def get_morgan_fingerprint(mol: Chem.Mol) -> Any:
    """Return cached 2048-bit Morgan (ECFP4) fingerprint for an RDKit Mol."""
    return _MORGAN_GENERATOR.GetFingerprint(mol)


def tanimoto_similarity_mols(mol_a: Chem.Mol, mol_b: Chem.Mol) -> float:
    """Compute exact 2048-bit Morgan (ECFP4) Tanimoto similarity between two Mol objects."""
    if mol_a is None or mol_b is None:
        return 0.0
    fp_a = _MORGAN_GENERATOR.GetFingerprint(mol_a)
    fp_b = _MORGAN_GENERATOR.GetFingerprint(mol_b)
    return round(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)), 4)


def tanimoto_similarity(smiles_a: str, smiles_b: str) -> float:
    """Compute exact 2048-bit Morgan (ECFP4) Tanimoto similarity."""
    ma = Chem.MolFromSmiles(smiles_a)
    mb = Chem.MolFromSmiles(smiles_b)
    if ma is None or mb is None:
        return 0.0
    return tanimoto_similarity_mols(ma, mb)


def get_united_atom_gasteiger_charges(mol_or_smiles: Chem.Mol | str) -> list[float]:
    """Compute Gasteiger partial charges on H-added molecule and fold H charges onto heavy atoms."""
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            return []
        mol_h = Chem.AddHs(mol)
    else:
        mol = Chem.Mol(mol_or_smiles)
        needs_hs = any(
            a.GetTotalNumHs(includeNeighbors=False) > 0
            for a in mol.GetAtoms()
            if a.GetAtomicNum() > 1
        )
        mol_h = Chem.AddHs(mol) if needs_hs else mol

    has_charges = mol_h.GetNumAtoms() > 0 and all(
        a.HasProp("_GasteigerCharge") for a in mol_h.GetAtoms()
    )
    if not has_charges:
        AllChem.ComputeGasteigerCharges(mol_h)

    heavy_indices = [i for i in range(mol_h.GetNumAtoms()) if mol_h.GetAtomWithIdx(i).GetAtomicNum() > 1]
    heavy_pos_map = {atom_idx: pos for pos, atom_idx in enumerate(heavy_indices)}
    charges = [0.0] * len(heavy_indices)

    for pos, idx in enumerate(heavy_indices):
        try:
            q = float(mol_h.GetAtomWithIdx(idx).GetDoubleProp("_GasteigerCharge"))
            charges[pos] = q if math.isfinite(q) else 0.0
        except Exception:
            charges[pos] = 0.0

    for idx in range(mol_h.GetNumAtoms()):
        atom = mol_h.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 1:
            nbrs = atom.GetNeighbors()
            if nbrs:
                parent_pos = heavy_pos_map.get(nbrs[0].GetIdx())
                if parent_pos is not None:
                    try:
                        qh = float(atom.GetDoubleProp("_GasteigerCharge"))
                        if math.isfinite(qh):
                            charges[parent_pos] += qh
                    except Exception:
                        pass
    return charges


def smiles_to_3d_mol(smiles: str, seed: int = 42) -> Chem.Mol:
    """Embed 3D conformer using ETKDGv3, optimize with MMFF94s/UFF, and compute Gasteiger charges."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0 or mol_h.GetNumConformers() == 0:
        raise ValueError(f"Failed to embed 3D conformer for SMILES: {smiles}")
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
    else:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)
    AllChem.ComputeGasteigerCharges(mol_h)
    return mol_h


def _autodock_atom_type(atom: Chem.Atom) -> str:
    sym = atom.GetSymbol()
    if sym == "H":
        nbrs = atom.GetNeighbors()
        if nbrs and nbrs[0].GetSymbol() in ("N", "O", "S"):
            return "HD"
        return "H"
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "B":
        # AutoDock Vina does not support atom type "B"; map sp2/aromatic boron to C/A
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "N":
        if atom.GetFormalCharge() > 0:
            return "N"
        if atom.GetIsAromatic():
            # Only pyridine-like sp2 ring N (degree <= 2, no H) can accept H-bonds
            return "NA" if (atom.GetTotalNumHs() == 0 and atom.GetDegree() <= 2) else "N"
        # Amide, sulfonamide, phosphoramide, urea, and planar aniline nitrogens lack acceptor lone pairs
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() in ("C", "S", "P"):
                for bond in nbr.GetBonds():
                    other = bond.GetOtherAtom(nbr)
                    if other.GetIdx() != atom.GetIdx() and other.GetSymbol() in ("O", "S") and bond.GetBondTypeAsDouble() >= 2.0:
                        return "N"
            if nbr.GetIsAromatic() and atom.GetHybridization() == Chem.HybridizationType.SP2:
                return "N"
        return "NA" if atom.GetTotalNumHs() <= 2 else "N"
    if sym == "O":
        return "OA"
    if sym == "S":
        return "SA" if atom.GetTotalValence() <= 2 else "S"
    if sym in ("F", "Cl", "Br", "I", "P"):
        return sym
    return sym[:2]


def _receptor_autodock_type(atom_name: str, res_name: str, elem: str) -> str:
    if elem == "C":
        if res_name in ("PHE", "TYR", "TRP", "HIS", "HID", "HIE", "HIP") and atom_name not in ("CA", "C", "CB"):
            return "A"
        return "C"
    if elem == "B":
        return "C"
    if elem == "N":
        # Only unprotonated histidine ring nitrogens (ND1/NE2) act as H-bond acceptors at physiological pH
        if res_name in ("HIS", "HID", "HIE") and atom_name in ("ND1", "NE2"):
            return "NA"
        return "N"
    if elem == "O":
        return "OA"
    if elem == "S":
        return "SA" if atom_name == "SG" else "S"
    return elem[:2]


def mol_to_pdbqt(mol_3d: Chem.Mol, out_path: Path, keep_polar_h_only: bool = True) -> Path:
    """Write an AutoDock Vina compatible ligand .pdbqt file with Gasteiger partial charges."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    conf = mol_3d.GetConformer()
    mol_no_h = Chem.RemoveHs(mol_3d)
    torsdof = int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h))

    # Fold nonpolar H Gasteiger charges onto parent heavy atoms so PDBQT retains net formal charge
    n_atoms = mol_3d.GetNumAtoms()
    folded_charges: dict[int, float] = {}
    skip_indices: set[int] = set()
    for idx in range(n_atoms):
        atom = mol_3d.GetAtomWithIdx(idx)
        try:
            chg = float(atom.GetDoubleProp("_GasteigerCharge"))
            if not math.isfinite(chg):
                chg = 0.0
        except Exception:
            chg = 0.0
        folded_charges[idx] = chg

    if keep_polar_h_only:
        for idx in range(n_atoms):
            atom = mol_3d.GetAtomWithIdx(idx)
            if _autodock_atom_type(atom) == "H":
                skip_indices.add(idx)
                nbrs = atom.GetNeighbors()
                if nbrs:
                    p_idx = nbrs[0].GetIdx()
                    folded_charges[p_idx] = folded_charges.get(p_idx, 0.0) + folded_charges.get(idx, 0.0)

    lines: list[str] = ["ROOT"]
    serial = 1
    for idx in range(n_atoms):
        if idx in skip_indices:
            continue
        atom = mol_3d.GetAtomWithIdx(idx)
        ad_type = _autodock_atom_type(atom)
        pos = conf.GetAtomPosition(idx)
        elem = atom.GetSymbol()
        aname = f"{elem}{serial}"[:4]
        name_col = _format_pdb_atom_name(aname)
        chg = max(-9.999, min(99.999, folded_charges.get(idx, 0.0)))
        lines.append(
            f"ATOM  {serial:5d} {name_col} LIG B   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {chg:6.3f} {ad_type:<2s}"
        )
        serial += 1

    lines.append("ENDROOT")
    lines.append(f"TORSDOF {torsdof}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _split_covalent_spec(covalent_residue: str | None) -> tuple[str | None, str | None]:
    """Parse optional chain prefix like 'B:CYS145' or plain 'CYS12'."""
    if not covalent_residue:
        return None, None
    cleaned = covalent_residue.strip().upper()
    if ":" in cleaned:
        ch_part, res_part = cleaned.split(":", 1)
        return (ch_part.strip() or None), (res_part.strip() or None)
    return None, cleaned


def _parse_pdb_pocket_metadata_ex(
    pdb_lines: list[str],
    covalent_residue: str | None = None,
) -> tuple[tuple[float, float, float], dict[str, tuple[float, float, float]], str, set[str]]:
    """Identify pocket center, nucleophilic coordinates, target receptor chain, and protein chains."""
    req_chain, req_res = _split_covalent_spec(covalent_residue)

    chain_residues: dict[str, set[tuple[str, str]]] = {}
    chain_all_coords: dict[str, list[tuple[float, float, float]]] = {}
    het_groups: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    nuc_by_chain: dict[str, dict[str, tuple[float, float, float]]] = {}

    for ln in pdb_lines:
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        resn = ln[17:20].strip()
        if ln.startswith("HETATM") and resn in SOLVENT_AND_COFACTORS:
            continue
        chain = ln[21].strip() or "A"
        _, _, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
        aname = ln[12:16].strip()
        elem = (ln[76:78].strip() or aname[0]).upper()
        if elem == "H":
            continue
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])

        chain_residues.setdefault(chain, set()).add((resn, resi_full))
        chain_all_coords.setdefault(chain, []).append((x, y, z))

        if ln.startswith("ATOM"):
            if aname in _NUCLEOPHILIC_ATOM_NAMES:
                key = f"{resn}{resi_full}".upper()
                nuc_by_chain.setdefault(chain, {})[key] = (x, y, z)
        else:
            het_groups.setdefault((resn, chain, resi_full), []).append((x, y, z))

    protein_chains = {ch for ch, res_set in chain_residues.items() if len(res_set) >= 20}
    if not protein_chains and chain_residues:
        max_ch = max(chain_residues.items(), key=lambda kv: len(kv[1]))[0]
        protein_chains = {max_ch}

    # Select target receptor chain: explicit chain > chain containing covalent_residue > 'A' > largest chain
    target_chain = "A"
    if req_chain and req_chain in protein_chains:
        target_chain = req_chain
    elif req_res:
        matching_chains = [ch for ch in sorted(protein_chains) if req_res in nuc_by_chain.get(ch, {})]
        if matching_chains:
            target_chain = "A" if "A" in matching_chains else matching_chains[0]
        elif "A" in protein_chains:
            target_chain = "A"
        elif protein_chains:
            target_chain = max(protein_chains, key=lambda ch: len(chain_residues.get(ch, set())))
    else:
        if "A" in protein_chains:
            target_chain = "A"
        elif protein_chains:
            target_chain = max(protein_chains, key=lambda ch: len(chain_residues.get(ch, set())))

    # Flatten nuc_coords giving priority to target_chain so multi-chain same-number residues do not overwrite it
    nuc_coords: dict[str, tuple[float, float, float]] = {}
    for ch in sorted(nuc_by_chain.keys()):
        if ch == target_chain:
            continue
        for k, v in nuc_by_chain[ch].items():
            nuc_coords[k] = v
            nuc_coords[f"{ch}:{k}"] = v
    for k, v in nuc_by_chain.get(target_chain, {}).items():
        nuc_coords[k] = v
        nuc_coords[f"{target_chain}:{k}"] = v

    # Candidate co-crystal ligands: short peptide/peptidomimetic chains (<20 res, >=10 atoms) + HETATM ligands (>=10 atoms)
    candidate_ligands: list[tuple[str, list[tuple[float, float, float]]]] = []
    for ch, pts in chain_all_coords.items():
        if ch not in protein_chains and len(pts) >= 10:
            candidate_ligands.append((ch, pts))
    for (_, ch, _), pts in het_groups.items():
        if ch in protein_chains and len(pts) >= 10:
            candidate_ligands.append((ch, pts))

    cov_pos = nuc_by_chain.get(target_chain, {}).get(req_res) if req_res else None
    if candidate_ligands:
        if cov_pos is not None:
            # Prefer ligand whose atoms are closest to the target covalent residue (handles multichain dimers & peptidomimetics)
            def _ligand_cov_rank(item: tuple[str, list[tuple[float, float, float]]]) -> tuple[float, int]:
                _, pts = item
                min_d2 = min((p[0] - cov_pos[0]) ** 2 + (p[1] - cov_pos[1]) ** 2 + (p[2] - cov_pos[2]) ** 2 for p in pts)
                return (min_d2, -len(pts))

            _, best_pts = min(candidate_ligands, key=_ligand_cov_rank)
        else:
            same_chain = [item for item in candidate_ligands if item[0] == target_chain]
            pool = same_chain if same_chain else candidate_ligands
            _, best_pts = max(pool, key=lambda kv: len(kv[1]))

        cx = sum(p[0] for p in best_pts) / len(best_pts)
        cy = sum(p[1] for p in best_pts) / len(best_pts)
        cz = sum(p[2] for p in best_pts) / len(best_pts)
        return (round(cx, 3), round(cy, 3), round(cz, 3)), nuc_coords, target_chain, protein_chains

    if cov_pos is not None:
        return cov_pos, nuc_coords, target_chain, protein_chains

    return (0.0, 0.0, 0.0), nuc_coords, target_chain, protein_chains


def _parse_pdb_pocket_metadata(
    pdb_lines: list[str],
    covalent_residue: str | None = None,
) -> tuple[tuple[float, float, float], dict[str, tuple[float, float, float]]]:
    """Identify the real crystallographic binding pocket center and key nucleophilic atoms."""
    center, nuc_coords, _, _ = _parse_pdb_pocket_metadata_ex(pdb_lines, covalent_residue)
    return center, nuc_coords


def prepare_receptor_pocket(
    pdb_id: str,
    covalent_residue: str | None = "CYS12",
    radius_a: float = 12.0,
    center_override: list[float] | tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Extract the real crystallographic binding pocket and write receptor .pdb and .pdbqt files."""
    DATA_TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    pdb_code = pdb_id.upper().strip()
    raw_pdb_path = DATA_TARGETS_DIR / f"{pdb_code}.pdb"
    if not raw_pdb_path.exists():
        # Fallback to 6OIM if custom PDB wasn't downloaded
        raw_pdb_path = DATA_TARGETS_DIR / "6OIM.pdb"
        pdb_code = "6OIM"

    override_tuple: tuple[float, float, float] | None = None
    if center_override is not None:
        if len(center_override) != 3 or not all(
            isinstance(v, (int, float)) and math.isfinite(float(v)) for v in center_override
        ):
            raise ValueError(f"Invalid center_override coordinates: {center_override!r}")
        override_tuple = (
            round(float(center_override[0]), 3),
            round(float(center_override[1]), 3),
            round(float(center_override[2]), 3),
        )

    cov_norm = covalent_residue.strip().upper() if covalent_residue else None
    cutoff_val = round(float(radius_a), 4)
    raw_mtime_ns = raw_pdb_path.stat().st_mtime_ns
    cache_key = (pdb_code, cov_norm, override_tuple, cutoff_val, raw_mtime_ns)

    with _POCKET_CACHE_LOCK:
        cached = _POCKET_CACHE.get(cache_key)
        if cached is not None and cached["pocket_pdb_path"].exists() and cached["receptor_pdbqt_path"].exists():
            return {
                **cached,
                "pocket_atoms": [dict(a) for a in cached["pocket_atoms"]],
                "nuc_coords": dict(cached["nuc_coords"]),
                "pocket_pdb_lines": list(cached["pocket_pdb_lines"]),
            }

        pdb_lines = raw_pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        detected_center, nuc_coords, target_chain, protein_chains = _parse_pdb_pocket_metadata_ex(
            pdb_lines, covalent_residue
        )
        center = override_tuple if override_tuple is not None else detected_center
        cx, cy, cz = center
        r2_cutoff = cutoff_val ** 2

        pocket_res_ids: set[tuple[str, str, str]] = set()
        parsed_atoms: list[dict[str, Any]] = []
        for ln in pdb_lines:
            if not ln.startswith("ATOM"):
                continue
            alt = ln[16]
            if alt not in (" ", "A"):
                continue
            chain = ln[21].strip() or "A"
            if chain not in protein_chains:
                continue
            aname = ln[12:16].strip()
            elem = (ln[76:78].strip() or aname[0]).upper()
            if elem == "H":
                continue
            resn = ln[17:20].strip()
            resi_num, icode, resi_full = _parse_resi_parts(ln[22:26], ln[26] if len(ln) > 26 else "")
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            parsed_atoms.append(
                {
                    "aname": aname,
                    "resn": resn,
                    "chain": chain,
                    "chain_id": chain,
                    "resi": resi_full,
                    "resi_num": resi_num,
                    "icode": icode,
                    "res_label": f"{chain}:{resn}{resi_full}",
                    "x": x,
                    "y": y,
                    "z": z,
                    "elem": elem,
                }
            )
            if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= r2_cutoff:
                pocket_res_ids.add((chain, resn, resi_full))

        if override_tuple is None and abs(cutoff_val - 12.0) < 1e-6:
            file_stem = pdb_code
        else:
            tag = hashlib.md5(f"{cov_norm}|{override_tuple}|{cutoff_val}".encode("utf-8")).hexdigest()[:8]
            file_stem = f"{pdb_code}_{tag}"

        pocket_pdb_path = DATA_TARGETS_DIR / f"{file_stem}_pocket.pdb"
        receptor_pdbqt_path = DATA_TARGETS_DIR / f"{file_stem}_receptor.pdbqt"

        pdb_out: list[str] = [f"HEADER    REAL CRYSTAL POCKET FROM RCSB {pdb_code}"]
        pdbqt_out: list[str] = []
        pocket_atoms: list[dict[str, Any]] = []

        serial = 1
        for atom in parsed_atoms:
            if (atom["chain"], atom["resn"], atom["resi"]) not in pocket_res_ids:
                continue
            aname = atom["aname"]
            resn = atom["resn"]
            chain = atom["chain"]
            resi_int = int(atom["resi_num"])
            icode_col = atom["icode"] or " "
            x, y, z = atom["x"], atom["y"], atom["z"]
            elem = atom["elem"]
            chg = _get_receptor_atom_charge(resn, aname)
            ad_type = _receptor_autodock_type(aname, resn, elem)

            name_col = _format_pdb_atom_name(aname)
            pdb_out.append(
                f"ATOM  {serial:5d} {name_col} {resn:>3s} {chain}{resi_int:4d}{icode_col}   "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}"
            )
            pdbqt_out.append(
                f"ATOM  {serial:5d} {name_col} {resn:>3s} {chain}{resi_int:4d}{icode_col}   "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    {chg:6.3f} {ad_type:<2s}"
            )
            pocket_atoms.append(
                {
                    **atom,
                    "serial": serial,
                    "resi_int": resi_int,
                    "ad_type": ad_type,
                    "charge": chg,
                }
            )
            serial += 1

        pdb_out.append("TER")
        pocket_pdb_path.write_text("\n".join(pdb_out) + "\n", encoding="utf-8")
        receptor_pdbqt_path.write_text("\n".join(pdbqt_out) + "\n", encoding="utf-8")

        result = {
            "pdb_id": pdb_code,
            "target_chain": target_chain,
            "pocket_center": center,
            "pocket_pdb_path": pocket_pdb_path,
            "receptor_pdbqt_path": receptor_pdbqt_path,
            "pocket_atoms": pocket_atoms,
            "nuc_coords": nuc_coords,
            "pocket_pdb_lines": pdb_out,
        }
        _POCKET_CACHE[cache_key] = result
        return {
            **result,
            "pocket_atoms": [dict(a) for a in pocket_atoms],
            "nuc_coords": dict(nuc_coords),
            "pocket_pdb_lines": list(pdb_out),
        }


def parse_pdbqt_first_model_coords(pdbqt_text: str) -> tuple[float | None, list[tuple[str, float, float, float]]]:
    """Extract best Vina energy (kcal/mol) and 3D coordinates of Mode 1 from Vina output PDBQT."""
    energy: float | None = None
    coords: list[tuple[str, float, float, float]] = []
    in_first_model = False
    has_models = "MODEL" in pdbqt_text

    for ln in pdbqt_text.splitlines():
        if ln.startswith("REMARK VINA RESULT:") and energy is None:
            parts = ln.split()
            if len(parts) >= 4:
                energy = float(parts[3])
        if has_models:
            if ln.startswith("MODEL 1"):
                in_first_model = True
                continue
            if ln.startswith("ENDMDL") and in_first_model:
                break
            if not in_first_model:
                continue
        if ln.startswith(("ATOM", "HETATM")):
            aname = ln[12:16].strip()
            ad_type = ln[76:79].strip()
            if ad_type in ("H", "HD") or aname.startswith("H"):
                continue
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            coords.append((aname, x, y, z))
    return energy, coords


def build_complex_pdb(
    pocket_info: dict[str, Any],
    mol_3d: Chem.Mol,
    ligand_heavy_coords: list[tuple[float, float, float]],
    is_covalent: bool = False,
    covalent_residue: str | None = None,
    reactive_heavy_idx: int | None = None,
) -> str:
    """Combine real crystallographic pocket PDB lines with docked 3D ligand coordinates and CONECT records."""
    lines = list(pocket_info["pocket_pdb_lines"])
    pocket_atoms = pocket_info["pocket_atoms"]
    serial = (pocket_atoms[-1]["serial"] + 1) if pocket_atoms else 1

    # Locate covalent SG/OG/OG1/OH/NZ serial in pocket (preferring target_chain when unambiguous)
    cov_atom_serial: int | None = None
    if is_covalent and covalent_residue:
        req_chain, req_res = _split_covalent_spec(covalent_residue)
        preferred_chain = req_chain or pocket_info.get("target_chain")
        fallback_serial: int | None = None
        for pa in pocket_atoms:
            if pa["aname"] not in _NUCLEOPHILIC_ATOM_NAMES:
                continue
            pa_res = f"{pa['resn']}{pa['resi']}".upper()
            if req_res and pa_res == req_res:
                pa_chain = pa.get("chain_id") or pa.get("chain")
                if preferred_chain and pa_chain == preferred_chain:
                    cov_atom_serial = pa["serial"]
                    break
                if fallback_serial is None:
                    fallback_serial = pa["serial"]
        if cov_atom_serial is None:
            cov_atom_serial = fallback_serial

    mol_heavy = Chem.RemoveHs(mol_3d)
    lig_start_serial = serial
    for i in range(mol_heavy.GetNumAtoms()):
        atom = mol_heavy.GetAtomWithIdx(i)
        elem = atom.GetSymbol()
        x, y, z = ligand_heavy_coords[i]
        aname = f"{elem}{i + 1}"[:4]
        name_col = _format_pdb_atom_name(aname)
        lines.append(
            f"HETATM{serial:5d} {name_col} LIG B   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 15.00          {elem:>2s}"
        )
        serial += 1

    for bond in mol_heavy.GetBonds():
        s1 = lig_start_serial + bond.GetBeginAtomIdx()
        s2 = lig_start_serial + bond.GetEndAtomIdx()
        lines.append(f"CONECT{s1:5d}{s2:5d}")

    if is_covalent and cov_atom_serial is not None and reactive_heavy_idx is not None:
        lines.append(f"CONECT{cov_atom_serial:5d}{lig_start_serial + reactive_heavy_idx:5d}")

    lines.append("END")
    return "\n".join(lines)
