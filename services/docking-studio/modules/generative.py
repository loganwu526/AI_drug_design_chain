"""Module 2: Real RDKit Skeleton Generative Engine (ReactionFromSmarts, BRICS, Murcko, BioNeMo MolMIM)."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, BRICS, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.rdBase import BlockLogs

from core.models import GeneratedMolecule, GenerationMode
from modules.chem_utils import (
    detect_covalent_warhead_mol,
    detect_pains_brenk_alerts_mol,
    tanimoto_similarity_mols,
)

# Real SMARTS chemical reactions for medicinal chemistry transformations
R_GROUP_REACTIONS: list[tuple[str, str, str]] = [
    ("Ortho/Aromatic Fluorination", "[cH:1]>>[c:1](F)", "Aromatic C-H to C-F substitution blocking CYP oxidation"),
    ("Aromatic Trifluoromethylation", "[cH:1]>>[c:1](C(F)(F)F)", "Aromatic CF3 addition improving hydrophobic pocket packing"),
    ("Aromatic Methoxylation", "[cH:1]>>[c:1](OC)", "Methoxy substituent modulating electronics and H-bond acceptance"),
    ("Aromatic Hydroxylation", "[cH:1]>>[c:1](O)", "Phenolic -OH introducing H-bond donor and lowering LogP"),
    ("Aromatic Nitrile", "[cH:1]>>[c:1](C#N)", "Nitrile substitution improving polarity and dipole interaction"),
    ("Morpholine Tail Grafting", "[cH:1]>>[c:1](N1CCOCC1)", "Morpholine solubilizing group improving ESOL aqueous solubility"),
    ("Methyl-to-CF3 Swap", "[c:1]-[CH3]>>[c:1]-C(F)(F)F", "Metabolic soft-spot methyl replaced with CF3"),
    ("Phenol-to-Fluoro-Phenol", "[c:1]([OH])[cH:2]>>[c:1]([OH])[c:2](F)", "Ortho-fluorination tuning phenolic pKa"),
]

SCAFFOLD_HOP_REACTIONS: list[tuple[str, str, str]] = [
    (
        "CH-to-N Pyridine/Pyrimidine Hop",
        "[c:1]1[cH:2][c:3][a:4][a:5][a:6]1>>[c:1]1[n:2][c:3][a:4][a:5][a:6]1",
        "Aza-bioisosteric core ring CH->N hop lowering cLogP",
    ),
    (
        "N-to-CH Deaza Hop",
        "[c:1]1[n;H0:2][c:3][n;H0:4][a:5][a:6]1>>[c:1]1[cH:2][c:3][n:4][a:5][a:6]1",
        "Pyrimidine-to-pyridine scaffold hop",
    ),
    (
        "Piperazine-to-Piperidine Hop",
        "[N:1]1[CH2:2][CH2:3][N:4][CH2:5][CH2:6]1>>[N:1]1[CH2:2][CH2:3][CH:4][CH2:5][CH2:6]1",
        "Piperazine-to-piperidine linker rigidification",
    ),
    ("Amide N-Methylation", "[C:1](=O)[NH:2]>>[C:1](=O)[N:2]C", "Tertiary amide eliminating H-bond donor for permeability"),
    ("Fluorine-to-Chlorine Swap", "[c:1][F]>>[c:1][Cl]", "Halogen-bonding chlorine substitution in hydrophobic subpocket"),
    ("Methoxy-to-Ethoxy Extension", "[c:1]O[CH3]>>[c:1]OCC", "Alkoxy extension probing back-pocket volume"),
]

COVALENT_WARHEAD_REACTIONS: list[tuple[str, str, str]] = [
    (
        "Alpha-Fluoro-Acrylamide",
        "[CH2:1]=[CH:2]-[C:3](=O)[N:4]>>[CH2:1]=[C:2](F)-[C:3](=O)[N:4]",
        "Tuned alpha-fluoro acrylamide reducing off-target GSH reactivity",
    ),
    (
        "Propiolamide Warhead",
        "[CH2:1]=[CH:2]-[C:3](=O)[N:4]>>[CH:1]#[C:2]-[C:3](=O)[N:4]",
        "Alkyne propiolamide warhead for linear Cys attack geometry",
    ),
    (
        "Chloroacetamide Warhead",
        "[CH2:1]=[CH:2]-[C:3](=O)[N:4]>>[Cl][CH2:1]-[C:3](=O)[N:4]",
        "SN2 chloroacetamide probe for nucleophilic cysteine labeling",
    ),
    (
        "Methyl-Acrylamide",
        "[CH2:1]=[CH:2]-[C:3](=O)[N:4]>>[CH3][CH:1]=[CH:2]-[C:3](=O)[N:4]",
        "Crotonamide beta-substituted warhead balancing reactivity",
    ),
    ("Amine-to-Acrylamide", "[NH:1]>>[N:1]C(=O)C=C", "Install acrylamide electrophilic warhead onto secondary amine"),
]

# Precompile all ChemicalReaction objects at module load time
_COMPILED_REACTION_CACHE: dict[str, Any] = {}


def _get_compiled_reaction(rxn_smarts: str) -> Any:
    if rxn_smarts not in _COMPILED_REACTION_CACHE:
        with BlockLogs():
            _COMPILED_REACTION_CACHE[rxn_smarts] = AllChem.ReactionFromSmarts(rxn_smarts)
    return _COMPILED_REACTION_CACHE[rxn_smarts]


def _precompile_pool(pool: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    for _, smarts, _ in pool:
        _get_compiled_reaction(smarts)
    return pool


_precompile_pool(R_GROUP_REACTIONS)
_precompile_pool(SCAFFOLD_HOP_REACTIONS)
_precompile_pool(COVALENT_WARHEAD_REACTIONS)


def _load_ertl_sascorer() -> Any:
    """Safely load RDKit contrib Ertl SA_Score module without mutating sys.path."""
    try:
        sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score", "sascorer.py")
        if os.path.exists(sa_path):
            spec = importlib.util.spec_from_file_location("rdkit_contrib_sascorer", sa_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    except Exception:
        pass
    return None


_ERTL_SASCORER = _load_ertl_sascorer()


class SkeletonGenerator:
    """Real RDKit SMARTS-reaction, BRICS, and Murcko-scaffold molecular generator."""

    def __init__(self) -> None:
        self.engine_label = "RDKit-Reaction/BRICS + BioNeMo-MolMIM"

    def _compute_sa_score(self, mol: Chem.Mol) -> float:
        """Compute Ertl synthetic accessibility (SA) score in [1.0, 10.0] with topological fallback."""
        if _ERTL_SASCORER is not None:
            try:
                score = float(_ERTL_SASCORER.calculateScore(mol))
                return round(max(1.0, min(10.0, score)), 2)
            except Exception:
                pass

        heavy = max(1, mol.GetNumHeavyAtoms())
        rings = rdMolDescriptors.CalcNumRings(mol)
        spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        bridgehead = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        macrocycles = sum(1 for r in mol.GetRingInfo().AtomRings() if len(r) > 7)
        bertz = Descriptors.BertzCT(mol)

        score = (
            1.25
            + 0.025 * heavy
            + 0.24 * rings
            + 0.55 * chiral
            + 0.85 * spiro
            + 1.10 * bridgehead
            + 0.90 * macrocycles
            + 0.00065 * bertz
        )
        return round(max(1.0, min(9.5, score)), 2)

    def _score_candidate_quality(self, mol: Chem.Mol) -> float:
        """Rank regioisomers by QED, SA accessibility, and absence of extra medchem alerts."""
        qed_val = float(QED.qed(mol))
        sa_val = self._compute_sa_score(mol)
        n_alerts = len(detect_pains_brenk_alerts_mol(mol))
        return qed_val - 0.08 * sa_val - 0.12 * n_alerts

    def _run_reaction_pool(
        self,
        seed_mol: Chem.Mol,
        reactions: list[tuple[str, str, str]],
        preserve_warhead: bool,
        seed_warhead: str | None,
        mode: str,
        seen_canonical: set[str],
        max_out: int,
    ) -> list[tuple[str, str, str, str]]:
        """Execute precompiled RDKit reactions, enumerate regioisomers, deduplicate, and rank by QED/SA."""
        if max_out <= 0:
            return []

        per_rxn_buckets: list[list[tuple[float, str, str, str, str]]] = []
        local_seen: set[str] = set()

        with BlockLogs():
            for label, rxn_smarts, rationale in reactions:
                rxn = _get_compiled_reaction(rxn_smarts)
                if rxn is None:
                    continue
                try:
                    products = rxn.RunReactants((seed_mol,))
                except Exception:
                    continue

                bucket: list[tuple[float, str, str, str, str]] = []
                for prod_tuple in products:
                    prod = prod_tuple[0]
                    try:
                        Chem.SanitizeMol(prod)
                        can_smi = Chem.MolToSmiles(prod, isomericSmiles=True)
                    except Exception:
                        continue
                    if can_smi in seen_canonical or can_smi in local_seen:
                        continue
                    if prod.GetNumHeavyAtoms() > 55:
                        continue
                    if preserve_warhead and seed_warhead is not None:
                        wh, _ = detect_covalent_warhead_mol(prod)
                        if wh is None:
                            continue
                    local_seen.add(can_smi)
                    quality = self._score_candidate_quality(prod)
                    bucket.append((quality, label, can_smi, mode, rationale))

                if bucket:
                    bucket.sort(key=lambda item: item[0], reverse=True)
                    per_rxn_buckets.append(bucket)

        # Round-robin selection across reaction templates so both template diversity and regioisomers emerge
        generated: list[tuple[str, str, str, str]] = []
        depth = 0
        while len(generated) < max_out:
            added_in_round = False
            for bucket in per_rxn_buckets:
                if depth < len(bucket):
                    _, label, can_smi, m_used, rationale = bucket[depth]
                    if can_smi not in seen_canonical:
                        seen_canonical.add(can_smi)
                        generated.append((label, can_smi, m_used, rationale))
                        added_in_round = True
                        if len(generated) >= max_out:
                            break
            if not added_in_round:
                break
            depth += 1

        return generated

    def _run_brics_analogs(
        self,
        seed_mol: Chem.Mol,
        preserve_warhead: bool,
        seed_warhead: str | None,
        seen_canonical: set[str],
        max_out: int,
    ) -> list[tuple[str, str, str, str]]:
        """Generate analogs via RDKit BRICS fragment decomposition and recombination."""
        if max_out <= 0:
            return []
        candidates: list[tuple[float, str]] = []
        try:
            with BlockLogs():
                frags = BRICS.BRICSDecompose(seed_mol, minFragmentSize=3)
                frag_mols = [Chem.MolFromSmiles(f) for f in frags if f]
                frag_mols = [m for m in frag_mols if m is not None]
                if len(frag_mols) < 2:
                    return []
                builder = BRICS.BRICSBuild(frag_mols)
                for idx, prod in enumerate(builder):
                    if idx > 60:
                        break
                    try:
                        Chem.SanitizeMol(prod)
                        can_smi = Chem.MolToSmiles(prod, isomericSmiles=True)
                    except Exception:
                        continue
                    if can_smi in seen_canonical or prod.GetNumHeavyAtoms() < 12 or prod.GetNumHeavyAtoms() > 48:
                        continue
                    if preserve_warhead and seed_warhead is not None:
                        wh, _ = detect_covalent_warhead_mol(prod)
                        if wh is None:
                            continue
                    candidates.append((self._score_candidate_quality(prod), can_smi))
        except Exception:
            return []

        candidates.sort(key=lambda item: item[0], reverse=True)
        out: list[tuple[str, str, str, str]] = []
        for _, can_smi in candidates:
            if can_smi in seen_canonical:
                continue
            seen_canonical.add(can_smi)
            out.append(
                ("BRICS-Recombination", can_smi, GenerationMode.LINKER.value, "RDKit BRICS fragment recombination analog")
            )
            if len(out) >= max_out:
                break
        return out

    def generate(
        self,
        seed_smiles: str,
        mode: str = GenerationMode.SCAFFOLD_HOPPING.value,
        num_candidates: int = 6,
        preserve_warhead: bool = True,
        external_smiles: list[str] | None = None,
    ) -> list[GeneratedMolecule]:
        """Generate chemically sanitized analogs from seed_smiles using RDKit reactions + BRICS."""
        seed_mol = Chem.MolFromSmiles(seed_smiles)
        if seed_mol is None:
            raise ValueError(f"Invalid seed SMILES: {seed_smiles}")

        can_seed = Chem.MolToSmiles(seed_mol, isomericSmiles=True)
        seed_warhead, _ = detect_covalent_warhead_mol(seed_mol)
        seen: set[str] = {can_seed}
        candidates: list[tuple[str, str, str, str]] = [
            ("Seed-Reference", can_seed, mode, "Canonical input seed molecule")
        ]

        if external_smiles:
            for idx, smi in enumerate(external_smiles, start=1):
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                cs = Chem.MolToSmiles(m, isomericSmiles=True)
                if cs not in seen:
                    seen.add(cs)
                    candidates.append(
                        (
                            f"BioNeMo-MolMIM-{idx}",
                            cs,
                            GenerationMode.BIONEMO_MOLMIM.value,
                            "NVIDIA BioNeMo MolMIM generated molecule",
                        )
                    )

        if mode == GenerationMode.R_GROUP.value:
            rxn_order = R_GROUP_REACTIONS + SCAFFOLD_HOP_REACTIONS + COVALENT_WARHEAD_REACTIONS
        elif mode == GenerationMode.COVALENT_FOCUSED.value:
            rxn_order = COVALENT_WARHEAD_REACTIONS + R_GROUP_REACTIONS + SCAFFOLD_HOP_REACTIONS
        elif mode in (GenerationMode.LINKER.value, "de_novo"):
            # Prioritize BRICS recombination first for linker / de_novo modes, then diverse reaction pools
            needed = max(0, num_candidates - len(candidates))
            if needed > 0:
                candidates.extend(
                    self._run_brics_analogs(seed_mol, preserve_warhead, seed_warhead, seen, max(1, needed // 2))
                )
            rxn_order = SCAFFOLD_HOP_REACTIONS + R_GROUP_REACTIONS + COVALENT_WARHEAD_REACTIONS
        else:
            rxn_order = SCAFFOLD_HOP_REACTIONS + R_GROUP_REACTIONS + COVALENT_WARHEAD_REACTIONS

        needed = max(0, num_candidates - len(candidates))
        if needed > 0:
            candidates.extend(
                self._run_reaction_pool(
                    seed_mol=seed_mol,
                    reactions=rxn_order,
                    preserve_warhead=preserve_warhead,
                    seed_warhead=seed_warhead,
                    mode=mode,
                    seen_canonical=seen,
                    max_out=needed,
                )
            )

        # Fallback BRICS recombination & second-pass derivatization if still short
        if len(candidates) < num_candidates:
            needed = num_candidates - len(candidates)
            candidates.extend(
                self._run_brics_analogs(seed_mol, preserve_warhead, seed_warhead, seen, needed)
            )

        if len(candidates) < num_candidates:
            for _, smi, _, _ in list(candidates[1:]):
                if len(candidates) >= num_candidates:
                    break
                sub_mol = Chem.MolFromSmiles(smi)
                if sub_mol is not None:
                    candidates.extend(
                        self._run_reaction_pool(
                            seed_mol=sub_mol,
                            reactions=R_GROUP_REACTIONS + SCAFFOLD_HOP_REACTIONS,
                            preserve_warhead=preserve_warhead,
                            seed_warhead=seed_warhead,
                            mode=mode,
                            seen_canonical=seen,
                            max_out=num_candidates - len(candidates),
                        )
                    )

        results: list[GeneratedMolecule] = []
        for idx, (label, smi, m_used, rationale) in enumerate(candidates[:num_candidates], start=1):
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            murcko = MurckoScaffold.GetScaffoldForMol(mol)
            murcko_smi = Chem.MolToSmiles(murcko) if murcko and murcko.GetNumAtoms() > 0 else smi
            wh, _ = detect_covalent_warhead_mol(mol)
            qed_val = round(float(QED.qed(mol)), 3)
            sa_val = self._compute_sa_score(mol)
            sim = 1.0 if idx == 1 else round(tanimoto_similarity_mols(seed_mol, mol), 3)

            results.append(
                GeneratedMolecule(
                    mol_id=f"MOL-{idx:03d}",
                    smiles=smi,
                    scaffold_smiles=murcko_smi,
                    generation_mode=m_used,
                    engine="BioNeMo-MolMIM" if m_used == GenerationMode.BIONEMO_MOLMIM.value else self.engine_label,
                    qed=qed_val,
                    sa_score=sa_val,
                    tanimoto_similarity=sim,
                    warhead_type=wh,
                    rationale=f"{label}: {rationale}",
                )
            )
        return results
