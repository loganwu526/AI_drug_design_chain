"""Module 3: Real RDKit Solubility (Delaney ESOL) & Physicochemical ADME-Tox Screening."""

from __future__ import annotations

import math

from rdkit import Chem
from rdkit.Chem import AllChem

from core.models import ADMEResult
from modules.chem_utils import (
    compute_descriptors_from_mol,
    detect_covalent_warhead_mol,
    detect_pains_brenk_alerts_mol,
)

# Aliphatic basic amines (exclude amides, sulfonamides, phosphoramides, amidines/imines, aromatic N, and weakly basic anilines)
BASIC_AMINE_SMARTS = Chem.MolFromSmarts(
    "[$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(NP=O);!$(NC=[N,S]);!$(N-[a]);!$([n])]),$([NX4+;!$([n+])])]"
)
ACIDIC_GROUP_SMARTS = Chem.MolFromSmarts("[$([CX3](=O)[OX2H1]),$([SX4](=O)(=O)[OX2H1])]")
AMES_TOXICOPHORE_SMARTS = Chem.MolFromSmarts(
    "[$([c][N+](=O)[O-]),$([NX3;H2]-[c]),$([N]=[N+]=[N-]),$([N]-[N]=O)]"
)


class ADMEScreener:
    """Real RDKit descriptor, FilterCatalog (PAINS/BRENK), ESOL LogS, and QSAR ADME-Tox profiler."""

    def __init__(self, adme_min_score: float = 45.0, min_esol_logs: float = -6.5) -> None:
        self.adme_min_score = adme_min_score
        self.min_esol_logs = min_esol_logs

    def screen_one(self, mol_id: str, smiles: str) -> ADMEResult:
        """Compute exact RDKit descriptors, Delaney ESOL solubility, PAINS/BRENK, and ADME-Tox."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for screening: {smiles}")

        desc = compute_descriptors_from_mol(mol)
        mw = float(desc["mw"])
        logp = float(desc["logp"])
        tpsa = float(desc["tpsa"])
        hbd = int(desc["hbd"])
        hba = int(desc["hba"])
        rot = int(desc["rotatable_bonds"])
        heavy = max(1, int(desc["heavy_atoms"]))
        arom_rings = int(desc["aromatic_rings"])
        mol_mr = float(desc["mol_mr"])
        labute_asa = float(desc["labute_asa"])
        fsp3 = float(desc["fsp3"])

        # Exact aromatic atom proportion for Delaney (2004) ESOL
        aromatic_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        aromatic_proportion = aromatic_atoms / heavy

        # Delaney ESOL: LogS = 0.16 - 0.63*cLogP - 0.0062*MW + 0.066*RB - 0.74*AP
        esol_logs = round(
            0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rot - 0.74 * aromatic_proportion,
            3,
        )
        solubility_mg_ml = round(max(1e-6, (10.0 ** esol_logs) * mw), 6)

        if esol_logs >= -2.0:
            sol_class = "High"
        elif esol_logs >= -4.0:
            sol_class = "Moderate"
        elif esol_logs >= -6.0:
            sol_class = "Low"
        else:
            sol_class = "Insoluble"

        # Ionization-corrected LogD at pH 7.4 via real SMARTS detection of basic amines & acids
        n_basic = len(mol.GetSubstructMatches(BASIC_AMINE_SMARTS)) if BASIC_AMINE_SMARTS else 0
        n_acidic = len(mol.GetSubstructMatches(ACIDIC_GROUP_SMARTS)) if ACIDIC_GROUP_SMARTS else 0
        logd = round(logp - 0.55 * min(2, n_basic) - 1.15 * min(2, n_acidic), 3)

        # Lipinski Rule of 5
        lipinski_violations = sum([mw > 500.0, logp > 5.0, hbd > 5, hba > 10])

        # Real RDKit PAINS + BRENK substructure screening (using pre-parsed mol)
        pains_alerts = detect_pains_brenk_alerts_mol(mol)
        warhead, _ = detect_covalent_warhead_mol(mol)

        # Gasteiger electronic polarity metric computed on explicit-H molecule
        mol_h = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(mol_h)
        charges = []
        for a in mol_h.GetAtoms():
            try:
                val = float(a.GetDoubleProp("_GasteigerCharge"))
                if math.isfinite(val):
                    charges.append(abs(val))
            except Exception:
                pass
        mean_abs_charge = (sum(charges) / len(charges)) if charges else 0.1

        # BOILED-Egg (Daina & Zoete 2016) elliptical HIA & BBB QSAR models using exact WLogP & TPSA
        hia_ellipse = ((tpsa - 71.051) / 65.0) ** 2 + ((logp - 2.292) / 3.8) ** 2
        hia_logit = 2.4 - 1.15 * hia_ellipse - 0.004 * max(0.0, mw - 500.0)
        hia_prob = round(1.0 / (1.0 + math.exp(-hia_logit)), 3)

        bbb_ellipse = ((tpsa - 38.117) / 41.0) ** 2 + ((logp - 3.177) / 2.6) ** 2
        bbb_logit = 1.1 - 1.35 * bbb_ellipse - 0.28 * max(0, hbd - 1)
        bbb_prob = round(1.0 / (1.0 + math.exp(-bbb_logit)), 3)

        caco2 = round(
            max(0.5, min(55.0, 24.5 - 0.16 * max(0.0, tpsa - 55.0) + 1.6 * logd - 1.2 * max(0, hbd - 1))),
            2,
        )
        pgp_logit = -1.6 + 0.006 * max(0.0, mw - 340.0) + 0.012 * max(0.0, tpsa - 60.0) + 0.35 * n_basic
        pgp_prob = round(1.0 / (1.0 + math.exp(-pgp_logit)), 3)

        # Deterministic CYP450 QSAR models parameterized by RDKit physicochemical features
        cyp_inhibition = {
            "CYP1A2": round(1.0 / (1.0 + math.exp(-(-2.3 + 0.45 * arom_rings + 0.32 * logp - 0.9 * fsp3))), 3),
            "CYP2C9": round(1.0 / (1.0 + math.exp(-(-2.5 + 0.38 * logp + 0.25 * arom_rings + 0.6 * n_acidic))), 3),
            "CYP2C19": round(1.0 / (1.0 + math.exp(-(-2.2 + 0.35 * logp + 0.008 * mol_mr - 0.015 * tpsa))), 3),
            "CYP2D6": round(1.0 / (1.0 + math.exp(-(-2.6 + 0.85 * n_basic + 0.34 * logp + 0.22 * arom_rings))), 3),
            "CYP3A4": round(1.0 / (1.0 + math.exp(-(-2.8 + 0.0055 * labute_asa + 0.30 * logp - 0.008 * tpsa))), 3),
        }

        herg_logit = -2.4 + 0.42 * logp + 0.72 * min(2, n_basic) + 0.25 * arom_rings - 0.008 * tpsa
        herg_risk = round(1.0 / (1.0 + math.exp(-herg_logit)), 3)

        # Evaluate Ames mutagenicity from structural mutagenic toxicophores without double-penalizing PAINS/BRENK
        n_ames_alerts = len(mol.GetSubstructMatches(AMES_TOXICOPHORE_SMARTS)) if AMES_TOXICOPHORE_SMARTS else 0
        ames_logit = -2.3 + 0.35 * arom_rings + 1.35 * min(3, n_ames_alerts) + 1.8 * mean_abs_charge
        ames_prob = round(1.0 / (1.0 + math.exp(-ames_logit)), 3)

        dili_logit = -1.9 + 0.28 * logp + 0.002 * max(0.0, mw - 300.0) + (0.45 if warhead else 0.0)
        dili_prob = round(1.0 / (1.0 + math.exp(-dili_logit)), 3)

        sol_pts = max(0.0, min(25.0, 25.0 + (esol_logs + 2.0) * 4.0))
        abs_pts = hia_prob * 25.0
        safety_pts = 30.0 * (1.0 - 0.45 * herg_risk - 0.35 * ames_prob - 0.20 * dili_prob)
        medchem_pts = max(0.0, 20.0 - 6.0 * lipinski_violations - 3.5 * len(pains_alerts) - 1.5 * max(0, rot - 8))
        adme_score = round(max(5.0, min(99.0, sol_pts + abs_pts + safety_pts + medchem_pts)), 1)

        passed = (
            adme_score >= self.adme_min_score
            and esol_logs >= self.min_esol_logs
            and lipinski_violations <= 1
        )

        return ADMEResult(
            mol_id=mol_id,
            smiles=smiles,
            mw=round(mw, 2),
            logp=round(logp, 3),
            logd=logd,
            tpsa=round(tpsa, 2),
            hbd=hbd,
            hba=hba,
            rotatable_bonds=rot,
            esol_logs=esol_logs,
            solubility_mg_ml=solubility_mg_ml,
            solubility_class=sol_class,
            hia_prob=hia_prob,
            bbb_prob=bbb_prob,
            caco2_cm_s=caco2,
            pgp_substrate_prob=pgp_prob,
            cyp_inhibition=cyp_inhibition,
            herg_risk=herg_risk,
            ames_prob=ames_prob,
            dili_prob=dili_prob,
            lipinski_violations=lipinski_violations,
            pains_alerts=pains_alerts,
            adme_score=adme_score,
            passed_filter=passed,
        )

    def screen_batch(self, molecules: list[tuple[str, str]]) -> list[ADMEResult]:
        """Screen a batch of (mol_id, smiles) pairs and return results sorted by ADME score."""
        results = [self.screen_one(mol_id, smi) for mol_id, smi in molecules]
        return sorted(results, key=lambda r: r.adme_score, reverse=True)
