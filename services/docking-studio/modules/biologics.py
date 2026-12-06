"""Biologics & Antibody Developability Assessment Engine (Physicochemical, PTM, SAP Aggregation, Viscosity, Humanness)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "CYX": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H",
    "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L",
    "LYS": "K", "MET": "M", "MSE": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Average isotopic molecular weights of free amino acids (Da), ExPASy ProtParam standard
_AA_MW: dict[str, float] = {
    "A": 89.0932,
    "R": 174.2010,
    "N": 132.1179,
    "D": 133.1027,
    "C": 121.1582,
    "E": 147.1293,
    "Q": 146.1445,
    "G": 75.0666,
    "H": 155.1546,
    "I": 131.1729,
    "L": 131.1729,
    "K": 146.1876,
    "M": 149.2113,
    "F": 165.1891,
    "P": 115.1305,
    "S": 105.0926,
    "T": 119.1192,
    "W": 204.2252,
    "Y": 181.1885,
    "V": 117.1463,
}
_WATER_MW = 18.01528

# Kyte-Doolittle hydropathy index
_KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

# Black & Mould / SAP-aligned hydrophobicity scale centered around glycine (0.0) for aggregation propensity
_SAP_SCALE: dict[str, float] = {
    "F": 0.500,
    "L": 0.443,
    "I": 0.443,
    "W": 0.378,
    "Y": 0.380,
    "V": 0.325,
    "C": 0.180,
    "M": 0.238,
    "P": 0.211,
    "A": 0.116,
    "G": 0.000,
    "T": -0.050,
    "S": -0.141,
    "H": -0.335,
    "Q": -0.249,
    "N": -0.264,
    "K": -0.217,
    "E": -0.457,
    "D": -0.472,
    "R": -0.500,
}

# EMBOSS / ExPASy standard pKa values for Henderson-Hasselbalch charge & pI calculation
_PKA_POS: dict[str, float] = {"K": 10.54, "R": 12.48, "H": 6.04}
_PKA_NEG: dict[str, float] = {"D": 3.90, "E": 4.07, "C": 8.18, "Y": 10.46}
_PKA_NTERM = 8.60
_PKA_CTERM = 3.55

# Guruprasad et al. (1990) dipeptide instability weight values (DIWV) key entries
# Default weight for unlisted neutral dipeptides is 1.0
_DIWV_SPECIAL: dict[str, float] = {
    # Strongly destabilizing dipeptides (PEST / Pro-Glu-Ser-Thr / Met-rich / Trp-rich)
    "WW": 1.0, "WC": 1.0, "WM": 24.68, "WH": 24.68, "WY": 1.0, "WF": 1.0, "WQ": 1.0, "WN": 13.34,
    "WP": 1.0, "WE": 1.0, "WD": 1.0, "WS": 1.0, "WT": -14.03, "WG": -9.37, "WA": -14.03,
    "PP": 20.26, "PE": 18.38, "PS": 20.26, "PT": 1.0, "PD": -6.54, "PG": 1.0, "PA": 20.26, "PV": 20.26,
    "PI": 1.0, "PL": 1.0, "PK": 1.0, "PR": -6.54, "PM": -6.54, "PQ": 20.26, "PN": 1.0, "PH": 1.0,
    "EE": 33.60, "ES": 20.26, "ET": 1.0, "EP": 20.26, "ED": 20.26, "EQ": 20.26, "EN": 1.0, "EG": 1.0,
    "EA": 1.0, "EV": 1.0, "EI": 20.26, "EL": 1.0, "EK": 1.0, "ER": 1.0, "EM": 1.0, "EC": 44.94,
    "SS": 20.26, "ST": 1.0, "SP": 44.94, "SE": 20.26, "SD": 1.0, "SQ": 20.26, "SN": 1.0, "SG": 1.0,
    "SA": 1.0, "SV": 1.0, "SI": 1.0, "SL": 20.26, "SK": 1.0, "SR": 20.26, "SM": 1.0, "SC": 33.60,
    "DD": 1.0, "DE": 1.0, "DS": 20.26, "DT": -14.03, "DP": 1.0, "DG": 1.0, "DA": 1.0, "DV": 1.0,
    "DI": 1.0, "DL": 1.0, "DK": -7.49, "DR": -6.54, "DM": 1.0, "DC": 1.0, "DQ": 1.0, "DN": 1.0,
    "GG": 13.34, "GE": -6.54, "GS": 1.0, "GT": -7.49, "GP": 1.0, "GD": 1.0, "GA": -7.49, "GV": 1.0,
    "CC": 1.0, "CE": 1.0, "CS": 1.0, "CT": 33.60, "CP": 20.26, "CD": 20.26, "CG": 1.0, "CA": 1.0,
    "MM": -1.88, "ME": 1.0, "MS": 44.94, "MT": -1.88, "MP": 44.94, "MD": 1.0, "MG": 1.0, "MA": 13.34,
    "RR": 58.28, "RE": 1.0, "RS": 44.94, "RT": 1.0, "RP": 20.26, "RD": 1.0, "RG": 1.0, "RA": 1.0,
    "KK": 1.0, "KE": 1.0, "KS": 1.0, "KT": 1.0, "KP": -6.54, "KD": 1.0, "KG": -7.49, "KA": 1.0,
    "QQ": 20.26, "QE": 20.26, "QS": 44.94, "QT": 1.0, "QP": 20.26, "QD": 20.26, "QG": 1.0, "QA": 1.0,
    "NN": 1.0, "NE": 1.0, "NS": 1.0, "NT": -7.49, "NP": -1.88, "ND": 1.0, "NG": -14.03, "NA": 1.0,
    "LL": 1.0, "LE": 1.0, "LS": 1.0, "LT": 1.0, "LP": 20.26, "LD": 1.0, "LG": 1.0, "LA": 1.0,
    "II": 1.0, "IE": 44.94, "IS": 1.0, "IT": 1.0, "IP": -1.88, "ID": 1.0, "IG": 1.0, "IA": 1.0,
    "VV": 1.0, "VE": 1.0, "VS": 1.0, "VT": -7.49, "VP": 20.26, "VD": -14.03, "VG": -7.49, "VA": 1.0,
    "FF": 1.0, "FE": 1.0, "FS": 1.0, "FT": 1.0, "FP": 20.26, "FD": 13.34, "FG": 1.0, "FA": 1.0,
    "YY": 13.34, "YE": -6.54, "YS": 1.0, "YT": -7.49, "YP": 13.34, "YD": 24.68, "YG": -7.49, "YA": 24.68,
    "HH": 1.0, "HE": 1.0, "HS": 1.0, "HT": -6.54, "HP": -1.88, "HD": 1.0, "HG": -9.37, "HA": 1.0,
    "AA": 1.0, "AE": 1.0, "AS": 1.0, "AT": 1.0, "AP": 20.26, "AD": -7.49, "AG": 1.0, "AV": 1.0,
    "TT": 1.0, "TE": 20.26, "TS": 1.0, "TP": 1.0, "TD": 1.0, "TG": -7.49, "TA": 1.0, "TV": 1.0,
}

# Reference human IgG VH/VL germline amino acid frequencies (OAS / IMGT human repertoire average)
_HUMAN_IGG_FREQ: dict[str, float] = {
    "A": 0.068, "C": 0.019, "D": 0.044, "E": 0.041, "F": 0.036,
    "G": 0.095, "H": 0.012, "I": 0.031, "K": 0.041, "L": 0.077,
    "M": 0.014, "N": 0.032, "P": 0.043, "Q": 0.055, "R": 0.045,
    "S": 0.132, "T": 0.082, "V": 0.072, "W": 0.023, "Y": 0.049,
}

# Reference human proteome average amino acid frequencies (UniProt Swiss-Prot Homo sapiens)
_HUMAN_PROTEOME_FREQ: dict[str, float] = {
    "A": 0.070, "C": 0.023, "D": 0.047, "E": 0.071, "F": 0.036,
    "G": 0.066, "H": 0.026, "I": 0.043, "K": 0.057, "L": 0.100,
    "M": 0.021, "N": 0.036, "P": 0.063, "Q": 0.048, "R": 0.056,
    "S": 0.083, "T": 0.054, "V": 0.060, "W": 0.012, "Y": 0.027,
}

# Conserved human antibody framework motifs (IMGT VH/VL FR1-FR4 signatures)
_HUMAN_AB_MOTIFS = (
    "WGQG", "FGQG", "FGGG", "WVRQ", "WYQQ", "WFQQ", "YYC", "YFC", "EDTAV", "PEDFA", "LEWMG", "LEWVA", "KPGQ", "KPGK",
)


def _clean_sequence(raw_sequence: str) -> str:
    """Strip FASTA headers, whitespace, digits, and validate against the 20 standard amino acids."""
    if not raw_sequence or not raw_sequence.strip():
        raise ValueError("Protein sequence must not be empty.")

    body_lines = [ln.strip() for ln in raw_sequence.splitlines() if ln.strip() and not ln.lstrip().startswith(">")]
    joined = "".join(body_lines).upper()
    cleaned = re.sub(r"[\s0-9\-*]+", "", joined)

    if len(cleaned) < 10:
        raise ValueError(f"Protein sequence is too short ({len(cleaned)} residues); minimum length is 10 amino acids.")

    invalid = sorted({ch for ch in cleaned if ch not in STANDARD_AA})
    if invalid:
        raise ValueError(
            f"Sequence contains non-standard amino acid characters: {', '.join(invalid)}. "
            "Only the 20 standard IUPAC amino acids (ACDEFGHIKLMNPQRSTVWY) are supported."
        )
    return cleaned


def _net_charge_at_ph(counts: Counter[str], ph: float) -> float:
    """Compute exact peptide net charge at a given pH using the Henderson-Hasselbalch equation."""
    pos_charge = 1.0 / (1.0 + 10.0 ** (ph - _PKA_NTERM))
    for aa, pka in _PKA_POS.items():
        n = counts.get(aa, 0)
        if n:
            pos_charge += n / (1.0 + 10.0 ** (ph - pka))

    neg_charge = 1.0 / (1.0 + 10.0 ** (_PKA_CTERM - ph))
    for aa, pka in _PKA_NEG.items():
        n = counts.get(aa, 0)
        if n:
            neg_charge += n / (1.0 + 10.0 ** (pka - ph))

    return pos_charge - neg_charge


def _net_charge_multi(chain_counts: list[Counter[str]], ph: float) -> float:
    """Compute exact total net charge across one or more independent polypeptide chains at a given pH."""
    return sum(_net_charge_at_ph(counts, ph) for counts in chain_counts)


def _compute_isoelectric_point(counts: Counter[str]) -> float:
    """Find theoretical isoelectric point (pI) via binary search over pH [0.0, 14.0]."""
    return _compute_isoelectric_point_multi([counts])


def _compute_isoelectric_point_multi(chain_counts: list[Counter[str]]) -> float:
    """Find combined theoretical isoelectric point (pI) across one or more polypeptide chains."""
    low, high = 0.0, 14.0
    for _ in range(40):
        mid = 0.5 * (low + high)
        charge = _net_charge_multi(chain_counts, mid)
        if charge > 0.0:
            low = mid
        else:
            high = mid
    return round(0.5 * (low + high), 2)


def _compute_instability_index(seq: str) -> float:
    """Compute Guruprasad et al. (1990) instability index (< 40 indicates stable protein)."""
    n = len(seq)
    if n < 2:
        return 0.0
    total_weight = sum(_DIWV_SPECIAL.get(seq[i : i + 2], 1.0) for i in range(n - 1))
    return round((10.0 / n) * total_weight, 2)


def _build_region_records(
    seq: str,
    chain: str,
    spans: list[tuple[str, int, int]],
) -> list[dict[str, Any]]:
    """Convert 0-based [start, end) region tuples into structured 1-based region records."""
    records: list[dict[str, Any]] = []
    for region_name, start0, end0 in spans:
        sub = seq[start0:end0]
        records.append(
            {
                "chain": chain,
                "region": region_name,
                "start": start0 + 1,
                "end": end0,
                "length": end0 - start0,
                "sequence": sub,
            }
        )
    return records


def _segment_vh_regions(seq: str) -> list[dict[str, Any]] | None:
    """Segment a heavy-chain variable domain (VH) into FR1/CDR-H1/FR2/CDR-H2/FR3/CDR-H3/FR4 using IMGT/Kabat motifs."""
    n = len(seq)
    if n < 85:
        return None

    # 1. Conserved FR2 Trp anchor (e.g. WVRQ, WIRQ, WVKQ, WFRQ)
    w_match = re.search(r"W[VIFLMY][RKHQ][QA]", seq[24:56])
    if w_match is not None:
        w1 = 24 + w_match.start()
    else:
        w_fallback = re.search(r"W[A-Z]{2}[QKE]", seq[24:56])
        if w_fallback is None:
            return None
        w1 = 24 + w_fallback.start()
        if not re.search(r"(?:LEW|IEW|VGW|MGW|ERE)", seq[w1 + 5 : min(n, w1 + 16)]):
            return None

    # 2. Conserved FR1 Cys22 anchor upstream of W1
    c1: int | None = None
    c_start = max(12, w1 - 24)
    c_end = max(c_start, w1 - 7)
    for pos in range(c_end, c_start - 1, -1):
        if seq[pos] == "C":
            c1 = pos
            if pos + 3 < n and seq[pos + 3] in "STAGV":
                break
    if c1 is None:
        return None

    cdr1_start = c1 + 4 if (w1 - (c1 + 4)) >= 4 else c1 + 1

    # 3. End of FR2 after LEWxx / IEWxx / VGWxx motif
    fr2_tail = re.search(r"(?:LEW|IEW|VGW|MGW|LKW|ERE)[A-Z]{2}", seq[w1 + 6 : min(n, w1 + 16)])
    cdr2_start = (w1 + 6 + fr2_tail.end()) if fr2_tail is not None else (w1 + 14)

    # 4. Conserved FR4 J-region motif (WGQG / WGKG / WGRG / WGTG / WGAG)
    wg_search_start = cdr2_start + 35
    if wg_search_start >= n - 3:
        return None
    wg_matches = list(re.finditer(r"W[GSAT][A-Z]G", seq[wg_search_start : n - 2]))
    if not wg_matches:
        return None

    c2: int | None = None
    wg_idx: int | None = None
    for m in wg_matches:
        cand_wg = wg_search_start + m.start()
        c2_lo = max(cdr2_start + 28, cand_wg - 38)
        c2_hi = cand_wg - 3
        if c2_hi <= c2_lo:
            continue
        yyc_matches = list(re.finditer(r"[YFHW][YFHW]C", seq[c2_lo:c2_hi]))
        if yyc_matches:
            c2 = c2_lo + yyc_matches[-1].end() - 1
            wg_idx = cand_wg
            break
        alt_c_matches = list(re.finditer(r"[A-Z][YFHW]C", seq[c2_lo:c2_hi]))
        if alt_c_matches:
            c2 = c2_lo + alt_c_matches[-1].end() - 1
            wg_idx = cand_wg
            break

    if c2 is None or wg_idx is None:
        return None

    # 5. CDR-H2 / FR3 boundary (conserved RFTIS / RVTIS / KFTIS / KATLT / RLTIS)
    fr3_lo = cdr2_start + 9
    fr3_hi = min(c2 - 18, cdr2_start + 25)
    fr3_start: int | None = None
    if fr3_hi > fr3_lo:
        fr3_match = re.search(r"[RKQ][FVLIMY][TISA][ILMV][ST]", seq[fr3_lo:fr3_hi])
        if fr3_match is not None:
            fr3_start = fr3_lo + fr3_match.start()
    if fr3_start is None:
        fr3_start = max(cdr2_start + 12, c2 - 32)

    cdr3_start = c2 + 1
    if not (
        14 <= cdr1_start
        and (w1 - cdr1_start) >= 4
        and (cdr2_start - w1) >= 10
        and (fr3_start - cdr2_start) >= 5
        and (cdr3_start - fr3_start) >= 18
        and (wg_idx - cdr3_start) >= 3
        and (n - wg_idx) >= 4
    ):
        return None

    spans = [
        ("FR1", 0, cdr1_start),
        ("CDR-H1", cdr1_start, w1),
        ("FR2", w1, cdr2_start),
        ("CDR-H2", cdr2_start, fr3_start),
        ("FR3", fr3_start, cdr3_start),
        ("CDR-H3", cdr3_start, wg_idx),
        ("FR4", wg_idx, n),
    ]
    return _build_region_records(seq, "H", spans)


def _segment_vl_regions(seq: str) -> list[dict[str, Any]] | None:
    """Segment a light-chain variable domain (VL) into FR1/CDR-L1/FR2/CDR-L2/FR3/CDR-L3/FR4 using IMGT/Kabat motifs."""
    n = len(seq)
    if n < 80:
        return None

    # 1. Conserved FR2 Trp anchor (WYQQ / WFQQ / WLQQ / WHQQ)
    w_match = re.search(r"W[YFHL][QLR][QHK]", seq[24:54])
    if w_match is not None:
        w1 = 24 + w_match.start()
    else:
        w_fallback = re.search(r"W[YFH][A-Z]Q", seq[24:54])
        if w_fallback is None:
            return None
        w1 = 24 + w_fallback.start()

    # 2. Conserved FR1 Cys23 anchor upstream of W1
    c1: int | None = None
    c_start = max(12, w1 - 22)
    c_end = max(c_start, w1 - 8)
    for pos in range(c_end, c_start - 1, -1):
        if seq[pos] == "C":
            c1 = pos
            break
    if c1 is None:
        return None

    cdr1_start = c1 + 1

    # 3. End of VL FR2 (canonically 15 residues ending in LLIY / LLIK / LVIY)
    fr2_tail = re.search(r"(?:LL[ILVF][YFHKW]|LV[ILV][YF]|LI[ILV][YF])", seq[w1 + 10 : min(n, w1 + 17)])
    cdr2_start = (w1 + 10 + fr2_tail.end()) if fr2_tail is not None else (w1 + 15)

    # 4. Conserved FR4 J-region motif (FGQG / FGGG / FGTG / FGAG / FGSG)
    fg_search_start = cdr2_start + 30
    if fg_search_start >= n - 3:
        return None
    fg_matches = list(re.finditer(r"F[GSA][A-Z]G", seq[fg_search_start : n - 2]))
    if not fg_matches:
        return None

    c2: int | None = None
    fg_idx: int | None = None
    for m in fg_matches:
        cand_fg = fg_search_start + m.start()
        c2_lo = max(cdr2_start + 25, cand_fg - 22)
        c2_hi = cand_fg - 4
        if c2_hi <= c2_lo:
            continue
        yyc_matches = list(re.finditer(r"[YFH][YFH]C", seq[c2_lo:c2_hi]))
        if yyc_matches:
            c2 = c2_lo + yyc_matches[-1].end() - 1
            fg_idx = cand_fg
            break
        alt_c_matches = list(re.finditer(r"[A-Z][YFH]C", seq[c2_lo:c2_hi]))
        if alt_c_matches:
            c2 = c2_lo + alt_c_matches[-1].end() - 1
            fg_idx = cand_fg
            break

    if c2 is None or fg_idx is None:
        return None

    # 5. CDR-L2 / FR3 boundary (conserved GVP / GIP / GVPSR / GVPDR, canonical 7 aa CDR-L2)
    fr3_lo = cdr2_start + 5
    fr3_hi = min(c2 - 20, cdr2_start + 14)
    fr3_start: int | None = None
    if fr3_hi > fr3_lo:
        fr3_match = re.search(r"G[VI][PA][DSANPR]", seq[fr3_lo:fr3_hi]) or re.search(r"G[VI]P", seq[fr3_lo:fr3_hi])
        if fr3_match is not None:
            fr3_start = fr3_lo + fr3_match.start()
    if fr3_start is None:
        fr3_start = cdr2_start + 7

    cdr3_start = c2 + 1
    if not (
        14 <= cdr1_start
        and (w1 - cdr1_start) >= 6
        and (cdr2_start - w1) >= 11
        and (fr3_start - cdr2_start) >= 5
        and (cdr3_start - fr3_start) >= 22
        and (fg_idx - cdr3_start) >= 4
        and (n - fg_idx) >= 4
    ):
        return None

    spans = [
        ("FR1", 0, cdr1_start),
        ("CDR-L1", cdr1_start, w1),
        ("FR2", w1, cdr2_start),
        ("CDR-L2", cdr2_start, fr3_start),
        ("FR3", fr3_start, cdr3_start),
        ("CDR-L3", cdr3_start, fg_idx),
        ("FR4", fg_idx, n),
    ]
    return _build_region_records(seq, "L", spans)


def annotate_antibody_regions(
    seq: str,
    chain_type: str = "H",
    is_antibody: bool = True,
    auto_detect_chain: bool = False,
) -> tuple[str, bool, list[dict[str, Any]]]:
    """Annotate FR1-FR4 and CDR1-CDR3 regions for VH/VL chains, falling back gracefully to 'Domain'."""
    default_chain = "L" if str(chain_type).upper() == "L" else "H"
    if is_antibody:
        if default_chain == "L":
            vl_regions = _segment_vl_regions(seq)
            if vl_regions is not None:
                return "L", True, vl_regions
        else:
            vh_regions = _segment_vh_regions(seq)
            if vh_regions is not None:
                return "H", True, vh_regions
            if auto_detect_chain:
                vl_regions = _segment_vl_regions(seq)
                if vl_regions is not None:
                    return "L", True, vl_regions

    fallback = _build_region_records(seq, default_chain, [("Domain", 0, len(seq))])
    return default_chain, False, fallback


def _lookup_region_for_span(
    regions: list[dict[str, Any]],
    start_pos: int,
    end_pos: int,
) -> tuple[str, bool]:
    """Return (region_name, in_cdr) for a 1-based inclusive residue span, prioritizing CDR overlaps."""
    matched_region = "Domain"
    for reg in regions:
        if reg["end"] < start_pos or reg["start"] > end_pos:
            continue
        rname = str(reg["region"])
        if rname.startswith("CDR-"):
            return rname, True
        if reg["start"] <= start_pos <= reg["end"]:
            matched_region = rname
    return matched_region, False


def _elevate_severity_for_cdr(severity: str) -> str:
    """Elevate PTM risk tier by one level when the motif resides within an antigen-binding CDR loop."""
    if severity == "Low":
        return "Medium"
    if severity == "Medium":
        return "High"
    return "High"


def _scan_ptm_liabilities(
    seq: str,
    chain: str = "H",
    regions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Scan sequence for canonical chemical degradation & PTM liabilities with chain/CDR risk annotation."""
    liabilities: list[dict[str, Any]] = []
    n = len(seq)
    region_list = regions or _build_region_records(seq, chain, [("Domain", 0, n)])

    # 1. Deamidation (NG: High; NS, NT, NN: Medium)
    for idx in range(n - 1):
        dipep = seq[idx : idx + 2]
        if dipep == "NG":
            liabilities.append(
                {
                    "type": "Deamidation",
                    "motif": dipep,
                    "position": idx + 1,
                    "end_position": idx + 2,
                    "severity": "High",
                    "recommendation": f"位置 {chain}:{idx + 1}-{idx + 2} ({dipep}) 為高風險去醯胺化熱點，建議突變為 QG / SG / NA 以抑制琥珀醯亞胺中間體形成。",
                }
            )
        elif dipep in {"NS", "NT", "NN"}:
            liabilities.append(
                {
                    "type": "Deamidation",
                    "motif": dipep,
                    "position": idx + 1,
                    "end_position": idx + 2,
                    "severity": "Medium",
                    "recommendation": f"位置 {chain}:{idx + 1}-{idx + 2} ({dipep}) 具中度去醯胺化傾向，若位於 CDR 建議評估 N->Q 或 +1 位殘基替換。",
                }
            )

    # 2. Aspartate Isomerization (DG: High; DS, DT: Medium) & Acid Cleavage (DP: Medium)
    for idx in range(n - 1):
        dipep = seq[idx : idx + 2]
        if dipep == "DG":
            liabilities.append(
                {
                    "type": "Isomerization",
                    "motif": dipep,
                    "position": idx + 1,
                    "end_position": idx + 2,
                    "severity": "High",
                    "recommendation": f"位置 {chain}:{idx + 1}-{idx + 2} ({dipep}) 為高風險天冬胺酸異構化 (isoAsp) 熱點，建議突變為 EG 或 DA/DS。",
                }
            )
        elif dipep in {"DS", "DT"}:
            liabilities.append(
                {
                    "type": "Isomerization",
                    "motif": dipep,
                    "position": idx + 1,
                    "end_position": idx + 2,
                    "severity": "Medium",
                    "recommendation": f"位置 {chain}:{idx + 1}-{idx + 2} ({dipep}) 具中度異構化風險，建議於低 pH 配方加速穩定性測試並視需要突變 D->E。",
                }
            )
        elif dipep == "DP":
            liabilities.append(
                {
                    "type": "Acid Cleavage",
                    "motif": dipep,
                    "position": idx + 1,
                    "end_position": idx + 2,
                    "severity": "Medium",
                    "recommendation": f"位置 {chain}:{idx + 1}-{idx + 2} ({dipep}) 在酸性低 pH 純化條件下易發生胜肽鍵斷裂，建議突變為 EP 或 DA。",
                }
            )

    # 3. N-linked Glycosylation sequon: N[^P][ST]
    for match in re.finditer(r"N[^P][ST]", seq):
        start = match.start() + 1
        end = match.end()
        motif = match.group(0)
        liabilities.append(
            {
                "type": "N-Glycosylation",
                "motif": motif,
                "position": start,
                "end_position": end,
                "severity": "High",
                "recommendation": f"位置 {chain}:{start}-{end} ({motif}) 符合 N-糖基化序列，若位於 Fab/CDR 將造成異質性或阻礙結合，建議突變 N->Q 或 S/T->A（保守 Fc N297 除外）。",
            }
        )

    # 4. Oxidation (Methionine M and Tryptophan W)
    for idx, ch in enumerate(seq):
        if ch == "M":
            liabilities.append(
                {
                    "type": "Oxidation",
                    "motif": "M",
                    "position": idx + 1,
                    "end_position": idx + 1,
                    "severity": "Medium",
                    "recommendation": f"位置 {chain}:{idx + 1} (Met) 易受活性氧氧化為甲硫胺酸亞碸，若位於抗原結合面建議突變為 L 或 I。",
                }
            )
        elif ch == "W":
            liabilities.append(
                {
                    "type": "Oxidation",
                    "motif": "W",
                    "position": idx + 1,
                    "end_position": idx + 1,
                    "severity": "Medium",
                    "recommendation": f"位置 {chain}:{idx + 1} (Trp) 具光氧化風險，建議評估避光配方或於非關鍵位點突變為 F/Y。",
                }
            )

    # 5. Unpaired Cysteine (odd count of Cys)
    cys_positions = [idx + 1 for idx, ch in enumerate(seq) if ch == "C"]
    if len(cys_positions) % 2 == 1:
        pos_str = ", ".join(str(p) for p in cys_positions)
        liabilities.append(
            {
                "type": "Unpaired Cysteine",
                "motif": f"C (count={len(cys_positions)})",
                "position": cys_positions[-1],
                "end_position": cys_positions[-1],
                "severity": "High",
                "recommendation": f"{chain} 鏈含奇數個半胱胺酸 ({len(cys_positions)} 個，位於 {pos_str})，未配對 Cys 易導致雙硫鍵錯配與共價聚集，建議將非保守 Cys 突變為 S 或 A。",
            }
        )

    # Annotate chain & CDR/FR region and auto-elevate severity for CDR-resident liabilities
    for item in liabilities:
        region_name, in_cdr = _lookup_region_for_span(region_list, item["position"], item["end_position"])
        orig_severity = item["severity"]
        item["chain"] = chain
        item["region"] = region_name
        item["in_cdr"] = in_cdr
        item["base_severity"] = orig_severity
        if in_cdr:
            item["severity"] = _elevate_severity_for_cdr(orig_severity)
            item["cdr_risk_elevated"] = True
            item["recommendation"] = (
                f"{item['recommendation']} 【位於 {region_name} 抗原結合區，風險與扣分權重已自動調升】"
            )
        else:
            item["cdr_risk_elevated"] = False

    severity_rank = {"High": 0, "Medium": 1, "Low": 2}
    liabilities.sort(
        key=lambda item: (
            severity_rank.get(item["severity"], 3),
            not item.get("in_cdr", False),
            item["chain"],
            item["position"],
        )
    )
    return liabilities


def _compute_aggregation_and_sap(
    seq: str,
    window: int = 7,
    chain: str = "H",
    regions: list[dict[str, Any]] | None = None,
    position_offset: int = 0,
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute 7-mer sliding-window hydropathy/SAP profile and hydrophobic aggregation hotspots."""
    n = len(seq)
    w = min(window, n)
    half = w // 2
    region_list = regions or _build_region_records(seq, chain, [("Domain", 0, n)])

    profile: list[dict[str, Any]] = []
    sap_window_scores: list[float] = []

    for i in range(n - w + 1):
        sub = seq[i : i + w]
        kd_mean = sum(_KYTE_DOOLITTLE[aa] for aa in sub) / w
        sap_mean = sum(_SAP_SCALE[aa] for aa in sub) / w
        center_idx = i + half
        chain_pos = center_idx + 1
        reg_name, _ = _lookup_region_for_span(region_list, chain_pos, chain_pos)
        profile.append(
            {
                "position": position_offset + chain_pos,
                "chain_position": chain_pos,
                "chain": chain,
                "region": reg_name,
                "residue": seq[center_idx],
                "window": sub,
                "score": round(kd_mean, 3),
                "sap_window": round(sap_mean, 3),
            }
        )
        sap_window_scores.append(sap_mean)

    # Overall SAP-like score normalized to [0.0, 1.0] (higher = stronger hydrophobic aggregation patches)
    positive_sap = [max(0.0, s) for s in sap_window_scores]
    mean_pos_sap = sum(positive_sap) / max(1, len(positive_sap))
    peak_sap = max(positive_sap) if positive_sap else 0.0
    sap_score = round(max(0.0, min(1.0, 1.45 * mean_pos_sap + 1.15 * peak_sap)), 3)

    # Identify contiguous aggregation hotspots where 7-mer Kyte-Doolittle score >= 1.15 or SAP >= 0.22
    hotspot_flags = [
        (p["score"] >= 1.15 or p["sap_window"] >= 0.22)
        for p in profile
    ]
    hotspots: list[dict[str, Any]] = []
    idx = 0
    while idx < len(hotspot_flags):
        if not hotspot_flags[idx]:
            idx += 1
            continue
        start_w = idx
        while idx < len(hotspot_flags) and hotspot_flags[idx]:
            idx += 1
        end_w = idx - 1
        seq_start = start_w + 1  # 1-based inclusive within chain
        seq_end = min(n, end_w + w)
        region_scores = [profile[k]["score"] for k in range(start_w, end_w + 1)]
        peak_score = max(region_scores)
        mean_score = sum(region_scores) / len(region_scores)
        hs_region, _ = _lookup_region_for_span(region_list, seq_start, seq_end)
        hotspots.append(
            {
                "chain": chain,
                "region": hs_region,
                "start": position_offset + seq_start,
                "end": position_offset + seq_end,
                "chain_start": seq_start,
                "chain_end": seq_end,
                "sequence": seq[seq_start - 1 : seq_end],
                "peak_score": round(peak_score, 3),
                "mean_score": round(mean_score, 3),
                "risk": "High" if peak_score >= 1.8 else "Medium",
            }
        )

    hotspots.sort(key=lambda h: h["peak_score"], reverse=True)
    return sap_score, profile, hotspots


def _compute_humanness_score(seq: str, counts: Counter[str], is_antibody: bool) -> float:
    """Estimate germline humanness / naturalness score (0-100) via composition cosine similarity and framework motifs."""
    n = len(seq)
    ref = _HUMAN_IGG_FREQ if is_antibody else _HUMAN_PROTEOME_FREQ
    obs = {aa: counts.get(aa, 0) / n for aa in STANDARD_AA}

    dot = sum(obs[aa] * ref[aa] for aa in STANDARD_AA)
    norm_obs = math.sqrt(sum(v * v for v in obs.values()))
    norm_ref = math.sqrt(sum(v * v for v in ref.values()))
    cosine_sim = dot / max(1e-12, norm_obs * norm_ref)

    # Map cosine similarity [0.55..0.98] -> [40..92]
    base_score = 40.0 + max(0.0, (cosine_sim - 0.55) / 0.43) * 52.0

    if is_antibody:
        motif_hits = sum(1 for motif in _HUMAN_AB_MOTIFS if motif in seq)
        motif_bonus = min(10.0, motif_hits * 2.5)
        score = base_score + motif_bonus
    else:
        score = base_score + 4.0

    return round(max(10.0, min(99.5, score)), 1)


def _analyze_single_chain_unit(
    seq: str,
    chain_type: str,
    is_antibody: bool,
    auto_detect_chain: bool,
    position_offset: int = 0,
) -> dict[str, Any]:
    """Compute per-chain physicochemical, CDR annotation, PTM, and SAP aggregation metrics."""
    n = len(seq)
    counts = Counter(seq)
    mw_da = sum(_AA_MW[aa] * cnt for aa, cnt in counts.items()) - (n - 1) * _WATER_MW
    pi = _compute_isoelectric_point(counts)
    net_charge_ph74 = round(_net_charge_at_ph(counts, 7.4), 2)
    net_charge_ph55 = round(_net_charge_at_ph(counts, 5.5), 2)
    gravy = round(sum(_KYTE_DOOLITTLE[aa] * cnt for aa, cnt in counts.items()) / n, 3)

    n_w = counts.get("W", 0)
    n_y = counts.get("Y", 0)
    n_c = counts.get("C", 0)
    ext_reduced = n_w * 5500 + n_y * 1490
    ext_oxidized = ext_reduced + (n_c // 2) * 125
    instability_index = _compute_instability_index(seq)
    humanness = _compute_humanness_score(seq, counts, is_antibody=is_antibody)

    resolved_chain, cdr_annotated, regions = annotate_antibody_regions(
        seq,
        chain_type=chain_type,
        is_antibody=is_antibody,
        auto_detect_chain=auto_detect_chain,
    )
    ptms = _scan_ptm_liabilities(seq, chain=resolved_chain, regions=regions)
    sap_score, profile, hotspots = _compute_aggregation_and_sap(
        seq,
        window=7,
        chain=resolved_chain,
        regions=regions,
        position_offset=position_offset,
    )
    cdrs = {
        r["region"]: r["sequence"]
        for r in regions
        if str(r["region"]).startswith("CDR-")
    }
    cdr_ptm_count = sum(1 for item in ptms if item.get("in_cdr"))

    return {
        "chain": resolved_chain,
        "seq": seq,
        "length": n,
        "counts": counts,
        "mw_da": mw_da,
        "mw_kda": round(mw_da / 1000.0, 3),
        "isoelectric_point": pi,
        "net_charge_ph74": net_charge_ph74,
        "net_charge_ph55": net_charge_ph55,
        "gravy": gravy,
        "ext_reduced": ext_reduced,
        "ext_oxidized": ext_oxidized,
        "instability_index": instability_index,
        "humanness_score": humanness,
        "cdr_annotated": cdr_annotated,
        "regions": regions,
        "cdrs": cdrs,
        "ptms": ptms,
        "cdr_ptm_count": cdr_ptm_count,
        "sap_score": sap_score,
        "profile": profile,
        "hotspots": hotspots,
    }


def _compute_3d_sasa_profile(pdb_content: str | None) -> tuple[list[dict[str, Any]], float | None]:
    """Estimate per-residue 3D relative solvent accessibility (rSASA 0..1) and SASA-weighted SAP score."""
    if not pdb_content or not pdb_content.strip():
        return [], None

    atom_coords: list[list[float]] = []
    atom_res_idx: list[int] = []
    residues: list[dict[str, Any]] = []
    res_lookup: dict[tuple[str, str, str], int] = {}

    for ln in pdb_content.splitlines():
        if ln.startswith("ENDMDL") and atom_coords:
            break
        if not ln.startswith("ATOM") or len(ln) < 54:
            continue
        alt = ln[16] if len(ln) > 16 else " "
        if alt not in (" ", "A", "1"):
            continue
        aname = ln[12:16].strip()
        elem = ln[76:78].strip() if len(ln) >= 78 else ""
        if elem.upper() in ("H", "D") or (not elem and aname.startswith("H")):
            continue
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue

        resn = ln[17:20].strip().upper()
        chain = (ln[21].strip() if len(ln) > 21 else "") or "A"
        resi = (ln[22:27].strip() if len(ln) >= 27 else ln[22:26].strip()) or "0"
        res_key = (chain, resi, resn)
        if res_key not in res_lookup:
            res_lookup[res_key] = len(residues)
            residues.append({
                "chain": chain,
                "resi": resi,
                "resn": resn,
                "aa": _AA3_TO_1.get(resn, "G"),
                "pts": [],
            })
        r_idx = res_lookup[res_key]
        residues[r_idx]["pts"].append([x, y, z])
        atom_coords.append([x, y, z])
        atom_res_idx.append(r_idx)

    if len(atom_coords) < 10 or not residues:
        return [], None

    coords_arr = np.asarray(atom_coords, dtype=np.float64)
    res_idx_arr = np.asarray(atom_res_idx, dtype=np.int32)
    tree = cKDTree(coords_arr)

    centroids = np.array([np.mean(r["pts"], axis=0) for r in residues], dtype=np.float64)
    nbr_lists = tree.query_ball_point(centroids, r=10.0)
    nbr_counts: list[int] = []
    for r_idx, idxs in enumerate(nbr_lists):
        cnt = int(np.sum(res_idx_arr[idxs] != r_idx)) if idxs else 0
        nbr_counts.append(cnt)

    lo = min(nbr_counts)
    hi = max(nbr_counts)
    span = float(hi - lo)

    profile: list[dict[str, Any]] = []
    sap_contribs: list[float] = []
    for idx, (res, cnt) in enumerate(zip(residues, nbr_counts), start=1):
        rsasa = 0.5 if span <= 0.0 else max(0.0, min(1.0, 1.0 - (cnt - lo) / span))
        aa1 = res["aa"]
        sap_pos = max(0.0, _SAP_SCALE.get(aa1, 0.0))
        contrib = sap_pos * rsasa
        sap_contribs.append(contrib)
        profile.append({
            "index": idx,
            "chain": res["chain"],
            "resi": res["resi"],
            "resn": res["resn"],
            "aa": aa1,
            "neighbor_heavy_atoms": cnt,
            "rsasa": round(rsasa, 3),
            "sap_contribution": round(contrib, 4),
            "exposed": rsasa >= 0.35,
        })

    mean_sap = sum(sap_contribs) / max(1, len(sap_contribs))
    peak_sap = max(sap_contribs) if sap_contribs else 0.0
    sasa_weighted_sap = round(min(1.0, max(0.0, 2.2 * mean_sap + 1.1 * peak_sap)), 3)
    return profile, sasa_weighted_sap


def analyze_biologic_sequence(
    sequence: str,
    name: str = "mAb-Candidate",
    is_antibody: bool = True,
    light_chain_sequence: str | None = None,
    pdb_content: str | None = None,
) -> dict[str, Any]:
    """Perform full biophysical and antibody developability profiling for single-chain or dual-chain (VH+VL) biologics.

    Args:
        sequence: Primary (or heavy-chain VH) amino acid sequence (raw or FASTA format, standard 20 amino acids).
        name: Candidate name or chain label.
        is_antibody: Whether to apply antibody-specific CDR segmentation, humanness & viscosity heuristics.
        light_chain_sequence: Optional light-chain (VL) amino acid sequence for combined Fv dual-chain evaluation.

    Returns:
        Structured dictionary with physicochemical properties, CDR/FR region annotations, PTM liabilities
        with chain/region/CDR-elevated risk, SAP aggregation profile/hotspots, viscosity risk, humanness score,
        developability score, per-chain summaries, and recommendations.
    """
    seq_primary = _clean_sequence(sequence)
    raw_light = (light_chain_sequence or "").strip()
    seq_light = _clean_sequence(raw_light) if raw_light else None
    is_dual_chain = seq_light is not None
    sasa_3d_profile, sasa_weighted_sap_score = _compute_3d_sasa_profile(pdb_content)

    primary_unit = _analyze_single_chain_unit(
        seq=seq_primary,
        chain_type="H",
        is_antibody=is_antibody,
        auto_detect_chain=not is_dual_chain,
        position_offset=0,
    )

    units: list[dict[str, Any]] = [primary_unit]
    if is_dual_chain and seq_light is not None:
        light_unit = _analyze_single_chain_unit(
            seq=seq_light,
            chain_type="L",
            is_antibody=is_antibody,
            auto_detect_chain=False,
            position_offset=primary_unit["length"],
        )
        units.append(light_unit)

    # 1. Combined physicochemical properties (single chain or dual-chain Fv)
    n = sum(u["length"] for u in units)
    counts: Counter[str] = Counter()
    for u in units:
        counts.update(u["counts"])

    mw_da = sum(u["mw_da"] for u in units)
    mw_kda = mw_da / 1000.0
    chain_counts_list = [u["counts"] for u in units]
    pi = _compute_isoelectric_point_multi(chain_counts_list)
    net_charge_ph74 = round(_net_charge_multi(chain_counts_list, 7.4), 2)
    net_charge_ph55 = round(_net_charge_multi(chain_counts_list, 5.5), 2)
    gravy = round(sum(_KYTE_DOOLITTLE[aa] * cnt for aa, cnt in counts.items()) / n, 3)

    ext_reduced = sum(u["ext_reduced"] for u in units)
    ext_oxidized = sum(u["ext_oxidized"] for u in units)
    abs_01_percent = round(ext_oxidized / max(1.0, mw_da), 3)

    aromatic_count = counts.get("F", 0) + counts.get("W", 0) + counts.get("Y", 0)
    aromaticity = round(aromatic_count / n, 4)
    instability_index = round(
        sum(u["instability_index"] * u["length"] for u in units) / max(1, n),
        2,
    )
    is_stable = instability_index < 40.0

    # 2. Combined PTM chemical degradation liabilities (with chain & CDR annotations)
    ptm_liabilities: list[dict[str, Any]] = []
    for u in units:
        ptm_liabilities.extend(u["ptms"])
    severity_rank = {"High": 0, "Medium": 1, "Low": 2}
    ptm_liabilities.sort(
        key=lambda item: (
            severity_rank.get(item["severity"], 3),
            not item.get("in_cdr", False),
            item.get("chain", "H"),
            item["position"],
        )
    )
    ptm_by_type = Counter(item["type"] for item in ptm_liabilities)
    high_ptm = sum(1 for item in ptm_liabilities if item["severity"] == "High")
    med_ptm = sum(1 for item in ptm_liabilities if item["severity"] == "Medium")
    low_ptm = sum(1 for item in ptm_liabilities if item["severity"] == "Low")
    cdr_ptm_count = sum(1 for item in ptm_liabilities if item.get("in_cdr"))

    # 3. Combined aggregation propensity & 7-mer SAP hydropathy profile
    hydropathy_profile: list[dict[str, Any]] = []
    aggregation_hotspots: list[dict[str, Any]] = []
    for u in units:
        hydropathy_profile.extend(u["profile"])
        aggregation_hotspots.extend(u["hotspots"])
    aggregation_hotspots.sort(key=lambda h: h["peak_score"], reverse=True)

    if len(units) == 1:
        sap_score = units[0]["sap_score"]
    else:
        positive_sap = [max(0.0, float(p["sap_window"])) for p in hydropathy_profile]
        mean_pos_sap = sum(positive_sap) / max(1, len(positive_sap))
        peak_sap = max(positive_sap) if positive_sap else 0.0
        sap_score = round(max(0.0, min(1.0, 1.45 * mean_pos_sap + 1.15 * peak_sap)), 3)

    # 4. Viscosity risk (electrostatic self-association + hydrophobic patchiness)
    charge_factor = max(0.0, 6.0 - net_charge_ph55) * 4.5 + max(0.0, -net_charge_ph74) * 3.5
    pi_factor = max(0.0, 7.2 - pi) * 7.5 if is_antibody else max(0.0, 6.0 - pi) * 5.0
    hydro_factor = sap_score * 48.0 + max(0.0, aromaticity - 0.11) * 180.0
    viscosity_score = round(max(5.0, min(98.0, 12.0 + charge_factor + pi_factor + hydro_factor)), 1)
    if viscosity_score >= 65.0:
        viscosity_risk = "High"
    elif viscosity_score >= 38.0:
        viscosity_risk = "Moderate"
    else:
        viscosity_risk = "Low"

    # 5. Humanness score (length-weighted across chains)
    humanness_score = round(
        sum(u["humanness_score"] * u["length"] for u in units) / max(1, n),
        1,
    )

    # 6. Overall developability score (0-100), with amplified penalty weight for CDR-resident PTMs
    high_agg = sum(1 for h in aggregation_hotspots if h["risk"] == "High")
    med_agg = len(aggregation_hotspots) - high_agg
    chain_scale = 1.0 / math.sqrt(len(units))
    ptm_penalty_raw = 0.0
    for item in ptm_liabilities:
        base_sev = item.get("base_severity", item["severity"])
        in_cdr = bool(item.get("in_cdr", False))
        if base_sev == "High":
            ptm_penalty_raw += 5.5 if in_cdr else 4.2
        elif base_sev == "Medium":
            ptm_penalty_raw += 1.8 if in_cdr else 0.55
        else:
            ptm_penalty_raw += 0.6 if in_cdr else 0.2
    ptm_penalty = min(30.0, ptm_penalty_raw * chain_scale)
    agg_penalty = min(25.0, max(0.0, sap_score - 0.25) * 42.0 + (high_agg * 4.5 + med_agg * 1.5) * chain_scale)
    instab_penalty = min(15.0, max(0.0, instability_index - 40.0) * 0.65)
    visc_penalty = min(15.0, max(0.0, viscosity_score - 42.0) * 0.28)
    gravy_penalty = min(10.0, max(0.0, gravy) * 12.0)
    human_penalty = min(12.0, max(0.0, 78.0 - humanness_score) * 0.35) if is_antibody else 0.0

    developability_score = round(
        max(10.0, min(99.0, 96.0 - ptm_penalty - agg_penalty - instab_penalty - visc_penalty - gravy_penalty - human_penalty)),
        1,
    )
    if developability_score >= 80.0:
        developability_grade = "A"
    elif developability_score >= 65.0:
        developability_grade = "B"
    elif developability_score >= 50.0:
        developability_grade = "C"
    else:
        developability_grade = "D"

    # 7. Actionable engineering recommendations
    recommendations: list[str] = []
    if cdr_ptm_count > 0:
        cdr_hits = [
            f"{p['chain']}:{p['motif']}@{p['position']}({p['region']})"
            for p in ptm_liabilities
            if p.get("in_cdr")
        ][:4]
        recommendations.append(
            f"偵測到 {cdr_ptm_count} 處落於抗原結合區 (CDR) 的 PTM 熱點（{', '.join(cdr_hits)}），已自動提升風險等級，建議優先進行保守替換並驗證結合親和力 (KD)。"
        )
    if high_ptm > 0:
        top_high = [
            f"{p['type']}({p['chain']}:{p['motif']}@{p['position']}/{p['region']})"
            for p in ptm_liabilities
            if p["severity"] == "High"
        ][:4]
        recommendations.append(
            f"優先消除 {high_ptm} 處高風險 PTM 化學降解熱點：{', '.join(top_high)}，以提升長期保存與血清穩定性。"
        )
    if aggregation_hotspots:
        top_agg = aggregation_hotspots[0]
        recommendations.append(
            f"偵測到 {len(aggregation_hotspots)} 處疏水聚集斑塊（最強區段 {top_agg['chain']}:{top_agg['chain_start']}-{top_agg['chain_end']} `{top_agg['sequence']}` [{top_agg['region']}]，峰值 {top_agg['peak_score']}），建議在非結合面引入帶電或極性殘基（如 K/R/D/E/S）降低 SAP 聚集傾向。"
        )
    if viscosity_risk == "High":
        recommendations.append(
            f"高濃度製劑黏度風險偏高（pI={pi}, pH 7.4 淨電荷={net_charge_ph74:+.2f}），建議於框架區調整表面電荷分佈（提升正電荷或消除負電聚集區）並搭配組胺酸/精胺酸緩衝液。"
        )
    elif viscosity_risk == "Moderate":
        recommendations.append(
            f"黏度風險屬中度（評分 {viscosity_score}），建議在皮下注射高濃度配方（>100 mg/mL）篩選階段進行動態光散射 (DLS) 與黏度實測。"
        )
    if not is_stable:
        recommendations.append(
            f"不穩定指數為 {instability_index}（> 40 門檻），建議針對富含 Pro/Glu/Ser/Thr 的柔性環區進行熱穩定性突變優化。"
        )
    if is_antibody and humanness_score < 75.0:
        recommendations.append(
            f"抗體人源化程度偏低（Humanness={humanness_score}），建議進行 CDR Grafting 與框架區人源化以降低臨床免疫原性風險。"
        )
    if not recommendations:
        recommendations.append("序列整體理化性質、PTM 風險與聚集傾向表現優良，可直接推進表現量測試與熱穩定性 (Tm/Tagg) 驗證。")

    # 8. Per-chain summaries and flat region annotations
    regions_all: list[dict[str, Any]] = []
    chains_summary: dict[str, dict[str, Any]] = {}
    for u in units:
        regions_all.extend(u["regions"])
        chains_summary[u["chain"]] = {
            "chain": u["chain"],
            "length": u["length"],
            "sequence": u["seq"],
            "mw_da": round(u["mw_da"], 2),
            "mw_kda": u["mw_kda"],
            "isoelectric_point": u["isoelectric_point"],
            "net_charge_ph74": u["net_charge_ph74"],
            "net_charge_ph55": u["net_charge_ph55"],
            "gravy": u["gravy"],
            "cdr_annotated": u["cdr_annotated"],
            "regions": u["regions"],
            "cdrs": u["cdrs"],
            "ptm_count": len(u["ptms"]),
            "cdr_ptm_count": u["cdr_ptm_count"],
        }

    return {
        "name": (name or "mAb-Candidate").strip() or "mAb-Candidate",
        "is_antibody": bool(is_antibody),
        "is_dual_chain": is_dual_chain,
        "length": n,
        "sequence": seq_primary,
        "light_chain_sequence": seq_light,
        "mw_da": round(mw_da, 2),
        "mw_kda": round(mw_kda, 3),
        "isoelectric_point": pi,
        "net_charge_ph74": net_charge_ph74,
        "net_charge_ph55": net_charge_ph55,
        "gravy": gravy,
        "extinction_coeff_m_inv_cm_inv": ext_oxidized,
        "extinction_coeff_reduced": ext_reduced,
        "abs_01_percent": abs_01_percent,
        "aromaticity": aromaticity,
        "instability_index": instability_index,
        "is_stable": is_stable,
        "amino_acid_composition": {aa: counts.get(aa, 0) for aa in sorted(STANDARD_AA)},
        "regions": regions_all,
        "chains": chains_summary,
        "ptm_liabilities": ptm_liabilities,
        "ptm_summary": {
            "total": len(ptm_liabilities),
            "high": high_ptm,
            "medium": med_ptm,
            "low": low_ptm,
            "cdr_ptm_count": cdr_ptm_count,
            "by_type": dict(ptm_by_type),
        },
        "sap_score": sap_score,
        "sasa_3d_profile": sasa_3d_profile,
        "sasa_weighted_sap_score": sasa_weighted_sap_score,
        "hydropathy_profile": hydropathy_profile,
        "aggregation_hotspots": aggregation_hotspots,
        "viscosity_risk": viscosity_risk,
        "viscosity_score": viscosity_score,
        "humanness_score": humanness_score,
        "developability_score": developability_score,
        "developability_grade": developability_grade,
        "engineering_recommendations": recommendations,
    }


_MUTATION_PATTERN = re.compile(r"^(?:([HL]):)?([A-Z])(\d+)([A-Z])$")


def simulate_point_mutations(
    sequence: str,
    mutations: list[str],
    name: str = "mAb-Mutant",
    is_antibody: bool = True,
    light_chain_sequence: str | None = None,
) -> dict[str, Any]:
    """Simulate engineered point mutations (e.g. 'N54Q', 'H:N54Q', 'L:D32E') and compare WT vs Mutant."""
    if not mutations:
        raise ValueError("mutations list must not be empty.")

    wt_heavy = _clean_sequence(sequence)
    raw_light = (light_chain_sequence or "").strip()
    wt_light = _clean_sequence(raw_light) if raw_light else None

    heavy_chars = list(wt_heavy)
    light_chars = list(wt_light) if wt_light is not None else None
    applied_mutations: list[dict[str, Any]] = []

    for raw_mut in mutations:
        cleaned_mut = re.sub(r"\s+", "", str(raw_mut or "")).upper()
        match = _MUTATION_PATTERN.match(cleaned_mut)
        if not match:
            raise ValueError(
                f"Invalid mutation specification '{raw_mut}'. Expected format like 'N54Q', 'H:N54Q', or 'L:D32E'."
            )
        chain_opt, wt_aa, pos_str, mut_aa = match.groups()
        chain = chain_opt or "H"
        pos = int(pos_str)
        if wt_aa not in STANDARD_AA or mut_aa not in STANDARD_AA:
            raise ValueError(f"Mutation '{raw_mut}' contains non-standard amino acid symbol.")

        if chain == "L":
            if light_chars is None:
                raise ValueError(f"Mutation '{raw_mut}' targets light chain (L), but light_chain_sequence was not provided.")
            if pos < 1 or pos > len(light_chars):
                raise ValueError(f"Mutation position L:{pos} out of range (1..{len(light_chars)}).")
            actual_aa = light_chars[pos - 1]
            if actual_aa != wt_aa:
                raise ValueError(
                    f"Wild-type residue mismatch at L:{pos} for mutation '{raw_mut}': expected '{wt_aa}', found '{actual_aa}'."
                )
            light_chars[pos - 1] = mut_aa
        else:
            if pos < 1 or pos > len(heavy_chars):
                raise ValueError(f"Mutation position H:{pos} out of range (1..{len(heavy_chars)}).")
            actual_aa = heavy_chars[pos - 1]
            if actual_aa != wt_aa:
                raise ValueError(
                    f"Wild-type residue mismatch at H:{pos} for mutation '{raw_mut}': expected '{wt_aa}', found '{actual_aa}'."
                )
            heavy_chars[pos - 1] = mut_aa

        applied_mutations.append({
            "mutation": f"{chain}:{wt_aa}{pos}{mut_aa}",
            "chain": chain,
            "position": pos,
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
        })

    mut_heavy = "".join(heavy_chars)
    mut_light = "".join(light_chars) if light_chars is not None else None

    wt_res = analyze_biologic_sequence(
        wt_heavy,
        name=f"{name}-WT",
        is_antibody=is_antibody,
        light_chain_sequence=wt_light,
    )
    mut_res = analyze_biologic_sequence(
        mut_heavy,
        name=name,
        is_antibody=is_antibody,
        light_chain_sequence=mut_light,
    )

    def _ptm_key(p: dict[str, Any]) -> tuple[str, str, int, str]:
        return (str(p.get("chain", "H")), str(p.get("type", "")), int(p.get("position", 0)), str(p.get("motif", "")))

    wt_ptm_map = {_ptm_key(p): p for p in wt_res["ptm_liabilities"]}
    mut_ptm_map = {_ptm_key(p): p for p in mut_res["ptm_liabilities"]}

    resolved_ptms = [p for k, p in wt_ptm_map.items() if k not in mut_ptm_map]
    new_ptms = [p for k, p in mut_ptm_map.items() if k not in wt_ptm_map]

    return {
        "wild_type": wt_res,
        "mutant": mut_res,
        "applied_mutations": applied_mutations,
        "delta_score": round(mut_res["developability_score"] - wt_res["developability_score"], 2),
        "delta_pi": round(mut_res["isoelectric_point"] - wt_res["isoelectric_point"], 2),
        "delta_gravy": round(mut_res["gravy"] - wt_res["gravy"], 3),
        "delta_instability_index": round(mut_res["instability_index"] - wt_res["instability_index"], 2),
        "resolved_ptms": resolved_ptms,
        "new_ptms": new_ptms,
    }
