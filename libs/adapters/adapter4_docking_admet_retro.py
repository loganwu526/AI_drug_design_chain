"""Adapter 4: Docking -> ADMET Dynamic Redlines, TxGemma TDC Prompt & AiZynthFinder."""

from __future__ import annotations

from typing import Any


def _get_float_endpoint(endpoints: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in endpoints and endpoints[key] is not None:
            return float(endpoints[key])
    return default


def _is_high_organ_sensitivity(
    organ_safety_profile: dict[str, str] | None,
    *organ_keys: str,
) -> bool:
    if not organ_safety_profile:
        return False
    lowered = {str(k).strip().lower(): str(v).strip().lower() for k, v in organ_safety_profile.items()}
    for key in organ_keys:
        val = lowered.get(key.lower(), "")
        if val in {"high", "critical", "severe", "true", "1"}:
            return True
    return False


def evaluate_admet_redlines(
    admet_endpoints: dict[str, Any],
    organ_safety_profile: dict[str, str] | None = None,
    is_cns_target: bool = False,
) -> dict[str, Any]:
    """Evaluate dynamic organ-weighted ADMET redlines and non-CNS BBB alerts."""
    endpoints = admet_endpoints or {}
    heart_high = _is_high_organ_sensitivity(organ_safety_profile, "heart", "cardiac", "cardiomyocyte")
    liver_high = _is_high_organ_sensitivity(organ_safety_profile, "liver", "hepatic", "hepatocyte")

    herg_max = 0.35 if heart_high else 0.55
    dili_max = 0.45 if liver_high else 0.65
    ames_max = 0.50
    esol_min = -6.5
    bbb_warn_threshold = 0.70

    herg_prob = _get_float_endpoint(endpoints, "herg_prob", "herg_risk", default=0.15)
    dili_prob = _get_float_endpoint(endpoints, "dili_prob", default=0.20)
    ames_prob = _get_float_endpoint(endpoints, "ames_prob", default=0.15)
    esol_logs = _get_float_endpoint(endpoints, "esol_logs", default=-3.0)
    bbb_prob = _get_float_endpoint(endpoints, "bbb_prob", default=0.30)

    violations: list[str] = []
    warnings: list[str] = []

    if herg_prob > herg_max:
        violations.append(
            f"hERG cardiotoxicity redline: {herg_prob:.3f} > {herg_max:.2f}"
            + (" (Heart High sensitivity)" if heart_high else "")
        )
    if dili_prob > dili_max:
        violations.append(
            f"DILI hepatotoxicity redline: {dili_prob:.3f} > {dili_max:.2f}"
            + (" (Liver High sensitivity)" if liver_high else "")
        )
    if ames_prob > ames_max:
        violations.append(f"AMES mutagenicity redline: {ames_prob:.3f} > {ames_max:.2f}")
    if esol_logs < esol_min:
        violations.append(f"ESOL solubility redline: {esol_logs:.3f} < {esol_min:.2f}")

    if not is_cns_target and bbb_prob > bbb_warn_threshold:
        warnings.append(
            f"Non-CNS BBB penetration warning: bbb_prob={bbb_prob:.3f} > {bbb_warn_threshold:.2f}"
        )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "warnings": warnings,
        "thresholds_used": {
            "herg_max": herg_max,
            "dili_max": dili_max,
            "ames_max": ames_max,
            "esol_min": esol_min,
            "bbb_warn_non_cns": bbb_warn_threshold,
        },
        "metrics": {
            "herg_prob": round(herg_prob, 4),
            "dili_prob": round(dili_prob, 4),
            "ames_prob": round(ames_prob, 4),
            "esol_logs": round(esol_logs, 4),
            "bbb_prob": round(bbb_prob, 4),
        },
    }


def build_txgemma_tdc_prompt(smiles: str, endpoints: dict[str, Any]) -> str:
    """Build a structured Therapeutics Data Commons (TDC) TxGemma evaluation prompt."""
    ep = endpoints or {}
    herg = _get_float_endpoint(ep, "herg_prob", "herg_risk", default=0.0)
    dili = _get_float_endpoint(ep, "dili_prob", default=0.0)
    ames = _get_float_endpoint(ep, "ames_prob", default=0.0)
    bbb = _get_float_endpoint(ep, "bbb_prob", default=0.0)
    esol = _get_float_endpoint(ep, "esol_logs", default=-3.0)
    hia = _get_float_endpoint(ep, "hia_prob", default=0.5)
    cyp3a4 = _get_float_endpoint(ep, "cyp3a4_inhib_prob", "CYP3A4", default=0.0)

    return (
        "Instructions: Evaluate small-molecule ADME-Tox liability using TDC endpoints.\n"
        f"Context: Drug SMILES={smiles}\n"
        f"Endpoints: ESOL_LogS={esol:.2f}, HIA={hia:.3f}, BBB={bbb:.3f}, "
        f"hERG={herg:.3f}, DILI={dili:.3f}, AMES={ames:.3f}, CYP3A4_Inhib={cyp3a4:.3f}.\n"
        "Question: Summarize primary safety liabilities, metabolic clearance flags, and medicinal chemistry optimization advice.\n"
        "Answer:"
    )


def build_aizynth_request(
    mol_id: str,
    smiles: str,
    time_limit: int = 60,
    max_transforms: int = 5,
) -> dict[str, Any]:
    """Build standardized retrosynthesis planning request for aizynth-worker."""
    return {
        "mol_id": str(mol_id),
        "smiles": str(smiles).strip(),
        "time_limit": max(5, int(time_limit)),
        "max_transforms": max(1, min(10, int(max_transforms))),
        "stock": "zinc",
        "expansion_policy": "uspto",
    }
