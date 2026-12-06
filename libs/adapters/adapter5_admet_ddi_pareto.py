"""Adapter 5: ADMET -> Virtual Drug DDI Request & 5-Dimensional Pareto Frontier."""

from __future__ import annotations

from typing import Any

from libs.schemas.handoff import (
    EnzymeModulationItem,
    ParetoCandidateRow,
    VirtualDrugDDIRequest,
)

_CYP_ENZYMES = ("CYP1A2", "CYP2C9", "CYP2C19", "CYP2D6", "CYP3A4")

_DEFAULT_MPO_WEIGHTS: dict[str, float] = {
    "affinity_score": 0.25,
    "phenotype_reversal": 0.25,
    "admet_safety": 0.20,
    "synthesizability": 0.15,
    "ddi_safety": 0.15,
}


def _classify_modulation_strength(prob: float) -> tuple[str, float]:
    """Map enzyme inhibition/substrate probability to (strength, weight)."""
    if prob >= 0.80:
        return "strong", 3.0
    if prob >= 0.55:
        return "moderate", 1.5
    if prob >= 0.40:
        return "weak", 0.5
    return "none", 0.0


def _extract_enzyme_prob(endpoints: dict[str, Any], enzyme_id: str) -> float:
    nested_cyp = endpoints.get("cyp_inhibition")
    if isinstance(nested_cyp, dict) and enzyme_id in nested_cyp:
        return float(nested_cyp[enzyme_id])

    lower_key = enzyme_id.lower().replace("-", "")
    candidate_keys = [
        enzyme_id,
        f"{lower_key}_inhib_prob",
        f"{lower_key}_inhibition_prob",
        f"{lower_key}_prob",
        f"{enzyme_id}_inhib_prob",
    ]
    if enzyme_id == "P-gp":
        candidate_keys.extend(["pgp_inhib_prob", "pgp_substrate_prob", "P-gp_inhib_prob"])

    for key in candidate_keys:
        if key in endpoints and endpoints[key] is not None:
            return float(endpoints[key])
    return 0.0


def map_admet_to_virtual_ddi_request(
    mol_id: str,
    smiles: str,
    admet_endpoints: dict[str, Any],
    target_chronic_drug_ids: list[str] | None = None,
) -> VirtualDrugDDIRequest:
    """Map CYP1A2/2C9/2C19/2D6/3A4 & P-gp probabilities into a VirtualDrugDDIRequest."""
    endpoints = admet_endpoints or {}
    modulations: list[EnzymeModulationItem] = []
    metabolized_by: list[EnzymeModulationItem] = []

    for cyp in _CYP_ENZYMES:
        prob = max(0.0, min(1.0, _extract_enzyme_prob(endpoints, cyp)))
        strength, weight = _classify_modulation_strength(prob)
        if strength != "none":
            modulations.append(
                EnzymeModulationItem(
                    enzyme_id=cyp,
                    effect="inhibitor",
                    probability=round(prob, 4),
                    strength=strength,  # type: ignore[arg-type]
                    weight=weight,
                )
            )

        sub_key = f"{cyp.lower()}_substrate_prob"
        sub_prob = float(endpoints.get(sub_key, 0.0) or 0.0)
        if sub_prob <= 0.0 and cyp == "CYP3A4":
            # Reasonable substrate likelihood derived from lipophilicity/CYP3A4 interaction
            sub_prob = max(0.0, min(1.0, float(endpoints.get("cyp3a4_substrate_prob", 0.50 if prob >= 0.45 else 0.25))))
        sub_strength, sub_weight = _classify_modulation_strength(sub_prob)
        if sub_strength != "none":
            metabolized_by.append(
                EnzymeModulationItem(
                    enzyme_id=cyp,
                    effect="substrate",
                    probability=round(sub_prob, 4),
                    strength=sub_strength,  # type: ignore[arg-type]
                    weight=sub_weight,
                )
            )

    # P-gp transporter
    pgp_inhib_prob = max(
        0.0,
        min(
            1.0,
            float(
                endpoints.get("pgp_inhib_prob")
                if endpoints.get("pgp_inhib_prob") is not None
                else endpoints.get("P-gp", 0.0)
            ),
        ),
    )
    pgp_strength, pgp_weight = _classify_modulation_strength(pgp_inhib_prob)
    if pgp_strength != "none":
        modulations.append(
            EnzymeModulationItem(
                enzyme_id="P-gp",
                effect="inhibitor",
                probability=round(pgp_inhib_prob, 4),
                strength=pgp_strength,  # type: ignore[arg-type]
                weight=pgp_weight,
            )
        )

    pgp_sub_prob = max(0.0, min(1.0, float(endpoints.get("pgp_substrate_prob", 0.0) or 0.0)))
    pgp_sub_strength, pgp_sub_weight = _classify_modulation_strength(pgp_sub_prob)
    if pgp_sub_strength != "none":
        metabolized_by.append(
            EnzymeModulationItem(
                enzyme_id="P-gp",
                effect="substrate",
                probability=round(pgp_sub_prob, 4),
                strength=pgp_sub_strength,  # type: ignore[arg-type]
                weight=pgp_sub_weight,
            )
        )

    return VirtualDrugDDIRequest(
        mol_id=mol_id,
        smiles=smiles,
        enzyme_modulations=modulations,
        metabolized_by=metabolized_by,
        target_chronic_drug_ids=list(target_chronic_drug_ids or []),
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Return True if objective vector `a` Pareto-dominates `b` (all >= and at least one >)."""
    ge_all = all(x >= y for x, y in zip(a, b))
    gt_any = any(x > y for x, y in zip(a, b))
    return ge_all and gt_any


def _normalize_candidate_row(raw: ParetoCandidateRow | dict[str, Any]) -> ParetoCandidateRow:
    if isinstance(raw, ParetoCandidateRow):
        row = raw.model_copy(deep=True)
    else:
        data = dict(raw)
        if "affinity_score" not in data or float(data.get("affinity_score") or 0.0) == 0.0:
            kcal = float(data.get("docking_kcal") or data.get("boltz2_affinity_kcal") or -7.0)
            iptm = float(data.get("boltz2_iptm") or 0.7)
            # Map docking kcal (-4..-13) and ipTM (0..1) into [0, 1]
            kcal_norm = max(0.0, min(1.0, (-kcal - 4.0) / 9.0))
            data["affinity_score"] = round(0.6 * kcal_norm + 0.4 * max(0.0, min(1.0, iptm)), 4)

        if "synthesizability" not in data or float(data.get("synthesizability") or 0.0) == 0.0:
            if "sa_score" in data and data["sa_score"] is not None:
                sa = float(data["sa_score"])
                solved_bonus = 0.1 if data.get("aizynth_solved") else 0.0
                data["synthesizability"] = round(
                    max(0.0, min(1.0, (10.0 - sa) / 9.0 + solved_bonus)), 4
                )

        if "ddi_safety" not in data or float(data.get("ddi_safety") or 0.0) == 0.0:
            if "ddi_weighted_risk_score" in data and data["ddi_weighted_risk_score"] is not None:
                risk = float(data["ddi_weighted_risk_score"])
                data["ddi_safety"] = round(max(0.0, min(1.0, 1.0 - risk / 15.0)), 4)
            elif "ddi_risk_score" in data and data["ddi_risk_score"] is not None:
                risk = float(data["ddi_risk_score"])
                data["ddi_safety"] = round(max(0.0, min(1.0, 1.0 - risk / 15.0)), 4)

        row = ParetoCandidateRow.model_validate(data)
    return row


def compute_pareto_frontier(
    candidates: list[ParetoCandidateRow | dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> list[ParetoCandidateRow]:
    """Compute 5D non-dominated Pareto rank, NSGA-II crowding distance, and MPO score."""
    if not candidates:
        return []

    rows = [_normalize_candidate_row(c) for c in candidates]
    n = len(rows)
    w = dict(_DEFAULT_MPO_WEIGHTS)
    if weights:
        w.update(weights)
    w_sum = sum(w.values()) or 1.0

    vectors: list[tuple[float, float, float, float, float]] = [
        (
            float(r.affinity_score),
            float(r.phenotype_reversal),
            float(r.admet_safety),
            float(r.synthesizability),
            float(r.ddi_safety),
        )
        for r in rows
    ]

    # Fast non-dominated sorting
    domination_count = [0] * n
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(vectors[i], vectors[j]):
                dominated_sets[i].append(j)
            elif _dominates(vectors[j], vectors[i]):
                domination_count[i] += 1
        if domination_count[i] == 0:
            rows[i].pareto_rank = 1
            rows[i].is_pareto_optimal = True
            fronts[0].append(i)

    curr = 0
    while curr < len(fronts) and fronts[curr]:
        next_front: list[int] = []
        for i in fronts[curr]:
            for j in dominated_sets[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    rows[j].pareto_rank = curr + 2
                    rows[j].is_pareto_optimal = False
                    next_front.append(j)
        curr += 1
        if next_front:
            fronts.append(next_front)

    # NSGA-II crowding distance per front (finite sentinel 999.0 for boundary points for JSON/Parquet safety)
    crowding = [0.0] * n
    num_dims = 5
    for front in fronts:
        if not front:
            continue
        if len(front) <= 2:
            for idx in front:
                crowding[idx] = 999.0
            continue
        for m in range(num_dims):
            sorted_front = sorted(front, key=lambda idx: vectors[idx][m])
            f_min = vectors[sorted_front[0]][m]
            f_max = vectors[sorted_front[-1]][m]
            crowding[sorted_front[0]] = 999.0
            crowding[sorted_front[-1]] = 999.0
            span = f_max - f_min
            if span <= 1e-12:
                continue
            for pos in range(1, len(sorted_front) - 1):
                if crowding[sorted_front[pos]] >= 999.0:
                    continue
                prev_val = vectors[sorted_front[pos - 1]][m]
                next_val = vectors[sorted_front[pos + 1]][m]
                crowding[sorted_front[pos]] += (next_val - prev_val) / span

    for i, r in enumerate(rows):
        r.crowding_distance = round(crowding[i], 4)
        mpo = (
            w["affinity_score"] * vectors[i][0]
            + w["phenotype_reversal"] * vectors[i][1]
            + w["admet_safety"] * vectors[i][2]
            + w["synthesizability"] * vectors[i][3]
            + w["ddi_safety"] * vectors[i][4]
        ) / w_sum
        if not r.redline_passed:
            mpo *= 0.5
        r.mpo_score = round(mpo, 4)

    rows.sort(key=lambda r: (r.pareto_rank, -r.mpo_score, -r.crowding_distance))
    return rows
