from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.database.neo4j_store import (
    SEVERITY_RANK,
    SEVERITY_ZH_MAP,
    THERAPEUTIC_EQUIV_GROUPS,
    KnowledgeGraphStore,
    kg_store,
)

router = APIRouter(prefix="/api/ddi", tags=["Virtual Drug DDI"])

NARROW_TI_DRUGS = frozenset(
    {
        "warfarin",
        "clopidogrel",
        "digoxin",
        "colchicine",
        "tacrolimus",
        "cyclosporine",
        "amiodarone",
        "apixaban",
        "rivaroxaban",
        "dabigatran",
        "simvastatin",
        "atorvastatin",
        "theophylline",
        "lithium",
    }
)


class VirtualEnzymeModulation(BaseModel):
    enzyme_id: str
    effect: Literal["inhibitor", "inducer"] = "inhibitor"
    probability: float = Field(..., ge=0.0, le=1.0)


class VirtualEnzymeSubstrate(BaseModel):
    enzyme_id: str
    role: str = "primary_substrate"
    probability: float = Field(default=0.75, ge=0.0, le=1.0)


class VirtualDrugDDIRequest(BaseModel):
    mol_id: str = Field(..., min_length=1)
    smiles: str = ""
    enzyme_modulations: list[VirtualEnzymeModulation] = Field(default_factory=list)
    metabolized_by: list[VirtualEnzymeSubstrate] = Field(default_factory=list)
    target_chronic_drug_ids: list[str] = Field(default_factory=list)


class VirtualDDIAlert(BaseModel):
    virtual_role: Literal["perpetrator", "victim"]
    enzyme_id: str
    enzyme_name: str
    mod_effect: str
    mod_strength: str
    strength_weight: float
    enzyme_prob: float
    affected_nhi_drug_id: str
    affected_drug_name_zh: str
    affected_drug_name_en: str
    affected_drug_atc: str
    interaction_mechanism_type: str
    is_prodrug_conflict: bool
    severity: Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"]
    severity_zh: str
    mechanism_zh: str
    adverse_events: list[str] = Field(default_factory=list)
    safe_alternative_ids: list[str] = Field(default_factory=list)


class VirtualSafeAlternative(BaseModel):
    for_drug_id: str
    for_drug_name_zh: str
    alternative_id: str
    alternative_name_zh: str
    alternative_name_en: str
    atc_code: str = ""
    reason_zh: str


class VirtualDrugDDIResponse(BaseModel):
    mol_id: str
    stateless: bool = True
    highest_severity: str = "NONE"
    highest_severity_zh: str = "無明顯交互作用"
    ddi_weighted_risk_score: float = 0.0
    severity_counts: dict[str, int] = Field(default_factory=dict)
    evaluated_enzymes: list[str] = Field(default_factory=list)
    alerts: list[VirtualDDIAlert] = Field(default_factory=list)
    safe_alternative_ids: list[str] = Field(default_factory=list)
    safe_alternatives: list[VirtualSafeAlternative] = Field(default_factory=list)


def _map_probability_to_strength(probability: float) -> tuple[str | None, float]:
    if probability >= 0.80:
        return "strong", 3.0
    if probability >= 0.55:
        return "moderate", 1.5
    if probability >= 0.40:
        return "weak", 0.5
    return None, 0.0


def _normalize_enzyme_id(raw_id: str, store: KnowledgeGraphStore) -> str | None:
    cleaned = raw_id.strip()
    if cleaned in store.enzymes:
        return cleaned
    lower_map = {k.lower(): k for k in store.enzymes}
    key = cleaned.lower()
    if key in lower_map:
        return lower_map[key]
    compact = key.replace("-", "").replace("_", "")
    for eid in store.enzymes:
        if eid.lower().replace("-", "").replace("_", "") == compact:
            return eid
    return None


def _collect_drug_adverse_events(drug_id: str, store: KnowledgeGraphStore) -> list[str]:
    events: list[str] = []
    if drug_id not in store.graph:
        return events
    for _, v, data in store.graph.out_edges(drug_id, data=True):
        if data.get("rel_type") == "CAUSES_RISK" and v.startswith("ae:"):
            events.append(v.removeprefix("ae:"))
    return events[:5]


def _classify_perpetrator_severity(
    strength: str,
    prob: float,
    substrate_role: str,
    drug_id: str,
) -> Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"]:
    is_primary = substrate_role in {"primary_substrate", "prodrug_activation", "substrate"}
    is_narrow_ti = drug_id in NARROW_TI_DRUGS

    if strength == "strong":
        if (is_narrow_ti and is_primary and prob >= 0.85) or (
            substrate_role == "prodrug_activation" and prob >= 0.85
        ):
            return "CONTRAINDICATED"
        if is_primary:
            return "MAJOR"
        return "MODERATE"
    if strength == "moderate":
        if is_narrow_ti and is_primary:
            return "MAJOR"
        if is_primary:
            return "MODERATE"
        return "MINOR"
    return "MINOR"


def _classify_victim_severity(
    mod_strength: str,
    virtual_role: str,
    virtual_prob: float,
) -> Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"]:
    is_primary = virtual_role in {"primary_substrate", "prodrug_activation", "substrate"}
    if mod_strength == "strong":
        if is_primary and virtual_prob >= 0.80:
            return "CONTRAINDICATED" if virtual_prob >= 0.90 else "MAJOR"
        if is_primary:
            return "MAJOR"
        return "MODERATE"
    if mod_strength == "moderate":
        return "MODERATE" if is_primary else "MINOR"
    return "MINOR"


def _find_hop3_safe_alternatives(
    affected_drug_id: str,
    virtual_modulated_enzymes: dict[str, tuple[str, str]],
    virtual_substrate_enzymes: dict[str, tuple[str, float]],
    store: KnowledgeGraphStore,
) -> list[VirtualSafeAlternative]:
    target_drug = store.drugs.get(affected_drug_id)
    if not target_drug:
        return []

    target_group = target_drug.get("therapeutic_group")
    target_indications = set(target_drug.get("indications_zh", []))
    candidates: list[tuple[int, VirtualSafeAlternative]] = []

    for cand_id, cand_drug in store.drugs.items():
        if cand_id == affected_drug_id:
            continue
        cand_group = cand_drug.get("therapeutic_group")
        shared_inds = sorted(target_indications & set(cand_drug.get("indications_zh", [])))
        if not ((target_group and cand_group == target_group) or shared_inds):
            continue

        # Ensure candidate is NOT metabolized primarily via virtual drug's inhibited/induced enzymes
        conflict_sub = False
        for sub in cand_drug.get("metabolized_by", []):
            eid = _normalize_enzyme_id(sub.get("enzyme", ""), store)
            if eid and eid in virtual_modulated_enzymes:
                _, strength = virtual_modulated_enzymes[eid]
                role = sub.get("role", "substrate")
                if strength in {"strong", "moderate"} and role in {
                    "primary_substrate",
                    "prodrug_activation",
                    "substrate",
                }:
                    conflict_sub = True
                    break
        if conflict_sub:
            continue

        # Ensure candidate does NOT strongly/moderately modulate virtual drug's substrate enzymes
        conflict_mod = False
        for mod in cand_drug.get("modulates", []):
            eid = _normalize_enzyme_id(mod.get("enzyme", ""), store)
            if eid and eid in virtual_substrate_enzymes:
                if mod.get("strength") in {"strong", "moderate"}:
                    conflict_mod = True
                    break
        if conflict_mod:
            continue

        tier = 0 if (target_group and cand_group == target_group) else 1
        group_label = (
            THERAPEUTIC_EQUIV_GROUPS[target_group][0]
            if target_group and target_group in THERAPEUTIC_EQUIV_GROUPS
            else "同適應症治療組"
        )
        candidates.append(
            (
                tier,
                VirtualSafeAlternative(
                    for_drug_id=affected_drug_id,
                    for_drug_name_zh=target_drug["name_zh"],
                    alternative_id=cand_id,
                    alternative_name_zh=cand_drug["name_zh"],
                    alternative_name_en=cand_drug["name_en"],
                    atc_code=cand_drug.get("atc_code", ""),
                    reason_zh=(
                        f"屬{group_label}，經圖譜 3-Hop 驗證不經受影響酵素代謝且不干擾候選新藥清除。"
                    ),
                ),
            )
        )

    candidates.sort(key=lambda item: (item[0], item[1].alternative_id))
    return [alt for _, alt in candidates[:3]]


def screen_virtual_drug_ddi(
    req: VirtualDrugDDIRequest,
    store: KnowledgeGraphStore = kg_store,
) -> VirtualDrugDDIResponse:
    """Stateless bidirectional 2-Hop virtual drug DDI screening without mutating kg_store."""
    target_filter = (
        {d.strip().lower() for d in req.target_chronic_drug_ids if d.strip().lower() in store.drugs}
        if req.target_chronic_drug_ids
        else set(store.drugs.keys())
    )

    virtual_mod_map: dict[str, tuple[str, str]] = {}
    parsed_mods: list[tuple[str, str, str, float, float]] = []
    for item in req.enzyme_modulations:
        eid = _normalize_enzyme_id(item.enzyme_id, store)
        if not eid:
            continue
        strength, weight = _map_probability_to_strength(item.probability)
        if not strength:
            continue
        virtual_mod_map[eid] = (item.effect, strength)
        parsed_mods.append((eid, item.effect, strength, weight, item.probability))

    virtual_sub_map: dict[str, tuple[str, float]] = {}
    parsed_subs: list[tuple[str, str, str, float, float]] = []
    for item in req.metabolized_by:
        eid = _normalize_enzyme_id(item.enzyme_id, store)
        if not eid:
            continue
        strength, weight = _map_probability_to_strength(item.probability)
        if not strength:
            continue
        virtual_sub_map[eid] = (item.role, item.probability)
        parsed_subs.append((eid, item.role, strength, weight, item.probability))

    alerts: list[VirtualDDIAlert] = []
    safe_alt_map: dict[str, VirtualSafeAlternative] = {}
    evaluated_enzymes: set[str] = set()
    seen_alert_keys: set[tuple[str, str, str]] = set()

    # Direction A: Virtual drug acts as Perpetrator modulating Enzyme -> chronic Drug substrates
    for eid, effect, strength, weight, prob in parsed_mods:
        evaluated_enzymes.add(eid)
        enz_key = f"enzyme:{eid}"
        if enz_key not in store.graph:
            continue
        enz_name = store.enzymes.get(eid, {}).get("name", eid)

        for u, _, data in store.graph.in_edges(enz_key, data=True):
            if u not in target_filter or data.get("rel_type") != "METABOLIZED_BY":
                continue
            drug_rec = store.drugs.get(u)
            if not drug_rec:
                continue

            sub_role = data.get("properties", {}).get("role", "substrate")
            severity = _classify_perpetrator_severity(strength, prob, sub_role, u)
            is_prodrug = sub_role == "prodrug_activation"

            if is_prodrug:
                mech_type = "prodrug_activation"
                mech_zh = (
                    f"候選新藥 {req.mol_id} 預測為 {enz_name} {strength} ({prob:.2f}) {effect}，"
                    f"可能干擾前驅藥 {drug_rec['name_zh']} ({drug_rec['name_en']}) 活化為活性代謝物，導致療效下降或失靈。"
                )
            elif effect == "inhibitor":
                mech_type = "concentration_elevation"
                mech_zh = (
                    f"候選新藥 {req.mol_id} 預測為 {enz_name} {strength} ({prob:.2f}) 抑制劑，"
                    f"可能使依賴 {enz_name} 代謝/轉運之 {drug_rec['name_zh']} ({drug_rec['name_en']}) 血中濃度升高並增加毒性風險。"
                )
            else:
                mech_type = "concentration_reduction"
                mech_zh = (
                    f"候選新藥 {req.mol_id} 預測為 {enz_name} {strength} ({prob:.2f}) 誘導劑，"
                    f"可能加速 {drug_rec['name_zh']} ({drug_rec['name_en']}) 清除並減弱臨床療效。"
                )

            dedup_key = ("perpetrator", eid, u)
            if dedup_key in seen_alert_keys:
                continue
            seen_alert_keys.add(dedup_key)

            alts = (
                _find_hop3_safe_alternatives(u, virtual_mod_map, virtual_sub_map, store)
                if severity in {"CONTRAINDICATED", "MAJOR", "MODERATE"}
                else []
            )
            for alt in alts:
                safe_alt_map[f"{alt.for_drug_id}:{alt.alternative_id}"] = alt

            alerts.append(
                VirtualDDIAlert(
                    virtual_role="perpetrator",
                    enzyme_id=eid,
                    enzyme_name=enz_name,
                    mod_effect=effect,
                    mod_strength=strength,
                    strength_weight=weight,
                    enzyme_prob=round(prob, 4),
                    affected_nhi_drug_id=u,
                    affected_drug_name_zh=drug_rec["name_zh"],
                    affected_drug_name_en=drug_rec["name_en"],
                    affected_drug_atc=drug_rec.get("atc_code", ""),
                    interaction_mechanism_type=mech_type,
                    is_prodrug_conflict=is_prodrug,
                    severity=severity,
                    severity_zh=SEVERITY_ZH_MAP.get(severity, "中度交互作用"),
                    mechanism_zh=mech_zh,
                    adverse_events=_collect_drug_adverse_events(u, store),
                    safe_alternative_ids=[a.alternative_id for a in alts],
                )
            )

    # Direction B: Chronic Drug modulators act as Perpetrator -> Virtual drug Victim substrate
    for eid, v_role, _, _, v_prob in parsed_subs:
        evaluated_enzymes.add(eid)
        enz_key = f"enzyme:{eid}"
        if enz_key not in store.graph:
            continue
        enz_name = store.enzymes.get(eid, {}).get("name", eid)

        for u, _, data in store.graph.in_edges(enz_key, data=True):
            if u not in target_filter or data.get("rel_type") != "MODULATES":
                continue
            drug_rec = store.drugs.get(u)
            if not drug_rec:
                continue

            props = data.get("properties", {})
            mod_effect = props.get("effect", "inhibitor")
            mod_strength = props.get("strength", "moderate")
            if mod_strength == "weak" and v_role not in {"primary_substrate", "prodrug_activation"}:
                continue

            strength_weight = {"strong": 3.0, "moderate": 1.5, "weak": 0.5}.get(mod_strength, 1.0)
            severity = _classify_victim_severity(mod_strength, v_role, v_prob)
            is_prodrug = v_role == "prodrug_activation"

            if is_prodrug:
                mech_type = "prodrug_activation"
                mech_zh = (
                    f"健保併用藥 {drug_rec['name_zh']} ({drug_rec['name_en']}) 為 {enz_name} {mod_strength} {mod_effect}，"
                    f"可能幹擾前驅態候選新藥 {req.mol_id} 經 {enz_name} 轉化為活性成分。"
                )
            elif mod_effect == "inhibitor":
                mech_type = "concentration_elevation"
                mech_zh = (
                    f"健保併用藥 {drug_rec['name_zh']} ({drug_rec['name_en']}) 為 {enz_name} {mod_strength} 抑制劑，"
                    f"可能阻斷候選新藥 {req.mol_id} ({v_role}, p={v_prob:.2f}) 清除，導致新藥暴露量升高。"
                )
            else:
                mech_type = "concentration_reduction"
                mech_zh = (
                    f"健保併用藥 {drug_rec['name_zh']} ({drug_rec['name_en']}) 為 {enz_name} {mod_strength} 誘導劑，"
                    f"可能加速候選新藥 {req.mol_id} ({v_role}, p={v_prob:.2f}) 代謝清除而降低藥效。"
                )

            dedup_key = ("victim", eid, u)
            if dedup_key in seen_alert_keys:
                continue
            seen_alert_keys.add(dedup_key)

            alts = (
                _find_hop3_safe_alternatives(u, virtual_mod_map, virtual_sub_map, store)
                if severity in {"CONTRAINDICATED", "MAJOR", "MODERATE"}
                else []
            )
            for alt in alts:
                safe_alt_map[f"{alt.for_drug_id}:{alt.alternative_id}"] = alt

            alerts.append(
                VirtualDDIAlert(
                    virtual_role="victim",
                    enzyme_id=eid,
                    enzyme_name=enz_name,
                    mod_effect=mod_effect,
                    mod_strength=mod_strength,
                    strength_weight=strength_weight,
                    enzyme_prob=round(v_prob, 4),
                    affected_nhi_drug_id=u,
                    affected_drug_name_zh=drug_rec["name_zh"],
                    affected_drug_name_en=drug_rec["name_en"],
                    affected_drug_atc=drug_rec.get("atc_code", ""),
                    interaction_mechanism_type=mech_type,
                    is_prodrug_conflict=is_prodrug,
                    severity=severity,
                    severity_zh=SEVERITY_ZH_MAP.get(severity, "中度交互作用"),
                    mechanism_zh=mech_zh,
                    adverse_events=_collect_drug_adverse_events(u, store),
                    safe_alternative_ids=[a.alternative_id for a in alts],
                )
            )

    alerts.sort(
        key=lambda a: (
            SEVERITY_RANK.get(a.severity, 99),
            -a.strength_weight,
            -a.enzyme_prob,
            a.affected_nhi_drug_id,
        )
    )

    counts = {
        "CONTRAINDICATED": sum(1 for a in alerts if a.severity == "CONTRAINDICATED"),
        "MAJOR": sum(1 for a in alerts if a.severity == "MAJOR"),
        "MODERATE": sum(1 for a in alerts if a.severity == "MODERATE"),
        "MINOR": sum(1 for a in alerts if a.severity == "MINOR"),
    }
    weighted_score = round(
        10.0 * counts["CONTRAINDICATED"]
        + 4.0 * counts["MAJOR"]
        + 1.0 * counts["MODERATE"]
        + 0.25 * counts["MINOR"],
        3,
    )
    highest_sev = alerts[0].severity if alerts else "NONE"

    unique_alt_ids = list(
        dict.fromkeys(alt.alternative_id for alt in safe_alt_map.values())
    )

    return VirtualDrugDDIResponse(
        mol_id=req.mol_id,
        stateless=True,
        highest_severity=highest_sev,
        highest_severity_zh=SEVERITY_ZH_MAP.get(highest_sev, "無明顯交互作用"),
        ddi_weighted_risk_score=weighted_score,
        severity_counts=counts,
        evaluated_enzymes=sorted(evaluated_enzymes),
        alerts=alerts,
        safe_alternative_ids=unique_alt_ids,
        safe_alternatives=list(safe_alt_map.values()),
    )


@router.post("/virtual-screen", response_model=VirtualDrugDDIResponse)
def virtual_screen_ddi(req: VirtualDrugDDIRequest) -> VirtualDrugDDIResponse:
    """Stateless 2-Hop virtual candidate drug DDI screening against Taiwan NHI KG."""
    return screen_virtual_drug_ddi(req, store=kg_store)
