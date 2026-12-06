"""Target druggability scoring and direction-coupled modality decision engine."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote_plus

from backend.services.external_apis import fetch_target_knowledge

_LINEAGE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "myeloid": ("macrophage", "monocyte", "microglia", "dendritic", "neutrophil", "myeloid", "kupffer"),
    "lymphoid": ("t_cell", "tcell", "cd8", "cd4", "th17", "treg", "b_cell", "nk_", "ilc", "lymphoid"),
    "glia": ("microglia", "astrocyte", "oligodendrocyte", "neuron", "glia", "cns"),
    "endocrine": ("beta_cell", "alpha_cell", "pancreatic", "islet", "endocrine"),
    "hepatic": ("hepatocyte", "cholangiocyte", "liver", "hepatic"),
    "epithelial": ("enterocyte", "epithelial", "keratinocyte", "colonocyte", "goblet", "alveolar"),
}


def _normalize_direction(direction: str | None) -> str:
    val = (direction or "upregulation").strip().lower()
    if any(tok in val for tok in ("down", "loss", "lof", "repress", "decrease", "hypo")):
        return "downregulation"
    return "upregulation"


def _clamp_score(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return round(max(low, min(high, float(value))), 1)


def _infer_lineage_tags(text: str) -> set[str]:
    lowered = text.lower()
    tags: set[str] = set()
    for lineage, keywords in _LINEAGE_KEYWORDS.items():
        if any(kw in lowered for kw in keywords):
            tags.add(lineage)
    if "myeloid" in tags or "lymphoid" in tags:
        tags.add("immune")
    return tags


def _try_adapter_cell_state_lineage(cell_state: str) -> set[str]:
    """Lazily query backend.engine.adapter if available, without hard coupling."""
    try:
        from backend.engine.adapter import get_adapter

        adapter = get_adapter()
        if hasattr(adapter, "get_cell_state_catalog"):
            catalog = adapter.get_cell_state_catalog()
            for item in catalog:
                if item.get("cell_state_id") == cell_state:
                    combined = f"{item.get('cell_state_id', '')} {item.get('tissue', '')} {item.get('lineage', '')}"
                    return _infer_lineage_tags(combined)
    except Exception:
        pass
    return set()


def _compute_cell_state_specificity(
    knowledge: dict[str, Any],
    cell_state: str,
    causal_prob: float,
) -> float:
    primary_states = [s.lower() for s in knowledge.get("primary_cell_states", [])]
    cs_norm = (cell_state or "").strip().lower()

    if cs_norm in primary_states:
        rank_bonus = 6.0 if cs_norm == primary_states[0] else 0.0
        return _clamp_score(84.0 + rank_bonus + (causal_prob * 6.0))

    target_tags: set[str] = set()
    for s in knowledge.get("primary_cell_states", []):
        target_tags.update(_infer_lineage_tags(s))
    for lin in knowledge.get("related_lineages", []):
        target_tags.add(lin.lower())
        target_tags.update(_infer_lineage_tags(lin))

    query_tags = _infer_lineage_tags(cell_state) | _try_adapter_cell_state_lineage(cell_state)
    overlap = target_tags & query_tags
    if overlap:
        return _clamp_score(70.0 + min(10.0, len(overlap) * 4.0) + causal_prob * 4.0)

    return _clamp_score(44.0 + causal_prob * 10.0)


def _classify_target_architecture(protein_class: str) -> str:
    lower = protein_class.lower()
    if "transcription factor" in lower or "scaffold" in lower or "adaptor" in lower:
        return "tf_or_scaffold"
    if "intracellular" in lower:
        return "kinase_or_enzyme"
    if "receptor" in lower or "cytokine" in lower or "lipoprotein" in lower or "secreted" in lower:
        return "surface_or_secreted"
    return "kinase_or_enzyme"


def _build_modality_recommendations(
    gene_symbol: str,
    direction: str,
    protein_class: str,
    sm_score: float,
    bio_score: float,
) -> list[dict[str, Any]]:
    arch = _classify_target_architecture(protein_class)
    recs: list[dict[str, Any]] = []

    if direction == "upregulation":
        if arch == "kinase_or_enzyme":
            recs.extend(
                [
                    {
                        "modality": "Small Molecule Inhibitor",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(82.0, sm_score)),
                        "rationale": (
                            f"{gene_symbol} encodes a {protein_class} with a ligandable catalytic/allosteric "
                            "pocket, making selective small-molecule inhibition ideal for suppressing pathogenic upregulation."
                        ),
                        "required_action": "Inhibit enzymatic/signaling activity",
                    },
                    {
                        "modality": "PROTAC / Targeted Protein Degrader",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(78.0, (sm_score + bio_score) / 2.0)),
                        "rationale": (
                            f"Event-driven degradation eliminates both catalytic and non-catalytic scaffolding "
                            f"functions of overexpressed {gene_symbol}."
                        ),
                        "required_action": "Ubiquitin-proteasome target degradation",
                    },
                    {
                        "modality": "siRNA / Antisense Oligonucleotide (ASO)",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(76.0),
                        "rationale": (
                            f"Post-transcriptional mRNA knockdown reduces {gene_symbol} expression prior to translation."
                        ),
                        "required_action": "Silence target mRNA transcript",
                    },
                    {
                        "modality": "Enhancer CRISPRi / Epigenetic Silencer",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(72.0),
                        "rationale": (
                            f"Cell-state-restricted epigenetic repression can normalize disease-specific {gene_symbol} enhancer drive."
                        ),
                        "required_action": "Repress disease-specific cis-regulatory enhancer",
                    },
                ]
            )
        elif arch == "surface_or_secreted":
            sm_priority = "Primary" if sm_score >= 74.0 else "Secondary"
            recs.extend(
                [
                    {
                        "modality": "Monoclonal Antibody / Neutralizing Biologic",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(86.0, bio_score)),
                        "rationale": (
                            f"{gene_symbol} ({protein_class}) is accessible extracellularly or on the plasma membrane, "
                            "supporting high-specificity antibody blockade against pathological upregulation."
                        ),
                        "required_action": "Block receptor signaling or neutralize secreted protein",
                    },
                    {
                        "modality": "siRNA / Antisense Oligonucleotide (ASO)",
                        "priority": "Primary" if bio_score >= 88.0 else "Secondary",
                        "fit_score": _clamp_score(84.0 if "secreted" in protein_class.lower() else 78.0),
                        "rationale": (
                            f"Long-acting nucleic acid silencing lowers pathogenic {gene_symbol} synthesis at the transcriptional source."
                        ),
                        "required_action": "Silence target mRNA transcript",
                    },
                    {
                        "modality": "Small Molecule / Macrocyclic Peptide Inhibitor",
                        "priority": sm_priority,
                        "fit_score": _clamp_score(sm_score),
                        "rationale": (
                            f"Oral small-molecule or macrocyclic peptide antagonist targeting {gene_symbol} protein-protein interface."
                        ),
                        "required_action": "Inhibit ligand-receptor interaction",
                    },
                ]
            )
        else:  # tf_or_scaffold
            recs.extend(
                [
                    {
                        "modality": "PROTAC / Molecular Glue Degrader",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(84.0, bio_score + 4.0)),
                        "rationale": (
                            f"{gene_symbol} ({protein_class}) lacks a deep classical active site; induced proximity "
                            "degradation directly clears pathogenic protein excess."
                        ),
                        "required_action": "Degrade upregulated transcription factor / scaffold",
                    },
                    {
                        "modality": "siRNA / Antisense Oligonucleotide (ASO)",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(81.0, bio_score)),
                        "rationale": (
                            f"Oligonucleotide knockdown bypasses intracellular pocket constraints to directly suppress {gene_symbol} mRNA."
                        ),
                        "required_action": "Knock down upregulated mRNA",
                    },
                    {
                        "modality": "Enhancer CRISPRi / Epigenetic Silencer",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(78.0),
                        "rationale": (
                            f"Targeting the causal non-coding enhancer selectively dampens pathogenic {gene_symbol} induction in disease cells."
                        ),
                        "required_action": "Attenuate cis-regulatory enhancer activity",
                    },
                    {
                        "modality": "Small Molecule Inhibitor (Upstream / Co-factor)",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(max(52.0, sm_score)),
                        "rationale": (
                            f"Direct orthosteric pocket tractability is limited for {gene_symbol}; indirect inhibition "
                            "via upstream kinases or BET/chromatin co-factors is actionable."
                        ),
                        "required_action": "Inhibit upstream regulatory pathway",
                    },
                ]
            )

        recs.extend(
            [
                {
                    "modality": "Small Molecule Agonist / Allosteric Activator",
                    "priority": "Contraindicated",
                    "fit_score": 8.0,
                    "rationale": (
                        f"Variant causes pathogenic upregulation of {gene_symbol}; pharmacological agonism would "
                        "amplify disease-driving signaling."
                    ),
                    "required_action": "Contraindicated — avoid target activation",
                },
                {
                    "modality": "CRISPRa / mRNA Replacement Therapy",
                    "priority": "Contraindicated",
                    "fit_score": 5.0,
                    "rationale": (
                        f"Transcriptional activation or exogenous mRNA delivery directly opposes the therapeutic goal "
                        f"of suppressing overexpressed {gene_symbol}."
                    ),
                    "required_action": "Contraindicated — avoid further overexpression",
                },
            ]
        )
    else:  # downregulation
        if arch == "surface_or_secreted":
            recs.extend(
                [
                    {
                        "modality": "Agonist Monoclonal Antibody / Receptor Agonist",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(86.0, bio_score)),
                        "rationale": (
                            f"{gene_symbol} exhibits pathogenic downregulation/hypofunction; agonist biologics restore "
                            "protective receptor signaling."
                        ),
                        "required_action": "Activate / agonize protective target pathway",
                    },
                    {
                        "modality": "Small Molecule Stabilizer / Allosteric Agonist",
                        "priority": "Primary" if sm_score >= 65.0 else "Secondary",
                        "fit_score": _clamp_score(max(68.0, sm_score + 6.0)),
                        "rationale": (
                            f"Oral allosteric agonist or pharmacological chaperone stabilizes {gene_symbol} signaling output."
                        ),
                        "required_action": "Stabilize and activate protein function",
                    },
                    {
                        "modality": "mRNA / AAV Gene Replacement Therapy",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(79.0),
                        "rationale": (
                            f"Supplements functional {gene_symbol} protein levels to rescue loss-of-expression deficit."
                        ),
                        "required_action": "Restore target expression level",
                    },
                    {
                        "modality": "CRISPRa / Enhancer Activation",
                        "priority": "Secondary",
                        "fit_score": _clamp_score(75.0),
                        "rationale": (
                            f"Endogenous promoter/enhancer activation elevates physiological {gene_symbol} transcription."
                        ),
                        "required_action": "Activate endogenous gene transcription",
                    },
                ]
            )
        else:
            recs.extend(
                [
                    {
                        "modality": "Small Molecule Stabilizer / Downstream Pathway Agonist",
                        "priority": "Primary" if sm_score >= 58.0 else "Secondary",
                        "fit_score": _clamp_score(max(70.0, sm_score + 18.0)),
                        "rationale": (
                            f"For downregulated {gene_symbol} ({protein_class}), small-molecule protein stabilizers or "
                            "downstream pathway agonists (e.g., incretin/signaling mimetics) restore functional output."
                        ),
                        "required_action": "Stabilize target or agonize downstream effector",
                    },
                    {
                        "modality": "CRISPRa / Epigenetic Enhancer Activation",
                        "priority": "Primary",
                        "fit_score": _clamp_score(max(84.0, bio_score + 4.0)),
                        "rationale": (
                            f"Targeted transcriptional activation rescues cis-regulatory {gene_symbol} loss in affected cells."
                        ),
                        "required_action": "Upregulate endogenous transcription via CRISPRa",
                    },
                    {
                        "modality": "mRNA / Tissue-Targeted AAV Gene Therapy",
                        "priority": "Primary" if arch == "tf_or_scaffold" else "Secondary",
                        "fit_score": _clamp_score(81.0),
                        "rationale": (
                            f"Direct transcript or vector delivery replenishes depleted {gene_symbol} protein pools."
                        ),
                        "required_action": "Restore functional protein abundance",
                    },
                ]
            )

        recs.extend(
            [
                {
                    "modality": "Small Molecule Inhibitor / Antagonist",
                    "priority": "Contraindicated",
                    "fit_score": 6.0,
                    "rationale": (
                        f"{gene_symbol} is already downregulated in the disease state; inhibiting residual activity "
                        "will exacerbate target deficiency."
                    ),
                    "required_action": "Contraindicated — avoid target inhibition",
                },
                {
                    "modality": "PROTAC Degrader / Knockdown siRNA / CRISPRi",
                    "priority": "Contraindicated",
                    "fit_score": 4.0,
                    "rationale": (
                        f"Degrading or silencing {gene_symbol} deepens the loss-of-expression pathology."
                    ),
                    "required_action": "Contraindicated — avoid degradation or silencing",
                },
            ]
        )

    priority_rank = {"Primary": 0, "Secondary": 1, "Contraindicated": 2}
    recs.sort(key=lambda item: (priority_rank.get(item["priority"], 9), -item["fit_score"]))
    return recs


def _format_compounds(
    raw_compounds: list[dict[str, Any]],
    direction: str,
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for comp in raw_compounds:
        polarity = str(comp.get("action_polarity", "inhibitory")).lower()
        if direction == "upregulation":
            direction_match = polarity in ("inhibitory", "inhibitor", "degrader", "antagonist")
        else:
            direction_match = polarity in ("activating", "activator", "agonist", "stabilizer")

        formatted.append(
            {
                "name": str(comp.get("name", "Unknown Compound")),
                "chembl_id": str(comp.get("chembl_id", "CHEMBL0")),
                "mechanism": str(comp.get("mechanism", "Targeted modulator")),
                "max_phase": int(comp.get("max_phase", 0)),
                "pchembl": float(comp["pchembl"]) if comp.get("pchembl") is not None else None,
                "direction_match": direction_match,
                "indication": str(comp.get("indication", "Translational Evaluation")),
            }
        )

    formatted.sort(key=lambda item: (not item["direction_match"], -item["max_phase"]))
    return formatted


def _try_structure_pocket_score(gene_symbol: str, *, allow_live_api: bool) -> float | None:
    """Safely retrieve AlphaFold pocket druggability score without introducing hard latency."""
    try:
        from backend.services.structure_service import (
            _CURATED_PROTEINS,
            get_target_structure_metadata,
        )

        if gene_symbol in _CURATED_PROTEINS or allow_live_api:
            meta = get_target_structure_metadata(gene_symbol)
            val = meta.get("pocket_druggability_score")
            return float(val) if val is not None else None
    except Exception:
        pass
    return None


def _compute_organ_safety_penalty(organ_profile: list[dict[str, Any]]) -> tuple[float, int, int]:
    """Derive dynamic safety penalty from High/Moderate organ toxicity flags."""
    high_count = sum(1 for o in organ_profile if str(o.get("toxicity_risk", "")).lower() == "high")
    mod_count = sum(1 for o in organ_profile if str(o.get("toxicity_risk", "")).lower() == "moderate")
    penalty = min(30.0, high_count * 12.0 + mod_count * 3.5)
    return round(penalty, 1), high_count, mod_count


def evaluate_target_druggability(
    gene_symbol: str,
    direction: str = "upregulation",
    cell_state: str = "Inflammatory_Macrophage",
    causal_prob: float = 0.92,
    *,
    allow_live_api: bool = True,
) -> dict[str, Any]:
    """Evaluate 6-axis druggability, modality fit, compounds, organ safety, and score breakdown."""
    symbol = (gene_symbol or "ETS2").strip().upper()
    norm_direction = _normalize_direction(direction)
    clamped_causal = max(0.0, min(1.0, float(causal_prob)))

    knowledge = fetch_target_knowledge(symbol, allow_live=allow_live_api)
    ensembl_id = str(knowledge["ensembl_id"])
    ot_score = float(knowledge.get("open_targets_score", 0.72))
    tractability = knowledge.get("tractability_scores", {})
    organ_profile = list(knowledge.get("organ_safety_profile", []))

    genetic_causality = _clamp_score((0.55 * clamped_causal + 0.45 * ot_score) * 100.0)
    cell_state_specificity = _compute_cell_state_specificity(knowledge, cell_state, clamped_causal)

    base_sm = float(tractability.get("small_molecule", 55.0))
    base_bio = float(tractability.get("biologics_protac", 76.0))
    structure_pocket_score = _try_structure_pocket_score(symbol, allow_live_api=allow_live_api)
    if structure_pocket_score is not None:
        sm_tractability = _clamp_score(0.80 * base_sm + 0.20 * structure_pocket_score)
        bio_tractability = _clamp_score(0.90 * base_bio + 0.10 * structure_pocket_score)
    else:
        sm_tractability = _clamp_score(base_sm)
        bio_tractability = _clamp_score(base_bio)

    base_safety = float(tractability.get("safety_margin", 72.0))
    organ_penalty, high_risk_organs, mod_risk_organs = _compute_organ_safety_penalty(organ_profile)

    gnomad_constraint = dict(knowledge.get("gnomad_constraint") or {})
    pli = gnomad_constraint.get("pli")
    loeuf = gnomad_constraint.get("loeuf")
    constraint_penalty = 0.0
    if norm_direction == "upregulation":
        # Highly constrained essential genes carry systemic inhibition caution
        if (loeuf is not None and float(loeuf) < 0.35) or (pli is not None and float(pli) >= 0.90):
            constraint_penalty = 5.0

    safety_margin = _clamp_score(base_safety - organ_penalty - constraint_penalty, low=15.0, high=100.0)
    clinical_precedence = _clamp_score(float(tractability.get("clinical_precedence", 50.0)))

    radar_scores = {
        "genetic_causality": genetic_causality,
        "cell_state_specificity": cell_state_specificity,
        "small_molecule_tractability": sm_tractability,
        "biologics_protac_tractability": bio_tractability,
        "safety_margin": safety_margin,
        "clinical_precedence": clinical_precedence,
    }

    best_tractability = max(sm_tractability, bio_tractability)
    weights = {
        "genetic_causality": 0.28,
        "cell_state_specificity": 0.22,
        "best_tractability": 0.20,
        "safety_margin": 0.16,
        "clinical_precedence": 0.14,
    }
    overall_priority_score = _clamp_score(
        weights["genetic_causality"] * genetic_causality
        + weights["cell_state_specificity"] * cell_state_specificity
        + weights["best_tractability"] * best_tractability
        + weights["safety_margin"] * safety_margin
        + weights["clinical_precedence"] * clinical_precedence
    )

    protein_class = str(knowledge.get("protein_class", "Intracellular Signaling Regulator"))
    modality_recommendations = _build_modality_recommendations(
        symbol,
        norm_direction,
        protein_class,
        sm_tractability,
        bio_tractability,
    )
    known_compounds = _format_compounds(knowledge.get("compounds", []), norm_direction)

    target_chembl_id = knowledge.get("target_chembl_id")
    chembl_link = (
        f"https://www.ebi.ac.uk/chembl/explore/target/{target_chembl_id}"
        if target_chembl_id and str(target_chembl_id).startswith("CHEMBL")
        else f"https://www.ebi.ac.uk/chembl/g/#search_results/targets/query={quote_plus(symbol)}"
    )

    score_breakdown = {
        "weights": weights,
        "contributions": {
            "genetic_causality": round(weights["genetic_causality"] * genetic_causality, 2),
            "cell_state_specificity": round(weights["cell_state_specificity"] * cell_state_specificity, 2),
            "best_tractability": round(weights["best_tractability"] * best_tractability, 2),
            "safety_margin": round(weights["safety_margin"] * safety_margin, 2),
            "clinical_precedence": round(weights["clinical_precedence"] * clinical_precedence, 2),
        },
        "structure_pocket_score": structure_pocket_score,
        "organ_safety_adjustment": {
            "base_safety_margin": round(base_safety, 1),
            "high_risk_organs": high_risk_organs,
            "moderate_risk_organs": mod_risk_organs,
            "penalty_applied": organ_penalty,
            "gnomad_constraint_penalty": constraint_penalty,
            "adjusted_safety_margin": safety_margin,
        },
        "gnomad_constraint": {
            "pli": pli,
            "loeuf": loeuf,
            "source": gnomad_constraint.get("source", "Preloaded Prior"),
        },
        "gtex_live_used": "Live API" in str((knowledge.get("data_sources") or {}).get("gtex", "")),
    }

    return {
        "gene_symbol": symbol,
        "ensembl_id": ensembl_id,
        "full_name": str(knowledge.get("full_name", symbol)),
        "protein_class": protein_class,
        "direction": norm_direction,
        "cell_state": cell_state,
        "data_sources": dict(knowledge.get("data_sources", {})),
        "genetic_evidence": {
            "open_targets_score": round(ot_score, 3),
            "gwas_traits": list(knowledge.get("gwas_traits", [])),
            "clinvar_significance": str(knowledge.get("clinvar_significance", "Regulatory eQTL / GWAS Locus")),
            "mendelian_evidence": str(knowledge.get("mendelian_evidence", "")),
            "gnomad_pli": pli,
            "gnomad_loeuf": loeuf,
        },
        "radar_scores": radar_scores,
        "overall_priority_score": overall_priority_score,
        "score_breakdown": score_breakdown,
        "modality_recommendations": modality_recommendations,
        "known_compounds": known_compounds,
        "organ_safety_profile": organ_profile,
        "external_links": {
            "open_targets": f"https://platform.opentargets.org/target/{ensembl_id}",
            "ensembl": f"https://www.ensembl.org/Homo_sapiens/Gene/Summary?g={ensembl_id}",
            "chembl": chembl_link,
        },
    }
