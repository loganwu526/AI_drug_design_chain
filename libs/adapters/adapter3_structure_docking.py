"""Adapter 3: Modality Routing, Consensus Pockets, Covalent Guardrail & Healthy Counter-Screen."""

from __future__ import annotations

import math
from typing import Any

from libs.adapters.adapter1_ag2_cellgemma import build_cellgemma_completion_prompt
from libs.schemas.handoff import (
    CellGemmaInferBatch,
    ConsensusPocket,
    CrossPlatformHandoffPayload,
    DerivativeFeedbackRequest,
    StructurePrepAndScreenRequest,
)

HEALTHY_COUNTER_SCREEN_STATES: tuple[str, ...] = (
    "Cardiomyocyte_Healthy",
    "Hepatocyte_Healthy",
    "Renal_Proximal_Tubule",
    "CNS_Astrocyte_Neuron",
)

_NUCLEOPHILIC_PREFIXES = ("CYS", "SER", "LYS")
_CELLGEMMA_ONLY_MODALITIES = {"PROTAC", "SIRNA", "ASO", "CRISPR"}


def _euclidean_distance(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def _extract_center(pocket: dict[str, Any]) -> tuple[float, float, float]:
    raw = pocket.get("center") or pocket.get("binding_site_center") or (0.0, 0.0, 0.0)
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _extract_box(pocket: dict[str, Any]) -> tuple[float, float, float]:
    raw = pocket.get("box_size") or (22.0, 22.0, 22.0)
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _extract_nucleophiles(residues: list[str], explicit_nuc: list[str] | None = None) -> list[str]:
    merged = list(explicit_nuc or [])
    for res in residues:
        upper = str(res).strip().upper()
        if upper.startswith(_NUCLEOPHILIC_PREFIXES) and upper not in merged:
            merged.append(upper)
    return merged


def compute_consensus_pockets(
    p2rank_pockets: list[dict[str, Any]],
    ligsite_pockets: list[dict[str, Any]],
    distance_threshold_a: float = 8.0,
) -> list[ConsensusPocket]:
    """Compute 3D centroid consensus pockets from P2Rank and LIGSITE predictions."""
    p2_list = list(p2rank_pockets or [])
    lig_list = list(ligsite_pockets or [])
    consensus: list[ConsensusPocket] = []
    used_lig_indices: set[int] = set()

    for idx, p2 in enumerate(p2_list):
        c1 = _extract_center(p2)
        b1 = _extract_box(p2)
        s1 = float(p2.get("druggability_score") or p2.get("score") or 0.7)
        res1 = [str(r).upper() for r in (p2.get("residues") or [])]
        nuc1 = _extract_nucleophiles(res1, p2.get("nucleophilic_residues"))

        best_j: int | None = None
        best_dist = float("inf")
        for j, lig in enumerate(lig_list):
            if j in used_lig_indices:
                continue
            dist = _euclidean_distance(c1, _extract_center(lig))
            if dist <= distance_threshold_a and dist < best_dist:
                best_dist = dist
                best_j = j

        if best_j is not None:
            used_lig_indices.add(best_j)
            lig = lig_list[best_j]
            c2 = _extract_center(lig)
            b2 = _extract_box(lig)
            s2 = float(lig.get("druggability_score") or lig.get("score") or 0.65)
            res2 = [str(r).upper() for r in (lig.get("residues") or [])]
            nuc2 = _extract_nucleophiles(res2, lig.get("nucleophilic_residues"))

            w1 = max(0.1, s1)
            w2 = max(0.1, s2)
            center = (
                round((c1[0] * w1 + c2[0] * w2) / (w1 + w2), 3),
                round((c1[1] * w1 + c2[1] * w2) / (w1 + w2), 3),
                round((c1[2] * w1 + c2[2] * w2) / (w1 + w2), 3),
            )
            box = (
                round(max(b1[0], b2[0]), 2),
                round(max(b1[1], b2[1]), 2),
                round(max(b1[2], b2[2]), 2),
            )
            merged_res = list(dict.fromkeys(res1 + res2))
            merged_nuc = list(dict.fromkeys(nuc1 + nuc2))
            score = round(min(1.0, 0.55 * s1 + 0.45 * s2 + 0.08), 4)
            consensus.append(
                ConsensusPocket(
                    pocket_id=f"CONSENSUS-{len(consensus) + 1}",
                    center=center,
                    box_size=box,
                    consensus_score=score,
                    p2rank_score=round(s1, 4),
                    ligsite_score=round(s2, 4),
                    centroid_distance_a=round(best_dist, 3),
                    nucleophilic_residues=merged_nuc,
                    residues=merged_res,
                )
            )
        else:
            consensus.append(
                ConsensusPocket(
                    pocket_id=f"CONSENSUS-{len(consensus) + 1}",
                    center=c1,
                    box_size=b1,
                    consensus_score=round(min(1.0, s1 * 0.75), 4),
                    p2rank_score=round(s1, 4),
                    ligsite_score=None,
                    centroid_distance_a=None,
                    nucleophilic_residues=nuc1,
                    residues=res1,
                )
            )

    for j, lig in enumerate(lig_list):
        if j in used_lig_indices:
            continue
        c2 = _extract_center(lig)
        b2 = _extract_box(lig)
        s2 = float(lig.get("druggability_score") or lig.get("score") or 0.65)
        res2 = [str(r).upper() for r in (lig.get("residues") or [])]
        nuc2 = _extract_nucleophiles(res2, lig.get("nucleophilic_residues"))
        consensus.append(
            ConsensusPocket(
                pocket_id=f"CONSENSUS-{len(consensus) + 1}",
                center=c2,
                box_size=b2,
                consensus_score=round(min(1.0, s2 * 0.70), 4),
                p2rank_score=None,
                ligsite_score=round(s2, 4),
                centroid_distance_a=None,
                nucleophilic_residues=nuc2,
                residues=res2,
            )
        )

    consensus.sort(key=lambda p: p.consensus_score, reverse=True)
    return consensus


def route_modality_and_build_target_config(
    handoff: CrossPlatformHandoffPayload | dict[str, Any],
    pockets: list[dict[str, Any]] | None = None,
    p2rank_pockets: list[dict[str, Any]] | None = None,
    ligsite_pockets: list[dict[str, Any]] | None = None,
) -> StructurePrepAndScreenRequest:
    """Route modality across docking/biologics/cellgemma_only and enforce covalent guardrail.

    Covalent residue is ALWAYS force-reset to ``None`` unless the target is explicitly
    flagged as covalent AND a nucleophilic residue (CYS/SER/LYS) is confirmed inside
    the consensus pocket.
    """
    payload = (
        handoff
        if isinstance(handoff, CrossPlatformHandoffPayload)
        else CrossPlatformHandoffPayload.model_validate(handoff)
    )
    tb = payload.target_biology
    sc = payload.structure_context
    modality = (tb.modality or "small_molecule").strip()
    mod_upper = modality.upper()

    warnings: list[str] = []
    if mod_upper in _CELLGEMMA_ONLY_MODALITIES:
        route = "cellgemma_only"
        warnings.append(
            f"Modality '{modality}' is routed to cellgemma_only; small-molecule Vina/UniDock docking is blocked."
        )
    elif modality == "monoclonal_antibody" or mod_upper in {"MAB", "MONOCLONAL_ANTIBODY", "BIOLOGIC"}:
        route = "biologics"
        warnings.append(
            "Modality 'monoclonal_antibody' routed to Module 8 biologics developability branch."
        )
    else:
        route = "docking"

    # Build consensus pockets
    consensus_pockets: list[ConsensusPocket] = []
    if p2rank_pockets is not None or ligsite_pockets is not None:
        consensus_pockets = compute_consensus_pockets(
            p2rank_pockets or [],
            ligsite_pockets or [],
        )
    elif pockets:
        consensus_pockets = compute_consensus_pockets(pockets, [])
    elif sc.consensus_pockets:
        consensus_pockets = list(sc.consensus_pockets)
    elif sc.pockets:
        consensus_pockets = compute_consensus_pockets(sc.pockets, [])

    # Mandatory reset: never carry stale covalent_residue unless verified
    resolved_covalent_residue: str | None = None
    requested_covalent = (
        tb.covalent_target_residue or sc.covalent_residue or ""
    ).strip().upper()

    if route == "docking" and tb.is_covalent:
        pocket_nucleophiles: list[str] = []
        for cp in consensus_pockets:
            pocket_nucleophiles.extend(cp.nucleophilic_residues)
            pocket_nucleophiles.extend(_extract_nucleophiles(cp.residues))
        pocket_nuc_set = {r.upper() for r in pocket_nucleophiles}

        if requested_covalent and requested_covalent.startswith(_NUCLEOPHILIC_PREFIXES):
            if not consensus_pockets or requested_covalent in pocket_nuc_set:
                resolved_covalent_residue = requested_covalent
            else:
                warnings.append(
                    f"Requested covalent residue '{requested_covalent}' not found in consensus pocket "
                    f"nucleophiles ({sorted(pocket_nuc_set)}); covalent_residue reset to None."
                )
        elif pocket_nuc_set:
            # Pick first verified nucleophilic residue in top consensus pocket
            top_nucs = consensus_pockets[0].nucleophilic_residues
            if top_nucs:
                resolved_covalent_residue = top_nucs[0]
            else:
                resolved_covalent_residue = sorted(pocket_nuc_set)[0]
        else:
            warnings.append(
                "Covalent design requested, but no CYS/SER/LYS nucleophilic residue was confirmed in consensus pockets; covalent_residue kept as None."
            )

    top_center = (
        consensus_pockets[0].center
        if consensus_pockets
        else sc.binding_site_center
    )
    top_box = (
        consensus_pockets[0].box_size
        if consensus_pockets
        else sc.box_size
    )

    candidates = (
        list(payload.biologics_candidates)
        if route == "biologics" and payload.biologics_candidates
        else list(payload.chemical_seeds)
    )

    return StructurePrepAndScreenRequest(
        run_id=payload.provenance.run_id,
        target_name=tb.gene_symbol or "UNKNOWN_TARGET",
        pdb_id=sc.pdb_id,
        uniprot_id=sc.uniprot_id or tb.uniprot_id or None,
        modality=modality,
        route=route,
        covalent_residue=resolved_covalent_residue,
        binding_site_center=top_center,
        box_size=top_box,
        candidates=candidates,
        consensus_pockets=consensus_pockets,
        warnings=warnings,
    )


def build_healthy_counter_screen_requests(
    derivatives: list[dict[str, Any]],
    run_id: str = "",
    decoder: str = "tahoe",
) -> list[DerivativeFeedbackRequest]:
    """Generate 4 healthy-tissue CellGemma counter-screen batches for derivative molecules."""
    requests: list[DerivativeFeedbackRequest] = []
    for idx, deriv in enumerate(derivatives or []):
        mol_id = str(deriv.get("mol_id") or f"DERIV-{idx + 1}")
        smiles = str(deriv.get("smiles") or "").strip()
        if not smiles:
            continue
        parent_mol_id = deriv.get("parent_mol_id")

        prompt_items = []
        for tissue_state in HEALTHY_COUNTER_SCREEN_STATES:
            prompt_items.append(
                build_cellgemma_completion_prompt(
                    gene_symbol="GAPDH",
                    cell_type=tissue_state,
                    cell_state=tissue_state,
                    perturbation_type="small_molecule",
                    perturbation_name=f"{mol_id}@{tissue_state}",
                    smiles=smiles,
                    dose_um=float(deriv.get("dose_um") or 1.0),
                    decoder=decoder,
                    mol_id=mol_id,
                    top_k=200,
                )
            )

        requests.append(
            DerivativeFeedbackRequest(
                run_id=run_id,
                mol_id=mol_id,
                smiles=smiles,
                parent_mol_id=parent_mol_id,
                cell_states=list(HEALTHY_COUNTER_SCREEN_STATES),
                infer_batch=CellGemmaInferBatch(
                    run_id=run_id,
                    items=prompt_items,
                    max_concurrency=1,
                ),
            )
        )
    return requests
