"""Unit tests for the 5 cross-modal data adapters and Pydantic handoff schemas."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from libs.adapters import (
    HEALTHY_COUNTER_SCREEN_STATES,
    build_aizynth_request,
    build_boltz2_job_spec,
    build_cellgemma_completion_prompt,
    build_healthy_counter_screen_requests,
    build_txgemma_tdc_prompt,
    compute_consensus_pockets,
    compute_pareto_frontier,
    decode_residual_tokens,
    evaluate_admet_redlines,
    filter_cellgemma_hits,
    map_admet_to_virtual_ddi_request,
    map_to_20k_vocab,
    normalize_ensembl_id,
    route_modality_and_build_target_config,
)
from libs.schemas.handoff import (
    AG2ToCellGemmaInput,
    Boltz2JobSpec,
    CellGemmaPromptPayload,
    CrossPlatformHandoffPayload,
    ParetoCandidateRow,
    ProvenanceMeta,
    StructureContext,
    TargetBiologyContext,
)


# ---------------------------------------------------------------------------
# Adapter 1: AlphaGenome2 -> CellGemma Raw Completion & ExpressionDecoder
# ---------------------------------------------------------------------------


def test_adapter1_normalize_ensembl_id():
    assert normalize_ensembl_id("ENSG00000133703.15") == "ENSG00000133703"
    assert normalize_ensembl_id("ensg00000146648.1") == "ENSG00000146648"
    assert normalize_ensembl_id("kras") == "KRAS"
    assert normalize_ensembl_id("") == ""


def test_adapter1_map_to_20k_vocab_alignment_and_top_1000_cap(tmp_path: Path):
    # Create synthetic 1,200-gene offline parquet vocabulary to verify Top 1,000 hard limit
    vocab_path = tmp_path / "hgnc_ensembl_20k.parquet"
    ens_ids = [f"ENSG{10000000000 + i}" for i in range(1200)]
    symbols = [f"GENE{i:04d}" for i in range(1200)]
    ens_ids[0] = "ENSG00000133703"
    symbols[0] = "KRAS"
    ens_ids[1] = "ENSG00000146648"
    symbols[1] = "EGFR"
    table = pa.table({"ensembl_id": ens_ids, "hgnc_symbol": symbols})
    pq.write_table(table, vocab_path)

    raw_expr = {f"ENSG{10000000000 + i}.7": float(2000 - i) for i in range(1150)}
    raw_expr["ENSG00000133703.15"] = 5000.0
    raw_expr["EGFR"] = 4000.0

    mapped = map_to_20k_vocab(raw_expr, vocab_parquet_path=vocab_path, top_k=1000)
    assert len(mapped["ordered_genes"]) == 1000
    assert mapped["ordered_genes"][0] == "KRAS"
    assert mapped["ordered_genes"][1] == "EGFR"
    assert "ENSG00000133703" in mapped["mapped_ensembl_ids"]
    assert mapped["normalized_expression"]["KRAS"] > mapped["normalized_expression"]["EGFR"]

    # Deterministic built-in fallback mapping when parquet does not exist
    fallback_mapped = map_to_20k_vocab(
        {"ENSG00000133703.15": 150.0, "JAK1": 80.0},
        vocab_parquet_path=tmp_path / "nonexistent.parquet",
        top_k=1000,
    )
    assert fallback_mapped["vocab_source"] == "builtin_deterministic_vocab"
    assert fallback_mapped["ordered_genes"][0] == "KRAS"
    assert fallback_mapped["ordered_genes"][1] == "JAK1"


def test_adapter1_build_cellgemma_completion_prompt_raw_template(tmp_path: Path):
    ag2_in = AG2ToCellGemmaInput(
        run_id="run-kras-01",
        gene_symbol="KRAS",
        ensembl_id="ENSG00000133703.15",
        cell_type="LUAD_KRAS_G12C_Epithelial",
        disease_state="Disease_Baseline",
        perturbation_type="small_molecule",
        perturbation_name="Sotorasib-Seed",
        smiles="C=CC(=O)N1CCN(C)CC1",
        dose_um=1.0,
        expression_map={"ENSG00000133703.15": 350.0, "DUSP6": 210.0, "MYC": 180.0},
        decoder="tahoe",
    )
    payload = build_cellgemma_completion_prompt(
        ag2_in,
        vocab_parquet_path=tmp_path / "missing.parquet",
    )
    assert isinstance(payload, CellGemmaPromptPayload)
    assert payload.chat_template_disabled is True
    assert payload.sampling_params["add_special_tokens"] is False
    assert payload.sampling_params["do_sample"] is True
    assert payload.sampling_params["temperature"] == 0.7
    assert payload.sampling_params["max_new_tokens"] == 8192
    assert "Source:" in payload.prompt
    assert "Mean Global prediction:" in payload.prompt
    assert payload.prompt.endswith("Target:")
    assert "<start_of_turn>" not in payload.prompt
    assert "<end_of_turn>" not in payload.prompt
    assert "<|think|>" not in payload.prompt

    with pytest.raises(ValueError):
        CellGemmaPromptPayload(prompt="<start_of_turn>user\nSource: KRAS\nTarget:")


def test_adapter1_decode_residual_tokens_and_stress_detection():
    decoded = decode_residual_tokens(
        ["-TNF", "-IL1B", "-KRAS", "-DUSP6", "+IL10", "+TP53", "+CDKN1A"],
        decoder="tahoe",
        mol_id="MOL-1",
        smiles="CCO",
    )
    assert decoded.predicted_lfc["TNF"] < 0
    assert decoded.predicted_lfc["IL10"] > 0
    assert decoded.disease_reversal_score > 0.5
    assert decoded.stress_flag is False

    stressed = decode_residual_tokens(
        "+CASP3 +DDIT3 -KRAS",
        decoder="tahoe",
        mol_id="MOL-TOX",
        smiles="O=[N+]([O-])c1ccccc1",
    )
    assert stressed.stress_flag is True
    assert stressed.stress_genes_lfc["CASP3"] > 1.0
    assert stressed.stress_genes_lfc["DDIT3"] > 1.0
    assert len(stressed.warnings) >= 1

    with pytest.raises(ValueError):
        decode_residual_tokens("<|think|> +KRAS")


# ---------------------------------------------------------------------------
# Adapter 2: CellGemma Hits Filter & Offline Boltz-2 Spec Builder
# ---------------------------------------------------------------------------


def test_adapter2_filter_cellgemma_hits():
    hits = [
        {"mol_id": "NO-SMILES", "smiles": "", "disease_reversal_score": 0.95, "stress_genes_lfc": {}},
        {
            "mol_id": "HIGH-STRESS-CASP3",
            "smiles": "CCO",
            "disease_reversal_score": 0.90,
            "stress_genes_lfc": {"CASP3": 1.45, "DDIT3": 0.2},
        },
        {
            "mol_id": "HIGH-STRESS-DDIT3",
            "smiles": "CCN",
            "disease_reversal_score": 0.88,
            "predicted_lfc": {"DDIT3": 1.15},
        },
        {
            "mol_id": "CLEAN-LOW",
            "smiles": "c1ccccc1",
            "disease_reversal_score": 0.72,
            "stress_genes_lfc": {"CASP3": 0.3, "DDIT3": -0.2},
        },
        {
            "mol_id": "CLEAN-TOP",
            "smiles": "C=CC(=O)N1CCNCC1",
            "disease_reversal_score": 0.86,
            "stress_genes_lfc": {"CASP3": -0.4, "DDIT3": -0.5},
        },
    ]
    kept = filter_cellgemma_hits(hits, stress_lfc_threshold=1.0)
    assert [h["mol_id"] for h in kept] == ["CLEAN-TOP", "CLEAN-LOW"]


def test_adapter2_build_boltz2_job_spec_offline_msa_and_cropping(tmp_path: Path):
    # Without local .a3m -> msa: empty
    spec = build_boltz2_job_spec(
        job_id="boltz-kras-01",
        target_gene="KRAS_G12C",
        mol_id="LEAD-KRAS-01",
        ligand_smiles="C=CC(=O)N1CCNCC1",
        max_len=120,
        domain_range=(10, 110),
        uniprot_sqlite_path=tmp_path / "missing_uniprot.sqlite",
        msa_dir=tmp_path / "msa",
    )
    assert isinstance(spec, Boltz2JobSpec)
    assert spec.msa_path == "empty"
    assert "msa: empty" in spec.yaml_content
    assert "--use_msa_server" not in spec.yaml_content
    assert all("--use_msa_server" not in flag for flag in spec.cli_flags)
    assert spec.seq_offset == 10
    assert spec.cropped_seq_length == 100
    assert spec.original_seq_length > 100

    # With local .a3m present -> uses local file path
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    local_a3m = msa_dir / "P01116.a3m"
    local_a3m.write_text(">P01116\nMTEYKLVVVGACGVGKSAL\n", encoding="utf-8")
    spec_with_msa = build_boltz2_job_spec(
        job_id="boltz-kras-02",
        target_gene="KRAS_G12C",
        uniprot_id="P01116",
        mol_id="LEAD-KRAS-02",
        ligand_smiles="CCO",
        uniprot_sqlite_path=tmp_path / "missing_uniprot.sqlite",
        msa_dir=msa_dir,
    )
    assert spec_with_msa.msa_path == str(local_a3m)
    assert f"msa: {local_a3m}" in spec_with_msa.yaml_content

    # Schema must forbid --use_msa_server
    with pytest.raises(ValueError):
        Boltz2JobSpec(
            job_id="bad",
            target_gene="KRAS",
            protein_sequence="MTEYKLVVV",
            yaml_content="version: 1\n",
            cli_flags=["boltz", "predict", "--use_msa_server"],
        )


# ---------------------------------------------------------------------------
# Adapter 3: Modality Routing, Consensus Pockets & Covalent Guardrail
# ---------------------------------------------------------------------------


def test_adapter3_noncovalent_resets_covalent_residue_and_modality_routing():
    # Non-covalent target with stale CYS12 residue must be force-reset to None
    non_cov_handoff = CrossPlatformHandoffPayload(
        provenance=ProvenanceMeta(run_id="run-jak1"),
        target_biology=TargetBiologyContext(
            gene_symbol="JAK1",
            modality="small_molecule",
            is_covalent=False,
            covalent_target_residue="CYS12",
        ),
        structure_context=StructureContext(
            pdb_id="6N7A",
            covalent_residue="CYS12",
            binding_site_center=(1.0, 2.0, 3.0),
        ),
        chemical_seeds=[{"mol_id": "JAK1-1", "smiles": "CC1CCNCC1"}],
    )
    cfg_non_cov = route_modality_and_build_target_config(non_cov_handoff)
    assert cfg_non_cov.route == "docking"
    assert cfg_non_cov.covalent_residue is None

    # PROTAC / siRNA / CRISPR -> cellgemma_only
    for mod in ("PROTAC", "siRNA", "CRISPR"):
        h = CrossPlatformHandoffPayload(
            provenance=ProvenanceMeta(run_id=f"run-{mod}"),
            target_biology=TargetBiologyContext(
                gene_symbol="KRAS",
                modality=mod,
                is_covalent=True,
                covalent_target_residue="CYS12",
            ),
        )
        cfg = route_modality_and_build_target_config(h)
        assert cfg.route == "cellgemma_only"
        assert cfg.covalent_residue is None

    # monoclonal_antibody -> biologics
    mab_handoff = CrossPlatformHandoffPayload(
        provenance=ProvenanceMeta(run_id="run-mab"),
        target_biology=TargetBiologyContext(
            gene_symbol="EGFR",
            modality="monoclonal_antibody",
        ),
        biologics_candidates=[{"ab_id": "MAB-1", "vh_seq": "EVQLVESGGGLVQ"}],
    )
    cfg_mab = route_modality_and_build_target_config(mab_handoff)
    assert cfg_mab.route == "biologics"
    assert cfg_mab.covalent_residue is None
    assert cfg_mab.candidates[0]["ab_id"] == "MAB-1"


def test_adapter3_consensus_pockets_covalent_kras_g12c_and_counter_screen():
    p2rank = [
        {"center": [12.0, -4.5, 18.0], "score": 0.90, "residues": ["GLY10", "CYS12", "GLY13"]},
        {"center": [40.0, 40.0, 40.0], "score": 0.50, "residues": ["ALA100"]},
    ]
    ligsite = [
        {"center": [13.0, -5.0, 18.5], "score": 0.82, "residues": ["CYS12", "ASP69"]},
    ]
    consensus = compute_consensus_pockets(p2rank, ligsite, distance_threshold_a=5.0)
    assert len(consensus) == 2
    assert consensus[0].p2rank_score == 0.9
    assert consensus[0].ligsite_score == 0.82
    assert consensus[0].centroid_distance_a is not None and consensus[0].centroid_distance_a < 2.0
    assert "CYS12" in consensus[0].nucleophilic_residues

    kras_handoff = CrossPlatformHandoffPayload(
        provenance=ProvenanceMeta(run_id="run-kras-g12c"),
        target_biology=TargetBiologyContext(
            gene_symbol="KRAS",
            modality="small_molecule",
            is_covalent=True,
            covalent_target_residue="CYS12",
        ),
        structure_context=StructureContext(pdb_id="6OIM"),
        chemical_seeds=[{"mol_id": "KRAS-01", "smiles": "C=CC(=O)N1CCNCC1"}],
    )
    cfg = route_modality_and_build_target_config(
        kras_handoff, p2rank_pockets=p2rank, ligsite_pockets=ligsite
    )
    assert cfg.route == "docking"
    assert cfg.covalent_residue == "CYS12"

    # 4 healthy tissue counter-screen requests
    counter_reqs = build_healthy_counter_screen_requests(
        [{"mol_id": "DERIV-01", "smiles": "C=CC(=O)N1CCNCC1", "parent_mol_id": "KRAS-01"}],
        run_id="run-kras-g12c",
    )
    assert len(counter_reqs) == 1
    assert tuple(counter_reqs[0].cell_states) == HEALTHY_COUNTER_SCREEN_STATES
    assert len(counter_reqs[0].cell_states) == 4
    assert counter_reqs[0].infer_batch is not None
    assert len(counter_reqs[0].infer_batch.items) == 4


# ---------------------------------------------------------------------------
# Adapter 4: Dynamic ADMET Redlines, TxGemma Prompt & AiZynth Request
# ---------------------------------------------------------------------------


def test_adapter4_dynamic_admet_redlines_and_prompts():
    # Default thresholds: herg<=0.55, dili<=0.65
    baseline = evaluate_admet_redlines(
        {"herg_prob": 0.42, "dili_prob": 0.50, "ames_prob": 0.20, "esol_logs": -3.5, "bbb_prob": 0.40},
        organ_safety_profile={"Heart": "Low", "Liver": "Low"},
        is_cns_target=False,
    )
    assert baseline["passed"] is True
    assert baseline["thresholds_used"]["herg_max"] == 0.55
    assert baseline["thresholds_used"]["dili_max"] == 0.65

    # High Heart & Liver sensitivity tightens to herg<=0.35 and dili<=0.45
    tightened_fail = evaluate_admet_redlines(
        {"herg_prob": 0.42, "dili_prob": 0.50, "ames_prob": 0.20, "esol_logs": -3.5, "bbb_prob": 0.78},
        organ_safety_profile={"Heart": "High", "Liver": "High"},
        is_cns_target=False,
    )
    assert tightened_fail["passed"] is False
    assert tightened_fail["thresholds_used"]["herg_max"] == 0.35
    assert tightened_fail["thresholds_used"]["dili_max"] == 0.45
    assert len(tightened_fail["violations"]) == 2
    assert any("BBB" in w for w in tightened_fail["warnings"])

    tightened_pass = evaluate_admet_redlines(
        {"herg_prob": 0.35, "dili_prob": 0.45, "ames_prob": 0.30, "esol_logs": -4.0, "bbb_prob": 0.80},
        organ_safety_profile={"Heart": "High", "Liver": "High"},
        is_cns_target=True,
    )
    assert tightened_pass["passed"] is True
    assert tightened_pass["warnings"] == []

    prompt = build_txgemma_tdc_prompt(
        "C=CC(=O)N1CCNCC1",
        {"herg_prob": 0.25, "dili_prob": 0.30, "cyp3a4_inhib_prob": 0.62},
    )
    assert "C=CC(=O)N1CCNCC1" in prompt
    assert "hERG=0.250" in prompt
    assert "CYP3A4_Inhib=0.620" in prompt
    assert prompt.endswith("Answer:")

    ai_req = build_aizynth_request("MOL-1", "C=CC(=O)N1CCNCC1", time_limit=60, max_transforms=5)
    assert ai_req["time_limit"] == 60
    assert ai_req["max_transforms"] == 5
    assert ai_req["stock"] == "zinc"


# ---------------------------------------------------------------------------
# Adapter 5: ADMET -> Virtual DDI Mapping & 5D Pareto Frontier
# ---------------------------------------------------------------------------


def test_adapter5_map_admet_to_virtual_ddi_request():
    req = map_admet_to_virtual_ddi_request(
        mol_id="LEAD-01",
        smiles="C=CC(=O)N1CCNCC1",
        admet_endpoints={
            "cyp3a4_inhib_prob": 0.85,  # strong
            "cyp2c9_inhib_prob": 0.65,  # moderate
            "cyp2d6_inhib_prob": 0.45,  # weak
            "cyp1a2_inhib_prob": 0.20,  # ignored
            "cyp2c19_inhib_prob": 0.15,  # ignored
            "pgp_inhib_prob": 0.82,  # strong
        },
        target_chronic_drug_ids=["warfarin", "atorvastatin"],
    )
    mod_by_enz = {m.enzyme_id: m for m in req.enzyme_modulations}
    assert mod_by_enz["CYP3A4"].strength == "strong"
    assert mod_by_enz["CYP3A4"].weight == 3.0
    assert mod_by_enz["CYP2C9"].strength == "moderate"
    assert mod_by_enz["CYP2C9"].weight == 1.5
    assert mod_by_enz["CYP2D6"].strength == "weak"
    assert mod_by_enz["CYP2D6"].weight == 0.5
    assert mod_by_enz["P-gp"].strength == "strong"
    assert "CYP1A2" not in mod_by_enz
    assert "CYP2C19" not in mod_by_enz
    assert req.target_chronic_drug_ids == ["warfarin", "atorvastatin"]


def test_adapter5_compute_pareto_frontier_dominance():
    cands = [
        ParetoCandidateRow(
            mol_id="FRONT-AFFINITY",
            smiles="CCO",
            affinity_score=0.95,
            phenotype_reversal=0.70,
            admet_safety=0.80,
            synthesizability=0.75,
            ddi_safety=0.80,
        ),
        ParetoCandidateRow(
            mol_id="FRONT-SAFETY",
            smiles="CCN",
            affinity_score=0.75,
            phenotype_reversal=0.85,
            admet_safety=0.95,
            synthesizability=0.90,
            ddi_safety=0.95,
        ),
        ParetoCandidateRow(
            mol_id="DOMINATED",
            smiles="CCC",
            affinity_score=0.60,
            phenotype_reversal=0.60,
            admet_safety=0.60,
            synthesizability=0.60,
            ddi_safety=0.60,
        ),
    ]
    ranked = compute_pareto_frontier(cands)
    by_id = {r.mol_id: r for r in ranked}
    assert by_id["FRONT-AFFINITY"].pareto_rank == 1
    assert by_id["FRONT-AFFINITY"].is_pareto_optimal is True
    assert by_id["FRONT-SAFETY"].pareto_rank == 1
    assert by_id["FRONT-SAFETY"].is_pareto_optimal is True
    assert by_id["DOMINATED"].pareto_rank == 2
    assert by_id["DOMINATED"].is_pareto_optimal is False
    assert ranked[-1].mol_id == "DOMINATED"
