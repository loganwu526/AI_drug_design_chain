"""Shared Pydantic v2 cross-modal handoff schemas for the AI Drug Design Chain.

Defines strict data contracts linking AlphaGenome2, CellGemma, Boltz-2,
UniDock / AI_docking, ADMET / TxGemma / AiZynthFinder, Virtual Drug DDI
GraphRAG, and the 5-dimensional Pareto / Lakehouse output layer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ModalityType = Literal[
    "small_molecule",
    "monoclonal_antibody",
    "PROTAC",
    "siRNA",
    "ASO",
    "CRISPR",
]

DecoderType = Literal["tahoe", "l1000", "k562", "norman", "stage1_only"]


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProvenanceMeta(BaseModel):
    """Run and platform provenance metadata."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    source_platform: str = "alphagenome2-api"
    created_at: str = Field(default_factory=_utc_iso_now)
    hgnc_symbol: str = ""
    ensembl_id: str = ""
    variant: str | None = None


class TargetBiologyContext(BaseModel):
    """Target biology and safety context emitted by AlphaGenome2."""

    model_config = ConfigDict(extra="allow")

    gene_symbol: str = ""
    ensembl_id: str = ""
    uniprot_id: str = ""
    disease_context: str = ""
    modality: str = "small_molecule"
    is_covalent: bool = False
    covalent_target_residue: str | None = None
    is_cns_target: bool = False
    organ_safety_profile: dict[str, str] = Field(default_factory=dict)
    expression_shift: dict[str, float] = Field(default_factory=dict)
    druggability_score: float = 0.0


class ConsensusPocket(BaseModel):
    """Consensus binding pocket computed from P2Rank and LIGSITE predictions."""

    model_config = ConfigDict(extra="allow")

    pocket_id: str
    center: tuple[float, float, float]
    box_size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    consensus_score: float = Field(default=0.0, ge=0.0, le=1.0)
    p2rank_score: float | None = None
    ligsite_score: float | None = None
    centroid_distance_a: float | None = None
    nucleophilic_residues: list[str] = Field(default_factory=list)
    residues: list[str] = Field(default_factory=list)


class StructureContext(BaseModel):
    """3D structure and binding-site metadata for structure-based design."""

    model_config = ConfigDict(extra="allow")

    pdb_id: str | None = None
    uniprot_id: str | None = None
    protein_sequence: str | None = None
    seq_offset: int = 0
    cif_path: str | None = None
    msa_path: str | None = None
    binding_site_center: tuple[float, float, float] | None = None
    box_size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    covalent_residue: str | None = None
    pockets: list[dict[str, Any]] = Field(default_factory=list)
    consensus_pockets: list[ConsensusPocket] = Field(default_factory=list)


class CrossPlatformHandoffPayload(BaseModel):
    """Top-level versioned cross-platform handoff payload (v1.0)."""

    model_config = ConfigDict(extra="allow")

    handoff_version: str = Field(default="1.0")
    provenance: ProvenanceMeta = Field(default_factory=ProvenanceMeta)
    target_biology: TargetBiologyContext = Field(default_factory=TargetBiologyContext)
    structure_context: StructureContext = Field(default_factory=StructureContext)
    chemical_seeds: list[dict[str, Any]] = Field(default_factory=list)
    biologics_candidates: list[dict[str, Any]] = Field(default_factory=list)


class AG2ToCellGemmaInput(BaseModel):
    """Input payload from AlphaGenome2 expression profiling into Adapter 1."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    gene_symbol: str = Field(..., min_length=1)
    ensembl_id: str = ""
    cell_type: str = "Macrophage_Inflammatory"
    disease_state: str = "Disease_Baseline"
    perturbation_type: str = "small_molecule"
    perturbation_name: str = ""
    smiles: str | None = None
    dose_um: float = 1.0
    expression_map: dict[str, float] = Field(default_factory=dict)
    reference_expression_map: dict[str, float] = Field(default_factory=dict)
    decoder: DecoderType = "tahoe"
    top_k_genes: int = Field(default=20, ge=1, le=200)


class CellGemmaPromptPayload(BaseModel):
    """Raw Gemma-4 completion prompt payload with chat-template disabled."""

    model_config = ConfigDict(extra="allow")

    prompt: str = Field(..., min_length=1)
    source_genes: list[str] = Field(default_factory=list)
    mean_global_genes: list[str] = Field(default_factory=list)
    mapped_ensembl_count: int = 0
    sampling_params: dict[str, Any] = Field(
        default_factory=lambda: {
            "add_special_tokens": False,
            "skip_special_tokens": False,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.95,
            "max_new_tokens": 8192,
        }
    )
    chat_template_disabled: bool = True
    decoder: str = "tahoe"
    perturbation_type: str = "small_molecule"
    perturbation_name: str = ""
    smiles: str | None = None
    dose_um: float = 1.0
    cell_state: str = "Disease_Baseline"
    mol_id: str = ""

    @field_validator("prompt")
    @classmethod
    def reject_chat_template_tags(cls, value: str) -> str:
        forbidden = ("<start_of_turn>", "<end_of_turn>", "<|think|>")
        for tag in forbidden:
            if tag in value:
                raise ValueError(f"CellGemma prompt must not contain forbidden tag: {tag}")
        return value


class CellGemmaInferBatch(BaseModel):
    """Batch of CellGemma completion prompts for Stage 2 or Stage 5."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    items: list[CellGemmaPromptPayload] = Field(default_factory=list)
    model_id: str = "google/cellgemma-e4b"
    max_concurrency: int = Field(default=1, ge=1)


class DecodedExpressionShift(BaseModel):
    """Decoded Stage-2 ExpressionDecoder log-fold-change output."""

    model_config = ConfigDict(extra="allow")

    mol_id: str = ""
    perturbation_name: str = ""
    smiles: str | None = None
    cell_state: str = "Disease_Baseline"
    decoder: str = "tahoe"
    residual_tokens: list[str] = Field(default_factory=list)
    predicted_lfc: dict[str, float] = Field(default_factory=dict)
    disease_reversal_score: float = 0.0
    stress_genes_lfc: dict[str, float] = Field(default_factory=dict)
    stress_flag: bool = False
    warnings: list[str] = Field(default_factory=list)


class Boltz2JobSpec(BaseModel):
    """Offline Boltz-2 v2 prediction job specification."""

    model_config = ConfigDict(extra="allow")

    job_id: str = Field(..., min_length=1)
    target_gene: str = Field(..., min_length=1)
    uniprot_id: str = ""
    mol_id: str = ""
    ligand_smiles: str = ""
    protein_sequence: str = Field(..., min_length=1)
    seq_offset: int = Field(default=0, ge=0)
    original_seq_length: int = Field(default=0, ge=0)
    cropped_seq_length: int = Field(default=0, ge=0)
    msa_path: str = "empty"
    yaml_content: str = Field(..., min_length=1)
    cli_flags: list[str] = Field(default_factory=list)

    @field_validator("cli_flags")
    @classmethod
    def forbid_msa_server_flag(cls, flags: list[str]) -> list[str]:
        for flag in flags:
            if "--use_msa_server" in flag:
                raise ValueError("Offline Boltz-2 forbids '--use_msa_server'")
        return flags

    @field_validator("yaml_content")
    @classmethod
    def forbid_msa_server_in_yaml(cls, content: str) -> str:
        if "--use_msa_server" in content:
            raise ValueError("Boltz-2 YAML must not reference '--use_msa_server'")
        return content


class StructurePrepAndScreenRequest(BaseModel):
    """Output of Adapter 3 modality routing and target receptor setup."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    target_name: str = Field(..., min_length=1)
    pdb_id: str | None = None
    uniprot_id: str | None = None
    modality: str = "small_molecule"
    route: Literal["docking", "biologics", "cellgemma_only"] = "docking"
    covalent_residue: str | None = None
    binding_site_center: tuple[float, float, float] | None = None
    box_size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    consensus_pockets: list[ConsensusPocket] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DockingAndBoltzRescoreBatch(BaseModel):
    """Combined UniDock virtual screening + Boltz-2 rescoring batch."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    target_name: str = ""
    pdb_id: str = ""
    covalent_residue: str | None = None
    consensus_pocket: ConsensusPocket | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)


class DerivativeFeedbackRequest(BaseModel):
    """Stage 5 healthy-tissue CellGemma counter-screen request for a derivative."""

    model_config = ConfigDict(extra="allow")

    run_id: str = ""
    mol_id: str
    smiles: str
    parent_mol_id: str | None = None
    cell_states: list[str] = Field(
        default_factory=lambda: [
            "Cardiomyocyte_Healthy",
            "Hepatocyte_Healthy",
            "Renal_Proximal_Tubule",
            "CNS_Astrocyte_Neuron",
        ]
    )
    infer_batch: CellGemmaInferBatch | None = None


class AdmetTxRetrosynthRecord(BaseModel):
    """Combined ADMET (41 endpoints), TxGemma TDC evaluation, and AiZynthFinder record."""

    model_config = ConfigDict(extra="allow")

    mol_id: str
    smiles: str
    admet_endpoints: dict[str, Any] = Field(default_factory=dict)
    redline_passed: bool = True
    redline_violations: list[str] = Field(default_factory=list)
    redline_warnings: list[str] = Field(default_factory=list)
    txgemma_prompt: str = ""
    txgemma_rationale: str = ""
    sa_score: float = Field(default=3.0, ge=1.0, le=10.0)
    aizynth_solved: bool = False
    aizynth_steps: int = Field(default=0, ge=0)
    aizynth_route_json: dict[str, Any] = Field(default_factory=dict)


class EnzymeModulationItem(BaseModel):
    """CYP450 or transporter modulation/substrate likelihood item."""

    model_config = ConfigDict(extra="allow")

    enzyme_id: str
    effect: Literal["inhibitor", "inducer", "substrate"] = "inhibitor"
    probability: float = Field(ge=0.0, le=1.0)
    strength: Literal["strong", "moderate", "weak", "none"] = "none"
    weight: float = 0.0


class VirtualDrugDDIRequest(BaseModel):
    """Stateless virtual drug DDI screening request for ddi-graphrag."""

    model_config = ConfigDict(extra="allow")

    mol_id: str
    smiles: str
    enzyme_modulations: list[EnzymeModulationItem] = Field(default_factory=list)
    metabolized_by: list[EnzymeModulationItem] = Field(default_factory=list)
    target_chronic_drug_ids: list[str] = Field(default_factory=list)


class VirtualDDIAlert(BaseModel):
    """Single 2-hop mechanistic DDI alert against a Taiwan NHI chronic medication."""

    model_config = ConfigDict(extra="allow")

    chronic_drug_id: str
    chronic_drug_name_zh: str = ""
    chronic_drug_name_en: str = ""
    enzyme_id: str
    direction: Literal["perpetrator_to_chronic", "chronic_to_virtual"] = "perpetrator_to_chronic"
    mechanism_type: str = "concentration_elevation"
    severity: Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"] = "MODERATE"
    strength: str = "moderate"
    risk_weight: float = 1.5
    clinical_note_zh: str = ""
    safe_alternative_ids: list[str] = Field(default_factory=list)


class VirtualDrugDDIResponse(BaseModel):
    """Stateless DDI evaluation response returned by ddi-graphrag."""

    model_config = ConfigDict(extra="allow")

    mol_id: str
    smiles: str
    stateless: bool = True
    alerts: list[VirtualDDIAlert] = Field(default_factory=list)
    ddi_weighted_risk_score: float = 0.0
    highest_severity: str = "NONE"
    safe_alternative_ids: list[str] = Field(default_factory=list)


class ParetoCandidateRow(BaseModel):
    """5-dimensional Pareto frontier and MPO ranking row."""

    model_config = ConfigDict(extra="allow")

    mol_id: str
    smiles: str
    affinity_score: float = 0.0
    docking_kcal: float = 0.0
    boltz2_iptm: float = 0.0
    phenotype_reversal: float = 0.0
    admet_safety: float = 0.0
    synthesizability: float = 0.0
    ddi_safety: float = 0.0
    pareto_rank: int = 1
    crowding_distance: float = 0.0
    mpo_score: float = 0.0
    is_pareto_optimal: bool = False
    redline_passed: bool = True


class ChainRunRequest(BaseModel):
    """Orchestrator run initiation request."""

    model_config = ConfigDict(extra="allow")

    run_id: str | None = None
    gene_symbol: str = Field(default="KRAS", min_length=1)
    variant: str | None = "G12C"
    disease_context: str = "NSCLC"
    modality: ModalityType = "small_molecule"
    is_covalent: bool = False
    covalent_residue: str | None = None
    is_cns_target: bool = False
    organ_safety_profile: dict[str, str] = Field(default_factory=dict)
    auto_approve: bool = False
    execution_backend: Literal["inprocess", "http_workers"] = "inprocess"
    hardware_profile: Literal["cpu_mock", "spark", "rtx16g"] = "cpu_mock"
    target_chronic_drug_ids: list[str] = Field(default_factory=list)
    seed_smiles: list[str] = Field(default_factory=list)


class ChainRunSummary(BaseModel):
    """Summary metadata for a Gene-to-Lead-to-Clinic pipeline run."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    status: str
    current_stage: str
    waiting_gate: str | None = None
    gene_symbol: str
    modality: str
    execution_backend: str = "inprocess"
    hardware_profile: str = "cpu_mock"
    candidate_count: int = 0
    pareto_top_mol_id: str | None = None
    pareto_top_mpo: float | None = None
    ddi_alert_count: int = 0
    created_at: str = ""
    updated_at: str = ""
