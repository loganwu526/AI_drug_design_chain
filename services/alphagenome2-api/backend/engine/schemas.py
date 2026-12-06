"""Pydantic v2 data contracts for the AlphaGenome 2 inference engine."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


InferenceMode = Literal["simulation", "cloud_api", "local_jax"]
DirectionType = Literal["upregulation", "downregulation"]
InterventionType = Literal["CRISPRi", "CRISPRa", "BaseEdit", "EnhancerDelete"]
ProvenanceType = Literal["live_api", "cached_live", "simulated"]


class EngineConfig(BaseModel):
    """Current runtime configuration and capability status of the inference engine."""

    model_config = ConfigDict(extra="ignore")

    mode: InferenceMode = "simulation"
    effective_mode: InferenceMode = "simulation"
    api_key_configured: bool = False
    api_key_masked: Optional[str] = None
    vertex_project: Optional[str] = None
    jax_checkpoint_path: Optional[str] = None
    sdk_available: bool = False
    jax_available: bool = False
    degraded: bool = False
    config_locked: bool = False
    status_message: str = "高擬真 AlphaGenome 2 生物物理模擬引擎就緒 (Simulation)"
    available_modes: list[InferenceMode] = Field(
        default_factory=lambda: ["simulation", "cloud_api", "local_jax"]
    )


class EngineConfigUpdate(BaseModel):
    """Partial configuration update payload for hot-switching inference modes."""

    model_config = ConfigDict(extra="ignore")

    mode: Optional[InferenceMode] = None
    api_key: Optional[str] = None
    vertex_project: Optional[str] = None
    jax_checkpoint_path: Optional[str] = None


class VariantQuery(BaseModel):
    """Flexible variant or gene query input supported by predict_variant."""

    model_config = ConfigDict(extra="ignore")

    case_id: Optional[str] = None
    query: Optional[str] = None
    variant_id: Optional[str] = None
    rsid: Optional[str] = None
    chrom: Optional[str] = None
    pos: Optional[int] = Field(default=None, ge=1)
    ref: Optional[str] = None
    alt: Optional[str] = None
    gene_symbol: Optional[str] = None
    cell_state_id: Optional[str] = None
    disease: Optional[str] = None


class VariantInfo(BaseModel):
    """Resolved genetic variant metadata (hg38)."""

    variant_id: str
    chrom: str
    pos: int = Field(ge=1)
    ref: str = Field(min_length=1)
    alt: str = Field(min_length=1)
    rsid: Optional[str] = None
    consequence: str


class GenomicWindow(BaseModel):
    """1 Mb genomic locus context window centered around the variant/gene."""

    chrom: str
    start: int = Field(ge=1)
    end: int = Field(ge=1)
    window_size: int = Field(default=1_000_000, gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "GenomicWindow":
        if self.end < self.start:
            raise ValueError(f"GenomicWindow end ({self.end}) must be >= start ({self.start})")
        return self


class TargetGeneEffect(BaseModel):
    """Predicted causal target gene and allele-specific regulatory direction."""

    symbol: str
    ensembl_id: str
    tss: int
    strand: str
    biotype: str = "protein_coding"
    direction: DirectionType
    log2_fc: float
    causal_prob: float = Field(ge=0.0, le=1.0)


class PrimaryCellState(BaseModel):
    """Primary pathogenic cell state driving the cis-regulatory variant effect."""

    cell_state_id: str
    label: str
    tissue: str
    lineage: str


class ModalityTrack(BaseModel):
    """Ref/Alt/Delta modality signal vectors across the 1 Mb window."""

    ref: list[float]
    alt: list[float]
    delta: list[float]


class GenomicTracks(BaseModel):
    """Multi-modal regulatory tracks across 120 binned coordinates."""

    positions: list[int]
    rna_seq: ModalityTrack
    atac_seq: ModalityTrack
    h3k27ac: ModalityTrack


class GeneInWindow(BaseModel):
    """Annotated gene locus residing within the 1 Mb genomic window."""

    symbol: str
    ensembl_id: str
    start: int
    end: int
    tss: int
    strand: str
    is_target: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> "GeneInWindow":
        if self.end < self.start:
            raise ValueError(f"GeneInWindow end ({self.end}) must be >= start ({self.start})")
        return self


class E2GLink(BaseModel):
    """Enhancer-to-Gene regulatory arc prediction."""

    enhancer_start: int
    enhancer_end: int
    gene_symbol: str
    gene_tss: int
    ref_score: float
    alt_score: float
    delta_score: float
    cell_state_id: str


class CellStateEffect(BaseModel):
    """Single-cell state regulatory effect and UMAP projection coordinate."""

    cell_state_id: str
    label: str
    tissue: str
    lineage: str
    umap_x: float
    umap_y: float
    ref_expr: float
    alt_expr: float
    log2_fc: float
    atac_delta: float
    causal_prob: float = Field(ge=0.0, le=1.0)
    direction: DirectionType
    is_primary: bool = False


class PredictionSummary(BaseModel):
    """Executive biological interpretation and recommended drug-discovery action."""

    headline: str
    mechanism: str
    recommended_action: str
    confidence: float = Field(ge=0.0, le=1.0)


class VariantPredictionResponse(BaseModel):
    """Complete multi-modal 1 Mb AlphaGenome 2 variant prediction response."""

    case_id: Optional[str] = None
    title: str
    disease: str
    inference_mode: str
    mode_status: Optional[str] = None
    data_provenance: ProvenanceType = "simulated"
    provenance_detail: str = "高擬真 AlphaGenome 2 生物物理模擬引擎 (Biophysical Sim)"
    sdk_measured_log2_fc: Optional[float] = None
    sdk_fc_source: Optional[str] = None
    variant: VariantInfo
    window: GenomicWindow
    target_gene: TargetGeneEffect
    primary_cell_state: PrimaryCellState
    tracks: GenomicTracks
    genes_in_window: list[GeneInWindow]
    e2g_links: list[E2GLink]
    cell_state_effects: list[CellStateEffect]
    summary: PredictionSummary


class BenchmarkCaseSummary(BaseModel):
    """Lightweight benchmark case descriptor for list_benchmark_cases."""

    case_id: str
    title: str
    disease: str
    gene_symbol: str
    variant_id: str
    rsid: Optional[str] = None
    chrom: str
    pos: int
    ref: str
    alt: str
    primary_cell_state_id: str
    primary_cell_state_label: str
    tissue: str
    direction: DirectionType
    log2_fc: float
    causal_prob: float
    headline: str


class ISMRequest(BaseModel):
    """Request payload for In Silico Mutagenesis (ISM) and CRISPRi/a simulation."""

    model_config = ConfigDict(extra="ignore")

    variant_id: Optional[str] = None
    chrom: Optional[str] = None
    pos: Optional[int] = Field(default=None, ge=1)
    ref: Optional[str] = None
    alt: Optional[str] = None
    gene_symbol: str = "ETS2"
    cell_state_id: str = "Inflammatory_Macrophage"
    intervention_type: InterventionType = "CRISPRi"
    window_bp: int = Field(default=50, ge=10, le=200)


class ISMPositionScore(BaseModel):
    """Per-base nucleotide saturation mutagenesis scores at one genomic position."""

    offset: int
    genomic_pos: int
    ref_base: Literal["A", "C", "G", "T"]
    scores: dict[str, float]
    max_abs_score: float
    is_variant_pos: bool = False


class MotifHit(BaseModel):
    """Predicted transcription factor binding motif overlapping the regulatory window."""

    motif_name: str
    tf_family: str
    start_offset: int
    end_offset: int
    consensus_seq: str
    ref_binding_score: float
    alt_binding_score: float
    delta_binding: float
    effect: Literal["gain", "disruption", "strengthened", "weakened"]
    p_value: float


class OffTargetGene(BaseModel):
    """Predicted off-target transcriptional shift from enhancer perturbation."""

    symbol: str
    ensembl_id: str
    delta_log2_fc: float
    distance_bp: int
    risk_level: Literal["Low", "Moderate", "High"]


class PerturbationResult(BaseModel):
    """Simulated therapeutic intervention outcome (CRISPRi/CRISPRa/BaseEdit/EnhancerDelete)."""

    intervention_type: InterventionType
    baseline_disease_expr: float
    perturbed_expr: float
    healthy_ref_expr: float
    rescue_efficiency_pct: float = Field(ge=0.0, le=100.0)
    specificity_index: float = Field(ge=0.0, le=1.0)
    off_target_genes: list[OffTargetGene]
    interpretation: str


class ISMResponse(BaseModel):
    """Complete ISM nucleotide attribution, TF motif, and perturbation response."""

    variant_id: str
    chrom: str
    pos: int
    ref: str
    alt: str
    gene_symbol: str
    cell_state_id: str
    intervention_type: InterventionType
    window_bp: int
    inference_mode: str
    data_provenance: ProvenanceType = "simulated"
    provenance_detail: str = "高擬真 AlphaGenome 2 生物物理模擬引擎 (Biophysical Sim)"
    sequence_window: list[ISMPositionScore]
    motif_hits: list[MotifHit]
    perturbation_result: PerturbationResult


class ScRNAConditionRequest(BaseModel):
    """Few-shot custom scRNA-seq conditioning payload."""

    model_config = ConfigDict(extra="ignore")

    profile_name: str = "Custom_Cell_Profile"
    tissue: str = "Colon Lamina Propria"
    gene_symbol: str = "ETS2"
    chrom: Optional[str] = None
    pos: Optional[int] = Field(default=None, ge=1)
    ref: Optional[str] = None
    alt: Optional[str] = None
    marker_expression: Optional[dict[str, float]] = None
    csv_text: Optional[str] = None


class MatchedReferenceState(BaseModel):
    """Cosine similarity match between user scRNA-seq profile and atlas state."""

    cell_state_id: str
    label: str
    tissue: str
    lineage: str
    cosine_similarity: float = Field(ge=-1.0, le=1.0)
    umap_x: float
    umap_y: float
    reference_log2_fc: float


class PredictedTargetEffect(BaseModel):
    """Target gene regulatory prediction conditioned on the custom scRNA-seq state."""

    gene_symbol: str
    profile_name: str
    tissue: str
    ref_expr: float
    alt_expr: float
    log2_fc: float
    atac_delta: float
    causal_prob: float = Field(ge=0.0, le=1.0)
    direction: DirectionType
    closest_state_id: str
    closest_state_label: str
    top_similarity: float
    interpretation: str


class ScRNAConditionResponse(BaseModel):
    """Response for POST /api/v1/predict/scrna-condition."""

    profile_name: str
    tissue: str
    gene_symbol: str
    inference_mode: str
    data_provenance: ProvenanceType = "simulated"
    provenance_detail: str = "高擬真 AlphaGenome 2 生物物理模擬引擎 (Biophysical Sim)"
    matched_marker_count: int = 0
    variant: dict[str, object]
    parsed_markers: dict[str, float]
    projected_umap: dict[str, float]
    matched_reference_states: list[MatchedReferenceState]
    predicted_target_effect: PredictedTargetEffect


class VariantCompareRequest(BaseModel):
    """Side-by-side fine-mapping comparison request for multiple candidate variants."""

    model_config = ConfigDict(extra="ignore")

    queries: list[VariantQuery] = Field(min_length=1, max_length=20)
    cell_state_id: Optional[str] = None


class VariantCompareItem(BaseModel):
    """Normalized summary entry for one variant in a side-by-side comparison."""

    rank: int
    variant_id: str
    gene_symbol: str
    chrom: str
    pos: int
    ref: str
    alt: str
    primary_cell_state_id: str
    direction: DirectionType
    log2_fc: float
    causal_prob: float = Field(ge=0.0, le=1.0)
    data_provenance: ProvenanceType = "simulated"
    sdk_measured_log2_fc: Optional[float] = None
    headline: str


class VariantCompareResponse(BaseModel):
    """Ranked multi-variant comparison result for fine-mapping."""

    items: list[VariantCompareItem]
    top_causal_variant_id: str
    summary: str


class HaplotypeRequest(BaseModel):
    """Multi-variant cis-haplotype & epistasis interaction request."""

    model_config = ConfigDict(extra="ignore")

    variants: list[VariantQuery] = Field(min_length=2, max_length=10)
    gene_symbol: Optional[str] = None
    cell_state_id: Optional[str] = None


class HaplotypeResponse(BaseModel):
    """Predicted additive vs. cis-epistatic combined regulatory effect across a haplotype."""

    gene_symbol: str
    cell_state_id: str
    variant_ids: list[str]
    individual_log2_fcs: list[float]
    additive_log2_fc: float
    epistasis_delta: float
    combined_log2_fc: float
    combined_direction: DirectionType
    combined_causal_prob: float = Field(ge=0.0, le=1.0)
    interaction_type: Literal["synergistic", "antagonistic", "additive"]
    interpretation: str


# ---------------------------------------------------------------------------
# CellGemma (google/cellgemma-e4b) Perturbation & Virtual Screening Schemas
# ---------------------------------------------------------------------------

CellGemmaMode = Literal["remote_gpu", "local_gpu", "calibrated_simulation"]
CellGemmaPerturbationType = Literal["small_molecule", "crispr", "cytokine"]
CellGemmaDecoderName = Literal["tahoe", "l1000", "k562", "norman", "stage1_only"]
CellGemmaProvenance = Literal["live_gpu", "cached_gpu", "simulated"]


class CellGemmaPreset(BaseModel):
    """Curated perturbation preset demonstrating CellGemma therapeutic screening."""

    preset_id: str
    title: str
    description: str
    cell_state_id: str
    target_gene: str
    target_direction: DirectionType
    disease_context: str
    perturbation_type: CellGemmaPerturbationType
    perturbation_name: str
    smiles: Optional[str] = None
    dose_um: Optional[float] = 1.0
    decoder: CellGemmaDecoderName = "tahoe"


class CellGemmaStatusResponse(BaseModel):
    """Runtime status, available decoders, and curated presets for CellGemma."""

    mode: CellGemmaMode
    effective_mode: CellGemmaMode
    model_name: str = "google/cellgemma-e4b"
    remote_endpoint_configured: bool = False
    remote_endpoint_masked: Optional[str] = None
    local_gpu_available: bool = False
    available_decoders: list[CellGemmaDecoderName]
    status_message: str
    presets: list[CellGemmaPreset]


class CellGemmaPerturbRequest(BaseModel):
    """Request payload for CellGemma two-stage cellular perturbation prediction."""

    model_config = ConfigDict(extra="ignore")

    cell_state_id: str = "Inflammatory_Macrophage"
    cell_source_label: Optional[str] = None
    custom_expression: Optional[dict[str, float]] = None
    target_gene: Optional[str] = "ETS2"
    target_direction: Optional[DirectionType] = "upregulation"
    disease_context: Optional[str] = None
    perturbation_type: CellGemmaPerturbationType = "crispr"
    perturbation_name: str = Field(..., min_length=1, max_length=160)
    smiles: Optional[str] = Field(default=None, max_length=512)
    dose_um: Optional[float] = Field(default=1.0, ge=0.0, le=10000.0)
    decoder: CellGemmaDecoderName = "k562"
    top_k_genes: int = Field(default=20, ge=6, le=60)


class ResidualGeneShift(BaseModel):
    """Single residual differentially expressed gene predicted by CellGemma."""

    gene: str
    sign: Literal["+", "-"]
    rank: int = Field(ge=1)
    residual_score: float
    predicted_lfc: float
    baseline_expr: float
    perturbed_expr: float
    is_target_gene: bool = False
    pathway_tag: Optional[str] = None


class PathwayImpact(BaseModel):
    """Aggregated pathway shift derived from CellGemma residual gene rankings."""

    pathway: str
    direction: Literal["activated", "suppressed"]
    score: float
    matched_genes: list[str]


class CellGemmaPerturbResponse(BaseModel):
    """Full response for CellGemma single-cell perturbation prediction."""

    mode: CellGemmaMode
    data_provenance: CellGemmaProvenance
    provenance_detail: str
    model_name: str = "google/cellgemma-e4b"
    decoder: CellGemmaDecoderName
    cell_state_id: str
    cell_source_label: str
    cell_sentence_preview: str
    cell_sentence_gene_count: int
    perturbation_type: CellGemmaPerturbationType
    perturbation_name: str
    smiles: Optional[str] = None
    dose_um: Optional[float] = None
    target_gene: Optional[str] = None
    target_direction: Optional[DirectionType] = None
    target_gene_lfc: Optional[float] = None
    disease_reversal_score: float = Field(ge=-100.0, le=100.0)
    reversal_verdict: str
    sensitizing_signals: list[str]
    safety_flags: list[str]
    residual_genes: list[ResidualGeneShift]
    pathway_impacts: list[PathwayImpact]
    latency_ms: float


class CellGemmaScreenCandidate(BaseModel):
    """Candidate compound, CRISPR edit, or cytokine in a virtual screening batch."""

    model_config = ConfigDict(extra="ignore")

    perturbation_type: CellGemmaPerturbationType
    perturbation_name: str = Field(..., min_length=1, max_length=160)
    smiles: Optional[str] = Field(default=None, max_length=512)
    dose_um: Optional[float] = Field(default=1.0, ge=0.0, le=10000.0)
    decoder: Optional[CellGemmaDecoderName] = None


class CellGemmaScreenRequest(BaseModel):
    """Batch virtual screening request comparing up to 10 perturbations."""

    model_config = ConfigDict(extra="ignore")

    cell_state_id: str = "Inflammatory_Macrophage"
    cell_source_label: Optional[str] = None
    custom_expression: Optional[dict[str, float]] = None
    target_gene: Optional[str] = "ETS2"
    target_direction: Optional[DirectionType] = "upregulation"
    disease_context: Optional[str] = None
    decoder: CellGemmaDecoderName = "tahoe"
    candidates: list[CellGemmaScreenCandidate] = Field(..., min_length=1, max_length=10)


class CellGemmaScreenItem(BaseModel):
    """Ranked virtual screening result row for one candidate perturbation."""

    rank: int = Field(ge=1)
    perturbation_type: CellGemmaPerturbationType
    perturbation_name: str
    smiles: Optional[str] = None
    decoder: CellGemmaDecoderName
    target_gene_lfc: Optional[float] = None
    disease_reversal_score: float = Field(ge=-100.0, le=100.0)
    reversal_verdict: str
    top_up_genes: list[str]
    top_down_genes: list[str]
    safety_flag_count: int = 0
    data_provenance: CellGemmaProvenance


class CellGemmaScreenResponse(BaseModel):
    """Response payload for POST /api/v1/cellgemma/screen."""

    cell_state_id: str
    cell_source_label: str
    target_gene: Optional[str] = None
    target_direction: Optional[DirectionType] = None
    mode: CellGemmaMode
    data_provenance: CellGemmaProvenance
    results: list[CellGemmaScreenItem]
    latency_ms: float
