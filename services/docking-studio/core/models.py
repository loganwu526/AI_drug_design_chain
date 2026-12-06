"""Pydantic v2 data schemas for the Anthropic Claude + BioNeMo Drug Discovery Platform."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


LLMProvider = Literal["auto", "local", "anthropic", "rule"]
LibraryFormat = Literal["csv", "sdf", "smi"]


def _normalize_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_llm_provider(value: Any) -> str:
    if value is None:
        return "auto"
    text = str(value).strip().lower()
    return text or "auto"


def _sanitize_identifier(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (value or "").strip()).strip("_")
    return (cleaned or fallback)[:64]


class ExecutionMode(str, Enum):
    """Where compute-heavy stages are executed or dispatched."""

    LOCAL = "local"
    DOCKER = "docker"
    REMOTE_HPC = "remote_hpc"


class GenerationMode(str, Enum):
    """Molecular skeleton generative design modes."""

    SCAFFOLD_HOPPING = "scaffold_hopping"
    R_GROUP = "r_group"
    LINKER = "linker"
    BIONEMO_MOLMIM = "bionemo_molmim"
    COVALENT_FOCUSED = "covalent_focused"
    DE_NOVO = "de_novo"


class TargetConfig(BaseModel):
    """Protein receptor target and binding site configuration."""

    target_name: str = Field(default="KRAS-G12C", min_length=1, max_length=120, description="Target protein name")
    pdb_id: str = Field(default="6OIM", min_length=1, max_length=32, description="RCSB PDB ID or local structure identifier")
    binding_site_center: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional explicit pocket center (x, y, z) in Angstroms; None uses crystal pocket detection",
    )
    box_size: tuple[float, float, float] = Field(
        default=(22.0, 22.0, 22.0), description="Docking grid box size (x, y, z) in Angstroms"
    )
    covalent_residue: str | None = Field(
        default="CYS12",
        description="Nucleophilic target residue for CovDocker (e.g., CYS12, CYS797, SER195), or None",
    )
    protein_sequence: str | None = Field(
        default=None, max_length=20000, description="Optional FASTA sequence for BioNeMo ESMFold / Boltz-2"
    )

    @field_validator("binding_site_center")
    @classmethod
    def validate_binding_site_center(
        cls, v: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if v is None:
            return None
        for coord in v:
            if not math.isfinite(coord) or not (-10000.0 <= coord <= 10000.0):
                raise ValueError("binding_site_center coordinates must be finite numbers in [-10000, 10000]")
        return v

    @field_validator("box_size")
    @classmethod
    def validate_box_size(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        for dim in v:
            if not math.isfinite(dim) or not (5.0 <= dim <= 100.0):
                raise ValueError("box_size dimensions must be finite numbers between 5.0 and 100.0 Angstroms")
        return v

    @field_validator("covalent_residue", "protein_sequence", mode="before")
    @classmethod
    def normalize_optional_fields(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)


class GeneratedMolecule(BaseModel):
    """Output candidate from Module 2 (Skeleton Generative Software)."""

    mol_id: str
    smiles: str
    scaffold_smiles: str
    generation_mode: str = GenerationMode.SCAFFOLD_HOPPING.value
    engine: str = "REINVENT4+BioNeMo-MolMIM"
    qed: float = Field(ge=0.0, le=1.0)
    sa_score: float = Field(ge=1.0, le=10.0)
    tanimoto_similarity: float = Field(ge=0.0, le=1.0)
    warhead_type: str | None = None
    rationale: str = ""


class ADMEResult(BaseModel):
    """Output from Module 3 (Solubility & ADME-Tox Screening)."""

    mol_id: str
    smiles: str
    mw: float
    logp: float
    logd: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    esol_logs: float = Field(description="Delaney ESOL LogS (mol/L)")
    solubility_mg_ml: float = Field(description="Predicted aqueous solubility (mg/mL)")
    solubility_class: str = Field(description="High | Moderate | Low | Insoluble")
    hia_prob: float = Field(ge=0.0, le=1.0, description="Human Intestinal Absorption probability")
    bbb_prob: float = Field(ge=0.0, le=1.0, description="Blood-Brain Barrier penetration probability")
    caco2_cm_s: float = Field(description="Predicted Caco-2 permeability (1e-6 cm/s)")
    pgp_substrate_prob: float = Field(ge=0.0, le=1.0)
    cyp_inhibition: dict[str, float] = Field(
        default_factory=dict, description="CYP1A2, CYP2C9, CYP2C19, CYP2D6, CYP3A4 inhibition probabilities"
    )
    herg_risk: float = Field(ge=0.0, le=1.0)
    ames_prob: float = Field(ge=0.0, le=1.0)
    dili_prob: float = Field(ge=0.0, le=1.0)
    lipinski_violations: int = Field(ge=0)
    pains_alerts: list[str] = Field(default_factory=list)
    adme_score: float = Field(ge=0.0, le=100.0)
    passed_filter: bool


class DockingPose(BaseModel):
    """Output from Module 1 (CovDocker, AutoDock Vina/GPU, BioNeMo DiffDock)."""

    pose_id: str
    mol_id: str
    smiles: str
    engine: str = Field(description="CovDocker | AutoDock-Vina | BioNeMo-DiffDock")
    is_covalent: bool
    covalent_residue: str | None = None
    warhead_type: str | None = None
    covalent_bond_distance_a: float | None = None
    binding_energy_kcal: float = Field(description="Docking score / binding energy in kcal/mol")
    vina_terms: dict[str, float] = Field(default_factory=dict)
    diffdock_confidence: float | None = None
    interacting_residues: list[str] = Field(default_factory=list)
    pdb_block: str = Field(description="3D receptor-ligand complex PDB block")
    execution_artifact: dict[str, Any] = Field(default_factory=dict)


class MDSimulationResult(BaseModel):
    """Output from Module 4 (OpenMM / GROMACS MD Simulation)."""

    mol_id: str
    pose_id: str
    engine: str = Field(default="OpenMM", description="OpenMM | GROMACS")
    forcefield: str = "Amber14 + OpenFF-2.1.0"
    solvent_model: str = "TIP3P explicit (0.15M NaCl)"
    duration_ns: float = 50.0
    temperature_k: float = 310.0
    mean_protein_rmsd_a: float
    mean_ligand_rmsd_a: float
    ligand_rmsd_drift_a: float
    hbond_occupancy: float = Field(ge=0.0, le=1.0)
    radius_of_gyration_a: float
    pocket_stability_score: float = Field(ge=0.0, le=100.0)
    time_ps: list[float] = Field(default_factory=list)
    protein_rmsd_series: list[float] = Field(default_factory=list)
    ligand_rmsd_series: list[float] = Field(default_factory=list)
    potential_energy_series: list[float] = Field(default_factory=list)
    openmm_script: str = ""
    slurm_script: str = ""
    execution_artifact: dict[str, Any] = Field(default_factory=dict)


class FreeEnergyResult(BaseModel):
    """Output from Module 5 (OpenFE Alchemical FEP + MM-GBSA/MM-PBSA + Covalent Kinetics)."""

    mol_id: str
    pose_id: str
    method: str = "OpenFE-ABFE+MM-GBSA"
    dg_mmgbsa_kcal: float
    dg_fep_kcal: float
    dg_fep_uncertainty_kcal: float
    vdw_term_kcal: float
    elec_term_kcal: float
    polar_solvation_kcal: float
    nonpolar_sasa_kcal: float
    entropy_tds_kcal: float
    predicted_kd_nm: float
    predicted_ic50_nm: float
    ki_reversible_nm: float | None = None
    kinact_s_inv: float | None = None
    kinact_ki_m_inv_s_inv: float | None = None
    per_residue_decomposition: dict[str, float] = Field(default_factory=dict)
    execution_artifact: dict[str, Any] = Field(default_factory=dict)


class LeadSummary(BaseModel):
    """Unified ranked candidate summary across all 5 modules."""

    rank: int
    mol_id: str
    smiles: str
    warhead_type: str | None = None
    adme_score: float
    solubility_mg_ml: float
    esol_logs: float
    covdocker_kcal: float | None = None
    autodock_kcal: float | None = None
    md_ligand_rmsd_a: float
    pocket_stability_score: float
    dg_fep_kcal: float
    predicted_kd_nm: float
    kinact_ki_m_inv_s_inv: float | None = None
    overall_lead_score: float


class PipelineRequest(BaseModel):
    """End-to-end discovery workflow request."""

    project_name: str = Field(default="KRAS-G12C-Covalent-Discovery", min_length=1, max_length=160)
    seed_smiles: str = Field(
        default="C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
        min_length=1,
        max_length=2000,
    )
    target: TargetConfig = Field(default_factory=TargetConfig)
    generation_mode: GenerationMode = Field(default=GenerationMode.SCAFFOLD_HOPPING)
    num_candidates: int = Field(default=6, ge=1, le=30)
    adme_min_score: float = Field(default=45.0, ge=0.0, le=100.0)
    min_esol_logs: float = Field(default=-6.5, ge=-15.0, le=5.0)
    docking_engines: list[str] = Field(
        default_factory=lambda: ["CovDocker", "AutoDock-Vina"],
        min_length=1,
        max_length=5,
    )
    md_duration_ns: float = Field(default=50.0, ge=1.0, le=500.0)
    md_temperature_k: float = Field(default=310.0, ge=100.0, le=600.0)
    md_top_k: int = Field(default=3, ge=1, le=10)
    execution_mode: ExecutionMode = ExecutionMode.LOCAL
    use_bionemo_nim: bool = True
    ask_claude_analysis: bool = True
    llm_provider: LLMProvider = Field(default="auto", description="auto | local | anthropic | rule")
    local_model: str | None = Field(default=None, description="Optional local LLM model name, e.g. gemma4:e4b")

    @field_validator("seed_smiles")
    @classmethod
    def validate_seed_smiles_non_empty(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("seed_smiles must not be empty")
        return text

    @field_validator("docking_engines")
    @classmethod
    def validate_docking_engines(cls, v: list[str]) -> list[str]:
        cleaned = [e.strip() for e in v if e and e.strip()]
        if not cleaned:
            raise ValueError("docking_engines must contain at least one valid engine")
        return cleaned

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_pipeline_llm_provider(cls, v: Any) -> str:
        return _normalize_llm_provider(v)

    @field_validator("local_model", mode="before")
    @classmethod
    def normalize_pipeline_local_model(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)


class PipelineReport(BaseModel):
    """Full pipeline telemetry and outputs across Modules 1–5."""

    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    project_name: str
    execution_mode: ExecutionMode
    target: TargetConfig
    funnel_counts: dict[str, int] = Field(default_factory=dict)
    generated_molecules: list[GeneratedMolecule] = Field(default_factory=list)
    adme_results: list[ADMEResult] = Field(default_factory=list)
    docking_poses: list[DockingPose] = Field(default_factory=list)
    md_results: list[MDSimulationResult] = Field(default_factory=list)
    free_energy_results: list[FreeEnergyResult] = Field(default_factory=list)
    lead_ranking: list[LeadSummary] = Field(default_factory=list)
    claude_sar_summary: str = ""
    backend_scripts: dict[str, str] = Field(default_factory=dict)
    nim_provenance: dict[str, Any] = Field(default_factory=dict)


class AgentChatRequest(BaseModel):
    """User message to the Anthropic Claude / Local LLM + BioNeMo Scientist Copilot."""

    message: str = Field(..., min_length=1, max_length=8000)
    pipeline_context: dict[str, Any] | None = None
    history: list[dict[str, str]] = Field(default_factory=list, max_length=50)
    execution_mode: ExecutionMode = ExecutionMode.LOCAL
    llm_provider: LLMProvider = Field(default="auto", description="auto | local | anthropic | rule")
    local_model: str | None = Field(default=None, description="Optional local LLM model name, e.g. gemma4:e4b")

    @field_validator("message")
    @classmethod
    def validate_message_non_empty(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("message must not be empty")
        return text

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_chat_llm_provider(cls, v: Any) -> str:
        return _normalize_llm_provider(v)

    @field_validator("local_model", mode="before")
    @classmethod
    def normalize_chat_local_model(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)


class AgentChatResponse(BaseModel):
    """Response from the Anthropic Claude + BioNeMo Agent."""

    reply: str
    provider: str
    model: str
    tools_invoked: list[str] = Field(default_factory=list)
    structured_results: dict[str, Any] | None = None


class TargetUploadRequest(BaseModel):
    """Request for uploading a custom receptor PDB structure to data/targets/."""

    pdb_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Custom PDB identifier (sanitized to uppercase [A-Za-z0-9_-]{1,32})",
    )
    pdb_content: str = Field(
        ...,
        min_length=1,
        description="Raw PDB file content (max 15 MB, at least 10 ATOM records)",
    )

    @field_validator("pdb_id")
    @classmethod
    def sanitize_pdb_id(cls, v: str) -> str:
        raw = (v or "").strip()
        if not raw:
            raise ValueError("pdb_id must not be empty")
        if ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw:
            raise ValueError("Invalid pdb_id: path traversal characters are not allowed")
        if raw.lower().endswith(".pdb"):
            raw = raw[:-4]
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
        if not cleaned:
            raise ValueError("pdb_id must contain alphanumeric characters (A-Za-z0-9_-)")
        return cleaned[:32].upper()

    @field_validator("pdb_content")
    @classmethod
    def validate_pdb_content_size(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("pdb_content must not be empty")
        if len(v.encode("utf-8")) > 15 * 1024 * 1024:
            raise ValueError("pdb_content exceeds maximum allowed size of 15 MB")
        return v


class PocketDetectRequest(BaseModel):
    """Request for Blind 3D Binding Pocket Detection."""

    pdb_id: str | None = Field(default="6OIM", max_length=32, description="RCSB PDB ID or local structure identifier")
    pdb_content: str | None = Field(
        default=None,
        max_length=5_000_000,
        description="Optional raw PDB text for custom uploaded receptor structures",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum number of top ranked pockets to return")

    @field_validator("pdb_id", "pdb_content", mode="before")
    @classmethod
    def normalize_optional_pdb_fields(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)

    @model_validator(mode="after")
    def validate_pdb_source(self) -> "PocketDetectRequest":
        if not self.pdb_id and not self.pdb_content:
            raise ValueError("Either pdb_id or pdb_content must be provided")
        return self


class PharmacophoreRequest(BaseModel):
    """Request for 3D Pharmacophore Extraction and optional Candidate Screening."""

    reference_smiles: str = Field(
        default="C=CC(=O)N1CCN(c2nc(=O)n3cc(C)c(c4c(O)cccc4)cc3n2)CC1",
        min_length=1,
        max_length=2000,
        description="Reference ligand SMILES for 3D pharmacophore extraction",
    )
    candidates: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=200,
        description="Optional list of candidate compounds [{'mol_id': ..., 'smiles': ...}] to screen",
    )
    min_fit_score: float = Field(default=0.4, ge=0.0, le=1.0)
    num_confs: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of 3D conformers per candidate for multi-conformer pharmacophore screening",
    )

    @field_validator("reference_smiles")
    @classmethod
    def validate_reference_smiles(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("reference_smiles must not be empty")
        return text

    @field_validator("candidates")
    @classmethod
    def validate_candidates(cls, items: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for idx, item in enumerate(items, start=1):
            smi = str(item.get("smiles", "")).strip()
            if not smi or len(smi) > 2000:
                raise ValueError(f"candidates[{idx - 1}].smiles must be 1..2000 characters")
            raw_id = item.get("mol_id")
            mol_id = _sanitize_identifier(str(raw_id), f"CAND-{idx:03d}") if raw_id else f"CAND-{idx:03d}"
            cleaned.append({"mol_id": mol_id, "smiles": smi})
        return cleaned


class Interaction2DRequest(BaseModel):
    """Request for 2D Ligand-Receptor Interaction Diagram analysis."""

    pdb_block: str = Field(..., min_length=10, max_length=5_000_000, description="Complex PDB text with ATOM and HETATM")
    smiles: str = Field(..., min_length=1, max_length=2000, description="Ligand SMILES string")

    @field_validator("pdb_block")
    @classmethod
    def validate_pdb_block(cls, v: str) -> str:
        text = v.strip()
        if len(text) < 10:
            raise ValueError("pdb_block must contain valid PDB coordinates")
        return text

    @field_validator("smiles")
    @classmethod
    def validate_smiles(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("smiles must not be empty")
        return text


class VirtualScreenRequest(BaseModel):
    """Request for High-Throughput Compound Library Virtual Screening (CSV/SDF/SMI)."""

    library_text: str | None = Field(
        default=None,
        max_length=10_000_000,
        description="Raw compound library text in CSV, SDF, or SMI format",
    )
    file_format: LibraryFormat = Field(default="csv", description="csv | sdf | smi")
    compounds: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=500,
        description="Optional pre-parsed compounds [{'mol_id': ..., 'smiles': ...}]",
    )
    max_compounds: int = Field(default=100, ge=1, le=500)
    target: TargetConfig = Field(default_factory=TargetConfig)
    min_adme_score: float = Field(default=40.0, ge=0.0, le=100.0)
    min_esol_logs: float = Field(default=-6.5, ge=-15.0, le=5.0)
    max_lipinski: int = Field(default=1, ge=0, le=4)
    dock_top_k: int = Field(default=5, ge=1, le=20)
    reference_pharmacophore_smiles: str | None = Field(default=None, max_length=2000)
    docking_engines: list[str] | None = Field(default=None, max_length=5)
    execution_mode: ExecutionMode = ExecutionMode.LOCAL

    @field_validator("library_text", "reference_pharmacophore_smiles", mode="before")
    @classmethod
    def normalize_optional_vs_fields(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)

    @field_validator("file_format", mode="before")
    @classmethod
    def normalize_file_format(cls, v: Any) -> str:
        if v is None:
            return "csv"
        return str(v).strip().lower() or "csv"

    @field_validator("compounds")
    @classmethod
    def validate_compounds(cls, items: list[dict[str, str]]) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for idx, item in enumerate(items, start=1):
            smi = str(item.get("smiles", "")).strip()
            if not smi or len(smi) > 2000:
                raise ValueError(f"compounds[{idx - 1}].smiles must be 1..2000 characters")
            raw_id = item.get("mol_id")
            mol_id = _sanitize_identifier(str(raw_id), f"VS-{idx:03d}") if raw_id else f"VS-{idx:03d}"
            cleaned.append({"mol_id": mol_id, "smiles": smi})
        return cleaned

    @field_validator("docking_engines")
    @classmethod
    def validate_optional_engines(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        cleaned = [e.strip() for e in v if e and e.strip()]
        return cleaned or None

    @model_validator(mode="after")
    def validate_compound_source(self) -> "VirtualScreenRequest":
        if not self.library_text and not self.compounds:
            raise ValueError("Either library_text or non-empty compounds list must be provided")
        return self


class BiologicsRequest(BaseModel):
    """Request for Biologics / Antibody Sequence Developability Analysis."""

    sequence: str = Field(..., min_length=10, max_length=20000, description="Protein or antibody heavy chain (VH) amino acid sequence")
    light_chain_sequence: str | None = Field(
        default=None,
        max_length=20000,
        description="Optional antibody light chain (VL) amino acid sequence for paired VH+VL developability",
    )
    pdb_content: str | None = Field(
        default=None,
        max_length=15_000_000,
        description="Optional 3D PDB structure text for SASA-weighted SAP developability evaluation",
    )
    name: str = Field(default="mAb-Candidate", min_length=1, max_length=120)
    is_antibody: bool = True

    @field_validator("light_chain_sequence", "pdb_content", mode="before")
    @classmethod
    def normalize_light_chain_sequence(cls, v: Any) -> str | None:
        return _normalize_optional_str(v)

    @field_validator("sequence")
    @classmethod
    def validate_sequence_non_empty(cls, v: str) -> str:
        text = v.strip()
        if len(text) < 10:
            raise ValueError("sequence must contain at least 10 characters")
        return text

    @field_validator("name")
    @classmethod
    def validate_name_non_empty(cls, v: str) -> str:
        text = v.strip()
        if not text:
            raise ValueError("name must not be empty")
        return text
