export type InferenceMode = 'simulation' | 'cloud_api' | 'local_jax';

export type DataProvenance = 'live_api' | 'cached_live' | 'simulated';

export type RegulatoryDirection = 'upregulation' | 'downregulation';

export type InterventionType = 'CRISPRi' | 'CRISPRa' | 'BaseEdit' | 'EnhancerDelete';

export type ExportFormat = 'markdown' | 'json' | 'csv' | 'html';

export interface HealthResponse {
  status: string;
  mode: InferenceMode | string;
  version: string;
  effective_mode?: string;
  sdk_available?: boolean;
  jax_available?: boolean;
  degraded?: boolean;
  config_locked?: boolean;
  details?: string;
  features?: string[];
}

export interface EngineConfig {
  mode: InferenceMode;
  effective_mode: InferenceMode;
  api_key_configured: boolean;
  api_key_masked?: string | null;
  vertex_project?: string | null;
  jax_checkpoint_path?: string | null;
  sdk_available: boolean;
  jax_available: boolean;
  degraded: boolean;
  config_locked?: boolean;
  status_message: string;
  available_modes?: InferenceMode[];
}

export interface EngineConfigUpdate {
  mode?: InferenceMode;
  api_key?: string | null;
  vertex_project?: string | null;
  jax_checkpoint_path?: string | null;
}

export interface BenchmarkCaseSummary {
  case_id: string;
  title: string;
  disease: string;
  gene_symbol: string;
  variant_id: string;
  rsid?: string | null;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  primary_cell_state_id: string;
  primary_cell_state_label: string;
  tissue: string;
  direction: RegulatoryDirection;
  log2_fc: number;
  causal_prob: number;
  headline: string;
}

export interface VariantInfo {
  variant_id: string;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  rsid?: string | null;
  consequence: string;
}

export interface GenomicWindow {
  chrom: string;
  start: number;
  end: number;
  window_size: number;
}

export interface TargetGeneInfo {
  symbol: string;
  ensembl_id: string;
  tss: number;
  strand: string;
  biotype: string;
  direction: RegulatoryDirection;
  log2_fc: number;
  causal_prob: number;
}

export interface PrimaryCellStateInfo {
  cell_state_id: string;
  label: string;
  tissue: string;
  lineage: string;
}

export interface SignalTrackSeries {
  ref: number[];
  alt: number[];
  delta: number[];
}

export interface GenomicTracks {
  positions: number[];
  rna_seq: SignalTrackSeries;
  atac_seq: SignalTrackSeries;
  h3k27ac: SignalTrackSeries;
}

export interface GeneInWindow {
  symbol: string;
  ensembl_id: string;
  start: number;
  end: number;
  tss: number;
  strand: string;
  is_target: boolean;
}

export interface E2GLink {
  enhancer_start: number;
  enhancer_end: number;
  gene_symbol: string;
  gene_tss: number;
  ref_score: number;
  alt_score: number;
  delta_score: number;
  cell_state_id: string;
}

export interface CellStateEffect {
  cell_state_id: string;
  label: string;
  tissue: string;
  lineage: string;
  umap_x: number;
  umap_y: number;
  ref_expr: number;
  alt_expr: number;
  log2_fc: number;
  atac_delta: number;
  causal_prob: number;
  direction: RegulatoryDirection;
  is_primary: boolean;
}

export interface PredictionSummary {
  headline: string;
  mechanism: string;
  recommended_action: string;
  confidence: number | string;
}

export interface VariantPredictionResponse {
  case_id: string | null;
  title: string;
  disease: string;
  inference_mode: string;
  mode_status?: string | null;
  data_provenance?: DataProvenance;
  provenance_detail?: string;
  sdk_measured_log2_fc?: number | null;
  sdk_fc_source?: string | null;
  variant: VariantInfo;
  window: GenomicWindow;
  target_gene: TargetGeneInfo;
  primary_cell_state: PrimaryCellStateInfo;
  tracks: GenomicTracks;
  genes_in_window: GeneInWindow[];
  e2g_links: E2GLink[];
  cell_state_effects: CellStateEffect[];
  summary: PredictionSummary;
}

export interface VariantQueryPayload {
  query?: string;
  case_id?: string | null;
  variant_id?: string | null;
  gene_symbol?: string | null;
  rsid?: string | null;
  chrom?: string | null;
  pos?: number | null;
  ref?: string | null;
  alt?: string | null;
  cell_state_id?: string | null;
  disease?: string | null;
}

export interface SequenceBaseScores {
  A: number;
  C: number;
  G: number;
  T: number;
  [key: string]: number;
}

export interface ISMPositionScore {
  offset: number;
  genomic_pos: number;
  ref_base: 'A' | 'C' | 'G' | 'T' | string;
  scores: SequenceBaseScores;
  max_abs_score: number;
  is_variant_pos: boolean;
}

export interface MotifHit {
  motif_name: string;
  tf_family: string;
  start_offset: number;
  end_offset: number;
  consensus_seq: string;
  ref_binding_score: number;
  alt_binding_score: number;
  delta_binding: number;
  effect: 'gain' | 'disruption' | 'strengthened' | 'weakened' | string;
  p_value: number;
}

export interface OffTargetGeneRisk {
  symbol: string;
  ensembl_id: string;
  delta_log2_fc: number;
  distance_bp: number;
  risk_level: 'Low' | 'Moderate' | 'High' | string;
}

export interface PerturbationResult {
  intervention_type: InterventionType | string;
  baseline_disease_expr: number;
  perturbed_expr: number;
  healthy_ref_expr: number;
  rescue_efficiency_pct: number;
  specificity_index: number;
  off_target_genes: OffTargetGeneRisk[];
  interpretation: string;
}

export interface ISMRequestPayload {
  variant_id?: string | null;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  gene_symbol: string;
  cell_state_id: string;
  intervention_type: InterventionType;
  window_bp?: number;
}

export interface ISMResponse {
  variant_id: string;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  gene_symbol: string;
  cell_state_id: string;
  intervention_type: InterventionType | string;
  window_bp: number;
  inference_mode: string;
  data_provenance?: DataProvenance;
  provenance_detail?: string;
  sequence_window: ISMPositionScore[];
  motif_hits: MotifHit[];
  perturbation_result: PerturbationResult;
}

export interface ScRNAConditionRequest {
  profile_name: string;
  tissue: string;
  gene_symbol: string;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  marker_expression?: Record<string, number> | null;
  csv_text?: string | null;
}

export interface MatchedReferenceState {
  cell_state_id: string;
  label: string;
  tissue: string;
  lineage: string;
  cosine_similarity: number;
  umap_x: number;
  umap_y: number;
  reference_log2_fc: number;
}

export interface CustomPredictedTargetEffect {
  gene_symbol: string;
  profile_name: string;
  tissue: string;
  ref_expr: number;
  alt_expr: number;
  log2_fc: number;
  atac_delta: number;
  causal_prob: number;
  direction: RegulatoryDirection;
  closest_state_id: string;
  closest_state_label: string;
  top_similarity: number;
  interpretation: string;
}

export interface ScRNAConditionResponse {
  profile_name: string;
  tissue: string;
  gene_symbol: string;
  inference_mode: string;
  data_provenance?: DataProvenance;
  provenance_detail?: string;
  matched_marker_count?: number;
  variant: Record<string, unknown>;
  parsed_markers: Record<string, number>;
  projected_umap: Record<string, number>;
  matched_reference_states: MatchedReferenceState[];
  predicted_target_effect: CustomPredictedTargetEffect;
}

export interface DataSourcesInfo {
  open_targets: string;
  ensembl: string;
  chembl: string;
  gwas_clinvar: string;
}

export interface GeneticEvidence {
  open_targets_score: number;
  gwas_traits: string[];
  clinvar_significance: string;
  mendelian_evidence: string;
  gnomad_pli?: number | null;
  gnomad_loeuf?: number | null;
}

export interface RadarScores {
  genetic_causality: number;
  cell_state_specificity: number;
  small_molecule_tractability: number;
  biologics_protac_tractability: number;
  safety_margin: number;
  clinical_precedence: number;
}

export interface ModalityRecommendation {
  modality: string;
  priority: 'Primary' | 'Secondary' | 'Contraindicated';
  fit_score: number;
  rationale: string;
  required_action: string;
}

export interface KnownCompound {
  name: string;
  chembl_id: string;
  mechanism: string;
  max_phase: number;
  pchembl: number | null;
  direction_match: boolean;
  indication: string;
}

export interface OrganSafetyItem {
  organ: string;
  cell_type: string;
  baseline_expression: number;
  chromatin_accessibility: number;
  toxicity_risk: 'Low' | 'Moderate' | 'High';
  notes: string;
}

export interface ExternalLinks {
  open_targets: string;
  ensembl: string;
  chembl: string;
}

export interface DruggabilityScoreBreakdown {
  weights?: Record<string, number>;
  contributions?: Record<string, number>;
  organ_safety?: {
    high_risk_organs?: number;
    moderate_risk_organs?: number;
    penalty_applied?: number;
    gnomad_constraint_penalty?: number;
    adjusted_safety_margin?: number;
  };
  gnomad_constraint?: {
    pli?: number | null;
    loeuf?: number | null;
    source?: string;
  };
  gtex_live_used?: boolean;
}

export interface DruggabilityResponse {
  gene_symbol: string;
  ensembl_id: string;
  full_name: string;
  protein_class: string;
  direction: RegulatoryDirection;
  cell_state: string;
  data_sources: DataSourcesInfo;
  genetic_evidence: GeneticEvidence;
  radar_scores: RadarScores;
  overall_priority_score: number;
  score_breakdown?: DruggabilityScoreBreakdown | null;
  modality_recommendations: ModalityRecommendation[];
  known_compounds: KnownCompound[];
  organ_safety_profile: OrganSafetyItem[];
  external_links: ExternalLinks;
}

export interface BatchVariantResult {
  rank: number;
  variant_id: string;
  rsid?: string | null;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  gene_symbol: string;
  ensembl_id?: string;
  direction: RegulatoryDirection;
  log2_fc: number;
  causal_prob: number;
  cell_state_specificity: number;
  druggability_score: number;
  priority_score: number;
  top_modality: string;
  top_compound?: string | null;
  max_clinical_phase?: number;
  safety_flag?: 'Low' | 'Moderate' | 'High' | string;
  consequence?: string;
  rationale?: string;
}

export interface BatchJob {
  job_id: string;
  status: string;
  created_at: string;
  target_cell_state: string;
  disease_context: string;
  total_variants: number;
  completed_variants: number;
  results: BatchVariantResult[];
}

export interface BatchSubmitRequest {
  vcf_text: string;
  target_cell_state: string;
  disease_context: string;
}

export interface SampleVCFResponse {
  filename?: string;
  variant_count?: number;
  vcf_text: string;
}

export interface ExportDossierRequest {
  case_data: VariantPredictionResponse;
  druggability_data?: DruggabilityResponse | null;
  ism_data?: ISMResponse | null;
  fmt: ExportFormat;
}

export interface ExportDossierResponse {
  filename: string;
  mime_type: string;
  content: string;
}

export interface AuthUser {
  user_id: string;
  email: string;
  display_name: string;
  role: 'admin' | 'researcher' | string;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: AuthUser;
}

export interface Workspace {
  workspace_id: string;
  owner_user_id: string;
  name: string;
  description: string;
  is_team_shared: boolean;
  item_count: number;
  user_role?: 'owner' | 'editor' | 'viewer' | string | null;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceMember {
  workspace_id?: string;
  user_id: string;
  email?: string | null;
  display_name?: string | null;
  role: 'owner' | 'editor' | 'viewer' | string;
  created_at?: string;
}

export interface VariantCompareItem {
  rank: number;
  variant_id: string;
  gene_symbol: string;
  chrom: string;
  pos: number;
  ref: string;
  alt: string;
  primary_cell_state_id: string;
  direction: RegulatoryDirection;
  log2_fc: number;
  causal_prob: number;
  data_provenance?: DataProvenance;
  sdk_measured_log2_fc?: number | null;
  headline: string;
}

export interface VariantCompareResponse {
  items: VariantCompareItem[];
  top_causal_variant_id: string;
  summary: string;
}

export interface WorkspaceItem {
  item_id: string;
  workspace_id: string;
  title: string;
  gene_symbol: string;
  variant_id: string;
  cell_state_id: string;
  direction: RegulatoryDirection | string;
  notes: string;
  snapshot: {
    prediction: VariantPredictionResponse;
    selectedCellStateId?: string;
    activeIntervention?: InterventionType;
  };
  created_by: string;
  created_at: string;
}

export interface ShareCreateResponse {
  share_id: string;
  share_path: string;
  title: string;
  gene_symbol: string;
  variant_id: string;
  created_at: string;
}

export interface ShareSnapshot {
  share_id: string;
  title: string;
  gene_symbol: string;
  variant_id: string;
  cell_state_id: string;
  created_by: string;
  view_count: number;
  created_at: string;
  snapshot: {
    prediction: VariantPredictionResponse;
    selectedCellStateId?: string;
    activeIntervention?: InterventionType;
  };
}

export interface ProteinDomainInfo {
  name: string;
  start: number;
  end: number;
  druggability: string;
}

export interface ProteinPocketInfo {
  pocket_id: string;
  residues: string;
  volume_a3: number;
  type: string;
  mean_plddt?: number;
  centroid?: [number, number, number] | { x: number; y: number; z: number } | null;
}

export interface TargetStructureMetadata {
  gene_symbol: string;
  uniprot_id: string;
  protein_name: string;
  sequence_length: number;
  mean_plddt: number;
  pocket_druggability_score: number;
  alphafold_version: number;
  pdb_url?: string | null;
  cif_url?: string | null;
  pae_image_url?: string | null;
  alphafold_page_url: string;
  domains: ProteinDomainInfo[];
  pockets: ProteinPocketInfo[];
  data_source: string;
}

export interface StructurePDBResponse {
  gene_symbol: string;
  uniprot_id: string;
  source: string;
  pdb_text: string;
}

export interface H5ADClusterInfo {
  name: string;
  cell_count: number;
}

export interface H5ADConditionResponse {
  h5ad_summary: {
    filename: string;
    n_obs: number;
    n_vars: number;
    cluster_column: string;
    clusters: H5ADClusterInfo[];
    selected_cluster: string;
    top_markers: Array<{ gene: string; expression: number }>;
    cluster_profiles?: Record<string, Record<string, number>>;
  };
  conditioning: ScRNAConditionResponse;
}

export interface CopilotHistoryMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface CopilotResponse {
  engine: 'gemini_live' | 'translational_rule_engine' | string;
  model_name: string;
  gene_symbol: string;
  answer_markdown: string;
  fallback_reason?: string | null;
  key_metrics: {
    causal_prob: number;
    log2_fc: number;
    priority_score: number;
    rescue_pct: number;
  };
  suggested_followups: string[];
}

export interface AdminUsageSummary {
  total_requests: number;
  provenance_breakdown: Record<string, number>;
  actor_breakdown: Record<string, number>;
  users_count: number;
  workspaces_count: number;
  shares_count: number;
  live_cache_entries: number;
  recent_logs: Array<{
    log_id: number;
    endpoint: string;
    actor_type: string;
    actor_id: string;
    data_provenance: string;
    status_code: number;
    latency_ms: number;
    created_at: string;
  }>;
}

export type CellGemmaMode = 'remote_gpu' | 'local_gpu' | 'calibrated_simulation';
export type CellGemmaPerturbationType = 'small_molecule' | 'crispr' | 'cytokine';
export type CellGemmaDecoderName = 'tahoe' | 'l1000' | 'k562' | 'norman' | 'stage1_only';
export type CellGemmaProvenance = 'live_gpu' | 'cached_gpu' | 'simulated';

export interface CellGemmaPreset {
  preset_id: string;
  title: string;
  description: string;
  cell_state_id: string;
  target_gene: string;
  target_direction: RegulatoryDirection;
  disease_context: string;
  perturbation_type: CellGemmaPerturbationType;
  perturbation_name: string;
  smiles?: string | null;
  dose_um?: number | null;
  decoder: CellGemmaDecoderName;
}

export interface CellGemmaStatusResponse {
  mode: CellGemmaMode;
  effective_mode: CellGemmaMode;
  model_name: string;
  remote_endpoint_configured: boolean;
  remote_endpoint_masked?: string | null;
  local_gpu_available: boolean;
  available_decoders: CellGemmaDecoderName[];
  status_message: string;
  presets: CellGemmaPreset[];
}

export interface CellGemmaPerturbRequest {
  cell_state_id: string;
  cell_source_label?: string | null;
  custom_expression?: Record<string, number> | null;
  target_gene?: string | null;
  target_direction?: RegulatoryDirection | null;
  disease_context?: string | null;
  perturbation_type: CellGemmaPerturbationType;
  perturbation_name: string;
  smiles?: string | null;
  dose_um?: number | null;
  decoder: CellGemmaDecoderName;
  top_k_genes?: number;
}

export interface ResidualGeneShift {
  gene: string;
  sign: '+' | '-';
  rank: number;
  residual_score: number;
  predicted_lfc: number;
  baseline_expr: number;
  perturbed_expr: number;
  is_target_gene: boolean;
  pathway_tag?: string | null;
}

export interface PathwayImpact {
  pathway: string;
  direction: 'activated' | 'suppressed';
  score: number;
  matched_genes: string[];
}

export interface CellGemmaPerturbResponse {
  mode: CellGemmaMode;
  data_provenance: CellGemmaProvenance;
  provenance_detail: string;
  model_name: string;
  decoder: CellGemmaDecoderName;
  cell_state_id: string;
  cell_source_label: string;
  cell_sentence_preview: string;
  cell_sentence_gene_count: number;
  perturbation_type: CellGemmaPerturbationType;
  perturbation_name: string;
  smiles?: string | null;
  dose_um?: number | null;
  target_gene?: string | null;
  target_direction?: RegulatoryDirection | null;
  target_gene_lfc?: number | null;
  disease_reversal_score: number;
  reversal_verdict: string;
  sensitizing_signals: string[];
  safety_flags: string[];
  residual_genes: ResidualGeneShift[];
  pathway_impacts: PathwayImpact[];
  latency_ms: number;
}

export interface CellGemmaScreenCandidate {
  perturbation_type: CellGemmaPerturbationType;
  perturbation_name: string;
  smiles?: string | null;
  dose_um?: number | null;
  decoder?: CellGemmaDecoderName | null;
}

export interface CellGemmaScreenRequest {
  cell_state_id: string;
  cell_source_label?: string | null;
  custom_expression?: Record<string, number> | null;
  target_gene?: string | null;
  target_direction?: RegulatoryDirection | null;
  disease_context?: string | null;
  decoder: CellGemmaDecoderName;
  candidates: CellGemmaScreenCandidate[];
}

export interface CellGemmaScreenItem {
  rank: number;
  perturbation_type: CellGemmaPerturbationType;
  perturbation_name: string;
  smiles?: string | null;
  decoder: CellGemmaDecoderName;
  target_gene_lfc?: number | null;
  disease_reversal_score: number;
  reversal_verdict: string;
  top_up_genes: string[];
  top_down_genes: string[];
  safety_flag_count: number;
  data_provenance: CellGemmaProvenance;
}

export interface CellGemmaScreenResponse {
  cell_state_id: string;
  cell_source_label: string;
  target_gene?: string | null;
  target_direction?: RegulatoryDirection | null;
  mode: CellGemmaMode;
  data_provenance: CellGemmaProvenance;
  results: CellGemmaScreenItem[];
  latency_ms: number;
}

export interface CellGemmaPrefill {
  cellStateId?: string;
  cellSourceLabel?: string;
  customExpression?: Record<string, number> | null;
  perturbationType?: CellGemmaPerturbationType;
  perturbationName?: string;
  smiles?: string | null;
  decoder?: CellGemmaDecoderName;
  autoRun?: boolean;
}
