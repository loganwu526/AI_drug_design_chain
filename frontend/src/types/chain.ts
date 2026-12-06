export type HardwareProfile = 'spark' | 'rtx16g';
export type ExecutionMode = 'simulation' | 'microservices';
export type NavModule = 'chain' | 'ag2' | 'docking' | 'ddi';
export type ChainSubView = 'dashboard' | 'run_detail' | 'pareto';

export interface StageStep {
  id: string;
  order: number;
  labelZh: string;
  labelEn: string;
  isGate?: boolean;
  status: 'pending' | 'running' | 'waiting_gate' | 'completed' | 'failed';
  summary?: string;
}

export interface HealthyTissueRow {
  tissueId: string;
  tissueZh: string;
  cellStateId: string;
  targetGeneLfc: number;
  healthyShiftL2: number;
  casp3Lfc: number;
  ddit3Lfc: number;
  safetyFlag: 'SAFE' | 'CAUTION' | 'TOXIC_ALERT';
  note: string;
}

export interface VirtualDDIAlertItem {
  alertId: string;
  molId: string;
  enzymeId: string;
  virtualRole: 'perpetrator' | 'victim';
  modEffect: string;
  modStrength: 'strong' | 'moderate' | 'weak';
  affectedDrugId: string;
  affectedDrugNameZh: string;
  affectedDrugAtc: string;
  severity: 'CONTRAINDICATED' | 'MAJOR' | 'MODERATE' | 'MINOR';
  isProdrugConflict: boolean;
  mechanismZh: string;
  safeAlternativeIds: string[];
}

export interface ParetoCandidate {
  molId: string;
  smiles: string;
  paretoRank: number;
  crowdingDistance: number;
  mpoScore: number;
  bindingAffinityKcal: number; // e.g. -10.8 (more negative = stronger)
  boltz2Iptm: number;
  diseaseReversalScore: number; // 0..1
  admetSafetyScore: number; // 0..1
  saScore: number;
  aizynthSteps: number;
  aizynthSolved: boolean;
  ddiWeightedRiskScore: number;
  ddiSafetyFreedom: number; // 0..1
  counterScreenPassed: boolean;
  isFinalNominated: boolean;
}

export interface ChainRunDetail {
  runId: string;
  projectName: string;
  geneSymbol: string;
  variantId: string;
  diseaseContext: string;
  modality: string;
  hardwareProfile: HardwareProfile;
  executionMode: ExecutionMode;
  status: 'RUNNING' | 'WAITING_GATE' | 'COMPLETED' | 'FAILED';
  pendingGate?: 'gate_modality_confirm' | 'gate_lead_nomination' | null;
  currentStage: string;
  createdAt: string;
  stages: StageStep[];
  healthyCounterScreen: HealthyTissueRow[];
  virtualDdiAlerts: VirtualDDIAlertItem[];
  paretoCandidates: ParetoCandidate[];
  targetMetadata: {
    ensemblId: string;
    uniprotId: string;
    pdbId: string;
    covalentResidue: string | null;
    causalProb: number;
  };
}

export interface PresetCase {
  id: string;
  titleZh: string;
  subtitleEn: string;
  geneSymbol: string;
  variantId: string;
  diseaseContext: string;
  covalentResidue: string | null;
  seedSmiles: string;
  badge: string;
}

export interface LakehouseQueryResult {
  columns: string[];
  rows: Array<Record<string, unknown>>;
  rowCount: number;
  elapsedMs: number;
  source: 'duckdb-live' | 'simulation-preview';
}
