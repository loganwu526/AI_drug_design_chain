import type {
  ChainRunDetail,
  ExecutionMode,
  HardwareProfile,
  LakehouseQueryResult,
  PresetCase,
  StageStep,
} from '../types/chain';

export const PRESET_CASES: PresetCase[] = [
  {
    id: 'kras-g12c',
    titleZh: 'KRAS G12C 共價小分子設計',
    subtitleEn: 'NSCLC · Covalent Switch-II Pocket (CYS12)',
    geneSymbol: 'KRAS',
    variantId: 'chr12:25245350:C>A (p.G12C)',
    diseaseContext: 'Non-Small Cell Lung Cancer (NSCLC)',
    covalentResidue: 'CYS12',
    seedSmiles: 'CC(C)N1CCC(CC1)NC(=O)C2=CN=C(N=C2N)C3=CC=CC(=C3Cl)O',
    badge: '共價彈頭 Covalent',
  },
  {
    id: 'jak1-autoimmune',
    titleZh: 'JAK1 自體免疫發炎逆轉',
    subtitleEn: 'IBD / Rheumatoid Arthritis · Inflammatory Macrophage',
    geneSymbol: 'JAK1',
    variantId: 'rs12720356 (JAK1 Enhancer eQTL)',
    diseaseContext: 'Inflammatory Bowel Disease (IBD)',
    covalentResidue: null,
    seedSmiles: 'CC1=CN=C(N=C1)NC2=CC=C(C=C2)N3CCN(CC3)CC(=O)N',
    badge: '選擇性激酶 Kinase',
  },
  {
    id: 'egfr-t790m',
    titleZh: 'EGFR T790M 耐藥突變克服',
    subtitleEn: 'Osimertinib-class · CYS797 Hinge Binder',
    geneSymbol: 'EGFR',
    variantId: 'chr7:55181378:C>T (p.T790M)',
    diseaseContext: 'T790M+ Resistant Lung Adenocarcinoma',
    covalentResidue: 'CYS797',
    seedSmiles: 'CN(C)CCN(C)C1=CC(=C(C=C1NC(=O)C=C)NC2=NC=CC(=N2)C3=CN(C4=CC=CC=C43)C)OC',
    badge: '三代標靶 TKI',
  },
];

export const BASE_STAGE_DEFINITIONS: Array<{
  id: string;
  order: number;
  labelZh: string;
  labelEn: string;
  isGate?: boolean;
}> = [
  { id: 'stage1_ag2_target', order: 1, labelZh: '1. 基因體因果與靶點', labelEn: 'AlphaGenome2 Target' },
  { id: 'gate_modality_confirm', order: 2, labelZh: '閘門 A：模態核准', labelEn: 'HITL Modality Gate', isGate: true },
  { id: 'stage2_cellgemma', order: 3, labelZh: '2. 單細胞轉錄組逆轉', labelEn: 'CellGemma vLLM' },
  { id: 'stage3_structure_pocket', order: 4, labelZh: '3. 受體清洗與共識口袋', labelEn: 'PDBFixer + P2Rank/LIGSITE' },
  { id: 'stage4_unidock_boltz2', order: 5, labelZh: '4. Uni-Dock / Boltz-2 重評分', labelEn: 'Uni-Dock + Boltz-2' },
  { id: 'stage5_healthy_counter', order: 6, labelZh: '5. 四大健康組織反篩選', labelEn: 'Healthy Counter-Screen' },
  { id: 'stage6_admet_txgemma_aizynth', order: 7, labelZh: '6. ADMET + TxGemma + 逆合成', labelEn: 'ADMET-AI + AiZynthFinder' },
  { id: 'gate_lead_nomination', order: 8, labelZh: '閘門 B：先導物提名', labelEn: 'HITL Lead Gate', isGate: true },
  { id: 'stage7_virtual_ddi', order: 9, labelZh: '7. 台灣健保虛擬 DDI', labelEn: 'Virtual Drug GraphRAG' },
  { id: 'stage8_pareto_lakehouse', order: 10, labelZh: '8. 帕累托前緣與分析湖', labelEn: '5D Pareto + DuckDB' },
];

export function buildSimulatedRun(params: {
  runId?: string;
  geneSymbol: string;
  variantId: string;
  diseaseContext: string;
  hardwareProfile: HardwareProfile;
  executionMode: ExecutionMode;
  autoApprove?: boolean;
  covalentResidue?: string | null;
}): ChainRunDetail {
  const gene = params.geneSymbol.trim().toUpperCase() || 'KRAS';
  const runId =
    params.runId || `run_${gene.toLowerCase()}_${Math.random().toString(36).slice(2, 8)}`;
  const isCompleted = Boolean(params.autoApprove);
  const pendingGate = isCompleted ? null : 'gate_modality_confirm';

  const stages: StageStep[] = BASE_STAGE_DEFINITIONS.map((def, idx) => {
    if (isCompleted) {
      return { ...def, status: 'completed', summary: '已完成寫入 Parquet 分析湖' };
    }
    if (idx === 0) {
      return { ...def, status: 'completed', summary: `${gene} 因果機率 0.91 · 建議小分子` };
    }
    if (idx === 1) {
      return { ...def, status: 'waiting_gate', summary: '等待研究員核准治療模態與共價殘基設定' };
    }
    return { ...def, status: 'pending' };
  });

  const isCovalent = gene === 'KRAS' || gene === 'EGFR' || Boolean(params.covalentResidue);
  const covRes = params.covalentResidue ?? (gene === 'KRAS' ? 'CYS12' : gene === 'EGFR' ? 'CYS797' : null);

  return {
    runId,
    projectName: `${gene} Gene-to-Lead 專案`,
    geneSymbol: gene,
    variantId: params.variantId || `${gene} GWAS Peak`,
    diseaseContext: params.diseaseContext || 'Precision Oncology / Autoimmune',
    modality: isCovalent ? 'small_molecule (covalent)' : 'small_molecule (reversible)',
    hardwareProfile: params.hardwareProfile,
    executionMode: params.executionMode,
    status: isCompleted ? 'COMPLETED' : 'WAITING_GATE',
    pendingGate,
    currentStage: isCompleted ? 'stage8_pareto_lakehouse' : 'gate_modality_confirm',
    createdAt: new Date().toISOString(),
    targetMetadata: {
      ensemblId: gene === 'KRAS' ? 'ENSG00000133703' : gene === 'JAK1' ? 'ENSG00000162434' : 'ENSG00000146648',
      uniprotId: gene === 'KRAS' ? 'P01116' : gene === 'JAK1' ? 'P23458' : 'P00533',
      pdbId: gene === 'KRAS' ? '6OIM' : gene === 'JAK1' ? '4IVD' : '5UG9',
      covalentResidue: covRes,
      causalProb: gene === 'KRAS' ? 0.94 : gene === 'JAK1' ? 0.89 : 0.91,
    },
    stages,
    healthyCounterScreen: [
      {
        tissueId: 'Heart',
        tissueZh: '心臟心肌細胞 (Cardiomyocyte)',
        cellStateId: 'Cardiomyocyte_Healthy',
        targetGeneLfc: -0.14,
        healthyShiftL2: 0.42,
        casp3Lfc: 0.18,
        ddit3Lfc: 0.21,
        safetyFlag: 'SAFE',
        note: '離子通道與凋亡路徑維持基線穩定',
      },
      {
        tissueId: 'Liver',
        tissueZh: '肝臟肝細胞 (Hepatocyte)',
        cellStateId: 'Hepatocyte_Healthy',
        targetGeneLfc: -0.31,
        healthyShiftL2: 0.88,
        casp3Lfc: 0.44,
        ddit3Lfc: 0.62,
        safetyFlag: 'CAUTION',
        note: 'CYP3A4 誘導輕微上升，需納入 DDI 與 DILI 監控',
      },
      {
        tissueId: 'Kidney',
        tissueZh: '腎臟近曲小管 (Renal Proximal Tubule)',
        cellStateId: 'Renal_Proximal_Tubule',
        targetGeneLfc: -0.09,
        healthyShiftL2: 0.35,
        casp3Lfc: 0.11,
        ddit3Lfc: 0.16,
        safetyFlag: 'SAFE',
        note: '未偵測到腎小管壓力或粒線體損傷訊號',
      },
      {
        tissueId: 'Brain',
        tissueZh: '中樞神經星狀膠質/神經元 (CNS)',
        cellStateId: 'CNS_Astrocyte_Neuron',
        targetGeneLfc: -0.05,
        healthyShiftL2: 0.24,
        casp3Lfc: 0.08,
        ddit3Lfc: 0.12,
        safetyFlag: 'SAFE',
        note: '低 BBB 穿透率且無神經興奮毒性偏移',
      },
    ],
    virtualDdiAlerts: [
      {
        alertId: 'ddi-v-001',
        molId: `${gene}-LEAD-02`,
        enzymeId: 'CYP3A4',
        virtualRole: 'perpetrator',
        modEffect: 'inhibitor',
        modStrength: 'strong',
        affectedDrugId: 'atorvastatin',
        affectedDrugNameZh: 'Atorvastatin (立普妥 / 降血脂藥)',
        affectedDrugAtc: 'C10AA05',
        severity: 'MAJOR',
        isProdrugConflict: false,
        mechanismZh: '候選分子強效抑制 CYP3A4 (p=0.86)，可能使 Atorvastatin 血中濃度顯著升高並增加橫紋肌溶解風險。',
        safeAlternativeIds: ['pravastatin', 'rosuvastatin'],
      },
      {
        alertId: 'ddi-v-002',
        molId: `${gene}-LEAD-04`,
        enzymeId: 'CYP2C19',
        virtualRole: 'perpetrator',
        modEffect: 'inhibitor',
        modStrength: 'moderate',
        affectedDrugId: 'clopidogrel',
        affectedDrugNameZh: 'Clopidogrel (保栓通 / 抗血小板前驅藥)',
        affectedDrugAtc: 'B01AC04',
        severity: 'CONTRAINDICATED',
        isProdrugConflict: true,
        mechanismZh: '中度抑制 CYP2C19 將阻斷 Clopidogrel 前驅藥活化，導致抗血小板療效失效與支架血栓風險。',
        safeAlternativeIds: ['prasugrel', 'ticagrelor'],
      },
      {
        alertId: 'ddi-v-003',
        molId: `${gene}-LEAD-01`,
        enzymeId: 'P-gp',
        virtualRole: 'victim',
        modEffect: 'substrate',
        modStrength: 'weak',
        affectedDrugId: 'amiodarone',
        affectedDrugNameZh: 'Amiodarone (臟得樂 / 抗心律不整藥)',
        affectedDrugAtc: 'C01BD01',
        severity: 'MODERATE',
        isProdrugConflict: false,
        mechanismZh: '併用 P-gp 強效抑制劑 Amiodarone 可能輕度提高候選藥物曲線下面積 (AUC)。',
        safeAlternativeIds: ['sotalol'],
      },
    ],
    paretoCandidates: [
      {
        molId: `${gene}-LEAD-01`,
        smiles: 'CC(C)N1CCC(CC1)NC(=O)C2=CN=C(N=C2N)C3=CC=CC(=C3Cl)O',
        paretoRank: 1,
        crowdingDistance: 1.84,
        mpoScore: 0.91,
        bindingAffinityKcal: -11.2,
        boltz2Iptm: 0.89,
        diseaseReversalScore: 0.92,
        admetSafetyScore: 0.88,
        saScore: 2.9,
        aizynthSteps: 3,
        aizynthSolved: true,
        ddiWeightedRiskScore: 1.0,
        ddiSafetyFreedom: 0.93,
        counterScreenPassed: true,
        isFinalNominated: true,
      },
      {
        molId: `${gene}-LEAD-02`,
        smiles: 'CC1=CN=C(N=C1)NC2=CC=C(C=C2)N3CCN(CC3)CC(=O)N',
        paretoRank: 1,
        crowdingDistance: 1.42,
        mpoScore: 0.84,
        bindingAffinityKcal: -10.7,
        boltz2Iptm: 0.85,
        diseaseReversalScore: 0.87,
        admetSafetyScore: 0.81,
        saScore: 3.3,
        aizynthSteps: 4,
        aizynthSolved: true,
        ddiWeightedRiskScore: 4.0,
        ddiSafetyFreedom: 0.72,
        counterScreenPassed: true,
        isFinalNominated: false,
      },
      {
        molId: `${gene}-LEAD-03`,
        smiles: 'COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1',
        paretoRank: 2,
        crowdingDistance: 0.95,
        mpoScore: 0.79,
        bindingAffinityKcal: -9.8,
        boltz2Iptm: 0.82,
        diseaseReversalScore: 0.81,
        admetSafetyScore: 0.86,
        saScore: 2.6,
        aizynthSteps: 2,
        aizynthSolved: true,
        ddiWeightedRiskScore: 1.5,
        ddiSafetyFreedom: 0.89,
        counterScreenPassed: true,
        isFinalNominated: false,
      },
      {
        molId: `${gene}-LEAD-04`,
        smiles: 'CN(C)CCN(C)C1=CC(=C(C=C1NC(=O)C=C)NC2=NC=CC(=N2)C3=CN(C4=CC=CC=C43)C)OC',
        paretoRank: 3,
        crowdingDistance: 0.61,
        mpoScore: 0.68,
        bindingAffinityKcal: -11.5,
        boltz2Iptm: 0.9,
        diseaseReversalScore: 0.85,
        admetSafetyScore: 0.69,
        saScore: 4.1,
        aizynthSteps: 5,
        aizynthSolved: true,
        ddiWeightedRiskScore: 10.0,
        ddiSafetyFreedom: 0.35,
        counterScreenPassed: false,
        isFinalNominated: false,
      },
      {
        molId: `${gene}-LEAD-05`,
        smiles: 'Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nc(-c2cccnc2)nc2nn(C)cc12',
        paretoRank: 2,
        crowdingDistance: 1.12,
        mpoScore: 0.81,
        bindingAffinityKcal: -10.1,
        boltz2Iptm: 0.83,
        diseaseReversalScore: 0.78,
        admetSafetyScore: 0.89,
        saScore: 3.5,
        aizynthSteps: 4,
        aizynthSolved: true,
        ddiWeightedRiskScore: 2.0,
        ddiSafetyFreedom: 0.86,
        counterScreenPassed: true,
        isFinalNominated: false,
      },
    ],
  };
}

export function advanceSimulatedGate(run: ChainRunDetail, gateName: string): ChainRunDetail {
  const nextStages = run.stages.map((s) => ({ ...s }));
  const gateIdx = nextStages.findIndex((s) => s.id === gateName);
  if (gateIdx === -1) return run;

  nextStages[gateIdx] = {
    ...nextStages[gateIdx],
    status: 'completed',
    summary: `已於 ${new Date().toLocaleTimeString('zh-TW')} 人工核准放行`,
  };

  if (gateName === 'gate_modality_confirm') {
    for (let i = gateIdx + 1; i < nextStages.length; i += 1) {
      if (nextStages[i].id === 'gate_lead_nomination') {
        nextStages[i] = {
          ...nextStages[i],
          status: 'waiting_gate',
          summary: 'ADMET 硬紅線與逆合成通過，等待提名核准進入臨床 DDI 掃描',
        };
        break;
      }
      nextStages[i] = {
        ...nextStages[i],
        status: 'completed',
        summary: '已完成階段推論與 Parquet 寫入',
      };
    }
    return {
      ...run,
      status: 'WAITING_GATE',
      pendingGate: 'gate_lead_nomination',
      currentStage: 'gate_lead_nomination',
      stages: nextStages,
    };
  }

  for (let i = gateIdx + 1; i < nextStages.length; i += 1) {
    nextStages[i] = {
      ...nextStages[i],
      status: 'completed',
      summary: '已完成 Virtual DDI 遍歷與 5D Pareto 分析湖寫入',
    };
  }

  return {
    ...run,
    status: 'COMPLETED',
    pendingGate: null,
    currentStage: 'stage8_pareto_lakehouse',
    stages: nextStages,
  };
}

function normalizeBackendRun(raw: Record<string, unknown>, fallback: ChainRunDetail): ChainRunDetail {
  const runId = String(raw.run_id ?? raw.runId ?? fallback.runId);
  const statusRaw = String(raw.status ?? fallback.status).toUpperCase();
  const status = (
    ['RUNNING', 'WAITING_GATE', 'COMPLETED', 'FAILED'].includes(statusRaw)
      ? statusRaw
      : fallback.status
  ) as ChainRunDetail['status'];

  const rawStages = Array.isArray(raw.stages) ? raw.stages : null;
  const completedSet = new Set<string>(
    Array.isArray(raw.completed_stages) ? raw.completed_stages.map(String) : []
  );
  const currentStage = String(raw.current_stage ?? raw.currentStage ?? fallback.currentStage);
  const pendingGate = (raw.pending_gate ?? raw.pendingGate ?? (status === 'WAITING_GATE' ? currentStage : null)) as
    | 'gate_modality_confirm'
    | 'gate_lead_nomination'
    | null;

  const stages: StageStep[] = BASE_STAGE_DEFINITIONS.map((def) => {
    const matched = rawStages?.find(
      (item) => typeof item === 'object' && item !== null && (item as Record<string, unknown>).id === def.id
    ) as Record<string, unknown> | undefined;
    if (matched && typeof matched.status === 'string') {
      return {
        ...def,
        status: matched.status as StageStep['status'],
        summary: typeof matched.summary === 'string' ? matched.summary : undefined,
      };
    }
    if (completedSet.has(def.id)) {
      return { ...def, status: 'completed', summary: '已完成' };
    }
    if (def.id === pendingGate && status === 'WAITING_GATE') {
      return { ...def, status: 'waiting_gate', summary: '等待人工審核核准' };
    }
    if (def.id === currentStage && status === 'RUNNING') {
      return { ...def, status: 'running' };
    }
    return fallback.stages.find((s) => s.id === def.id) ?? { ...def, status: 'pending' };
  });

  const paretoRaw = Array.isArray(raw.pareto_frontier)
    ? raw.pareto_frontier
    : Array.isArray(raw.paretoCandidates)
      ? raw.paretoCandidates
      : null;

  const paretoCandidates = paretoRaw
    ? paretoRaw.map((item, idx) => {
        const r = item as Record<string, unknown>;
        const risk = Number(r.ddi_weighted_risk_score ?? r.ddiWeightedRiskScore ?? 1.5);
        return {
          molId: String(r.mol_id ?? r.molId ?? `CAND-${idx + 1}`),
          smiles: String(r.canonical_smiles ?? r.smiles ?? 'CC(=O)Nc1ccc(O)cc1'),
          paretoRank: Number(r.pareto_rank ?? r.paretoRank ?? 1),
          crowdingDistance: Number(r.crowding_distance ?? r.crowdingDistance ?? 1.0),
          mpoScore: Number(r.mpo_score ?? r.mpoScore ?? 0.8),
          bindingAffinityKcal: Number(r.binding_energy_kcal ?? r.bindingAffinityKcal ?? -10.2),
          boltz2Iptm: Number(r.boltz2_iptm ?? r.boltz2Iptm ?? 0.85),
          diseaseReversalScore: Number(r.obj_cell_reversal ?? r.diseaseReversalScore ?? 0.84),
          admetSafetyScore: Number(r.obj_admet_safety ?? r.admetSafetyScore ?? 0.82),
          saScore: Number(r.sa_score ?? r.saScore ?? 3.1),
          aizynthSteps: Number(r.aizynth_steps ?? r.aizynthSteps ?? 3),
          aizynthSolved: Boolean(r.aizynth_solved ?? r.aizynthSolved ?? true),
          ddiWeightedRiskScore: risk,
          ddiSafetyFreedom: Number(r.obj_ddi_freedom ?? r.ddiSafetyFreedom ?? Math.max(0.1, 1 - risk / 15)),
          counterScreenPassed: Boolean(r.counter_screen_passed ?? r.counterScreenPassed ?? true),
          isFinalNominated: Boolean(r.is_final_nominated ?? r.isFinalNominated ?? idx === 0),
        };
      })
    : fallback.paretoCandidates;

  return {
    ...fallback,
    runId,
    geneSymbol: String(raw.gene_symbol ?? raw.geneSymbol ?? fallback.geneSymbol),
    variantId: String(raw.gwas_variant_id ?? raw.variantId ?? fallback.variantId),
    diseaseContext: String(raw.disease_context ?? raw.diseaseContext ?? fallback.diseaseContext),
    hardwareProfile: (raw.hardware_profile ?? fallback.hardwareProfile) as HardwareProfile,
    status,
    pendingGate,
    currentStage,
    stages,
    paretoCandidates,
  };
}

export async function startChainRun(params: {
  geneSymbol: string;
  variantId: string;
  diseaseContext: string;
  seedSmiles: string;
  hardwareProfile: HardwareProfile;
  executionMode: ExecutionMode;
  autoApprove: boolean;
  covalentResidue: string | null;
}): Promise<{ run: ChainRunDetail; fromBackend: boolean }> {
  const simulated = buildSimulatedRun(params);
  if (params.executionMode === 'simulation') {
    return { run: simulated, fromBackend: false };
  }

  try {
    const res = await fetch('/api/chain/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_name: `${params.geneSymbol} Chain Run`,
        gene_symbol: params.geneSymbol,
        gwas_variant_id: params.variantId,
        disease_context: params.diseaseContext,
        seed_smiles: params.seedSmiles,
        hardware_profile: params.hardwareProfile,
        execution_backend: 'http_workers',
        auto_approve: params.autoApprove,
        covalent_residue: params.covalentResidue,
      }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as Record<string, unknown>;
    return { run: normalizeBackendRun(data, simulated), fromBackend: true };
  } catch {
    return { run: simulated, fromBackend: false };
  }
}

export async function approveChainGate(
  run: ChainRunDetail,
  gateName: 'gate_modality_confirm' | 'gate_lead_nomination'
): Promise<{ run: ChainRunDetail; fromBackend: boolean }> {
  if (run.executionMode === 'simulation') {
    return { run: advanceSimulatedGate(run, gateName), fromBackend: false };
  }

  try {
    const res = await fetch(`/api/chain/runs/${encodeURIComponent(run.runId)}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gate_name: gateName, approved: true, reviewer: 'console-researcher' }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as Record<string, unknown>;
    return { run: normalizeBackendRun(data, advanceSimulatedGate(run, gateName)), fromBackend: true };
  } catch {
    return { run: advanceSimulatedGate(run, gateName), fromBackend: false };
  }
}

export async function queryLakehouseSql(
  sql: string,
  activeRun: ChainRunDetail
): Promise<LakehouseQueryResult> {
  const started = performance.now();
  try {
    const res = await fetch('/api/chain/lakehouse/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sql }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = (await res.json()) as {
      columns?: string[];
      rows?: Array<Record<string, unknown>>;
    };
    const rows = Array.isArray(data.rows) ? data.rows : [];
    const columns =
      Array.isArray(data.columns) && data.columns.length > 0
        ? data.columns
        : rows.length > 0
          ? Object.keys(rows[0])
          : [];
    return {
      columns,
      rows,
      rowCount: rows.length,
      elapsedMs: Math.round(performance.now() - started),
      source: 'duckdb-live',
    };
  } catch {
    const lower = sql.toLowerCase();
    let rows: Array<Record<string, unknown>> = [];
    if (lower.includes('v_clinical_ddi_alerts')) {
      rows = activeRun.virtualDdiAlerts.map((a) => ({
        mol_id: a.molId,
        enzyme_id: a.enzymeId,
        affected_drug_name_zh: a.affectedDrugNameZh,
        severity: a.severity,
        is_prodrug_conflict: a.isProdrugConflict,
        safe_alternatives: a.safeAlternativeIds.join(', '),
      }));
    } else if (lower.includes('v_cell_perturbations')) {
      rows = activeRun.healthyCounterScreen.map((h) => ({
        cell_state_id: h.cellStateId,
        tissue: h.tissueId,
        target_gene_lfc: h.targetGeneLfc,
        healthy_shift_l2: h.healthyShiftL2,
        casp3_lfc: h.casp3Lfc,
        safety_flag: h.safetyFlag,
      }));
    } else {
      rows = activeRun.paretoCandidates.map((c) => ({
        mol_id: c.molId,
        pareto_rank: c.paretoRank,
        mpo_score: c.mpoScore,
        binding_affinity_kcal: c.bindingAffinityKcal,
        disease_reversal_score: c.diseaseReversalScore,
        aizynth_steps: c.aizynthSteps,
        ddi_weighted_risk_score: c.ddiWeightedRiskScore,
        is_final_nominated: c.isFinalNominated,
      }));
    }
    return {
      columns: rows.length > 0 ? Object.keys(rows[0]) : [],
      rows,
      rowCount: rows.length,
      elapsedMs: Math.max(2, Math.round(performance.now() - started)),
      source: 'simulation-preview',
    };
  }
}
