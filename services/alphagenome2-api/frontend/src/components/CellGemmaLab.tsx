import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  FlaskConical,
  Loader2,
  Play,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
  Zap,
} from 'lucide-react';
import { apiClient, isAbortError } from '../services/apiClient';
import type {
  CellGemmaDecoderName,
  CellGemmaPerturbationType,
  CellGemmaPerturbResponse,
  CellGemmaPrefill,
  CellGemmaPreset,
  CellGemmaScreenCandidate,
  CellGemmaScreenResponse,
  CellGemmaStatusResponse,
  DruggabilityResponse,
  VariantPredictionResponse,
} from '../types/api';

interface CellGemmaLabProps {
  prediction: VariantPredictionResponse;
  druggability: DruggabilityResponse | null;
  selectedCellStateId: string;
  prefill: CellGemmaPrefill | null;
  latestResult: CellGemmaPerturbResponse | null;
  onResultChange: (res: CellGemmaPerturbResponse | null) => void;
  onOpenCopilotWithResult: (res: CellGemmaPerturbResponse) => void;
  onOpenSettings: () => void;
}

const DECODER_OPTIONS: Array<{ id: CellGemmaDecoderName; label: string }> = [
  { id: 'tahoe', label: 'tahoe (單細胞小分子)' },
  { id: 'l1000', label: 'l1000 (化合物庫)' },
  { id: 'k562', label: 'k562 (CRISPRi/a)' },
  { id: 'norman', label: 'norman (雙基因 CRISPR)' },
  { id: 'stage1_only', label: 'stage1_only (通用殘差排序)' },
];

const CURATED_COMPOUNDS: Array<{ name: string; smiles?: string }> = [
  {
    name: 'Trametinib',
    smiles: 'CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC=CC(=C4)NC(=O)C)C5CC5',
  },
  {
    name: 'NVP-BHG712',
    smiles: 'CC1=C(C=C(C=C1)C(=O)NC2=CC(=CC(=C2)C(F)(F)F)N3C=NC(=C3)C)NC4=NC=CC(=N4)C5=CN=CC=C5',
  },
  { name: 'Ruxolitinib' },
  { name: 'Upadacitinib' },
];

function getProvenanceBadge(prov: CellGemmaPerturbResponse['data_provenance']) {
  if (prov === 'live_gpu') {
    return {
      text: 'Live CellGemma GPU',
      cls: 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300',
    };
  }
  if (prov === 'cached_gpu') {
    return {
      text: 'Cached GPU Result',
      cls: 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300',
    };
  }
  return {
    text: 'Calibrated Simulation',
    cls: 'border-amber-500/45 bg-amber-500/15 text-amber-300',
  };
}

function getReversalStyle(score: number) {
  if (score >= 60) {
    return {
      ring: 'border-emerald-500/50 bg-emerald-500/10',
      text: 'text-emerald-300',
      bar: 'from-emerald-400 to-cyan-400',
    };
  }
  if (score >= 25) {
    return {
      ring: 'border-cyan-500/45 bg-cyan-500/10',
      text: 'text-cyan-300',
      bar: 'from-cyan-400 to-sky-400',
    };
  }
  if (score > -20) {
    return {
      ring: 'border-amber-500/45 bg-amber-500/10',
      text: 'text-amber-300',
      bar: 'from-amber-400 to-orange-400',
    };
  }
  return {
    ring: 'border-rose-500/50 bg-rose-500/10',
    text: 'text-rose-300',
    bar: 'from-rose-500 to-amber-500',
  };
}

export const CellGemmaLab: React.FC<CellGemmaLabProps> = ({
  prediction,
  druggability,
  selectedCellStateId,
  prefill,
  latestResult,
  onResultChange,
  onOpenCopilotWithResult,
  onOpenSettings,
}) => {
  const [status, setStatus] = useState<CellGemmaStatusResponse | null>(null);
  const [cellStateId, setCellStateId] = useState<string>(selectedCellStateId);
  const [customSourceLabel, setCustomSourceLabel] = useState<string | null>(null);
  const [customExpression, setCustomExpression] = useState<Record<string, number> | null>(null);

  const [pertType, setPertType] = useState<CellGemmaPerturbationType>('crispr');
  const [pertName, setPertName] = useState<string>(prediction.target_gene.symbol);
  const [smiles, setSmiles] = useState<string>('');
  const [doseUm, setDoseUm] = useState<string>('1.0');
  const [decoder, setDecoder] = useState<CellGemmaDecoderName>('k562');

  const [loading, setLoading] = useState(false);
  const [screenLoading, setScreenLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [screenResult, setScreenResult] = useState<CellGemmaScreenResponse | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const autoRunKeyRef = useRef<string>('');

  const availableCells = useMemo(() => prediction.cell_state_effects ?? [], [prediction]);

  useEffect(() => {
    let mounted = true;
    apiClient
      .getCellGemmaStatus()
      .then((res) => {
        if (mounted) setStatus(res);
      })
      .catch(() => undefined);
    return () => {
      mounted = false;
      abortRef.current?.abort();
    };
  }, []);

  // Sync default selected cell state & gene when prediction changes without active prefill
  useEffect(() => {
    if (!customExpression) {
      setCellStateId(selectedCellStateId || prediction.primary_cell_state.cell_state_id);
    }
  }, [selectedCellStateId, prediction.primary_cell_state.cell_state_id, customExpression]);

  const executePerturbation = useCallback(
    async (opts?: {
      cStateId?: string;
      cLabel?: string | null;
      cExpr?: Record<string, number> | null;
      pType?: CellGemmaPerturbationType;
      pName?: string;
      pSmiles?: string | null;
      pDose?: number;
      pDecoder?: CellGemmaDecoderName;
      tGene?: string;
      tDir?: VariantPredictionResponse['target_gene']['direction'];
      disease?: string;
    }) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const finalType = opts?.pType ?? pertType;
      const finalName = (opts?.pName ?? pertName).trim();
      if (!finalName) {
        setError('請輸入欲模擬的化合物名稱、CRISPR 基因或細胞激素。');
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const parsedDose = opts?.pDose ?? Number.parseFloat(doseUm);
        const res = await apiClient.runCellGemmaPerturb(
          {
            cell_state_id: opts?.cStateId ?? cellStateId,
            cell_source_label: opts?.cLabel !== undefined ? opts.cLabel : customSourceLabel,
            custom_expression: opts?.cExpr !== undefined ? opts.cExpr : customExpression,
            target_gene: opts?.tGene ?? prediction.target_gene.symbol,
            target_direction: opts?.tDir ?? prediction.target_gene.direction,
            disease_context: opts?.disease ?? prediction.disease,
            perturbation_type: finalType,
            perturbation_name: finalName,
            smiles:
              finalType === 'small_molecule'
                ? ((opts?.pSmiles !== undefined ? opts.pSmiles : smiles) ?? '').trim() || null
                : null,
            dose_um: Number.isFinite(parsedDose) ? parsedDose : 1.0,
            decoder: opts?.pDecoder ?? decoder,
            top_k_genes: 20,
          },
          controller.signal
        );
        if (!controller.signal.aborted) {
          onResultChange(res);
        }
      } catch (err) {
        if (!isAbortError(err) && !controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'CellGemma 干預模擬失敗');
        }
      } finally {
        if (abortRef.current === controller) setLoading(false);
      }
    },
    [
      cellStateId,
      customExpression,
      customSourceLabel,
      decoder,
      doseUm,
      onResultChange,
      pertName,
      pertType,
      prediction.disease,
      prediction.target_gene.direction,
      prediction.target_gene.symbol,
      smiles,
    ]
  );

  // Apply external prefill from SingleCellAtlas (.h5ad) or DruggabilityDashboard
  useEffect(() => {
    if (!prefill) return;
    const key = JSON.stringify({
      c: prefill.cellStateId,
      l: prefill.cellSourceLabel,
      t: prefill.perturbationType,
      n: prefill.perturbationName,
      g: prefill.customExpression ? Object.keys(prefill.customExpression).length : 0,
    });
    if (key === autoRunKeyRef.current) return;
    autoRunKeyRef.current = key;

    const nextCell = prefill.cellStateId || selectedCellStateId || prediction.primary_cell_state.cell_state_id;
    const nextLabel = prefill.cellSourceLabel ?? null;
    const nextExpr = prefill.customExpression ?? null;
    const nextType = prefill.perturbationType ?? 'crispr';
    const nextName = prefill.perturbationName ?? prediction.target_gene.symbol;
    const nextSmiles = prefill.smiles ?? '';
    const nextDec: CellGemmaDecoderName =
      prefill.decoder ?? (nextType === 'crispr' ? 'k562' : 'tahoe');

    setCellStateId(nextCell);
    setCustomSourceLabel(nextLabel);
    setCustomExpression(nextExpr);
    setPertType(nextType);
    setPertName(nextName);
    setSmiles(nextSmiles);
    setDecoder(nextDec);

    if (prefill.autoRun) {
      void executePerturbation({
        cStateId: nextCell,
        cLabel: nextLabel,
        cExpr: nextExpr,
        pType: nextType,
        pName: nextName,
        pSmiles: nextSmiles,
        pDecoder: nextDec,
      });
    }
  }, [prefill, selectedCellStateId, prediction.primary_cell_state.cell_state_id, prediction.target_gene.symbol, executePerturbation]);

  // Run an initial simulation on mount if no result yet for this gene
  useEffect(() => {
    if (!latestResult && !prefill && !loading) {
      void executePerturbation({
        cStateId: selectedCellStateId || prediction.primary_cell_state.cell_state_id,
        pType: 'crispr',
        pName: prediction.target_gene.symbol,
        pDecoder: 'k562',
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prediction.target_gene.symbol]);

  const handleApplyPreset = (preset: CellGemmaPreset) => {
    setCellStateId(preset.cell_state_id);
    setCustomExpression(null);
    setCustomSourceLabel(null);
    setPertType(preset.perturbation_type);
    setPertName(preset.perturbation_name);
    setSmiles(preset.smiles ?? '');
    setDoseUm(String(preset.dose_um ?? 1.0));
    setDecoder(preset.decoder);
    void executePerturbation({
      cStateId: preset.cell_state_id,
      cLabel: null,
      cExpr: null,
      pType: preset.perturbation_type,
      pName: preset.perturbation_name,
      pSmiles: preset.smiles ?? '',
      pDose: preset.dose_um ?? 1.0,
      pDecoder: preset.decoder,
      tGene: preset.target_gene,
      tDir: preset.target_direction,
      disease: preset.disease_context,
    });
  };

  const handleRunVirtualScreen = async () => {
    setScreenLoading(true);
    setError(null);
    try {
      const candidates: CellGemmaScreenCandidate[] = [
        {
          perturbation_type: 'crispr',
          perturbation_name: prediction.target_gene.symbol,
          dose_um: 1.0,
          decoder: 'k562',
        },
      ];
      const seen = new Set<string>([`crispr:${prediction.target_gene.symbol.toUpperCase()}`]);

      for (const comp of druggability?.known_compounds ?? []) {
        const key = `small_molecule:${comp.name.toUpperCase()}`;
        if (!seen.has(key) && candidates.length < 6) {
          seen.add(key);
          candidates.push({
            perturbation_type: 'small_molecule',
            perturbation_name: comp.name,
            dose_um: 1.0,
            decoder: 'tahoe',
          });
        }
      }

      for (const curated of CURATED_COMPOUNDS) {
        const key = `small_molecule:${curated.name.toUpperCase()}`;
        if (!seen.has(key) && candidates.length < 6) {
          seen.add(key);
          candidates.push({
            perturbation_type: 'small_molecule',
            perturbation_name: curated.name,
            smiles: curated.smiles ?? null,
            dose_um: 1.0,
            decoder: 'tahoe',
          });
        }
      }

      const res = await apiClient.runCellGemmaScreen({
        cell_state_id: cellStateId,
        cell_source_label: customSourceLabel,
        custom_expression: customExpression,
        target_gene: prediction.target_gene.symbol,
        target_direction: prediction.target_gene.direction,
        disease_context: prediction.disease,
        decoder: 'tahoe',
        candidates,
      });
      setScreenResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : '虛擬藥物篩選失敗');
    } finally {
      setScreenLoading(false);
    }
  };

  const maxAbsLfc = useMemo(() => {
    if (!latestResult?.residual_genes.length) return 2.5;
    return Math.max(
      1.0,
      ...latestResult.residual_genes.map((g) => Math.abs(g.predicted_lfc))
    );
  }, [latestResult]);

  const upGenes = useMemo(
    () => (latestResult?.residual_genes ?? []).filter((g) => g.sign === '+').slice(0, 8),
    [latestResult]
  );
  const downGenes = useMemo(
    () => (latestResult?.residual_genes ?? []).filter((g) => g.sign === '-').slice(0, 8),
    [latestResult]
  );

  const provBadge = latestResult ? getProvenanceBadge(latestResult.data_provenance) : null;
  const revStyle = latestResult ? getReversalStyle(latestResult.disease_reversal_score) : null;

  return (
    <div className="space-y-4">
      {/* Top Engine Status & Preset Bar */}
      <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-fuchsia-500/40 bg-fuchsia-500/15 text-fuchsia-300">
              <FlaskConical className="h-5 w-5" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-bold text-slate-100">
                  CellGemma (`google/cellgemma-e4b`) 細胞干預與藥物逆轉實驗室
                </h2>
                {status && (
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                      status.effective_mode === 'calibrated_simulation'
                        ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                        : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    }`}
                  >
                    {status.effective_mode === 'remote_gpu'
                      ? `Remote GPU (${status.remote_endpoint_masked ?? 'Connected'})`
                      : status.effective_mode === 'local_gpu'
                        ? 'Local CUDA GPU'
                        : 'Calibrated Simulation'}
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                {status?.status_message ??
                  '結合 AlphaGenome 2 致病靶點與 CellGemma 兩階段殘差預測（Cell Sentence → ±GENE → ExpressionDecoder）'}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onOpenSettings}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
          >
            <Settings className="h-3.5 w-3.5 text-cyan-400" />
            <span>設定遠端 GPU 端點</span>
          </button>
        </div>

        {/* Curated Quick Presets */}
        {status?.presets && status.presets.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
            <span className="text-[11px] font-semibold text-slate-400">快速經典情境：</span>
            {status.presets.map((preset) => (
              <button
                key={preset.preset_id}
                type="button"
                onClick={() => handleApplyPreset(preset)}
                title={preset.description}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/90 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-200 transition hover:border-fuchsia-500/50 hover:bg-fuchsia-500/10 hover:text-fuchsia-200"
              >
                <Zap className="h-3 w-3 text-fuchsia-400" />
                <span>{preset.title}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Main Split: Left Config & Right Residual Visualization */}
      <div className="grid gap-4 lg:grid-cols-12">
        {/* Left Control Panel */}
        <div className="space-y-4 rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl lg:col-span-5">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">1. 細胞基線狀態 (Cell Sentence Source)</h3>
            {customExpression ? (
              <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                <div className="min-w-0">
                  <div className="truncate font-semibold">
                    已載入外部單細胞表達譜：{customSourceLabel ?? 'Custom .h5ad'}
                  </div>
                  <div className="font-genomic text-[11px] text-emerald-300/80">
                    涵蓋 {Object.keys(customExpression).length} 個基因 → 自動取 Top-1000 Cell Sentence
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setCustomExpression(null);
                    setCustomSourceLabel(null);
                  }}
                  title="改回內建參考細胞狀態"
                  className="rounded p-1 text-emerald-300 hover:bg-emerald-500/20"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            ) : (
              <select
                value={cellStateId}
                onChange={(e) => setCellStateId(e.target.value)}
                className="mt-2 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-fuchsia-500 focus:outline-none"
              >
                {availableCells.map((c) => (
                  <option key={c.cell_state_id} value={c.cell_state_id}>
                    {c.label} ({c.tissue})
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Perturbation Type Tabs */}
          <div>
            <h3 className="text-sm font-semibold text-slate-100">2. 干預條件與解碼器 (Perturbation &amp; Decoder)</h3>
            <div className="mt-2 grid grid-cols-3 gap-1.5 rounded-lg border border-slate-800 bg-slate-950 p-1 text-xs">
              {(
                [
                  { id: 'small_molecule', label: '小分子藥物' },
                  { id: 'crispr', label: 'CRISPR 基因編輯' },
                  { id: 'cytokine', label: '細胞激素' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setPertType(item.id);
                    if (item.id === 'crispr' && decoder === 'tahoe') setDecoder('k562');
                    if (item.id !== 'crispr' && decoder === 'k562') setDecoder('tahoe');
                  }}
                  className={`rounded-md px-2 py-1.5 font-medium transition ${
                    pertType === item.id
                      ? 'bg-fuchsia-500/25 text-fuchsia-200 ring-1 ring-fuchsia-500/50'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="mt-3 space-y-2.5 text-xs">
              <div>
                <label className="mb-1 block text-[11px] text-slate-300">
                  {pertType === 'crispr'
                    ? 'CRISPR 目標基因 (HGNC Symbol)'
                    : pertType === 'small_molecule'
                      ? '化合物名稱 (如 Trametinib, NVP-BHG712)'
                      : '細胞激素 / 生物製劑刺激'}
                </label>
                <input
                  type="text"
                  value={pertName}
                  onChange={(e) => setPertName(e.target.value)}
                  placeholder={pertType === 'crispr' ? 'ETS2' : 'Trametinib'}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-genomic text-xs text-slate-100 focus:border-fuchsia-500 focus:outline-none"
                />
              </div>

              {pertType === 'small_molecule' && (
                <div>
                  <label className="mb-1 block text-[11px] text-slate-300">
                    SMILES 分子結構式 (選填 · 供新型未見化合物推論)
                  </label>
                  <input
                    type="text"
                    value={smiles}
                    onChange={(e) => setSmiles(e.target.value)}
                    placeholder="CC1=C2C(=C(N(C1=O)C)..."
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-genomic text-[11px] text-slate-200 focus:border-fuchsia-500 focus:outline-none"
                  />
                </div>
              )}

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="mb-1 block text-[11px] text-slate-300">劑量 / 濃度 (µM)</label>
                  <input
                    type="number"
                    min="0"
                    step="0.1"
                    value={doseUm}
                    onChange={(e) => setDoseUm(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-genomic text-xs text-slate-100"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-300">
                    Stage-2 ExpressionDecoder
                  </label>
                  <select
                    value={decoder}
                    onChange={(e) => setDecoder(e.target.value as CellGemmaDecoderName)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                  >
                    {DECODER_OPTIONS.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-[11px] text-slate-400">
            <div>
              對齊 AlphaGenome 2 靶點：
              <strong className="ml-1 font-genomic text-cyan-300">{prediction.target_gene.symbol}</strong>
              <span className="ml-1.5 text-slate-300">
                ({prediction.target_gene.direction}, log₂FC{' '}
                {prediction.target_gene.log2_fc >= 0 ? '+' : ''}
                {prediction.target_gene.log2_fc.toFixed(2)})
              </span>
            </div>
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => void executePerturbation()}
              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-fuchsia-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-fuchsia-400 disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              <span>執行 CellGemma 干預模擬</span>
            </button>
            <button
              type="button"
              disabled={screenLoading}
              onClick={() => void handleRunVirtualScreen()}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-60"
            >
              {screenLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              <span>批次虛擬篩選</span>
            </button>
          </div>
        </div>

        {/* Right Result Visualization */}
        <div className="space-y-4 lg:col-span-7">
          {loading && !latestResult ? (
            <div className="flex h-80 items-center justify-center rounded-xl border border-slate-800 bg-[#0F172A]">
              <div className="flex items-center gap-2 text-sm text-fuchsia-300">
                <Loader2 className="h-5 w-5 animate-spin" />
                <span>正在編碼 Cell Sentence 並計算 CellGemma 殘差變化...</span>
              </div>
            </div>
          ) : latestResult && revStyle && provBadge ? (
            <>
              {/* Summary Score & Cell Sentence Card */}
              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${provBadge.cls}`}>
                        {provBadge.text}
                      </span>
                      <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-genomic text-[10px] text-slate-300">
                        decoder: {latestResult.decoder}
                      </span>
                      <span className="font-genomic text-[10px] text-slate-500">
                        {latestResult.latency_ms.toFixed(1)} ms
                      </span>
                    </div>
                    <h3 className="mt-2 text-base font-bold text-slate-100">
                      {latestResult.perturbation_name}{' '}
                      <span className="text-xs font-normal text-slate-400">
                        ({latestResult.perturbation_type}) · {latestResult.cell_source_label}
                      </span>
                    </h3>
                    <p className="mt-0.5 text-xs text-slate-400">{latestResult.provenance_detail}</p>
                  </div>

                  <div className={`rounded-xl border px-4 py-2.5 text-right ${revStyle.ring}`}>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                      疾病特徵逆轉分數 (Reversal)
                    </div>
                    <div className={`font-genomic text-2xl font-bold ${revStyle.text}`}>
                      {latestResult.disease_reversal_score >= 0 ? '+' : ''}
                      {latestResult.disease_reversal_score.toFixed(1)}
                      <span className="text-xs font-normal text-slate-400"> / 100</span>
                    </div>
                    <div className={`text-[11px] font-semibold ${revStyle.text}`}>
                      {latestResult.reversal_verdict}
                    </div>
                  </div>
                </div>

                {/* Cell Sentence Preview & Target LFC */}
                <div className="mt-3 grid gap-2 sm:grid-cols-3">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 sm:col-span-2">
                    <div className="text-[10px] font-semibold text-slate-400">
                      STAGE-0 CELL SENTENCE PREVIEW ({latestResult.cell_sentence_gene_count} GENES RANKED)
                    </div>
                    <div className="mt-1 truncate font-genomic text-[11px] text-cyan-300" title={latestResult.cell_sentence_preview}>
                      {latestResult.cell_sentence_preview}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                    <div className="text-[10px] font-semibold text-slate-400">
                      靶點 {latestResult.target_gene ?? 'Target'} 預測 LFC
                    </div>
                    <div
                      className={`mt-1 font-genomic text-base font-bold ${
                        (latestResult.target_gene_lfc ?? 0) < 0 ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {latestResult.target_gene_lfc !== null && latestResult.target_gene_lfc !== undefined
                        ? `${latestResult.target_gene_lfc >= 0 ? '+' : ''}${latestResult.target_gene_lfc.toFixed(2)} log₂FC`
                        : '未列於前 K 殘差'}
                    </div>
                  </div>
                </div>

                <div className="mt-3 flex justify-end">
                  <button
                    type="button"
                    onClick={() => onOpenCopilotWithResult(latestResult)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/45 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25"
                  >
                    <Bot className="h-3.5 w-3.5 text-amber-400" />
                    <span>送交 AI Co-pilot 解讀干預機制</span>
                  </button>
                </div>
              </div>

              {/* Diverging Residual DEG Bar Chart */}
              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
                <div className="mb-3 flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">
                    Stage-1/2 殘差差異表現基因 (±GENE Residual Shifts)
                  </h3>
                  <span className="font-genomic text-[11px] text-slate-400">
                    Top {upGenes.length} 上調 / Top {downGenes.length} 下調
                  </span>
                </div>

                <div className="grid gap-4 sm:grid-cols-2">
                  {/* Downregulated (-GENE) */}
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold text-cyan-300">-GENE 顯著下調 (Suppressed)</div>
                    {downGenes.length === 0 ? (
                      <div className="text-xs text-slate-500">無顯著下調基因</div>
                    ) : (
                      downGenes.map((g) => {
                        const pct = Math.min(100, (Math.abs(g.predicted_lfc) / maxAbsLfc) * 100);
                        return (
                          <div
                            key={`down-${g.gene}`}
                            className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                              g.is_target_gene
                                ? 'border-emerald-400/60 bg-emerald-500/10'
                                : 'border-slate-800/80 bg-slate-900/60'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-genomic font-bold text-slate-100">
                                -{g.gene}
                                {g.is_target_gene && (
                                  <span className="ml-1.5 rounded bg-emerald-500/20 px-1 text-[9px] text-emerald-300">
                                    TARGET
                                  </span>
                                )}
                              </span>
                              <span className="font-genomic text-cyan-300">
                                {g.predicted_lfc.toFixed(2)}
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                                style={{ width: `${Math.max(8, pct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>

                  {/* Upregulated (+GENE) */}
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold text-rose-300">+GENE 顯著上調 (Activated)</div>
                    {upGenes.length === 0 ? (
                      <div className="text-xs text-slate-500">無顯著上調基因</div>
                    ) : (
                      upGenes.map((g) => {
                        const pct = Math.min(100, (Math.abs(g.predicted_lfc) / maxAbsLfc) * 100);
                        return (
                          <div
                            key={`up-${g.gene}`}
                            className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                              g.is_target_gene
                                ? 'border-amber-400/60 bg-amber-500/10'
                                : 'border-slate-800/80 bg-slate-900/60'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-genomic font-bold text-slate-100">
                                +{g.gene}
                                {g.is_target_gene && (
                                  <span className="ml-1.5 rounded bg-amber-500/20 px-1 text-[9px] text-amber-300">
                                    TARGET
                                  </span>
                                )}
                              </span>
                              <span className="font-genomic text-rose-300">
                                +{g.predicted_lfc.toFixed(2)}
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-500"
                                style={{ width: `${Math.max(8, pct)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>
              </div>

              {/* Pathways + Sensitizing & Safety Signals */}
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-emerald-300">
                    <ShieldCheck className="h-4 w-4" />
                    <span>增敏與通路逆轉訊號</span>
                  </div>
                  <ul className="space-y-1.5 text-xs text-slate-300">
                    {latestResult.sensitizing_signals.length > 0 ? (
                      latestResult.sensitizing_signals.map((sig, i) => (
                        <li key={i} className="flex items-start gap-1.5">
                          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                          <span>{sig}</span>
                        </li>
                      ))
                    ) : (
                      <li className="text-slate-500">尚無顯著增敏提示</li>
                    )}
                  </ul>

                  {latestResult.pathway_impacts.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-800 pt-2.5">
                      {latestResult.pathway_impacts.map((pw) => (
                        <span
                          key={pw.pathway}
                          className={`rounded-md border px-2 py-0.5 text-[10px] font-medium ${
                            pw.direction === 'suppressed'
                              ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                              : 'border-rose-500/40 bg-rose-500/10 text-rose-200'
                          }`}
                        >
                          {pw.pathway} ({pw.direction === 'suppressed' ? '↓' : '↑'} {pw.score.toFixed(1)})
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                    <ShieldAlert className="h-4 w-4" />
                    <span>細胞壓力與脫靶風險提示</span>
                  </div>
                  {latestResult.safety_flags.length > 0 ? (
                    <ul className="space-y-1.5 text-xs text-amber-200">
                      {latestResult.safety_flags.map((flag, i) => (
                        <li key={i} className="flex items-start gap-1.5">
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                          <span>{flag}</span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 text-xs text-emerald-300">
                      未偵測到凋亡 (CASP3) 或內質網壓力 (DDIT3/HSPA1A) 異常升高。
                    </div>
                  )}
                </div>
              </div>
            </>
          ) : null}
        </div>
      </div>

      {/* Batch Virtual Screening Leaderboard */}
      {screenResult && (
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                CellGemma 候選藥物 / CRISPR 批量虛擬篩選排行榜 ({screenResult.cell_source_label})
              </h3>
              <p className="text-xs text-slate-400">
                點擊任一候選列即可載入該藥物之完整 ±GENE 殘差分析（耗時 {screenResult.latency_ms.toFixed(1)} ms）
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <th className="py-2 pr-3">排名</th>
                  <th className="py-2 pr-3">干預名稱 / 類型</th>
                  <th className="py-2 pr-3">靶點 LFC</th>
                  <th className="py-2 pr-3">疾病逆轉分數</th>
                  <th className="py-2 pr-3">主要上調 (+DEG)</th>
                  <th className="py-2">主要下調 (-DEG)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {screenResult.results.map((item) => (
                  <tr
                    key={`${item.perturbation_type}-${item.perturbation_name}`}
                    onClick={() => {
                      setPertType(item.perturbation_type);
                      setPertName(item.perturbation_name);
                      setSmiles(item.smiles ?? '');
                      setDecoder(item.decoder);
                      void executePerturbation({
                        pType: item.perturbation_type,
                        pName: item.perturbation_name,
                        pSmiles: item.smiles ?? '',
                        pDecoder: item.decoder,
                      });
                    }}
                    className="cursor-pointer transition hover:bg-slate-800/60"
                  >
                    <td className="py-2.5 pr-3 font-genomic font-bold text-cyan-300">#{item.rank}</td>
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold text-slate-100">{item.perturbation_name}</div>
                      <div className="text-[10px] text-slate-400">
                        {item.perturbation_type} · {item.decoder}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-genomic font-semibold text-slate-200">
                      {item.target_gene_lfc !== null && item.target_gene_lfc !== undefined
                        ? `${item.target_gene_lfc >= 0 ? '+' : ''}${item.target_gene_lfc.toFixed(2)}`
                        : '—'}
                    </td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`rounded-full px-2 py-0.5 font-genomic font-bold ${
                          item.disease_reversal_score >= 60
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : item.disease_reversal_score >= 25
                              ? 'bg-cyan-500/20 text-cyan-300'
                              : 'bg-amber-500/20 text-amber-300'
                        }`}
                      >
                        {item.disease_reversal_score >= 0 ? '+' : ''}
                        {item.disease_reversal_score.toFixed(1)}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 font-genomic text-[11px] text-rose-300">
                      {item.top_up_genes.map((g) => `+${g}`).join(' ')}
                    </td>
                    <td className="py-2.5 font-genomic text-[11px] text-cyan-300">
                      {item.top_down_genes.map((g) => `-${g}`).join(' ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
