import React, { useMemo, useRef, useState } from 'react';
import {
  Sparkles,
  Upload,
  Sliders,
  Compass,
  Microscope,
  CheckCircle2,
  Loader2,
  ArrowRight,
  FileSpreadsheet,
  Database,
  Download,
  XCircle,
  FlaskConical,
} from 'lucide-react';
import { apiClient, isAbortError } from '../services/apiClient';
import { exportSvgElement } from '../utils/exportSvg';
import type {
  CellGemmaPrefill,
  CellStateEffect,
  H5ADConditionResponse,
  ScRNAConditionResponse,
  VariantPredictionResponse,
} from '../types/api';

interface SingleCellAtlasProps {
  prediction: VariantPredictionResponse;
  selectedCellStateId: string;
  onSelectCellState: (cellStateId: string) => void;
  onJumpToISM: (cellStateId: string) => void;
  onSendToCellGemma?: (prefill: CellGemmaPrefill) => void;
}

const MAX_H5AD_BYTES = 25 * 1024 * 1024;

const DEFAULT_MARKERS: Record<string, number> = {
  SPP1: 7.4,
  IL1B: 8.1,
  TNF: 6.2,
  SPI1: 6.8,
  TREM2: 2.1,
  APOE: 3.4,
  PDCD1: 1.2,
  TOX: 1.5,
  INS: 0.4,
};

const SAMPLE_SCRNA_CSV = `gene,expression
SPP1,8.65
IL1B,9.10
TNF,7.40
SPI1,7.80
ETS2,6.95
NFKB1,7.20
TREM2,2.40
PDCD1,0.95
INS,0.20`;

function getLog2FcColor(log2fc: number): string {
  if (log2fc >= 2.0) return '#F43F5E';
  if (log2fc >= 0.8) return '#FB923C';
  if (log2fc > 0.2) return '#FBBF24';
  if (log2fc <= -1.2) return '#06B6D4';
  if (log2fc < -0.2) return '#38BDF8';
  return '#64748B';
}

export const SingleCellAtlas: React.FC<SingleCellAtlasProps> = ({
  prediction,
  selectedCellStateId,
  onSelectCellState,
  onJumpToISM,
  onSendToCellGemma,
}) => {
  const effects = prediction.cell_state_effects ?? [];
  const [hoveredCell, setHoveredCell] = useState<CellStateEffect | null>(null);
  const [tissueFilter, setTissueFilter] = useState<string>('ALL');

  // Custom Few-Shot Conditioning State
  const [inputMode, setInputMode] = useState<'sliders' | 'csv' | 'h5ad'>('sliders');
  const [profileName, setProfileName] = useState('Patient_Inflamed_Colon_Mac_v1');
  const [tissue, setTissue] = useState('Colon');
  const [markers, setMarkers] = useState<Record<string, number>>(DEFAULT_MARKERS);
  const [csvText, setCsvText] = useState(SAMPLE_SCRNA_CSV);
  const [h5adFile, setH5adFile] = useState<File | null>(null);
  const [h5adCluster, setH5adCluster] = useState<string>('');
  const [h5adSummary, setH5adSummary] = useState<H5ADConditionResponse['h5ad_summary'] | null>(null);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [condLoading, setCondLoading] = useState(false);
  const [condError, setCondError] = useState<string | null>(null);
  const [condResult, setCondResult] = useState<ScRNAConditionResponse | null>(null);
  const umapSvgRef = useRef<SVGSVGElement | null>(null);
  const h5adAbortRef = useRef<AbortController | null>(null);

  const availableTissues = useMemo(() => {
    const set = new Set<string>();
    for (const e of effects) {
      if (e.tissue) set.add(e.tissue);
    }
    return ['ALL', ...Array.from(set)];
  }, [effects]);

  const filteredEffects = useMemo(
    () =>
      tissueFilter === 'ALL' ? effects : effects.filter((e) => e.tissue === tissueFilter),
    [effects, tissueFilter]
  );

  const sortedEffects = useMemo(
    () => [...filteredEffects].sort((a, b) => Math.abs(b.log2_fc) - Math.abs(a.log2_fc)),
    [filteredEffects]
  );

  const selectedCell = useMemo(
    () =>
      effects.find((c) => c.cell_state_id === selectedCellStateId) ??
      effects.find((c) => c.is_primary) ??
      effects[0] ??
      null,
    [effects, selectedCellStateId]
  );

  const projectedCoords = useMemo(() => {
    if (!condResult?.projected_umap) return null;
    const pu = condResult.projected_umap;
    const x = pu.umap_x ?? pu.x ?? condResult.matched_reference_states[0]?.umap_x ?? 0;
    const y = pu.umap_y ?? pu.y ?? condResult.matched_reference_states[0]?.umap_y ?? 0;
    return { x, y };
  }, [condResult]);

  const umapBounds = useMemo(() => {
    const xs = effects.map((e) => e.umap_x);
    const ys = effects.map((e) => e.umap_y);
    if (projectedCoords) {
      xs.push(projectedCoords.x);
      ys.push(projectedCoords.y);
    }
    const minX = Math.min(...xs, -10);
    const maxX = Math.max(...xs, 10);
    const minY = Math.min(...ys, -10);
    const maxY = Math.max(...ys, 10);
    return {
      minX: minX - 1.5,
      maxX: maxX + 1.5,
      minY: minY - 1.5,
      maxY: maxY + 1.5,
    };
  }, [effects, projectedCoords]);

  const UMAP_W = 560;
  const UMAP_H = 440;
  const PAD = 38;

  const toSvgX = (x: number) =>
    PAD +
    ((x - umapBounds.minX) / Math.max(0.01, umapBounds.maxX - umapBounds.minX)) *
      (UMAP_W - PAD * 2);
  const toSvgY = (y: number) =>
    UMAP_H -
    PAD -
    ((y - umapBounds.minY) / Math.max(0.01, umapBounds.maxY - umapBounds.minY)) *
      (UMAP_H - PAD * 2);

  // Simple vertical collision avoidance for visible UMAP labels
  const labelOffsets = useMemo(() => {
    const placed: Array<{ x: number; y: number }> = [];
    const offsets: Record<string, number> = {};
    for (const cell of filteredEffects) {
      const showLabel =
        cell.is_primary ||
        cell.cell_state_id === selectedCell?.cell_state_id ||
        cell.cell_state_id === hoveredCell?.cell_state_id ||
        Math.abs(cell.log2_fc) > 1.2;
      if (!showLabel) continue;
      const cx = toSvgX(cell.umap_x);
      const radius = 6 + cell.causal_prob * 11;
      let ly = toSvgY(cell.umap_y) - radius - 5;
      for (const prev of placed) {
        if (Math.abs(prev.x - cx) < 62 && Math.abs(prev.y - ly) < 13) {
          ly -= 13;
        }
      }
      ly = Math.max(14, ly);
      placed.push({ x: cx, y: ly });
      offsets[cell.cell_state_id] = ly;
    }
    return offsets;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filteredEffects, selectedCell?.cell_state_id, hoveredCell?.cell_state_id, umapBounds]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setCsvText(reader.result);
        setInputMode('csv');
      }
    };
    reader.readAsText(file);
  };

  const acceptH5adFile = (file: File | null) => {
    setCondError(null);
    if (!file) {
      setH5adFile(null);
      return;
    }
    if (!file.name.toLowerCase().endsWith('.h5ad')) {
      setCondError('僅支援標準 .h5ad (AnnData HDF5) 格式檔案。');
      return;
    }
    if (file.size > MAX_H5AD_BYTES) {
      setCondError(
        `檔案過大 (${(file.size / (1024 * 1024)).toFixed(1)} MB)，單檔上限為 25 MB。`
      );
      return;
    }
    setH5adFile(file);
    setH5adSummary(null);
    setH5adCluster('');
    setUploadPct(null);
  };

  // Zero-latency cluster switching using cached h5ad_summary.cluster_profiles without re-uploading
  const handleSelectH5adCluster = async (nextCluster: string) => {
    setH5adCluster(nextCluster);
    const cachedMarkers = h5adSummary?.cluster_profiles?.[nextCluster];
    if (!cachedMarkers) return;

    setCondLoading(true);
    setCondError(null);
    try {
      const res = await apiClient.predictScRNACondition({
        profile_name: `${h5adSummary?.filename ?? 'h5ad'}:${nextCluster}`,
        tissue,
        gene_symbol: prediction.target_gene.symbol,
        chrom: prediction.variant.chrom,
        pos: prediction.variant.pos,
        ref: prediction.variant.ref,
        alt: prediction.variant.alt,
        marker_expression: cachedMarkers,
      });
      setCondResult(res);
    } catch (err) {
      setCondError(err instanceof Error ? err.message : '切換群集條件化失敗');
    } finally {
      setCondLoading(false);
    }
  };

  const handleRunConditioning = async () => {
    setCondLoading(true);
    setCondError(null);
    setUploadPct(null);
    try {
      if (inputMode === 'h5ad') {
        if (!h5adFile) {
          throw new Error('請先選擇或拖放 .h5ad (AnnData) 單細胞檔案，或點擊「下載範例 .h5ad」試用。');
        }
        if (h5adFile.size > MAX_H5AD_BYTES) {
          throw new Error('檔案超過 25 MB 上限，請先進行細胞子採樣後再上傳。');
        }
        const fd = new FormData();
        fd.append('file', h5adFile);
        fd.append('profile_name', profileName.trim() || h5adCluster || '');
        fd.append('tissue', tissue);
        fd.append('gene_symbol', prediction.target_gene.symbol);
        fd.append('chrom', prediction.variant.chrom);
        fd.append('pos', String(prediction.variant.pos));
        fd.append('ref', prediction.variant.ref);
        fd.append('alt', prediction.variant.alt);
        if (h5adCluster.trim()) {
          fd.append('selected_cluster', h5adCluster.trim());
        }
        h5adAbortRef.current?.abort();
        const controller = new AbortController();
        h5adAbortRef.current = controller;
        const h5Res = await apiClient.conditionH5ADWithProgress(
          fd,
          (pct) => setUploadPct(pct),
          controller.signal
        );
        setH5adSummary(h5Res.h5ad_summary);
        setH5adCluster(h5Res.h5ad_summary.selected_cluster);
        setCondResult(h5Res.conditioning);
      } else {
        setH5adSummary(null);
        const res = await apiClient.predictScRNACondition({
          profile_name: profileName.trim() || 'Custom_Cell_Profile',
          tissue,
          gene_symbol: prediction.target_gene.symbol,
          chrom: prediction.variant.chrom,
          pos: prediction.variant.pos,
          ref: prediction.variant.ref,
          alt: prediction.variant.alt,
          marker_expression: inputMode === 'sliders' ? markers : undefined,
          csv_text: inputMode === 'csv' ? csvText : undefined,
        });
        setCondResult(res);
      }
    } catch (err) {
      if (isAbortError(err)) {
        setCondError('已取消 .h5ad 檔案上傳');
      } else {
        setCondError(err instanceof Error ? err.message : '條件化推論失敗');
      }
    } finally {
      setCondLoading(false);
      setUploadPct(null);
    }
  };

  const maxAbsFc = Math.max(1, ...effects.map((e) => Math.abs(e.log2_fc)));

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Left: 24 Cell State Interactive UMAP */}
      <div className="space-y-4 lg:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Compass className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                24 種單細胞狀態互動式 UMAP 圖譜
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300">
                色彩 = log₂FC · 氣泡 = PIP
              </span>
              <div className="inline-flex items-center gap-0.5 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10px]">
                <button
                  type="button"
                  onClick={() =>
                    void exportSvgElement(
                      umapSvgRef.current,
                      `${prediction.target_gene.symbol}_umap_24states`,
                      'svg'
                    )
                  }
                  className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                  title="匯出 UMAP SVG"
                >
                  <Download className="h-3 w-3 text-cyan-400" />
                  <span>SVG</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    void exportSvgElement(
                      umapSvgRef.current,
                      `${prediction.target_gene.symbol}_umap_24states`,
                      'png'
                    )
                  }
                  className="rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                  title="匯出 UMAP PNG"
                >
                  PNG
                </button>
              </div>
            </div>
          </div>

          {/* Tissue Filter Pills */}
          <div className="mb-3 flex flex-wrap gap-1.5">
            {availableTissues.map((t) => {
              const active = tissueFilter === t;
              return (
                <button
                  key={t}
                  type="button"
                  onClick={() => setTissueFilter(t)}
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                    active
                      ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-200'
                      : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  {t === 'ALL' ? `全部組織 (${effects.length})` : t}
                </button>
              );
            })}
          </div>

          <div className="relative">
            <svg
              ref={umapSvgRef}
              viewBox={`0 0 ${UMAP_W} ${UMAP_H}`}
              role="img"
              aria-label="24 種單細胞狀態互動式 UMAP 散佈圖"
              className="w-full rounded-lg border border-slate-800 bg-[#0B1120]"
            >
              {[0.2, 0.4, 0.6, 0.8].map((f) => (
                <g key={f}>
                  <line
                    x1={PAD + f * (UMAP_W - PAD * 2)}
                    y1={PAD}
                    x2={PAD + f * (UMAP_W - PAD * 2)}
                    y2={UMAP_H - PAD}
                    stroke="var(--svg-grid)"
                    strokeWidth={1}
                    strokeDasharray="2 4"
                  />
                  <line
                    x1={PAD}
                    y1={PAD + f * (UMAP_H - PAD * 2)}
                    x2={UMAP_W - PAD}
                    y2={PAD + f * (UMAP_H - PAD * 2)}
                    stroke="var(--svg-grid)"
                    strokeWidth={1}
                    strokeDasharray="2 4"
                  />
                </g>
              ))}

              <text x={UMAP_W / 2} y={UMAP_H - 10} textAnchor="middle" fill="var(--svg-text-muted)" fontSize={11}>
                UMAP_1
              </text>
              <text
                x={14}
                y={UMAP_H / 2}
                textAnchor="middle"
                fill="var(--svg-text-muted)"
                fontSize={11}
                transform={`rotate(-90 14 ${UMAP_H / 2})`}
              >
                UMAP_2
              </text>

              {filteredEffects.map((cell) => {
                const cx = toSvgX(cell.umap_x);
                const cy = toSvgY(cell.umap_y);
                const radius = 6 + cell.causal_prob * 11;
                const fill = getLog2FcColor(cell.log2_fc);
                const isSelected = cell.cell_state_id === selectedCell?.cell_state_id;
                const isHovered = hoveredCell?.cell_state_id === cell.cell_state_id;
                const labelY = labelOffsets[cell.cell_state_id];

                return (
                  <g
                    key={cell.cell_state_id}
                    role="button"
                    tabIndex={0}
                    aria-label={`${cell.label} (${cell.tissue}), log2FC ${cell.log2_fc.toFixed(2)}, PIP ${(cell.causal_prob * 100).toFixed(0)}%`}
                    className="cursor-pointer focus:outline-none"
                    onClick={() => onSelectCellState(cell.cell_state_id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectCellState(cell.cell_state_id);
                      }
                    }}
                    onPointerEnter={() => setHoveredCell(cell)}
                    onPointerLeave={() => setHoveredCell(null)}
                  >
                    {(cell.is_primary || isSelected) && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={radius + 5}
                        fill="none"
                        stroke={isSelected ? '#FFFFFF' : '#10B981'}
                        strokeWidth={isSelected ? 2 : 1.5}
                        strokeDasharray={cell.is_primary && !isSelected ? '3 2' : undefined}
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={radius}
                      fill={fill}
                      fillOpacity={isSelected || isHovered ? 0.95 : 0.78}
                      stroke="#0B1120"
                      strokeWidth={1.5}
                    />
                    {labelY !== undefined && (
                      <text
                        x={cx}
                        y={labelY}
                        textAnchor="middle"
                        fill={isSelected ? 'var(--svg-text-primary)' : 'var(--svg-text-muted)'}
                        fontSize={10}
                        fontWeight={isSelected || cell.is_primary ? 700 : 500}
                      >
                        {cell.label}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Projected Custom Few-Shot Cell State */}
              {condResult && projectedCoords && (
                <g>
                  <circle
                    cx={toSvgX(projectedCoords.x)}
                    cy={toSvgY(projectedCoords.y)}
                    r={16}
                    fill="#FACC15"
                    fillOpacity={0.22}
                    stroke="#FACC15"
                    strokeWidth={2}
                  />
                  <polygon
                    points={(() => {
                      const sx = toSvgX(projectedCoords.x);
                      const sy = toSvgY(projectedCoords.y);
                      return `${sx},${sy - 9} ${sx + 9},${sy} ${sx},${sy + 9} ${sx - 9},${sy}`;
                    })()}
                    fill="#FACC15"
                    stroke="#0B1120"
                    strokeWidth={1.5}
                  />
                  <text
                    x={toSvgX(projectedCoords.x)}
                    y={toSvgY(projectedCoords.y) - 18}
                    textAnchor="middle"
                    fill="#FDE047"
                    fontSize={11}
                    fontWeight={700}
                  >
                    ★ {condResult.profile_name}
                  </text>
                </g>
              )}
            </svg>

            {hoveredCell && (
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700 bg-slate-950/90 px-3 py-2 text-xs">
                <div>
                  <span className="font-semibold text-slate-100">{hoveredCell.label}</span>{' '}
                  <span className="text-slate-400">
                    ({hoveredCell.tissue} · {hoveredCell.lineage})
                  </span>
                </div>
                <div className="flex items-center gap-3 font-genomic">
                  <span className="text-cyan-300">
                    log₂FC: {hoveredCell.log2_fc >= 0 ? '+' : ''}
                    {hoveredCell.log2_fc.toFixed(2)}
                  </span>
                  <span className="text-emerald-300">
                    PIP: {(hoveredCell.causal_prob * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 text-[11px] text-slate-400">
            <div className="flex items-center gap-2">
              <span>下調 (-log₂FC)</span>
              <div className="h-2.5 w-32 rounded-full bg-gradient-to-r from-cyan-500 via-slate-500 to-rose-500" />
              <span>上調 (+log₂FC)</span>
            </div>
            {condResult && (
              <span className="font-semibold text-yellow-300">
                ★ 黃色菱形為自訂 Few-Shot 投射狀態
              </span>
            )}
          </div>
        </div>

        {/* Selected Cell State Detail Card */}
        {selectedCell && (
          <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <Microscope className="h-4 w-4 text-emerald-400" />
                  <h4 className="text-sm font-bold text-slate-100">{selectedCell.label}</h4>
                  {selectedCell.is_primary && (
                    <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                      Primary Causal State
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  組織 Tissue: {selectedCell.tissue} · 譜系 Lineage: {selectedCell.lineage}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => onJumpToISM(selectedCell.cell_state_id)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                >
                  <span>以此細胞進行 ISM 與干預模擬</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
                {onSendToCellGemma && (
                  <button
                    type="button"
                    onClick={() =>
                      onSendToCellGemma({
                        cellStateId: selectedCell.cell_state_id,
                        cellSourceLabel: selectedCell.label,
                        perturbationType: 'crispr',
                        perturbationName: prediction.target_gene.symbol,
                        decoder: 'k562',
                        autoRun: true,
                      })
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-fuchsia-500/40 bg-fuchsia-500/15 px-3 py-1.5 text-xs font-semibold text-fuchsia-200 transition hover:bg-fuchsia-500/25"
                  >
                    <FlaskConical className="h-3.5 w-3.5" />
                    <span>帶入 CellGemma 藥物模擬</span>
                  </button>
                )}
              </div>
            </div>

            <div className="mt-3 grid grid-cols-4 gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-center">
              <div>
                <div className="text-[10px] text-slate-400">Ref 表達</div>
                <div className="font-genomic text-sm font-bold text-slate-200">
                  {selectedCell.ref_expr.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">Alt 表達</div>
                <div className="font-genomic text-sm font-bold text-emerald-300">
                  {selectedCell.alt_expr.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">log₂FC</div>
                <div
                  className={`font-genomic text-sm font-bold ${
                    selectedCell.log2_fc >= 0 ? 'text-rose-300' : 'text-cyan-300'
                  }`}
                >
                  {selectedCell.log2_fc >= 0 ? '+' : ''}
                  {selectedCell.log2_fc.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-slate-400">ATAC Δ / PIP</div>
                <div className="font-genomic text-sm font-bold text-amber-300">
                  {selectedCell.atac_delta >= 0 ? '+' : ''}
                  {selectedCell.atac_delta.toFixed(2)} / {(selectedCell.causal_prob * 100).toFixed(0)}%
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Right: Ranking Heatmap + Custom Few-Shot Conditioning */}
      <div className="space-y-4 lg:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">
              細胞狀態特異性排名熱圖 (點擊連動更新工作台 ① 軌道)
            </h3>
            <span className="font-genomic text-[11px] text-slate-400">
              {sortedEffects.length} States by |log₂FC|
            </span>
          </div>

          <div className="max-h-[260px] space-y-1.5 overflow-y-auto pr-1">
            {sortedEffects.map((cell) => {
              const barPct = Math.min(100, (Math.abs(cell.log2_fc) / maxAbsFc) * 100);
              const isSelected = cell.cell_state_id === selectedCell?.cell_state_id;
              return (
                <button
                  key={cell.cell_state_id}
                  type="button"
                  onClick={() => onSelectCellState(cell.cell_state_id)}
                  className={`flex w-full items-center gap-3 rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
                    isSelected
                      ? 'border-cyan-500/60 bg-cyan-500/10'
                      : 'border-slate-800/80 bg-slate-900/50 hover:border-slate-700 hover:bg-slate-800/60'
                  }`}
                >
                  <div
                    className="w-40 shrink-0 truncate font-medium text-slate-200"
                    title={cell.label}
                  >
                    {cell.label}
                  </div>
                  <div className="w-20 shrink-0 truncate text-[11px] text-slate-400">
                    {cell.tissue}
                  </div>
                  <div className="flex-1">
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full rounded-full ${
                          cell.log2_fc >= 0
                            ? 'bg-gradient-to-r from-amber-400 to-rose-500'
                            : 'bg-gradient-to-r from-sky-400 to-cyan-500'
                        }`}
                        style={{ width: `${Math.max(4, barPct)}%` }}
                      />
                    </div>
                  </div>
                  <div className="w-16 shrink-0 text-right font-genomic font-semibold text-slate-200">
                    {cell.log2_fc >= 0 ? '+' : ''}
                    {cell.log2_fc.toFixed(2)}
                  </div>
                  <div className="w-12 shrink-0 text-right font-genomic text-[11px] text-emerald-300">
                    {(cell.causal_prob * 100).toFixed(0)}%
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Custom Few-Shot scRNA-seq Conditioning Panel */}
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-amber-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                自訂 Few-Shot scRNA-seq / `.h5ad` 條件化推論
              </h3>
            </div>
            <div className="flex rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setInputMode('sliders')}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 transition ${
                  inputMode === 'sliders' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'
                }`}
              >
                <Sliders className="h-3 w-3" />
                <span>滑桿</span>
              </button>
              <button
                type="button"
                onClick={() => setInputMode('csv')}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 transition ${
                  inputMode === 'csv' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400'
                }`}
              >
                <FileSpreadsheet className="h-3 w-3" />
                <span>CSV</span>
              </button>
              <button
                type="button"
                onClick={() => setInputMode('h5ad')}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 transition ${
                  inputMode === 'h5ad' ? 'bg-emerald-500/20 text-emerald-200' : 'text-slate-400'
                }`}
              >
                <Database className="h-3 w-3" />
                <span>.h5ad</span>
              </button>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">自訂細胞狀態名稱</label>
              <input
                type="text"
                value={profileName}
                onChange={(e) => setProfileName(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">
                來源組織 (Tissue Context)
              </label>
              <select
                value={tissue}
                onChange={(e) => setTissue(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              >
                <option value="Colon">Colon (結腸黏膜)</option>
                <option value="Brain">Brain (腦組織/微膠細胞)</option>
                <option value="Pancreas">Pancreas (胰島)</option>
                <option value="Tumor_TME">Tumor_TME (腫瘤微環境)</option>
                <option value="Blood">Blood / PBMC</option>
                <option value="Liver">Liver (肝臟)</option>
              </select>
            </div>
          </div>

          {inputMode === 'sliders' ? (
            <div className="mt-3 grid gap-x-4 gap-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 sm:grid-cols-3">
              {Object.entries(markers).map(([gene, val]) => (
                <div key={gene} className="space-y-1">
                  <div className="flex items-center justify-between font-genomic text-[11px]">
                    <span className="font-semibold text-slate-200">{gene}</span>
                    <span className="text-cyan-300">{val.toFixed(1)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={12}
                    step={0.1}
                    value={val}
                    aria-label={`${gene} marker expression`}
                    onChange={(e) =>
                      setMarkers((prev) => ({ ...prev, [gene]: parseFloat(e.target.value) }))
                    }
                    className="h-1.5 w-full cursor-pointer accent-cyan-400"
                  />
                </div>
              ))}
            </div>
          ) : inputMode === 'csv' ? (
            <div className="mt-3 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">格式: gene,expression (log1p CPM)</span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setCsvText(SAMPLE_SCRNA_CSV)}
                    className="text-cyan-400 hover:underline"
                  >
                    重設範例 CSV
                  </button>
                  <label className="inline-flex cursor-pointer items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-200 hover:bg-slate-800">
                    <Upload className="h-3 w-3" />
                    <span>上傳 .csv</span>
                    <input
                      type="file"
                      accept=".csv,.txt"
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                  </label>
                </div>
              </div>
              <textarea
                rows={4}
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 font-genomic text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
          ) : (
            <div className="mt-3 space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-slate-300">
                  支援標準 AnnData (HDF5 `.h5ad`) 單細胞矩陣，上限 25 MB（支援拖放上傳）
                </span>
                <a
                  href="/api/v1/predict/sample-h5ad"
                  download="alphagenome2_sample_immune.h5ad"
                  className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[11px] text-cyan-300 hover:bg-cyan-500/20"
                >
                  <Download className="h-3 w-3" />
                  <span>下載範例 .h5ad</span>
                </a>
              </div>

              <label
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  const dropped = e.dataTransfer.files?.[0] ?? null;
                  acceptH5adFile(dropped);
                }}
                className={`flex cursor-pointer items-center justify-between rounded-lg border border-dashed px-3 py-3 transition ${
                  dragActive
                    ? 'border-emerald-400 bg-emerald-500/10'
                    : 'border-slate-700 bg-slate-900/70 hover:border-cyan-500/50'
                }`}
              >
                <span className="truncate font-genomic text-slate-200">
                  {h5adFile
                    ? `${h5adFile.name} (${(h5adFile.size / 1024).toFixed(1)} KB)`
                    : '點擊選擇或拖放 .h5ad 單細胞檔案至此...'}
                </span>
                <span className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-[11px] text-cyan-300">
                  <Upload className="h-3 w-3" />
                  瀏覽檔案
                </span>
                <input
                  type="file"
                  accept=".h5ad"
                  onChange={(e) => acceptH5adFile(e.target.files?.[0] ?? null)}
                  className="hidden"
                />
              </label>

              {condLoading && uploadPct !== null && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between font-genomic text-[11px] text-cyan-300">
                    <span>{uploadPct < 100 ? '上傳 .h5ad 中...' : '伺服器稀疏矩陣解析中...'}</span>
                    <div className="flex items-center gap-2">
                      <span>{uploadPct}%</span>
                      <button
                        type="button"
                        onClick={() => h5adAbortRef.current?.abort()}
                        className="inline-flex items-center gap-0.5 rounded border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20"
                      >
                        <XCircle className="h-3 w-3" />
                        <span>取消上傳</span>
                      </button>
                    </div>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-150"
                      style={{ width: `${uploadPct}%` }}
                    />
                  </div>
                </div>
              )}

              {h5adSummary && (
                <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-2.5 text-[11px]">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-slate-300">
                    <span>
                      解析完成：<strong>{h5adSummary.n_obs}</strong> cells ×{' '}
                      <strong>{h5adSummary.n_vars}</strong> genes (欄位:{' '}
                      <code className="text-cyan-300">{h5adSummary.cluster_column}</code>)
                    </span>
                    <select
                      value={h5adCluster}
                      onChange={(e) => void handleSelectH5adCluster(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-slate-100"
                      title={
                        h5adSummary.cluster_profiles
                          ? '已快取群集表達譜，切換群集免重傳檔案'
                          : '選擇群集後重新執行條件化'
                      }
                    >
                      {h5adSummary.clusters.map((cl) => (
                        <option key={cl.name} value={cl.name}>
                          {cl.name} ({cl.cell_count} cells)
                        </option>
                      ))}
                    </select>
                  </div>
                  {h5adSummary.cluster_profiles && (
                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] text-emerald-300">
                      <span>
                        ✓ 已快取 {Object.keys(h5adSummary.cluster_profiles).length} 個群集表達譜，切換下拉選單即零延遲投射
                      </span>
                      {onSendToCellGemma && h5adCluster && h5adSummary.cluster_profiles[h5adCluster] && (
                        <button
                          type="button"
                          onClick={() =>
                            onSendToCellGemma({
                              cellStateId: selectedCellStateId,
                              cellSourceLabel: `${h5adSummary.filename} · ${h5adCluster}`,
                              customExpression: h5adSummary.cluster_profiles?.[h5adCluster] ?? null,
                              perturbationType: 'crispr',
                              perturbationName: prediction.target_gene.symbol,
                              decoder: 'k562',
                              autoRun: true,
                            })
                          }
                          className="inline-flex items-center gap-1 rounded border border-fuchsia-500/50 bg-fuchsia-500/15 px-2 py-0.5 font-semibold text-fuchsia-200 hover:bg-fuchsia-500/25"
                        >
                          <FlaskConical className="h-3 w-3" />
                          <span>以此群集執行 CellGemma 藥物模擬 →</span>
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="mt-3 flex items-center justify-between gap-3">
            {condError ? (
              <span className="text-xs text-rose-400">{condError}</span>
            ) : (
              <span className="text-[11px] text-slate-400">
                將計算餘弦相似度並即時投射至左側 UMAP 圖譜
              </span>
            )}
            <button
              type="button"
              disabled={condLoading}
              onClick={handleRunConditioning}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-amber-300 disabled:opacity-60"
            >
              {condLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              <span>投射並預測靶點變化</span>
            </button>
          </div>

          {condResult && (
            <div className="mt-4 rounded-xl border border-amber-500/40 bg-amber-500/5 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-bold text-yellow-300">
                  <CheckCircle2 className="h-4 w-4" />
                  <span>投射結果: {condResult.profile_name}</span>
                </div>
                <span className="font-genomic text-xs text-emerald-300">
                  預測 {condResult.predicted_target_effect.gene_symbol}:{' '}
                  {condResult.predicted_target_effect.log2_fc >= 0 ? '+' : ''}
                  {condResult.predicted_target_effect.log2_fc.toFixed(2)} log₂FC (PIP{' '}
                  {(condResult.predicted_target_effect.causal_prob * 100).toFixed(1)}%)
                </span>
              </div>

              <div className="mt-2.5 grid gap-2 sm:grid-cols-3">
                {condResult.matched_reference_states.slice(0, 3).map((m) => (
                  <div
                    key={m.cell_state_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="truncate font-semibold text-slate-200">{m.label}</div>
                    <div className="font-genomic text-cyan-300">
                      Cosine Sim: {(m.cosine_similarity * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
