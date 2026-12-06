import React, { useRef, useState } from 'react';
import {
  Scissors,
  Zap,
  ShieldCheck,
  AlertCircle,
  Loader2,
  Dna,
  Activity,
  Download,
} from 'lucide-react';
import { exportSvgElement } from '../utils/exportSvg';
import type { ISMResponse, InterventionType, VariantPredictionResponse } from '../types/api';

interface ISMWorkbenchProps {
  prediction: VariantPredictionResponse;
  ismData: ISMResponse | null;
  loading: boolean;
  error: string | null;
  selectedCellStateId: string;
  activeIntervention: InterventionType;
  onChangeIntervention: (intervention: InterventionType) => void;
}

const BASE_COLORS: Record<string, string> = {
  A: '#10B981', // Emerald
  C: '#38BDF8', // Cyan/Sky
  G: '#F59E0B', // Amber
  T: '#F43F5E', // Rose
};

const INTERVENTIONS: Array<{
  type: InterventionType;
  label: string;
  desc: string;
}> = [
  { type: 'CRISPRi', label: 'CRISPRi 增強子抑制', desc: 'dCas9-KRAB 表觀靜默' },
  { type: 'CRISPRa', label: 'CRISPRa 啟動子激活', desc: 'dCas9-VP64/p300 活化' },
  { type: 'BaseEdit', label: 'BaseEdit 精準鹼基編輯', desc: 'ABE/CBE 修復風險對偶基因' },
  { type: 'EnhancerDelete', label: 'EnhancerDelete 增強子切除', desc: 'Cas9 雙切移除調控元件' },
];

export const ISMWorkbench: React.FC<ISMWorkbenchProps> = ({
  prediction,
  ismData,
  loading,
  error,
  selectedCellStateId,
  activeIntervention,
  onChangeIntervention,
}) => {
  const [hoveredOffset, setHoveredOffset] = useState<number | null>(null);
  const ismSvgRef = useRef<SVGSVGElement | null>(null);

  const windowPositions = ismData?.sequence_window ?? [];
  const motifHits = ismData?.motif_hits ?? [];
  const perturb = ismData?.perturbation_result;

  const hoveredPos =
    hoveredOffset !== null
      ? windowPositions.find((p) => p.offset === hoveredOffset) ?? null
      : null;

  // Compute global max score magnitude for scaling the 51-bp Sequence Logo & Heatmap
  const maxAbsGlobal = Math.max(
    0.25,
    ...windowPositions.map((p) =>
      Math.max(
        Math.abs(p.scores.A ?? 0),
        Math.abs(p.scores.C ?? 0),
        Math.abs(p.scores.G ?? 0),
        Math.abs(p.scores.T ?? 0),
        p.max_abs_score ?? 0
      )
    )
  );

  const LOGO_W = 1040;
  const LOGO_H = 230;
  const PAD_L = 48;
  const PAD_R = 20;
  const MID_Y = 112;
  const MAX_BAR_H = 78;
  const colW = (LOGO_W - PAD_L - PAD_R) / Math.max(1, windowPositions.length);

  return (
    <div className="space-y-4">
      {/* Top Intervention Selector & Context Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0F172A] p-4">
        <div>
          <div className="flex items-center gap-2">
            <Dna className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-bold text-slate-100 sm:text-base">
              In Silico 突變掃描 (ISM ±25bp) 與治療干預模擬器
            </h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            目標基因 <span className="font-genomic text-cyan-300">{prediction.target_gene.symbol}</span> · 變異{' '}
            <span className="font-genomic text-rose-300">
              {prediction.variant.chrom}:{prediction.variant.pos.toLocaleString()} {prediction.variant.ref}&gt;
              {prediction.variant.alt}
            </span>{' '}
            · 細胞環境 <span className="font-semibold text-emerald-300">{selectedCellStateId}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {INTERVENTIONS.map((item) => {
            const active = activeIntervention === item.type;
            return (
              <button
                key={item.type}
                type="button"
                disabled={loading}
                onClick={() => onChangeIntervention(item.type)}
                title={item.desc}
                className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'border-emerald-400/70 bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/30'
                    : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600 hover:bg-slate-800'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && !ismData ? (
        <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-[#0F172A]">
          <div className="flex items-center gap-2 text-sm text-cyan-300">
            <Loader2 className="h-5 w-5 animate-spin" />
            <span>正在計算 ±25bp 飽和突變歸因與干預救援效率...</span>
          </div>
        </div>
      ) : (
        <>
          {/* 51bp Nucleotide Attribution Sequence Logo & Heatmap */}
          <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  ±25bp 單鹼基飽和突變歸因圖譜 (Nucleotide Attribution Sequence Logo)
                </h3>
                <p className="text-[11px] text-slate-400">
                  呈現 51 個鹼基位置對轉錄調控之貢獻方向與 A/C/G/T 突變敏感度（紅框標記風險變異位點 offset = 0）
                </p>
              </div>
              <div className="flex items-center gap-3 font-genomic text-xs">
                {(['A', 'C', 'G', 'T'] as const).map((b) => (
                  <span key={b} className="inline-flex items-center gap-1 text-slate-200">
                    <span
                      className="inline-block h-2.5 w-2.5 rounded-sm"
                      style={{ backgroundColor: BASE_COLORS[b] }}
                    />
                    {b}
                  </span>
                ))}
                <div className="inline-flex items-center gap-0.5 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10px]">
                  <button
                    type="button"
                    onClick={() =>
                      void exportSvgElement(
                        ismSvgRef.current,
                        `${prediction.target_gene.symbol}_ism_logo`,
                        'svg'
                      )
                    }
                    className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                    title="匯出 ISM SVG"
                  >
                    <Download className="h-3 w-3 text-cyan-400" />
                    <span>SVG</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      void exportSvgElement(
                        ismSvgRef.current,
                        `${prediction.target_gene.symbol}_ism_logo`,
                        'png'
                      )
                    }
                    className="rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                    title="匯出 ISM PNG"
                  >
                    PNG
                  </button>
                </div>
              </div>
            </div>

            {/* Hover Base Detail Bar */}
            <div className="mb-2 flex min-h-[30px] items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1 font-genomic text-xs">
              {hoveredPos ? (
                <div className="flex flex-wrap items-center gap-3">
                  <span className="text-cyan-300">
                    Offset {hoveredPos.offset >= 0 ? `+${hoveredPos.offset}` : hoveredPos.offset} (
                    {prediction.variant.chrom}:{hoveredPos.genomic_pos.toLocaleString()})
                  </span>
                  <span className="text-slate-200">
                    Ref: <strong style={{ color: BASE_COLORS[hoveredPos.ref_base] ?? '#FFF' }}>{hoveredPos.ref_base}</strong>
                  </span>
                  {(['A', 'C', 'G', 'T'] as const).map((base) => (
                    <span key={base} className="text-slate-300">
                      {base}:{' '}
                      <span
                        className={
                          (hoveredPos.scores[base] ?? 0) >= 0 ? 'text-emerald-300' : 'text-rose-300'
                        }
                      >
                        {(hoveredPos.scores[base] ?? 0) >= 0 ? '+' : ''}
                        {(hoveredPos.scores[base] ?? 0).toFixed(3)}
                      </span>
                    </span>
                  ))}
                </div>
              ) : (
                <span className="text-slate-400">
                  將滑鼠移至下方任一鹼基欄位，檢視該位置突變為 A / C / G / T 之 Δ 影響力分數
                </span>
              )}
              {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />}
            </div>

            <div className="relative">
              <div className="w-full overflow-x-auto">
                <svg
                  ref={ismSvgRef}
                  viewBox={`0 0 ${LOGO_W} ${LOGO_H}`}
                  role="img"
                  aria-label="±25bp 單鹼基飽和突變歸因圖譜"
                  className="min-w-[780px] w-full select-none rounded-lg border border-slate-800 bg-[#0B1120]"
                  onPointerLeave={() => setHoveredOffset(null)}
                >
                {/* Horizontal zero baseline */}
                <line
                  x1={PAD_L}
                  y1={MID_Y}
                  x2={LOGO_W - PAD_R}
                  y2={MID_Y}
                  stroke="var(--svg-axis)"
                  strokeWidth={1.2}
                />
                <text x={12} y={32} fill="var(--svg-text-muted)" fontSize={10} className="font-genomic">
                  +{maxAbsGlobal.toFixed(2)}
                </text>
                <text x={18} y={MID_Y + 4} fill="var(--svg-text-muted)" fontSize={10} className="font-genomic">
                  0.0
                </text>
                <text x={12} y={LOGO_H - 36} fill="var(--svg-text-muted)" fontSize={10} className="font-genomic">
                  -{maxAbsGlobal.toFixed(2)}
                </text>

                {windowPositions.map((posItem, idx) => {
                  const x = PAD_L + idx * colW;
                  const barW = Math.max(4, colW - 3.5);
                  const isVar = posItem.is_variant_pos || posItem.offset === 0;
                  const isHov = hoveredOffset === posItem.offset;

                  // Separate positive and negative base contributions into stacked bars
                  const entries = (['A', 'C', 'G', 'T'] as const).map((b) => ({
                    base: b,
                    val: posItem.scores[b] ?? 0,
                  }));
                  const posEntries = entries.filter((e) => e.val > 0).sort((a, b) => a.val - b.val);
                  const negEntries = entries.filter((e) => e.val < 0).sort((a, b) => b.val - a.val);

                  // Normalize stacked height nicely so total positive/negative stacks fit inside MAX_BAR_H
                  const posSum = posEntries.reduce((acc, e) => acc + e.val, 0);
                  const negSum = negEntries.reduce((acc, e) => acc + Math.abs(e.val), 0);
                  const denom = Math.max(maxAbsGlobal, posSum, negSum);

                  let curTopY = MID_Y;
                  let curBotY = MID_Y;

                  return (
                    <g
                      key={posItem.offset}
                      role="button"
                      tabIndex={isVar ? 0 : -1}
                      aria-label={`Offset ${posItem.offset}, Ref ${posItem.ref_base}, max score ${posItem.max_abs_score.toFixed(3)}`}
                      onPointerEnter={() => setHoveredOffset(posItem.offset)}
                      onPointerDown={() => setHoveredOffset(posItem.offset)}
                      onFocus={() => setHoveredOffset(posItem.offset)}
                      className="cursor-pointer focus:outline-none"
                    >
                      {/* Variant / Hover Column Highlight */}
                      {(isVar || isHov) && (
                        <rect
                          x={x - 1}
                          y={14}
                          width={colW}
                          height={LOGO_H - 38}
                          rx={3}
                          fill={isVar ? '#F43F5E' : '#38BDF8'}
                          fillOpacity={isVar ? 0.14 : 0.1}
                          stroke={isVar ? '#F43F5E' : '#38BDF8'}
                          strokeWidth={isVar ? 1.2 : 0.8}
                        />
                      )}

                      {/* Positive Stack */}
                      {posEntries.map((entry) => {
                        const h = (entry.val / denom) * MAX_BAR_H;
                        curTopY -= h;
                        return (
                          <rect
                            key={`p-${entry.base}`}
                            x={x + 1}
                            y={curTopY}
                            width={barW}
                            height={Math.max(1, h)}
                            rx={1}
                            fill={BASE_COLORS[entry.base]}
                            fillOpacity={0.9}
                          />
                        );
                      })}

                      {/* Negative Stack */}
                      {negEntries.map((entry) => {
                        const h = (Math.abs(entry.val) / denom) * MAX_BAR_H;
                        const rectY = curBotY;
                        curBotY += h;
                        return (
                          <rect
                            key={`n-${entry.base}`}
                            x={x + 1}
                            y={rectY}
                            width={barW}
                            height={Math.max(1, h)}
                            rx={1}
                            fill={BASE_COLORS[entry.base]}
                            fillOpacity={0.78}
                          />
                        );
                      })}

                      {/* Reference Base Letter along bottom */}
                      <text
                        x={x + colW / 2}
                        y={LOGO_H - 16}
                        textAnchor="middle"
                        fill={isVar ? '#FDA4AF' : BASE_COLORS[posItem.ref_base] ?? '#CBD5E1'}
                        fontSize={isVar ? 11 : 9.5}
                        fontWeight={isVar ? 800 : 600}
                        className="font-genomic"
                      >
                        {posItem.ref_base}
                      </text>

                      {/* Tick Labels every 5 bp */}
                      {(posItem.offset % 5 === 0 || isVar) && (
                        <text
                          x={x + colW / 2}
                          y={LOGO_H - 4}
                          textAnchor="middle"
                          fill={isVar ? '#F43F5E' : '#64748B'}
                          fontSize={8.5}
                          className="font-genomic"
                        >
                          {posItem.offset > 0 ? `+${posItem.offset}` : posItem.offset}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
              </div>
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-y-0 right-0 w-8 rounded-r-lg bg-gradient-to-l from-[#0B1120]/80 to-transparent lg:hidden"
              />
            </div>
          </div>

          {/* Bottom Split: TF Motif Hits (Left) + Perturbation Rescue Simulator (Right) */}
          <div className="grid gap-5 lg:grid-cols-12">
            {/* TF Motif Hits */}
            <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-5">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-amber-400" />
                  <h3 className="text-sm font-semibold text-slate-100">
                    轉錄因子 Motif 結合變化 (TF Binding Shifts)
                  </h3>
                </div>
                <span className="font-genomic text-xs text-slate-400">{motifHits.length} Hits</span>
              </div>

              <div className="space-y-2.5">
                {motifHits.map((m, idx) => {
                  const isGain = m.effect === 'gain' || m.effect === 'strengthened';
                  return (
                    <div
                      key={`${m.motif_name}-${idx}`}
                      className="rounded-lg border border-slate-800 bg-slate-900/70 p-3"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <span className="font-genomic text-sm font-bold text-slate-100">
                            {m.motif_name}
                          </span>
                          <span className="ml-2 text-xs text-slate-400">({m.tf_family})</span>
                        </div>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold uppercase ${
                            isGain
                              ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                              : 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {m.effect}
                        </span>
                      </div>

                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-genomic text-xs text-slate-300">
                        <span>
                          Motif: <strong className="text-cyan-300">{m.consensus_seq}</strong> (offset{' '}
                          {m.start_offset}..{m.end_offset})
                        </span>
                        <span>
                          Ref {m.ref_binding_score.toFixed(2)} → Alt {m.alt_binding_score.toFixed(2)} (
                          <span className={m.delta_binding >= 0 ? 'text-emerald-300' : 'text-rose-300'}>
                            {m.delta_binding >= 0 ? '+' : ''}
                            {m.delta_binding.toFixed(2)}
                          </span>
                          )
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Perturbation Rescue Result & Off-Target Safety */}
            {perturb && (
              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-7">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Scissors className="h-4 w-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-slate-100">
                      治療干預模擬：{perturb.intervention_type} 救援效率與脫靶評估
                    </h3>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-0.5 font-genomic text-xs font-bold text-emerald-300">
                      Rescue: {perturb.rescue_efficiency_pct.toFixed(1)}%
                    </span>
                    <span className="rounded-full border border-cyan-500/40 bg-cyan-500/15 px-3 py-0.5 font-genomic text-xs font-bold text-cyan-300">
                      Specificity: {(perturb.specificity_index * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                {/* 3-Bar Comparison: Disease Baseline vs Post-Intervention vs Healthy Reference */}
                <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-4">
                  {[
                    {
                      label: '疾病風險基準 (Disease Baseline)',
                      value: perturb.baseline_disease_expr,
                      color: 'bg-rose-500',
                      text: 'text-rose-300',
                    },
                    {
                      label: `干預後表達 (Post-${perturb.intervention_type})`,
                      value: perturb.perturbed_expr,
                      color: 'bg-emerald-400',
                      text: 'text-emerald-300',
                    },
                    {
                      label: '健康對偶基準 (Healthy Reference)',
                      value: perturb.healthy_ref_expr,
                      color: 'bg-cyan-400',
                      text: 'text-cyan-300',
                    },
                  ].map((bar) => {
                    const maxVal = Math.max(
                      1,
                      perturb.baseline_disease_expr,
                      perturb.perturbed_expr,
                      perturb.healthy_ref_expr
                    );
                    const pct = Math.min(100, Math.max(5, (bar.value / maxVal) * 100));
                    return (
                      <div key={bar.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-slate-300">{bar.label}</span>
                          <span className={`font-genomic font-bold ${bar.text}`}>
                            {bar.value.toFixed(2)} CPM
                          </span>
                        </div>
                        <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${bar.color}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <p className="mt-3 rounded-lg border border-slate-800/80 bg-slate-900/50 p-3 text-xs leading-relaxed text-slate-300">
                  <Zap className="mr-1.5 inline h-3.5 w-3.5 text-amber-400" />
                  {perturb.interpretation}
                </p>

                {/* Off-Target Genes Table */}
                <div className="mt-3">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                    <ShieldCheck className="h-4 w-4 text-cyan-400" />
                    <span>鄰近基因順式脫靶風險指標 (Cis Off-Target Genes)</span>
                  </div>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {perturb.off_target_genes.map((ot) => (
                      <div
                        key={ot.ensembl_id || ot.symbol}
                        className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs"
                      >
                        <div>
                          <span className="font-genomic font-bold text-slate-100">{ot.symbol}</span>
                          <span className="ml-2 font-genomic text-[11px] text-slate-400">
                            {(ot.distance_bp / 1000).toFixed(1)} kb
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="font-genomic text-slate-300">
                            Δ {ot.delta_log2_fc >= 0 ? '+' : ''}
                            {ot.delta_log2_fc.toFixed(2)}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              ot.risk_level === 'High'
                                ? 'bg-rose-500/20 text-rose-300'
                                : ot.risk_level === 'Moderate'
                                  ? 'bg-amber-500/20 text-amber-300'
                                  : 'bg-emerald-500/20 text-emerald-300'
                            }`}
                          >
                            {ot.risk_level}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};
