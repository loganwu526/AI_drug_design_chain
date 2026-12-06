import React, { useRef, useState } from 'react';
import {
  ShieldAlert,
  Pill,
  ExternalLink,
  CheckCircle2,
  Ban,
  Sparkles,
  HeartPulse,
  Brain,
  Activity,
  Loader2,
  AlertTriangle,
  Download,
  FileText,
  ChevronDown,
  ChevronUp,
  FlaskConical,
} from 'lucide-react';
import { exportSvgElement } from '../utils/exportSvg';
import type {
  CellGemmaPrefill,
  DruggabilityResponse,
  ModalityRecommendation,
  TargetStructureMetadata,
} from '../types/api';
import { ProteinStructure3D } from './ProteinStructure3D';

interface DruggabilityDashboardProps {
  data: DruggabilityResponse | null;
  loading: boolean;
  error: string | null;
  onStructureLoaded?: (meta: TargetStructureMetadata | null) => void;
  onExportHtmlBriefing?: () => void;
  onVerifyWithCellGemma?: (prefill: CellGemmaPrefill) => void;
}

const RADAR_AXES: Array<{
  key: keyof DruggabilityResponse['radar_scores'];
  label: string;
}> = [
  { key: 'genetic_causality', label: '遺傳因果 (Genetic)' },
  { key: 'cell_state_specificity', label: '細胞特異性 (Cell Spec)' },
  { key: 'small_molecule_tractability', label: '小分子成藥 (SM)' },
  { key: 'biologics_protac_tractability', label: '生物製劑/PROTAC' },
  { key: 'safety_margin', label: '安全窗口 (Safety)' },
  { key: 'clinical_precedence', label: '臨床先例 (Clinical)' },
];

function getPriorityStyle(priority: ModalityRecommendation['priority']) {
  if (priority === 'Primary') {
    return {
      badge: 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300',
      card: 'border-emerald-500/35 bg-emerald-500/5',
      icon: <CheckCircle2 className="h-4 w-4 text-emerald-400" />,
      zh: 'Primary 推薦',
    };
  }
  if (priority === 'Secondary') {
    return {
      badge: 'border-amber-500/50 bg-amber-500/15 text-amber-300',
      card: 'border-amber-500/30 bg-amber-500/5',
      icon: <Sparkles className="h-4 w-4 text-amber-400" />,
      zh: 'Secondary 備選',
    };
  }
  return {
    badge: 'border-rose-500/50 bg-rose-500/15 text-rose-300',
    card: 'border-rose-500/35 bg-rose-500/5 opacity-90',
    icon: <Ban className="h-4 w-4 text-rose-400" />,
    zh: 'Contraindicated 禁忌',
  };
}

function getOrganIcon(organ: string) {
  const lower = organ.toLowerCase();
  if (lower.includes('heart') || lower.includes('cardiac') || organ.includes('心')) {
    return <HeartPulse className="h-4 w-4 text-rose-400" />;
  }
  if (lower.includes('brain') || lower.includes('cns') || organ.includes('腦') || organ.includes('神經')) {
    return <Brain className="h-4 w-4 text-cyan-400" />;
  }
  return <Activity className="h-4 w-4 text-amber-400" />;
}

export const DruggabilityDashboard: React.FC<DruggabilityDashboardProps> = ({
  data,
  loading,
  error,
  onStructureLoaded,
  onExportHtmlBriefing,
  onVerifyWithCellGemma,
}) => {
  const radarSvgRef = useRef<SVGSVGElement | null>(null);
  const [showBreakdown, setShowBreakdown] = useState(false);
  if (loading && !data) {
    return (
      <div className="flex h-72 items-center justify-center rounded-xl border border-slate-800 bg-[#0F172A]">
        <div className="flex items-center gap-2 text-sm text-cyan-300">
          <Loader2 className="h-5 w-5 animate-spin" />
          <span>正在查詢 Open Targets / ChEMBL / Ensembl 成藥性與器官毒性資料...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
        <AlertTriangle className="h-5 w-5 shrink-0" />
        <span>{error}</span>
      </div>
    );
  }

  if (!data) return null;

  // 6-axis SVG Radar geometry
  const CX = 190;
  const CY = 165;
  const MAX_R = 104;
  const numAxes = RADAR_AXES.length;

  const axisPoints = RADAR_AXES.map((axis, idx) => {
    const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / numAxes;
    const val = Math.max(0, Math.min(100, data.radar_scores[axis.key] ?? 0));
    const r = (val / 100) * MAX_R;
    return {
      ...axis,
      val,
      angle,
      x: CX + r * Math.cos(angle),
      y: CY + r * Math.sin(angle),
      outerX: CX + MAX_R * Math.cos(angle),
      outerY: CY + MAX_R * Math.sin(angle),
      labelX: CX + (MAX_R + 28) * Math.cos(angle),
      labelY: CY + (MAX_R + 20) * Math.sin(angle),
    };
  });

  const polygonPoints = axisPoints.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');

  return (
    <div className="space-y-5">
      {/* Top Target Overview Strip */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-[#0F172A] p-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-genomic text-lg font-bold text-slate-100">{data.gene_symbol}</h2>
            <span className="font-genomic text-xs text-slate-400">{data.ensembl_id}</span>
            <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-xs text-slate-300">
              {data.protein_class}
            </span>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                data.direction === 'upregulation'
                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                  : 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
              }`}
            >
              致病方向: {data.direction === 'upregulation' ? '上調 Upregulation' : '下調 Downregulation'}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            {data.full_name} · 細胞背景: <span className="text-slate-200">{data.cell_state}</span>
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-center">
            <div className="text-[10px] uppercase tracking-wider text-emerald-300/80">
              綜合靶點優先級
            </div>
            <div className="font-genomic text-xl font-bold text-emerald-300">
              {data.overall_priority_score.toFixed(1)}
              <span className="text-xs font-normal text-slate-400"> / 100</span>
            </div>
          </div>

          <div className="flex flex-col gap-1 text-xs">
            {onExportHtmlBriefing && (
              <button
                type="button"
                onClick={onExportHtmlBriefing}
                className="mb-1 inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-200 hover:bg-emerald-500/25"
              >
                <FileText className="h-3 w-3" />
                <span>匯出立項簡報 (HTML/PDF)</span>
              </button>
            )}
            {onVerifyWithCellGemma && (
              <button
                type="button"
                onClick={() =>
                  onVerifyWithCellGemma({
                    cellStateId: data.cell_state,
                    perturbationType: 'crispr',
                    perturbationName: data.gene_symbol,
                    decoder: 'k562',
                    autoRun: true,
                  })
                }
                className="mb-1 inline-flex items-center gap-1 rounded-lg border border-fuchsia-500/40 bg-fuchsia-500/15 px-2.5 py-1 text-[11px] font-semibold text-fuchsia-200 hover:bg-fuchsia-500/25"
              >
                <FlaskConical className="h-3 w-3" />
                <span>CellGemma CRISPR 干預驗證 →</span>
              </button>
            )}
            <a
              href={data.external_links.open_targets}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-cyan-400 hover:underline"
            >
              <span>Open Targets</span>
              <ExternalLink className="h-3 w-3" />
            </a>
            <a
              href={data.external_links.chembl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-emerald-400 hover:underline"
            >
              <span>ChEMBL Target</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </div>

      {/* Main Split: Left (6-Axis Radar + Genetic Evidence) & Right (Direction -> Modality Decision Matrix) */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: 6-Axis Radar & Open Targets */}
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-100">
                六軸靶點成藥性雷達圖 (6-Axis Druggability Profile)
              </h3>
              <div className="inline-flex items-center gap-0.5 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10px]">
                <button
                  type="button"
                  onClick={() =>
                    void exportSvgElement(radarSvgRef.current, `${data.gene_symbol}_radar_6axis`, 'svg')
                  }
                  className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                  title="匯出雷達圖 SVG"
                >
                  <Download className="h-3 w-3 text-cyan-400" />
                  <span>SVG</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    void exportSvgElement(radarSvgRef.current, `${data.gene_symbol}_radar_6axis`, 'png')
                  }
                  className="rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                  title="匯出雷達圖 PNG"
                >
                  PNG
                </button>
              </div>
            </div>

            <svg ref={radarSvgRef} viewBox="0 0 380 330" className="mt-2 w-full">
              {/* Concentric rings */}
              {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                const ringPts = axisPoints
                  .map((p) => {
                    const rx = CX + MAX_R * frac * Math.cos(p.angle);
                    const ry = CY + MAX_R * frac * Math.sin(p.angle);
                    return `${rx.toFixed(1)},${ry.toFixed(1)}`;
                  })
                  .join(' ');
                return (
                  <polygon
                    key={frac}
                    points={ringPts}
                    fill="none"
                    stroke="var(--svg-grid)"
                    strokeWidth={1}
                  />
                );
              })}

              {/* Radial axes */}
              {axisPoints.map((p) => (
                <line
                  key={p.key}
                  x1={CX}
                  y1={CY}
                  x2={p.outerX}
                  y2={p.outerY}
                  stroke="var(--svg-axis)"
                  strokeWidth={1}
                />
              ))}

              {/* Score polygon */}
              <polygon
                points={polygonPoints}
                fill="#06B6D4"
                fillOpacity={0.25}
                stroke="#0891B2"
                strokeWidth={2.2}
              />

              {/* Vertices + Labels */}
              {axisPoints.map((p) => (
                <g key={p.key}>
                  <circle cx={p.x} cy={p.y} r={4} fill="#10B981" stroke="var(--svg-bg)" strokeWidth={1.5} />
                  <text
                    x={p.labelX}
                    y={p.labelY}
                    textAnchor={
                      Math.abs(Math.cos(p.angle)) < 0.2
                        ? 'middle'
                        : Math.cos(p.angle) > 0
                          ? 'start'
                          : 'end'
                    }
                    fill="var(--svg-text-primary)"
                    fontSize={10}
                    fontWeight={600}
                  >
                    {p.label}
                  </text>
                  <text
                    x={p.labelX}
                    y={p.labelY + 12}
                    textAnchor={
                      Math.abs(Math.cos(p.angle)) < 0.2
                        ? 'middle'
                        : Math.cos(p.angle) > 0
                          ? 'start'
                          : 'end'
                    }
                    fill="var(--svg-text-accent)"
                    fontSize={10}
                    className="font-genomic font-bold"
                  >
                    {p.val.toFixed(0)}
                  </text>
                </g>
              ))}
            </svg>

            {/* Collapsible Score Breakdown & gnomAD Constraint */}
            {(data.score_breakdown ||
              data.genetic_evidence.gnomad_pli != null ||
              data.genetic_evidence.gnomad_loeuf != null) && (
              <div className="mt-2 border-t border-slate-800 pt-2.5">
                <button
                  type="button"
                  onClick={() => setShowBreakdown((v) => !v)}
                  className="flex w-full items-center justify-between text-[11px] font-semibold text-cyan-300 hover:underline"
                >
                  <span>
                    評分加權拆解 &amp; gnomAD 演化約束 (pLI / LOEUF)
                  </span>
                  {showBreakdown ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </button>
                {showBreakdown && (
                  <div className="mt-2 space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-[11px]">
                    {(data.genetic_evidence.gnomad_pli != null ||
                      data.genetic_evidence.gnomad_loeuf != null) && (
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-1.5 font-genomic">
                        <span className="text-slate-400">gnomAD Constraint:</span>
                        <div className="flex items-center gap-3">
                          {data.genetic_evidence.gnomad_pli != null && (
                            <span className="text-amber-300">
                              pLI: {Number(data.genetic_evidence.gnomad_pli).toFixed(3)}
                            </span>
                          )}
                          {data.genetic_evidence.gnomad_loeuf != null && (
                            <span className="text-cyan-300">
                              LOEUF: {Number(data.genetic_evidence.gnomad_loeuf).toFixed(3)}
                            </span>
                          )}
                        </div>
                      </div>
                    )}
                    {data.score_breakdown?.contributions && (
                      <div className="grid grid-cols-2 gap-1.5 font-genomic text-[10px]">
                        {Object.entries(data.score_breakdown.contributions).map(([k, v]) => (
                          <div key={k} className="flex justify-between rounded bg-slate-900/70 px-2 py-1">
                            <span className="truncate text-slate-400">{k}</span>
                            <span className="font-bold text-emerald-300">+{Number(v).toFixed(1)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                    {data.score_breakdown?.organ_safety && (
                      <div className="text-[10px] text-slate-400">
                        器官安全扣分: -{data.score_breakdown.organ_safety.penalty_applied ?? 0} ·
                        gnomAD 約束扣分: -{data.score_breakdown.organ_safety.gnomad_constraint_penalty ?? 0}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Open Targets Genetic Evidence Card */}
          <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                Open Targets &amp; GWAS 遺傳證據
              </h3>
              <span className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 font-genomic text-xs font-bold text-cyan-300">
                OT Score: {data.genetic_evidence.open_targets_score.toFixed(3)}
              </span>
            </div>
            <div className="space-y-2 text-xs">
              <div>
                <span className="text-slate-400">ClinVar / eQTL: </span>
                <span className="font-medium text-slate-200">
                  {data.genetic_evidence.clinvar_significance}
                </span>
              </div>
              {data.genetic_evidence.mendelian_evidence && (
                <div>
                  <span className="text-slate-400">Mendelian Evidence: </span>
                  <span className="text-slate-200">{data.genetic_evidence.mendelian_evidence}</span>
                </div>
              )}
              <div className="flex flex-wrap gap-1.5 pt-1">
                {data.genetic_evidence.gwas_traits.map((trait) => (
                  <span
                    key={trait}
                    className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300"
                  >
                    {trait}
                  </span>
                ))}
              </div>
              <div className="mt-2 border-t border-slate-800 pt-2 text-[11px] text-slate-500">
                Sources: {data.data_sources.open_targets} · {data.data_sources.chembl}
              </div>
            </div>
          </div>
        </div>

        {/* Right: Direction -> Modality Decision Matrix */}
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                「作用方向 → 藥物模態」決策矩陣 (Direction-Coupled Modality Matrix)
              </h3>
              <p className="text-xs text-slate-400">
                依據致病方向 ({data.direction}) 自動區分 Primary 推薦、Secondary 備選與 Contraindicated 禁忌模態
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {data.modality_recommendations.map((rec) => {
              const st = getPriorityStyle(rec.priority);
              return (
                <div key={rec.modality} className={`rounded-xl border p-3.5 transition ${st.card}`}>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {st.icon}
                      <span className="text-sm font-bold text-slate-100">{rec.modality}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${st.badge}`}>
                        {st.zh}
                      </span>
                      <span className="font-genomic text-xs font-bold text-slate-200">
                        Fit: {rec.fit_score.toFixed(0)}
                      </span>
                    </div>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-300">{rec.rationale}</p>
                  <div className="mt-2 font-genomic text-[11px] text-cyan-300">
                    Required Action: {rec.required_action}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Bottom: ChEMBL Compounds Table + 4-Organ Off-Target Safety Cards */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Known Compounds */}
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-7">
          <div className="mb-3 flex items-center gap-2">
            <Pill className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              ChEMBL 已知化合物與臨床階段 (Known Compounds &amp; Precedence)
            </h3>
          </div>

          {data.known_compounds.length === 0 ? (
            <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
              目前 ChEMBL 尚無核准小分子直接結合此蛋白結構域；建議參考上方 Primary 模態 (如 PROTAC / siRNA / CRISPRi)。
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <th className="py-2 pr-3">化合物 / ChEMBL ID</th>
                    <th className="py-2 pr-3">作用機制</th>
                    <th className="py-2 pr-3">Phase</th>
                    <th className="py-2 pr-3">pChEMBL</th>
                    <th className="py-2 pr-3">方向吻合</th>
                    {onVerifyWithCellGemma && <th className="py-2">細胞模擬</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80">
                  {data.known_compounds.map((c) => (
                    <tr key={`${c.chembl_id}-${c.name}`} className="hover:bg-slate-900/50">
                      <td className="py-2.5 pr-3">
                        <div className="font-semibold text-slate-100">{c.name}</div>
                        <div className="font-genomic text-[11px] text-cyan-400">{c.chembl_id}</div>
                      </td>
                      <td className="py-2.5 pr-3 text-slate-300">
                        <div>{c.mechanism}</div>
                        <div className="text-[11px] text-slate-500">{c.indication}</div>
                      </td>
                      <td className="py-2.5 pr-3 font-genomic font-bold text-amber-300">
                        Phase {c.max_phase}
                      </td>
                      <td className="py-2.5 pr-3 font-genomic text-slate-200">
                        {c.pchembl !== null ? c.pchembl.toFixed(1) : '—'}
                      </td>
                      <td className="py-2.5 pr-3">
                        {c.direction_match ? (
                          <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                            相符 Match
                          </span>
                        ) : (
                          <span className="rounded bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-300">
                            反向 Mismatch
                          </span>
                        )}
                      </td>
                      {onVerifyWithCellGemma && (
                        <td className="py-2.5">
                          <button
                            type="button"
                            onClick={() =>
                              onVerifyWithCellGemma({
                                cellStateId: data.cell_state,
                                perturbationType: 'small_molecule',
                                perturbationName: c.name,
                                decoder: 'tahoe',
                                autoRun: true,
                              })
                            }
                            className="inline-flex items-center gap-1 rounded border border-fuchsia-500/40 bg-fuchsia-500/10 px-2 py-0.5 text-[10px] font-semibold text-fuchsia-200 hover:bg-fuchsia-500/20"
                          >
                            <FlaskConical className="h-3 w-3" />
                            <span>CellGemma 模擬</span>
                          </button>
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* 4-Organ Off-Target Toxicity Cards */}
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              心 / 肝 / 腎 / 腦 脫靶毒性風險預警
            </h3>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-1">
            {data.organ_safety_profile.map((org) => {
              const riskCls =
                org.toxicity_risk === 'High'
                  ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                  : org.toxicity_risk === 'Moderate'
                    ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                    : 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300';
              return (
                <div
                  key={org.organ}
                  className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {getOrganIcon(org.organ)}
                      <span className="font-bold text-slate-100">{org.organ}</span>
                      <span className="text-[11px] text-slate-400">({org.cell_type})</span>
                    </div>
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${riskCls}`}>
                      {org.toxicity_risk} Risk
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-4 font-genomic text-[11px] text-slate-400">
                    <span>Expr: {org.baseline_expression.toFixed(1)}</span>
                    <span>ATAC: {org.chromatin_accessibility.toFixed(2)}</span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-300">{org.notes}</p>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* AlphaFold 3D Protein Structure & Pocket Viewer */}
      <ProteinStructure3D geneSymbol={data.gene_symbol} onMetadataLoaded={onStructureLoaded} />
    </div>
  );
};
