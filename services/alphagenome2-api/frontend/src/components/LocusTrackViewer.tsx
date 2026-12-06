import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Layers, Info, Target, Sparkles, Eye, ZoomIn, RotateCcw, Lock, Download } from 'lucide-react';
import { clampGenomicDomain, computeZoomedDomain } from '../utils/locusZoom';
import { exportSvgElement } from '../utils/exportSvg';
import type { E2GLink, GeneInWindow, GenomicTracks, VariantPredictionResponse } from '../types/api';

interface LocusTrackViewerProps {
  prediction: VariantPredictionResponse;
}

const SVG_WIDTH = 1120;
const PAD_LEFT = 115;
const PAD_RIGHT = 28;
const PLOT_WIDTH = SVG_WIDTH - PAD_LEFT - PAD_RIGHT;
const ARC_TOP = 16;
const ARC_BASE_Y = 122;
const GENE_TRACK_Y = 136;
const TRACK_HEIGHT = 104;
const TRACK_GAP = 18;
const FIRST_TRACK_Y = 192;

function buildSmoothPath(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return '';
  if (points.length === 1) return `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const curr = points[i];
    const cx = (prev.x + curr.x) / 2;
    d += ` C ${cx.toFixed(1)} ${prev.y.toFixed(1)}, ${cx.toFixed(1)} ${curr.y.toFixed(1)}, ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
  }
  return d;
}

interface StaticLocusLayerProps {
  viewStart: number;
  viewEnd: number;
  positions: number[];
  tracks: GenomicTracks;
  genesInWindow: GeneInWindow[];
  e2gLinks: E2GLink[];
  variantPos: number;
  variantLabel: string;
  showArcs: boolean;
  showRef: boolean;
  showAlt: boolean;
  showDelta: boolean;
  hoverArcIdx: number | null;
  onHoverArc: (idx: number | null) => void;
  totalHeight: number;
}

const StaticLocusLayer = React.memo<StaticLocusLayerProps>(
  ({
    viewStart,
    viewEnd,
    positions,
    tracks,
    genesInWindow,
    e2gLinks,
    variantPos,
    variantLabel,
    showArcs,
    showRef,
    showAlt,
    showDelta,
    hoverArcIdx,
    onHoverArc,
    totalHeight,
  }) => {
    const viewSpan = Math.max(1, viewEnd - viewStart);
    const posToX = (pos: number): number => {
      const ratio = (pos - viewStart) / viewSpan;
      return PAD_LEFT + ratio * PLOT_WIDTH;
    };

    const variantX = posToX(variantPos);
    const trackConfigs = useMemo(
      () => [
        {
          key: 'rna_seq' as const,
          label: 'scRNA-seq',
          sublabel: '轉錄表達訊號 (CPM)',
          refColor: '#94A3B8',
          altColor: '#10B981',
          series: tracks.rna_seq,
        },
        {
          key: 'atac_seq' as const,
          label: 'scATAC-seq',
          sublabel: '染色質開放度 (Accessibility)',
          refColor: '#94A3B8',
          altColor: '#22D3EE',
          series: tracks.atac_seq,
        },
        {
          key: 'h3k27ac' as const,
          label: 'H3K27ac ChIP',
          sublabel: '活性增強子組蛋白修飾',
          refColor: '#94A3B8',
          altColor: '#F59E0B',
          series: tracks.h3k27ac,
        },
      ],
      [tracks]
    );

    // Filter visible bin indices (include 1 neighbor outside bounds for continuous waveforms)
    const visibleIndices = useMemo(() => {
      const idxs: number[] = [];
      for (let i = 0; i < positions.length; i++) {
        const p = positions[i];
        const prevP = i > 0 ? positions[i - 1] : p;
        const nextP = i < positions.length - 1 ? positions[i + 1] : p;
        if (nextP >= viewStart && prevP <= viewEnd) {
          idxs.push(i);
        }
      }
      return idxs;
    }, [positions, viewStart, viewEnd]);

    return (
      <>
        <defs>
          <clipPath id="locus-plot-clip">
            <rect x={PAD_LEFT} y={0} width={PLOT_WIDTH} height={totalHeight} />
          </clipPath>
        </defs>

        {/* Background Vertical Coordinate Grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const x = PAD_LEFT + frac * PLOT_WIDTH;
          const coord = Math.round(viewStart + frac * viewSpan);
          return (
            <g key={frac}>
              <line
                x1={x}
                y1={ARC_TOP}
                x2={x}
                y2={totalHeight - 24}
                stroke="var(--svg-grid)"
                strokeWidth={1}
                strokeDasharray="3 4"
              />
              <text
                x={x}
                y={totalHeight - 8}
                textAnchor="middle"
                fill="var(--svg-text-muted)"
                fontSize={10}
                className="font-genomic"
              >
                {(coord / 1e6).toFixed(3)} Mb
              </text>
            </g>
          );
        })}

        {/* Track Label Column Divider */}
        <line
          x1={PAD_LEFT - 10}
          y1={ARC_TOP}
          x2={PAD_LEFT - 10}
          y2={totalHeight - 24}
          stroke="var(--svg-grid)"
          strokeWidth={1}
        />

        {/* E2G Arcs Header */}
        <text x={14} y={58} fill="var(--svg-text-primary)" fontSize={11} fontWeight={600}>
          E2G 調控弧線
        </text>
        <text x={14} y={74} fill="var(--svg-text-muted)" fontSize={9.5}>
          Enhancer-to-Gene
        </text>

        {/* E2G Bezier Arcs */}
        <g clipPath="url(#locus-plot-clip)">
          {showArcs &&
            e2gLinks.map((link, idx) => {
              const enhMid = (link.enhancer_start + link.enhancer_end) / 2;
              const x1 = posToX(enhMid);
              const x2 = posToX(link.gene_tss);
              const dist = Math.abs(x2 - x1);
              const arcHeight = Math.min(92, Math.max(24, dist * 0.36));
              const cpY = ARC_BASE_Y - arcHeight;
              const isGain = link.delta_score >= 0;
              const isHovered = hoverArcIdx === idx;
              const strokeColor = isGain ? '#10B981' : '#06B6D4';
              const strokeWidth =
                Math.min(4.5, Math.max(1.2, Math.abs(link.delta_score) * 5.5)) +
                (isHovered ? 1.5 : 0);

              return (
                <g
                  key={`${link.enhancer_start}-${link.gene_symbol}-${idx}`}
                  onPointerEnter={() => onHoverArc(idx)}
                  onPointerLeave={() => onHoverArc(null)}
                  className="cursor-pointer"
                >
                  <path
                    d={`M ${x1.toFixed(1)} ${ARC_BASE_Y} Q ${((x1 + x2) / 2).toFixed(1)} ${cpY.toFixed(1)}, ${x2.toFixed(1)} ${ARC_BASE_Y}`}
                    fill="none"
                    stroke={strokeColor}
                    strokeOpacity={isHovered ? 1 : 0.72}
                    strokeWidth={strokeWidth}
                  />
                  <circle cx={x1} cy={ARC_BASE_Y} r={3} fill={strokeColor} />
                  <circle cx={x2} cy={ARC_BASE_Y} r={3} fill="#F8FAFC" />
                </g>
              );
            })}
        </g>

        {/* Gene Exons & TSS Track */}
        <text x={14} y={GENE_TRACK_Y + 12} fill="var(--svg-text-primary)" fontSize={11} fontWeight={600}>
          基因與外顯子
        </text>
        <text x={14} y={GENE_TRACK_Y + 27} fill="var(--svg-text-muted)" fontSize={9.5}>
          hg38 TSS / Strand
        </text>

        <line
          x1={PAD_LEFT}
          y1={GENE_TRACK_Y + 14}
          x2={SVG_WIDTH - PAD_RIGHT}
          y2={GENE_TRACK_Y + 14}
          stroke="var(--svg-axis)"
          strokeWidth={1.5}
        />

        <g clipPath="url(#locus-plot-clip)">
          {genesInWindow.map((g) => {
            if (g.end < viewStart || g.start > viewEnd) return null;
            const gx1 = posToX(g.start);
            const gx2 = Math.max(gx1 + 10, posToX(g.end));
            const tssX = posToX(g.tss);
            const bodyColor = g.is_target ? '#22D3EE' : '#475569';
            const labelColor = g.is_target ? '#67E8F9' : '#94A3B8';
            const midX = Math.max(PAD_LEFT + 30, Math.min(SVG_WIDTH - PAD_RIGHT - 30, (gx1 + gx2) / 2));
            const span = gx2 - gx1;
            const exonCount = Math.max(2, Math.min(5, Math.floor(span / 26)));

            return (
              <g key={g.ensembl_id || g.symbol}>
                <line
                  x1={gx1}
                  y1={GENE_TRACK_Y + 14}
                  x2={gx2}
                  y2={GENE_TRACK_Y + 14}
                  stroke={bodyColor}
                  strokeWidth={2.5}
                />
                {Array.from({ length: exonCount }).map((_, eIdx) => {
                  const ex = gx1 + (eIdx / exonCount) * span;
                  const ew = Math.max(4, Math.min(10, span / (exonCount * 2.2)));
                  return (
                    <rect
                      key={eIdx}
                      x={ex}
                      y={GENE_TRACK_Y + 8}
                      width={ew}
                      height={12}
                      rx={1.5}
                      fill={bodyColor}
                    />
                  );
                })}
                <circle
                  cx={tssX}
                  cy={GENE_TRACK_Y + 14}
                  r={3.5}
                  fill={g.is_target ? '#10B981' : '#94A3B8'}
                />
                <text
                  x={midX}
                  y={GENE_TRACK_Y + 36}
                  textAnchor="middle"
                  fill={labelColor}
                  fontSize={g.is_target ? 11 : 9.5}
                  fontWeight={g.is_target ? 700 : 500}
                  className="font-genomic"
                >
                  {g.symbol} ({g.strand})
                </text>
              </g>
            );
          })}
        </g>

        {/* Three Multi-Modal Tracks */}
        {trackConfigs.map((cfg, tIdx) => {
          const topY = FIRST_TRACK_Y + tIdx * (TRACK_HEIGHT + TRACK_GAP);
          const signalAreaH = 66;
          const deltaBaseY = topY + signalAreaH + 22;
          const deltaMaxH = 16;

          const refVals = cfg.series.ref ?? [];
          const altVals = cfg.series.alt ?? [];
          const deltaVals = cfg.series.delta ?? [];

          const maxSig = Math.max(
            0.5,
            ...refVals.map((v) => Math.abs(v)),
            ...altVals.map((v) => Math.abs(v))
          );
          const maxDelta = Math.max(0.1, ...deltaVals.map((v) => Math.abs(v)));

          const refPts = visibleIndices.map((i) => ({
            x: posToX(positions[i]),
            y: topY + signalAreaH - ((refVals[i] ?? 0) / maxSig) * (signalAreaH - 8),
          }));
          const altPts = visibleIndices.map((i) => ({
            x: posToX(positions[i]),
            y: topY + signalAreaH - ((altVals[i] ?? 0) / maxSig) * (signalAreaH - 8),
          }));

          const refPath = buildSmoothPath(refPts);
          const altPath = buildSmoothPath(altPts);
          const altAreaPath =
            altPts.length > 0
              ? `${altPath} L ${altPts[altPts.length - 1].x.toFixed(1)} ${topY + signalAreaH} L ${altPts[0].x.toFixed(1)} ${topY + signalAreaH} Z`
              : '';

          const barWidth = Math.max(
            2,
            PLOT_WIDTH / Math.max(1, visibleIndices.length) - 1.5
          );

          return (
            <g key={cfg.key}>
              <rect
                x={PAD_LEFT}
                y={topY}
                width={PLOT_WIDTH}
                height={TRACK_HEIGHT}
                rx={4}
                fill="var(--svg-track-bg)"
                fillOpacity={0.75}
                stroke="var(--svg-grid)"
                strokeWidth={1}
              />

              <text x={14} y={topY + 22} fill="var(--svg-text-primary)" fontSize={11.5} fontWeight={600}>
                {cfg.label}
              </text>
              <text x={14} y={topY + 37} fill="var(--svg-text-muted)" fontSize={9.5}>
                {cfg.sublabel}
              </text>
              <text x={14} y={deltaBaseY + 4} fill="var(--svg-text-muted)" fontSize={9} className="font-genomic">
                Δ (Alt - Ref)
              </text>

              <line
                x1={PAD_LEFT}
                y1={topY + signalAreaH}
                x2={SVG_WIDTH - PAD_RIGHT}
                y2={topY + signalAreaH}
                stroke="var(--svg-grid)"
                strokeWidth={1}
              />

              <g clipPath="url(#locus-plot-clip)">
                {showAlt && altAreaPath && (
                  <path d={altAreaPath} fill={cfg.altColor} fillOpacity={0.14} />
                )}
                {showRef && refPath && (
                  <path
                    d={refPath}
                    fill="none"
                    stroke={cfg.refColor}
                    strokeWidth={1.6}
                    strokeDasharray="4 3"
                  />
                )}
                {showAlt && altPath && (
                  <path d={altPath} fill="none" stroke={cfg.altColor} strokeWidth={2.2} />
                )}

                {showDelta && (
                  <>
                    <line
                      x1={PAD_LEFT}
                      y1={deltaBaseY}
                      x2={SVG_WIDTH - PAD_RIGHT}
                      y2={deltaBaseY}
                      stroke="#334155"
                      strokeWidth={1}
                    />
                    {visibleIndices.map((i) => {
                      const dv = deltaVals[i] ?? 0;
                      const h = (Math.abs(dv) / maxDelta) * deltaMaxH;
                      const bx = posToX(positions[i]) - barWidth / 2;
                      const by = dv >= 0 ? deltaBaseY - h : deltaBaseY;
                      return (
                        <rect
                          key={i}
                          x={bx}
                          y={by}
                          width={barWidth}
                          height={Math.max(1, h)}
                          fill={dv >= 0 ? '#10B981' : '#F43F5E'}
                          fillOpacity={0.85}
                        />
                      );
                    })}
                  </>
                )}
              </g>
            </g>
          );
        })}

        {/* Risk Variant Vertical Red Line */}
        {variantPos >= viewStart && variantPos <= viewEnd && (
          <g>
            <line
              x1={variantX}
              y1={ARC_TOP}
              x2={variantX}
              y2={totalHeight - 24}
              stroke="#F43F5E"
              strokeWidth={1.8}
              strokeDasharray="5 3"
            />
            <rect
              x={Math.min(SVG_WIDTH - 134, Math.max(PAD_LEFT, variantX - 58))}
              y={2}
              width={116}
              height={18}
              rx={4}
              fill="#F43F5E"
            />
            <text
              x={Math.min(SVG_WIDTH - 76, Math.max(PAD_LEFT + 58, variantX))}
              y={14}
              textAnchor="middle"
              fill="#FFFFFF"
              fontSize={10}
              fontWeight={700}
              className="font-genomic"
            >
              {variantLabel}
            </text>
          </g>
        )}
      </>
    );
  }
);

StaticLocusLayer.displayName = 'StaticLocusLayer';

export const LocusTrackViewer: React.FC<LocusTrackViewerProps> = ({ prediction }) => {
  const { window: win, variant, target_gene, tracks, genes_in_window, e2g_links, summary } =
    prediction;
  const positions = tracks.positions ?? [];
  const winStart = win.start;
  const winEnd = win.end;
  const fullSpan = Math.max(1, winEnd - winStart);

  const [viewDomain, setViewDomain] = useState<[number, number]>([winStart, winEnd]);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [hoverArcIdx, setHoverArcIdx] = useState<number | null>(null);
  const [showRef, setShowRef] = useState(true);
  const [showAlt, setShowAlt] = useState(true);
  const [showDelta, setShowDelta] = useState(true);
  const [showArcs, setShowArcs] = useState(true);
  const [dragging, setDragging] = useState(false);
  const [wheelZoomLock, setWheelZoomLock] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragStartRef = useRef<{ clientX: number; start: number; end: number } | null>(null);
  const rafRef = useRef<number | null>(null);
  const domainRef = useRef<[number, number]>(viewDomain);
  domainRef.current = viewDomain;

  useEffect(() => {
    setViewDomain([winStart, winEnd]);
    setHoverIdx(null);
    setHoverArcIdx(null);
  }, [winStart, winEnd, variant.variant_id]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  // Native non-passive wheel listener so e.preventDefault() works without console warnings
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;

    const onNativeWheel = (e: WheelEvent) => {
      if (!wheelZoomLock && !e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      const scaleX = SVG_WIDTH / rect.width;
      const svgX = (e.clientX - rect.left) * scaleX;
      const rel = Math.max(0, Math.min(1, (svgX - PAD_LEFT) / PLOT_WIDTH));
      const factor = e.deltaY > 0 ? 1.25 : 0.78;
      const [curS, curE] = domainRef.current;
      setViewDomain(computeZoomedDomain(curS, curE, winStart, winEnd, rel, factor));
    };

    svg.addEventListener('wheel', onNativeWheel, { passive: false });
    return () => svg.removeEventListener('wheel', onNativeWheel);
  }, [wheelZoomLock, winStart, winEnd]);

  const [viewStart, viewEnd] = viewDomain;
  const viewSpan = Math.max(1, viewEnd - viewStart);
  const isZoomed = viewSpan < fullSpan - 500;

  const clampDomain = (start: number, end: number): [number, number] =>
    clampGenomicDomain(start, end, winStart, winEnd);

  const handleZoomPreset = (spanBp: number) => {
    if (spanBp >= fullSpan) {
      setViewDomain([winStart, winEnd]);
      return;
    }
    const half = Math.round(spanBp / 2);
    setViewDomain(clampDomain(variant.pos - half, variant.pos + half));
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!isZoomed) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    dragStartRef.current = { clientX: e.clientX, start: viewStart, end: viewEnd };
  };

  const handlePointerUp = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragging) {
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore if not captured
      }
      setDragging(false);
      dragStartRef.current = null;
    }
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (positions.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();

    if (dragging && dragStartRef.current) {
      const dxPx = e.clientX - dragStartRef.current.clientX;
      const bpPerPx = (dragStartRef.current.end - dragStartRef.current.start) / (rect.width * (PLOT_WIDTH / SVG_WIDTH));
      const shiftBp = -dxPx * bpPerPx;
      setViewDomain(
        clampDomain(dragStartRef.current.start + shiftBp, dragStartRef.current.end + shiftBp)
      );
      return;
    }

    const clientX = e.clientX;
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const scaleX = SVG_WIDTH / rect.width;
      const svgX = (clientX - rect.left) * scaleX;
      if (svgX < PAD_LEFT || svgX > SVG_WIDTH - PAD_RIGHT) {
        setHoverIdx(null);
        return;
      }
      const rel = (svgX - PAD_LEFT) / PLOT_WIDTH;
      const targetPos = viewStart + rel * viewSpan;
      // Find nearest bin index
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < positions.length; i++) {
        const d = Math.abs(positions[i] - targetPos);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      setHoverIdx(bestIdx);
    });
  };

  const TOTAL_HEIGHT = FIRST_TRACK_Y + 3 * (TRACK_HEIGHT + TRACK_GAP) + 32;
  const hoverPos = hoverIdx !== null ? positions[hoverIdx] : null;
  const hoverX =
    hoverPos !== null && hoverPos >= viewStart && hoverPos <= viewEnd
      ? PAD_LEFT + ((hoverPos - viewStart) / viewSpan) * PLOT_WIDTH
      : null;

  return (
    <div className="space-y-4">
      {/* Mechanism Summary Card */}
      <div className="grid gap-4 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="rounded-md border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-xs font-semibold text-cyan-300">
                {prediction.disease}
              </span>
              <h2 className="text-sm font-bold text-slate-100 sm:text-base">{prediction.title}</h2>
            </div>
            <span className="font-genomic text-xs text-slate-400">
              {win.chrom}:{(viewStart / 1e6).toFixed(3)}–{(viewEnd / 1e6).toFixed(3)} Mb (
              {(viewSpan / 1000).toFixed(0)} kb)
            </span>
          </div>
          <p className="mt-2 text-xs font-medium text-emerald-300">{summary.headline}</p>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">{summary.mechanism}</p>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-[#0F172A] p-4 lg:col-span-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                主要致病細胞與靶點基因
              </div>
              <div className="mt-1 flex items-center gap-2">
                <Target className="h-4 w-4 text-cyan-400" />
                <span className="font-genomic text-base font-bold text-slate-100">
                  {target_gene.symbol}
                </span>
                <span className="font-genomic text-xs text-slate-400">
                  {target_gene.ensembl_id}
                </span>
              </div>
            </div>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                target_gene.direction === 'upregulation'
                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                  : 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
              }`}
            >
              {target_gene.direction === 'upregulation' ? '上調 Upregulation' : '下調 Downregulation'}
            </span>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2 border-t border-slate-800 pt-2.5 text-xs">
            <div>
              <div className="text-[10px] text-slate-400">細胞狀態</div>
              <div
                className="truncate font-semibold text-slate-200"
                title={prediction.primary_cell_state.label}
              >
                {prediction.primary_cell_state.label}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-slate-400">表達變化 (log₂FC)</div>
              <div className="font-genomic font-bold text-emerald-300">
                {target_gene.log2_fc >= 0 ? '+' : ''}
                {target_gene.log2_fc.toFixed(2)}
              </div>
              {typeof prediction.sdk_measured_log2_fc === 'number' && (
                <div
                  className="font-genomic text-[10px] text-cyan-300"
                  title={prediction.sdk_fc_source ?? 'Official AlphaGenome SDK 實測值'}
                >
                  SDK: {prediction.sdk_measured_log2_fc >= 0 ? '+' : ''}
                  {prediction.sdk_measured_log2_fc.toFixed(2)}
                  {prediction.sdk_fc_source ? ` (${prediction.sdk_fc_source})` : ''}
                </div>
              )}
            </div>
            <div>
              <div className="text-[10px] text-slate-400">因果機率 (PIP)</div>
              <div className="font-genomic font-bold text-amber-300">
                {(target_gene.causal_prob * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Main 1Mb Track Browser Panel */}
      <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
        {/* Track Controls, Zoom Presets & Legend */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex flex-wrap items-center gap-2">
            <Layers className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              1Mb 多模態順式調控軌道瀏覽器 (Multi-Modal Locus &amp; E2G Arcs)
            </h3>
            <div className="ml-1 inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[11px]">
              <ZoomIn className="ml-1.5 h-3 w-3 text-slate-400" />
              {[
                { label: '1Mb', span: fullSpan },
                { label: '250kb', span: 250_000 },
                { label: '50kb', span: 50_000 },
              ].map((preset) => {
                const active = Math.abs(viewSpan - preset.span) < 5_000;
                return (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => handleZoomPreset(preset.span)}
                    className={`rounded px-2 py-0.5 font-genomic transition ${
                      active
                        ? 'bg-cyan-500/25 font-bold text-cyan-200'
                        : 'text-slate-300 hover:bg-slate-800'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
              {isZoomed && (
                <button
                  type="button"
                  onClick={() => handleZoomPreset(fullSpan)}
                  className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-amber-300 hover:bg-slate-800"
                  title="重置縮放範圍"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>重置</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setWheelZoomLock((v) => !v)}
                className={`inline-flex items-center gap-1 rounded px-2 py-0.5 transition ${
                  wheelZoomLock
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'text-slate-400 hover:bg-slate-800'
                }`}
                title="鎖定滑鼠滾輪縮放（或按住 Ctrl + 滾輪）"
              >
                <Lock className="h-3 w-3" />
                <span>滾輪縮放</span>
              </button>
            </div>
            <div className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() =>
                  void exportSvgElement(
                    svgRef.current,
                    `${target_gene.symbol}_locus_1mb`,
                    'svg'
                  )
                }
                className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                title="匯出出版級 SVG 向量圖"
              >
                <Download className="h-3 w-3 text-cyan-400" />
                <span>SVG</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  void exportSvgElement(
                    svgRef.current,
                    `${target_gene.symbol}_locus_1mb`,
                    'png'
                  )
                }
                className="rounded px-1.5 py-0.5 text-slate-300 hover:bg-slate-800"
                title="匯出 2× 高解析 PNG 圖檔"
              >
                PNG
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-300">
              <input
                type="checkbox"
                checked={showArcs}
                onChange={(e) => setShowArcs(e.target.checked)}
                className="accent-cyan-400"
              />
              <span>E2G 調控弧線</span>
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-300">
              <input
                type="checkbox"
                checked={showRef}
                onChange={(e) => setShowRef(e.target.checked)}
                className="accent-slate-400"
              />
              <span className="inline-block h-2 w-2 rounded-full bg-slate-400" />
              <span>Ref</span>
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-300">
              <input
                type="checkbox"
                checked={showAlt}
                onChange={(e) => setShowAlt(e.target.checked)}
                className="accent-emerald-400"
              />
              <span className="inline-block h-2 w-2 rounded-full bg-emerald-400" />
              <span>Alt</span>
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-300">
              <input
                type="checkbox"
                checked={showDelta}
                onChange={(e) => setShowDelta(e.target.checked)}
                className="accent-amber-400"
              />
              <span>Delta</span>
            </label>
            <span className="inline-flex items-center gap-1 font-genomic text-[11px] text-rose-400">
              <span className="inline-block h-2.5 w-0.5 bg-rose-500" />
              {variant.rsid ?? variant.variant_id}
            </span>
          </div>
        </div>

        {/* Live Hover Readout Strip */}
        <div className="mb-2 flex min-h-[34px] flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/90 bg-slate-950/80 px-3 py-1.5 text-xs">
          {hoverIdx !== null && hoverPos !== null ? (
            <>
              <div className="flex flex-wrap items-center gap-3 font-genomic">
                <span className="text-cyan-300">
                  游標座標: {win.chrom}:{hoverPos.toLocaleString()}
                </span>
                <span className="text-slate-500">|</span>
                <span className="text-emerald-300">
                  scRNA Ref {tracks.rna_seq.ref[hoverIdx]?.toFixed(2)} → Alt{' '}
                  {tracks.rna_seq.alt[hoverIdx]?.toFixed(2)} (Δ{' '}
                  {tracks.rna_seq.delta[hoverIdx] >= 0 ? '+' : ''}
                  {tracks.rna_seq.delta[hoverIdx]?.toFixed(2)})
                </span>
                <span className="hidden text-cyan-300 md:inline">
                  scATAC Δ {tracks.atac_seq.delta[hoverIdx] >= 0 ? '+' : ''}
                  {tracks.atac_seq.delta[hoverIdx]?.toFixed(2)}
                </span>
                <span className="hidden text-amber-300 lg:inline">
                  H3K27ac Δ {tracks.h3k27ac.delta[hoverIdx] >= 0 ? '+' : ''}
                  {tracks.h3k27ac.delta[hoverIdx]?.toFixed(2)}
                </span>
              </div>
              <span className="text-[11px] text-slate-400">
                Bin #{hoverIdx + 1} / {positions.length}
              </span>
            </>
          ) : hoverArcIdx !== null && e2g_links[hoverArcIdx] ? (
            <div className="flex flex-wrap items-center gap-3 font-genomic text-cyan-200">
              <Sparkles className="h-3.5 w-3.5 text-amber-400" />
              <span>
                E2G 調控環 ({e2g_links[hoverArcIdx].cell_state_id}): Enhancer{' '}
                {e2g_links[hoverArcIdx].enhancer_start.toLocaleString()}–
                {e2g_links[hoverArcIdx].enhancer_end.toLocaleString()} ➔{' '}
                {e2g_links[hoverArcIdx].gene_symbol} TSS
              </span>
              <span className="text-emerald-300">
                Ref {e2g_links[hoverArcIdx].ref_score.toFixed(2)} → Alt{' '}
                {e2g_links[hoverArcIdx].alt_score.toFixed(2)} (Δ{' '}
                {e2g_links[hoverArcIdx].delta_score >= 0 ? '+' : ''}
                {e2g_links[hoverArcIdx].delta_score.toFixed(2)})
              </span>
            </div>
          ) : (
            <div className="flex items-center gap-2 text-slate-400">
              <Eye className="h-3.5 w-3.5 text-slate-500" />
              <span>
                懸停軌道檢視精確 hg38 座標與 Ref/Alt 變化；支援按鈕/滾輪縮放{isZoomed ? '與左右拖曳平移' : ''}
              </span>
            </div>
          )}
        </div>

        {/* SVG Browser with horizontal scroll gradient hint on narrow screens */}
        <div className="relative">
          <div className="w-full overflow-x-auto">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${SVG_WIDTH} ${TOTAL_HEIGHT}`}
              className={`min-w-[820px] w-full select-none rounded-lg border border-slate-800/80 bg-[#0B1120] ${
                isZoomed ? (dragging ? 'cursor-grabbing' : 'cursor-grab') : 'cursor-crosshair'
              }`}
              onPointerDown={handlePointerDown}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              onPointerMove={handlePointerMove}
              onPointerLeave={() => {
                setHoverIdx(null);
                setHoverArcIdx(null);
              }}
            >
              <StaticLocusLayer
                viewStart={viewStart}
                viewEnd={viewEnd}
                positions={positions}
                tracks={tracks}
                genesInWindow={genes_in_window}
                e2gLinks={e2g_links}
                variantPos={variant.pos}
                variantLabel={`${variant.rsid ?? variant.variant_id} (${variant.ref}>${variant.alt})`}
                showArcs={showArcs}
                showRef={showRef}
                showAlt={showAlt}
                showDelta={showDelta}
                hoverArcIdx={hoverArcIdx}
                onHoverArc={setHoverArcIdx}
                totalHeight={TOTAL_HEIGHT}
              />

              {/* Lightweight Crosshair Overlay */}
              {hoverX !== null && (
                <line
                  x1={hoverX}
                  y1={ARC_TOP}
                  x2={hoverX}
                  y2={TOTAL_HEIGHT - 24}
                  stroke="#38BDF8"
                  strokeWidth={1.2}
                  strokeOpacity={0.85}
                  pointerEvents="none"
                />
              )}
            </svg>
          </div>
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 right-0 w-8 rounded-r-lg bg-gradient-to-l from-[#0B1120]/80 to-transparent lg:hidden"
          />
        </div>

        {/* Footer Recommendation Strip */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-900/60 px-3.5 py-2 text-xs">
          <div className="flex items-center gap-2 text-slate-300">
            <Info className="h-4 w-4 text-cyan-400" />
            <span>
              <strong className="text-slate-100">機轉建議 (Recommended Action):</strong>{' '}
              {summary.recommended_action}
            </span>
          </div>
          <span className="font-genomic text-slate-400">
            Confidence:{' '}
            <strong className="text-emerald-300">
              {typeof summary.confidence === 'number'
                ? `${(summary.confidence * 100).toFixed(1)}%`
                : String(summary.confidence)}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
};
