import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Box, ExternalLink, RotateCw, Layers, Loader2, Maximize2, Focus, AlertTriangle } from 'lucide-react';
import type { GLViewer } from '3dmol';
import { apiClient, isAbortError } from '../services/apiClient';
import { parseResidueRange, parseResidueSelection } from '../utils/residueParser';
import type { TargetStructureMetadata } from '../types/api';

export { parseResidueRange, parseResidueSelection };

interface ProteinStructure3DProps {
  geneSymbol: string;
  onMetadataLoaded?: (meta: TargetStructureMetadata | null) => void;
}

interface CaPoint {
  x: number;
  y: number;
  z: number;
  b: number;
}

interface HighlightSelection {
  id: string;
  label: string;
  chain?: string;
  residues: number[];
}

function parseCaAtoms(pdbText: string): CaPoint[] {
  const pts: CaPoint[] = [];
  for (const line of pdbText.split('\n')) {
    if (line.startsWith('ATOM') && line.slice(12, 16).trim() === 'CA') {
      const x = parseFloat(line.slice(30, 38));
      const y = parseFloat(line.slice(38, 46));
      const z = parseFloat(line.slice(46, 54));
      const b = parseFloat(line.slice(60, 66)) || 75;
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        pts.push({ x, y, z, b });
      }
    }
  }
  return pts;
}

const plddtColorFunc = (atom: { b?: number }) => {
  const b = atom.b ?? 75;
  if (b >= 90) return '#2563EB';
  if (b >= 70) return '#06B6D4';
  if (b >= 50) return '#F59E0B';
  return '#F43F5E';
};

export const ProteinStructure3D: React.FC<ProteinStructure3DProps> = ({
  geneSymbol,
  onMetadataLoaded,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<GLViewer | null>(null);
  const molModuleRef = useRef<typeof import('3dmol') | null>(null);

  const [meta, setMeta] = useState<TargetStructureMetadata | null>(null);
  const [pdbText, setPdbText] = useState<string>('');
  const [pdbSource, setPdbSource] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [engineLoading, setEngineLoading] = useState(false);
  const [webglReady, setWebglReady] = useState(false);
  const [styleMode, setStyleMode] = useState<'cartoon' | 'surface'>('cartoon');
  const [spinning, setSpinning] = useState(true);
  const [selectedRegion, setSelectedRegion] = useState<HighlightSelection | null>(null);

  // Fetch structure metadata & PDB with AbortController
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setSelectedRegion(null);

    Promise.all([
      apiClient.getTargetStructure(geneSymbol, controller.signal).catch((err) => {
        if (isAbortError(err)) throw err;
        return null;
      }),
      apiClient.getTargetStructurePdb(geneSymbol, controller.signal).catch((err) => {
        if (isAbortError(err)) throw err;
        return null;
      }),
    ])
      .then(([m, p]) => {
        if (controller.signal.aborted) return;
        setMeta(m);
        onMetadataLoaded?.(m);
        if (p) {
          setPdbText(p.pdb_text);
          setPdbSource(p.source);
        } else {
          setPdbText('');
        }
      })
      .catch((err) => {
        if (!isAbortError(err)) {
          setPdbText('');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });

    return () => {
      controller.abort();
    };
  }, [geneSymbol, onMetadataLoaded]);

  // Apply styles & pocket highlight on the single reused GLViewer instance
  const applyViewerStyles = useCallback(
    (
      viewer: GLViewer,
      mol: typeof import('3dmol'),
      mode: 'cartoon' | 'surface',
      highlight: HighlightSelection | null,
      zoomToSelection: boolean
    ) => {
      viewer.removeAllSurfaces();
      viewer.setStyle(
        {},
        {
          cartoon: {
            colorfunc: plddtColorFunc,
            opacity: highlight ? 0.65 : 1.0,
          },
        }
      );

      if (mode === 'surface' && mol.SurfaceType) {
        viewer.addSurface(mol.SurfaceType.VDW, {
          opacity: 0.68,
          color: '#38BDF8',
        });
      }

      if (highlight && highlight.residues.length > 0) {
        const sel: Record<string, unknown> = { resi: highlight.residues };
        if (highlight.chain) sel.chain = highlight.chain;
        viewer.addStyle(sel, {
          stick: { color: '#F59E0B', radius: 0.24 },
          cartoon: { color: '#FBBF24' },
        });
        if (mol.SurfaceType) {
          viewer.addSurface(
            mol.SurfaceType.VDW,
            { opacity: 0.45, color: '#F59E0B' },
            sel
          );
        }
        if (zoomToSelection) {
          viewer.zoomTo(sel, 450);
        }
      } else if (zoomToSelection) {
        viewer.zoomTo({}, 350);
      }

      viewer.render();
    },
    []
  );

  // Initialize single GLViewer instance per PDB load using bundled dynamic import('3dmol')
  useEffect(() => {
    let cancelled = false;
    if (!pdbText || !containerRef.current) return;

    setEngineLoading(true);
    import('3dmol')
      .then((mol) => {
        if (cancelled || !containerRef.current) return;
        molModuleRef.current = mol;

        try {
          if (!viewerRef.current) {
            containerRef.current.innerHTML = '';
            viewerRef.current = mol.createViewer(containerRef.current, {
              backgroundColor: '#070D19',
            });
          } else {
            viewerRef.current.clear();
          }

          const viewer = viewerRef.current;
          viewer.addModel(pdbText, 'pdb');
          applyViewerStyles(viewer, mol, styleMode, null, true);
          viewer.spin(spinning ? 'y' : false);
          setWebglReady(true);
        } catch {
          setWebglReady(false);
        }
      })
      .catch(() => {
        if (!cancelled) setWebglReady(false);
      })
      .finally(() => {
        if (!cancelled) setEngineLoading(false);
      });

    return () => {
      cancelled = true;
    };
    // Only reload model when pdbText changes; style/spin/highlight update in-place below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pdbText]);

  // Update styleMode & pocket/domain highlight in-place without recreating WebGL context
  useEffect(() => {
    const viewer = viewerRef.current;
    const mol = molModuleRef.current;
    if (!viewer || !mol || !webglReady) return;
    applyViewerStyles(viewer, mol, styleMode, selectedRegion, true);
  }, [styleMode, selectedRegion, webglReady, applyViewerStyles]);

  // Toggle spinning in-place without recreating WebGL context
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !webglReady) return;
    viewer.spin(spinning ? 'y' : false);
    viewer.render();
  }, [spinning, webglReady]);

  // Cleanup WebGL resources on unmount
  useEffect(() => {
    return () => {
      if (viewerRef.current) {
        try {
          viewerRef.current.spin(false);
          viewerRef.current.removeAllSurfaces();
          viewerRef.current.clear();
          viewerRef.current.destroy?.();
        } catch {
          // Ignore cleanup errors
        }
        viewerRef.current = null;
      }
    };
  }, []);

  const handleResetView = () => {
    setSelectedRegion(null);
    const viewer = viewerRef.current;
    const mol = molModuleRef.current;
    if (viewer && mol && webglReady) {
      applyViewerStyles(viewer, mol, styleMode, null, true);
    }
  };

  const fallbackSvgPath = useMemo(() => {
    const pts = parseCaAtoms(pdbText);
    if (pts.length === 0) return [];
    const step = Math.max(1, Math.floor(pts.length / 110));
    const sampled = pts.filter((_, i) => i % step === 0);
    const xs = sampled.map((p) => p.x);
    const ys = sampled.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    return sampled.map((p) => ({
      sx: 24 + ((p.x - minX) / Math.max(0.01, maxX - minX)) * 312,
      sy: 24 + ((p.y - minY) / Math.max(0.01, maxY - minY)) * 172,
      b: p.b,
    }));
  }, [pdbText]);

  return (
    <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Box className="h-4 w-4 text-cyan-400" />
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              AlphaFold 3D 靶點結構與口袋視圖 ({geneSymbol})
            </h3>
            <p className="text-[11px] text-slate-400">
              {meta
                ? `UniProt ${meta.uniprot_id} · ${meta.protein_name} (${meta.sequence_length} aa) · pLDDT ${meta.mean_plddt}`
                : '載入 AlphaFold DB 蛋白結構...'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!webglReady}
            onClick={() => setStyleMode((s) => (s === 'cartoon' ? 'surface' : 'cartoon'))}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45"
          >
            <Layers className="h-3 w-3 text-cyan-400" />
            <span>{styleMode === 'cartoon' ? 'Cartoon 絲帶' : 'Surface 口袋'}</span>
          </button>
          <button
            type="button"
            disabled={!webglReady}
            onClick={() => setSpinning((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] transition disabled:cursor-not-allowed disabled:opacity-45 ${
              spinning
                ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200'
                : 'border-slate-700 bg-slate-900 text-slate-400'
            }`}
          >
            <RotateCw className="h-3 w-3" />
            <span>自動旋轉</span>
          </button>
          <button
            type="button"
            disabled={!webglReady}
            onClick={handleResetView}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45"
            title="重置 3D 視角與口袋高亮"
          >
            <Maximize2 className="h-3 w-3 text-emerald-400" />
            <span>重置視角</span>
          </button>
          {meta && (
            <a
              href={meta.alphafold_page_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
            >
              <span>AlphaFold DB</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          )}
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        {/* 3D Viewport */}
        <div className="preserve-dark-media relative h-72 overflow-hidden rounded-xl border border-slate-800 bg-[#070D19] lg:col-span-7">
          {(loading || engineLoading) && (
            <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#070D19]/90 text-xs text-slate-300">
              <Loader2 className="h-6 w-6 animate-spin text-cyan-400" />
              <span className="mt-2">
                {loading
                  ? `正在下載 ${geneSymbol} AlphaFold PDB 結構...`
                  : '正在初始化 3Dmol WebGL 渲染引擎...'}
              </span>
            </div>
          )}

          <div ref={containerRef} className="h-full w-full" />

          {!loading && !engineLoading && !webglReady && fallbackSvgPath.length > 1 && (
            <>
              <div className="absolute left-2 top-2 z-10 inline-flex items-center gap-1.5 rounded-lg border border-amber-500/45 bg-slate-950/90 px-2.5 py-1 text-[10px] text-amber-300">
                <AlertTriangle className="h-3 w-3 shrink-0" />
                <span>WebGL 不可用 · 已降級為 2D Cα 骨架預覽</span>
              </div>
              <svg viewBox="0 0 360 220" className="absolute inset-0 h-full w-full">
              {fallbackSvgPath.slice(1).map((pt, idx) => {
                const prev = fallbackSvgPath[idx];
                const col =
                  pt.b >= 90
                    ? '#2563EB'
                    : pt.b >= 70
                      ? '#06B6D4'
                      : pt.b >= 50
                        ? '#F59E0B'
                        : '#F43F5E';
                return (
                  <line
                    key={idx}
                    x1={prev.sx}
                    y1={prev.sy}
                    x2={pt.sx}
                    y2={pt.sy}
                    stroke={col}
                    strokeWidth={3}
                    strokeLinecap="round"
                  />
                );
              })}
              </svg>
            </>
          )}

          {/* Active Highlight Indicator */}
          {selectedRegion && (
            <div className="absolute left-2 top-2 z-10 flex items-center gap-1.5 rounded-lg border border-amber-500/50 bg-slate-950/90 px-2.5 py-1 text-[11px] text-amber-300">
              <Focus className="h-3 w-3" />
              <span>已聚焦：{selectedRegion.label}</span>
            </div>
          )}

          {/* pLDDT Legend Overlay */}
          <div className="pointer-events-none absolute bottom-2 left-2 flex flex-wrap items-center gap-2 rounded-lg border border-slate-800/90 bg-slate-950/85 px-2.5 py-1 text-[10px] text-slate-300">
            <span className="font-semibold text-slate-400">pLDDT:</span>
            <span className="inline-flex items-center gap-1">
              <i className="h-2 w-2 rounded-full bg-blue-600" /> &gt;90
            </span>
            <span className="inline-flex items-center gap-1">
              <i className="h-2 w-2 rounded-full bg-cyan-500" /> 70-90
            </span>
            <span className="inline-flex items-center gap-1">
              <i className="h-2 w-2 rounded-full bg-amber-500" /> 50-70
            </span>
            <span className="text-slate-400">· {pdbSource || 'AlphaFold'}</span>
          </div>
        </div>

        {/* Interactive Domains & Pockets */}
        <div className="space-y-3 lg:col-span-5">
          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-300">結構口袋成藥潛力 (點擊聚焦 3D)</span>
              <span className="font-genomic font-bold text-cyan-300">
                {meta ? `${meta.pocket_druggability_score.toFixed(1)} / 100` : '—'}
              </span>
            </div>
            <div className="mt-2 space-y-1.5">
              {(meta?.domains ?? []).map((dom) => {
                const id = `domain:${dom.name}`;
                const isActive = selectedRegion?.id === id;
                return (
                  <button
                    key={dom.name}
                    type="button"
                    onClick={() => {
                      if (isActive) {
                        handleResetView();
                      } else {
                        setSelectedRegion({
                          id,
                          label: `${dom.name} (aa ${dom.start}-${dom.end})`,
                          residues: parseResidueRange(`${dom.start}-${dom.end}`),
                        });
                      }
                    }}
                    className={`w-full rounded border px-2.5 py-1.5 text-left text-[11px] transition ${
                      isActive
                        ? 'border-amber-400/70 bg-amber-500/15 ring-1 ring-amber-400/30'
                        : 'border-slate-800/80 bg-slate-900/70 hover:border-cyan-500/50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-200">{dom.name}</span>
                      <span className="font-genomic text-[10px] text-slate-400">
                        aa {dom.start}-{dom.end}
                      </span>
                    </div>
                    <div className="text-[10px] text-emerald-300">{dom.druggability}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <div className="mb-1.5 text-xs font-semibold text-slate-300">
              預測結合口袋 (點擊高亮殘基)
            </div>
            <div className="space-y-1.5">
              {(meta?.pockets ?? []).map((pk) => {
                const id = `pocket:${pk.pocket_id}`;
                const isActive = selectedRegion?.id === id;
                return (
                  <button
                    key={pk.pocket_id}
                    type="button"
                    onClick={() => {
                      if (isActive) {
                        handleResetView();
                      } else {
                        const parsed = parseResidueSelection(pk.residues);
                        setSelectedRegion({
                          id,
                          label: `${pk.pocket_id} (${pk.residues})`,
                          chain: parsed.chain,
                          residues: parsed.residues,
                        });
                      }
                    }}
                    className={`flex w-full items-start justify-between gap-2 rounded border px-2.5 py-1.5 text-left text-[11px] transition ${
                      isActive
                        ? 'border-amber-400/70 bg-amber-500/15 ring-1 ring-amber-400/30'
                        : 'border-slate-800/80 bg-slate-900/70 hover:border-amber-500/50'
                    }`}
                  >
                    <div>
                      <div className="font-semibold text-amber-300">
                        {pk.pocket_id} ({pk.residues})
                      </div>
                      <div className="text-[10px] text-slate-400">
                        {pk.type}
                        {typeof pk.mean_plddt === 'number' ? ` · pLDDT ${pk.mean_plddt.toFixed(1)}` : ''}
                      </div>
                    </div>
                    <span className="shrink-0 font-genomic text-[10px] text-slate-300">
                      {pk.volume_a3} Å³
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
