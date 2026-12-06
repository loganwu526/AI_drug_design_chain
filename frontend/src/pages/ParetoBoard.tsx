import React, { useEffect, useRef, useState } from 'react';
import { Database, Play, ScatterChart, Trophy } from 'lucide-react';
import { queryLakehouseSql } from '../api/chainClient';
import type {
  ChainRunDetail,
  LakehouseQueryResult,
  ParetoCandidate,
} from '../types/chain';

interface ParetoBoardProps {
  run: ChainRunDetail;
}

const PRESET_SQL_QUERIES: Array<{ label: string; sql: string }> = [
  {
    label: 'Top 5 Pareto 前緣候選總表',
    sql: `SELECT mol_id, pareto_rank, mpo_score, binding_affinity_kcal, disease_reversal_score, aizynth_steps, ddi_weighted_risk_score
FROM v_pareto_frontier
ORDER BY pareto_rank ASC, mpo_score DESC
LIMIT 10;`,
  },
  {
    label: '健保慢性病 DDI 重大警報過濾',
    sql: `SELECT mol_id, enzyme_id, affected_drug_name_zh, severity, is_prodrug_conflict
FROM v_clinical_ddi_alerts
WHERE severity IN ('CONTRAINDICATED', 'MAJOR');`,
  },
  {
    label: '四大健康組織反篩選 LFC 稽核',
    sql: `SELECT cell_state_id, tissue, target_gene_lfc, healthy_shift_l2, casp3_lfc, safety_flag
FROM v_cell_perturbations
ORDER BY healthy_shift_l2 DESC;`,
  },
];

export const ParetoBoard: React.FC<ParetoBoardProps> = ({ run }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoveredCandidate, setHoveredCandidate] = useState<ParetoCandidate | null>(
    run.paretoCandidates[0] ?? null
  );
  const [sqlText, setSqlText] = useState(PRESET_SQL_QUERIES[0].sql);
  const [queryResult, setQueryResult] = useState<LakehouseQueryResult | null>(null);
  const [isQuerying, setIsQuerying] = useState(false);

  const runSql = async (sqlToRun: string) => {
    setIsQuerying(true);
    try {
      const res = await queryLakehouseSql(sqlToRun, run);
      setQueryResult(res);
    } finally {
      setIsQuerying(false);
    }
  };

  useEffect(() => {
    void runSql(PRESET_SQL_QUERIES[0].sql);
  }, [run.runId]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 640;
    const height = canvas.clientHeight || 340;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear dark scientific canvas
    ctx.fillStyle = '#070d19';
    ctx.fillRect(0, 0, width, height);

    const pad = { top: 28, right: 28, bottom: 44, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    // Grid lines
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.45)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const gx = pad.left + (plotW * i) / 4;
      const gy = pad.top + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, pad.top);
      ctx.lineTo(gx, pad.top + plotH);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pad.left, gy);
      ctx.lineTo(pad.left + plotW, gy);
      ctx.stroke();
    }

    // Axes labels
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('結合親和力 (-ΔG kcal/mol，越右越強)', pad.left + plotW / 2, height - 12);

    ctx.save();
    ctx.translate(16, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('CellGemma 表型逆轉分數', 0, 0);
    ctx.restore();

    const minAff = 9.0;
    const maxAff = 12.2;
    const minRev = 0.7;
    const maxRev = 1.0;

    // Tick values
    ctx.fillStyle = '#64748b';
    ctx.font = '10px JetBrains Mono, monospace';
    for (let i = 0; i <= 4; i += 1) {
      const valX = minAff + ((maxAff - minAff) * i) / 4;
      ctx.textAlign = 'center';
      ctx.fillText(valX.toFixed(1), pad.left + (plotW * i) / 4, pad.top + plotH + 16);

      const valY = maxRev - ((maxRev - minRev) * i) / 4;
      ctx.textAlign = 'right';
      ctx.fillText(valY.toFixed(2), pad.left - 8, pad.top + (plotH * i) / 4 + 3);
    }

    // Plot Pareto Rank 1 connecting frontier line
    const rank1 = run.paretoCandidates
      .filter((c) => c.paretoRank === 1)
      .sort((a, b) => Math.abs(a.bindingAffinityKcal) - Math.abs(b.bindingAffinityKcal));

    const toXY = (c: ParetoCandidate) => {
      const aff = Math.abs(c.bindingAffinityKcal);
      const x = pad.left + ((aff - minAff) / (maxAff - minAff)) * plotW;
      const y = pad.top + ((maxRev - c.diseaseReversalScore) / (maxRev - minRev)) * plotH;
      return {
        x: Math.max(pad.left + 12, Math.min(pad.left + plotW - 12, x)),
        y: Math.max(pad.top + 12, Math.min(pad.top + plotH - 12, y)),
      };
    };

    if (rank1.length > 1) {
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.5)';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      rank1.forEach((c, idx) => {
        const pt = toXY(c);
        if (idx === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Draw bubbles (size = DDI safety freedom)
    run.paretoCandidates.forEach((c) => {
      const { x, y } = toXY(c);
      const radius = 8 + c.ddiSafetyFreedom * 14;
      const isSelected = hoveredCandidate?.molId === c.molId;

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      if (c.paretoRank === 1) {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.35)';
        ctx.strokeStyle = '#34d399';
      } else if (c.paretoRank === 2) {
        ctx.fillStyle = 'rgba(34, 211, 238, 0.25)';
        ctx.strokeStyle = '#22d3ee';
      } else {
        ctx.fillStyle = 'rgba(244, 63, 94, 0.25)';
        ctx.strokeStyle = '#fb7185';
      }
      ctx.lineWidth = isSelected ? 3 : 1.5;
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      ctx.font = '600 10px JetBrains Mono, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(c.molId, x, y - radius - 5);
    });
  }, [run.paretoCandidates, hoveredCandidate]);

  const handleCanvasMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    const pad = { top: 28, right: 28, bottom: 44, left: 56 };
    const plotW = rect.width - pad.left - pad.right;
    const plotH = rect.height - pad.top - pad.bottom;

    let closest: ParetoCandidate | null = null;
    let minDist = 36;
    for (const c of run.paretoCandidates) {
      const x = pad.left + ((Math.abs(c.bindingAffinityKcal) - 9.0) / 3.2) * plotW;
      const y = pad.top + ((1.0 - c.diseaseReversalScore) / 0.3) * plotH;
      const dist = Math.hypot(mx - x, my - y);
      if (dist < minDist) {
        minDist = dist;
        closest = c;
      }
    }
    if (closest) {
      setHoveredCandidate(closest);
    }
  };

  return (
    <div className="space-y-6">
      <section className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h1 className="flex items-center gap-2 text-base font-bold text-white">
                <ScatterChart className="h-5 w-5 text-cyan-400" />
                5 維帕累托前緣互動散點圖 (Pareto Frontier Explorer)
              </h1>
              <p className="mt-0.5 text-xs text-slate-400">
                X 軸：結合親和力 (-ΔG kcal/mol) · Y 軸：表型逆轉分數 · 氣泡半徑：DDI 安全自由度
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="flex items-center gap-1 text-emerald-300">
                <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" /> Rank 1
              </span>
              <span className="flex items-center gap-1 text-cyan-300">
                <span className="h-2.5 w-2.5 rounded-full bg-cyan-400" /> Rank 2
              </span>
              <span className="flex items-center gap-1 text-rose-300">
                <span className="h-2.5 w-2.5 rounded-full bg-rose-400" /> High DDI Risk
              </span>
            </div>
          </div>

          <canvas
            ref={canvasRef}
            onMouseMove={handleCanvasMove}
            className="h-[340px] w-full cursor-crosshair rounded-xl border border-slate-800"
          />
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5 lg:col-span-5">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <Trophy className="h-4 w-4 text-amber-400" />
            選中候選分子 5 維指標詳解
          </h2>
          {hoveredCandidate ? (
            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/80 p-3">
                <div>
                  <div className="font-mono text-sm font-bold text-cyan-300">
                    {hoveredCandidate.molId}
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[10px] text-slate-400 max-w-[260px]">
                    {hoveredCandidate.smiles}
                  </div>
                </div>
                <span className="rounded-lg bg-emerald-500/20 px-2.5 py-1 font-mono text-xs font-bold text-emerald-300">
                  Pareto Rank #{hoveredCandidate.paretoRank}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">Boltz-2 / FEP 親和力</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {hoveredCandidate.bindingAffinityKcal.toFixed(1)} kcal/mol
                  </div>
                </div>
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">CellGemma 表型逆轉</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-cyan-300">
                    {(hoveredCandidate.diseaseReversalScore * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">ADMET 綜合安全分</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-emerald-300">
                    {hoveredCandidate.admetSafetyScore.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">SA / AiZynthFinder</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    SA {hoveredCandidate.saScore.toFixed(1)} · {hoveredCandidate.aizynthSteps} 步
                  </div>
                </div>
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">DDI 風險加權分數</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-amber-300">
                    {hoveredCandidate.ddiWeightedRiskScore.toFixed(1)} (自由度{' '}
                    {(hoveredCandidate.ddiSafetyFreedom * 100).toFixed(0)}%)
                  </div>
                </div>
                <div className="rounded-lg bg-slate-900/70 p-2.5">
                  <div className="text-slate-400">綜合 MPO / Crowding</div>
                  <div className="mt-0.5 font-mono text-sm font-bold text-white">
                    {hoveredCandidate.mpoScore.toFixed(2)} / {hoveredCandidate.crowdingDistance.toFixed(2)}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <p className="mt-4 text-xs text-slate-400">將滑鼠移至散點圖氣泡上檢視詳情。</p>
          )}
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <h2 className="mb-3 text-sm font-bold text-white">
          5 維非支配帕累托前緣排序表 (Non-Dominated Pareto Ranking)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Mol ID</th>
                <th className="py-2 pr-4">Pareto Rank</th>
                <th className="py-2 pr-4">MPO Score</th>
                <th className="py-2 pr-4">親和力 (kcal/mol)</th>
                <th className="py-2 pr-4">表型逆轉</th>
                <th className="py-2 pr-4">ADMET 安全</th>
                <th className="py-2 pr-4">逆合成 (SA / 步數)</th>
                <th className="py-2 pr-4">DDI 風險分</th>
                <th className="py-2">提名狀態</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {run.paretoCandidates.map((c) => (
                <tr
                  key={c.molId}
                  onMouseEnter={() => setHoveredCandidate(c)}
                  className="cursor-pointer hover:bg-slate-900/50"
                >
                  <td className="py-2.5 pr-4 font-mono font-bold text-cyan-300">{c.molId}</td>
                  <td className="py-2.5 pr-4 font-mono">#{c.paretoRank}</td>
                  <td className="py-2.5 pr-4 font-mono font-semibold text-white">
                    {c.mpoScore.toFixed(2)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono">{c.bindingAffinityKcal.toFixed(1)}</td>
                  <td className="py-2.5 pr-4 font-mono">
                    {(c.diseaseReversalScore * 100).toFixed(0)}%
                  </td>
                  <td className="py-2.5 pr-4 font-mono">{c.admetSafetyScore.toFixed(2)}</td>
                  <td className="py-2.5 pr-4 font-mono">
                    {c.saScore.toFixed(1)} / {c.aizynthSteps} steps
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-amber-300">
                    {c.ddiWeightedRiskScore.toFixed(1)}
                  </td>
                  <td className="py-2.5">
                    {c.isFinalNominated ? (
                      <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                        NOMINATED LEAD
                      </span>
                    ) : c.counterScreenPassed ? (
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                        CANDIDATE
                      </span>
                    ) : (
                      <span className="rounded-full bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] text-rose-300">
                        PENALIZED
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-bold text-white">
              <Database className="h-4 w-4 text-cyan-400" />
              DuckDB 聯邦 SQL 查詢預覽框 (Federated Parquet Lakehouse)
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              對接 <span className="font-mono text-cyan-300">POST /api/chain/lakehouse/query</span>，支援零拷貝唯讀 SELECT / WITH 跨模態分析。
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {PRESET_SQL_QUERIES.map((q) => (
              <button
                key={q.label}
                type="button"
                onClick={() => {
                  setSqlText(q.sql);
                  void runSql(q.sql);
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
              >
                {q.label}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          <textarea
            value={sqlText}
            onChange={(e) => setSqlText(e.target.value)}
            rows={4}
            className="w-full rounded-xl border border-slate-700 bg-[#070c17] p-3 font-mono text-xs text-cyan-200 focus:border-cyan-400 focus:outline-none"
          />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-mono text-[11px] text-slate-400">
              {queryResult
                ? `來源: ${queryResult.source} · ${queryResult.rowCount} 筆 · ${queryResult.elapsedMs} ms`
                : '準備就緒'}
            </div>
            <button
              type="button"
              disabled={isQuerying}
              onClick={() => void runSql(sqlText)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-4 py-1.5 text-xs font-bold text-slate-950 hover:brightness-110 disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {isQuerying ? '查詢執行中...' : '執行唯讀 SQL'}
            </button>
          </div>

          {queryResult && queryResult.rows.length > 0 && (
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#080d18]">
              <table className="w-full text-left font-mono text-[11px]">
                <thead>
                  <tr className="border-b border-slate-800 bg-slate-900/70 text-slate-400">
                    {queryResult.columns.map((col) => (
                      <th key={col} className="px-3 py-2">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {queryResult.rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-900/40">
                      {queryResult.columns.map((col) => (
                        <td key={col} className="px-3 py-2 text-slate-200">
                          {String(row[col] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
