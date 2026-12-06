import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  HeartPulse,
  Pill,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { PipelineStepper } from '../components/PipelineStepper';
import type { ChainRunDetail } from '../types/chain';

interface RunDetailProps {
  run: ChainRunDetail;
  onApproveGate: (gateName: 'gate_modality_confirm' | 'gate_lead_nomination') => Promise<void>;
  isApproving: boolean;
}

export const RunDetail: React.FC<RunDetailProps> = ({
  run,
  onApproveGate,
  isApproving,
}) => {
  const modalityDone =
    run.stages.find((s) => s.id === 'gate_modality_confirm')?.status === 'completed';
  const leadDone =
    run.stages.find((s) => s.id === 'gate_lead_nomination')?.status === 'completed';

  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold text-white">
                {run.geneSymbol} 管線執行詳情
              </h1>
              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-cyan-300">
                {run.runId}
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              {run.diseaseContext} · Modality: <span className="font-mono text-slate-200">{run.modality}</span> · Ensembl:{' '}
              <span className="font-mono text-slate-200">{run.targetMetadata.ensemblId}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={isApproving || modalityDone}
              onClick={() => onApproveGate('gate_modality_confirm')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-bold transition ${
                modalityDone
                  ? 'border border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'bg-amber-500 text-slate-950 shadow-lg shadow-amber-500/20 hover:brightness-110'
              } disabled:cursor-not-allowed`}
            >
              <CheckCircle2 className="h-4 w-4" />
              {modalityDone
                ? 'gate_modality_confirm 已核准'
                : '一鍵核准 gate_modality_confirm'}
            </button>

            <button
              type="button"
              disabled={isApproving || !modalityDone || leadDone}
              onClick={() => onApproveGate('gate_lead_nomination')}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-bold transition ${
                leadDone
                  ? 'border border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : modalityDone
                    ? 'bg-cyan-400 text-slate-950 shadow-lg shadow-cyan-500/20 hover:brightness-110'
                    : 'border border-slate-700 bg-slate-800/60 text-slate-500'
              } disabled:cursor-not-allowed`}
            >
              <CheckCircle2 className="h-4 w-4" />
              {leadDone
                ? 'gate_lead_nomination 已核准'
                : '一鍵核准 gate_lead_nomination'}
            </button>
          </div>
        </div>

        <PipelineStepper stages={run.stages} />
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <HeartPulse className="h-4 w-4 text-rose-400" />
            4 大健康組織 CellGemma 反篩選表 (Healthy Tissue Counter-Screening)
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            Adapter 3 雙向閉環 · Heart / Liver / Kidney / CNS LFC 監測
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">健康器官 / 細胞狀態</th>
                <th className="py-2 pr-4">Cell State ID</th>
                <th className="py-2 pr-4 font-mono">Target LFC</th>
                <th className="py-2 pr-4 font-mono">Shift L2</th>
                <th className="py-2 pr-4 font-mono">CASP3 / DDIT3 LFC</th>
                <th className="py-2 pr-4">安全旗標</th>
                <th className="py-2">轉錄組判讀備註</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {run.healthyCounterScreen.map((row) => (
                <tr key={row.tissueId} className="hover:bg-slate-900/40">
                  <td className="py-2.5 pr-4 font-semibold text-white">{row.tissueZh}</td>
                  <td className="py-2.5 pr-4 font-mono text-cyan-300">{row.cellStateId}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-200">
                    {row.targetGeneLfc.toFixed(2)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-200">
                    {row.healthyShiftL2.toFixed(2)}
                  </td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">
                    +{row.casp3Lfc.toFixed(2)} / +{row.ddit3Lfc.toFixed(2)}
                  </td>
                  <td className="py-2.5 pr-4">
                    <span
                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[10px] font-bold ${
                        row.safetyFlag === 'SAFE'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : row.safetyFlag === 'CAUTION'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-rose-500/20 text-rose-300'
                      }`}
                    >
                      {row.safetyFlag === 'SAFE' ? (
                        <ShieldCheck className="h-3 w-3" />
                      ) : (
                        <AlertTriangle className="h-3 w-3" />
                      )}
                      {row.safetyFlag}
                    </span>
                  </td>
                  <td className="py-2.5 text-slate-300">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            Virtual Drug DDI 臨床併用藥警報卡片 (台灣健保慢性病 GraphRAG)
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            POST /api/ddi/virtual-screen · 無狀態 2-Hop 雙向遍歷
          </span>
        </div>

        <div className="grid gap-3.5 md:grid-cols-2 xl:grid-cols-3">
          {run.virtualDdiAlerts.map((alert) => {
            const sevColor =
              alert.severity === 'CONTRAINDICATED'
                ? 'border-rose-500/50 bg-rose-950/20'
                : alert.severity === 'MAJOR'
                  ? 'border-amber-500/50 bg-amber-950/20'
                  : 'border-sky-500/40 bg-sky-950/20';
            const badgeColor =
              alert.severity === 'CONTRAINDICATED'
                ? 'bg-rose-500/25 text-rose-200 ring-1 ring-rose-500/50'
                : alert.severity === 'MAJOR'
                  ? 'bg-amber-500/25 text-amber-200 ring-1 ring-amber-500/50'
                  : 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-500/40';

            return (
              <div
                key={alert.alertId}
                className={`flex flex-col justify-between rounded-xl border p-4 ${sevColor}`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${badgeColor}`}>
                      {alert.severity}
                    </span>
                    <span className="font-mono text-[11px] text-slate-300">
                      {alert.molId} · {alert.enzymeId} ({alert.modStrength})
                    </span>
                  </div>

                  <div className="mt-2.5 flex items-center gap-1.5 text-sm font-bold text-white">
                    <Pill className="h-4 w-4 shrink-0 text-cyan-300" />
                    <span>{alert.affectedDrugNameZh}</span>
                  </div>

                  <div className="mt-1 font-mono text-[10px] text-slate-400">
                    ATC: {alert.affectedDrugAtc} · Role: {alert.virtualRole} ·{' '}
                    {alert.isProdrugConflict ? '前驅藥活化阻斷 (Prodrug Conflict)' : '血中濃度升高風險'}
                  </div>

                  <p className="mt-2.5 text-xs leading-relaxed text-slate-200">
                    {alert.mechanismZh}
                  </p>
                </div>

                <div className="mt-3 border-t border-slate-700/60 pt-2.5">
                  <div className="text-[11px] font-semibold text-emerald-300">
                    安全替代慢性病用藥建議 (Hop-3 Safe Alternatives)：
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {alert.safeAlternativeIds.map((alt) => (
                      <span
                        key={alt}
                        className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-200"
                      >
                        {alt}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
