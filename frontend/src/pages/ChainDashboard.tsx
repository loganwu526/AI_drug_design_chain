import React, { useState } from 'react';
import {
  ArrowRight,
  Cpu,
  FlaskConical,
  Play,
  Server,
  Sparkles,
  Zap,
} from 'lucide-react';
import { PRESET_CASES } from '../api/chainClient';
import { PipelineStepper } from '../components/PipelineStepper';
import type {
  ChainRunDetail,
  ExecutionMode,
  HardwareProfile,
  PresetCase,
} from '../types/chain';

interface ChainDashboardProps {
  activeRun: ChainRunDetail;
  recentRuns: ChainRunDetail[];
  executionMode: ExecutionMode;
  onChangeExecutionMode: (mode: ExecutionMode) => void;
  hardwareProfile: HardwareProfile;
  onChangeHardwareProfile: (profile: HardwareProfile) => void;
  onLaunchRun: (params: {
    geneSymbol: string;
    variantId: string;
    diseaseContext: string;
    seedSmiles: string;
    autoApprove: boolean;
    covalentResidue: string | null;
  }) => Promise<void>;
  onSelectRun: (runId: string) => void;
  onOpenPareto: () => void;
  isLaunching: boolean;
  lastLaunchNotice: string | null;
}

export const ChainDashboard: React.FC<ChainDashboardProps> = ({
  activeRun,
  recentRuns,
  executionMode,
  onChangeExecutionMode,
  hardwareProfile,
  onChangeHardwareProfile,
  onLaunchRun,
  onSelectRun,
  onOpenPareto,
  isLaunching,
  lastLaunchNotice,
}) => {
  const [geneSymbol, setGeneSymbol] = useState('KRAS');
  const [variantId, setVariantId] = useState('chr12:25245350:C>A (p.G12C)');
  const [diseaseContext, setDiseaseContext] = useState('Non-Small Cell Lung Cancer (NSCLC)');
  const [seedSmiles, setSeedSmiles] = useState(PRESET_CASES[0].seedSmiles);
  const [covalentResidue, setCovalentResidue] = useState<string>('CYS12');
  const [autoApprove, setAutoApprove] = useState(false);

  const applyPreset = (preset: PresetCase) => {
    setGeneSymbol(preset.geneSymbol);
    setVariantId(preset.variantId);
    setDiseaseContext(preset.diseaseContext);
    setSeedSmiles(preset.seedSmiles);
    setCovalentResidue(preset.covalentResidue ?? '');
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await onLaunchRun({
      geneSymbol,
      variantId,
      diseaseContext,
      seedSmiles,
      autoApprove,
      covalentResidue: covalentResidue.trim() ? covalentResidue.trim() : null,
    });
  };

  return (
    <div className="space-y-6">
      <section className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h1 className="flex items-center gap-2 text-lg font-bold text-white">
                <FlaskConical className="h-5 w-5 text-cyan-400" />
                Gene-to-Lead-to-Clinic 設計鏈啟動台
              </h1>
              <p className="mt-1 text-xs text-slate-400">
                串聯 AlphaGenome2 靶點因果、CellGemma 單細胞逆轉、Uni-Dock/Boltz-2 結構精算、ADMET/TxGemma/AiZynthFinder 與台灣健保 DDI GraphRAG。
              </p>
            </div>
          </div>

          <div className="mt-4">
            <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              快速預設案例 (Benchmark Presets)
            </div>
            <div className="grid gap-2.5 sm:grid-cols-3">
              {PRESET_CASES.map((preset) => {
                const selected = geneSymbol.toUpperCase() === preset.geneSymbol;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    className={`rounded-xl border p-3 text-left transition ${
                      selected
                        ? 'border-cyan-400/60 bg-cyan-500/10 ring-1 ring-cyan-400/30'
                        : 'border-slate-800 bg-slate-900/70 hover:border-slate-700 hover:bg-slate-900'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-mono text-xs font-bold text-cyan-300">
                        {preset.geneSymbol}
                      </span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {preset.badge}
                      </span>
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-100">
                      {preset.titleZh}
                    </div>
                    <div className="mt-0.5 line-clamp-1 font-mono text-[10px] text-slate-400">
                      {preset.subtitleEn}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <form onSubmit={handleSubmit} className="mt-5 space-y-3.5">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="block">
                <span className="text-xs font-medium text-slate-300">
                  目標基因符號 (Gene Symbol)
                </span>
                <input
                  type="text"
                  value={geneSymbol}
                  onChange={(e) => setGeneSymbol(e.target.value)}
                  placeholder="例如 KRAS / JAK1 / EGFR"
                  required
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-[#080d18] px-3 py-2 font-mono text-xs text-white focus:border-cyan-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-300">
                  GWAS / 體細胞變異位點 (Variant ID)
                </span>
                <input
                  type="text"
                  value={variantId}
                  onChange={(e) => setVariantId(e.target.value)}
                  placeholder="chr12:25245350:C>A 或 rsID"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-[#080d18] px-3 py-2 font-mono text-xs text-white focus:border-cyan-400 focus:outline-none"
                />
              </label>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <label className="block">
                <span className="text-xs font-medium text-slate-300">
                  適應症與細胞環境 (Disease Context)
                </span>
                <input
                  type="text"
                  value={diseaseContext}
                  onChange={(e) => setDiseaseContext(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-[#080d18] px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-slate-300">
                  共價親核殘基覆寫 (Covalent Residue，可留空)
                </span>
                <input
                  type="text"
                  value={covalentResidue}
                  onChange={(e) => setCovalentResidue(e.target.value)}
                  placeholder="CYS12 / CYS797 或留空非共價"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-[#080d18] px-3 py-2 font-mono text-xs text-white focus:border-cyan-400 focus:outline-none"
                />
              </label>
            </div>

            <label className="block">
              <span className="text-xs font-medium text-slate-300">
                先導種子分子 SMILES (Seed SMILES)
              </span>
              <input
                type="text"
                value={seedSmiles}
                onChange={(e) => setSeedSmiles(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#080d18] px-3 py-2 font-mono text-xs text-cyan-200 focus:border-cyan-400 focus:outline-none"
              />
            </label>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={autoApprove}
                  onChange={(e) => setAutoApprove(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-600 bg-slate-900 text-cyan-500"
                />
                <span>自動放行 Human-in-the-Loop 閘門 (全自動跑完 8 階段)</span>
              </label>

              <button
                type="submit"
                disabled={isLaunching}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-sky-500 px-4 py-2.5 text-xs font-bold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-60"
              >
                <Play className="h-4 w-4 fill-current" />
                {isLaunching ? '啟動管線中...' : '啟動 Gene-to-Lead 管線'}
              </button>
            </div>
          </form>

          {lastLaunchNotice && (
            <div className="mt-3 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200">
              {lastLaunchNotice}
            </div>
          )}
        </div>

        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-slate-800 bg-[#0c1322] p-5 lg:col-span-5">
          <div className="space-y-4">
            <h2 className="flex items-center gap-2 text-sm font-bold text-white">
              <Server className="h-4 w-4 text-cyan-400" />
              執行引擎與硬體 Profile 控制
            </h2>

            <div className="space-y-2">
              <div className="text-xs font-medium text-slate-300">
                執行後端模式 (Simulation vs Microservices)
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => onChangeExecutionMode('simulation')}
                  className={`rounded-xl border p-3 text-left transition ${
                    executionMode === 'simulation'
                      ? 'border-cyan-400/60 bg-cyan-500/15 text-white'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-bold">
                    <Zap className="h-3.5 w-3.5 text-cyan-400" />
                    模擬 Demo 模式
                  </div>
                  <div className="mt-1 font-mono text-[10px] opacity-75">
                    inprocess · 零 GPU 即時驗證
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => onChangeExecutionMode('microservices')}
                  className={`rounded-xl border p-3 text-left transition ${
                    executionMode === 'microservices'
                      ? 'border-emerald-400/60 bg-emerald-500/15 text-white'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-bold">
                    <Server className="h-3.5 w-3.5 text-emerald-400" />
                    微服務閘道模式
                  </div>
                  <div className="mt-1 font-mono text-[10px] opacity-75">
                    /api/chain → orchestrator:8010
                  </div>
                </button>
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-medium text-slate-300">
                GPU 算力配置檔 (Hardware Profile)
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => onChangeHardwareProfile('spark')}
                  className={`rounded-xl border p-3 text-left transition ${
                    hardwareProfile === 'spark'
                      ? 'border-amber-400/60 bg-amber-500/10 text-white'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-mono text-xs font-bold">
                    <Cpu className="h-3.5 w-3.5 text-amber-400" />
                    spark (DGX 128GB)
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    CellGemma BF16 + TxGemma-9B 駐留記憶體
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => onChangeHardwareProfile('rtx16g')}
                  className={`rounded-xl border p-3 text-left transition ${
                    hardwareProfile === 'rtx16g'
                      ? 'border-amber-400/60 bg-amber-500/10 text-white'
                      : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-mono text-xs font-bold">
                    <Cpu className="h-3.5 w-3.5 text-sky-400" />
                    rtx16g (16GB VRAM)
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    FP8/4-bit + GPU 單工分時排程釋放
                  </div>
                </button>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#080d18] p-3.5">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold text-slate-200">
                目前作用中任務：{activeRun.geneSymbol} ({activeRun.runId})
              </div>
              <button
                type="button"
                onClick={onOpenPareto}
                className="inline-flex items-center gap-1 text-xs font-medium text-cyan-300 hover:text-cyan-200"
              >
                前往 Pareto 前緣榜 <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
              <div className="rounded-lg bg-slate-900/90 p-2">
                <div className="text-slate-400">UniProt / PDB</div>
                <div className="text-white">
                  {activeRun.targetMetadata.uniprotId} / {activeRun.targetMetadata.pdbId}
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/90 p-2">
                <div className="text-slate-400">Causal Prob</div>
                <div className="text-emerald-300">
                  {(activeRun.targetMetadata.causalProb * 100).toFixed(0)}%
                </div>
              </div>
              <div className="rounded-lg bg-slate-900/90 p-2">
                <div className="text-slate-400">Covalent Site</div>
                <div className="text-amber-300">
                  {activeRun.targetMetadata.covalentResidue || 'None (Non-cov)'}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <PipelineStepper stages={activeRun.stages} />
      </section>

      <section className="rounded-2xl border border-slate-800 bg-[#0c1322] p-5">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-bold text-white">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            近期管線執行紀錄 (Pipeline Runs)
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            共 {recentRuns.length} 筆任務
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Run ID</th>
                <th className="py-2 pr-4">基因 / 變異</th>
                <th className="py-2 pr-4">適應症</th>
                <th className="py-2 pr-4">Profile</th>
                <th className="py-2 pr-4">狀態</th>
                <th className="py-2 text-right">操作</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {recentRuns.map((run) => (
                <tr key={run.runId} className="hover:bg-slate-900/50">
                  <td className="py-2.5 pr-4 font-mono text-cyan-300">{run.runId}</td>
                  <td className="py-2.5 pr-4">
                    <span className="font-bold text-white">{run.geneSymbol}</span>{' '}
                    <span className="font-mono text-[11px] text-slate-400">
                      {run.variantId}
                    </span>
                  </td>
                  <td className="py-2.5 pr-4 text-slate-300">{run.diseaseContext}</td>
                  <td className="py-2.5 pr-4 font-mono text-amber-300">
                    {run.hardwareProfile}
                  </td>
                  <td className="py-2.5 pr-4">
                    <span
                      className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        run.status === 'COMPLETED'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : run.status === 'WAITING_GATE'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-cyan-500/15 text-cyan-300'
                      }`}
                    >
                      {run.status}
                    </span>
                  </td>
                  <td className="py-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => onSelectRun(run.runId)}
                      className="rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200"
                    >
                      檢視詳情與審核
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
