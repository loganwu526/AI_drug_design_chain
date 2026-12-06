import React from 'react';
import {
  Activity,
  Atom,
  Dna,
  GitBranch,
  Network,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type {
  ChainSubView,
  HardwareProfile,
  NavModule,
} from '../types/chain';

interface TopNavProps {
  activeModule: NavModule;
  onSelectModule: (mod: NavModule) => void;
  activeSubView: ChainSubView;
  onSelectSubView: (view: ChainSubView) => void;
  runId: string;
  hardwareProfile: HardwareProfile;
  runStatus: string;
}

export const TopNav: React.FC<TopNavProps> = ({
  activeModule,
  onSelectModule,
  activeSubView,
  onSelectSubView,
  runId,
  hardwareProfile,
  runStatus,
}) => {
  const navItems: Array<{
    id: NavModule;
    label: string;
    sub: string;
    icon: React.ReactNode;
  }> = [
    {
      id: 'chain',
      label: 'Gene-to-Lead 總控台',
      sub: '8-Stage Orchestrator',
      icon: <GitBranch className="h-4 w-4" />,
    },
    {
      id: 'ag2',
      label: 'AlphaGenome2 靶點',
      sub: 'Genomics & CellGemma',
      icon: <Dna className="h-4 w-4" />,
    },
    {
      id: 'docking',
      label: 'AI Docking 3D 結構',
      sub: 'Uni-Dock & Boltz-2',
      icon: <Atom className="h-4 w-4" />,
    },
    {
      id: 'ddi',
      label: 'DDI 知識圖譜',
      sub: 'Taiwan NHI GraphRAG',
      icon: <Network className="h-4 w-4" />,
    },
  ];

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/90 bg-[#070c17]/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 lg:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-300 shadow-[0_0_20px_rgba(34,211,238,0.15)]">
            <Sparkles className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold tracking-wide text-white">
                AI 藥物設計鏈總控台
              </span>
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
                v1.0
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Gene-to-Lead-to-Clinic · DuckDB/Parquet Federated Lakehouse
            </p>
          </div>
        </div>

        <nav className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-[#0b1221] p-1">
          {navItems.map((item) => {
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectModule(item.id)}
                className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-left transition-all ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                    : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                }`}
              >
                {item.icon}
                <div className="leading-tight">
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div className="font-mono text-[10px] opacity-75">{item.sub}</div>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            <span className="font-mono">Zero-Trust InternalNet</span>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1 font-mono text-[11px] text-slate-300">
            <Activity className="h-3.5 w-3.5 text-cyan-400" />
            <span>run_id: {runId}</span>
            <span className="text-slate-600">|</span>
            <span className="text-amber-300">{hardwareProfile}</span>
            <span className="text-slate-600">|</span>
            <span
              className={
                runStatus === 'COMPLETED'
                  ? 'text-emerald-400'
                  : runStatus === 'WAITING_GATE'
                    ? 'text-amber-400'
                    : 'text-cyan-300'
              }
            >
              {runStatus}
            </span>
          </div>
        </div>
      </div>

      {activeModule === 'chain' && (
        <div className="border-t border-slate-800/70 bg-[#090f1d]">
          <div className="mx-auto flex max-w-[1440px] items-center gap-2 px-4 py-1.5 lg:px-6">
            {(
              [
                { id: 'dashboard', label: '管線啟動總覽 (Chain Dashboard)' },
                { id: 'run_detail', label: '階段審核、組織反篩選與 DDI 警報 (Run Detail)' },
                { id: 'pareto', label: '5D 帕累托前緣與 DuckDB 查詢 (Pareto Board)' },
              ] as Array<{ id: ChainSubView; label: string }>
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectSubView(tab.id)}
                className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                  activeSubView === tab.id
                    ? 'bg-slate-800 text-cyan-300 ring-1 ring-cyan-500/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      )}
    </header>
  );
};
