import { useState } from 'react';
import {
  approveChainGate,
  buildSimulatedRun,
  startChainRun,
} from './api/chainClient';
import { TopNav } from './components/TopNav';
import { ChainDashboard } from './pages/ChainDashboard';
import { ParetoBoard } from './pages/ParetoBoard';
import { RunDetail } from './pages/RunDetail';
import { ServiceBridgeView } from './pages/ServiceBridgeView';
import type {
  ChainRunDetail,
  ChainSubView,
  ExecutionMode,
  HardwareProfile,
  NavModule,
} from './types/chain';

const INITIAL_RUN = buildSimulatedRun({
  runId: 'run_kras_g12c_demo',
  geneSymbol: 'KRAS',
  variantId: 'chr12:25245350:C>A (p.G12C)',
  diseaseContext: 'Non-Small Cell Lung Cancer (NSCLC)',
  hardwareProfile: 'spark',
  executionMode: 'simulation',
  autoApprove: false,
  covalentResidue: 'CYS12',
});

export function App() {
  const [activeModule, setActiveModule] = useState<NavModule>('chain');
  const [activeSubView, setActiveSubView] = useState<ChainSubView>('dashboard');
  const [executionMode, setExecutionMode] = useState<ExecutionMode>('simulation');
  const [hardwareProfile, setHardwareProfile] = useState<HardwareProfile>('spark');
  const [runs, setRuns] = useState<ChainRunDetail[]>([INITIAL_RUN]);
  const [activeRunId, setActiveRunId] = useState<string>(INITIAL_RUN.runId);
  const [isLaunching, setIsLaunching] = useState(false);
  const [isApproving, setIsApproving] = useState(false);
  const [launchNotice, setLaunchNotice] = useState<string | null>(null);

  const activeRun = runs.find((r) => r.runId === activeRunId) ?? runs[0];

  const handleLaunchRun = async (params: {
    geneSymbol: string;
    variantId: string;
    diseaseContext: string;
    seedSmiles: string;
    autoApprove: boolean;
    covalentResidue: string | null;
  }) => {
    setIsLaunching(true);
    setLaunchNotice(null);
    try {
      const { run, fromBackend } = await startChainRun({
        ...params,
        hardwareProfile,
        executionMode,
      });
      setRuns((prev) => [run, ...prev.filter((item) => item.runId !== run.runId)]);
      setActiveRunId(run.runId);
      setLaunchNotice(
        fromBackend
          ? `已透過微服務啟動任務 ${run.runId}`
          : `已於模擬模式建立任務 ${run.runId}（若需切換為即時階段審核可點選「檢視詳情與審核」）`
      );
      setActiveSubView('run_detail');
    } finally {
      setIsLaunching(false);
    }
  };

  const handleApproveGate = async (
    gateName: 'gate_modality_confirm' | 'gate_lead_nomination'
  ) => {
    setIsApproving(true);
    try {
      const { run } = await approveChainGate(activeRun, gateName);
      setRuns((prev) => prev.map((item) => (item.runId === run.runId ? run : item)));
    } finally {
      setIsApproving(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#060a13] text-slate-100">
      <TopNav
        activeModule={activeModule}
        onSelectModule={(mod) => setActiveModule(mod)}
        activeSubView={activeSubView}
        onSelectSubView={(view) => setActiveSubView(view)}
        runId={activeRun.runId}
        hardwareProfile={activeRun.hardwareProfile}
        runStatus={activeRun.status}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-6 lg:px-6">
        {activeModule === 'chain' ? (
          activeSubView === 'dashboard' ? (
            <ChainDashboard
              activeRun={activeRun}
              recentRuns={runs}
              executionMode={executionMode}
              onChangeExecutionMode={setExecutionMode}
              hardwareProfile={hardwareProfile}
              onChangeHardwareProfile={setHardwareProfile}
              onLaunchRun={handleLaunchRun}
              onSelectRun={(id) => {
                setActiveRunId(id);
                setActiveSubView('run_detail');
              }}
              onOpenPareto={() => setActiveSubView('pareto')}
              isLaunching={isLaunching}
              lastLaunchNotice={launchNotice}
            />
          ) : activeSubView === 'run_detail' ? (
            <RunDetail
              run={activeRun}
              onApproveGate={handleApproveGate}
              isApproving={isApproving}
            />
          ) : (
            <ParetoBoard run={activeRun} />
          )
        ) : (
          <ServiceBridgeView module={activeModule} />
        )}
      </main>
    </div>
  );
}

export default App;
