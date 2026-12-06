import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Compass,
  Dna,
  Target,
  Layers,
  Loader2,
  AlertTriangle,
  Share2,
  KeyRound,
  LogIn,
  FlaskConical,
} from 'lucide-react';
import {
  AUTH_EXPIRED_EVENT,
  RATE_LIMITED_EVENT,
  apiClient,
  authStorage,
  isAbortError,
} from './services/apiClient';
import { HeaderBar } from './components/HeaderBar';
import { LocusTrackViewer } from './components/LocusTrackViewer';
import { WelcomeOnboardingBanner } from './components/WelcomeOnboardingBanner';
import { ErrorBoundary } from './components/ErrorBoundary';
import { useToast } from './components/ToastProvider';
import { openHtmlPrintReport } from './utils/exportSvg';
import type {
  AuthUser,
  BatchVariantResult,
  BenchmarkCaseSummary,
  CellGemmaPerturbResponse,
  CellGemmaPrefill,
  DruggabilityResponse,
  EngineConfig,
  EngineConfigUpdate,
  ExportFormat,
  ISMResponse,
  InterventionType,
  ShareSnapshot,
  TargetStructureMetadata,
  VariantCompareItem,
  VariantPredictionResponse,
} from './types/api';

// Code-split non-initial workbenches & modals/drawers
const SingleCellAtlas = lazy(() =>
  import('./components/SingleCellAtlas').then((m) => ({ default: m.SingleCellAtlas }))
);
const ISMWorkbench = lazy(() =>
  import('./components/ISMWorkbench').then((m) => ({ default: m.ISMWorkbench }))
);
const DruggabilityDashboard = lazy(() =>
  import('./components/DruggabilityDashboard').then((m) => ({ default: m.DruggabilityDashboard }))
);
const BatchScreeningCenter = lazy(() =>
  import('./components/BatchScreeningCenter').then((m) => ({ default: m.BatchScreeningCenter }))
);
const SettingsModal = lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal }))
);
const TargetCopilotDrawer = lazy(() =>
  import('./components/TargetCopilotDrawer').then((m) => ({ default: m.TargetCopilotDrawer }))
);
const AuthModal = lazy(() =>
  import('./components/AuthModal').then((m) => ({ default: m.AuthModal }))
);
const WorkspaceDrawer = lazy(() =>
  import('./components/WorkspaceDrawer').then((m) => ({ default: m.WorkspaceDrawer }))
);
const CompareVariantsModal = lazy(() =>
  import('./components/CompareVariantsModal').then((m) => ({ default: m.CompareVariantsModal }))
);
const CellGemmaLab = lazy(() =>
  import('./components/CellGemmaLab').then((m) => ({ default: m.CellGemmaLab }))
);

type WorkbenchTab = 'locus' | 'atlas' | 'ism' | 'druggability' | 'batch' | 'cellgemma';

const TABS: Array<{
  id: WorkbenchTab;
  num: string;
  label: string;
  sublabel: string;
  icon: React.ReactNode;
}> = [
  {
    id: 'locus',
    num: '①',
    label: '基因組軌道與 E2G',
    sublabel: '1Mb Multi-Modal Tracks',
    icon: <Layers className="h-4 w-4" />,
  },
  {
    id: 'atlas',
    num: '②',
    label: '單細胞圖譜與條件化',
    sublabel: '24 States & .h5ad',
    icon: <Compass className="h-4 w-4" />,
  },
  {
    id: 'ism',
    num: '③',
    label: 'ISM 歸因與干預模擬',
    sublabel: '±25bp Logo & CRISPRi/a',
    icon: <Dna className="h-4 w-4" />,
  },
  {
    id: 'druggability',
    num: '④',
    label: '成藥性、模態與 3D 結構',
    sublabel: 'Radar, AlphaFold & Tox',
    icon: <Target className="h-4 w-4" />,
  },
  {
    id: 'batch',
    num: '⑤',
    label: 'VCF 批次變異篩選',
    sublabel: 'High-Throughput Queue',
    icon: <Activity className="h-4 w-4" />,
  },
  {
    id: 'cellgemma',
    num: '⑥',
    label: 'CellGemma 干預實驗室',
    sublabel: 'Drug & CRISPR Perturb',
    icon: <FlaskConical className="h-4 w-4" />,
  },
];

const LazyFallback: React.FC<{ label?: string }> = ({ label = '正在載入工作台模組...' }) => (
  <div className="flex h-64 items-center justify-center rounded-2xl border border-slate-800 bg-[#0F172A]/90">
    <div className="flex items-center gap-2 text-xs text-cyan-300">
      <Loader2 className="h-5 w-5 animate-spin" />
      <span>{label}</span>
    </div>
  </div>
);

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('locus');
  const [config, setConfig] = useState<EngineConfig | null>(null);
  const [cases, setCases] = useState<BenchmarkCaseSummary[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string | null>('case_ibd_ets2');

  const [prediction, setPrediction] = useState<VariantPredictionResponse | null>(null);
  const [predLoading, setPredLoading] = useState(true);
  const [predError, setPredError] = useState<string | null>(null);

  const [selectedCellStateId, setSelectedCellStateId] = useState<string>('Inflammatory_Macrophage');
  const [activeIntervention, setActiveIntervention] = useState<InterventionType>('CRISPRi');

  const [ismData, setIsmData] = useState<ISMResponse | null>(null);
  const [ismLoading, setIsmLoading] = useState(false);
  const [ismError, setIsmError] = useState<string | null>(null);

  const [druggabilityData, setDruggabilityData] = useState<DruggabilityResponse | null>(null);
  const [drugLoading, setDrugLoading] = useState(false);
  const [drugError, setDrugError] = useState<string | null>(null);
  const [structureData, setStructureData] = useState<TargetStructureMetadata | null>(null);
  const [cellGemmaResult, setCellGemmaResult] = useState<CellGemmaPerturbResponse | null>(null);
  const [cellGemmaPrefill, setCellGemmaPrefill] = useState<CellGemmaPrefill | null>(null);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [savingConfig, setSavingConfig] = useState(false);
  const [configError, setConfigError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);

  const [showOnboarding, setShowOnboarding] = useState<boolean>(() => {
    try {
      return localStorage.getItem('ag2_hide_onboarding') !== '1';
    } catch {
      return true;
    }
  });
  const [lightTheme, setLightTheme] = useState<boolean>(() => {
    try {
      return localStorage.getItem('ag2_theme') === 'light';
    } catch {
      return false;
    }
  });
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [workspaceOpen, setWorkspaceOpen] = useState(false);
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [compareOpen, setCompareOpen] = useState(false);

  const searchInputRef = useRef<HTMLInputElement>(null);
  const { showToast } = useToast();

  const [sharing, setSharing] = useState(false);
  const [shareCopied, setShareCopied] = useState(false);
  const [shareBanner, setShareBanner] = useState<ShareSnapshot | null>(null);
  const [shareNoticeUrl, setShareNoticeUrl] = useState<string | null>(null);

  // Global 401 / 429 friendly banners
  const [authExpiredMsg, setAuthExpiredMsg] = useState<string | null>(null);
  const [rateLimitBanner, setRateLimitBanner] = useState<{
    message: string;
    remainingSec: number;
  } | null>(null);

  // AbortController refs to prevent stale-response race conditions
  const predAbortRef = useRef<AbortController | null>(null);
  const downstreamAbortRef = useRef<AbortController | null>(null);
  const ismAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (lightTheme) {
      root.classList.add('light-theme');
    } else {
      root.classList.remove('light-theme');
    }
    try {
      localStorage.setItem('ag2_theme', lightTheme ? 'light' : 'dark');
    } catch {
      // Ignore storage failures
    }
  }, [lightTheme]);

  // Listen for global 401 auth-expired and 429 rate-limited events from apiClient
  useEffect(() => {
    const onAuthExpired = (e: Event) => {
      const detail = (e as CustomEvent<{ message?: string }>).detail;
      setUser(null);
      setAuthExpiredMsg(detail?.message ?? '登入憑證已過期，請重新登入。');
    };
    const onRateLimited = (e: Event) => {
      const detail = (e as CustomEvent<{ retryAfterSeconds?: number; detail?: string }>).detail;
      const sec = detail?.retryAfterSeconds ?? 60;
      setRateLimitBanner({
        message: detail?.detail ?? `請求頻率已達上限，請稍候 ${sec} 秒後再試。`,
        remainingSec: sec,
      });
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, onAuthExpired);
    window.addEventListener(RATE_LIMITED_EVENT, onRateLimited);
    return () => {
      window.removeEventListener(AUTH_EXPIRED_EVENT, onAuthExpired);
      window.removeEventListener(RATE_LIMITED_EVENT, onRateLimited);
    };
  }, []);

  // Countdown timer for 429 rate-limit banner
  useEffect(() => {
    if (!rateLimitBanner || rateLimitBanner.remainingSec <= 0) return;
    const timer = window.setInterval(() => {
      setRateLimitBanner((prev) => {
        if (!prev) return null;
        if (prev.remainingSec <= 1) return null;
        return { ...prev, remainingSec: prev.remainingSec - 1 };
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [rateLimitBanner?.remainingSec]);

  // Abort all in-flight requests on unmount
  useEffect(() => {
    return () => {
      predAbortRef.current?.abort();
      downstreamAbortRef.current?.abort();
      ismAbortRef.current?.abort();
    };
  }, []);

  // Global keyboard shortcuts: 1-5 switch workbenches, / focuses search bar
  useEffect(() => {
    const anyModalOpen =
      settingsOpen || copilotOpen || authModalOpen || workspaceOpen || compareOpen;
    const onKeyDown = (e: KeyboardEvent) => {
      if (anyModalOpen || e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) {
        return;
      }
      if (e.key === '/') {
        e.preventDefault();
        searchInputRef.current?.focus();
        return;
      }
      const tabMap: Record<string, WorkbenchTab> = {
        '1': 'locus',
        '2': 'atlas',
        '3': 'ism',
        '4': 'druggability',
        '5': 'batch',
        '6': 'cellgemma',
      };
      if (tabMap[e.key]) {
        setActiveTab(tabMap[e.key]);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [settingsOpen, copilotOpen, authModalOpen, workspaceOpen, compareOpen]);

  const loadDownstreamAnalyses = useCallback(
    async (
      pred: VariantPredictionResponse,
      cellStateId: string,
      intervention: InterventionType
    ) => {
      downstreamAbortRef.current?.abort();
      const controller = new AbortController();
      downstreamAbortRef.current = controller;

      setIsmLoading(true);
      setIsmError(null);
      setDrugLoading(true);
      setDrugError(null);

      const ismPromise = apiClient
        .predictISM(
          {
            variant_id: pred.variant.variant_id,
            chrom: pred.variant.chrom,
            pos: pred.variant.pos,
            ref: pred.variant.ref,
            alt: pred.variant.alt,
            gene_symbol: pred.target_gene.symbol,
            cell_state_id: cellStateId,
            intervention_type: intervention,
            window_bp: 50,
          },
          controller.signal
        )
        .then((res) => {
          if (!controller.signal.aborted) setIsmData(res);
        })
        .catch((err) => {
          if (!isAbortError(err) && !controller.signal.aborted) {
            setIsmError(err instanceof Error ? err.message : 'ISM 推論失敗');
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setIsmLoading(false);
        });

      const drugPromise = apiClient
        .getDruggability(
          pred.target_gene.symbol,
          pred.target_gene.direction,
          cellStateId,
          pred.target_gene.causal_prob,
          controller.signal
        )
        .then((res) => {
          if (!controller.signal.aborted) setDruggabilityData(res);
        })
        .catch((err) => {
          if (!isAbortError(err) && !controller.signal.aborted) {
            setDrugError(err instanceof Error ? err.message : '成藥性查詢失敗');
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) setDrugLoading(false);
        });

      await Promise.all([ismPromise, drugPromise]);
    },
    []
  );

  const applyNewPrediction = useCallback(
    (
      pred: VariantPredictionResponse,
      overrideCellStateId?: string,
      overrideIntervention?: InterventionType
    ) => {
      setPrediction(pred);
      setActiveCaseId(pred.case_id);
      setStructureData(null);
      setCellGemmaResult(null);
      setCellGemmaPrefill(null);
      const cellId = overrideCellStateId || pred.primary_cell_state.cell_state_id;
      const defaultIntervention: InterventionType =
        overrideIntervention ||
        (pred.target_gene.direction === 'downregulation' ? 'CRISPRa' : 'CRISPRi');
      setSelectedCellStateId(cellId);
      setActiveIntervention(defaultIntervention);
      void loadDownstreamAnalyses(pred, cellId, defaultIntervention);
    },
    [loadDownstreamAnalyses]
  );

  // Initial bootstrap (supports /share/{share_id} permalink and saved Bearer token)
  useEffect(() => {
    let mounted = true;
    const bootstrap = async () => {
      setPredLoading(true);
      setPredError(null);
      try {
        const shareMatch = window.location.pathname.match(/^\/share\/([A-Za-z0-9\-_]+)/);
        const token = authStorage.getToken();

        const [cfg, caseList, meRes] = await Promise.all([
          apiClient.getConfig().catch(() => null),
          apiClient.listCases().catch(() => []),
          token ? apiClient.getMe().catch(() => null) : Promise.resolve(null),
        ]);

        if (!mounted) return;
        if (cfg) setConfig(cfg);
        setCases(caseList);
        if (meRes?.user) {
          setUser(meRes.user);
        } else if (token) {
          authStorage.setToken(null);
        }

        if (shareMatch?.[1]) {
          try {
            const snap = await apiClient.getShare(shareMatch[1]);
            if (!mounted) return;
            setShareBanner(snap);
            if (snap.snapshot?.prediction) {
              applyNewPrediction(
                snap.snapshot.prediction,
                snap.snapshot.selectedCellStateId,
                snap.snapshot.activeIntervention
              );
              return;
            }
          } catch {
            // Fall back to flagship benchmark case if share ID invalid
          }
        }

        const initialCase = await apiClient.getCase('case_ibd_ets2');
        if (!mounted) return;
        applyNewPrediction(initialCase);
      } catch (err) {
        if (!mounted || isAbortError(err)) return;
        setPredError(
          err instanceof Error
            ? `無法連線至 AlphaGenome 2 後端 API (${err.message})`
            : '無法載入初始案例資料'
        );
      } finally {
        if (mounted) setPredLoading(false);
      }
    };
    void bootstrap();
    return () => {
      mounted = false;
    };
  }, [applyNewPrediction]);

  const handleSelectCase = async (caseId: string) => {
    predAbortRef.current?.abort();
    const controller = new AbortController();
    predAbortRef.current = controller;

    setPredLoading(true);
    setPredError(null);
    setShareBanner(null);
    try {
      const pred = await apiClient.getCase(caseId, undefined, controller.signal);
      if (controller.signal.aborted) return;
      applyNewPrediction(pred);
      if (activeTab === 'batch') setActiveTab('locus');
    } catch (err) {
      if (!isAbortError(err)) {
        setPredError(err instanceof Error ? err.message : '切換標竿案例失敗');
      }
    } finally {
      if (predAbortRef.current === controller) setPredLoading(false);
    }
  };

  const handleSearchVariant = async (query: string) => {
    predAbortRef.current?.abort();
    const controller = new AbortController();
    predAbortRef.current = controller;

    setPredLoading(true);
    setPredError(null);
    setShareBanner(null);
    try {
      const pred = await apiClient.predictVariant({ query }, controller.signal);
      if (controller.signal.aborted) return;
      applyNewPrediction(pred);
      setActiveTab('locus');
    } catch (err) {
      if (!isAbortError(err)) {
        setPredError(err instanceof Error ? err.message : '變異預測查詢失敗');
      }
    } finally {
      if (predAbortRef.current === controller) setPredLoading(false);
    }
  };

  // Selecting a single-cell state in Atlas updates Workbench ① tracks live via per-cell-state API
  const handleSelectCellState = useCallback(
    async (cellStateId: string) => {
      setSelectedCellStateId(cellStateId);
      if (!prediction) return;

      predAbortRef.current?.abort();
      const controller = new AbortController();
      predAbortRef.current = controller;

      try {
        const updated = activeCaseId
          ? await apiClient.getCase(activeCaseId, cellStateId, controller.signal)
          : await apiClient.predictVariant(
              {
                chrom: prediction.variant.chrom,
                pos: prediction.variant.pos,
                ref: prediction.variant.ref,
                alt: prediction.variant.alt,
                gene_symbol: prediction.target_gene.symbol,
                cell_state_id: cellStateId,
              },
              controller.signal
            );
        if (controller.signal.aborted) return;
        setPrediction(updated);
        showToast(`已切換工作台 ① 軌道至細胞狀態：${updated.primary_cell_state.label}`, 'info');
        void loadDownstreamAnalyses(updated, cellStateId, activeIntervention);
      } catch (err) {
        if (!isAbortError(err)) {
          void loadDownstreamAnalyses(prediction, cellStateId, activeIntervention);
        }
      }
    },
    [prediction, activeCaseId, activeIntervention, loadDownstreamAnalyses, showToast]
  );

  const handleChangeIntervention = async (intervention: InterventionType) => {
    if (!prediction) return;
    setActiveIntervention(intervention);

    ismAbortRef.current?.abort();
    const controller = new AbortController();
    ismAbortRef.current = controller;

    setIsmLoading(true);
    setIsmError(null);
    try {
      const res = await apiClient.predictISM(
        {
          variant_id: prediction.variant.variant_id,
          chrom: prediction.variant.chrom,
          pos: prediction.variant.pos,
          ref: prediction.variant.ref,
          alt: prediction.variant.alt,
          gene_symbol: prediction.target_gene.symbol,
          cell_state_id: selectedCellStateId,
          intervention_type: intervention,
          window_bp: 50,
        },
        controller.signal
      );
      if (!controller.signal.aborted) setIsmData(res);
    } catch (err) {
      if (!isAbortError(err)) {
        setIsmError(err instanceof Error ? err.message : '切換干預模擬失敗');
      }
    } finally {
      if (ismAbortRef.current === controller) setIsmLoading(false);
    }
  };

  const handleJumpToISM = (cellStateId: string) => {
    setSelectedCellStateId(cellStateId);
    setActiveTab('ism');
    if (prediction) {
      void loadDownstreamAnalyses(prediction, cellStateId, activeIntervention);
    }
  };

  const handleOpenCellGemmaWithPrefill = useCallback((prefillData: CellGemmaPrefill) => {
    setCellGemmaPrefill(prefillData);
    setActiveTab('cellgemma');
  }, []);

  const handleInspectBatchVariant = async (row: BatchVariantResult) => {
    predAbortRef.current?.abort();
    const controller = new AbortController();
    predAbortRef.current = controller;

    setPredLoading(true);
    setPredError(null);
    setShareBanner(null);
    try {
      const pred = await apiClient.predictVariant(
        {
          chrom: row.chrom,
          pos: row.pos,
          ref: row.ref,
          alt: row.alt,
          rsid: row.rsid ?? undefined,
          gene_symbol: row.gene_symbol,
        },
        controller.signal
      );
      if (controller.signal.aborted) return;
      applyNewPrediction(pred);
      setActiveTab('locus');
    } catch (err) {
      if (!isAbortError(err)) {
        setPredError(err instanceof Error ? err.message : '載入批次變異詳情失敗');
      }
    } finally {
      if (predAbortRef.current === controller) setPredLoading(false);
    }
  };

  const handleRefreshCurrentPrediction = async () => {
    if (!prediction) return;
    predAbortRef.current?.abort();
    const controller = new AbortController();
    predAbortRef.current = controller;

    setPredLoading(true);
    try {
      const refreshed = activeCaseId
        ? await apiClient.getCase(activeCaseId, selectedCellStateId, controller.signal)
        : await apiClient.predictVariant(
            {
              chrom: prediction.variant.chrom,
              pos: prediction.variant.pos,
              ref: prediction.variant.ref,
              alt: prediction.variant.alt,
              gene_symbol: prediction.target_gene.symbol,
              cell_state_id: selectedCellStateId,
            },
            controller.signal
          );
      if (controller.signal.aborted) return;
      applyNewPrediction(refreshed, selectedCellStateId, activeIntervention);
    } catch (err) {
      if (!isAbortError(err)) {
        setPredError(err instanceof Error ? err.message : '重新載入分析失敗');
      }
    } finally {
      if (predAbortRef.current === controller) setPredLoading(false);
    }
  };

  const handleSaveConfig = async (payload: EngineConfigUpdate) => {
    setSavingConfig(true);
    setConfigError(null);
    try {
      const updated = await apiClient.updateConfig(payload);
      setConfig(updated);
      setSettingsOpen(false);
      await handleRefreshCurrentPrediction();
    } catch (err) {
      setConfigError(err instanceof Error ? err.message : '更新設定失敗');
    } finally {
      setSavingConfig(false);
    }
  };

  const handleShareSnapshot = async () => {
    if (!prediction) return;
    setSharing(true);
    try {
      const created = await apiClient.createShare({
        title: `${prediction.target_gene.symbol} · ${prediction.variant.rsid ?? prediction.variant.variant_id}`,
        gene_symbol: prediction.target_gene.symbol,
        variant_id: prediction.variant.variant_id,
        cell_state_id: selectedCellStateId,
        snapshot: {
          prediction,
          selectedCellStateId,
          activeIntervention,
        },
      });
      const fullUrl = `${window.location.origin}${created.share_path}`;
      setShareNoticeUrl(fullUrl);
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(fullUrl).catch(() => undefined);
      }
      setShareCopied(true);
      setTimeout(() => setShareCopied(false), 3000);
    } catch (err) {
      setPredError(err instanceof Error ? err.message : '建立分享連結失敗');
    } finally {
      setSharing(false);
    }
  };

  const handleExportDossier = async (fmt: ExportFormat) => {
    if (!prediction) return;
    setExporting(true);
    try {
      const dossier = await apiClient.exportDossier({
        case_data: prediction,
        druggability_data: druggabilityData,
        ism_data: ismData,
        fmt,
      });
      if (fmt === 'html') {
        openHtmlPrintReport(dossier.content);
        showToast('已開啟 HTML 立項簡報，可於新分頁列印或另存 PDF', 'success');
        return;
      }
      const blob = new Blob([dossier.content], { type: dossier.mime_type });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = dossier.filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast(`已下載 ${dossier.filename}`, 'success');
    } catch (err) {
      setPredError(err instanceof Error ? err.message : '匯出靶點報告失敗');
    } finally {
      setExporting(false);
    }
  };

  const handleDismissOnboarding = () => {
    setShowOnboarding(false);
    try {
      localStorage.setItem('ag2_hide_onboarding', '1');
    } catch {
      // Ignore storage errors
    }
  };

  const handleLogout = () => {
    setUser(null);
    void apiClient.logout();
  };

  return (
    <div className="min-h-screen bg-[#0B1120] text-slate-100 grid-backdrop">
      <HeaderBar
        config={config}
        cases={cases}
        activeCaseId={activeCaseId}
        prediction={prediction}
        loading={predLoading}
        exporting={exporting}
        sharing={sharing}
        shareCopied={shareCopied}
        user={user}
        lightTheme={lightTheme}
        onSelectCase={handleSelectCase}
        onSearchVariant={handleSearchVariant}
        onOpenSettings={() => {
          setConfigError(null);
          setSettingsOpen(true);
        }}
        onExportDossier={handleExportDossier}
        onShareSnapshot={handleShareSnapshot}
        onOpenCopilot={() => setCopilotOpen(true)}
        onOpenWorkspace={() => setWorkspaceOpen(true)}
        onToggleTheme={() => setLightTheme((v) => !v)}
        onOpenOnboarding={() => setShowOnboarding(true)}
        onOpenCompare={() => setCompareOpen(true)}
        searchInputRef={searchInputRef}
      />

      <main className="mx-auto max-w-[1600px] px-3 py-4 sm:px-6 sm:py-5">
        {/* Global 401 Auth Expired Banner */}
        {authExpiredMsg && (
          <div
            role="alert"
            className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200"
          >
            <div className="flex items-center gap-2">
              <LogIn className="h-4 w-4 shrink-0 text-amber-400" />
              <span>{authExpiredMsg}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setAuthExpiredMsg(null);
                  setAuthModalOpen(true);
                }}
                className="rounded-lg bg-amber-400 px-2.5 py-1 text-[11px] font-bold text-slate-950 hover:bg-amber-300"
              >
                重新登入
              </button>
              <button
                type="button"
                onClick={() => setAuthExpiredMsg(null)}
                className="text-[11px] text-amber-300 hover:underline"
              >
                關閉
              </button>
            </div>
          </div>
        )}

        {/* Global 429 Rate Limit Countdown + BYOK Guidance Banner */}
        {rateLimitBanner && (
          <div
            role="alert"
            className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>
                {rateLimitBanner.message}（倒數{' '}
                <strong className="font-genomic">{rateLimitBanner.remainingSec}s</strong>）
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setRateLimitBanner(null);
                  setSettingsOpen(true);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
              >
                <KeyRound className="h-3 w-3" />
                <span>填入 BYOK 金鑰</span>
              </button>
              <button
                type="button"
                onClick={() => setRateLimitBanner(null)}
                className="text-[11px] text-rose-300 hover:underline"
              >
                關閉
              </button>
            </div>
          </div>
        )}

        {/* Shared Permalink Viewing Banner */}
        {shareBanner && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-4 py-2.5 text-xs text-cyan-200">
            <div className="flex items-center gap-2">
              <Share2 className="h-4 w-4 text-cyan-400" />
              <span>
                正在檢視公開分享快照：<strong>{shareBanner.title}</strong> · 建立者：
                {shareBanner.created_by} · 瀏覽次數：{shareBanner.view_count}
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                setShareBanner(null);
                window.history.replaceState({}, '', '/');
              }}
              className="rounded border border-cyan-500/40 px-2 py-0.5 text-[11px] hover:bg-cyan-500/20"
            >
              回到一般模式
            </button>
          </div>
        )}

        {/* Newly Generated Share Link Toast */}
        {shareNoticeUrl && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
            <div className="flex items-center gap-2 truncate">
              <Share2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span className="truncate">
                永久分享短網址已建立（已嘗試複製到剪貼簿）：{' '}
                <a href={shareNoticeUrl} className="font-genomic underline">
                  {shareNoticeUrl}
                </a>
              </span>
            </div>
            <button
              type="button"
              onClick={() => setShareNoticeUrl(null)}
              className="text-[11px] text-emerald-300 hover:underline"
            >
              關閉
            </button>
          </div>
        )}

        <WelcomeOnboardingBanner
          visible={showOnboarding}
          onDismiss={handleDismissOnboarding}
          onJumpToTab={setActiveTab}
          onOpenCopilot={() => setCopilotOpen(true)}
        />

        {/* 6-Workbench Tab Bar (Accessible tablist) */}
        <nav
          role="tablist"
          aria-label="AlphaGenome 2 六大分析工作台"
          className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6"
        >
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                aria-controls={`panel-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2.5 rounded-xl border px-3 py-2.5 text-left transition ${
                  active
                    ? 'border-cyan-500/60 bg-cyan-500/15 text-cyan-100 shadow-lg shadow-cyan-950/30 ring-1 ring-cyan-500/30'
                    : 'border-slate-800/90 bg-[#0F172A]/90 text-slate-300 hover:border-slate-700 hover:bg-slate-800/70'
                }`}
              >
                <span
                  className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border text-xs font-bold ${
                    active
                      ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                      : 'border-slate-700 bg-slate-900 text-slate-400'
                  }`}
                >
                  {tab.icon}
                </span>
                <div className="min-w-0">
                  <div className="truncate text-xs font-bold">
                    {tab.num} {tab.label}
                  </div>
                  <div className="truncate text-[10px] text-slate-400">{tab.sublabel}</div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Global Error Banner */}
        {predError && (
          <div
            role="alert"
            className="mb-4 flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200"
          >
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{predError}</span>
          </div>
        )}

        {/* Active Workbench View wrapped in ErrorBoundary & Suspense */}
        {predLoading && !prediction ? (
          <div className="flex h-96 flex-col items-center justify-center rounded-2xl border border-slate-800 bg-[#0F172A]/90">
            <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
            <p className="mt-3 text-sm font-medium text-slate-200">
              正在載入 AlphaGenome 2 多模態基因組與單細胞推論...
            </p>
          </div>
        ) : (
          <ErrorBoundary
            resetKey={`${activeTab}-${prediction?.variant.variant_id ?? 'none'}`}
            fallbackTitle="此工作台區塊發生異常，您可以點擊重新載入或切換分頁"
          >
            <div id={`panel-${activeTab}`} role="tabpanel">
              {activeTab === 'locus' && prediction && <LocusTrackViewer prediction={prediction} />}

              <Suspense fallback={<LazyFallback />}>
                {activeTab === 'atlas' && prediction && (
                  <SingleCellAtlas
                    prediction={prediction}
                    selectedCellStateId={selectedCellStateId}
                    onSelectCellState={(id) => void handleSelectCellState(id)}
                    onJumpToISM={handleJumpToISM}
                    onSendToCellGemma={handleOpenCellGemmaWithPrefill}
                  />
                )}

                {activeTab === 'ism' && prediction && (
                  <ISMWorkbench
                    prediction={prediction}
                    ismData={ismData}
                    loading={ismLoading}
                    error={ismError}
                    selectedCellStateId={selectedCellStateId}
                    activeIntervention={activeIntervention}
                    onChangeIntervention={handleChangeIntervention}
                  />
                )}

                {activeTab === 'druggability' && (
                  <DruggabilityDashboard
                    data={druggabilityData}
                    loading={drugLoading}
                    error={drugError}
                    onStructureLoaded={setStructureData}
                    onExportHtmlBriefing={() => void handleExportDossier('html')}
                    onVerifyWithCellGemma={handleOpenCellGemmaWithPrefill}
                  />
                )}

                {activeTab === 'batch' && (
                  <BatchScreeningCenter
                    cellStates={prediction?.cell_state_effects ?? []}
                    onInspectVariant={handleInspectBatchVariant}
                  />
                )}

                {activeTab === 'cellgemma' && prediction && (
                  <CellGemmaLab
                    prediction={prediction}
                    druggability={druggabilityData}
                    selectedCellStateId={selectedCellStateId}
                    prefill={cellGemmaPrefill}
                    latestResult={cellGemmaResult}
                    onResultChange={setCellGemmaResult}
                    onOpenCopilotWithResult={(res) => {
                      setCellGemmaResult(res);
                      setCopilotOpen(true);
                    }}
                    onOpenSettings={() => {
                      setConfigError(null);
                      setSettingsOpen(true);
                    }}
                  />
                )}
              </Suspense>
            </div>
          </ErrorBoundary>
        )}
      </main>

      <Suspense fallback={null}>
        {settingsOpen && (
          <SettingsModal
            isOpen={settingsOpen}
            config={config}
            saving={savingConfig}
            error={configError}
            onClose={() => setSettingsOpen(false)}
            onSave={handleSaveConfig}
            onByokUpdated={() => {
              void handleRefreshCurrentPrediction();
            }}
          />
        )}

        {copilotOpen && (
          <TargetCopilotDrawer
            isOpen={copilotOpen}
            onClose={() => setCopilotOpen(false)}
            prediction={prediction}
            druggability={druggabilityData}
            ism={ismData}
            structure={structureData}
            perturbation={cellGemmaResult}
          />
        )}

        {authModalOpen && (
          <AuthModal
            isOpen={authModalOpen}
            onClose={() => setAuthModalOpen(false)}
            onAuthenticated={(u) => {
              setUser(u);
              setAuthExpiredMsg(null);
              setWorkspaceOpen(true);
            }}
          />
        )}

        {workspaceOpen && (
          <WorkspaceDrawer
            isOpen={workspaceOpen}
            onClose={() => setWorkspaceOpen(false)}
            user={user}
            onOpenAuth={() => setAuthModalOpen(true)}
            onLogout={handleLogout}
            currentPrediction={prediction}
            selectedCellStateId={selectedCellStateId}
            activeIntervention={activeIntervention}
            onLoadSnapshot={(pred, cellId, interv) => {
              applyNewPrediction(pred, cellId, interv);
              setActiveTab('locus');
            }}
          />
        )}
        {compareOpen && (
          <CompareVariantsModal
            isOpen={compareOpen}
            onClose={() => setCompareOpen(false)}
            defaultCellStateId={selectedCellStateId}
            onInspectComparedVariant={(item: VariantCompareItem) => {
              void handleSearchVariant(
                `${item.chrom}:${item.pos}:${item.ref}:${item.alt}`
              );
            }}
          />
        )}
      </Suspense>
    </div>
  );
};

export default App;
