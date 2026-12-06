import React, { useState, useRef, useEffect } from 'react';
import {
  Dna,
  Search,
  Settings,
  Download,
  Cpu,
  Cloud,
  Activity,
  ChevronDown,
  FileText,
  FileJson,
  Table,
  Sparkles,
  Loader2,
  Share2,
  Bot,
  FolderKanban,
  Sun,
  Moon,
  HelpCircle,
  Check,
  Database,
  GitCompare,
  Printer,
} from 'lucide-react';
import type {
  AuthUser,
  BenchmarkCaseSummary,
  EngineConfig,
  ExportFormat,
  VariantPredictionResponse,
} from '../types/api';

interface HeaderBarProps {
  config: EngineConfig | null;
  cases: BenchmarkCaseSummary[];
  activeCaseId: string | null;
  prediction: VariantPredictionResponse | null;
  loading: boolean;
  exporting: boolean;
  sharing: boolean;
  shareCopied: boolean;
  user: AuthUser | null;
  lightTheme: boolean;
  onSelectCase: (caseId: string) => void;
  onSearchVariant: (query: string) => void;
  onOpenSettings: () => void;
  onExportDossier: (fmt: ExportFormat) => void;
  onShareSnapshot: () => void;
  onOpenCopilot: () => void;
  onOpenWorkspace: () => void;
  onToggleTheme: () => void;
  onOpenOnboarding: () => void;
  onOpenCompare: () => void;
  searchInputRef?: React.RefObject<HTMLInputElement>;
}

const DEFAULT_QUICK_CASES: Array<{
  case_id: string;
  label: string;
  sub: string;
  badgeColor: string;
}> = [
  {
    case_id: 'case_ibd_ets2',
    label: 'IBD · ETS2',
    sub: 'Macrophage ↑',
    badgeColor: 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10',
  },
  {
    case_id: 'case_ad_bin1',
    label: 'AD · BIN1',
    sub: 'DAM Microglia ↑',
    badgeColor: 'text-cyan-300 border-cyan-500/40 bg-cyan-500/10',
  },
  {
    case_id: 'case_t2d_tcf7l2',
    label: 'T2D · TCF7L2',
    sub: 'Beta Cell ↓',
    badgeColor: 'text-amber-300 border-amber-500/40 bg-amber-500/10',
  },
  {
    case_id: 'case_io_tox',
    label: 'IO · TOX',
    sub: 'Exhausted T ↑',
    badgeColor: 'text-rose-300 border-rose-500/40 bg-rose-500/10',
  },
];

export const HeaderBar: React.FC<HeaderBarProps> = ({
  config,
  cases,
  activeCaseId,
  prediction,
  loading,
  exporting,
  sharing,
  shareCopied,
  user,
  lightTheme,
  onSelectCase,
  onSearchVariant,
  onOpenSettings,
  onExportDossier,
  onShareSnapshot,
  onOpenCopilot,
  onOpenWorkspace,
  onToggleTheme,
  onOpenOnboarding,
  onOpenCompare,
  searchInputRef,
}) => {
  const [queryInput, setQueryInput] = useState('');
  const [exportOpen, setExportOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setExportOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = queryInput.trim();
    if (!trimmed) return;
    onSearchVariant(trimmed);
  };

  const activeMode = config?.effective_mode ?? config?.mode ?? prediction?.inference_mode ?? 'simulation';
  const provenance = prediction?.data_provenance ?? 'simulated';

  const provenanceBadge = (() => {
    if (provenance === 'live_api') {
      return {
        label: 'Live AlphaGenome SDK',
        cls: 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300',
        icon: <Cloud className="h-3 w-3 text-emerald-400" />,
      };
    }
    if (provenance === 'cached_live') {
      return {
        label: 'Cached Live SDK',
        cls: 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300',
        icon: <Database className="h-3 w-3 text-cyan-400" />,
      };
    }
    if (activeMode === 'cloud_api') {
      return {
        label: 'Cloud Bridge · Sim',
        cls: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300',
        icon: <Cloud className="h-3 w-3 text-cyan-400" />,
      };
    }
    if (activeMode === 'local_jax') {
      return {
        label: 'Local JAX Engine',
        cls: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
        icon: <Cpu className="h-3 w-3 text-amber-400" />,
      };
    }
    return {
      label: 'Biophysical Sim',
      cls: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
      icon: <Activity className="h-3 w-3 text-emerald-400" />,
    };
  })();

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0B1120]/95 backdrop-blur-md">
      <div className="mx-auto max-w-[1600px] px-3 py-2.5 sm:px-6 sm:py-3">
        {/* Top Row: Brand, Search, Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-500/30 bg-gradient-to-br from-cyan-500/20 via-emerald-500/15 to-slate-900 shadow-lg shadow-cyan-950/30 sm:h-10 sm:w-10">
              <Dna className="h-5 w-5 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-slate-100 sm:text-base">
                  AlphaGenome 2 <span className="text-cyan-400">Studio</span>
                </h1>
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${provenanceBadge.cls}`}
                  title={prediction?.provenance_detail ?? config?.status_message ?? '資料來源狀態'}
                >
                  {provenanceBadge.icon}
                  <span className="hidden md:inline">{provenanceBadge.label}</span>
                  <span className="md:hidden">
                    {provenance === 'live_api'
                      ? 'Live'
                      : provenance === 'cached_live'
                        ? 'Cached'
                        : 'Sim'}
                  </span>
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-400 sm:block">
                單細胞調控機轉 · 3D 口袋 · AI 靶點驗證工作站 v3.0
              </p>
            </div>
          </div>

          {/* Search Bar */}
          <form onSubmit={handleSubmit} className="order-3 flex w-full max-w-md flex-1 items-center gap-1.5 lg:order-2 lg:mx-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                ref={searchInputRef}
                type="text"
                value={queryInput}
                onChange={(e) => setQueryInput(e.target.value)}
                placeholder="按 / 搜尋：基因 (IL23R)、rsID 或 chr:pos:ref:alt..."
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900/90 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 transition focus:border-cyan-500 focus:outline-none sm:py-2"
              />
            </div>
            <button
              type="submit"
              disabled={loading || !queryInput.trim()}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-50 sm:py-2"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              <span>預測</span>
            </button>
          </form>

          {/* Right Controls */}
          <div className="order-2 flex flex-wrap items-center gap-1.5 lg:order-3">
            <button
              type="button"
              onClick={onOpenCompare}
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/20"
              title="多變異並排精細定位比較"
            >
              <GitCompare className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">並排比較</span>
            </button>

            <button
              type="button"
              onClick={onOpenCopilot}
              className="inline-flex items-center gap-1 rounded-lg border border-amber-500/45 bg-amber-500/15 px-2.5 py-1.5 text-xs font-semibold text-amber-200 transition hover:bg-amber-500/25"
              title="開啟 AI 靶點立項助理"
            >
              <Bot className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">AI 助理</span>
            </button>

            <button
              type="button"
              disabled={!prediction || sharing}
              onClick={onShareSnapshot}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
              title="產生可分享永久短網址"
            >
              {sharing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : shareCopied ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Share2 className="h-3.5 w-3.5" />
              )}
              <span className="hidden md:inline">{shareCopied ? '已複製連結' : '分享'}</span>
            </button>

            <button
              type="button"
              onClick={onOpenWorkspace}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
              title="研究工作區與登入"
            >
              <FolderKanban className="h-3.5 w-3.5 text-cyan-300" />
              <span className="hidden sm:inline">{user ? user.display_name : '工作區/登入'}</span>
            </button>

            <button
              type="button"
              onClick={onOpenSettings}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-800 sm:px-2.5"
              title="推論與 BYOK 設定"
            >
              <Settings className="h-3.5 w-3.5 text-slate-300" />
              <span className="hidden xl:inline">設定</span>
            </button>

            <button
              type="button"
              onClick={onToggleTheme}
              className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 transition hover:bg-slate-800"
              title={lightTheme ? '切換深色科研模式' : '切換淺色論文模式'}
            >
              {lightTheme ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
            </button>

            <button
              type="button"
              onClick={onOpenOnboarding}
              className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 transition hover:bg-slate-800"
              title="顯示新手操作導覽"
            >
              <HelpCircle className="h-3.5 w-3.5" />
            </button>

            <div className="relative" ref={dropdownRef}>
              <button
                type="button"
                disabled={!prediction || exporting}
                onClick={() => setExportOpen((prev) => !prev)}
                className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {exporting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Download className="h-3.5 w-3.5" />
                )}
                <span className="hidden sm:inline">Dossier</span>
                <ChevronDown className="h-3 w-3" />
              </button>

              {exportOpen && (
                <div className="absolute right-0 mt-2 w-56 rounded-xl border border-slate-700 bg-[#0F172A] p-1.5 shadow-2xl shadow-black/60">
                  <button
                    type="button"
                    onClick={() => {
                      setExportOpen(false);
                      onExportDossier('markdown');
                    }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-slate-800"
                  >
                    <FileText className="h-4 w-4 text-emerald-400" />
                    <div>
                      <div className="font-semibold">Markdown 完整報告 (.md)</div>
                      <div className="text-[11px] text-slate-400">含機轉摘要、ISM 與成藥性</div>
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setExportOpen(false);
                      onExportDossier('json');
                    }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-slate-800"
                  >
                    <FileJson className="h-4 w-4 text-cyan-400" />
                    <div>
                      <div className="font-semibold">JSON 結構化數據 (.json)</div>
                      <div className="text-[11px] text-slate-400">適合下游分析與管線整合</div>
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setExportOpen(false);
                      onExportDossier('csv');
                    }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-slate-800"
                  >
                    <Table className="h-4 w-4 text-amber-400" />
                    <div>
                      <div className="font-semibold">CSV 靶點摘要表 (.csv)</div>
                      <div className="text-[11px] text-slate-400">相容 Excel 與生信表格</div>
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setExportOpen(false);
                      onExportDossier('html');
                    }}
                    className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-slate-800"
                  >
                    <Printer className="h-4 w-4 text-rose-400" />
                    <div>
                      <div className="font-semibold">立項簡報 (HTML / 列印 PDF)</div>
                      <div className="text-[11px] text-slate-400">一鍵開新頁列印或存成 PDF</div>
                    </div>
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Bottom Row: 4 Benchmark Case Switchers + Active Variant Context Strip */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="hidden text-[11px] font-semibold uppercase tracking-wider text-slate-400 sm:inline">
              標竿案例:
            </span>
            {DEFAULT_QUICK_CASES.map((item) => {
              const matched = cases.find((c) => c.case_id === item.case_id);
              const isActive = activeCaseId === item.case_id;
              return (
                <button
                  key={item.case_id}
                  type="button"
                  disabled={loading}
                  onClick={() => onSelectCase(item.case_id)}
                  title={matched?.title ?? item.label}
                  className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                    isActive
                      ? `${item.badgeColor} ring-1 ring-current/40`
                      : 'border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700 hover:bg-slate-800/80'
                  }`}
                >
                  <span className="font-semibold">{item.label}</span>
                  <span className="hidden text-[10px] opacity-80 sm:inline">{item.sub}</span>
                </button>
              );
            })}
          </div>

          {prediction && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="rounded border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-genomic text-slate-300">
                {prediction.variant.chrom}:{prediction.variant.pos.toLocaleString()}{' '}
                {prediction.variant.ref}&gt;{prediction.variant.alt}
              </span>
              <span className="rounded border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-genomic text-cyan-300">
                {prediction.variant.rsid ?? prediction.variant.variant_id}
              </span>
              <span
                className={`rounded border px-2 py-0.5 font-genomic font-semibold ${
                  prediction.target_gene.direction === 'upregulation'
                    ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                    : 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                }`}
              >
                {prediction.target_gene.symbol}{' '}
                {prediction.target_gene.log2_fc >= 0 ? '+' : ''}
                {prediction.target_gene.log2_fc.toFixed(2)} log₂FC (P=
                {(prediction.target_gene.causal_prob * 100).toFixed(0)}%)
              </span>
            </div>
          )}
        </div>
      </div>
    </header>
  );
};
