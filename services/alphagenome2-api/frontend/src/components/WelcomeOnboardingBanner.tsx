import React from 'react';
import { Sparkles, X, Layers, Compass, Target, Bot, ArrowRight } from 'lucide-react';

interface WelcomeOnboardingBannerProps {
  visible: boolean;
  onDismiss: () => void;
  onJumpToTab: (tab: 'locus' | 'atlas' | 'ism' | 'druggability' | 'batch' | 'cellgemma') => void;
  onOpenCopilot: () => void;
}

export const WelcomeOnboardingBanner: React.FC<WelcomeOnboardingBannerProps> = ({
  visible,
  onDismiss,
  onJumpToTab,
  onOpenCopilot,
}) => {
  if (!visible) return null;

  return (
    <section className="onboarding-banner mb-4 rounded-2xl border border-cyan-500/35 bg-gradient-to-r from-cyan-950/50 via-[#0F172A] to-emerald-950/40 p-4 shadow-xl shadow-cyan-950/20">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-1.5 rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-cyan-200">
            <Sparkles className="h-3 w-3" />
            <span>歡迎來到 AlphaGenome 2 藥物靶點研究平台 v3.0</span>
          </div>
          <h2 className="mt-2 text-sm font-bold text-slate-100 sm:text-base">
            從「GWAS 非編碼變異」到「3D 成藥口袋與立項決策」的端到端研究工作站
          </h2>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            訪客無需登入即可立即體驗全部五大工作台、AlphaFold 3D 結構預覽、真實 `.h5ad` 單細胞條件化與一鍵分享短網址；免費註冊登入後可儲存研究專案並與團隊協作。
          </p>
        </div>

        <button
          type="button"
          onClick={onDismiss}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 transition hover:bg-slate-800"
          title="收合導覽"
        >
          <X className="h-3.5 w-3.5" />
          <span>收合導覽</span>
        </button>
      </div>

      <div className="mt-3.5 grid gap-2.5 sm:grid-cols-3">
        <button
          type="button"
          onClick={() => onJumpToTab('locus')}
          className="group flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left transition hover:border-cyan-500/50 hover:bg-slate-900"
        >
          <div className="flex items-start gap-2.5">
            <div className="mt-0.5 rounded-lg bg-cyan-500/15 p-1.5 text-cyan-300">
              <Layers className="h-4 w-4" />
            </div>
            <div>
              <div className="text-xs font-bold text-slate-100">步驟 1 · 探索 1Mb E2G 軌道</div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                檢視 GWAS 變異如何遠距調控目標基因表達
              </div>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 shrink-0 text-slate-500 transition group-hover:translate-x-0.5 group-hover:text-cyan-300" />
        </button>

        <button
          type="button"
          onClick={() => onJumpToTab('atlas')}
          className="group flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left transition hover:border-emerald-500/50 hover:bg-slate-900"
        >
          <div className="flex items-start gap-2.5">
            <div className="mt-0.5 rounded-lg bg-emerald-500/15 p-1.5 text-emerald-300">
              <Compass className="h-4 w-4" />
            </div>
            <div>
              <div className="text-xs font-bold text-slate-100">步驟 2 · 投射單細胞 .h5ad</div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                定位致病細胞狀態，支援上傳自有 scRNA 數據
              </div>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 shrink-0 text-slate-500 transition group-hover:translate-x-0.5 group-hover:text-emerald-300" />
        </button>

        <button
          type="button"
          onClick={() => {
            onJumpToTab('druggability');
            onOpenCopilot();
          }}
          className="group flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left transition hover:border-amber-500/50 hover:bg-slate-900"
        >
          <div className="flex items-start gap-2.5">
            <div className="mt-0.5 rounded-lg bg-amber-500/15 p-1.5 text-amber-300">
              <Target className="h-4 w-4" />
            </div>
            <div>
              <div className="text-xs font-bold text-slate-100">
                步驟 3 · 3D 口袋 &amp; <Bot className="inline h-3 w-3" /> AI 助理
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                確認藥物模態方向與 AlphaFold 3D 結構口袋
              </div>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 shrink-0 text-slate-500 transition group-hover:translate-x-0.5 group-hover:text-amber-300" />
        </button>
      </div>
    </section>
  );
};
