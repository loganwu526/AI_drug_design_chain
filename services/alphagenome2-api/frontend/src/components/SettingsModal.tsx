import React, { useState, useEffect } from 'react';
import { X, Cpu, Cloud, Activity, CheckCircle2, AlertTriangle, Loader2, Lock, KeyRound } from 'lucide-react';
import { byokStorage } from '../services/apiClient';
import { useAccessibleDialog } from '../hooks/useAccessibleDialog';
import type { EngineConfig, EngineConfigUpdate, InferenceMode } from '../types/api';

interface SettingsModalProps {
  isOpen: boolean;
  config: EngineConfig | null;
  saving: boolean;
  error: string | null;
  onClose: () => void;
  onSave: (payload: EngineConfigUpdate) => Promise<void>;
  onByokUpdated?: () => void;
}

const MODE_OPTIONS: Array<{
  mode: InferenceMode;
  title: string;
  subtitle: string;
  description: string;
  icon: React.ReactNode;
}> = [
  {
    mode: 'simulation',
    title: '生物物理模擬引擎 (Biophysical Simulation)',
    subtitle: '開箱即用 · 確定性零延遲推論',
    description:
      '採用 AlphaGenome 2 校準後之順式調控與單細胞動力學模型，無需外部 API 金鑰即可完整執行 1Mb 軌道、ISM 與 CRISPR 干預模擬。',
    icon: <Activity className="h-5 w-5 text-emerald-400" />,
  },
  {
    mode: 'cloud_api',
    title: 'AlphaGenome Cloud API (Official v2 SDK)',
    subtitle: '需設定 ALPHA_GENOME_API_KEY 或 Vertex AI',
    description:
      '透過官方 alphagenome.models.v2 SDK 連線雲端推論叢集並配合 SQLite 智慧快取；若尚未安裝套件或金鑰限流，系統將安全優雅降級保護工作流程。',
    icon: <Cloud className="h-5 w-5 text-cyan-400" />,
  },
  {
    mode: 'local_jax',
    title: 'Local JAX Checkpoint (On-Premise GPU/TPU)',
    subtitle: '地端私有權重推論',
    description:
      '載入本地端 AlphaGenome 2 JAX/Flax 權重檢查點路徑，適用於機密基因體資料與內部生信算力節點。',
    icon: <Cpu className="h-5 w-5 text-amber-400" />,
  },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  config,
  saving,
  error,
  onClose,
  onSave,
  onByokUpdated,
}) => {
  const [mode, setMode] = useState<InferenceMode>('simulation');
  const [apiKey, setApiKey] = useState('');
  const [vertexProject, setVertexProject] = useState('');
  const [jaxPath, setJaxPath] = useState('');

  // Visitor Session-only BYOK
  const [byokAgKey, setByokAgKey] = useState('');
  const [byokGeminiKey, setByokGeminiKey] = useState('');
  const [byokCgEndpoint, setByokCgEndpoint] = useState('');
  const [byokCgToken, setByokCgToken] = useState('');
  const [byokSavedMsg, setByokSavedMsg] = useState<string | null>(null);
  const dialogRef = useAccessibleDialog(isOpen, onClose);

  useEffect(() => {
    if (isOpen) {
      if (config) {
        setMode(config.mode ?? 'simulation');
        setApiKey('');
        setVertexProject(config.vertex_project ?? '');
        setJaxPath(config.jax_checkpoint_path ?? '');
      }
      setByokAgKey(byokStorage.getAlphaGenomeKey());
      setByokGeminiKey(byokStorage.getGeminiKey());
      setByokCgEndpoint(byokStorage.getCellGemmaEndpoint());
      setByokCgToken(byokStorage.getCellGemmaToken());
      setByokSavedMsg(null);
    }
  }, [config, isOpen]);

  if (!isOpen) return null;

  const isLocked = Boolean(config?.config_locked);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isLocked) return;
    await onSave({
      mode,
      api_key: apiKey.trim() ? apiKey.trim() : undefined,
      vertex_project: vertexProject.trim() ? vertexProject.trim() : undefined,
      jax_checkpoint_path: jaxPath.trim() ? jaxPath.trim() : undefined,
    });
  };

  const handleSaveByok = () => {
    byokStorage.setAlphaGenomeKey(byokAgKey);
    byokStorage.setGeminiKey(byokGeminiKey);
    byokStorage.setCellGemmaEndpoint(byokCgEndpoint);
    byokStorage.setCellGemmaToken(byokCgToken);
    setByokSavedMsg('已暫存於本次瀏覽器 Session（不會上傳儲存至伺服器）');
    onByokUpdated?.();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-black/75 p-4 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        tabIndex={-1}
        className="my-8 w-full max-w-2xl rounded-2xl border border-slate-700/90 bg-[#0F172A] shadow-2xl focus:outline-none"
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div>
            <h2 id="settings-modal-title" className="text-base font-bold text-slate-100">
              推論引擎、API 與自帶金鑰 (BYOK) 設定
            </h2>
            <p className="text-xs text-slate-400">
              檢視伺服器推論引擎狀態，或於本次瀏覽器階段使用您自己的 API 金鑰突破訪客配額
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉推論引擎設定"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-6">
          {isLocked && (
            <div className="flex items-start gap-3 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-200">
              <Lock className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
              <div className="leading-relaxed">
                <span className="font-semibold text-cyan-100">公開雲端託管模式：</span>
                伺服器全域金鑰已由管理員安全鎖定。外部研究員可使用下方「Session BYOK」填入個人金鑰，僅供自己本次連線使用。
              </div>
            </div>
          )}

          {/* Mode Selector Cards */}
          <div className="space-y-2">
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400">
              伺服器推論模式 (Server Inference Mode)
            </label>
            <div className="grid gap-2.5">
              {MODE_OPTIONS.map((opt) => {
                const selected = mode === opt.mode;
                return (
                  <button
                    key={opt.mode}
                    type="button"
                    disabled={isLocked}
                    onClick={() => setMode(opt.mode)}
                    className={`flex items-start gap-3 rounded-xl border p-3 text-left transition ${
                      selected
                        ? 'border-cyan-500/60 bg-cyan-500/10 ring-1 ring-cyan-500/30'
                        : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
                    } ${isLocked ? 'cursor-not-allowed opacity-70' : ''}`}
                  >
                    <div className="mt-0.5 rounded-lg border border-slate-700/80 bg-slate-950 p-1.5">
                      {opt.icon}
                    </div>
                    <div className="flex-1">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-slate-100">{opt.title}</span>
                        {selected && <CheckCircle2 className="h-4 w-4 text-cyan-400" />}
                      </div>
                      <div className="text-[11px] font-medium text-cyan-300/90">{opt.subtitle}</div>
                      <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">{opt.description}</p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {!isLocked && mode === 'cloud_api' && (
            <div className="grid gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  ALPHA_GENOME_API_KEY
                  {config?.api_key_configured && (
                    <span className="ml-2 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                      已設定 ({config.api_key_masked ?? '****'})
                    </span>
                  )}
                </label>
                <input
                  type="password"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="輸入新金鑰（留空則保留目前設定）"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-genomic text-xs text-slate-100"
                />
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Google Cloud Vertex AI Project ID (選填)
                </label>
                <input
                  type="text"
                  value={vertexProject}
                  onChange={(e) => setVertexProject(e.target.value)}
                  placeholder="e.g., ag2-genomics-prod"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-genomic text-xs text-slate-100"
                />
              </div>
            </div>
          )}

          {!isLocked && mode === 'local_jax' && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Local JAX / Orbax Checkpoint Path
              </label>
              <input
                type="text"
                value={jaxPath}
                onChange={(e) => setJaxPath(e.target.value)}
                placeholder="/models/alphagenome2-1mb-v2.orbax"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-genomic text-xs text-slate-100"
              />
            </div>
          )}

          {/* Session BYOK Section (Always available for external researchers) */}
          <div className="rounded-xl border border-amber-500/35 bg-amber-500/5 p-4">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-bold text-amber-300">
                <KeyRound className="h-4 w-4" />
                <span>訪客自帶金鑰 (Session BYOK · 突破 15 次/分限流)</span>
              </div>
              <button
                type="button"
                onClick={handleSaveByok}
                className="rounded-lg border border-amber-500/50 bg-amber-500/15 px-3 py-1 text-[11px] font-bold text-amber-200 hover:bg-amber-500/25"
              >
                套用 Session 金鑰
              </button>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-[11px] text-slate-300">
                  個人 AlphaGenome API Key (選填)
                </label>
                <input
                  type="password"
                  value={byokAgKey}
                  onChange={(e) => setByokAgKey(e.target.value)}
                  placeholder="AIzaSy...（解鎖 120 次/分鐘）"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-genomic text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-300">
                  個人 Gemini API Key (選填 · 啟用 Live Co-pilot)
                </label>
                <input
                  type="password"
                  value={byokGeminiKey}
                  onChange={(e) => setByokGeminiKey(e.target.value)}
                  placeholder="AIzaSy...（留空則用內建生信引擎）"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-genomic text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-300">
                  CellGemma GPU Endpoint URL (選填)
                </label>
                <input
                  type="url"
                  value={byokCgEndpoint}
                  onChange={(e) => setByokCgEndpoint(e.target.value)}
                  placeholder="https://your-cellgemma-worker.example.com"
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-genomic text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-300">
                  CellGemma Worker Token (選填)
                </label>
                <input
                  type="password"
                  value={byokCgToken}
                  onChange={(e) => setByokCgToken(e.target.value)}
                  placeholder="Bearer token..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-genomic text-xs text-slate-100"
                />
              </div>
            </div>
            {byokSavedMsg && (
              <div className="mt-2 text-[11px] text-emerald-300">{byokSavedMsg}</div>
            )}
          </div>

          {config && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-2 text-[11px] text-slate-400">
              <span>
                SDK 狀態:{' '}
                <strong className={config.sdk_available ? 'text-emerald-400' : 'text-amber-300'}>
                  {config.sdk_available ? 'alphagenome SDK 已就緒' : '未安裝 SDK (混合橋接模式)'}
                </strong>
              </span>
              {config.status_message && <span>{config.status_message}</span>}
            </div>
          )}

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex items-center justify-end gap-3 border-t border-slate-800 pt-3">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800"
            >
              關閉
            </button>
            {!isLocked && (
              <button
                type="submit"
                disabled={saving}
                className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
              >
                {saving && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>套用伺服器設定</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
};
