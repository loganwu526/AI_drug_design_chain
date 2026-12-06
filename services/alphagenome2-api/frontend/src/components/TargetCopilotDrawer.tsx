import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Bot, X, Send, Square, Sparkles, Loader2, Cpu, Trash2, Copy, Check, AlertCircle } from 'lucide-react';
import { apiClient, isAbortError } from '../services/apiClient';
import { useAccessibleDialog } from '../hooks/useAccessibleDialog';
import type {
  CellGemmaPerturbResponse,
  CopilotHistoryMessage,
  CopilotResponse,
  DruggabilityResponse,
  ISMResponse,
  TargetStructureMetadata,
  VariantPredictionResponse,
} from '../types/api';

interface TargetCopilotDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  prediction: VariantPredictionResponse | null;
  druggability: DruggabilityResponse | null;
  ism: ISMResponse | null;
  structure: TargetStructureMetadata | null;
  perturbation?: CellGemmaPerturbResponse | null;
}

interface ChatEntry {
  id: string;
  role: 'user' | 'assistant' | 'divider';
  text: string;
  gene?: string;
  meta?: Partial<CopilotResponse>;
  streaming?: boolean;
}

export const TargetCopilotDrawer: React.FC<TargetCopilotDrawerProps> = ({
  isOpen,
  onClose,
  prediction,
  druggability,
  ism,
  structure,
  perturbation,
}) => {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<ChatEntry[]>([]);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const dialogRef = useAccessibleDialog(isOpen, onClose);
  const bottomRef = useRef<HTMLDivElement>(null);
  const lastGeneRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const gene = prediction?.target_gene.symbol ?? 'Target';

  // Insert visual divider when user switches to a different target gene
  useEffect(() => {
    if (!prediction) return;
    const nextGene = prediction.target_gene.symbol;
    if (lastGeneRef.current && lastGeneRef.current !== nextGene && history.length > 0) {
      setHistory((prev) => [
        ...prev,
        {
          id: `div_${Date.now()}`,
          role: 'divider',
          text: `已切換研究靶點至 ${nextGene} (${prediction.variant.rsid ?? prediction.variant.variant_id})`,
          gene: nextGene,
        },
      ]);
    }
    lastGeneRef.current = nextGene;
  }, [prediction, history.length]);

  // Auto-scroll to newest message
  useEffect(() => {
    if (isOpen) {
      bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [history, loading, isOpen]);

  // Abort in-flight stream on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  if (!isOpen) return null;

  const quickPrompts = [
    `請評估 ${gene} 的 Go/No-Go 立項可行性`,
    `針對 ${gene} 設計 3 步驟濕實驗 (CRISPR) 驗證計畫`,
    `分析 ${gene} 的藥物模態方向與 3D 口袋成藥優勢`,
    `評估 ${gene} 的心肝腎腦脫靶毒性與減毒遞送策略`,
    ...(perturbation
      ? [
          `結合 CellGemma 對 ${perturbation.perturbation_name} 的殘差基因變化，評估治療逆轉機制`,
        ]
      : []),
  ];

  const handleCopyMarkdown = async (id: string, text: string) => {
    if (!navigator.clipboard?.writeText) return;
    await navigator.clipboard.writeText(text).catch(() => undefined);
    setCopiedId(id);
    setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 2000);
  };

  const handleClearHistory = () => {
    abortRef.current?.abort();
    setHistory([]);
    setError(null);
    setLoading(false);
  };

  const askQuestion = async (promptText: string) => {
    if (!prediction || !promptText.trim() || loading) return;
    const clean = promptText.trim();

    // Build recent multi-turn conversation history for the active gene
    const recentHistory: CopilotHistoryMessage[] = history
      .filter((entry) => entry.role === 'user' || entry.role === 'assistant')
      .slice(-8)
      .map((entry) => ({
        role: entry.role as 'user' | 'assistant',
        content: entry.text,
      }));

    const userMsg: ChatEntry = { id: `u_${Date.now()}`, role: 'user', text: clean, gene };
    const assistantId = `a_${Date.now() + 1}`;
    setHistory((prev) => [...prev, userMsg]);
    setQuestion('');
    setLoading(true);
    setError(null);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const payload = {
      question: clean,
      case_data: prediction,
      druggability_data: druggability,
      ism_data: ism,
      structure_data: structure,
      perturbation_data: perturbation ?? null,
      history: recentHistory,
    };

    try {
      let receivedStream = false;
      const streamed = await apiClient.streamCopilotAnalyze(
        payload,
        {
          onMeta: (meta) => {
            receivedStream = true;
            setHistory((prev) => {
              const exists = prev.some((m) => m.id === assistantId);
              if (exists) {
                return prev.map((m) => (m.id === assistantId ? { ...m, meta: { ...m.meta, ...meta } } : m));
              }
              return [
                ...prev,
                {
                  id: assistantId,
                  role: 'assistant',
                  text: '',
                  gene,
                  meta,
                  streaming: true,
                },
              ];
            });
          },
          onChunk: (chunkText) => {
            receivedStream = true;
            setHistory((prev) => {
              const exists = prev.some((m) => m.id === assistantId);
              if (!exists) {
                return [
                  ...prev,
                  {
                    id: assistantId,
                    role: 'assistant',
                    text: chunkText,
                    gene,
                    streaming: true,
                  },
                ];
              }
              return prev.map((m) =>
                m.id === assistantId ? { ...m, text: m.text + chunkText } : m
              );
            });
          },
          onDone: (donePayload) => {
            setHistory((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      meta: {
                        ...m.meta,
                        suggested_followups:
                          donePayload.suggested_followups ?? m.meta?.suggested_followups ?? [],
                      },
                    }
                  : m
              )
            );
          },
          onError: (errMsg) => {
            setError(errMsg);
            setHistory((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m))
            );
          },
        },
        controller.signal
      );

      if (!streamed && !receivedStream) {
        const res = await apiClient.analyzeWithCopilot(payload, controller.signal);
        const aiMsg: ChatEntry = {
          id: assistantId,
          role: 'assistant',
          text: res.answer_markdown,
          gene,
          meta: res,
          streaming: false,
        };
        setHistory((prev) => [...prev, aiMsg]);
      } else {
        setHistory((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m))
        );
      }
    } catch (err) {
      if (!isAbortError(err)) {
        setError(err instanceof Error ? err.message : 'AI 靶點助理回應失敗');
      }
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
      }
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="copilot-drawer-title"
        tabIndex={-1}
        className="flex h-full w-full max-w-xl flex-col border-l border-slate-800 bg-[#0B1120] shadow-2xl focus:outline-none"
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-500/40 bg-amber-500/15 text-amber-300">
              <Bot className="h-5 w-5" />
            </div>
            <div>
              <h2 id="copilot-drawer-title" className="text-sm font-bold text-slate-100">
                AI 靶點立項助理 (Target Co-pilot · {gene})
              </h2>
              <p className="text-[11px] text-slate-400">
                綜合 AlphaGenome 2、Open Targets、ChEMBL 與 3D 口袋進行轉譯推理
              </p>
              {perturbation && (
                <div className="mt-1 inline-flex items-center gap-1 rounded-full border border-fuchsia-500/40 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-medium text-fuchsia-200">
                  已附帶 CellGemma 模擬：{perturbation.perturbation_name} (Reversal{' '}
                  {perturbation.disease_reversal_score >= 0 ? '+' : ''}
                  {perturbation.disease_reversal_score.toFixed(1)})
                </div>
              )}
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            {history.length > 0 && (
              <button
                type="button"
                onClick={handleClearHistory}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                title="清除對話紀錄"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>清除</span>
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="關閉 AI 靶點立項助理"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* Quick Prompts */}
        <div className="border-b border-slate-800/80 bg-slate-950/60 px-5 py-3">
          <div className="mb-2 text-[11px] font-semibold text-slate-400">一鍵專家評估提問：</div>
          <div className="flex flex-wrap gap-1.5">
            {quickPrompts.map((p) => (
              <button
                key={p}
                type="button"
                disabled={loading || !prediction}
                onClick={() => void askQuestion(p)}
                className="rounded-lg border border-slate-700/90 bg-slate-900 px-2.5 py-1 text-[11px] text-cyan-200 transition hover:border-cyan-500/50 hover:bg-cyan-500/10 disabled:opacity-50"
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        {/* Chat History */}
        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {history.length === 0 && (
            <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 text-xs leading-relaxed text-slate-300">
              <div className="mb-1.5 flex items-center gap-1.5 font-semibold text-amber-300">
                <Sparkles className="h-4 w-4" />
                <span>雙軌 AI 靶點推理引擎就緒（支援多輪追問與即時串流）</span>
              </div>
              點擊上方任一評估快捷按鈕，或於下方輸入您的研究問題。系統將結合目前檢視之{' '}
              <span className="font-genomic font-bold text-cyan-300">{gene}</span>{' '}
              定量證據產出繁體中文轉譯評析（若您在設定中填入選配 `GEMINI_API_KEY`，將自動升級為 Gemini Live 深度推理）。
            </div>
          )}

          {history.map((item) => {
            if (item.role === 'divider') {
              return (
                <div key={item.id} className="flex items-center gap-2 py-1 text-[11px] text-slate-400">
                  <div className="h-px flex-1 bg-slate-800" />
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 font-medium text-cyan-300">
                    {item.text}
                  </span>
                  <div className="h-px flex-1 bg-slate-800" />
                </div>
              );
            }

            return (
              <div
                key={item.id}
                className={`rounded-xl border p-3.5 text-xs ${
                  item.role === 'user'
                    ? 'ml-8 border-cyan-500/40 bg-cyan-500/10 text-cyan-100'
                    : 'mr-4 border-slate-800 bg-[#0F172A] text-slate-200'
                }`}
              >
                {item.role === 'assistant' && (
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2 text-[10px]">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {item.meta?.model_name && (
                        <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300">
                          <Cpu className="h-3 w-3" />
                          {item.meta.engine === 'gemini_live'
                            ? `Gemini Live (${item.meta.model_name})`
                            : item.meta.model_name}
                        </span>
                      )}
                      {item.meta?.fallback_reason && (
                        <span
                          className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-genomic text-amber-300"
                          title={`降級原因: ${item.meta.fallback_reason}`}
                        >
                          <AlertCircle className="h-3 w-3" />
                          <span>Fallback: {item.meta.fallback_reason}</span>
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-2">
                      {item.meta?.key_metrics && (
                        <span className="font-genomic text-slate-400">
                          PIP {(item.meta.key_metrics.causal_prob * 100).toFixed(0)}% · Priority{' '}
                          {item.meta.key_metrics.priority_score}/100
                        </span>
                      )}
                      {item.text && (
                        <button
                          type="button"
                          onClick={() => void handleCopyMarkdown(item.id, item.text)}
                          className="inline-flex items-center gap-1 rounded border border-slate-700 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-slate-800"
                          title="複製 Markdown 回覆"
                        >
                          {copiedId === item.id ? (
                            <>
                              <Check className="h-3 w-3 text-emerald-400" />
                              <span>已複製</span>
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              <span>複製</span>
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {item.role === 'user' ? (
                  <div className="whitespace-pre-wrap leading-relaxed">{item.text}</div>
                ) : (
                  <div className="copilot-markdown">
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      components={{
                        table: ({ children, ...props }) => (
                          <div className="my-2 w-full overflow-x-auto">
                            <table {...props}>{children}</table>
                          </div>
                        ),
                      }}
                    >
                      {item.text}
                    </ReactMarkdown>
                    {item.streaming && (
                      <span className="ml-1 inline-block h-3 w-1.5 animate-pulse bg-cyan-400 align-middle" />
                    )}
                  </div>
                )}

                {item.meta?.suggested_followups && item.meta.suggested_followups.length > 0 && (
                  <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-2">
                    {item.meta.suggested_followups.map((f) => (
                      <button
                        key={f}
                        type="button"
                        disabled={loading}
                        onClick={() => void askQuestion(f)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200"
                      >
                        ↳ {f}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}

          {loading && !history.some((m) => m.streaming) && (
            <div className="flex items-center gap-2 text-xs text-cyan-300">
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>正在彙整多模態證據與撰寫靶點建議...</span>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void askQuestion(question);
          }}
          className="border-t border-slate-800 p-4"
        >
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={`詢問關於 ${gene} 的立項評估、濕實驗設計或藥物模態...`}
              className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            {loading ? (
              <button
                type="button"
                onClick={() => {
                  abortRef.current?.abort();
                  setLoading(false);
                  setHistory((prev) => prev.map((m) => (m.streaming ? { ...m, streaming: false } : m)));
                }}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/50 bg-rose-500/15 px-3.5 py-2.5 text-xs font-bold text-rose-200 transition hover:bg-rose-500/25"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>停止生成</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!question.trim() || !prediction}
                className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-amber-300 disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                <span>送出</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
};
