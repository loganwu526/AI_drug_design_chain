import React, { useState } from 'react';
import { X, GitCompare, Plus, Trash2, Loader2, ArrowUpRight, AlertTriangle } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { useAccessibleDialog } from '../hooks/useAccessibleDialog';
import type { VariantCompareItem, VariantCompareResponse } from '../types/api';

interface CompareVariantsModalProps {
  isOpen: boolean;
  onClose: () => void;
  defaultCellStateId: string;
  onInspectComparedVariant: (item: VariantCompareItem) => void;
}

const DEFAULT_CANDIDATES = ['rs2836882', 'rs6733839', 'rs7903146', 'IL23R'];

export const CompareVariantsModal: React.FC<CompareVariantsModalProps> = ({
  isOpen,
  onClose,
  defaultCellStateId,
  onInspectComparedVariant,
}) => {
  const [queries, setQueries] = useState<string[]>(DEFAULT_CANDIDATES);
  const [newQuery, setNewQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VariantCompareResponse | null>(null);

  const dialogRef = useAccessibleDialog(isOpen, onClose);

  if (!isOpen) return null;

  const handleAddQuery = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newQuery.trim();
    if (!trimmed) return;
    if (!queries.includes(trimmed) && queries.length < 20) {
      setQueries((prev) => [...prev, trimmed]);
    }
    setNewQuery('');
  };

  const handleRunCompare = async () => {
    if (queries.length === 0 || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.compareVariants({
        queries: queries.map((q) => ({ query: q })),
        cell_state_id: defaultCellStateId || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : '多變異並排比較失敗');
    } finally {
      setLoading(false);
    }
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
        aria-labelledby="compare-modal-title"
        tabIndex={-1}
        className="my-8 w-full max-w-4xl rounded-2xl border border-slate-700/90 bg-[#0F172A] shadow-2xl focus:outline-none"
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <GitCompare className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 id="compare-modal-title" className="text-sm font-bold text-slate-100 sm:text-base">
                多變異並排精細定位比較 (Multi-Variant Fine-Mapping Compare)
              </h2>
              <p className="text-[11px] text-slate-400">
                在同一細胞背景 ({defaultCellStateId}) 下並排比較多個候選變異之因果機率與調控方向
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉多變異比較視窗"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-4 p-6">
          <form onSubmit={handleAddQuery} className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={newQuery}
              onChange={(e) => setNewQuery(e.target.value)}
              placeholder="新增基因、rsID 或 chr:pos:ref:alt（最多 20 筆）..."
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!newQuery.trim() || queries.length >= 20}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-800 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>加入候選</span>
            </button>
            <button
              type="button"
              disabled={loading || queries.length === 0}
              onClick={() => void handleRunCompare()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <GitCompare className="h-3.5 w-3.5" />}
              <span>執行並排比較</span>
            </button>
          </form>

          <div className="flex flex-wrap gap-1.5">
            {queries.map((q) => (
              <span
                key={q}
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 font-genomic text-xs text-cyan-200"
              >
                <span>{q}</span>
                <button
                  type="button"
                  onClick={() => setQueries((prev) => prev.filter((item) => item !== q))}
                  aria-label={`移除 ${q}`}
                  className="text-slate-400 hover:text-rose-300"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {result && (
            <div className="space-y-3">
              <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-200">
                {result.summary}
              </div>

              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-slate-950/70 text-[11px] uppercase text-slate-400">
                      <th className="px-3 py-2">#</th>
                      <th className="px-3 py-2">變異 / 座標</th>
                      <th className="px-3 py-2">目標基因</th>
                      <th className="px-3 py-2">方向 / log₂FC</th>
                      <th className="px-3 py-2">Causal PIP</th>
                      <th className="px-3 py-2">來源</th>
                      <th className="px-3 py-2 text-right">剖析</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/80">
                    {result.items.map((item) => {
                      const isTop = item.variant_id === result.top_causal_variant_id;
                      return (
                        <tr
                          key={`${item.variant_id}-${item.rank}`}
                          className={isTop ? 'bg-emerald-500/5' : 'hover:bg-slate-900/50'}
                        >
                          <td className="px-3 py-2.5 font-genomic font-bold text-slate-400">
                            {item.rank}
                          </td>
                          <td className="px-3 py-2.5 font-genomic">
                            <div className="font-semibold text-cyan-300">{item.variant_id}</div>
                            <div className="text-[10px] text-slate-400">
                              {item.chrom}:{item.pos.toLocaleString()} {item.ref}&gt;{item.alt}
                            </div>
                          </td>
                          <td className="px-3 py-2.5 font-genomic font-bold text-slate-100">
                            {item.gene_symbol}
                          </td>
                          <td className="px-3 py-2.5 font-genomic">
                            <span
                              className={
                                item.direction === 'upregulation' ? 'text-rose-300' : 'text-cyan-300'
                              }
                            >
                              {item.direction === 'upregulation' ? '↑' : '↓'}{' '}
                              {item.log2_fc >= 0 ? '+' : ''}
                              {item.log2_fc.toFixed(2)}
                            </span>
                          </td>
                          <td className="px-3 py-2.5 font-genomic font-bold text-emerald-300">
                            {(item.causal_prob * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2.5 text-[11px] text-slate-400">
                            {item.data_provenance ?? 'simulated'}
                          </td>
                          <td className="px-3 py-2.5 text-right">
                            <button
                              type="button"
                              onClick={() => {
                                onInspectComparedVariant(item);
                                onClose();
                              }}
                              className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
                            >
                              <span>檢視</span>
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
