import React, { useEffect, useState } from 'react';
import {
  FileCode2,
  Upload,
  Play,
  Loader2,
  ArrowUpRight,
  ListChecks,
  AlertCircle,
  Database,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type { BatchJob, BatchVariantResult, CellStateEffect } from '../types/api';

interface BatchScreeningCenterProps {
  cellStates: CellStateEffect[];
  onInspectVariant: (result: BatchVariantResult) => void;
}

export const BatchScreeningCenter: React.FC<BatchScreeningCenterProps> = ({
  cellStates,
  onInspectVariant,
}) => {
  const [vcfText, setVcfText] = useState('');
  const [targetCellState, setTargetCellState] = useState('Inflammatory_Macrophage');
  const [diseaseContext, setDiseaseContext] = useState('Inflammatory Bowel Disease');
  const [jobs, setJobs] = useState<BatchJob[]>([]);
  const [activeJob, setActiveJob] = useState<BatchJob | null>(null);
  const [loadingSample, setLoadingSample] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    apiClient
      .listBatchJobs()
      .then((list) => {
        if (!mounted) return;
        setJobs(list);
        if (list.length > 0 && !activeJob) {
          setActiveJob(list[0]);
        }
      })
      .catch(() => {
        // Ignore initial empty queue error
      });
    return () => {
      mounted = false;
    };
  }, []);

  const handleLoadSampleVCF = async () => {
    setLoadingSample(true);
    setError(null);
    try {
      const res = await apiClient.getSampleVCF();
      setVcfText(res.vcf_text);
    } catch (err) {
      setError(err instanceof Error ? err.message : '無法載入範例 GWAS VCF');
    } finally {
      setLoadingSample(false);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setVcfText(reader.result);
      }
    };
    reader.readAsText(file);
  };

  const handleSubmit = async () => {
    if (!vcfText.trim()) {
      setError('請先貼上 VCF 文字、上傳 .vcf 檔案或點選「載入範例 GWAS VCF」');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const job = await apiClient.submitBatchJob({
        vcf_text: vcfText,
        target_cell_state: targetCellState,
        disease_context: diseaseContext,
      });
      setActiveJob(job);
      setJobs((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : '批次篩選任務提交失敗');
    } finally {
      setSubmitting(false);
    }
  };

  const handleSelectJob = async (jobId: string) => {
    try {
      const full = await apiClient.getBatchJob(jobId);
      setActiveJob(full);
    } catch (err) {
      setError(err instanceof Error ? err.message : '無法讀取任務詳情');
    }
  };

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Left: VCF Input & Job Queue */}
      <div className="space-y-4 lg:col-span-5">
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <FileCode2 className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                高通量 GWAS VCF 變異批次篩選
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={loadingSample}
                onClick={handleLoadSampleVCF}
                className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25"
              >
                {loadingSample ? <Loader2 className="h-3 w-3 animate-spin" /> : <Database className="h-3 w-3" />}
                <span>載入範例 GWAS VCF</span>
              </button>
              <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-800">
                <Upload className="h-3 w-3" />
                <span>上傳 .vcf</span>
                <input type="file" accept=".vcf,.txt" onChange={handleFileUpload} className="hidden" />
              </label>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">目標細胞狀態 (Cell State)</label>
              <select
                value={targetCellState}
                onChange={(e) => setTargetCellState(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              >
                {cellStates.length > 0 ? (
                  cellStates.map((cs) => (
                    <option key={cs.cell_state_id} value={cs.cell_state_id}>
                      {cs.label} ({cs.tissue})
                    </option>
                  ))
                ) : (
                  <option value="Inflammatory_Macrophage">Inflammatory_Macrophage</option>
                )}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">疾病研究情境 (Disease Context)</label>
              <input
                type="text"
                value={diseaseContext}
                onChange={(e) => setDiseaseContext(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="mt-3">
            <label className="mb-1 block text-[11px] text-slate-400">
              VCF v4.2 變異內容 (#CHROM POS ID REF ALT QUAL FILTER INFO)
            </label>
            <textarea
              rows={8}
              value={vcfText}
              onChange={(e) => setVcfText(e.target.value)}
              placeholder="貼上 VCF 內容或點選上方「載入範例 GWAS VCF」..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-genomic text-[11px] leading-relaxed text-slate-200 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          {error && (
            <div className="mt-2 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div className="mt-3 flex justify-end">
            <button
              type="button"
              disabled={submitting}
              onClick={handleSubmit}
              className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-60"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              <span>提交 VCF 批次靶點篩選</span>
            </button>
          </div>
        </div>

        {/* Job History Queue */}
        <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4">
          <div className="mb-2.5 flex items-center gap-2">
            <ListChecks className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">批次任務佇列 (SQLite Persisted Jobs)</h3>
          </div>
          {jobs.length === 0 ? (
            <p className="text-xs text-slate-400">尚無歷史任務，請於上方載入 VCF 並提交篩選。</p>
          ) : (
            <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
              {jobs.map((job) => {
                const isActive = activeJob?.job_id === job.job_id;
                return (
                  <button
                    key={job.job_id}
                    type="button"
                    onClick={() => handleSelectJob(job.job_id)}
                    className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
                      isActive
                        ? 'border-cyan-500/60 bg-cyan-500/10'
                        : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
                    }`}
                  >
                    <div>
                      <div className="font-genomic font-bold text-slate-100">{job.job_id}</div>
                      <div className="text-[11px] text-slate-400">
                        {job.disease_context} · {job.target_cell_state}
                      </div>
                    </div>
                    <div className="text-right">
                      <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                        {job.status} ({job.completed_variants}/{job.total_variants})
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Right: Ranked Candidate Target Priority Table */}
      <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-4 shadow-xl lg:col-span-7">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              候選靶點綜合優先級排序表 (Prioritized Target Ranking)
            </h3>
            <p className="text-xs text-slate-400">
              點選任一變異列即可直接跳轉至「工作台 ① 基因組軌道瀏覽器」進行深度機轉剖析
            </p>
          </div>
          {activeJob && (
            <span className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 font-genomic text-xs text-cyan-300">
              Job: {activeJob.job_id} · {activeJob.total_variants} Variants
            </span>
          )}
        </div>

        {!activeJob ? (
          <div className="flex h-72 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/40 p-6 text-center">
            <Database className="mb-2 h-8 w-8 text-slate-600" />
            <p className="text-sm font-medium text-slate-300">尚未選取批次篩選結果</p>
            <p className="mt-1 text-xs text-slate-500">
              點擊左側「載入範例 GWAS VCF」並提交任務，即可獲得 8 個真實 GWAS 位點的多維度成藥排序
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <th className="py-2 pr-2">#</th>
                  <th className="py-2 pr-3">變異 / rsID</th>
                  <th className="py-2 pr-3">靶點基因</th>
                  <th className="py-2 pr-3">方向 / log₂FC</th>
                  <th className="py-2 pr-3">Causal PIP</th>
                  <th className="py-2 pr-3">推薦藥物模態</th>
                  <th className="py-2 pr-3">綜合評分</th>
                  <th className="py-2 text-right">機轉剖析</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {activeJob.results.map((row) => (
                  <tr
                    key={`${row.variant_id}-${row.gene_symbol}`}
                    onClick={() => onInspectVariant(row)}
                    className="cursor-pointer transition hover:bg-cyan-500/5"
                  >
                    <td className="py-2.5 pr-2 font-genomic font-bold text-slate-400">{row.rank}</td>
                    <td className="py-2.5 pr-3">
                      <div className="font-genomic font-semibold text-cyan-300">
                        {row.rsid ?? row.variant_id}
                      </div>
                      <div className="font-genomic text-[10px] text-slate-400">
                        {row.chrom}:{row.pos.toLocaleString()} {row.ref}&gt;{row.alt}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3">
                      <div className="font-genomic font-bold text-slate-100">{row.gene_symbol}</div>
                      {row.top_compound && (
                        <div className="text-[10px] text-slate-400">Lead: {row.top_compound}</div>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 font-genomic">
                      <span
                        className={
                          row.direction === 'upregulation' ? 'text-rose-300' : 'text-cyan-300'
                        }
                      >
                        {row.direction === 'upregulation' ? '↑' : '↓'} {row.log2_fc >= 0 ? '+' : ''}
                        {row.log2_fc.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 font-genomic text-emerald-300">
                      {(row.causal_prob * 100).toFixed(0)}%
                    </td>
                    <td className="py-2.5 pr-3 text-slate-300">
                      <div className="max-w-[180px] truncate" title={row.top_modality}>
                        {row.top_modality}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className="rounded-md border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-genomic font-bold text-emerald-300">
                        {row.priority_score.toFixed(1)}
                      </span>
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onInspectVariant(row);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/25"
                      >
                        <span>剖析</span>
                        <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
