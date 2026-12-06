import React from 'react';
import { CheckCircle2, Clock, Lock, PlayCircle, XCircle } from 'lucide-react';
import type { StageStep } from '../types/chain';

interface PipelineStepperProps {
  stages: StageStep[];
  compact?: boolean;
}

export const PipelineStepper: React.FC<PipelineStepperProps> = ({ stages, compact = false }) => {
  const completedCount = stages.filter((s) => s.status === 'completed').length;
  const pct = Math.round((completedCount / Math.max(1, stages.length)) * 100);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs">
        <span className="font-semibold text-slate-200">
          8 階段科學管線進度 ({completedCount} / {stages.length} 節點完成)
        </span>
        <span className="font-mono text-cyan-300">{pct}%</span>
      </div>

      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800/90">
        <div
          className="h-full rounded-full bg-gradient-to-r from-cyan-500 via-sky-400 to-emerald-400 transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>

      <div
        className={`grid gap-2 ${
          compact ? 'grid-cols-2 md:grid-cols-5' : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-5'
        }`}
      >
        {stages.map((stage) => {
          const isGate = Boolean(stage.isGate);
          let borderCls = 'border-slate-800 bg-slate-900/60 text-slate-400';
          let icon = <Clock className="h-4 w-4 text-slate-500" />;

          if (stage.status === 'completed') {
            borderCls = 'border-emerald-500/35 bg-emerald-950/20 text-emerald-100';
            icon = <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
          } else if (stage.status === 'waiting_gate') {
            borderCls = 'border-amber-500/50 bg-amber-950/25 text-amber-100 shadow-[0_0_15px_rgba(245,158,11,0.12)]';
            icon = <Lock className="h-4 w-4 text-amber-400" />;
          } else if (stage.status === 'running') {
            borderCls = 'border-cyan-500/50 bg-cyan-950/25 text-cyan-100';
            icon = <PlayCircle className="h-4 w-4 animate-pulse text-cyan-400" />;
          } else if (stage.status === 'failed') {
            borderCls = 'border-rose-500/50 bg-rose-950/25 text-rose-100';
            icon = <XCircle className="h-4 w-4 text-rose-400" />;
          }

          return (
            <div
              key={stage.id}
              className={`rounded-xl border p-2.5 transition ${borderCls}`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    {isGate && (
                      <span className="rounded bg-amber-500/20 px-1 py-0.5 font-mono text-[9px] font-bold text-amber-300">
                        HITL
                      </span>
                    )}
                    <span className="truncate text-xs font-semibold">{stage.labelZh}</span>
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[10px] opacity-70">
                    {stage.labelEn}
                  </div>
                </div>
                <div className="shrink-0">{icon}</div>
              </div>
              {!compact && stage.summary && (
                <p className="mt-2 line-clamp-2 text-[11px] leading-snug opacity-80">
                  {stage.summary}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
