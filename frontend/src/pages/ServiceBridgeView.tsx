import React, { useState } from 'react';
import { ExternalLink, RefreshCw, Server } from 'lucide-react';
import type { NavModule } from '../types/chain';

interface ServiceBridgeViewProps {
  module: Exclude<NavModule, 'chain'>;
}

const SERVICE_CONFIG: Record<
  Exclude<NavModule, 'chain'>,
  {
    titleZh: string;
    subtitleEn: string;
    healthUrl: string;
    legacyPath: string;
    description: string;
    endpoints: string[];
  }
> = {
  ag2: {
    titleZh: 'AlphaGenome2 靶點與 CellGemma 工作站',
    subtitleEn: 'alphagenome2-api:8000 · /api/ag2/* & /legacy/ag2/*',
    healthUrl: '/api/ag2/api/v1/health',
    legacyPath: '/legacy/ag2/',
    description:
      '提供 1 Mb 基因體調控軌跡預測、靶點可成藥性評估 (Druggability Engine) 及 CellGemma 單細胞擾動虛擬篩選。',
    endpoints: [
      'POST /api/ag2/api/v1/predict/variant',
      'GET  /api/ag2/api/v1/targets/{gene_symbol}/druggability',
      'POST /api/ag2/api/v1/cellgemma/screen',
    ],
  },
  docking: {
    titleZh: 'AI Docking 3D 結構與高通量對接工作站',
    subtitleEn: 'docking-studio:8088 · /api/docking/* & /legacy/docking/*',
    healthUrl: '/api/docking/api/health',
    legacyPath: '/legacy/docking/',
    description:
      '整合盲法結合口袋偵測 (LIGSITE/P2Rank)、CovDocker 共價對接、AutoDock Vina、OpenMM 動力學與 R-Group / MMP 結構優化。',
    endpoints: [
      'POST /api/docking/api/modules/detect-pockets',
      'POST /api/docking/api/jobs/pipeline',
      'POST /api/docking/api/modules/sar-mmp',
    ],
  },
  ddi: {
    titleZh: '台灣健保 DDI 知識圖譜與 GraphRAG 藥師系統',
    subtitleEn: 'ddi-graphrag:8000 · /api/ddi/* & /legacy/ddi/*',
    healthUrl: '/api/ddi/api/health',
    legacyPath: '/legacy/ddi/',
    description:
      '基於 Neo4j + 雙引擎圖譜鏡像執行既有處方 DDI 檢查，以及無狀態 Virtual Drug 2-Hop 臨床交互作用與安全替代藥物檢索。',
    endpoints: [
      'POST /api/ddi/check',
      'POST /api/ddi/virtual-screen',
      'GET  /legacy/ddi/api/health',
    ],
  },
};

export const ServiceBridgeView: React.FC<ServiceBridgeViewProps> = ({ module }) => {
  const cfg = SERVICE_CONFIG[module];
  const [probeStatus, setProbeStatus] = useState<string>('尚未探測');
  const [probing, setProbing] = useState(false);

  const handleProbe = async () => {
    setProbing(true);
    try {
      const res = await fetch(cfg.healthUrl);
      if (res.ok) {
        setProbeStatus(`連線正常 (HTTP ${res.status})`);
      } else {
        setProbeStatus(`服務回應 HTTP ${res.status}`);
      }
    } catch {
      setProbeStatus('離線模擬中 (微服務未於本機啟動)');
    } finally {
      setProbing(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-800 bg-[#0c1322] p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-lg font-bold text-white">{cfg.titleZh}</h1>
            <p className="mt-1 font-mono text-xs text-cyan-300">{cfg.subtitleEn}</p>
            <p className="mt-3 max-w-3xl text-xs leading-relaxed text-slate-300">
              {cfg.description}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => void handleProbe()}
              disabled={probing}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-semibold text-slate-200 hover:border-cyan-400/50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${probing ? 'animate-spin' : ''}`} />
              探測服務健康度
            </button>

            <a
              href={cfg.legacyPath}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-3.5 py-2 text-xs font-bold text-slate-950 hover:brightness-110"
            >
              開啟完整原生介面 <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        <div className="mt-5 grid gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-[#080d18] p-4">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
              <Server className="h-4 w-4 text-cyan-400" />
              核心閘道端點契約 (Traefik / Vite Proxy)
            </div>
            <ul className="mt-2.5 space-y-1.5 font-mono text-xs text-cyan-200">
              {cfg.endpoints.map((ep) => (
                <li key={ep} className="rounded bg-slate-900/90 px-2.5 py-1.5">
                  {ep}
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#080d18] p-4">
            <div className="text-xs font-semibold text-slate-200">即時連線狀態</div>
            <div className="mt-3 rounded-lg border border-slate-800 bg-slate-900/90 px-3 py-2.5 font-mono text-xs text-emerald-300">
              {probeStatus}
            </div>
            <p className="mt-2 text-[11px] text-slate-400">
              經由 Traefik Gateway SSO ForwardAuth 與 Docker internal_net 零信任內網隔離保護。
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
