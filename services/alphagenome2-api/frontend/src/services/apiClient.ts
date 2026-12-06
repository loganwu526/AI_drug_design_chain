import type {
  AdminUsageSummary,
  AuthResponse,
  AuthUser,
  BatchJob,
  BatchSubmitRequest,
  BenchmarkCaseSummary,
  CellGemmaPerturbRequest,
  CellGemmaPerturbResponse,
  CellGemmaScreenRequest,
  CellGemmaScreenResponse,
  CellGemmaStatusResponse,
  CopilotHistoryMessage,
  CopilotResponse,
  DruggabilityResponse,
  EngineConfig,
  EngineConfigUpdate,
  ExportDossierRequest,
  ExportDossierResponse,
  H5ADConditionResponse,
  HealthResponse,
  ISMRequestPayload,
  ISMResponse,
  RegulatoryDirection,
  SampleVCFResponse,
  ScRNAConditionRequest,
  ScRNAConditionResponse,
  ShareCreateResponse,
  ShareSnapshot,
  StructurePDBResponse,
  TargetStructureMetadata,
  VariantCompareResponse,
  VariantPredictionResponse,
  VariantQueryPayload,
  Workspace,
  WorkspaceItem,
  WorkspaceMember,
} from '../types/api';

const API_BASE = '/api/v1';
const TOKEN_KEY = 'ag2_auth_token';
const BYOK_AG_KEY = 'ag2_byok_key';
const BYOK_GEMINI_KEY = 'ag2_gemini_key';
const BYOK_CG_ENDPOINT_KEY = 'ag2_cellgemma_endpoint';
const BYOK_CG_TOKEN_KEY = 'ag2_cellgemma_token';

export const AUTH_EXPIRED_EVENT = 'ag2:auth-expired';
export const RATE_LIMITED_EVENT = 'ag2:rate-limited';

export const authStorage = {
  getToken: (): string | null => {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  setToken: (token: string | null) => {
    try {
      if (token) localStorage.setItem(TOKEN_KEY, token);
      else localStorage.removeItem(TOKEN_KEY);
    } catch {
      // Ignore storage failures
    }
  },
};

export const byokStorage = {
  getAlphaGenomeKey: (): string => {
    try {
      return sessionStorage.getItem(BYOK_AG_KEY) ?? '';
    } catch {
      return '';
    }
  },
  setAlphaGenomeKey: (key: string) => {
    try {
      if (key.trim()) sessionStorage.setItem(BYOK_AG_KEY, key.trim());
      else sessionStorage.removeItem(BYOK_AG_KEY);
    } catch {
      // Ignore storage failures
    }
  },
  getGeminiKey: (): string => {
    try {
      return sessionStorage.getItem(BYOK_GEMINI_KEY) ?? '';
    } catch {
      return '';
    }
  },
  setGeminiKey: (key: string) => {
    try {
      if (key.trim()) sessionStorage.setItem(BYOK_GEMINI_KEY, key.trim());
      else sessionStorage.removeItem(BYOK_GEMINI_KEY);
    } catch {
      // Ignore storage failures
    }
  },
  getCellGemmaEndpoint: (): string => {
    try {
      return sessionStorage.getItem(BYOK_CG_ENDPOINT_KEY) ?? '';
    } catch {
      return '';
    }
  },
  setCellGemmaEndpoint: (url: string) => {
    try {
      if (url.trim()) sessionStorage.setItem(BYOK_CG_ENDPOINT_KEY, url.trim());
      else sessionStorage.removeItem(BYOK_CG_ENDPOINT_KEY);
    } catch {
      // Ignore storage failures
    }
  },
  getCellGemmaToken: (): string => {
    try {
      return sessionStorage.getItem(BYOK_CG_TOKEN_KEY) ?? '';
    } catch {
      return '';
    }
  },
  setCellGemmaToken: (token: string) => {
    try {
      if (token.trim()) sessionStorage.setItem(BYOK_CG_TOKEN_KEY, token.trim());
      else sessionStorage.removeItem(BYOK_CG_TOKEN_KEY);
    } catch {
      // Ignore storage failures
    }
  },
};

class ApiError extends Error {
  status: number;
  detail: string;
  retryAfterSeconds?: number;

  constructor(status: number, detail: string, retryAfterSeconds?: number) {
    super(detail);
    this.status = status;
    this.detail = detail;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

function buildDynamicHeaders(isMultipart = false): Record<string, string> {
  const headers: Record<string, string> = {};
  if (!isMultipart) {
    headers['Content-Type'] = 'application/json';
  }
  const token = authStorage.getToken();
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  const byokAg = byokStorage.getAlphaGenomeKey();
  if (byokAg) {
    headers['X-AlphaGenome-Api-Key'] = byokAg;
  }
  const byokGemini = byokStorage.getGeminiKey();
  if (byokGemini) {
    headers['X-Gemini-Api-Key'] = byokGemini;
  }
  const byokCgEp = byokStorage.getCellGemmaEndpoint();
  if (byokCgEp) {
    headers['X-CellGemma-Endpoint'] = byokCgEp;
  }
  const byokCgTok = byokStorage.getCellGemmaToken();
  if (byokCgTok) {
    headers['X-CellGemma-Token'] = byokCgTok;
  }
  return headers;
}

function handleErrorStatus(status: number, rawDetail: string, retryAfterHeader?: string | null): ApiError {
  if (status === 401) {
    const hadToken = Boolean(authStorage.getToken());
    if (hadToken) {
      authStorage.setToken(null);
      if (typeof window !== 'undefined') {
        window.dispatchEvent(
          new CustomEvent(AUTH_EXPIRED_EVENT, {
            detail: { message: '登入憑證已過期或失效，請重新登入研究員帳號。' },
          })
        );
      }
    }
    return new ApiError(status, rawDetail || '身分驗證失敗，請重新登入。');
  }

  if (status === 429) {
    const parsedRetry = retryAfterHeader ? parseInt(retryAfterHeader, 10) : NaN;
    const retryAfterSeconds = Number.isFinite(parsedRetry) && parsedRetry > 0 ? parsedRetry : 60;
    const friendly = `請求過於頻繁（已達速率上限），請於 ${retryAfterSeconds} 秒後再試，或點擊右上角「設定」填入自帶 API 金鑰 (BYOK) 解鎖高配額。`;
    if (typeof window !== 'undefined') {
      window.dispatchEvent(
        new CustomEvent(RATE_LIMITED_EVENT, {
          detail: { retryAfterSeconds, detail: friendly },
        })
      );
    }
    return new ApiError(status, friendly, retryAfterSeconds);
  }

  return new ApiError(status, `API ${status}: ${rawDetail}`);
}

async function requestJson<T>(path: string, init?: RequestInit, isMultipart = false): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...buildDynamicHeaders(isMultipart),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const errBody = (await response.json()) as { detail?: string; message?: string };
      detail = errBody.detail ?? errBody.message ?? detail;
    } catch {
      // Ignore parse error
    }
    throw handleErrorStatus(response.status, detail, response.headers.get('Retry-After'));
  }

  return (await response.json()) as T;
}

export interface CopilotStreamCallbacks {
  onMeta?: (meta: Partial<CopilotResponse>) => void;
  onChunk?: (text: string) => void;
  onDone?: (payload: { suggested_followups?: string[] }) => void;
  onError?: (message: string) => void;
}

export const apiClient = {
  getHealth: (): Promise<HealthResponse> => requestJson<HealthResponse>('/health'),

  getConfig: (): Promise<EngineConfig> => requestJson<EngineConfig>('/config'),

  updateConfig: (payload: EngineConfigUpdate): Promise<EngineConfig> =>
    requestJson<EngineConfig>('/config', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Auth & Workspaces
  register: (payload: { email: string; password: string; display_name: string }): Promise<AuthResponse> =>
    requestJson<AuthResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  login: (payload: { email: string; password: string }): Promise<AuthResponse> =>
    requestJson<AuthResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  logout: async (): Promise<void> => {
    try {
      await requestJson<{ ok?: boolean; revoked?: boolean }>('/auth/logout', { method: 'POST' });
    } catch {
      // Best-effort server token revocation
    } finally {
      authStorage.setToken(null);
    }
  },

  getMe: (): Promise<{ user: AuthUser }> => requestJson<{ user: AuthUser }>('/auth/me'),

  listWorkspaces: (): Promise<Workspace[]> => requestJson<Workspace[]>('/workspaces'),

  createWorkspace: (payload: { name: string; description?: string; is_team_shared?: boolean }): Promise<Workspace> =>
    requestJson<Workspace>('/workspaces', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listWorkspaceItems: (workspaceId: string): Promise<WorkspaceItem[]> =>
    requestJson<WorkspaceItem[]>(`/workspaces/${encodeURIComponent(workspaceId)}/items`),

  addWorkspaceItem: (
    workspaceId: string,
    payload: {
      title: string;
      gene_symbol: string;
      variant_id: string;
      cell_state_id: string;
      direction: string;
      notes: string;
      snapshot: Record<string, unknown>;
    }
  ): Promise<WorkspaceItem> =>
    requestJson<WorkspaceItem>(`/workspaces/${encodeURIComponent(workspaceId)}/items`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteWorkspaceItem: (workspaceId: string, itemId: string): Promise<{ deleted: boolean }> =>
    requestJson<{ deleted: boolean }>(
      `/workspaces/${encodeURIComponent(workspaceId)}/items/${encodeURIComponent(itemId)}`,
      { method: 'DELETE' }
    ),

  deleteWorkspace: (workspaceId: string): Promise<{ deleted: boolean }> =>
    requestJson<{ deleted: boolean }>(`/workspaces/${encodeURIComponent(workspaceId)}`, {
      method: 'DELETE',
    }),

  listWorkspaceMembers: (workspaceId: string): Promise<WorkspaceMember[]> =>
    requestJson<WorkspaceMember[]>(`/workspaces/${encodeURIComponent(workspaceId)}/members`),

  addWorkspaceMember: (
    workspaceId: string,
    payload: { email?: string; user_id?: string; role: 'editor' | 'viewer' }
  ): Promise<WorkspaceMember> =>
    requestJson<WorkspaceMember>(`/workspaces/${encodeURIComponent(workspaceId)}/members`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  removeWorkspaceMember: (workspaceId: string, userId: string): Promise<{ deleted?: boolean; removed?: boolean }> =>
    requestJson<{ deleted?: boolean; removed?: boolean }>(
      `/workspaces/${encodeURIComponent(workspaceId)}/members/${encodeURIComponent(userId)}`,
      { method: 'DELETE' }
    ),

  compareVariants: (
    payload: { queries: VariantQueryPayload[]; cell_state_id?: string },
    signal?: AbortSignal
  ): Promise<VariantCompareResponse> =>
    requestJson<VariantCompareResponse>('/predict/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  // Share Permalinks & Admin
  createShare: (payload: {
    title: string;
    gene_symbol: string;
    variant_id: string;
    cell_state_id: string;
    snapshot: Record<string, unknown>;
  }): Promise<ShareCreateResponse> =>
    requestJson<ShareCreateResponse>('/shares', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getShare: (shareId: string): Promise<ShareSnapshot> =>
    requestJson<ShareSnapshot>(`/shares/${encodeURIComponent(shareId)}`),

  getAdminUsage: (): Promise<AdminUsageSummary> => requestJson<AdminUsageSummary>('/admin/usage'),

  // Core Genomics & Drug Discovery
  listCases: async (): Promise<BenchmarkCaseSummary[]> => {
    const data = await requestJson<BenchmarkCaseSummary[] | { cases: BenchmarkCaseSummary[] }>('/cases');
    return Array.isArray(data) ? data : data.cases ?? [];
  },

  getCase: (
    caseId: string,
    cellStateId?: string,
    signal?: AbortSignal
  ): Promise<VariantPredictionResponse> => {
    const qs = cellStateId ? `?cell_state_id=${encodeURIComponent(cellStateId)}` : '';
    return requestJson<VariantPredictionResponse>(`/cases/${encodeURIComponent(caseId)}${qs}`, {
      signal,
    });
  },

  predictVariant: (
    payload: VariantQueryPayload,
    signal?: AbortSignal
  ): Promise<VariantPredictionResponse> =>
    requestJson<VariantPredictionResponse>('/predict/variant', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  predictISM: (payload: ISMRequestPayload, signal?: AbortSignal): Promise<ISMResponse> =>
    requestJson<ISMResponse>('/predict/ism', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  predictScRNACondition: (
    payload: ScRNAConditionRequest,
    signal?: AbortSignal
  ): Promise<ScRNAConditionResponse> =>
    requestJson<ScRNAConditionResponse>('/predict/scrna-condition', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  conditionH5AD: (formData: FormData, signal?: AbortSignal): Promise<H5ADConditionResponse> =>
    requestJson<H5ADConditionResponse>(
      '/predict/scrna-h5ad',
      {
        method: 'POST',
        body: formData,
        signal,
      },
      true
    ),

  conditionH5ADWithProgress: (
    formData: FormData,
    onProgress?: (pct: number) => void,
    signal?: AbortSignal
  ): Promise<H5ADConditionResponse> =>
    new Promise<H5ADConditionResponse>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/predict/scrna-h5ad`);

      const headers = buildDynamicHeaders(true);
      for (const [k, v] of Object.entries(headers)) {
        xhr.setRequestHeader(k, v);
      }

      if (signal) {
        if (signal.aborted) {
          reject(new DOMException('Aborted', 'AbortError'));
          return;
        }
        signal.addEventListener('abort', () => xhr.abort(), { once: true });
      }

      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          onProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)));
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as H5ADConditionResponse);
          } catch {
            reject(new ApiError(xhr.status, '無法解析伺服器回傳之 JSON 資料'));
          }
          return;
        }
        let detail = xhr.statusText;
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: string; message?: string };
          detail = parsed.detail ?? parsed.message ?? detail;
        } catch {
          // Ignore parse error
        }
        reject(handleErrorStatus(xhr.status, detail, xhr.getResponseHeader('Retry-After')));
      };

      xhr.onerror = () => reject(new ApiError(0, '網路連線中斷，上傳 .h5ad 失敗'));
      xhr.onabort = () => reject(new DOMException('Aborted', 'AbortError'));
      xhr.send(formData);
    }),

  getDruggability: (
    geneSymbol: string,
    direction: RegulatoryDirection,
    cellState: string,
    causalProb: number,
    signal?: AbortSignal
  ): Promise<DruggabilityResponse> => {
    const params = new URLSearchParams({
      direction,
      cell_state: cellState,
      causal_prob: String(causalProb),
    });
    return requestJson<DruggabilityResponse>(
      `/targets/${encodeURIComponent(geneSymbol)}/druggability?${params.toString()}`,
      { signal }
    );
  },

  getTargetStructure: (
    geneSymbol: string,
    signal?: AbortSignal
  ): Promise<TargetStructureMetadata> =>
    requestJson<TargetStructureMetadata>(`/targets/${encodeURIComponent(geneSymbol)}/structure`, {
      signal,
    }),

  getTargetStructurePdb: (
    geneSymbol: string,
    signal?: AbortSignal
  ): Promise<StructurePDBResponse> =>
    requestJson<StructurePDBResponse>(
      `/targets/${encodeURIComponent(geneSymbol)}/structure/pdb`,
      { signal }
    ),

  analyzeWithCopilot: (
    payload: {
      question: string;
      case_data: VariantPredictionResponse;
      druggability_data?: DruggabilityResponse | null;
      ism_data?: ISMResponse | null;
      structure_data?: TargetStructureMetadata | null;
      perturbation_data?: CellGemmaPerturbResponse | null;
      history?: CopilotHistoryMessage[];
    },
    signal?: AbortSignal
  ): Promise<CopilotResponse> =>
    requestJson<CopilotResponse>('/copilot/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  streamCopilotAnalyze: async (
    payload: {
      question: string;
      case_data: VariantPredictionResponse;
      druggability_data?: DruggabilityResponse | null;
      ism_data?: ISMResponse | null;
      structure_data?: TargetStructureMetadata | null;
      perturbation_data?: CellGemmaPerturbResponse | null;
      history?: CopilotHistoryMessage[];
    },
    callbacks: CopilotStreamCallbacks,
    signal?: AbortSignal
  ): Promise<boolean> => {
    const response = await fetch(`${API_BASE}/copilot/analyze/stream`, {
      method: 'POST',
      headers: {
        ...buildDynamicHeaders(false),
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(payload),
      signal,
    });

    if (response.status === 404 || response.status === 405) {
      return false;
    }

    if (!response.ok) {
      let detail = response.statusText;
      try {
        const errBody = (await response.json()) as { detail?: string; message?: string };
        detail = errBody.detail ?? errBody.message ?? detail;
      } catch {
        // Ignore parse error
      }
      throw handleErrorStatus(response.status, detail, response.headers.get('Retry-After'));
    }

    const contentType = response.headers.get('Content-Type') ?? '';
    if (!contentType.includes('text/event-stream') || !response.body) {
      return false;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let currentEvent = 'message';

    const processBlock = (block: string) => {
      const lines = block.split(/\r?\n/);
      let eventName = currentEvent;
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length === 0) return;
      const rawData = dataLines.join('\n');
      try {
        const parsed = JSON.parse(rawData) as Record<string, unknown>;
        if (eventName === 'meta') {
          callbacks.onMeta?.(parsed as Partial<CopilotResponse>);
        } else if (eventName === 'chunk') {
          const text = typeof parsed.text === 'string' ? parsed.text : '';
          if (text) callbacks.onChunk?.(text);
        } else if (eventName === 'done') {
          callbacks.onDone?.(parsed as { suggested_followups?: string[] });
        } else if (eventName === 'error') {
          const errMsg =
            typeof parsed.message === 'string'
              ? parsed.message
              : typeof parsed.detail === 'string'
                ? parsed.detail
                : '串流分析發生未預期錯誤';
          callbacks.onError?.(errMsg);
        }
      } catch {
        if (eventName === 'error') {
          callbacks.onError?.(rawData || '串流分析發生未預期錯誤');
        }
      }
      currentEvent = 'message';
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() ?? '';
      for (const block of blocks) {
        if (block.trim()) processBlock(block);
      }
    }
    // Flush any trailing multi-byte UTF-8 characters held in TextDecoder
    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const block of buffer.split(/\r?\n\r?\n/)) {
        if (block.trim()) processBlock(block);
      }
    }
    return true;
  },

  getSampleVCF: async (): Promise<SampleVCFResponse> => {
    const data = await requestJson<SampleVCFResponse | string>('/batch/sample-vcf');
    return typeof data === 'string' ? { vcf_text: data } : data;
  },

  submitBatchJob: (payload: BatchSubmitRequest): Promise<BatchJob> =>
    requestJson<BatchJob>('/batch/submit', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listBatchJobs: async (): Promise<BatchJob[]> => {
    const data = await requestJson<BatchJob[] | { jobs: BatchJob[] }>('/batch/jobs');
    return Array.isArray(data) ? data : data.jobs ?? [];
  },

  getBatchJob: (jobId: string): Promise<BatchJob> =>
    requestJson<BatchJob>(`/batch/jobs/${encodeURIComponent(jobId)}`),

  exportDossier: (payload: ExportDossierRequest): Promise<ExportDossierResponse> =>
    requestJson<ExportDossierResponse>('/export/dossier', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getCellGemmaStatus: (signal?: AbortSignal): Promise<CellGemmaStatusResponse> =>
    requestJson<CellGemmaStatusResponse>('/cellgemma/status', { signal }),

  runCellGemmaPerturb: (
    payload: CellGemmaPerturbRequest,
    signal?: AbortSignal
  ): Promise<CellGemmaPerturbResponse> =>
    requestJson<CellGemmaPerturbResponse>('/cellgemma/perturb', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),

  runCellGemmaScreen: (
    payload: CellGemmaScreenRequest,
    signal?: AbortSignal
  ): Promise<CellGemmaScreenResponse> =>
    requestJson<CellGemmaScreenResponse>('/cellgemma/screen', {
      method: 'POST',
      body: JSON.stringify(payload),
      signal,
    }),
};

export { ApiError };
