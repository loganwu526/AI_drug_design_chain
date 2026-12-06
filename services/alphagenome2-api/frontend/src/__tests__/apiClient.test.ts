import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  AUTH_EXPIRED_EVENT,
  RATE_LIMITED_EVENT,
  apiClient,
  authStorage,
} from '../services/apiClient';
import type { VariantPredictionResponse } from '../types/api';

const minimalCaseData = {
  case_id: 'case_ibd_ets2',
  title: 'IBD ETS2',
  disease: 'IBD',
  inference_mode: 'simulation',
  variant: {
    variant_id: 'chr21:39099950:T:C',
    chrom: 'chr21',
    pos: 39099950,
    ref: 'T',
    alt: 'C',
    rsid: 'rs2836882',
    consequence: 'enhancer_variant',
  },
  window: { chrom: 'chr21', start: 38600000, end: 39600000, window_size: 1000000 },
  target_gene: {
    symbol: 'ETS2',
    ensembl_id: 'ENSG00000157557',
    tss: 38805308,
    strand: '+',
    biotype: 'protein_coding',
    direction: 'upregulation',
    log2_fc: 2.84,
    causal_prob: 0.97,
  },
  primary_cell_state: {
    cell_state_id: 'Inflammatory_Macrophage',
    label: 'Inflammatory Macrophage',
    tissue: 'Colon',
    lineage: 'Myeloid',
  },
  tracks: {
    positions: [],
    rna_seq: { ref: [], alt: [], delta: [] },
    atac_seq: { ref: [], alt: [], delta: [] },
    h3k27ac: { ref: [], alt: [], delta: [] },
  },
  genes_in_window: [],
  e2g_links: [],
  cell_state_effects: [],
  summary: { headline: 'h', mechanism: 'm', recommended_action: 'r', confidence: 0.97 },
} as VariantPredictionResponse;

describe('apiClient SSE & error interceptors', () => {
  beforeEach(() => {
    authStorage.setToken(null);
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('decodes multi-byte UTF-8 CJK characters split across SSE chunks and handles event: error', async () => {
    const encoder = new TextEncoder();
    const fullStream =
      'event: meta\ndata: {"engine":"gemini_live","model_name":"gemini-2.5-flash"}\n\n' +
      'event: chunk\ndata: {"text":"發炎性腸病靶點驗證"}\n\n' +
      'event: error\ndata: {"message":"上游串流中斷"}\n\n' +
      'event: done\ndata: {"suggested_followups":["下一步濕實驗"]}\n\n';
    const rawBytes = encoder.encode(fullStream);

    // Deliberately split inside a 3-byte UTF-8 CJK character
    const splitAt = fullStream.indexOf('腸') + 1;
    const byteSplit = encoder.encode(fullStream.slice(0, splitAt)).length - 1;
    const part1 = rawBytes.slice(0, byteSplit);
    const part2 = rawBytes.slice(byteSplit);

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(part1);
        controller.enqueue(part2);
        controller.close();
      },
    });

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(stream, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      )
    );

    const chunks: string[] = [];
    const errors: string[] = [];
    let followups: string[] = [];
    let metaModel = '';

    const ok = await apiClient.streamCopilotAnalyze(
      { question: '評估 ETS2', case_data: minimalCaseData },
      {
        onMeta: (m) => {
          metaModel = m.model_name ?? '';
        },
        onChunk: (t) => chunks.push(t),
        onError: (e) => errors.push(e),
        onDone: (d) => {
          followups = d.suggested_followups ?? [];
        },
      }
    );

    expect(ok).toBe(true);
    expect(metaModel).toBe('gemini-2.5-flash');
    expect(chunks.join('')).toBe('發炎性腸病靶點驗證');
    expect(errors).toEqual(['上游串流中斷']);
    expect(followups).toEqual(['下一步濕實驗']);
  });

  it('intercepts 401 by clearing stored token and dispatching ag2:auth-expired', async () => {
    authStorage.setToken('expired_jwt_token');
    const handler = vi.fn();
    window.addEventListener(AUTH_EXPIRED_EVENT, handler);

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: 'Token expired' }), {
          status: 401,
          headers: { 'Content-Type': 'application/json' },
        })
      )
    );

    await expect(apiClient.getMe()).rejects.toThrow('Token expired');
    expect(authStorage.getToken()).toBeNull();
    expect(handler).toHaveBeenCalledTimes(1);

    window.removeEventListener(AUTH_EXPIRED_EVENT, handler);
  });

  it('intercepts 429 with Retry-After header and dispatches ag2:rate-limited', async () => {
    const handler = vi.fn();
    window.addEventListener(RATE_LIMITED_EVENT, handler);

    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: 'Too many requests' }), {
          status: 429,
          headers: {
            'Content-Type': 'application/json',
            'Retry-After': '42',
          },
        })
      )
    );

    await expect(apiClient.getHealth()).rejects.toThrow(/42 秒/);
    expect(handler).toHaveBeenCalledTimes(1);
    const evt = handler.mock.calls[0][0] as CustomEvent<{ retryAfterSeconds: number }>;
    expect(evt.detail.retryAfterSeconds).toBe(42);

    window.removeEventListener(RATE_LIMITED_EVENT, handler);
  });
});
