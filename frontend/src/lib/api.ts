import type {
  AnalyticsResponse,
  AnswerResponse,
  DatasetStats,
  DocContentResponse,
  DocListItem,
  DocumentDetailResponse,
  DocumentsListResponse,
  HealthResponse,
  KnowledgeGraphResponse,
  PredictRequest,
  PredictResponse,
  RetrievalMode,
  SearchResponse,
} from "@/types/api";

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE || "/api-proxy").replace(/\/$/, "");
const DEFAULT_TIMEOUT_MS = 12000;

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const externalSignal = options.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        ...(options.headers || {}),
      },
      cache: "no-store",
    });

    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") msg = body.detail;
        else if (Array.isArray(body?.detail) && body.detail[0]?.msg) msg = body.detail[0].msg;
      } catch {
        // Keep status message.
      }
      throw new ApiError(msg, res.status);
    }

    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error && err.name === "AbortError") {
      throw new ApiError("Request timed out or was cancelled.", 0);
    }
    throw new ApiError("Cannot reach the Haystack FastAPI backend at 127.0.0.1:8000.", 0);
  } finally {
    clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener("abort", onExternalAbort);
  }
}

export const api = {
  health: () => request<HealthResponse>("/health", {}, 5000),
  datasetStats: () => request<DatasetStats>("/dataset/stats"),
  search: (
    params: { query: string; top_k: number; mode: RetrievalMode; category?: string | null },
    signal?: AbortSignal
  ) =>
    request<SearchResponse>(
      "/search",
      { method: "POST", body: JSON.stringify(params), signal },
      15000
    ),
  answer: (
    params: { question: string; mode: RetrievalMode; top_k_docs?: number },
    signal?: AbortSignal
  ) =>
    request<AnswerResponse>(
      "/answer",
      { method: "POST", body: JSON.stringify(params), signal },
      15000
    ),
  predict: (payload: PredictRequest) =>
    request<PredictResponse>("/predict", { method: "POST", body: JSON.stringify(payload) }),
  documents: (params: { q?: string; category?: string; page?: number; page_size?: number }) => {
    const qs = new URLSearchParams();
    if (params.q) qs.set("q", params.q);
    if (params.category && params.category !== "All categories") qs.set("category", params.category);
    qs.set("page", String(params.page ?? 1));
    qs.set("page_size", String(params.page_size ?? 18));
    return request<DocumentsListResponse>(`/documents?${qs.toString()}`);
  },
  documentDetail: (docId: string) =>
    request<DocumentDetailResponse>(`/documents/${encodeURIComponent(docId)}`),
  analytics: () => request<AnalyticsResponse>("/analytics"),
  knowledgeGraph: (maxEdges = 260) =>
    request<KnowledgeGraphResponse>(`/knowledge-graph?max_edges=${maxEdges}`),
  docsList: () => request<{ items: DocListItem[] }>("/docs-list"),
  docContent: (slug: string) =>
    request<DocContentResponse>(`/docs-content/${encodeURIComponent(slug)}`),
};
