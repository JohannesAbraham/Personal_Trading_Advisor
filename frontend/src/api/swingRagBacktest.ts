import type {
  BacktestSummary,
  MetaModelReadiness,
  MetaModelTrainingReport,
  RagAnswerResponse,
  RagClearJobsResponse,
  RagIndexedDocumentSummary,
  RagIngestionJobView,
  RagParserMode,
  RagUploadBatchResponse,
  SwingChartBundle,
  SwingScorecardView,
  SwingSignalEvaluation,
} from "../types/market";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
    },
    ...init,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API ${response.status}: ${detail || response.statusText}`);
  }
  return (await response.json()) as T;
}

export function fetchSwingSignals(): Promise<SwingSignalEvaluation[]> {
  return requestJson<SwingSignalEvaluation[]>("/api/swing/signals");
}

export function fetchSwingChart(
  symbol: string,
  timeframe: "ONE_HOUR" | "ONE_DAY" = "ONE_DAY"
): Promise<SwingChartBundle> {
  return requestJson<SwingChartBundle>(
    `/api/swing/chart/${encodeURIComponent(symbol)}?timeframe=${timeframe}`
  );
}

export async function uploadAnnualReportPdfs(params: {
  symbol: string;
  items: Array<{ file: File; fiscal_year: string }>;
  parser_mode: RagParserMode;
}): Promise<RagUploadBatchResponse> {
  const form = new FormData();
  form.append("symbol", params.symbol);
  form.append("parser_mode", params.parser_mode);
  for (const item of params.items) {
    form.append("files", item.file);
    form.append("fiscal_years", item.fiscal_year.trim() || "FY26");
  }

  const response = await fetch("/api/rag/upload", {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Upload failed (${response.status}): ${detail || response.statusText}`);
  }
  return (await response.json()) as RagUploadBatchResponse;
}

export function fetchRagJobs(
  batchId?: string
): Promise<RagIngestionJobView[]> {
  const qs = batchId ? `?batch_id=${encodeURIComponent(batchId)}` : "";
  return requestJson<RagIngestionJobView[]>(`/api/rag/jobs${qs}`);
}

export function clearRagJobs(params?: {
  include_queued?: boolean;
  include_failed?: boolean;
}): Promise<RagClearJobsResponse> {
  const search = new URLSearchParams();
  if (params?.include_queued !== undefined) {
    search.set("include_queued", String(params.include_queued));
  }
  if (params?.include_failed !== undefined) {
    search.set("include_failed", String(params.include_failed));
  }
  const qs = search.toString() ? `?${search.toString()}` : "";
  return requestJson<RagClearJobsResponse>(`/api/rag/jobs${qs}`, {
    method: "DELETE",
  });
}

export function fetchRagDocuments(
  symbol?: string
): Promise<RagIndexedDocumentSummary[]> {
  const qs = symbol ? `?symbol=${encodeURIComponent(symbol)}` : "";
  return requestJson<RagIndexedDocumentSummary[]>(`/api/rag/documents${qs}`);
}

export function runRagScorecard(symbol: string): Promise<SwingScorecardView> {
  return requestJson<SwingScorecardView>(
    `/api/rag/analyze/${encodeURIComponent(symbol)}`,
    { method: "POST" }
  );
}

export function fetchRagScorecards(
  symbol?: string
): Promise<SwingScorecardView[]> {
  const qs = symbol ? `?symbol=${encodeURIComponent(symbol)}` : "";
  return requestJson<SwingScorecardView[]>(`/api/rag/scorecards${qs}`);
}

export function queryAnnualReportRag(payload: {
  symbol: string;
  question: string;
  fiscal_year?: string;
}): Promise<RagAnswerResponse> {
  return requestJson<RagAnswerResponse>("/api/rag/query", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runVectorBtBacktest(payload: {
  symbol: string;
  strategy_name: "SWING_EMA_PULLBACK" | "INTRADAY_MOMENTUM";
  lookback_days?: number;
}): Promise<BacktestSummary> {
  return requestJson<BacktestSummary>("/api/backtest/run", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchLatestBacktest(): Promise<BacktestSummary | null> {
  return requestJson<BacktestSummary | null>("/api/backtest/latest");
}

export function fetchMetaModelStatus(): Promise<MetaModelReadiness> {
  return requestJson<MetaModelReadiness>("/api/backtest/meta-model/status");
}

export function trainMetaModel(): Promise<MetaModelTrainingReport> {
  return requestJson<MetaModelTrainingReport>("/api/backtest/meta-model/train", {
    method: "POST",
  });
}
