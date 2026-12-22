import type {
  AlertHistoryResponse,
  IngestionSummary,
  NewsEventView,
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

export function fetchNewsEvents(filters?: {
  symbol?: string;
  stage1_status?: string;
  min_materiality?: number;
}): Promise<NewsEventView[]> {
  const params = new URLSearchParams();
  if (filters?.symbol) params.set("symbol", filters.symbol);
  if (filters?.stage1_status) params.set("stage1_status", filters.stage1_status);
  if (filters?.min_materiality !== undefined) {
    params.set("min_materiality", String(filters.min_materiality));
  }
  const qs = params.toString();
  return requestJson<NewsEventView[]>(`/api/news/events${qs ? `?${qs}` : ""}`);
}

export function triggerNewsIngest(): Promise<IngestionSummary> {
  return requestJson<IngestionSummary>("/api/news/ingest", {
    method: "POST",
    body: JSON.stringify({ mode: "live" }),
  });
}

export function fetchAlertsHistory(limit = 30): Promise<AlertHistoryResponse> {
  return requestJson<AlertHistoryResponse>(
    `/api/alerts/history?limit=${limit}`
  );
}
