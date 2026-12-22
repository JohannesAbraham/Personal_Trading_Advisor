import type {
  CalendarResponse,
  IntradayChartBundle,
  IntradaySignalEvaluation,
  MarketRegimeSnapshot,
  OutcomesResponse,
  SurveillanceResponse,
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

export function fetchMarketRegime(refresh = false): Promise<MarketRegimeSnapshot> {
  return requestJson<MarketRegimeSnapshot>(
    `/api/intraday/regime?refresh=${String(refresh)}`
  );
}

export function fetchIntradaySignals(): Promise<IntradaySignalEvaluation[]> {
  return requestJson<IntradaySignalEvaluation[]>("/api/intraday/signals");
}

export function fetchIntradayChart(
  symbol: string,
  timeframe: "FIVE_MINUTE" | "THIRTY_MINUTE" = "FIVE_MINUTE",
  limit = 120
): Promise<IntradayChartBundle> {
  const params = new URLSearchParams({
    timeframe,
    limit: String(limit),
  });
  return requestJson<IntradayChartBundle>(
    `/api/intraday/chart/${encodeURIComponent(symbol)}?${params.toString()}`
  );
}

export function fetchTrackerOutcomes(): Promise<OutcomesResponse> {
  return requestJson<OutcomesResponse>("/api/tracker/outcomes");
}

export function fetchSurveillanceList(): Promise<SurveillanceResponse> {
  return requestJson<SurveillanceResponse>("/api/tracker/surveillance");
}

export function syncSurveillanceList(): Promise<SurveillanceResponse> {
  return requestJson<SurveillanceResponse>("/api/tracker/surveillance/sync", {
    method: "POST",
  });
}

export function fetchCalendarAndPulse(): Promise<CalendarResponse> {
  return requestJson<CalendarResponse>("/api/tracker/calendar");
}
