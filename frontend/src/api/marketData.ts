import type {
  Candle,
  FeedHealth,
  FundamentalsSyncReport,
  MarketDepthSnapshot,
  PreflightReport,
  SyncScripsResponse,
  SystemStatus,
  Timeframe,
  WatchlistInstrument,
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

export function fetchSystemStatus(): Promise<SystemStatus> {
  return requestJson<SystemStatus>("/api/system/status");
}

export function fetchSystemPreflight(): Promise<PreflightReport> {
  return requestJson<PreflightReport>("/api/system/preflight");
}

export function fetchFeedHealth(): Promise<FeedHealth> {
  return requestJson<FeedHealth>("/api/market-data/health");
}

export function reconnectMarketData(): Promise<FeedHealth> {
  return requestJson<FeedHealth>("/api/market-data/reconnect", {
    method: "POST",
  });
}

export function syncScripMaster(): Promise<SyncScripsResponse> {
  return requestJson<SyncScripsResponse>("/api/market-data/sync-scrips", {
    method: "POST",
  });
}

export function fetchWatchlist(): Promise<WatchlistInstrument[]> {
  return requestJson<WatchlistInstrument[]>("/api/market-data/watchlist");
}

export function addWatchlistSymbol(symbol: string): Promise<WatchlistInstrument> {
  return requestJson<WatchlistInstrument>("/api/market-data/watchlist", {
    method: "POST",
    body: JSON.stringify({ symbol }),
  });
}

export function removeWatchlistSymbol(
  symbol: string
): Promise<{ symbol: string; status: string }> {
  return requestJson<{ symbol: string; status: string }>(
    `/api/market-data/watchlist/${encodeURIComponent(symbol)}`,
    { method: "DELETE" }
  );
}

export function syncWatchlistFundamentals(): Promise<FundamentalsSyncReport> {
  return requestJson<FundamentalsSyncReport>("/api/system/sync-fundamentals", {
    method: "POST",
  });
}

export function fetchMarketDepth(symbol: string): Promise<MarketDepthSnapshot> {
  return requestJson<MarketDepthSnapshot>(
    `/api/market-data/depth/${encodeURIComponent(symbol)}`
  );
}

export function fetchCandles(
  symbol: string,
  timeframe: Timeframe = "FIVE_MINUTE",
  limit = 100
): Promise<Candle[]> {
  const params = new URLSearchParams({
    symbol,
    timeframe,
    limit: String(limit),
  });
  return requestJson<Candle[]>(`/api/market-data/candles?${params.toString()}`);
}
