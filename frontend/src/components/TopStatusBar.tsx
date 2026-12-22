import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bell,
  CheckCircle2,
  ClipboardCheck,
  Database,
  RefreshCw,
  ShieldAlert,
  Wifi,
  WifiOff,
  X,
  XCircle,
} from "lucide-react";
import {
  useFeedHealth,
  useReconnectMarketData,
  useSyncScrips,
  useSystemPreflight,
  useSystemStatus,
} from "../hooks/useMarketData";
import { useMarketRegime } from "../hooks/useIntraday";
import type {
  FeedHealth,
  MarketRegimeSnapshot,
  PreflightCheckStatus,
} from "../types/market";

interface TopStatusBarProps {
  wsHealth: FeedHealth | null;
  wsRegime: MarketRegimeSnapshot | null;
  uiWsConnected: boolean;
}

function formatIstTimestamp(isoString: string | null): string {
  if (!isoString) return "No ticks yet";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return "Invalid";
  return parsed.toLocaleTimeString("en-IN", {
    timeZone: "Asia/Kolkata",
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }) + " IST";
}

function regimePillClasses(regime: string | undefined): string {
  switch (regime) {
    case "Trending Bull":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "High-VIX Shock":
      return "border-rose-500/50 bg-rose-500/20 text-rose-200";
    default:
      return "border-amber-500/40 bg-amber-500/15 text-amber-200";
  }
}

function preflightBadgeClasses(status: PreflightCheckStatus | undefined): string {
  switch (status) {
    case "PASS":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "FAIL":
      return "border-rose-500/50 bg-rose-500/20 text-rose-200";
    default:
      return "border-amber-500/40 bg-amber-500/15 text-amber-200";
  }
}

function PreflightStatusIcon({ status }: { status: PreflightCheckStatus }) {
  if (status === "PASS") {
    return <CheckCircle2 className="h-4 w-4 text-emerald-400" />;
  }
  if (status === "FAIL") {
    return <XCircle className="h-4 w-4 text-rose-400" />;
  }
  return <AlertTriangle className="h-4 w-4 text-amber-400" />;
}

export function TopStatusBar({
  wsHealth,
  wsRegime,
  uiWsConnected,
}: TopStatusBarProps) {
  const [preflightOpen, setPreflightOpen] = useState(false);
  const { data: queriedHealth } = useFeedHealth();
  const { data: systemStatus } = useSystemStatus();
  const { data: queriedRegime } = useMarketRegime();
  const preflightQuery = useSystemPreflight(preflightOpen);
  const reconnectMutation = useReconnectMarketData();
  const syncScripsMutation = useSyncScrips();

  const health = wsHealth ?? queriedHealth ?? systemStatus?.feed_health;
  const provider = health?.provider ?? "—";
  const activeRegime =
    wsRegime ?? queriedRegime ?? systemStatus?.regime_detail ?? null;

  return (
    <header className="border-b border-slate-800 bg-slate-900/95 px-4 py-3 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 text-xs font-semibold tracking-wide text-emerald-300">
            <ShieldAlert className="h-3.5 w-3.5" />
            {systemStatus?.app_mode ?? "ALERTS ONLY"}
          </span>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-mono font-semibold uppercase ${
              provider === "angelone"
                ? "border-sky-500/40 bg-sky-500/15 text-sky-300"
                : "border-amber-500/40 bg-amber-500/15 text-amber-300"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            {provider}
          </span>

          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1 text-xs text-slate-300">
            <span className="inline-flex items-center gap-1">
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.session_active ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
              Session: {health?.session_active ? "Active" : "Down"}
            </span>
            <span className="text-slate-600">|</span>
            <span className="inline-flex items-center gap-1">
              {health?.websocket_connected && uiWsConnected ? (
                <Wifi className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <WifiOff className="h-3.5 w-3.5 text-amber-400" />
              )}
              Feed WS: {health?.websocket_connected ? "Live" : "Idle"}
            </span>
            <span className="text-slate-600">|</span>
            <span className="font-mono">
              Subs: {health?.subscribed_count ?? 0}
            </span>
            <span className="text-slate-600">|</span>
            <span className="font-mono">
              Last Tick: {formatIstTimestamp(health?.last_tick_at ?? null)}
            </span>
            {health?.is_stale ? (
              <span className="rounded bg-rose-500/20 px-1.5 py-0.5 font-semibold text-rose-300">
                STALE
              </span>
            ) : null}
            {health?.degraded ? (
              <span
                title={health.degraded_reason ?? "Feed degraded"}
                className="rounded bg-amber-500/20 px-1.5 py-0.5 font-semibold text-amber-300"
              >
                DEGRADED
              </span>
            ) : null}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            title={activeRegime?.warning_badge ?? "Nifty 50 + India VIX Regime"}
            className={`rounded-lg border px-2.5 py-1 text-xs ${regimePillClasses(
              activeRegime?.regime
            )}`}
          >
            Regime:{" "}
            <strong className="font-mono">
              {activeRegime
                ? `${activeRegime.regime} · Nifty ${
                    activeRegime.nifty_ltp !== null
                      ? activeRegime.nifty_ltp.toFixed(0)
                      : "—"
                  } · VIX ${
                    activeRegime.india_vix !== null
                      ? activeRegime.india_vix.toFixed(2)
                      : "—"
                  }`
                : systemStatus?.regime_status ?? "EVALUATING"}
            </strong>
          </span>

          <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1 text-xs text-slate-300">
            <Bell className="h-3.5 w-3.5 text-sky-400" />
            Telegram:{" "}
            <strong className="font-mono text-slate-100">
              {systemStatus?.telegram_status ?? "—"}
            </strong>
          </span>

          <button
            type="button"
            onClick={() => reconnectMutation.mutate()}
            disabled={reconnectMutation.isPending}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-100 transition hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${
                reconnectMutation.isPending ? "animate-spin" : ""
              }`}
            />
            {reconnectMutation.isPending ? "Reconnecting..." : "Reconnect"}
          </button>

          <button
            type="button"
            onClick={() => syncScripsMutation.mutate()}
            disabled={syncScripsMutation.isPending}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50"
          >
            <Database className="h-3.5 w-3.5" />
            {syncScripsMutation.isPending
              ? "Syncing..."
              : syncScripsMutation.data
                ? `Synced (${syncScripsMutation.data.synced_count})`
                : "Sync Scrips"}
          </button>

          <button
            type="button"
            onClick={() => setPreflightOpen((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              preflightOpen
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
            }`}
          >
            <ClipboardCheck className="h-3.5 w-3.5" />
            Preflight
            {preflightQuery.data ? (
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-mono font-semibold ${preflightBadgeClasses(
                  preflightQuery.data.overall_status
                )}`}
              >
                {preflightQuery.data.overall_status}
              </span>
            ) : null}
          </button>
        </div>
      </div>

      {preflightOpen ? (
        <div className="mx-auto mt-3 max-w-7xl rounded-xl border border-slate-800 bg-slate-950/90 p-4 shadow-xl">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-sm font-semibold text-slate-100">
                Live Cutover System Preflight
              </span>
              {preflightQuery.data ? (
                <>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-mono font-semibold ${preflightBadgeClasses(
                      preflightQuery.data.overall_status
                    )}`}
                  >
                    {preflightQuery.data.overall_status}
                  </span>
                  <span className="text-xs text-slate-400">
                    Mode:{" "}
                    <strong className="font-mono text-slate-200">
                      {preflightQuery.data.market_data_provider}
                    </strong>{" "}
                    · Live Ready:{" "}
                    <strong className="font-mono text-slate-200">
                      {preflightQuery.data.ready_for_live_cutover ? "YES" : "NO"}
                    </strong>{" "}
                    · Checked {formatIstTimestamp(preflightQuery.data.checked_at)}
                  </span>
                </>
              ) : null}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void preflightQuery.refetch()}
                disabled={preflightQuery.isFetching}
                className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/25 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${
                    preflightQuery.isFetching ? "animate-spin" : ""
                  }`}
                />
                {preflightQuery.isFetching ? "Running Checks..." : "Run Preflight Check"}
              </button>
              <button
                type="button"
                aria-label="Close preflight panel"
                onClick={() => setPreflightOpen(false)}
                className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {preflightQuery.isError ? (
            <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              Preflight request failed:{" "}
              {preflightQuery.error instanceof Error
                ? preflightQuery.error.message
                : "Unknown error"}
            </div>
          ) : null}

          {preflightQuery.isLoading && !preflightQuery.data ? (
            <div className="mt-3 text-xs text-slate-400">
              Running DB Policy, Ollama, Market Data, and Telegram diagnostics...
            </div>
          ) : null}

          {preflightQuery.data ? (
            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
              {preflightQuery.data.checks.map((item) => (
                <div
                  key={item.key}
                  className="rounded-lg border border-slate-800 bg-slate-900/80 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <PreflightStatusIcon status={item.status} />
                      <span className="text-xs font-semibold text-slate-100">
                        {item.title}
                      </span>
                    </div>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] font-mono font-semibold ${preflightBadgeClasses(
                        item.status
                      )}`}
                    >
                      {item.status}
                    </span>
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-slate-300">
                    {item.summary}
                  </p>
                </div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
    </header>
  );
}
