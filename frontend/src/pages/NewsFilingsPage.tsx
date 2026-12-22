import { useMemo, useState } from "react";
import {
  BellRing,
  CheckCircle2,
  ExternalLink,
  Filter,
  Newspaper,
  Radio,
  ShieldCheck,
} from "lucide-react";
import {
  useAlertsHistory,
  useIngestNews,
  useNewsEvents,
} from "../hooks/useNews";
import type { NewsEventView } from "../types/market";

interface NewsFilingsPageProps {
  recentWsNews: NewsEventView[];
}

function stage1BadgeStyle(status: string): string {
  switch (status) {
    case "PASSED_ROUTER":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "PASSED_FAIL_OPEN":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "DEDUPED_COSINE":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "BLOCKED_REG30_NOISE":
      return "border-slate-600 bg-slate-800 text-slate-300";
    default:
      return "border-slate-700 bg-slate-900 text-slate-400";
  }
}

function directionBadgeStyle(direction: string | null): string {
  switch (direction) {
    case "BULLISH":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "BEARISH":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    case "MIXED":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    default:
      return "border-slate-700 bg-slate-800 text-slate-300";
  }
}

function formatIst(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return (
    dt.toLocaleString("en-IN", {
      timeZone: "Asia/Kolkata",
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }) + " IST"
  );
}

export function NewsFilingsPage({ recentWsNews }: NewsFilingsPageProps) {
  const [symbolFilter, setSymbolFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [minMateriality, setMinMateriality] = useState<string>("");

  const queryFilters = useMemo(
    () => ({
      symbol: symbolFilter.trim() || undefined,
      stage1_status: statusFilter || undefined,
      min_materiality: minMateriality ? Number(minMateriality) : undefined,
    }),
    [symbolFilter, statusFilter, minMateriality]
  );

  const { data: queriedEvents = [], isLoading } = useNewsEvents(queryFilters);
  const { data: alertsData } = useAlertsHistory(15);
  const ingestMutation = useIngestNews();

  // Merge WebSocket push updates with fetched events cleanly without duplicates
  const mergedEvents = useMemo(() => {
    const byExt = new Map<string, NewsEventView>();
    for (const ev of queriedEvents) {
      byExt.set(ev.external_id, ev);
    }
    for (const ev of recentWsNews) {
      if (!byExt.has(ev.external_id)) {
        if (
          queryFilters.symbol &&
          ev.symbol?.toUpperCase() !== queryFilters.symbol.toUpperCase()
        ) {
          continue;
        }
        if (
          queryFilters.stage1_status &&
          ev.stage1_status !== queryFilters.stage1_status
        ) {
          continue;
        }
        if (
          queryFilters.min_materiality !== undefined &&
          (ev.materiality_score === null ||
            ev.materiality_score < queryFilters.min_materiality)
        ) {
          continue;
        }
        byExt.set(ev.external_id, ev);
      }
    }
    return Array.from(byExt.values()).sort(
      (a, b) =>
        new Date(b.published_at).getTime() - new Date(a.published_at).getTime()
    );
  }, [queriedEvents, recentWsNews, queryFilters]);

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <Newspaper className="h-4 w-4 text-sky-400" />
            Live Filings &amp; Free News Triage (Zero FinBERT Gate)
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Watchlist Filter → SEBI Reg 30 Blocklist → FastEmbed (bge-small)
            Cosine &gt; 0.85 Dedup → Fail-Open Semantic Router → PyMuPDF4LLM +
            Qwen3 8B
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => ingestMutation.mutate()}
            disabled={ingestMutation.isPending}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-100 transition hover:bg-slate-700 disabled:opacity-50"
          >
            <Radio className="h-3.5 w-3.5 text-emerald-400" />
            {ingestMutation.isPending
              ? "Polling Live Feeds..."
              : "Poll BSE / NSE / RSS"}
          </button>
        </div>
      </section>

      {/* Last Ingestion Banner */}
      {ingestMutation.data ? (
        <section className="grid grid-cols-2 gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3 text-xs sm:grid-cols-6">
          <div>
            <span className="text-slate-400">Fetched</span>
            <p className="font-mono text-sm font-semibold text-slate-100">
              {ingestMutation.data.total_fetched}
            </p>
          </div>
          <div>
            <span className="text-slate-400">LLM Scored</span>
            <p className="font-mono text-sm font-semibold text-emerald-300">
              {ingestMutation.data.scored_by_llm}
            </p>
          </div>
          <div>
            <span className="text-slate-400">Reg 30 Blocked</span>
            <p className="font-mono text-sm font-semibold text-slate-200">
              {ingestMutation.data.blocked_reg30_noise}
            </p>
          </div>
          <div>
            <span className="text-slate-400">Cosine Deduped</span>
            <p className="font-mono text-sm font-semibold text-amber-300">
              {ingestMutation.data.deduped_cosine}
            </p>
          </div>
          <div>
            <span className="text-slate-400">Non-Watchlist</span>
            <p className="font-mono text-sm font-semibold text-slate-400">
              {ingestMutation.data.filtered_non_watchlist}
            </p>
          </div>
          <div>
            <span className="text-slate-400">Breaking Alerts (&ge;8)</span>
            <p className="font-mono text-sm font-semibold text-rose-300">
              {ingestMutation.data.breaking_alerts_sent}
            </p>
          </div>
        </section>
      ) : null}

      {/* Filter Bar */}
      <section className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/50 p-3 text-xs">
        <span className="inline-flex items-center gap-1.5 font-medium text-slate-300">
          <Filter className="h-3.5 w-3.5 text-slate-400" />
          Filters:
        </span>

        <input
          type="text"
          value={symbolFilter}
          onChange={(e) => setSymbolFilter(e.target.value)}
          placeholder="Symbol (e.g. LT-EQ)"
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
        />

        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
        >
          <option value="">All Stage 1 Decisions</option>
          <option value="PASSED_ROUTER">PASSED_ROUTER</option>
          <option value="PASSED_FAIL_OPEN">PASSED_FAIL_OPEN</option>
          <option value="DEDUPED_COSINE">DEDUPED_COSINE</option>
          <option value="BLOCKED_REG30_NOISE">BLOCKED_REG30_NOISE</option>
          <option value="FILTERED_NON_WATCHLIST">FILTERED_NON_WATCHLIST</option>
        </select>

        <select
          value={minMateriality}
          onChange={(e) => setMinMateriality(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
        >
          <option value="">Any Materiality</option>
          <option value="8">Breaking (&ge; 8 / 10)</option>
          <option value="6">Medium+ (&ge; 6 / 10)</option>
        </select>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Filings Stream */}
        <section className="space-y-3 lg:col-span-2">
          {isLoading ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-8 text-center text-xs text-slate-400">
              Loading news &amp; filings stream...
            </div>
          ) : mergedEvents.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-8 text-center text-xs text-slate-400">
              No live filings ingested yet. Scheduled polling runs automatically,
              or click <strong className="text-slate-200">Poll BSE / NSE / RSS</strong>{" "}
              above.
            </div>
          ) : (
            mergedEvents.map((ev) => (
              <article
                key={ev.external_id}
                className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 transition hover:border-slate-700"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-xs font-semibold text-white">
                      {ev.symbol ?? "UNMAPPED"}
                    </span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                      {ev.source}
                    </span>
                    <span
                      className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${stage1BadgeStyle(
                        ev.stage1_status
                      )}`}
                    >
                      {ev.stage1_status}
                    </span>
                    {ev.max_cosine_similarity !== null &&
                    ev.max_cosine_similarity !== undefined &&
                    ev.stage1_status === "DEDUPED_COSINE" ? (
                      <span className="font-mono text-[11px] text-amber-300">
                        cos={ev.max_cosine_similarity.toFixed(3)}
                      </span>
                    ) : null}
                  </div>

                  <span className="font-mono text-[11px] text-slate-400">
                    {formatIst(ev.published_at)}
                  </span>
                </div>

                <h3 className="mt-2.5 text-sm font-semibold text-slate-100">
                  {ev.title}
                </h3>

                {ev.summary ? (
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                    {ev.summary}
                  </p>
                ) : null}

                {ev.materiality_score !== null ? (
                  <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
                    <span
                      className={`rounded-md border px-2 py-0.5 font-mono text-xs font-bold ${
                        ev.materiality_score >= 8
                          ? "border-rose-500/50 bg-rose-500/20 text-rose-200"
                          : "border-sky-500/40 bg-sky-500/15 text-sky-200"
                      }`}
                    >
                      Materiality {ev.materiality_score}/10
                    </span>

                    {ev.event_type ? (
                      <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-200">
                        {ev.event_type}
                      </span>
                    ) : null}

                    {ev.intent_direction ? (
                      <span
                        className={`rounded border px-2 py-0.5 font-mono text-[11px] ${directionBadgeStyle(
                          ev.intent_direction
                        )}`}
                      >
                        {ev.intent_direction}
                      </span>
                    ) : null}

                    {ev.priced_in_risk ? (
                      <span className="rounded bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                        Priced-in Risk: {ev.priced_in_risk}
                      </span>
                    ) : null}

                    {ev.breaking_alert_triggered ? (
                      <span className="inline-flex items-center gap-1 rounded-full border border-rose-500/40 bg-rose-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-rose-300">
                        <BellRing className="h-3 w-3" />
                        Breaking Alert Dispatched
                      </span>
                    ) : null}

                    {ev.raw_url ? (
                      <a
                        href={ev.raw_url}
                        target="_blank"
                        rel="noreferrer"
                        className="ml-auto inline-flex items-center gap-1 text-[11px] text-sky-400 hover:underline"
                      >
                        Source <ExternalLink className="h-3 w-3" />
                      </a>
                    ) : null}
                  </div>
                ) : null}

                {ev.key_numbers && Object.keys(ev.key_numbers).length > 0 ? (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {Object.entries(ev.key_numbers).map(([k, v]) => (
                      <span
                        key={k}
                        className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300"
                      >
                        {k}: {String(v)}
                      </span>
                    ))}
                  </div>
                ) : null}
              </article>
            ))
          )}
        </section>

        {/* Telegram Alert Dispatch Panel */}
        <section className="space-y-3">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                Telegram Dispatch Queue
              </h3>
              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                {alertsData?.dry_run ? "DRY RUN" : "LIVE BOT"}
              </span>
            </div>

            <div className="mb-3 flex justify-between rounded-lg bg-slate-950/70 px-3 py-2 text-xs">
              <span className="text-slate-400">Retry Queue Size</span>
              <span className="font-mono font-semibold text-slate-100">
                {alertsData?.retry_queue_size ?? 0}
              </span>
            </div>

            {!alertsData || alertsData.alerts.length === 0 ? (
              <p className="py-4 text-center text-xs text-slate-400">
                No alerts dispatched yet. Breaking filings (&ge;8/10) appear here
                automatically.
              </p>
            ) : (
              <div className="space-y-2.5">
                {alertsData.alerts.map((alert) => (
                  <div
                    key={alert.id}
                    className="rounded-lg border border-slate-800 bg-slate-950/80 p-3 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-slate-100">
                        {alert.alert_type} · {alert.symbol ?? "SYSTEM"}
                      </span>
                      <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-300">
                        <CheckCircle2 className="h-3 w-3" />
                        {alert.telegram_status}
                      </span>
                    </div>
                    {alert.catalyst_summary ? (
                      <p className="mt-1.5 text-[11px] text-slate-300">
                        {alert.catalyst_summary}
                      </p>
                    ) : null}
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
