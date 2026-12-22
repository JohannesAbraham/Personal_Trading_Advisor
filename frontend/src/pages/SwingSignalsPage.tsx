import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ShieldAlert,
  ShieldX,
  TrendingUp,
} from "lucide-react";
import { SwingChart } from "../components/SwingChart";
import { useWatchlist } from "../hooks/useMarketData";
import {
  useSwingChart,
  useSwingSignals,
} from "../hooks/useSwingRagBacktest";
import type { SwingSignalEvaluation } from "../types/market";

function swingStatusClasses(status: SwingSignalEvaluation["status"]): string {
  switch (status) {
    case "ALERT_SENT":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "SUPPRESSED_RED_FLAG":
    case "SUPPRESSED":
      return "border-rose-500/40 bg-rose-500/15 text-rose-200";
    default:
      return "border-slate-700 bg-slate-800 text-slate-300";
  }
}

export function SwingSignalsPage() {
  const { data: watchlist = [] } = useWatchlist();
  const equities = useMemo(
    () => watchlist.filter((item) => item.instrumenttype !== "AMXIDX"),
    [watchlist]
  );

  const [selectedSymbol, setSelectedSymbol] = useState("");
  const [timeframe, setTimeframe] = useState<"ONE_DAY" | "ONE_HOUR">(
    "ONE_DAY"
  );

  useEffect(() => {
    if (equities.length > 0 && !equities.some((e) => e.symbol === selectedSymbol)) {
      setSelectedSymbol(equities[0].symbol);
    } else if (equities.length === 0 && selectedSymbol) {
      setSelectedSymbol("");
    }
  }, [equities, selectedSymbol]);

  const { data: signals = [] } = useSwingSignals();
  const { data: chartBundle, isLoading } = useSwingChart(
    selectedSymbol,
    timeframe
  );

  const activeSignal =
    (selectedSymbol
      ? signals.find((s) => s.symbol === selectedSymbol)
      : undefined) ??
    chartBundle?.latest_signal ??
    null;

  const scorecard = activeSignal?.rag_scorecard ?? chartBundle?.scorecard ?? null;

  return (
    <div className="space-y-6">
      {/* Controls */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <TrendingUp className="h-4 w-4 text-emerald-400" />
            Swing Signals (1H / Daily · Gated by Annual Report RAG)
          </h2>

          <select
            value={selectedSymbol}
            onChange={(e) => setSelectedSymbol(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
          >
            {equities.length > 0 ? (
              equities.map((eq) => (
                <option key={eq.symbol} value={eq.symbol}>
                  {eq.symbol} ({eq.sector})
                </option>
              ))
            ) : (
              <option value="">No watchlist symbols</option>
            )}
          </select>

          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            {(["ONE_DAY", "ONE_HOUR"] as const).map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => setTimeframe(tf)}
                className={`rounded-md px-2.5 py-1 font-mono transition ${
                  timeframe === tf
                    ? "bg-emerald-500/20 text-emerald-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tf === "ONE_DAY" ? "Daily" : "1H"}
              </button>
            ))}
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* 1H / Daily Chart */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between text-xs">
            <span className="font-mono font-semibold text-slate-100">
              {selectedSymbol || "No Symbol"} ·{" "}
              {timeframe === "ONE_DAY" ? "Daily" : "1-Hour"} (EMA 20 / 50 / 200)
            </span>
            <span className="font-mono text-slate-400">
              24h Telegram Cooldown Enforced
            </span>
          </div>
          {!selectedSymbol ? (
            <div className="flex h-[430px] items-center justify-center text-xs text-slate-400">
              No watchlist symbols configured yet. Add symbols from the Dashboard.
            </div>
          ) : isLoading ? (
            <div className="flex h-[430px] items-center justify-center text-xs text-slate-400">
              Loading 1H/Daily swing chart...
            </div>
          ) : !chartBundle || chartBundle.bars.length === 0 ? (
            <div className="flex h-[430px] items-center justify-center text-xs text-slate-400">
              No live or persisted Daily/1H candle data available for{" "}
              {selectedSymbol} yet.
            </div>
          ) : (
            <SwingChart
              bars={chartBundle.bars}
              tradePlan={activeSignal?.trade_plan ?? null}
            />
          )}
        </section>

        {/* Swing Trade Card + RAG Scorecard Gate */}
        <section className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                Annual Report RAG Gate
              </h3>
              {scorecard ? (
                <span
                  className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                    scorecard.red_flag_detected
                      ? "border-rose-500/50 bg-rose-500/20 text-rose-200"
                      : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  }`}
                >
                  {scorecard.red_flag_detected ? "RED FLAG" : "CLEAN AUDIT"}
                </span>
              ) : (
                <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">
                  Not Audited Yet
                </span>
              )}
            </div>

            {scorecard ? (
              <div className="space-y-2">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-400">Quality Score</span>
                  <span className="font-bold text-white">
                    {scorecard.overall_quality_score.toFixed(1)} / 10
                  </span>
                </div>
                <div className="flex justify-between font-mono">
                  <span className="text-slate-400">Capex / Growth</span>
                  <span className="text-sky-300">
                    {scorecard.growth_capex_score.toFixed(1)} / 10
                  </span>
                </div>
                <div className="flex justify-between font-mono">
                  <span className="text-slate-400">Fiscal Years</span>
                  <span>{scorecard.fiscal_years_covered.join(", ")}</span>
                </div>
                {scorecard.red_flag_detected ? (
                  <p className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-[11px] text-rose-200">
                    <ShieldAlert className="mr-1 inline h-3.5 w-3.5" />
                    {String(
                      scorecard.red_flag_details.summary ??
                        "Red flag detected in annual report."
                    )}
                  </p>
                ) : (
                  <p className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2 text-[11px] text-emerald-200">
                    <CheckCircle2 className="mr-1 inline h-3.5 w-3.5" />
                    Clean multi-year auditor opinion &amp; execution.
                  </p>
                )}
              </div>
            ) : (
              <p className="text-slate-400">
                Run overnight audit on the{" "}
                <strong className="text-slate-200">Annual Report RAG</strong>{" "}
                tab to populate quality &amp; red-flag gates.
              </p>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">
                Swing Trade Card
              </h3>
              {activeSignal ? (
                <span
                  className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold ${swingStatusClasses(
                    activeSignal.status
                  )}`}
                >
                  {activeSignal.status}
                </span>
              ) : null}
            </div>

            {!activeSignal ? (
              <p className="py-6 text-center text-xs text-slate-400">
                No live signals evaluated yet. Pre-market (08:55 IST) and EOD
                (15:45 IST) swing scans appear here automatically.
              </p>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <div>
                    <p className="font-mono text-sm font-bold text-white">
                      {activeSignal.setup_type}
                    </p>
                    <p className="text-[11px] text-slate-400">
                      LTP Rs{" "}
                      {activeSignal.ltp !== null
                        ? activeSignal.ltp.toFixed(2)
                        : "—"}{" "}
                      · ATR(14) Rs{" "}
                      {activeSignal.atr14 !== null
                        ? activeSignal.atr14.toFixed(2)
                        : "—"}
                    </p>
                  </div>
                  <p className="font-mono text-base font-bold text-emerald-300">
                    {activeSignal.confluence_score.toFixed(0)}/100
                  </p>
                </div>

                {activeSignal.suppression_reasons.length > 0 ? (
                  <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-rose-200">
                    <p className="flex items-center gap-1.5 font-semibold">
                      <ShieldX className="h-3.5 w-3.5" />
                      Telegram Alert Suppressed
                    </p>
                    <ul className="mt-1 list-disc pl-4 text-[11px]">
                      {activeSignal.suppression_reasons.map((r) => (
                        <li key={r}>{r}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}

                {activeSignal.trade_plan ? (
                  <dl className="grid grid-cols-2 gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 font-mono text-[11px]">
                    <div>
                      <dt className="text-slate-400">Entry Zone</dt>
                      <dd className="text-white">
                        {activeSignal.trade_plan.entry_zone_low.toFixed(2)} -{" "}
                        {activeSignal.trade_plan.entry_zone_high.toFixed(2)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">1.5x ATR Stop</dt>
                      <dd className="text-rose-300">
                        Rs {activeSignal.trade_plan.stop_loss.toFixed(2)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Target (1:2)</dt>
                      <dd className="text-emerald-300">
                        Rs {activeSignal.trade_plan.target_price.toFixed(2)}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Suggested Qty</dt>
                      <dd className="text-sky-200">
                        {activeSignal.trade_plan.suggested_qty} sh
                      </dd>
                    </div>
                  </dl>
                ) : null}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
