import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ShieldAlert,
  ShieldX,
} from "lucide-react";
import { CandlestickChart } from "../components/CandlestickChart";
import { useWatchlist } from "../hooks/useMarketData";
import {
  useIntradayChart,
  useIntradaySignals,
  useMarketRegime,
} from "../hooks/useIntraday";
import type {
  IntradaySignalEvaluation,
  MarketRegimeSnapshot,
} from "../types/market";

interface IntradaySignalsPageProps {
  wsSignals: IntradaySignalEvaluation[];
  wsRegime: MarketRegimeSnapshot | null;
}

function statusPillClasses(status: IntradaySignalEvaluation["status"]): string {
  switch (status) {
    case "ALERT_SENT":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "SUPPRESSED":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    default:
      return "border-slate-700 bg-slate-800 text-slate-300";
  }
}

export function IntradaySignalsPage({
  wsSignals,
  wsRegime,
}: IntradaySignalsPageProps) {
  const { data: watchlist = [] } = useWatchlist();
  const equities = useMemo(
    () => watchlist.filter((item) => item.instrumenttype !== "AMXIDX"),
    [watchlist]
  );

  const [selectedSymbol, setSelectedSymbol] = useState("");
  const [timeframe, setTimeframe] = useState<"FIVE_MINUTE" | "THIRTY_MINUTE">(
    "FIVE_MINUTE"
  );
  const [showVwap, setShowVwap] = useState(true);
  const [showEma, setShowEma] = useState(true);
  const [showOrh, setShowOrh] = useState(true);

  useEffect(() => {
    if (equities.length > 0 && !equities.some((e) => e.symbol === selectedSymbol)) {
      setSelectedSymbol(equities[0].symbol);
    } else if (equities.length === 0 && selectedSymbol) {
      setSelectedSymbol("");
    }
  }, [equities, selectedSymbol]);

  const { data: regimeData } = useMarketRegime();
  const { data: queriedSignals = [] } = useIntradaySignals();
  const { data: chartBundle, isLoading: loadingChart } = useIntradayChart(
    selectedSymbol,
    timeframe
  );

  const regime = wsRegime ?? regimeData;

  const mergedSignals = useMemo(() => {
    const byKey = new Map<string, IntradaySignalEvaluation>();
    for (const s of [...wsSignals, ...queriedSignals]) {
      const k = `${s.symbol}:${s.candle_timestamp}`;
      if (!byKey.has(k)) byKey.set(k, s);
    }
    return Array.from(byKey.values()).sort(
      (a, b) =>
        new Date(b.candle_timestamp).getTime() -
        new Date(a.candle_timestamp).getTime()
    );
  }, [wsSignals, queriedSignals]);

  const activeSignal =
    (selectedSymbol
      ? mergedSignals.find((s) => s.symbol === selectedSymbol)
      : undefined) ??
    chartBundle?.latest_signal ??
    null;

  return (
    <div className="space-y-6">
      {/* Controls & Market Regime Banner */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <BarChart3 className="h-4 w-4 text-sky-400" />
            Intraday 4-Pillar Signals (09:25 - 14:30 IST)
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
            {(["FIVE_MINUTE", "THIRTY_MINUTE"] as const).map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => setTimeframe(tf)}
                className={`rounded-md px-2.5 py-1 font-mono transition ${
                  timeframe === tf
                    ? "bg-sky-500/20 text-sky-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tf === "FIVE_MINUTE" ? "5m" : "30m"}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={showVwap}
              onChange={(e) => setShowVwap(e.target.checked)}
              className="accent-amber-400"
            />
            VWAP
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={showEma}
              onChange={(e) => setShowEma(e.target.checked)}
              className="accent-sky-400"
            />
            EMA 20/50
          </label>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={showOrh}
              onChange={(e) => setShowOrh(e.target.checked)}
              className="accent-cyan-400"
            />
            15m ORH/ORL
          </label>
        </div>
      </section>

      {regime?.warning_badge ? (
        <section
          className={`flex items-center gap-2 rounded-xl border px-4 py-2.5 text-xs ${
            regime.suppress_breakouts
              ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
              : "border-amber-500/40 bg-amber-500/15 text-amber-200"
          }`}
        >
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{regime.warning_badge}</span>
          <span className="ml-auto font-mono">
            Nifty ADX(14): {regime.nifty_adx14?.toFixed(1) ?? "—"} · VIX:{" "}
            {regime.india_vix !== null ? regime.india_vix.toFixed(2) : "—"}
          </span>
        </section>
      ) : null}

      {/* Chart + Signal Trade Card */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono font-semibold text-slate-100">
              {selectedSymbol || "No Symbol"} ·{" "}
              {timeframe === "FIVE_MINUTE" ? "5-Minute" : "30-Minute"} + RSI(14)
            </span>
            <span className="font-mono text-slate-400">
              ORH: {chartBundle?.orh?.toFixed(2) ?? "—"} | ORL:{" "}
              {chartBundle?.orl?.toFixed(2) ?? "—"}
            </span>
          </div>

          {!selectedSymbol ? (
            <div className="flex h-[500px] items-center justify-center text-xs text-slate-400">
              No watchlist symbols configured yet. Add symbols from the Dashboard.
            </div>
          ) : loadingChart ? (
            <div className="flex h-[500px] items-center justify-center text-xs text-slate-400">
              Loading TradingView chart &amp; indicator overlays...
            </div>
          ) : !chartBundle || chartBundle.bars.length === 0 ? (
            <div className="flex h-[500px] items-center justify-center text-xs text-slate-400">
              No live or persisted candle data available for {selectedSymbol} yet.
            </div>
          ) : (
            <CandlestickChart
              bars={chartBundle.bars}
              orh={chartBundle.orh}
              orl={chartBundle.orl}
              tradePlan={
                activeSignal?.symbol === selectedSymbol
                  ? activeSignal.trade_plan
                  : null
              }
              showVwap={showVwap}
              showEma={showEma}
              showOrh={showOrh}
            />
          )}
        </section>

        {/* Signal Trade Card */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">
              Signal Trade Card (Alerts Only)
            </h3>
            {activeSignal ? (
              <span
                className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${statusPillClasses(
                  activeSignal.status
                )}`}
              >
                {activeSignal.status}
              </span>
            ) : null}
          </div>

          {!activeSignal ? (
            <div className="py-12 text-center text-xs text-slate-400">
              No live signals evaluated yet.
              <p className="mt-1 text-[11px] text-slate-500">
                Waiting for the next completed 5-minute candle (live evaluations run 09:25 – 14:30 IST).
              </p>
            </div>
          ) : (
            <div className="space-y-4 text-xs">
              <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                <div>
                  <p className="font-mono text-base font-bold text-white">
                    {activeSignal.symbol} · {activeSignal.direction}
                  </p>
                  <p className="text-[11px] text-slate-400">
                    {activeSignal.sector} · LTP Rs {activeSignal.ltp.toFixed(2)}
                  </p>
                </div>
                <div className="text-right">
                  <p className="font-mono text-lg font-bold text-emerald-300">
                    {activeSignal.confluence_score.toFixed(1)}/100
                  </p>
                  <p className="text-[11px] text-slate-400">
                    Threshold &ge; {activeSignal.threshold}
                  </p>
                </div>
              </div>

              {/* 4-Pillar Breakdown */}
              <div className="space-y-2">
                {[
                  {
                    label: "1. 30m EMA 20/50",
                    score: activeSignal.pillars.trend_30m_score,
                    detail: activeSignal.pillars.trend_30m_detail,
                  },
                  {
                    label: "2. VWAP & 15m ORH/ORL",
                    score: activeSignal.pillars.vwap_orh_score,
                    detail: activeSignal.pillars.vwap_orh_detail,
                  },
                  {
                    label: "3. 5m RSI & Divergence",
                    score: activeSignal.pillars.rsi_momentum_score,
                    detail: activeSignal.pillars.rsi_momentum_detail,
                  },
                  {
                    label: "4. RVOL & Catalyst",
                    score: activeSignal.pillars.rvol_catalyst_score,
                    detail: activeSignal.pillars.rvol_catalyst_detail,
                  },
                ].map((p) => (
                  <div
                    key={p.label}
                    className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5"
                  >
                    <div className="flex justify-between font-medium text-slate-200">
                      <span>{p.label}</span>
                      <span className="font-mono text-sky-300">
                        {p.score.toFixed(0)} / 25
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">
                      {p.detail}
                    </p>
                  </div>
                ))}
              </div>

              {/* Safety Gates & Warnings */}
              {activeSignal.suppression_reasons.length > 0 ? (
                <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-rose-200">
                  <p className="flex items-center gap-1.5 font-semibold">
                    <ShieldX className="h-3.5 w-3.5" />
                    Suppressed by Safety Gate
                  </p>
                  <ul className="mt-1 list-disc pl-4 text-[11px]">
                    {activeSignal.suppression_reasons.map((r) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                </div>
              ) : null}

              {activeSignal.sector_overlap_warning ? (
                <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
                  <ShieldAlert className="mr-1 inline h-3.5 w-3.5" />
                  {activeSignal.sector_overlap_warning}
                </div>
              ) : null}

              {activeSignal.depth_check ? (
                <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-[11px]">
                  <span className="text-slate-400">Snap Quote Depth</span>
                  <span className="inline-flex items-center gap-1 font-mono text-slate-200">
                    <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                    {activeSignal.depth_check.action} · Spread{" "}
                    {activeSignal.depth_check.spread_pct.toFixed(3)}%
                  </span>
                </div>
              ) : null}

              {/* ATR Trade Plan */}
              {activeSignal.trade_plan ? (
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3">
                  <p className="mb-2 font-semibold text-emerald-300">
                    Deterministic ATR(14) Plan (Analysis Text Only)
                  </p>
                  <dl className="grid grid-cols-2 gap-2 font-mono text-[11px]">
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
                        {activeSignal.trade_plan.suggested_qty} sh (Rs{" "}
                        {activeSignal.trade_plan.risk_inr.toLocaleString(
                          "en-IN"
                        )}
                        )
                      </dd>
                    </div>
                  </dl>
                </div>
              ) : null}

              {activeSignal.catalyst_summary ? (
                <p className="text-[11px] text-slate-400">
                  <strong className="text-slate-300">Catalyst:</strong>{" "}
                  {activeSignal.catalyst_summary}
                </p>
              ) : null}
            </div>
          )}
        </section>
      </div>

      {/* Evaluated Signals Table */}
      {mergedSignals.length > 0 ? (
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">
            Recent Closed-Candle Evaluations
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2">Symbol</th>
                  <th className="pb-2">Dir</th>
                  <th className="pb-2 text-right">Score</th>
                  <th className="pb-2">Regime</th>
                  <th className="pb-2">Status</th>
                  <th className="pb-2">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {mergedSignals.map((sig, idx) => (
                  <tr
                    key={`${sig.symbol}-${sig.candle_timestamp}-${idx}`}
                    onClick={() => setSelectedSymbol(sig.symbol)}
                    className="cursor-pointer hover:bg-slate-800/40"
                  >
                    <td className="py-2 font-mono font-semibold text-white">
                      {sig.symbol}
                    </td>
                    <td className="py-2 font-mono">{sig.direction}</td>
                    <td className="py-2 text-right font-mono">
                      {sig.confluence_score.toFixed(1)}
                    </td>
                    <td className="py-2">{sig.regime.regime}</td>
                    <td className="py-2">
                      <span
                        className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${statusPillClasses(
                          sig.status
                        )}`}
                      >
                        {sig.status}
                      </span>
                    </td>
                    <td className="py-2 text-slate-400">
                      {sig.suppression_reasons[0] ?? sig.catalyst_summary ?? "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
