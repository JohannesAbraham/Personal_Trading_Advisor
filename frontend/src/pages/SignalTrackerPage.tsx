import { useEffect, useState } from "react";
import {
  Activity,
  Calendar,
  ClipboardList,
  Cpu,
  Globe,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import { useAlertsHistory } from "../hooks/useNews";
import { useWatchlist } from "../hooks/useMarketData";
import {
  useCalendarAndPulse,
  useSurveillanceList,
  useSyncSurveillance,
  useTrackerOutcomes,
} from "../hooks/useIntraday";
import {
  useLatestBacktest,
  useMetaModelStatus,
  useRunVectorBtBacktest,
  useTrainMetaModel,
} from "../hooks/useSwingRagBacktest";

function outcomePillStyle(status: string): string {
  switch (status) {
    case "TARGET_HIT":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "STOP_HIT":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    case "EXPIRED":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    default:
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
  }
}

export function SignalTrackerPage() {
  const { data: watchlist = [] } = useWatchlist();
  const [btSymbol, setBtSymbol] = useState("");
  const [btStrategy, setBtStrategy] = useState<
    "SWING_EMA_PULLBACK" | "INTRADAY_MOMENTUM"
  >("SWING_EMA_PULLBACK");

  useEffect(() => {
    const firstEq = watchlist.find((w) => w.instrumenttype !== "AMXIDX")?.symbol;
    if (firstEq && !btSymbol) {
      setBtSymbol(firstEq);
    }
  }, [watchlist, btSymbol]);

  const { data: outcomesData, isLoading: loadingOutcomes } =
    useTrackerOutcomes();
  const { data: alertsData } = useAlertsHistory(50);
  const { data: surveillanceData } = useSurveillanceList();
  const syncSurveillance = useSyncSurveillance();
  const { data: calendarData } = useCalendarAndPulse();
  const { data: latestBacktest } = useLatestBacktest();
  const runBacktest = useRunVectorBtBacktest();
  const { data: metaReadiness } = useMetaModelStatus();
  const trainMeta = useTrainMetaModel();

  const kpis = outcomesData?.kpis;
  const outcomes = outcomesData?.outcomes ?? [];

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <section className="grid grid-cols-2 gap-4 sm:grid-cols-5">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Win Rate</p>
          <p className="mt-1 font-mono text-2xl font-bold text-emerald-300">
            {kpis ? `${kpis.win_rate_pct.toFixed(1)}%` : "0.0%"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Total R-Multiple</p>
          <p className="mt-1 font-mono text-2xl font-bold text-sky-300">
            {kpis ? `${kpis.total_r_multiple >= 0 ? "+" : ""}${kpis.total_r_multiple.toFixed(2)}R` : "0.00R"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Signals Tracked</p>
          <p className="mt-1 font-mono text-2xl font-bold text-slate-100">
            {kpis?.total_signals ?? 0}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Targets / Stops</p>
          <p className="mt-1 font-mono text-2xl font-bold text-slate-100">
            <span className="text-emerald-300">
              {kpis?.target_hit_count ?? 0}
            </span>{" "}
            /{" "}
            <span className="text-rose-300">{kpis?.stop_hit_count ?? 0}</span>
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs text-slate-400">Open / Expired</p>
          <p className="mt-1 font-mono text-2xl font-bold text-slate-100">
            <span className="text-sky-300">{kpis?.open_count ?? 0}</span> /{" "}
            <span className="text-amber-300">{kpis?.expired_count ?? 0}</span>
          </p>
        </div>
      </section>

      {/* Virtual Signal Outcomes Table */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <TrendingUp className="h-4 w-4 text-emerald-400" />
            Virtual Signal Outcomes (Phase-2 LightGBM Feature Store)
          </h2>
          <span className="text-xs text-slate-400">
            Resolved deterministically on closed candles
          </span>
        </div>

        {loadingOutcomes ? (
          <p className="py-6 text-center text-xs text-slate-400">
            Loading tracked outcomes...
          </p>
        ) : outcomes.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-400">
            No live signal setups evaluated yet. Intraday and swing evaluations
            will populate outcome tracking automatically once triggered.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="pb-2">Symbol</th>
                  <th className="pb-2">Strategy</th>
                  <th className="pb-2">Dir</th>
                  <th className="pb-2 text-right">Entry</th>
                  <th className="pb-2 text-right">Stop</th>
                  <th className="pb-2 text-right">Target</th>
                  <th className="pb-2 text-right">Exit</th>
                  <th className="pb-2 text-right">R</th>
                  <th className="pb-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {outcomes.map((o) => (
                  <tr key={o.id}>
                    <td className="py-2 font-mono font-semibold text-white">
                      {o.symbol}
                    </td>
                    <td className="py-2 font-mono text-slate-300">
                      {o.strategy_type}
                    </td>
                    <td className="py-2 font-mono">{o.direction}</td>
                    <td className="py-2 text-right font-mono">
                      {o.entry_price.toFixed(2)}
                    </td>
                    <td className="py-2 text-right font-mono text-rose-300">
                      {o.stop_loss.toFixed(2)}
                    </td>
                    <td className="py-2 text-right font-mono text-emerald-300">
                      {o.target_price.toFixed(2)}
                    </td>
                    <td className="py-2 text-right font-mono">
                      {o.exit_price !== null ? o.exit_price.toFixed(2) : "—"}
                    </td>
                    <td className="py-2 text-right font-mono">
                      {o.pnl_r_multiple !== null
                        ? `${o.pnl_r_multiple >= 0 ? "+" : ""}${o.pnl_r_multiple.toFixed(2)}R`
                        : "—"}
                    </td>
                    <td className="py-2">
                      <span
                        className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${outcomePillStyle(
                          o.status
                        )}`}
                      >
                        {o.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Alert History */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ClipboardList className="h-4 w-4 text-sky-400" />
            Telegram Alerts History
          </h3>
          {!alertsData || alertsData.alerts.length === 0 ? (
            <p className="py-4 text-center text-xs text-slate-400">
              No Telegram alerts logged yet.
            </p>
          ) : (
            <div className="max-h-72 space-y-2 overflow-y-auto pr-1 text-xs">
              {alertsData.alerts.map((a) => (
                <div
                  key={a.id}
                  className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
                >
                  <div className="flex justify-between font-mono">
                    <span className="font-semibold text-white">
                      {a.alert_type} · {a.symbol ?? "SYSTEM"}
                    </span>
                    <span className="text-emerald-300">{a.telegram_status}</span>
                  </div>
                  {a.catalyst_summary ? (
                    <p className="mt-1 text-[11px] text-slate-400">
                      {a.catalyst_summary}
                    </p>
                  ) : null}
                </div>
              ))}
            </div>
          )}
        </section>

        {/* ASM/GSM/ESM/T2T Blacklist */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <ShieldAlert className="h-4 w-4 text-rose-400" />
              ASM / GSM / ESM / T2T ({surveillanceData?.count ?? 0})
            </h3>
            <button
              type="button"
              onClick={() => syncSurveillance.mutate()}
              disabled={syncSurveillance.isPending}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
            >
              <RefreshCw
                className={`h-3 w-3 ${
                  syncSurveillance.isPending ? "animate-spin" : ""
                }`}
              />
              Sync
            </button>
          </div>
          <div className="space-y-2 text-xs">
            {(surveillanceData?.entries ?? []).length === 0 ? (
              <p className="py-4 text-center text-xs text-slate-400">
                No live surveillance exclusions loaded yet.
              </p>
            ) : (
              (surveillanceData?.entries ?? []).map((entry) => (
                <div
                  key={entry.symbol}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2"
                >
                  <div>
                    <p className="font-mono font-semibold text-slate-100">
                      {entry.symbol}
                    </p>
                    <p className="text-[11px] text-slate-400">
                      {entry.stage ?? entry.source}
                    </p>
                  </div>
                  <div className="flex gap-1">
                    {entry.categories.map((cat) => (
                      <span
                        key={cat}
                        className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono text-[10px] text-rose-200"
                      >
                        {cat}
                      </span>
                    ))}
                  </div>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Event Calendar & 9:05 AM Global Pulse */}
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
          <div>
            <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Globe className="h-4 w-4 text-amber-400" />
              9:05 AM Global Pulse
            </h3>
            {calendarData ? (
              <dl className="grid grid-cols-2 gap-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 font-mono text-[11px]">
                <div>
                  <dt className="text-slate-400">GIFT Nifty</dt>
                  <dd className="text-slate-100">
                    {calendarData.global_pulse.gift_nifty_chg_pct !== null
                      ? `${calendarData.global_pulse.gift_nifty_chg_pct >= 0 ? "+" : ""}${calendarData.global_pulse.gift_nifty_chg_pct.toFixed(2)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">S&amp;P 500</dt>
                  <dd className="text-slate-100">
                    {calendarData.global_pulse.sp500_close_chg_pct !== null
                      ? `${calendarData.global_pulse.sp500_close_chg_pct >= 0 ? "+" : ""}${calendarData.global_pulse.sp500_close_chg_pct.toFixed(2)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">Brent Crude</dt>
                  <dd className="text-slate-100">
                    {calendarData.global_pulse.brent_crude_usd !== null
                      ? `$${calendarData.global_pulse.brent_crude_usd.toFixed(2)}`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-400">USD / INR</dt>
                  <dd className="text-slate-100">
                    {calendarData.global_pulse.usd_inr !== null
                      ? calendarData.global_pulse.usd_inr.toFixed(2)
                      : "—"}
                  </dd>
                </div>
              </dl>
            ) : null}
          </div>

          <div>
            <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Calendar className="h-4 w-4 text-sky-400" />
              Risk Calendar (event_calendar.json)
            </h3>
            {calendarData?.today.tag ? (
              <p className="mb-2 rounded border border-amber-500/40 bg-amber-500/15 px-2.5 py-1.5 text-[11px] text-amber-200">
                Active Window: {calendarData.today.tag}
              </p>
            ) : null}
            <div className="space-y-1.5">
              {(calendarData?.calendar.recurring_weekly ?? []).map((w) => (
                <div
                  key={w.name}
                  className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1.5"
                >
                  <p className="font-medium text-slate-200">{w.name}</p>
                  <p className="font-mono text-[10px] text-slate-400">
                    Weekly · {w.start_ist} - {w.end_ist} IST ({w.severity})
                  </p>
                </div>
              ))}
              {(calendarData?.calendar.scheduled_events ?? []).map((ev) => (
                <div
                  key={`${ev.date}-${ev.name}`}
                  className="rounded border border-slate-800 bg-slate-950/70 px-2.5 py-1.5"
                >
                  <p className="font-medium text-slate-200">{ev.name}</p>
                  <p className="font-mono text-[10px] text-slate-400">
                    {ev.date} · {ev.severity}
                    {ev.block_new_breakouts ? " · BREAKOUT GATE" : ""}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* VectorBT Backtest Summary & Phase-2 LightGBM Readiness */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Activity className="h-4 w-4 text-sky-400" />
              VectorBT Walk-Forward Backtester (TimescaleDB + Indian STT/Brokerage)
            </h3>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={btSymbol}
                onChange={(e) => setBtSymbol(e.target.value)}
                placeholder="Symbol (e.g. RELIANCE-EQ)"
                className="w-40 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
              />
              <select
                value={btStrategy}
                onChange={(e) =>
                  setBtStrategy(
                    e.target.value as
                      | "SWING_EMA_PULLBACK"
                      | "INTRADAY_MOMENTUM"
                  )
                }
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100"
              >
                <option value="SWING_EMA_PULLBACK">SWING_EMA_PULLBACK</option>
                <option value="INTRADAY_MOMENTUM">INTRADAY_MOMENTUM</option>
              </select>
              <button
                type="button"
                onClick={() =>
                  runBacktest.mutate({
                    symbol: btSymbol.trim().toUpperCase(),
                    strategy_name: btStrategy,
                    lookback_days: 450,
                  })
                }
                disabled={runBacktest.isPending || !btSymbol.trim()}
                className="rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-50"
              >
                {runBacktest.isPending ? "Running VectorBT..." : "Run Backtest"}
              </button>
            </div>
          </div>

          {!latestBacktest ? (
            <p className="py-6 text-center text-slate-400">
              Click <strong className="text-slate-200">Run Backtest</strong> to
              query 450 days from TimescaleDB (or 90-day chunk backfill) and
              simulate returns net of Indian STT, brokerage, and slippage.
            </p>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                  <span className="text-slate-400">Net Return</span>
                  <p
                    className={`font-mono text-base font-bold ${
                      latestBacktest.net_return_pct >= 0
                        ? "text-emerald-300"
                        : "text-rose-300"
                    }`}
                  >
                    {latestBacktest.net_return_pct >= 0 ? "+" : ""}
                    {latestBacktest.net_return_pct.toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                  <span className="text-slate-400">Win Rate</span>
                  <p className="font-mono text-base font-bold text-slate-100">
                    {latestBacktest.win_rate_pct.toFixed(1)}%
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                  <span className="text-slate-400">Max Drawdown</span>
                  <p className="font-mono text-base font-bold text-rose-300">
                    -{latestBacktest.max_drawdown_pct.toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                  <span className="text-slate-400">Sharpe</span>
                  <p className="font-mono text-base font-bold text-sky-300">
                    {latestBacktest.sharpe_ratio.toFixed(2)}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                  <span className="text-slate-400">Indian Charges</span>
                  <p className="font-mono text-base font-bold text-amber-300">
                    Rs {latestBacktest.total_fees_inr.toLocaleString("en-IN")}
                  </p>
                </div>
              </div>

              {latestBacktest.walk_forward_folds.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="pb-1.5">Fold</th>
                        <th className="pb-1.5">Window</th>
                        <th className="pb-1.5 text-right">Trades</th>
                        <th className="pb-1.5 text-right">Return</th>
                        <th className="pb-1.5 text-right">Win %</th>
                        <th className="pb-1.5 text-right">Max DD</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {latestBacktest.walk_forward_folds.map((f) => (
                        <tr key={f.fold_index}>
                          <td className="py-1.5">#{f.fold_index}</td>
                          <td className="py-1.5 text-slate-300">
                            {f.start_date} → {f.end_date}
                          </td>
                          <td className="py-1.5 text-right">{f.trades}</td>
                          <td className="py-1.5 text-right">
                            {f.return_pct.toFixed(2)}%
                          </td>
                          <td className="py-1.5 text-right">
                            {f.win_rate_pct.toFixed(1)}%
                          </td>
                          <td className="py-1.5 text-right text-rose-300">
                            -{f.max_drawdown_pct.toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          )}
        </section>

        {/* Phase-2 LightGBM Readiness Card */}
        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Cpu className="h-4 w-4 text-purple-400" />
              Phase-2 LightGBM Meta-Labeler
            </h3>
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                metaReadiness?.mode === "PHASE_2_ACTIVE"
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-amber-500/40 bg-amber-500/15 text-amber-200"
              }`}
            >
              {metaReadiness?.mode ?? "PHASE_1_PASSTHROUGH"}
            </span>
          </div>

          <dl className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 font-mono text-[11px]">
            <div className="flex justify-between">
              <dt className="text-slate-400">Labeled Outcomes</dt>
              <dd className="text-white">
                {metaReadiness?.labeled_samples ?? 0} /{" "}
                {metaReadiness?.min_samples_required ?? 50}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">Model File Ready</dt>
              <dd>{metaReadiness?.model_exists ? "Yes" : "No"}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-400">P(Win) Cutoff</dt>
              <dd>
                {metaReadiness
                  ? `${(metaReadiness.min_probability * 100).toFixed(0)}%`
                  : "55%"}
              </dd>
            </div>
          </dl>

          <button
            type="button"
            onClick={() => trainMeta.mutate()}
            disabled={trainMeta.isPending}
            className="w-full rounded-lg border border-purple-500/40 bg-purple-500/15 px-3 py-2 font-medium text-purple-200 hover:bg-purple-500/25 disabled:opacity-50"
          >
            {trainMeta.isPending
              ? "Training..."
              : "Check / Train LightGBM Meta-Model"}
          </button>

          {trainMeta.data ? (
            <p className="rounded border border-slate-800 bg-slate-950 p-2.5 text-[11px] text-slate-300">
              {trainMeta.data.message}
            </p>
          ) : null}
        </section>
      </div>
    </div>
  );
}
