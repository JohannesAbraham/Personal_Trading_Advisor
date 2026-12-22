import { useEffect, useState, type FormEvent } from "react";
import { Layers, Plus, Radio, RefreshCw, Server, Trash2 } from "lucide-react";
import {
  useAddWatchlistSymbol,
  useMarketDepth,
  useRemoveWatchlistSymbol,
  useSyncFundamentals,
  useSystemStatus,
  useWatchlist,
} from "../hooks/useMarketData";
import type { Candle, FeedHealth, Tick } from "../types/market";

interface DashboardPageProps {
  ticksBySymbol: Record<string, Tick>;
  recentClosedCandles: Candle[];
  wsHealth: FeedHealth | null;
  uiWsConnected: boolean;
}

export function DashboardPage({
  ticksBySymbol,
  recentClosedCandles,
  wsHealth,
  uiWsConnected,
}: DashboardPageProps) {
  const { data: watchlist = [], isLoading: loadingWatchlist } = useWatchlist();
  const { data: systemStatus } = useSystemStatus();
  const [selectedSymbol, setSelectedSymbol] = useState<string>("");
  const [newSymbol, setNewSymbol] = useState("");
  const addWatchlist = useAddWatchlistSymbol();
  const removeWatchlist = useRemoveWatchlistSymbol();
  const syncFundamentals = useSyncFundamentals();

  const indices = watchlist.filter((item) => item.instrumenttype === "AMXIDX");
  const equities = watchlist.filter((item) => item.instrumenttype !== "AMXIDX");

  useEffect(() => {
    if (equities.length > 0 && !equities.some((e) => e.symbol === selectedSymbol)) {
      setSelectedSymbol(equities[0].symbol);
    } else if (equities.length === 0 && selectedSymbol) {
      setSelectedSymbol("");
    }
  }, [equities, selectedSymbol]);

  const { data: depth, isLoading: loadingDepth, isError: depthError } = useMarketDepth(
    selectedSymbol || null
  );
  const health = wsHealth ?? systemStatus?.feed_health;

  const handleAddSymbol = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = newSymbol.trim().toUpperCase();
    if (!cleaned) return;
    addWatchlist.mutate(cleaned, {
      onSuccess: (created) => {
        setNewSymbol("");
        setSelectedSymbol(created.symbol);
      },
    });
  };

  return (
    <div className="space-y-6">
      {/* Index Strip */}
      {indices.length === 0 ? (
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs text-slate-400">
          No index feeds registered yet. Click <strong className="text-slate-200">Sync Scrips</strong> in the status bar to populate NSE indices.
        </section>
      ) : (
        <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {indices.map((idx) => {
            const liveTick = ticksBySymbol[idx.symbol];
            return (
              <div
                key={idx.symbol}
                className="rounded-xl border border-slate-800 bg-slate-900/70 p-4"
              >
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                      {idx.name}
                    </p>
                    <p className="mt-1 font-mono text-2xl font-bold text-slate-100">
                      {liveTick ? liveTick.ltp.toFixed(2) : "—"}
                    </p>
                  </div>
                  <span className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-400">
                    AMXIDX · {idx.symboltoken}
                  </span>
                </div>
              </div>
            );
          })}
        </section>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Live NSE Watchlist */}
        <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Radio className="h-4 w-4 text-emerald-400" />
              Live NSE Watchlist Stream
            </h2>
            <div className="flex flex-wrap items-center gap-2">
              <form onSubmit={handleAddSymbol} className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={newSymbol}
                  onChange={(e) => setNewSymbol(e.target.value)}
                  placeholder="Add NSE symbol (e.g. RELIANCE)"
                  className="w-44 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-slate-100 placeholder:text-slate-500"
                />
                <button
                  type="submit"
                  disabled={addWatchlist.isPending || !newSymbol.trim()}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add
                </button>
              </form>
              <button
                type="button"
                onClick={() => syncFundamentals.mutate()}
                disabled={syncFundamentals.isPending || equities.length === 0}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${syncFundamentals.isPending ? "animate-spin" : ""}`}
                />
                {syncFundamentals.isPending ? "Syncing..." : "Sync Fundamentals"}
              </button>
              <span className="text-xs text-slate-400">
                WS: {uiWsConnected ? "Connected" : "Reconnecting"}
              </span>
            </div>
          </div>

          {addWatchlist.isError ? (
            <p className="mb-2 text-xs text-rose-300">
              {addWatchlist.error instanceof Error ? addWatchlist.error.message : "Failed to add symbol"}
            </p>
          ) : null}

          {syncFundamentals.data ? (
            <p className="mb-2 text-xs text-emerald-300">
              Synced fundamentals via yfinance: {syncFundamentals.data.updated_count} updated,{" "}
              {syncFundamentals.data.skipped_count} skipped.
            </p>
          ) : null}

          {loadingWatchlist ? (
            <p className="py-8 text-center text-xs text-slate-400">
              Loading watchlist...
            </p>
          ) : equities.length === 0 ? (
            <p className="py-8 text-center text-xs text-slate-400">
              No live watchlist equities configured yet. Click Sync Scrips and add NSE symbols above.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="pb-2 font-medium">Symbol</th>
                    <th className="pb-2 font-medium">Token</th>
                    <th className="pb-2 font-medium">Sector</th>
                    <th className="pb-2 text-right font-medium">LTP (INR)</th>
                    <th className="pb-2 text-right font-medium">Day Vol</th>
                    <th className="pb-2 text-right font-medium">MCap (Cr)</th>
                    <th className="pb-2 text-right font-medium" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {equities.map((stock) => {
                    const tick = ticksBySymbol[stock.symbol];
                    const isSelected = selectedSymbol === stock.symbol;
                    return (
                      <tr
                        key={stock.symbol}
                        onClick={() => setSelectedSymbol(stock.symbol)}
                        className={`cursor-pointer transition ${
                          isSelected
                            ? "bg-sky-500/10 text-white"
                            : "hover:bg-slate-800/40"
                        }`}
                      >
                        <td className="py-2.5 font-mono font-semibold text-slate-100">
                          <span>{stock.symbol}</span>
                          {stock.surveillance_flags?.blacklisted ? (
                            <span className="ml-2 rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-200">
                              {(stock.surveillance_flags.categories ?? ["ASM"]).join("/")}
                            </span>
                          ) : null}
                        </td>
                        <td className="py-2.5 font-mono text-slate-400">
                          {stock.symboltoken}
                        </td>
                        <td className="py-2.5 text-slate-300">{stock.sector}</td>
                        <td className="py-2.5 text-right font-mono font-semibold text-emerald-300">
                          {tick ? tick.ltp.toFixed(2) : "—"}
                        </td>
                        <td className="py-2.5 text-right font-mono text-slate-300">
                          {tick ? tick.volume.toLocaleString("en-IN") : "—"}
                        </td>
                        <td className="py-2.5 text-right font-mono text-slate-400">
                          {stock.market_cap_cr !== null && stock.market_cap_cr !== undefined
                            ? stock.market_cap_cr.toLocaleString("en-IN")
                            : "—"}
                        </td>
                        <td className="py-2.5 text-right">
                          <button
                            type="button"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              removeWatchlist.mutate(stock.symbol);
                            }}
                            aria-label={`Remove ${stock.symbol}`}
                            className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-rose-300"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* 5-Level Depth & Feed Diagnostics */}
        <section className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <Layers className="h-4 w-4 text-sky-400" />
                Snap Quote Depth{selectedSymbol ? ` · ${selectedSymbol}` : ""}
              </h2>
              {depth ? (
                <span className="font-mono text-xs text-slate-300">
                  Spread: {depth.spread_pct.toFixed(3)}%
                </span>
              ) : null}
            </div>

            {!selectedSymbol ? (
              <p className="py-6 text-center text-xs text-slate-400">
                Select or add a watchlist equity to inspect 5-level depth.
              </p>
            ) : loadingDepth ? (
              <p className="py-6 text-center text-xs text-slate-400">
                Loading 5-level depth...
              </p>
            ) : depthError || !depth ? (
              <p className="py-6 text-center text-xs text-amber-300">
                Live 5-level depth unavailable for {selectedSymbol} right now.
              </p>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="flex justify-between rounded-lg bg-slate-950/70 px-3 py-2 font-mono">
                  <span className="text-slate-400">
                    LC: {depth.lower_circuit.toFixed(2)}
                  </span>
                  <span className="font-semibold text-white">
                    LTP: {depth.ltp.toFixed(2)}
                  </span>
                  <span className="text-slate-400">
                    UC: {depth.upper_circuit.toFixed(2)}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div>
                    <p className="mb-1 text-[11px] font-semibold text-emerald-400">
                      TOP 5 BIDS
                    </p>
                    {depth.top5_buy.map((lvl, idx) => (
                      <div
                        key={`bid-${idx}`}
                        className="flex justify-between py-0.5 text-slate-300"
                      >
                        <span>{lvl.price.toFixed(2)}</span>
                        <span className="text-slate-400">{lvl.quantity}</span>
                      </div>
                    ))}
                  </div>
                  <div>
                    <p className="mb-1 text-[11px] font-semibold text-rose-400">
                      TOP 5 ASKS
                    </p>
                    {depth.top5_sell.map((lvl, idx) => (
                      <div
                        key={`ask-${idx}`}
                        className="flex justify-between py-0.5 text-slate-300"
                      >
                        <span>{lvl.price.toFixed(2)}</span>
                        <span className="text-slate-400">{lvl.quantity}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Server className="h-4 w-4 text-amber-400" />
              Adapter & IST Aggregator Diagnostics
            </h3>
            <dl className="space-y-1.5 text-slate-300">
              <div className="flex justify-between">
                <dt className="text-slate-400">Mode</dt>
                <dd className="font-mono text-emerald-300">ALERTS_ONLY (Read-Only)</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Provider</dt>
                <dd className="font-mono uppercase">{health?.provider ?? "—"}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-slate-400">Closed Candles (Session)</dt>
                <dd className="font-mono">{recentClosedCandles.length}</dd>
              </div>
            </dl>
          </div>
        </section>
      </div>
    </div>
  );
}
