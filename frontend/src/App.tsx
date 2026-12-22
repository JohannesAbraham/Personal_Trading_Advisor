import { useState } from "react";
import { NavigationBar } from "./components/NavigationBar";
import { TopStatusBar } from "./components/TopStatusBar";
import { useMarketWebSocket } from "./hooks/useMarketWebSocket";
import { AnnualReportRagPage } from "./pages/AnnualReportRagPage";
import { DashboardPage } from "./pages/DashboardPage";
import { IntradaySignalsPage } from "./pages/IntradaySignalsPage";
import { NewsFilingsPage } from "./pages/NewsFilingsPage";
import { SignalTrackerPage } from "./pages/SignalTrackerPage";
import { SwingSignalsPage } from "./pages/SwingSignalsPage";
import type { PageTab } from "./types/market";

export function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("dashboard");
  const {
    connected,
    ticksBySymbol,
    liveHealth,
    liveRegime,
    recentClosedCandles,
    recentNewsEvents,
    recentIntradaySignals,
  } = useMarketWebSocket();

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <TopStatusBar
        wsHealth={liveHealth}
        wsRegime={liveRegime}
        uiWsConnected={connected}
      />
      <NavigationBar activeTab={activeTab} onSelect={setActiveTab} />

      <main className="mx-auto max-w-7xl px-4 py-6">
        {activeTab === "dashboard" ? (
          <DashboardPage
            ticksBySymbol={ticksBySymbol}
            recentClosedCandles={recentClosedCandles}
            wsHealth={liveHealth}
            uiWsConnected={connected}
          />
        ) : null}

        {activeTab === "intraday" ? (
          <IntradaySignalsPage
            wsSignals={recentIntradaySignals}
            wsRegime={liveRegime}
          />
        ) : null}

        {activeTab === "swing" ? <SwingSignalsPage /> : null}

        {activeTab === "news" ? (
          <NewsFilingsPage recentWsNews={recentNewsEvents} />
        ) : null}

        {activeTab === "rag" ? <AnnualReportRagPage /> : null}

        {activeTab === "tracker" ? <SignalTrackerPage /> : null}
      </main>
    </div>
  );
}

export default App;
