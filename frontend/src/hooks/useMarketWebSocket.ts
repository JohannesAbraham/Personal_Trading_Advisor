import { useEffect, useRef, useState } from "react";
import type {
  Candle,
  FeedHealth,
  IntradaySignalEvaluation,
  MarketRegimeSnapshot,
  NewsEventView,
  Tick,
  WsInboundEvent,
} from "../types/market";

interface MarketWebSocketState {
  connected: boolean;
  ticksBySymbol: Record<string, Tick>;
  liveHealth: FeedHealth | null;
  liveRegime: MarketRegimeSnapshot | null;
  recentClosedCandles: Candle[];
  recentNewsEvents: NewsEventView[];
  recentIntradaySignals: IntradaySignalEvaluation[];
  liveAlertsCount: number;
}

export function useMarketWebSocket(): MarketWebSocketState {
  const [connected, setConnected] = useState(false);
  const [ticksBySymbol, setTicksBySymbol] = useState<Record<string, Tick>>({});
  const [liveHealth, setLiveHealth] = useState<FeedHealth | null>(null);
  const [liveRegime, setLiveRegime] = useState<MarketRegimeSnapshot | null>(
    null
  );
  const [recentClosedCandles, setRecentClosedCandles] = useState<Candle[]>([]);
  const [recentNewsEvents, setRecentNewsEvents] = useState<NewsEventView[]>([]);
  const [recentIntradaySignals, setRecentIntradaySignals] = useState<
    IntradaySignalEvaluation[]
  >([]);
  const [liveAlertsCount, setLiveAlertsCount] = useState(0);
  const retryRef = useRef<number | null>(null);

  useEffect(() => {
    let active = true;
    let socket: WebSocket | null = null;

    const connect = () => {
      if (!active) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = import.meta.env.DEV
        ? "ws://127.0.0.1:8000/ws/stream"
        : `${proto}//${window.location.host}/ws/stream`;
      socket = new WebSocket(wsUrl);

      socket.onopen = () => {
        if (!active) return;
        setConnected(true);
      };

      socket.onmessage = (event: MessageEvent<string>) => {
        if (!active) return;
        try {
          const msg = JSON.parse(event.data) as WsInboundEvent;
          if (msg.type === "snapshot") {
            setLiveHealth(msg.data.health);
            const map: Record<string, Tick> = {};
            for (const t of msg.data.ticks) {
              map[t.symbol] = t;
            }
            setTicksBySymbol(map);
          } else if (msg.type === "tick") {
            setTicksBySymbol((prev) => ({
              ...prev,
              [msg.data.symbol]: msg.data,
            }));
          } else if (msg.type === "health") {
            setLiveHealth(msg.data);
          } else if (msg.type === "candle_closed") {
            setRecentClosedCandles((prev) => [msg.data, ...prev].slice(0, 20));
          } else if (msg.type === "news_event") {
            setRecentNewsEvents((prev) => [msg.data, ...prev].slice(0, 50));
          } else if (msg.type === "regime") {
            setLiveRegime(msg.data);
          } else if (msg.type === "intraday_signal") {
            setRecentIntradaySignals((prev) => [msg.data, ...prev].slice(0, 50));
          } else if (msg.type === "alert") {
            setLiveAlertsCount((count) => count + 1);
          }
        } catch {
          // Ignore malformed payloads safely
        }
      };

      socket.onclose = () => {
        if (!active) return;
        setConnected(false);
        retryRef.current = window.setTimeout(connect, 2500);
      };

      socket.onerror = () => {
        socket?.close();
      };
    };

    connect();

    return () => {
      active = false;
      if (retryRef.current !== null) {
        window.clearTimeout(retryRef.current);
      }
      socket?.close();
    };
  }, []);

  return {
    connected,
    ticksBySymbol,
    liveHealth,
    liveRegime,
    recentClosedCandles,
    recentNewsEvents,
    recentIntradaySignals,
    liveAlertsCount,
  };
}
