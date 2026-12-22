import { useEffect, useRef } from "react";
import {
  ColorType,
  LineStyle,
  createChart,
  type UTCTimestamp,
} from "lightweight-charts";
import type { SwingOverlayPoint, TradePlanResult } from "../types/market";
import {
  formatIstCrosshairTime,
  formatIstTickMark,
} from "../utils/istTime";

interface SwingChartProps {
  bars: SwingOverlayPoint[];
  tradePlan: TradePlanResult | null;
}

export function SwingChart({ bars, tradePlan }: SwingChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || bars.length === 0) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#020617" },
        textColor: "#94a3b8",
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.55)" },
        horzLines: { color: "rgba(30, 41, 59, 0.55)" },
      },
      width: el.clientWidth,
      height: 430,
      localization: {
        timeFormatter: formatIstCrosshairTime,
      },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        borderColor: "#1e293b",
        tickMarkFormatter: formatIstTickMark,
      },
      rightPriceScale: { borderColor: "#1e293b" },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#10b981",
      downColor: "#f43f5e",
      borderVisible: false,
      wickUpColor: "#10b981",
      wickDownColor: "#f43f5e",
    });
    candleSeries.setData(
      bars.map((b) => ({
        time: b.timestamp as UTCTimestamp,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    const volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.84, bottom: 0 },
    });
    volumeSeries.setData(
      bars.map((b) => ({
        time: b.timestamp as UTCTimestamp,
        value: b.volume,
        color:
          b.close >= b.open
            ? "rgba(16, 185, 129, 0.28)"
            : "rgba(244, 63, 94, 0.28)",
      }))
    );

    const addEma = (
      key: "ema20" | "ema50" | "ema200",
      color: string,
      title: string
    ) => {
      const series = chart.addLineSeries({ color, lineWidth: 2, title });
      series.setData(
        bars
          .filter((b) => b[key] !== null)
          .map((b) => ({
            time: b.timestamp as UTCTimestamp,
            value: b[key] as number,
          }))
      );
    };

    addEma("ema20", "#38bdf8", "EMA 20");
    addEma("ema50", "#f59e0b", "EMA 50");
    addEma("ema200", "#a855f7", "EMA 200");

    if (tradePlan) {
      candleSeries.createPriceLine({
        price: tradePlan.entry_zone_high,
        color: "#38bdf8",
        lineWidth: 1,
        lineStyle: LineStyle.Solid,
        axisLabelVisible: true,
        title: "Entry",
      });
      candleSeries.createPriceLine({
        price: tradePlan.stop_loss,
        color: "#f43f5e",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "ATR Stop",
      });
      candleSeries.createPriceLine({
        price: tradePlan.target_price,
        color: "#10b981",
        lineWidth: 2,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "Target 1:2",
      });
    }

    chart.timeScale().fitContent();

    const observer = new ResizeObserver(() => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      chart.remove();
    };
  }, [bars, tradePlan]);

  return (
    <div
      ref={containerRef}
      className="w-full overflow-hidden rounded-lg border border-slate-800"
    />
  );
}
