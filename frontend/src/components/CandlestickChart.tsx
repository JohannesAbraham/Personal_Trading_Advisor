import { useEffect, useRef } from "react";
import {
  ColorType,
  LineStyle,
  createChart,
  type UTCTimestamp,
} from "lightweight-charts";
import type {
  IndicatorOverlayPoint,
  TradePlanResult,
} from "../types/market";
import {
  formatIstCrosshairTime,
  formatIstTickMark,
} from "../utils/istTime";

interface CandlestickChartProps {
  bars: IndicatorOverlayPoint[];
  orh: number | null;
  orl: number | null;
  tradePlan: TradePlanResult | null;
  showVwap: boolean;
  showEma: boolean;
  showOrh: boolean;
}

export function CandlestickChart({
  bars,
  orh,
  orl,
  tradePlan,
  showVwap,
  showEma,
  showOrh,
}: CandlestickChartProps) {
  const mainContainerRef = useRef<HTMLDivElement | null>(null);
  const rsiContainerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const mainEl = mainContainerRef.current;
    const rsiEl = rsiContainerRef.current;
    if (!mainEl || !rsiEl || bars.length === 0) return;

    const commonLayout = {
      background: { type: ColorType.Solid, color: "#020617" },
      textColor: "#94a3b8",
    };

    const gridOptions = {
      vertLines: { color: "rgba(30, 41, 59, 0.55)" },
      horzLines: { color: "rgba(30, 41, 59, 0.55)" },
    };

    const mainChart = createChart(mainEl, {
      layout: commonLayout,
      grid: gridOptions,
      width: mainEl.clientWidth,
      height: 360,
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

    const candleSeries = mainChart.addCandlestickSeries({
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

    const volumeSeries = mainChart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
      color: "rgba(56, 189, 248, 0.25)",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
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

    if (showVwap) {
      const vwapSeries = mainChart.addLineSeries({
        color: "#f59e0b",
        lineWidth: 2,
        title: "VWAP",
      });
      vwapSeries.setData(
        bars
          .filter((b): b is IndicatorOverlayPoint & { vwap: number } => b.vwap !== null)
          .map((b) => ({
            time: b.timestamp as UTCTimestamp,
            value: b.vwap,
          }))
      );
    }

    if (showEma) {
      const ema20Series = mainChart.addLineSeries({
        color: "#38bdf8",
        lineWidth: 1,
        title: "EMA 20",
      });
      ema20Series.setData(
        bars
          .filter((b): b is IndicatorOverlayPoint & { ema20: number } => b.ema20 !== null)
          .map((b) => ({
            time: b.timestamp as UTCTimestamp,
            value: b.ema20,
          }))
      );

      const ema50Series = mainChart.addLineSeries({
        color: "#a855f7",
        lineWidth: 1,
        title: "EMA 50",
      });
      ema50Series.setData(
        bars
          .filter((b): b is IndicatorOverlayPoint & { ema50: number } => b.ema50 !== null)
          .map((b) => ({
            time: b.timestamp as UTCTimestamp,
            value: b.ema50,
          }))
      );
    }

    if (showOrh && orh !== null) {
      candleSeries.createPriceLine({
        price: orh,
        color: "#22d3ee",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: "15m ORH",
      });
    }
    if (showOrh && orl !== null) {
      candleSeries.createPriceLine({
        price: orl,
        color: "#94a3b8",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: true,
        title: "15m ORL",
      });
    }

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

    mainChart.timeScale().fitContent();

    // Synchronized RSI(14) Sub-Chart
    const rsiChart = createChart(rsiEl, {
      layout: commonLayout,
      grid: gridOptions,
      width: rsiEl.clientWidth,
      height: 130,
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

    const rsiSeries = rsiChart.addLineSeries({
      color: "#c084fc",
      lineWidth: 2,
      title: "RSI(14)",
    });
    rsiSeries.setData(
      bars
        .filter((b): b is IndicatorOverlayPoint & { rsi14: number } => b.rsi14 !== null)
        .map((b) => ({
          time: b.timestamp as UTCTimestamp,
          value: b.rsi14,
        }))
    );
    rsiSeries.createPriceLine({
      price: 70,
      color: "rgba(244, 63, 94, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: true,
      title: "70",
    });
    rsiSeries.createPriceLine({
      price: 30,
      color: "rgba(16, 185, 129, 0.55)",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: true,
      title: "30",
    });
    rsiChart.timeScale().fitContent();

    const resizeObserver = new ResizeObserver(() => {
      if (mainEl) {
        mainChart.applyOptions({ width: mainEl.clientWidth });
      }
      if (rsiEl) {
        rsiChart.applyOptions({ width: rsiEl.clientWidth });
      }
    });
    resizeObserver.observe(mainEl);
    resizeObserver.observe(rsiEl);

    return () => {
      resizeObserver.disconnect();
      mainChart.remove();
      rsiChart.remove();
    };
  }, [bars, orh, orl, tradePlan, showVwap, showEma, showOrh]);

  return (
    <div className="space-y-3">
      <div
        ref={mainContainerRef}
        className="w-full overflow-hidden rounded-lg border border-slate-800"
      />
      <div
        ref={rsiContainerRef}
        className="w-full overflow-hidden rounded-lg border border-slate-800"
      />
    </div>
  );
}
