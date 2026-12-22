import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  fetchCalendarAndPulse,
  fetchIntradayChart,
  fetchIntradaySignals,
  fetchMarketRegime,
  fetchSurveillanceList,
  fetchTrackerOutcomes,
  syncSurveillanceList,
} from "../api/intraday";

export function useMarketRegime() {
  return useQuery({
    queryKey: ["market-regime"],
    queryFn: () => fetchMarketRegime(false),
    refetchInterval: 30_000,
  });
}

export function useIntradaySignals() {
  return useQuery({
    queryKey: ["intraday-signals"],
    queryFn: fetchIntradaySignals,
    refetchInterval: 10_000,
  });
}

export function useIntradayChart(
  symbol: string,
  timeframe: "FIVE_MINUTE" | "THIRTY_MINUTE"
) {
  return useQuery({
    queryKey: ["intraday-chart", symbol, timeframe],
    queryFn: () => fetchIntradayChart(symbol, timeframe),
    enabled: Boolean(symbol),
    refetchInterval: 15_000,
  });
}

export function useTrackerOutcomes() {
  return useQuery({
    queryKey: ["tracker-outcomes"],
    queryFn: fetchTrackerOutcomes,
    refetchInterval: 15_000,
  });
}

export function useSurveillanceList() {
  return useQuery({
    queryKey: ["surveillance-list"],
    queryFn: fetchSurveillanceList,
  });
}

export function useSyncSurveillance() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: syncSurveillanceList,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["surveillance-list"] });
      void queryClient.invalidateQueries({ queryKey: ["watchlist"] });
    },
  });
}

export function useCalendarAndPulse() {
  return useQuery({
    queryKey: ["calendar-and-pulse"],
    queryFn: fetchCalendarAndPulse,
    refetchInterval: 60_000,
  });
}
