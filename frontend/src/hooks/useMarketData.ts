import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  addWatchlistSymbol,
  fetchFeedHealth,
  fetchMarketDepth,
  fetchSystemPreflight,
  fetchSystemStatus,
  fetchWatchlist,
  reconnectMarketData,
  removeWatchlistSymbol,
  syncScripMaster,
  syncWatchlistFundamentals,
} from "../api/marketData";

export function useSystemStatus() {
  return useQuery({
    queryKey: ["system-status"],
    queryFn: fetchSystemStatus,
    refetchInterval: 10_000,
  });
}

export function useSystemPreflight(enabled = false) {
  return useQuery({
    queryKey: ["system-preflight"],
    queryFn: fetchSystemPreflight,
    enabled,
    staleTime: 15_000,
  });
}

export function useFeedHealth() {
  return useQuery({
    queryKey: ["market-data-health"],
    queryFn: fetchFeedHealth,
    refetchInterval: 5_000,
  });
}

export function useWatchlist() {
  return useQuery({
    queryKey: ["watchlist"],
    queryFn: fetchWatchlist,
  });
}

export function useMarketDepth(symbol: string | null) {
  return useQuery({
    queryKey: ["market-depth", symbol],
    queryFn: () => fetchMarketDepth(symbol ?? ""),
    enabled: Boolean(symbol),
    refetchInterval: 5_000,
  });
}

export function useAddWatchlistSymbol() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: addWatchlistSymbol,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["watchlist"] });
    },
  });
}

export function useRemoveWatchlistSymbol() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: removeWatchlistSymbol,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["watchlist"] });
    },
  });
}

export function useSyncFundamentals() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: syncWatchlistFundamentals,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["watchlist"] });
    },
  });
}

export function useReconnectMarketData() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: reconnectMarketData,
    onSuccess: (health) => {
      queryClient.setQueryData(["market-data-health"], health);
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
    },
  });
}

export function useSyncScrips() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: syncScripMaster,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["watchlist"] });
      void queryClient.invalidateQueries({ queryKey: ["market-data-health"] });
      void queryClient.invalidateQueries({ queryKey: ["system-status"] });
    },
  });
}
