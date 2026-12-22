import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  fetchAlertsHistory,
  fetchNewsEvents,
  triggerNewsIngest,
} from "../api/news";

export function useNewsEvents(filters?: {
  symbol?: string;
  stage1_status?: string;
  min_materiality?: number;
}) {
  return useQuery({
    queryKey: ["news-events", filters ?? {}],
    queryFn: () => fetchNewsEvents(filters),
    refetchInterval: 15_000,
  });
}

export function useAlertsHistory(limit = 30) {
  return useQuery({
    queryKey: ["alerts-history", limit],
    queryFn: () => fetchAlertsHistory(limit),
    refetchInterval: 15_000,
  });
}

export function useIngestNews() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => triggerNewsIngest(),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["news-events"] });
      void queryClient.invalidateQueries({ queryKey: ["alerts-history"] });
    },
  });
}
