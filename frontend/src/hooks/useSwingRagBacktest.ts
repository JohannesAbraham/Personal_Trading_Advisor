import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  clearRagJobs,
  fetchLatestBacktest,
  fetchMetaModelStatus,
  fetchRagDocuments,
  fetchRagJobs,
  fetchRagScorecards,
  fetchSwingChart,
  fetchSwingSignals,
  queryAnnualReportRag,
  runRagScorecard,
  runVectorBtBacktest,
  trainMetaModel,
  uploadAnnualReportPdfs,
} from "../api/swingRagBacktest";

export function useSwingSignals() {
  return useQuery({
    queryKey: ["swing-signals"],
    queryFn: fetchSwingSignals,
    refetchInterval: 20_000,
  });
}

export function useSwingChart(
  symbol: string,
  timeframe: "ONE_HOUR" | "ONE_DAY"
) {
  return useQuery({
    queryKey: ["swing-chart", symbol, timeframe],
    queryFn: () => fetchSwingChart(symbol, timeframe),
    enabled: Boolean(symbol),
  });
}

export function useRagScorecards(symbol?: string) {
  return useQuery({
    queryKey: ["rag-scorecards", symbol ?? "ALL"],
    queryFn: () => fetchRagScorecards(symbol),
  });
}

export function useUploadRagPdfs() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: uploadAnnualReportPdfs,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["rag-jobs"] });
      void queryClient.invalidateQueries({ queryKey: ["rag-documents"] });
      void queryClient.invalidateQueries({ queryKey: ["rag-scorecards"] });
    },
  });
}

export function useRagJobs(batchId?: string) {
  return useQuery({
    queryKey: ["rag-jobs", batchId ?? "ALL"],
    queryFn: () => fetchRagJobs(batchId),
    refetchInterval: (query) => {
      const jobs = query.state.data ?? [];
      const active = jobs.some(
        (j) => j.status === "queued" || j.status === "processing"
      );
      return active ? 2_000 : 12_000;
    },
  });
}

export function useClearRagJobs() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => clearRagJobs(),
    onSuccess: async () => {
      await queryClient.invalidateQueries({
        queryKey: ["rag-jobs"],
        refetchType: "none",
      });
      await queryClient.refetchQueries({ queryKey: ["rag-jobs"] });
    },
  });
}

export function useRagDocuments(symbol?: string) {
  return useQuery({
    queryKey: ["rag-documents", symbol ?? "ALL"],
    queryFn: () => fetchRagDocuments(symbol),
    refetchInterval: 15_000,
  });
}

export function useRunRagScorecard() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (symbol: string) => runRagScorecard(symbol),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["rag-scorecards"] });
      void queryClient.invalidateQueries({ queryKey: ["swing-chart"] });
    },
  });
}

export function useQueryAnnualReportRag() {
  return useMutation({
    mutationFn: queryAnnualReportRag,
  });
}

export function useLatestBacktest() {
  return useQuery({
    queryKey: ["latest-backtest"],
    queryFn: fetchLatestBacktest,
  });
}

export function useRunVectorBtBacktest() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: runVectorBtBacktest,
    onSuccess: (data) => {
      queryClient.setQueryData(["latest-backtest"], data);
    },
  });
}

export function useMetaModelStatus() {
  return useQuery({
    queryKey: ["meta-model-status"],
    queryFn: fetchMetaModelStatus,
    refetchInterval: 20_000,
  });
}

export function useTrainMetaModel() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: trainMetaModel,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["meta-model-status"] });
    },
  });
}
