import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  FileUp,
  Loader2,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  XCircle,
  Zap,
} from "lucide-react";
import { useWatchlist } from "../hooks/useMarketData";
import {
  useClearRagJobs,
  useQueryAnnualReportRag,
  useRagDocuments,
  useRagJobs,
  useRagScorecards,
  useRunRagScorecard,
  useUploadRagPdfs,
} from "../hooks/useSwingRagBacktest";
import type { RagJobStatus, RagParserMode } from "../types/market";

interface QueuedDraftFile {
  id: string;
  file: File;
  fiscalYear: string;
}

function inferFiscalYearFromFilename(filename: string): string {
  const stem = filename.replace(/\.[^.]+$/, "");
  const shortMatch = /(?:^|[^a-z0-9])fy[\s_-]*(?:20)?(\d{2})(?:[^a-z0-9]|$)/i.exec(
    stem
  );
  if (shortMatch) {
    return `FY${shortMatch[1]}`;
  }
  const spanMatch = /(?:^|[^0-9])(?:20)?(\d{2})\s*[-_/]\s*(?:20)?(\d{2})(?:[^0-9]|$)/.exec(
    stem
  );
  if (spanMatch) {
    const startYr = Number(spanMatch[1]);
    const endYr = Number(spanMatch[2]);
    if (endYr === (startYr + 1) % 100) {
      return `FY${spanMatch[2]}`;
    }
  }
  return "FY26";
}

export function cleanCitationSectionTitle(raw: string, maxLen = 80): string {
  const cleaned = raw
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<\/?sup[^>]*>/gi, "")
    .replace(/<[^>]+>/g, " ")
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/[*_`]+/g, "")
    .replace(/\|+/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (!cleaned) {
    return "Annual Report Section";
  }
  if (cleaned.length <= maxLen) {
    return cleaned;
  }
  return `${cleaned.slice(0, Math.max(1, maxLen - 3)).trimEnd()}...`;
}

function jobStatusBadgeClasses(status: RagJobStatus): string {
  switch (status) {
    case "completed":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "processing":
      return "border-sky-500/50 bg-sky-500/20 text-sky-200";
    case "failed":
      return "border-rose-500/50 bg-rose-500/20 text-rose-200";
    default:
      return "border-amber-500/40 bg-amber-500/15 text-amber-200";
  }
}

function JobStatusIcon({ status }: { status: RagJobStatus }) {
  if (status === "completed") {
    return <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />;
  }
  if (status === "processing") {
    return <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" />;
  }
  if (status === "failed") {
    return <XCircle className="h-3.5 w-3.5 text-rose-400" />;
  }
  return <Clock className="h-3.5 w-3.5 text-amber-400" />;
}

export function AnnualReportRagPage() {
  const queryClient = useQueryClient();
  const { data: watchlist = [] } = useWatchlist();
  const equities = useMemo(
    () => watchlist.filter((w) => w.instrumenttype !== "AMXIDX"),
    [watchlist]
  );

  const [symbol, setSymbol] = useState("");
  const [parserMode, setParserMode] = useState<RagParserMode>("fast");
  const [selectedFiles, setSelectedFiles] = useState<QueuedDraftFile[]>([]);
  const [qaYearFilter, setQaYearFilter] = useState("");
  const [question, setQuestion] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const completedCountRef = useRef(0);

  useEffect(() => {
    if (equities.length > 0 && !equities.some((e) => e.symbol === symbol)) {
      setSymbol(equities[0].symbol);
    } else if (equities.length === 0 && symbol) {
      setSymbol("");
    }
  }, [equities, symbol]);

  const { data: scorecards = [] } = useRagScorecards();
  const { data: ragJobs = [] } = useRagJobs();
  const { data: indexedDocs = [] } = useRagDocuments();
  const clearJobs = useClearRagJobs();
  const uploadPdfs = useUploadRagPdfs();
  const runScorecard = useRunRagScorecard();
  const queryRag = useQueryAnnualReportRag();

  const clearableJobsCount = useMemo(
    () =>
      ragJobs.filter((j) => j.status === "failed" || j.status === "queued")
        .length,
    [ragJobs]
  );

  useEffect(() => {
    const completedNow = ragJobs.filter((j) => j.status === "completed").length;
    if (completedNow > completedCountRef.current) {
      completedCountRef.current = completedNow;
      void queryClient.invalidateQueries({ queryKey: ["rag-documents"] });
      void queryClient.invalidateQueries({ queryKey: ["rag-scorecards"] });
    }
  }, [ragJobs, queryClient]);

  const handleFileSelection = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const incoming: QueuedDraftFile[] = Array.from(fileList).map((f, idx) => ({
      id: `${f.name}-${f.size}-${f.lastModified}-${idx}`,
      file: f,
      fiscalYear: inferFiscalYearFromFilename(f.name),
    }));
    setSelectedFiles(incoming);
  };

  const updateDraftYear = (id: string, fy: string) => {
    setSelectedFiles((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, fiscalYear: fy.toUpperCase() } : item
      )
    );
  };

  const removeDraftFile = (id: string) => {
    setSelectedFiles((prev) => prev.filter((item) => item.id !== id));
  };

  const handleUpload = (e: FormEvent) => {
    e.preventDefault();
    if (selectedFiles.length === 0) return;
    uploadPdfs.mutate(
      {
        symbol,
        parser_mode: parserMode,
        items: selectedFiles.map((item) => ({
          file: item.file,
          fiscal_year: item.fiscalYear.trim() || "FY26",
        })),
      },
      {
        onSuccess: () => {
          setSelectedFiles([]);
          if (fileInputRef.current) {
            fileInputRef.current.value = "";
          }
        },
      }
    );
  };

  const handleAsk = (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    queryRag.mutate({
      symbol,
      question,
      fiscal_year: qaYearFilter.trim() || undefined,
    });
  };

  return (
    <div className="space-y-6">
      {/* Top Action Bar */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <BookOpen className="h-4 w-4 text-sky-400" />
            Annual Report Hybrid RAG (Dual-Engine · Qwen3-Embed 512d · RRF · Qwen3-Reranker · Qwen3 8B)
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Hard financial math stays in SQL (company_fundamentals). PDFs parse
            sequentially one-by-one (Fast pymupdf4llm or Deep 25-page Docling
            with automatic Fast fallback) and commit in batches of 16 chunks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => symbol && runScorecard.mutate(symbol)}
            disabled={runScorecard.isPending || !symbol}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {runScorecard.isPending
              ? "Auditing..."
              : symbol
                ? `Run Overnight Audit (${symbol})`
                : "Run Overnight Audit"}
          </button>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Left: Multi-PDF Queue Uploader + Queue Status + Indexed Docs + Scorecards */}
        <section className="space-y-4">
          <form
            onSubmit={handleUpload}
            className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs"
          >
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <FileUp className="h-4 w-4 text-sky-400" />
              Index Annual Reports / Concall PDFs (Sequential Queue)
            </h3>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                Stock Symbol
              </label>
              <select
                value={symbol}
                onChange={(e) => setSymbol(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
              >
                {equities.length > 0 ? (
                  equities.map((eq) => (
                    <option key={eq.symbol} value={eq.symbol}>
                      {eq.symbol}
                    </option>
                  ))
                ) : (
                  <option value="">No watchlist symbols</option>
                )}
              </select>
            </div>

            {/* Parser Mode Toggle */}
            <div className="space-y-1.5">
              <label className="block text-[11px] font-medium text-slate-400">
                Parser Mode
              </label>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setParserMode("fast")}
                  className={`flex items-start gap-1.5 rounded-lg border px-2.5 py-2 text-left transition ${
                    parserMode === "fast"
                      ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-200"
                      : "border-slate-800 bg-slate-950/70 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Zap className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <div>
                    <div className="font-semibold leading-tight">
                      Fast (Day / Low-RAM)
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] opacity-80">
                      pymupdf4llm
                    </div>
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => setParserMode("deep")}
                  className={`flex items-start gap-1.5 rounded-lg border px-2.5 py-2 text-left transition ${
                    parserMode === "deep"
                      ? "border-sky-500/60 bg-sky-500/15 text-sky-200"
                      : "border-slate-800 bg-slate-950/70 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <div>
                    <div className="font-semibold leading-tight">
                      Deep (Night / High-Precision)
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] opacity-80">
                      Docling (auto-fallback)
                    </div>
                  </div>
                </button>
              </div>
            </div>

            {/* Multi-file Input */}
            <div>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf"
                onChange={(e) => handleFileSelection(e.target.files)}
                className="block w-full text-[11px] text-slate-300 file:mr-2 file:rounded file:border-0 file:bg-slate-800 file:px-2.5 file:py-1 file:text-xs file:text-slate-100 hover:file:bg-slate-700"
              />
            </div>

            {/* Editable per-file FY tags */}
            {selectedFiles.length > 0 ? (
              <div className="space-y-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                  Selected PDFs ({selectedFiles.length}) · Editable FY Tags
                </div>
                {selectedFiles.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-center gap-2 rounded border border-slate-800/80 bg-slate-900/70 px-2 py-1"
                  >
                    <span
                      className="min-w-0 flex-1 truncate font-mono text-[11px] text-slate-200"
                      title={item.file.name}
                    >
                      {item.file.name}
                    </span>
                    <input
                      type="text"
                      value={item.fiscalYear}
                      onChange={(e) => updateDraftYear(item.id, e.target.value)}
                      placeholder="FY26"
                      aria-label={`Fiscal year for ${item.file.name}`}
                      className="w-16 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-center font-mono text-[11px] text-sky-300"
                    />
                    <button
                      type="button"
                      onClick={() => removeDraftFile(item.id)}
                      aria-label={`Remove ${item.file.name}`}
                      className="rounded p-0.5 text-slate-500 hover:bg-slate-800 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            ) : null}

            <button
              type="submit"
              disabled={selectedFiles.length === 0 || !symbol || uploadPdfs.isPending}
              className="w-full rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-2 font-medium text-sky-100 hover:bg-sky-500/25 disabled:opacity-50"
            >
              {uploadPdfs.isPending
                ? "Queueing PDFs..."
                : selectedFiles.length > 1
                  ? `Queue ${selectedFiles.length} PDFs (${parserMode.toUpperCase()})`
                  : "Upload & Queue PDF"}
            </button>

            {uploadPdfs.isError ? (
              <p className="text-[11px] text-rose-300">
                {uploadPdfs.error instanceof Error
                  ? uploadPdfs.error.message
                  : "Upload failed"}
              </p>
            ) : null}

            {uploadPdfs.data ? (
              <p className="text-[11px] text-emerald-300">
                Queued {uploadPdfs.data.queued_count} file(s) for{" "}
                {uploadPdfs.data.symbol} (batch {uploadPdfs.data.batch_id}).
                Processing sequentially below.
              </p>
            ) : null}
          </form>

          {/* Live Sequential Ingestion Queue */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-slate-100">
                  Ingestion Queue
                </h3>
                <span className="font-mono text-[10px] text-slate-400">
                  {ragJobs.filter((j) => j.status === "processing" || j.status === "queued").length}{" "}
                  active · {ragJobs.length} total
                </span>
              </div>

              <button
                type="button"
                onClick={() => clearJobs.mutate()}
                disabled={clearableJobsCount === 0 || clearJobs.isPending}
                className="inline-flex items-center gap-1 rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[11px] font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {clearJobs.isPending ? (
                  <>
                    <Loader2 className="h-3 w-3 animate-spin" />
                    Clearing...
                  </>
                ) : (
                  <>
                    <Trash2 className="h-3 w-3" />
                    Clear Failed / Queued
                  </>
                )}
              </button>
            </div>

            {clearJobs.isError ? (
              <p className="mb-2 text-[11px] text-rose-300">
                {clearJobs.error instanceof Error
                  ? clearJobs.error.message
                  : "Failed to clear queue jobs"}
              </p>
            ) : null}

            {ragJobs.length === 0 ? (
              <p className="py-3 text-center text-[11px] text-slate-500">
                No queued PDF uploads yet.
              </p>
            ) : (
              <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
                {ragJobs.slice(0, 15).map((job) => (
                  <div
                    key={job.job_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <JobStatusIcon status={job.status} />
                        <span
                          className="truncate font-mono font-medium text-slate-200"
                          title={job.document_name}
                        >
                          {job.document_name}
                        </span>
                      </div>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase ${jobStatusBadgeClasses(
                          job.status
                        )}`}
                      >
                        {job.status}
                      </span>
                    </div>

                    <div className="mt-1 flex flex-wrap items-center justify-between gap-1 font-mono text-[10px] text-slate-400">
                      <span>
                        {job.symbol} · {job.fiscal_year} ·{" "}
                        {(job.engine_used ?? job.parser_mode).toUpperCase()}
                      </span>
                      <span>
                        {job.status === "completed"
                          ? `${job.chunks_indexed} chunks`
                          : job.status}
                      </span>
                    </div>

                    {job.fallback_used ? (
                      <div className="mt-1 flex items-center gap-1 text-[10px] text-amber-300">
                        <AlertTriangle className="h-3 w-3 shrink-0" />
                        <span>Deep Docling failed; auto-fallback to Fast completed</span>
                      </div>
                    ) : null}

                    {job.error ? (
                      <p className="mt-1 text-[10px] text-rose-300">
                        {job.error}
                      </p>
                    ) : null}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Indexed Documents Table */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-2.5 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Database className="h-4 w-4 text-emerald-400" />
              Indexed Documents (fundamental_vectors)
            </h3>

            {indexedDocs.length === 0 ? (
              <p className="py-3 text-center text-[11px] text-slate-500">
                No indexed annual report chunks yet.
              </p>
            ) : (
              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left font-mono text-[11px]">
                  <thead className="border-b border-slate-800 text-[10px] uppercase text-slate-400">
                    <tr>
                      <th className="py-1.5 pr-2">Symbol</th>
                      <th className="py-1.5 pr-2">FY</th>
                      <th className="py-1.5 pr-2">Files</th>
                      <th className="py-1.5 text-right">Chunks</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {indexedDocs.map((doc) => (
                      <tr
                        key={`${doc.symbol}-${doc.fiscal_year}`}
                        onClick={() => {
                          setSymbol(doc.symbol);
                          setQaYearFilter(doc.fiscal_year);
                        }}
                        className="cursor-pointer transition hover:bg-slate-800/50"
                        title={`Click to filter Q&A to ${doc.symbol} ${doc.fiscal_year}`}
                      >
                        <td className="py-1.5 pr-2 font-semibold text-slate-200">
                          {doc.symbol}
                        </td>
                        <td className="py-1.5 pr-2 text-sky-300">
                          {doc.fiscal_year}
                        </td>
                        <td
                          className="max-w-[120px] truncate py-1.5 pr-2 text-[10px] text-slate-400"
                          title={doc.documents.join(", ")}
                        >
                          {doc.documents.length} ({doc.documents[0] ?? ""})
                        </td>
                        <td className="py-1.5 text-right text-emerald-300">
                          {doc.chunk_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">
              Multi-Year Quality &amp; Red-Flag Scorecards
            </h3>
            {scorecards.length === 0 ? (
              <p className="py-4 text-center text-slate-400">
                Upload Annual Report PDFs and run Overnight Audit to generate
                scorecards.
              </p>
            ) : (
              <div className="space-y-3">
                {scorecards.map((card, idx) => (
                  <div
                    key={`${card.symbol}-${idx}`}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 p-3"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-bold text-white">
                        {card.symbol}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                          card.red_flag_detected
                            ? "border-rose-500/50 bg-rose-500/20 text-rose-200"
                            : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {card.red_flag_detected ? (
                          <ShieldAlert className="h-3 w-3" />
                        ) : (
                          <ShieldCheck className="h-3 w-3" />
                        )}
                        {card.red_flag_detected ? "RED FLAG" : "CLEAN"} ·{" "}
                        {card.overall_quality_score.toFixed(1)}/10
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-[10px] text-slate-400">
                      Years: {card.fiscal_years_covered.join(", ")} · Capex:{" "}
                      {card.growth_capex_score.toFixed(1)}/10
                    </p>
                    <p className="mt-1.5 text-[11px] text-slate-300">
                      {String(card.red_flag_details.summary ?? "")}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* Right: Interactive Cited Q&A */}
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-2">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Search className="h-4 w-4 text-emerald-400" />
            Hybrid RAG Q&amp;A (RRF Top-20 → Qwen3-Reranker → Qwen3 8B)
          </h3>

          <form onSubmit={handleAsk} className="space-y-3 text-xs">
            <div className="flex flex-wrap gap-2">
              <select
                value={symbol}
                onChange={(e) => setSymbol(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100"
              >
                {equities.length > 0 ? (
                  equities.map((eq) => (
                    <option key={eq.symbol} value={eq.symbol}>
                      {eq.symbol}
                    </option>
                  ))
                ) : (
                  <option value="">No watchlist symbols</option>
                )}
              </select>

              <input
                type="text"
                value={qaYearFilter}
                onChange={(e) => setQaYearFilter(e.target.value)}
                placeholder="Optional FY (e.g. FY25)"
                className="w-44 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100"
              />
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
                placeholder="Ask about auditor notes, capex guidance, contingent liabilities..."
              />
              <button
                type="submit"
                disabled={queryRag.isPending || !symbol || !question.trim()}
                className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {queryRag.isPending ? "Querying..." : "Ask RAG"}
              </button>
            </div>
          </form>

          {queryRag.isError ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              {queryRag.error instanceof Error
                ? queryRag.error.message
                : "Failed to query Annual Report RAG"}
            </div>
          ) : null}

          {queryRag.data ? (
            <div className="space-y-4 text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4">
                <div className="mb-3 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="font-mono">
                    Model: {queryRag.data.model_used}
                  </span>
                  <span className="font-mono">
                    Reranker: {queryRag.data.reranker_mode}
                  </span>
                </div>
                <div className="prose prose-invert prose-sm max-w-none leading-relaxed text-slate-100 prose-headings:mb-2 prose-headings:mt-3 prose-headings:text-slate-100 prose-p:my-1.5 prose-strong:text-white prose-ul:my-1.5 prose-li:my-0.5 prose-table:my-2 prose-th:border prose-th:border-slate-700 prose-th:bg-slate-900 prose-th:px-2.5 prose-th:py-1.5 prose-td:border prose-td:border-slate-800 prose-td:px-2.5 prose-td:py-1.5">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>
                    {queryRag.data.answer}
                  </ReactMarkdown>
                </div>

                <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-800 pt-3">
                  {Object.entries(queryRag.data.sql_fundamentals).map(
                    ([k, v]) =>
                      v !== null && v !== undefined ? (
                        <span
                          key={k}
                          className="rounded border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-slate-300"
                        >
                          SQL {k}: {String(v)}
                        </span>
                      ) : null
                  )}
                </div>
              </div>

              <div className="space-y-2">
                <h4 className="font-semibold text-slate-200">
                  Reranked Citations ({queryRag.data.citations.length})
                </h4>
                {queryRag.data.citations.map((cite, idx) => {
                  const fullCleanTitle = cleanCitationSectionTitle(
                    cite.section_title,
                    250
                  );
                  const shortCleanTitle = cleanCitationSectionTitle(
                    cite.section_title,
                    80
                  );
                  return (
                    <div
                      key={`${cite.document_name}-${cite.page_number}-${idx}`}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span
                          className="font-mono font-semibold text-sky-300"
                          title={fullCleanTitle}
                        >
                          {cite.fiscal_year} · {shortCleanTitle} · p.
                          {cite.page_number}
                        </span>
                        <div className="flex gap-2 font-mono text-[10px]">
                          <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                            Rerank: {(cite.reranker_score * 100).toFixed(1)}%
                          </span>
                          <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                            RRF: {cite.rrf_score.toFixed(4)}
                          </span>
                        </div>
                      </div>
                      <p className="mt-1.5 text-[11px] text-slate-300">
                        {cite.excerpt}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center text-xs text-slate-400">
              Upload Annual Report PDFs into the sequential queue, then ask a
              question above to inspect RRF + Qwen3-Reranker citations.
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
