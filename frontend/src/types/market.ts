export type Timeframe =
  | "ONE_MINUTE"
  | "FIVE_MINUTE"
  | "FIFTEEN_MINUTE"
  | "THIRTY_MINUTE"
  | "ONE_HOUR"
  | "ONE_DAY";

export interface Candle {
  symbol: string;
  symbol_token: string;
  timeframe: Timeframe;
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface Tick {
  symbol: string;
  symbol_token: string;
  ltp: number;
  volume: number;
  exchange_timestamp: string;
}

export interface DepthLevel {
  price: number;
  quantity: number;
  orders: number;
}

export interface MarketDepthSnapshot {
  symbol: string;
  symbol_token: string;
  ltp: number;
  upper_circuit: number;
  lower_circuit: number;
  best_bid: number;
  best_ask: number;
  spread_pct: number;
  top5_buy: DepthLevel[];
  top5_sell: DepthLevel[];
}

export interface FeedHealth {
  provider: "angelone" | "mock";
  session_active: boolean;
  websocket_connected: boolean;
  subscribed_count: number;
  last_tick_at: string | null;
  is_stale: boolean;
  degraded?: boolean;
  degraded_reason?: string | null;
}

export interface SyncScripsResponse {
  provider: string;
  synced_count: number;
  synced_at: string;
}

export interface WatchlistInstrument {
  symbol: string;
  symboltoken: string;
  name: string;
  instrumenttype: string;
  sector: string;
  market_cap_cr: number | null;
  ttm_revenue_cr?: number | null;
  net_profit_cr?: number | null;
  debt_cr?: number | null;
  operating_cash_flow_cr?: number | null;
  is_watchlist: boolean;
  surveillance_flags?: {
    blacklisted?: boolean;
    categories?: string[];
    stage?: string | null;
  } | null;
}

export interface MarketRegimeSnapshot {
  regime: "Trending Bull" | "Sideways Chop" | "High-VIX Shock";
  nifty_ltp: number | null;
  nifty_vwap: number | null;
  nifty_ema20: number | null;
  nifty_ema50: number | null;
  nifty_adx14: number | null;
  india_vix: number | null;
  suppress_breakouts: boolean;
  warning_badge: string | null;
  evaluated_at: string;
  stale?: boolean;
}

export interface SystemStatus {
  app_mode: "ALERTS_ONLY";
  feed_health: FeedHealth;
  config: Record<string, string | number | boolean>;
  regime_status: string;
  regime_detail?: MarketRegimeSnapshot | null;
  telegram_status: string;
}

export type PageTab =
  | "dashboard"
  | "intraday"
  | "swing"
  | "news"
  | "rag"
  | "tracker";

export interface NewsEventView {
  id: number;
  source: string;
  external_id: string;
  symbol: string | null;
  title: string;
  raw_url: string | null;
  published_at: string;
  stage1_status: string;
  stage1_reason?: string | null;
  max_cosine_similarity?: number | null;
  router_route?: string | null;
  event_type: string | null;
  intent_direction: string | null;
  materiality_score: number | null;
  priced_in_risk: string | null;
  key_numbers: Record<string, unknown> | null;
  summary: string | null;
  llm_model: string | null;
  extraction_method?: string | null;
  breaking_alert_triggered: boolean;
  created_at: string;
}

export interface IngestionSummary {
  total_fetched: number;
  skipped_existing: number;
  filtered_non_watchlist: number;
  blocked_reg30_noise: number;
  deduped_cosine: number;
  dropped_routine_router: number;
  scored_by_llm: number;
  breaking_alerts_sent: number;
  events: NewsEventView[];
}

export interface AlertHistoryRecord {
  id: number;
  alert_type: string;
  symbol: string | null;
  direction: string | null;
  confluence_score: number | null;
  regime: string | null;
  catalyst_summary: string | null;
  telegram_status: string;
  created_at: string;
}

export interface AlertHistoryResponse {
  dry_run: boolean;
  retry_queue_size: number;
  alerts: AlertHistoryRecord[];
}

export interface PillarScoreBreakdown {
  trend_30m_score: number;
  trend_30m_detail: string;
  vwap_orh_score: number;
  vwap_orh_detail: string;
  rsi_momentum_score: number;
  rsi_momentum_detail: string;
  rvol_catalyst_score: number;
  rvol_catalyst_detail: string;
  exhaustion_penalty: number;
  total_score: number;
}

export interface DepthCheckResult {
  symbol: string;
  passed: boolean;
  action: "PASS" | "WARN" | "SUPPRESS";
  spread_pct: number;
  upper_circuit_distance_pct: number;
  lower_circuit_distance_pct: number;
  top5_buy_qty: number;
  top5_sell_qty: number;
  reasons: string[];
}

export interface TradePlanResult {
  symbol: string;
  direction: "LONG" | "SHORT";
  ltp: number;
  atr14: number;
  entry_zone_low: number;
  entry_zone_high: number;
  stop_loss: number;
  target_price: number;
  risk_per_share: number;
  reward_per_share: number;
  risk_reward_ratio: number;
  suggested_qty: number;
  risk_inr: number;
}

export interface IntradaySignalEvaluation {
  symbol: string;
  sector: string;
  direction: "LONG" | "SHORT";
  candle_timestamp: string;
  ltp: number;
  confluence_score: number;
  threshold: number;
  pillars: PillarScoreBreakdown;
  regime: MarketRegimeSnapshot;
  depth_check: DepthCheckResult | null;
  trade_plan: TradePlanResult | null;
  surveillance_flags: string[];
  calendar_tag: string | null;
  sector_overlap_warning: string | null;
  exhaustion_warning: string | null;
  catalyst_summary: string | null;
  news_materiality_score: number | null;
  status: "ALERT_SENT" | "SUPPRESSED" | "BELOW_THRESHOLD";
  suppression_reasons: string[];
  alert_id: number | null;
  features_snapshot: Record<string, unknown>;
}

export interface IndicatorOverlayPoint {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  ema20: number | null;
  ema50: number | null;
  vwap: number | null;
  rsi14: number | null;
  orh: number | null;
  orl: number | null;
}

export interface IntradayChartBundle {
  symbol: string;
  timeframe: "FIVE_MINUTE" | "THIRTY_MINUTE";
  orh: number | null;
  orl: number | null;
  bars: IndicatorOverlayPoint[];
  latest_signal: IntradaySignalEvaluation | null;
}

export interface SignalOutcomeView {
  id: number;
  alert_id: number;
  symbol: string;
  strategy_type: string;
  direction: "LONG" | "SHORT";
  entry_price: number;
  stop_loss: number;
  target_price: number;
  status: "OPEN" | "TARGET_HIT" | "STOP_HIT" | "EXPIRED";
  exit_price: number | null;
  pnl_r_multiple: number | null;
  evaluated_at: string | null;
  features_snapshot: Record<string, unknown> | null;
  created_at: string;
}

export interface OutcomeKpis {
  total_signals: number;
  open_count: number;
  target_hit_count: number;
  stop_hit_count: number;
  expired_count: number;
  resolved_count: number;
  win_rate_pct: number;
  avg_r_multiple: number;
  total_r_multiple: number;
}

export interface OutcomesResponse {
  kpis: OutcomeKpis;
  outcomes: SignalOutcomeView[];
}

export interface SurveillanceEntry {
  symbol: string;
  categories: string[];
  stage: string | null;
  source: string;
  updated_at: string;
}

export interface SurveillanceResponse {
  last_synced_at: string | null;
  count: number;
  entries: SurveillanceEntry[];
}

export interface CalendarResponse {
  calendar: {
    recurring_weekly: Array<{
      name: string;
      weekday: number;
      start_ist: string;
      end_ist: string;
      severity: string;
      block_new_breakouts: boolean;
      note: string;
    }>;
    scheduled_events: Array<{
      date: string;
      name: string;
      severity: string;
      block_new_breakouts: boolean;
      note: string;
    }>;
  };
  today: {
    evaluated_at_ist: string;
    events_today: string[];
    in_high_volatility_window: boolean;
    block_new_breakouts: boolean;
    tag: string | null;
  };
  global_pulse: {
    gift_nifty_chg_pct: number | null;
    sp500_close_chg_pct: number | null;
    nasdaq_close_chg_pct: number | null;
    brent_crude_usd: number | null;
    usd_inr: number | null;
    source: "live" | "unavailable";
    fetched_at: string;
  };
}

export interface RagCitation {
  symbol: string;
  fiscal_year: string;
  document_name: string;
  section_title: string;
  page_number: number;
  reranker_score: number;
  rrf_score: number;
  excerpt: string;
}

export interface RagAnswerResponse {
  symbol: string;
  question: string;
  fiscal_year_filter: string | null;
  answer: string;
  sql_fundamentals: Record<string, unknown>;
  citations: RagCitation[];
  model_used: string;
  reranker_mode: string;
}

export interface SwingScorecardView {
  id: number;
  symbol: string;
  fiscal_years_covered: string[];
  red_flag_detected: boolean;
  red_flag_details: Record<string, unknown>;
  growth_capex_score: number;
  management_promise_audit: Record<string, unknown>;
  overall_quality_score: number;
  citations: RagCitation[];
  model_name: string;
  created_at: string;
}

export interface SwingOverlayPoint {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  ema20: number | null;
  ema50: number | null;
  ema200: number | null;
  atr14: number | null;
}

export interface SwingSignalEvaluation {
  symbol: string;
  sector: string;
  setup_type: "TREND_PULLBACK" | "LOW_ATR_BREAKOUT" | "NO_SETUP";
  direction: "LONG";
  candle_timestamp: string | null;
  ltp: number | null;
  confluence_score: number;
  ema20: number | null;
  ema50: number | null;
  ema200: number | null;
  atr14: number | null;
  atr_compression_ratio: number | null;
  rag_scorecard: SwingScorecardView | null;
  red_flag_detected: boolean;
  depth_check: DepthCheckResult | null;
  trade_plan: TradePlanResult | null;
  status: "ALERT_SENT" | "SUPPRESSED_RED_FLAG" | "SUPPRESSED" | "NO_SETUP";
  suppression_reasons: string[];
  alert_id: number | null;
  summary: string;
}

export interface SwingChartBundle {
  symbol: string;
  timeframe: "ONE_HOUR" | "ONE_DAY";
  bars: SwingOverlayPoint[];
  scorecard: SwingScorecardView | null;
  latest_signal: SwingSignalEvaluation | null;
}

export interface WalkForwardFoldResult {
  fold_index: number;
  start_date: string;
  end_date: string;
  bars_count: number;
  trades: number;
  return_pct: number;
  win_rate_pct: number;
  max_drawdown_pct: number;
  sharpe_ratio: number;
}

export interface BacktestSummary {
  symbol: string;
  timeframe: Timeframe;
  strategy_name: string;
  data_source: "timescaledb" | "adapter_backfill";
  bars_evaluated: number;
  lookback_days: number;
  initial_capital_inr: number;
  final_equity_inr: number;
  net_return_pct: number;
  win_rate_pct: number;
  max_drawdown_pct: number;
  sharpe_ratio: number;
  total_trades: number;
  total_fees_inr: number;
  walk_forward_folds: WalkForwardFoldResult[];
  equity_curve: Array<{ date: string; equity: number }>;
}

export interface MetaModelReadiness {
  mode: "PHASE_1_PASSTHROUGH" | "PHASE_2_ACTIVE";
  model_exists: boolean;
  model_path: string;
  labeled_samples: number;
  min_samples_required: number;
  min_probability: number;
  ready_for_phase_2: boolean;
}

export interface MetaModelTrainingReport {
  trained: boolean;
  active: boolean;
  labeled_samples: number;
  min_required: number;
  wins: number;
  losses: number;
  train_accuracy: number | null;
  model_path: string;
  feature_importances: Record<string, number>;
  message: string;
}

export type WsInboundEvent =
  | {
      type: "snapshot";
      data: {
        health: FeedHealth;
        ticks: Tick[];
      };
    }
  | {
      type: "tick";
      data: Tick;
    }
  | {
      type: "health";
      data: FeedHealth;
    }
  | {
      type: "candle_closed";
      data: Candle;
    }
  | {
      type: "news_event";
      data: NewsEventView;
    }
  | {
      type: "regime";
      data: MarketRegimeSnapshot;
    }
  | {
      type: "intraday_signal";
      data: IntradaySignalEvaluation;
    }
  | {
      type: "swing_signal";
      data: SwingSignalEvaluation;
    }
  | {
      type: "alert";
      data: {
        alert_id: number | null;
        alert_type: string;
        symbol: string | null;
        status: string;
        created_at: string;
      };
    }
  | {
      type: "pong";
    };

export type PreflightCheckStatus = "PASS" | "WARN" | "FAIL";

export type PreflightCheckKey =
  | "db_policies"
  | "ollama"
  | "market_data"
  | "telegram";

export type RagParserMode = "fast" | "deep";

export type RagJobStatus = "queued" | "processing" | "completed" | "failed";

export interface RagIngestionJobView {
  job_id: string;
  batch_id: string;
  symbol: string;
  fiscal_year: string;
  document_name: string;
  parser_mode: RagParserMode;
  engine_used: RagParserMode | null;
  fallback_used: boolean;
  fallback_reason: string | null;
  status: RagJobStatus;
  chunks_indexed: number;
  error: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface RagUploadBatchResponse {
  status: string;
  batch_id: string;
  symbol: string;
  parser_mode: RagParserMode;
  queued_count: number;
  jobs: RagIngestionJobView[];
}

export interface RagClearJobsResponse {
  cleared_count: number;
  remaining_jobs: number;
}

export interface RagIndexedDocumentSummary {
  symbol: string;
  fiscal_year: string;
  chunk_count: number;
  documents: string[];
  last_indexed_at: string | null;
}

export interface PreflightCheckItem {
  key: PreflightCheckKey;
  title: string;
  status: PreflightCheckStatus;
  summary: string;
  details: Record<string, unknown>;
}

export interface FundamentalsSyncItem {
  symbol: string;
  yf_symbol: string;
  status: string;
  sector: string | null;
  industry: string | null;
  market_cap_cr: number | null;
  ttm_revenue_cr: number | null;
  net_profit_cr: number | null;
  debt_cr: number | null;
  missing_fields: string[];
  error: string | null;
}

export interface FundamentalsSyncReport {
  synced_at: string;
  total_watchlist: number;
  updated_count: number;
  skipped_count: number;
  items: FundamentalsSyncItem[];
}

export interface PreflightReport {
  overall_status: PreflightCheckStatus;
  ready_for_live_cutover: boolean;
  app_mode: "ALERTS_ONLY";
  market_data_provider: "mock" | "angelone";
  use_mock_ai: boolean;
  telegram_dry_run: boolean;
  checked_at: string;
  checks: PreflightCheckItem[];
}
