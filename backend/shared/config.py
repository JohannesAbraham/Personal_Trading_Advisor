"""Application configuration loaded strictly on the backend."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings sourced from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Hardcoded safety invariant: strictly analysis and alerts only.
    app_mode: Literal["ALERTS_ONLY"] = "ALERTS_ONLY"
    enable_dev_simulation: bool = False

    # Market Data (Read-Only)
    market_data_provider: Literal["angelone", "mock"] = "angelone"
    angelone_api_key: str = ""
    angelone_client_id: str = ""
    angelone_pin: str = ""
    angelone_totp_secret: str = ""
    angelone_daily_login_ist: str = "08:45"
    stale_tick_threshold_seconds: int = Field(default=10, ge=1)
    candle_timezone: str = "Asia/Kolkata"

    # Database (TimescaleDB + pgvector)
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/trading_analyst"
    db_echo: bool = False
    auto_migrate_on_startup: bool = True

    # Local AI Runtime (16 GB RAM Friendly)
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_model: str = "qwen3:8b"
    ollama_embedding_model: str = "qwen3-embedding:0.6b"
    ollama_max_loaded_models: int = Field(default=1, ge=1)
    use_mock_ai: bool = False

    # News & Filings Pipeline
    news_dedup_cosine_threshold: float = Field(default=0.85, gt=0.0, lt=1.0)
    breaking_news_min_materiality: int = Field(default=8, ge=1, le=10)
    news_poll_interval_seconds: int = Field(default=300, ge=30)
    news_max_pdf_pages: int = Field(default=10, ge=1, le=25)

    # Annual Report Hybrid RAG (Milestone 4)
    rag_embedding_model: str = "qwen3-embedding:0.6b"
    rag_reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    rag_embedding_dim: int = Field(default=512, ge=64, le=1024)
    rag_reranker_mode: Literal["auto", "enabled", "mock"] = "auto"

    # Phase-2 LightGBM Meta-Labeling (Milestone 4)
    lightgbm_model_path: str = "backend/backtest/artifacts/lightgbm_model.txt"
    lightgbm_min_samples: int = Field(default=50, ge=5)
    lightgbm_min_probability: float = Field(default=0.55, gt=0.0, lt=1.0)

    # Telegram Notifications (One-way alerts + read-only commands)
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_dry_run: bool = True
    telegram_intraday_cooldown_minutes: int = Field(default=45, ge=1)
    telegram_swing_cooldown_hours: int = Field(default=24, ge=1)

    # Deterministic Sizing Parameters (Analysis text only)
    account_capital_inr: float = Field(default=500_000.0, gt=0)
    risk_per_trade_pct: float = Field(default=0.75, gt=0, le=5.0)

    log_level: str = "INFO"

    def public_summary(self) -> dict[str, str | int | float | bool]:
        """Return safe non-secret config info for frontend diagnostics."""
        return {
            "app_mode": self.app_mode,
            "enable_dev_simulation": self.enable_dev_simulation,
            "market_data_provider": self.market_data_provider,
            "ollama_model": self.ollama_model,
            "ollama_embedding_model": self.ollama_embedding_model,
            "use_mock_ai": self.use_mock_ai,
            "telegram_dry_run": self.telegram_dry_run,
            "telegram_configured": bool(self.telegram_bot_token and self.telegram_chat_id),
            "angelone_credentials_configured": bool(
                self.angelone_api_key
                and self.angelone_client_id
                and self.angelone_pin
                and self.angelone_totp_secret
            ),
            "account_capital_inr": self.account_capital_inr,
            "risk_per_trade_pct": self.risk_per_trade_pct,
            "stale_tick_threshold_seconds": self.stale_tick_threshold_seconds,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
