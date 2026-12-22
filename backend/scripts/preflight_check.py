"""CLI live-cutover preflight verification for TimescaleDB, Ollama, Angel One & Telegram."""

from __future__ import annotations

import argparse
import asyncio
import sys

from backend.shared.config import Settings, get_settings
from backend.shared.db import create_engine_and_sessionmaker
from backend.shared.diagnostics import PreflightReport, run_preflight_checks
from backend.shared.logging_config import configure_structured_logging
from backend.shared.market_data.base import MarketDataAdapter


def format_preflight_table(report: PreflightReport) -> str:
    """Format PreflightReport as an operator-friendly console summary."""
    lines = [
        "=" * 78,
        f"PREFLIGHT REPORT ({report.app_mode}) | Overall: {report.overall_status} "
        f"| Live Ready: {report.ready_for_live_cutover}",
        f"Provider={report.market_data_provider} | USE_MOCK_AI={report.use_mock_ai} "
        f"| TELEGRAM_DRY_RUN={report.telegram_dry_run}",
        "-" * 78,
    ]
    for check in report.checks:
        lines.append(f"[{check.status:4s}] {check.title:<22s} | {check.summary}")
    lines.append("=" * 78)
    return "\n".join(lines)


async def run_preflight_cli(
    *,
    settings: Settings | None = None,
    adapter: MarketDataAdapter | None = None,
    skip_db: bool = False,
) -> PreflightReport:
    """Run all preflight checks cleanly from CLI context."""
    cfg = settings or get_settings()
    configure_structured_logging(cfg)
    engine = None
    session_factory = None
    if not skip_db:
        engine, session_factory = create_engine_and_sessionmaker(cfg.database_url, echo=False)

    try:
        return await run_preflight_checks(
            settings=cfg,
            session_factory=session_factory,
            adapter=adapter,
            ollama_timeout_seconds=60.0,
        )
    finally:
        if engine is not None:
            await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify live readiness before switching from mock to Angel One SmartAPI."
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip live PostgreSQL/TimescaleDB connection and validate static DDL only.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of table text.",
    )
    args = parser.parse_args(argv)

    report = asyncio.run(run_preflight_cli(skip_db=args.skip_db))
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_preflight_table(report))

    return 1 if report.overall_status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
