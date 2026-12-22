"""Safety & credential isolation verification tests."""

from __future__ import annotations

import ast
from pathlib import Path

from backend.shared.config import Settings

FORBIDDEN_BROKER_METHODS = {
    "placeOrder",
    "modifyOrder",
    "cancelOrder",
    "gttCreateRule",
    "gttModifyRule",
    "gttCancelRule",
    "convertPosition",
}


def test_no_forbidden_broker_order_calls_in_backend() -> None:
    """AST-verify that no file in backend/ imports or calls SmartAPI order/GTT endpoints."""
    backend_root = Path(__file__).resolve().parents[1]
    for py_file in backend_root.rglob("*.py"):
        if py_file.name == "test_config_and_safety.py":
            continue
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_BROKER_METHODS:
                raise AssertionError(f"Forbidden order attribute {node.attr} in {py_file}")
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_BROKER_METHODS:
                raise AssertionError(f"Forbidden order symbol {node.id} in {py_file}")
            if isinstance(node, ast.alias) and node.name in FORBIDDEN_BROKER_METHODS:
                raise AssertionError(f"Forbidden order import {node.name} in {py_file}")


def test_public_summary_never_exposes_secrets() -> None:
    """Ensure API-facing config summary strips Angel One & Telegram credentials."""
    settings = Settings(
        angelone_api_key="super-secret-api-key",
        angelone_client_id="CLIENT123",
        angelone_pin="9999",
        angelone_totp_secret="JBSWY3DPEHPK3PXP",
        telegram_bot_token="123456:ABC-SECRET",
        telegram_chat_id="-10012345",
    )
    summary = settings.public_summary()
    serialized = str(summary)

    assert settings.app_mode == "ALERTS_ONLY"
    assert summary["app_mode"] == "ALERTS_ONLY"
    assert summary["angelone_credentials_configured"] is True
    assert summary["telegram_configured"] is True
    for secret in [
        "super-secret-api-key",
        "CLIENT123",
        "9999",
        "JBSWY3DPEHPK3PXP",
        "123456:ABC-SECRET",
    ]:
        assert secret not in serialized
