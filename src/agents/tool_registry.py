"""Allowlisted, tenant-scoped, read-only investigation tool registry."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from src.agents.sql_tools import (
    fetch_account_context,
    fetch_period_invoices,
    fetch_period_payments,
    fetch_period_refunds,
    fetch_period_usage_summary,
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    required_args: tuple[str, ...]
    handler: Callable[..., list[dict]]


def _validate_month(value: Any) -> str:
    s = str(value or "").strip()
    parsed = date.fromisoformat(s)
    if parsed.day != 1:
        raise ValueError("billing_month_start must be YYYY-MM-01.")
    return parsed.isoformat()


class InvestigationToolRegistry:
    """Executes strictly allowlisted read-only tools scoped to (org_id, account_id)."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {
            "get_account_context": ToolSpec(
                name="get_account_context",
                description="Fetch account segment, currency, and subscription quota context.",
                required_args=("account_id",),
                handler=lambda account_id, org_id=None, **_: fetch_account_context(
                    account_id=int(account_id), org_id=org_id
                ),
            ),
            "get_period_invoices": ToolSpec(
                name="get_period_invoices",
                description="Fetch non-void invoices for the account and billing month.",
                required_args=("account_id", "billing_month_start"),
                handler=lambda account_id, billing_month_start, org_id=None, **_: fetch_period_invoices(
                    account_id=int(account_id),
                    billing_month_start=_validate_month(billing_month_start),
                    org_id=org_id,
                ),
            ),
            "get_period_payments": ToolSpec(
                name="get_period_payments",
                description="Fetch payment attempts and settled amounts for the billing month.",
                required_args=("account_id", "billing_month_start"),
                handler=lambda account_id, billing_month_start, org_id=None, **_: fetch_period_payments(
                    account_id=int(account_id),
                    billing_month_start=_validate_month(billing_month_start),
                    org_id=org_id,
                ),
            ),
            "get_period_refunds": ToolSpec(
                name="get_period_refunds",
                description="Fetch refund requests and processed refunds for the billing month.",
                required_args=("account_id", "billing_month_start"),
                handler=lambda account_id, billing_month_start, org_id=None, **_: fetch_period_refunds(
                    account_id=int(account_id),
                    billing_month_start=_validate_month(billing_month_start),
                    org_id=org_id,
                ),
            ),
            "get_period_usage": ToolSpec(
                name="get_period_usage",
                description="Fetch processed/failed usage day counts and peak seats for the month.",
                required_args=("account_id", "billing_month_start"),
                handler=lambda account_id, billing_month_start, org_id=None, **_: fetch_period_usage_summary(
                    account_id=int(account_id),
                    billing_month_start=_validate_month(billing_month_start),
                    org_id=org_id,
                ),
            ),
        }

    def list_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "required_args": list(t.required_args),
            }
            for t in self._tools.values()
        ]

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        authorized_account_id: int,
        org_id: int | None = None,
    ) -> dict[str, Any]:
        spec = self._tools.get(tool_name)
        if spec is None:
            return {"ok": False, "error": f"unknown_tool:{tool_name}"}

        if not isinstance(arguments, dict):
            return {"ok": False, "error": "invalid_arguments:must_be_object"}

        missing = [k for k in spec.required_args if k not in arguments]
        if missing:
            return {"ok": False, "error": f"missing_arguments:{missing}"}

        try:
            req_aid = int(arguments["account_id"])
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid_account_id"}

        if req_aid != int(authorized_account_id):
            return {"ok": False, "error": "cross_account_access_denied"}

        try:
            rows = spec.handler(org_id=org_id, **arguments)
            return {"ok": True, "tool": tool_name, "row_count": len(rows), "rows": rows}
        except Exception as exc:
            return {"ok": False, "error": f"tool_execution_error:{type(exc).__name__}"}
