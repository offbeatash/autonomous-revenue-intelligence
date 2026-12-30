"""Bounded retry utilities with explicit error classification, exponential backoff, and jitter."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import random
import time
from typing import Callable, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from sqlalchemy.exc import OperationalError, TimeoutError as SATimeoutError

logger = logging.getLogger(__name__)
T = TypeVar("T")

TRANSIENT_MSSQL_CODES = {
    -2, 233, 1205, 4060, 10053, 10054, 10060,
    40197, 40501, 40613, 49918, 49919, 49920,
}


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_sec: float = 0.25
    max_delay_sec: float = 4.0
    jitter_ratio: float = 0.25

    @classmethod
    def from_env(cls, prefix: str = "RETRY") -> "RetryPolicy":
        return cls(
            max_attempts=max(1, int(os.getenv(f"{prefix}_MAX_ATTEMPTS", "3"))),
            base_delay_sec=max(0.01, float(os.getenv(f"{prefix}_BASE_DELAY_SEC", "0.25"))),
            max_delay_sec=max(0.1, float(os.getenv(f"{prefix}_MAX_DELAY_SEC", "4.0"))),
            jitter_ratio=min(1.0, max(0.0, float(os.getenv(f"{prefix}_JITTER_RATIO", "0.25")))),
        )


def is_retryable_db_error(exc: BaseException) -> bool:
    if isinstance(exc, (SATimeoutError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, OperationalError):
        msg = str(exc).lower()
        if any(tok in msg for tok in ("timeout", "deadlock", "connection", "broken pipe", "reset by peer")):
            return True
        orig = getattr(exc, "orig", None)
        args = getattr(orig, "args", ()) if orig else ()
        for a in args:
            if isinstance(a, int) and a in TRANSIENT_MSSQL_CODES:
                return True
        return True
    return False


def is_retryable_llm_error(exc: BaseException) -> bool:
    return isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError, TimeoutError))


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def compute_backoff_seconds(
    attempt: int,
    policy: RetryPolicy,
    retry_after: float | None = None,
    rng: random.Random | None = None,
) -> float:
    exp = min(policy.max_delay_sec, policy.base_delay_sec * (2 ** max(0, attempt - 1)))
    if retry_after is not None:
        exp = max(exp, min(policy.max_delay_sec, retry_after))
    rand = rng or random
    jitter_span = exp * policy.jitter_ratio
    delay = exp + rand.uniform(-jitter_span, jitter_span)
    return round(max(0.0, min(policy.max_delay_sec, delay)), 4)


def run_with_retry(
    operation: str,
    fn: Callable[[], T],
    is_retryable: Callable[[BaseException], bool],
    policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    pol = policy or RetryPolicy.from_env()
    last_exc: BaseException | None = None
    for attempt in range(1, pol.max_attempts + 1):
        try:
            result = fn()
            if attempt > 1:
                logger.info(
                    "Retry succeeded",
                    extra={
                        "event_type": "retry_outcome",
                        "operation": operation,
                        "attempt": attempt,
                        "max_attempts": pol.max_attempts,
                        "outcome": "succeeded",
                    },
                )
            return result
        except BaseException as exc:
            last_exc = exc
            retryable = is_retryable(exc)
            will_retry = retryable and attempt < pol.max_attempts
            backoff = (
                compute_backoff_seconds(attempt, pol, retry_after=extract_retry_after_seconds(exc))
                if will_retry
                else 0.0
            )
            logger.warning(
                "Operation attempt failed",
                extra={
                    "event_type": "retry_decision",
                    "operation": operation,
                    "attempt": attempt,
                    "max_attempts": pol.max_attempts,
                    "failure_category": type(exc).__name__,
                    "retry_decision": "retry" if will_retry else "stop",
                    "backoff_seconds": backoff,
                    "outcome": "retrying" if will_retry else "failed",
                },
            )
            if not will_retry:
                raise
            sleep_fn(backoff)
    assert last_exc is not None
    raise last_exc
