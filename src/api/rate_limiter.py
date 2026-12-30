"""Configurable per-category rate limiting with trusted-proxy IP handling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import ipaddress
import os
import threading
import time
from typing import Protocol

from fastapi import HTTPException, Request, Response


@dataclass(frozen=True)
class RateLimitPolicy:
    category: str
    limit: int
    window_seconds: int
    fail_closed: bool


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int
    retry_after: int


class RateLimitBackend(Protocol):
    def check_and_increment(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        ...


class InMemorySlidingWindowBackend:
    """Single-process sliding-window rate limiter (not shared across multiple workers/replicas)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check_and_increment(self, key: str, limit: int, window_seconds: int) -> RateLimitResult:
        now = time.time()
        cutoff = now - window_seconds
        with self._lock:
            q = self._buckets.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                oldest = q[0] if q else now
                retry_after = max(1, int(oldest + window_seconds - now) + 1)
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_epoch=int(oldest + window_seconds),
                    retry_after=retry_after,
                )
            q.append(now)
            remaining = max(0, limit - len(q))
            oldest = q[0] if q else now
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_epoch=int(oldest + window_seconds),
                retry_after=0,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_DEFAULT_BACKEND = InMemorySlidingWindowBackend()
_ACTIVE_BACKEND: RateLimitBackend = _DEFAULT_BACKEND


def set_rate_limit_backend(backend: RateLimitBackend | None) -> None:
    global _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend or _DEFAULT_BACKEND


def get_rate_limit_backend() -> RateLimitBackend:
    return _ACTIVE_BACKEND


def get_policy(category: str) -> RateLimitPolicy:
    is_prod = os.getenv("APP_ENV", "development").strip().lower() == "production"
    if category == "auth":
        return RateLimitPolicy(
            category="auth",
            limit=max(1, int(os.getenv("RATE_LIMIT_AUTH_MAX", "10" if is_prod else "30"))),
            window_seconds=max(1, int(os.getenv("RATE_LIMIT_AUTH_WINDOW_SEC", "60"))),
            fail_closed=os.getenv("RATE_LIMIT_FAIL_MODE_SENSITIVE", "closed").strip().lower() != "open",
        )
    if category == "expensive":
        return RateLimitPolicy(
            category="expensive",
            limit=max(1, int(os.getenv("RATE_LIMIT_EXPENSIVE_MAX", "10" if is_prod else "30"))),
            window_seconds=max(1, int(os.getenv("RATE_LIMIT_EXPENSIVE_WINDOW_SEC", "60"))),
            fail_closed=os.getenv("RATE_LIMIT_FAIL_MODE_SENSITIVE", "closed").strip().lower() != "open",
        )
    return RateLimitPolicy(
        category="read",
        limit=max(1, int(os.getenv("RATE_LIMIT_READ_MAX", "60" if is_prod else "120"))),
        window_seconds=max(1, int(os.getenv("RATE_LIMIT_READ_WINDOW_SEC", "60"))),
        fail_closed=os.getenv("RATE_LIMIT_FAIL_MODE_READ", "open").strip().lower() == "closed",
    )


def _is_trusted_proxy(peer_ip: str) -> bool:
    raw = os.getenv("TRUSTED_PROXY_IPS", "").strip()
    if not raw or not peer_ip:
        return False
    try:
        peer_addr = ipaddress.ip_address(peer_ip)
    except ValueError:
        return False
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        try:
            if "/" in item:
                if peer_addr in ipaddress.ip_network(item, strict=False):
                    return True
            elif peer_addr == ipaddress.ip_address(item):
                return True
        except ValueError:
            continue
    return False


def resolve_client_ip(request: Request) -> str:
    peer_ip = request.client.host if request.client and request.client.host else "unknown"
    if _is_trusted_proxy(peer_ip):
        fwd = request.headers.get("X-Forwarded-For", "").strip()
        if fwd:
            return fwd.split(",")[0].strip() or peer_ip
    return peer_ip


def enforce_rate_limit(
    request: Request,
    response: Response,
    category: str,
    org_id: int | None = None,
    user_id: int | None = None,
) -> None:
    if os.getenv("RATE_LIMIT_ENABLED", "1").strip() != "1":
        return

    policy = get_policy(category)
    if org_id is not None and user_id is not None:
        identity = f"org:{int(org_id)}:user:{int(user_id)}"
    else:
        identity = f"ip:{resolve_client_ip(request)}"
    bucket_key = f"{category}:{identity}"

    try:
        res = _ACTIVE_BACKEND.check_and_increment(bucket_key, policy.limit, policy.window_seconds)
    except Exception as exc:
        if policy.fail_closed:
            raise HTTPException(
                status_code=503,
                detail="Rate limiter unavailable for protected operation.",
            ) from exc
        return

    headers = {
        "X-RateLimit-Limit": str(res.limit),
        "X-RateLimit-Remaining": str(res.remaining),
        "X-RateLimit-Reset": str(res.reset_epoch),
    }
    for k, v in headers.items():
        response.headers[k] = v

    if not res.allowed:
        headers["Retry-After"] = str(res.retry_after)
        raise HTTPException(
            status_code=429,
            detail={
                "detail": "Rate limit exceeded.",
                "error_code": "rate_limit_exceeded",
                "retry_after_seconds": res.retry_after,
            },
            headers=headers,
        )
