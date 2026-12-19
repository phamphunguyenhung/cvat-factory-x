"""Event log helpers for the showcase: real timestamps, secret redaction, bounded retry.

Rule: an event is only created at the moment something really ran. Nothing here fabricates a
timestamp, a count or a duration; callers pass measured values.
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime
from typing import Any, Callable

SECRET_ENV_KEYS = ("CVAT_LOCAL_TOKEN", "CVAT_LOCAL_PAT", "CVAT_LOCAL_PASSWORD", "CVAT_PAT", "CVAT_TOKEN")
_PATTERNS = [
    re.compile(r"(?i)\b(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b(token|password|passwd|secret|api[_-]?key|pat)\s*[=:]\s*[^\s,;'\"]+"),
]
REDACTED = "[REDACTED]"
RETRYABLE_HTTP = ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "HTTP 429")


def now_iso() -> str:
    """Wall-clock time of the call (local tz, ms precision)."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def redact_text(text: str) -> str:
    for k in SECRET_ENV_KEYS:
        v = os.environ.get(k)
        if v and len(v) >= 6:
            text = text.replace(v, REDACTED)
    text = _PATTERNS[0].sub(rf"\1 {REDACTED}", text)
    return _PATTERNS[1].sub(rf"\1={REDACTED}", text)


def redact(obj: Any) -> Any:
    """Recursive: audit.redact for secret-looking keys, then scrub secret values inside strings."""
    try:
        from release_control.audit import redact as key_redact
        obj = key_redact(obj)
    except ImportError:
        pass
    return _scrub(obj)


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


def make_event(stage: str, event: str, detail: dict | None = None, ts: str | None = None) -> dict:
    return {"ts": ts or now_iso(), "stage": stage, "event": event, "detail": redact(detail or {})}


def is_retryable(exc: BaseException) -> bool:
    import requests
    if isinstance(exc, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError)):
        return True
    return any(m in str(exc) for m in RETRYABLE_HTTP)


def with_retry(fn: Callable[[], Any], *, attempts: int = 3, base_delay: float = 0.5,
               deadline_s: float = 60.0, sleep: Callable[[float], None] = time.sleep,
               on_retry: Callable[[int, BaseException], None] | None = None) -> Any:
    """Bounded retry with exponential backoff and an overall deadline. Non-retryable errors raise at once."""
    t0 = time.monotonic()
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if i >= attempts or not is_retryable(exc) or time.monotonic() - t0 + base_delay * 2 ** (i - 1) > deadline_s:
                raise
            if on_retry:
                on_retry(i, exc)
            sleep(base_delay * 2 ** (i - 1))
    raise RuntimeError("unreachable")
