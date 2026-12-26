"""Simple exponential backoff helper for transient network operations."""

from __future__ import annotations

import random
import time
from collections.abc import Callable


def call_with_backoff[T](
    fn: Callable[[], T],
    *,
    is_retryable: Callable[[Exception], bool],
    max_retries: int = 4,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Invoke `fn`, retrying retryable exceptions with capped exponential backoff and jitter."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable(exc):
                raise
            exp_delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            jitter = random.uniform(0.0, exp_delay * 0.25)
            sleep_fn(exp_delay + jitter)
            attempt += 1
