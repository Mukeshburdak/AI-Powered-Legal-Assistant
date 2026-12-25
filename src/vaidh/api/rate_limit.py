"""Thread-safe in-memory sliding-window rate limiter for authentication endpoints."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Bounds repeated requests per key within a sliding window (CPU/brute-force protection)."""

    def __init__(self, *, max_attempts: int = 10, window_seconds: int = 300) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.window_seconds = max(1, int(window_seconds))
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Record an attempt and return `(allowed, retry_after_seconds)`."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._events[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_attempts:
                retry_after = max(1, int(self.window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            # Prune idle keys occasionally to prevent unbounded map growth
            if len(self._events) > 10000:
                stale = [k for k, dq in self._events.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._events[k]
            return True, 0
