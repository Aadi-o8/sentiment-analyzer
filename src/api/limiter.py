# src/api/limiter.py
import time
from collections import defaultdict, deque
from fastapi import Request, HTTPException


class RateLimiter:
    """
    Sliding window rate limiter.

    Why sliding window over fixed window?
    Fixed window: allows bursts at window boundaries. A client could send
    100 requests at 11:59:59 and 100 more at 12:00:01 — 200 requests in
    2 seconds despite a "100/minute" limit.

    Sliding window: tracks exact timestamps of recent requests. At any
    point in time, we count requests in the last `window_seconds`. No
    boundary bursts possible.

    In production you'd use Redis for this (shared across multiple API
    instances). Here we use in-memory dicts which works for a single instance.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # client_id → deque of request timestamps
        self._requests: dict[str, deque] = defaultdict(deque)

    def _get_client_id(self, request: Request) -> str:
        # Use X-Forwarded-For if behind a proxy, else direct IP
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host

    def check(self, request: Request) -> None:
        client_id = self._get_client_id(request)
        now = time.time()
        window_start = now - self.window_seconds
        queue = self._requests[client_id]

        # Remove timestamps outside the sliding window
        while queue and queue[0] < window_start:
            queue.popleft()

        if len(queue) >= self.max_requests:
            retry_after = int(queue[0] + self.window_seconds - now) + 1
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "Rate limit exceeded",
                    "limit": self.max_requests,
                    "window_seconds": self.window_seconds,
                    "retry_after_seconds": retry_after
                }
            )

        queue.append(now)


# Single shared instance
rate_limiter = RateLimiter(max_requests=60, window_seconds=60)