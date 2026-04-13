# src/api/limiter.py
import time
from collections import defaultdict, deque
from fastapi import Request, HTTPException


class RateLimiter:

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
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