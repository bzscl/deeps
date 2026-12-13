"""Shared circuit breaker for the synchronous Tavily tool."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import uuid4

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry


_SCRIPT = Path(__file__).with_suffix(".lua").read_text(encoding="utf-8")


@dataclass(frozen=True)
class Admission:
    state: str
    generation: str
    retry_after_ms: int


class SearchBreaker:
    """Use one atomic script per admission and one per completion, never across HTTP."""

    def __init__(self, client: Redis, key: str, threshold: int, cooldown_s: int, timeout_s: int):
        if not key.strip() or threshold < 1 or cooldown_s < 1 or not 1 <= timeout_s <= 120:
            raise ValueError("Invalid search breaker configuration")
        self._script = client.register_script(_SCRIPT)
        self.key = key
        self.threshold = threshold
        self.cooldown_ms = cooldown_s * 1000
        self.timeout_s = timeout_s
        # Requests applies the timeout separately to connection and read.
        self.lease_ms = (2 * timeout_s + 2) * 1000

    def _run(self, operation: str, generation: str = ""):
        return self._script(
            keys=[self.key],
            args=[operation, uuid4().hex, generation, self.threshold, self.cooldown_ms, self.lease_ms],
        )

    def acquire(self) -> Admission:
        return Admission(*self._run("acquire"))

    def record(self, admission: Admission, outcome: Literal["success", "failure", "ignore"]) -> str:
        return self._run(outcome, admission.generation)


@lru_cache(maxsize=1)
def get_search_breaker() -> SearchBreaker:
    # Lazy construction keeps unavailable Redis or malformed URLs out of API startup.
    client = Redis.from_url(
        os.getenv("REDIS_URL", "redis://127.0.0.1:56379/0"),
        decode_responses=True,
        socket_connect_timeout=0.3,
        socket_timeout=0.3,
        retry=Retry(NoBackoff(), 0),
    )
    return SearchBreaker(
        client,
        key=os.getenv("TAVILY_BREAKER_KEY", "deepdiligence:breaker:tavily"),
        threshold=int(os.getenv("TAVILY_FAILURE_THRESHOLD", "3")),
        cooldown_s=int(os.getenv("TAVILY_COOLDOWN_SECONDS", "30")),
        timeout_s=int(os.getenv("TAVILY_TIMEOUT_SECONDS", "8")),
    )
