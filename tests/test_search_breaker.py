"""Tool tests run offline. Set TEST_REDIS_URL to exercise the actual Lua script."""

import json
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from redis import Redis
from redis.exceptions import ConnectionError as RedisUnavailable
from tavily.errors import BadRequestError, TimeoutError as TavilyTimeout, UsageLimitExceededError

from app.tools.search_breaker import Admission, SearchBreaker
from app.tools.tavily_tool import internet_search


class SearchToolTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, TAVILY_API_KEY="unit-test"))
        self.get_breaker = self.enterContext(patch("app.tools.tavily_tool.get_search_breaker"))
        self.breaker = self.get_breaker.return_value
        self.breaker.timeout_s = 8
        self.admission = Admission("closed", "id", 0)
        self.breaker.acquire.return_value = self.admission
        self.breaker.record.return_value = "closed"
        self.client = self.enterContext(patch("app.tools.tavily_tool.TavilyClient"))
        self.search = self.client.return_value.__enter__.return_value.search

    def test_success_and_empty_results_keep_provider_shape(self):
        for results in ([], [{"url": "https://example.com"}]):
            self.search.return_value = {"results": results, "query": "test"}
            self.assertEqual(self.search.return_value, internet_search.invoke({"query": "test"}))
            self.assertEqual(8, self.search.call_args.kwargs["timeout"])
            self.breaker.record.assert_called_with(self.admission, "success")

    def test_provider_failures_never_expose_exception_text(self):
        for exc, reason in (
            (TavilyTimeout(8), "timeout"),
            (UsageLimitExceededError("private text"), "rate_limited"),
            (RuntimeError("private text"), "provider_error"),
            (BadRequestError("private text"), "invalid_request"),
        ):
            with self.subTest(reason=reason):
                self.search.side_effect = exc
                result = internet_search.invoke({"query": "test"})
                self.assertEqual("degraded", result["status"])
                self.assertEqual([], result["results"])
                self.assertEqual(reason, result["reason"])
                self.assertNotIn("private text", json.dumps(result))
                self.breaker.record.assert_called_with(
                    self.admission, "ignore" if reason == "invalid_request" else "failure"
                )

    def test_missing_key_and_bad_input_do_not_affect_shared_state(self):
        with patch.dict(os.environ, TAVILY_API_KEY=""):
            self.assertEqual("not_configured", internet_search.invoke({"query": "test"})["reason"])
        self.assertEqual("invalid_request", internet_search.invoke({"query": "   "})["reason"])
        self.get_breaker.assert_not_called()
        self.client.assert_not_called()

    def test_redis_outage_and_denied_permits_skip_http(self):
        self.breaker.acquire.side_effect = [
            RedisUnavailable(), Admission("open", "", 100), Admission("half_open", "", 100)
        ]
        for reason in ("breaker_unavailable", "circuit_open", "probe_in_progress"):
            self.assertEqual(reason, internet_search.invoke({"query": "test"})["reason"])
        self.client.assert_not_called()
        self.breaker.record.assert_not_called()

    def test_write_failure_preserves_result_or_degradation(self):
        self.breaker.record.side_effect = RedisUnavailable()
        self.search.return_value = {"results": [{"title": "evidence"}]}
        self.assertEqual(self.search.return_value, internet_search.invoke({"query": "test"}))
        self.search.return_value = {"results": None}
        self.assertEqual("invalid_response", internet_search.invoke({"query": "test"})["reason"])


@unittest.skipUnless(os.getenv("TEST_REDIS_URL"), "Requires an isolated Redis test endpoint")
class SharedLuaTests(unittest.TestCase):
    def setUp(self):
        self.key = "test:deepdiligence:" + uuid4().hex
        self.clients = [
            Redis.from_url(os.environ["TEST_REDIS_URL"], decode_responses=True) for _ in range(2)
        ]
        for client in self.clients:
            self.addCleanup(client.close)
        self.addCleanup(self.clients[0].delete, self.key)
        self.a, self.b = [
            SearchBreaker(client, self.key, threshold=3, cooldown_s=1, timeout_s=1)
            for client in self.clients
        ]

    def trip(self):
        for breaker in (self.a, self.b, self.a):
            state = breaker.record(breaker.acquire(), "failure")
        self.assertEqual("open", state)
        self.assertFalse(self.b.acquire().generation)

    def expire(self):
        # Advance only this test's deadline, without changing the server clock.
        self.clients[0].hset(self.key, "until_ms", 0)

    def test_real_cooldown_concurrent_claim_and_stale_results(self):
        old = self.b.acquire()
        self.trip()
        self.assertEqual("open", self.b.record(old, "success"))
        time.sleep(1.05)
        with ThreadPoolExecutor(max_workers=12) as pool:
            permits = list(pool.map(lambda b: b.acquire(), [self.a, self.b] * 12))
        probe, = [p for p in permits if p.generation]
        self.assertTrue(all(p.state == "half_open" for p in permits))
        self.assertEqual("closed", self.b.record(probe, "success"))
        self.assertEqual("closed", self.a.record(old, "failure"))
        self.assertEqual("0", self.clients[0].hget(self.key, "failures"))
        self.assertTrue(self.a.acquire().generation)

    def test_lost_probe_late_completion_and_reopen(self):
        self.trip()
        self.expire()
        lost = self.a.acquire()
        self.expire()
        replacement = self.b.acquire()
        self.assertNotEqual(lost.generation, replacement.generation)
        self.assertEqual("half_open", self.a.record(lost, "success"))
        self.assertEqual("open", self.b.record(replacement, "failure"))
        self.assertGreater(self.a.acquire().retry_after_ms, 0)

    def test_consecutive_failures_and_bad_request(self):
        self.a.record(self.a.acquire(), "failure")
        self.b.record(self.b.acquire(), "success")
        self.a.record(self.a.acquire(), "ignore")
        self.assertEqual("0", self.clients[1].hget(self.key, "failures"))
        self.trip()
        self.expire()
        self.a.record(self.a.acquire(), "ignore")
        self.assertTrue(self.b.acquire().generation)

    def test_tool_across_workers_skips_http_until_recovery(self):
        with (
            patch.dict(os.environ, TAVILY_API_KEY="unit-test"),
            patch("app.tools.tavily_tool.get_search_breaker", side_effect=[self.a, self.b] * 3),
            patch("app.tools.tavily_tool.TavilyClient") as client,
        ):
            search = client.return_value.__enter__.return_value.search
            search.side_effect = [TavilyTimeout(1)] * 3 + [{"results": []}]
            for _ in range(3):
                self.assertEqual("timeout", internet_search.invoke({"query": "t"})["reason"])
            self.assertEqual("circuit_open", internet_search.invoke({"query": "t"})["reason"])
            self.assertEqual(3, search.call_count)
            self.expire()
            self.assertEqual({"results": []}, internet_search.invoke({"query": "t"}))
            self.assertEqual("closed", self.b.acquire().state)
            self.assertEqual(4, search.call_count)
