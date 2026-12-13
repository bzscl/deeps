"""Exercise the Agent graph and real SDK retry handling without network calls."""

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from deepagents import create_deep_agent
from langchain_core.tools import tool
from openai import BadRequestError

from app.agent.model_trace import TraceAsyncHttpClient, TraceHttpClient, TracedChatModel
from app.api.context import reset_session_context, set_run_context, set_session_context
from app.core.database import Database
from app.tools.knowledge_tools import list_knowledge_bases


@tool
def echo_evidence(query: str) -> str:
    """Return the evidence for this test."""
    return f"evidence for {query}"


def completion(text=None, calls=None):
    return {
        "id": "completion-test",
        "object": "chat.completion",
        "created": 1,
        "model": "trace-test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text, "tool_calls": calls},
            "finish_reason": "tool_calls" if calls else "stop",
        }],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    }


def tool_call(name, args):
    return {
        "id": f"call_{name}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


class AgentTraceTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_timeout_still_completes_report_and_records_degradation(self):
        from app.agent import main_agent
        from app.agent.subagents.network_search_agent import network_search_agent
        from app.tools.search_breaker import Admission

        responses = iter([
            completion(calls=[tool_call("task", {
                "description": "Find public sources", "subagent_type": network_search_agent["name"],
            })]),
            completion(calls=[tool_call("internet_search", {"query": "robotics"})]),
            completion(text="联网检索不可用"),
            completion(text="# 机器人行业投研报告\n\n## 待核实事项\n联网检索不可用，市场规模待核实。"),
        ])

        def respond(request):
            return httpx.Response(200, json=next(responses))

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            database = Database(f"sqlite+pysqlite:///{(Path(tmp) / 'search.db').as_posix()}")
            cleanup.callback(database.dispose)
            database.initialize()
            user = database.create_user("research", "research@example.com", "hash")
            conversation = database.create_conversation(user["id"])
            run = database.create_run(user["id"], conversation["id"], "robotics")
            async with TraceAsyncHttpClient(transport=httpx.MockTransport(respond)) as client:
                model = TracedChatModel(
                    model="search-test", api_key="unit-test",
                    base_url="https://trace.test/v1", http_async_client=client,
                )
                graph = create_deep_agent(model=model, subagents=[network_search_agent])
                with (
                    patch.object(main_agent, "main_agent", graph),
                    patch.object(main_agent, "storage_root_path", Path(tmp)),
                    patch.object(main_agent, "db", database),
                    patch("app.api.monitor.db", database),
                    patch.dict(os.environ, TAVILY_API_KEY="unit-test"),
                    patch("app.tools.tavily_tool.get_search_breaker") as get_breaker,
                    patch("app.tools.tavily_tool.TavilyClient") as tavily,
                ):
                    breaker = get_breaker.return_value
                    breaker.acquire.return_value = Admission("closed", "id", 0)
                    breaker.record.return_value = "open"
                    tavily.return_value.__enter__.return_value.search.side_effect = TimeoutError()
                    await main_agent.run_deep_agent(
                        "robotics", conversation["id"], run["id"], user_id=user["id"], investment_report=True,
                    )
            turn = database.get_conversation_detail(user["id"], conversation["id"])["turns"][0]
            self.assertEqual("completed", turn["status"], turn["result"])
            report = Path(tmp) / "output" / f"conversation_{conversation['id']}" / "reports" / run["id"]
            self.assertIn("待核实", (report / "行业投研报告.md").read_text(encoding="utf-8"))
            self.assertTrue((report / "行业投研报告.pdf").read_bytes().startswith(b"%PDF"))
            result, = [e["data"] for e in turn["events"] if e["event"] == "tool_result"
                       and e["data"]["tool_name"] == "internet_search"]
            self.assertEqual("degraded", result["status"])
            self.assertEqual("timeout", result["output"]["reason"])
            self.assertEqual("open", result["output"]["circuit_state"])

    async def test_run_history_contains_retries_and_subagent_tool_results(self):
        from app.agent import main_agent

        responses = iter([
            httpx.Response(429, headers={"retry-after": "0.01"}, json={"error": {"message": "busy"}}),
            httpx.Response(200, json=completion(calls=[
                tool_call("task", {"description": "Fetch evidence", "subagent_type": "researcher"}),
            ])),
            httpx.Response(200, json=completion(calls=[
                tool_call("echo_evidence", {"query": "robotics"}),
                tool_call("list_knowledge_bases", {}),
            ])),
            httpx.Response(200, json=completion(text="Subagent answer")),
            httpx.Response(200, json=completion(text="Final answer")),
        ])
        requests = []

        def respond(request):
            requests.append(request)
            return next(responses)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            database = Database(f"sqlite+pysqlite:///{(Path(tmp) / 'trace.db').as_posix()}")
            cleanup.callback(database.dispose)
            database.initialize()
            user = database.create_user("trace", "trace@example.com", "hash")
            conversation = database.create_conversation(user["id"])
            run = database.create_run(user["id"], conversation["id"], "Explain robotics")
            async with TraceAsyncHttpClient(transport=httpx.MockTransport(respond)) as client:
                model = TracedChatModel(
                    model="trace-test", api_key="sk-secret-for-test",
                    base_url="https://trace.test/v1", http_async_client=client,
                )
                graph = create_deep_agent(model=model, subagents=[{
                    "name": "researcher", "description": "Find evidence",
                    "system_prompt": "Use evidence tools.",
                    "tools": [echo_evidence, list_knowledge_bases],
                }])
                with (
                    patch.object(main_agent, "main_agent", graph),
                    patch.object(main_agent, "storage_root_path", Path(tmp)),
                    patch.object(main_agent, "db", database),
                    patch("app.api.monitor.db", database),
                    patch("app.tools.knowledge_tools.knowledge_repository.list_knowledge_bases",
                          side_effect=RuntimeError("knowledge service unavailable")),
                ):
                    await main_agent.run_deep_agent(
                        "Explain robotics", conversation["id"], run["id"], user_id=user["id"],
                    )

            turn = database.get_conversation_detail(user["id"], conversation["id"])["turns"][0]

        self.assertEqual("completed", turn["status"], turn["result"])
        self.assertEqual(5, len(requests))
        events = turn["events"]
        def payloads(event):
            return [item["data"] for item in events if item["event"] == event]

        first_request = payloads("model_request")[0]
        retry, = payloads("model_retry")
        first_response = payloads("model_response")[0]
        self.assertEqual(first_request["call_id"], retry["call_id"])
        self.assertEqual(first_request["call_id"], first_response["call_id"])
        self.assertEqual(2, retry["attempt"])
        self.assertEqual(429, retry["previous_attempt"]["http_status"])
        self.assertIn("Explain robotics", first_request["request"]["messages"][-1]["content"])
        self.assertEqual(15, first_response["usage"]["total_tokens"])
        self.assertGreaterEqual(first_response["duration_ms"], 0)
        self.assertNotIn("sk-secret-for-test", json.dumps(events))
        self.assertEqual(4, len(payloads("model_response")))
        starts = {event["tool_name"]: event for event in payloads("tool_start")}
        result = next(event for event in payloads("tool_result") if event["tool_name"] == "echo_evidence")
        self.assertEqual(starts["echo_evidence"]["call_id"], result["call_id"])
        self.assertEqual({"query": "robotics"}, starts["echo_evidence"]["args"])
        self.assertEqual("evidence for robotics", result["output"])
        failure, = payloads("tool_error")
        self.assertEqual(starts["list_knowledge_bases"]["call_id"], failure["call_id"])
        self.assertIn("knowledge service unavailable", failure["output"])

    async def test_stream_response_records_final_usage(self):
        frames = []
        for content, finish in [("response", None), (None, "stop")]:
            frame = completion()
            frame["object"] = "chat.completion.chunk"
            frame["choices"] = [{
                "index": 0, "delta": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }]
            if not finish:
                frame.pop("usage")
            frames.append(f"data: {json.dumps(frame)}\n\n")
        body = "".join(frames) + "data: [DONE]\n\n"
        transport = httpx.MockTransport(lambda _: httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"},
        ))
        session = set_session_context("test")
        run = set_run_context("trace-test")
        try:
            async with TraceAsyncHttpClient(transport=transport) as client:
                model = TracedChatModel(
                    model="trace-test", api_key="test", base_url="https://trace.test/v1",
                    http_async_client=client, stream_usage=True,
                )
                with patch("app.agent.trace.monitor._emit") as emit:
                    chunks = [chunk async for chunk in model.astream("Question")]
            self.assertEqual("response", "".join(chunk.text for chunk in chunks))
            request, result = [call.args for call in emit.call_args_list]
            self.assertEqual("model_request", request[0])
            self.assertEqual("model_response", result[0])
            self.assertEqual(request[2]["call_id"], result[2]["call_id"])
            self.assertEqual(15, result[2]["usage"]["total_tokens"])
            self.assertEqual("response", result[2]["response"][0]["content"])
        finally:
            reset_session_context(session, run_token=run)


class ModelFailureTraceTests(unittest.TestCase):
    def test_failed_sync_call_records_error_and_elapsed_time(self):
        transport = httpx.MockTransport(lambda _: httpx.Response(
            400, json={"error": {"message": "test bad request"}},
        ))
        session = set_session_context("test")
        run = set_run_context("trace-test")
        try:
            with TraceHttpClient(transport=transport) as client:
                model = TracedChatModel(
                    model="trace-test", api_key="test", base_url="https://trace.test/v1",
                    http_client=client, http_socket_options=(),
                )
                with patch("app.agent.trace.monitor._emit") as emit:
                    with self.assertRaises(BadRequestError):
                        model.invoke("Question")
            request, failure = [call.args for call in emit.call_args_list]
            self.assertEqual("model_request", request[0])
            self.assertEqual("model_error", failure[0])
            self.assertEqual(request[2]["call_id"], failure[2]["call_id"])
            self.assertEqual(1, failure[2]["attempts"])
            self.assertEqual(400, failure[2]["last_attempt"]["http_status"])
            self.assertGreaterEqual(failure[2]["duration_ms"], 0)
        finally:
            reset_session_context(session, run_token=run)
