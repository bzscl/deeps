"""Trace OpenAI-compatible model calls and the SDK's actual HTTP attempts."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing, closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import generate_from_stream
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

from app.agent.trace import CallTrace, trace_error, trace_snapshot
from app.api.context import get_run_context


@dataclass
class ModelCall(CallTrace):
    attempts: int = 0
    last_attempt: dict[str, Any] | None = None

    def request(self, request: httpx.Request) -> None:
        self.attempts += 1
        if self.attempts == 1:
            try:
                payload = json.loads(request.content)
            except (ValueError, httpx.RequestNotRead):
                payload = None
            self.emit(
                "model", "model_request", f"发送模型请求 {self.name}",
                attempt=1, request=trace_snapshot(payload),
            )
            return
        self.emit(
            "model", "model_retry", f"模型请求重试 {self.name}",
            attempt=self.attempts, previous_attempt=self.last_attempt,
        )

    def response(self, result: ChatResult) -> None:
        responses = []
        usage = None
        for generation in result.generations:
            message = generation.message
            usage = usage or getattr(message, "usage_metadata", None)
            responses.append({
                "content": message.content,
                "tool_calls": getattr(message, "tool_calls", []),
                "finish_reason": (generation.generation_info or {}).get("finish_reason"),
            })
        self.emit(
            "model", "model_response", f"模型响应完成 {self.name}",
            duration_ms=self.elapsed_ms(), attempts=self.attempts,
            last_attempt=self.last_attempt, usage=trace_snapshot(usage),
            response=trace_snapshot(responses),
        )

    def fail(self, error: BaseException) -> None:
        cancelled = isinstance(error, (asyncio.CancelledError, GeneratorExit))
        label = "模型调用已中止" if cancelled else "模型调用失败"
        self.emit(
            "model", "model_error", f"{label} {self.name}",
            status="cancelled" if cancelled else "error",
            duration_ms=self.elapsed_ms(), attempts=self.attempts,
            last_attempt=self.last_attempt, error=trace_error(error),
        )


_model_call: ContextVar[ModelCall | None] = ContextVar("model_trace_call", default=None)


@contextmanager
def _active_call(call: ModelCall):
    token = _model_call.set(call)
    try:
        yield
    finally:
        _model_call.reset(token)


@contextmanager
def _attempt(call: ModelCall):
    started = perf_counter()
    outcome = {}
    try:
        yield outcome
    except (Exception, asyncio.CancelledError) as error:
        outcome["error"] = trace_error(error)
        raise
    finally:
        call.last_attempt = {"duration_ms": round((perf_counter() - started) * 1000), **outcome}


class TraceHttpClient(DefaultHttpxClient):
    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        call = _model_call.get()
        if call is None:
            return super().send(request, **kwargs)
        call.request(request)
        with _attempt(call) as outcome:
            response = super().send(request, **kwargs)
            outcome["http_status"] = response.status_code
        return response


class TraceAsyncHttpClient(DefaultAsyncHttpxClient):
    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        call = _model_call.get()
        if call is None:
            return await super().send(request, **kwargs)
        await asyncio.to_thread(call.request, request)
        with _attempt(call) as outcome:
            response = await super().send(request, **kwargs)
            outcome["http_status"] = response.status_code
        return response


class TracedChatModel(ChatOpenAI):
    """Observe model I/O while leaving retry decisions to the OpenAI SDK."""

    def _call(self, run_manager=None) -> ModelCall:
        if run_manager is not None:
            parent = run_manager.parent_run_id
            return ModelCall(str(run_manager.run_id), self.model_name, str(parent) if parent else None)
        return ModelCall(str(uuid4()), self.model_name)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if get_run_context() is None:
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        call = self._call(run_manager)
        try:
            with _active_call(call):
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except Exception as error:
            call.fail(error)
            raise
        call.response(result)
        return result

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if get_run_context() is None:
            return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        call = self._call(run_manager)
        try:
            with _active_call(call):
                result = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except (Exception, asyncio.CancelledError) as error:
            await asyncio.to_thread(call.fail, error)
            raise
        await asyncio.to_thread(call.response, result)
        return result

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        stream = super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        if get_run_context() is None:
            yield from stream
            return
        call = self._call(run_manager)
        chunks = []
        try:
            with closing(stream):
                while True:
                    with _active_call(call):
                        chunk = next(stream, None)
                    if chunk is None:
                        break
                    chunks.append(chunk)
                    yield chunk
        except (Exception, GeneratorExit) as error:
            call.fail(error)
            raise
        if chunks:
            call.response(generate_from_stream(iter(chunks)))
        else:
            call.fail(ValueError("模型流未返回任何响应"))

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        stream = super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs)
        call = self._call(run_manager) if get_run_context() else None
        if call is None:
            async with aclosing(stream):
                async for chunk in stream:
                    yield chunk
            return
        chunks = []
        try:
            async with aclosing(stream):
                while True:
                    with _active_call(call):
                        chunk = await anext(stream, None)
                    if chunk is None:
                        break
                    chunks.append(chunk)
                    yield chunk
        except (Exception, GeneratorExit, asyncio.CancelledError) as error:
            await asyncio.to_thread(call.fail, error)
            raise
        if chunks:
            result = await asyncio.to_thread(generate_from_stream, iter(chunks))
            await asyncio.to_thread(call.response, result)
        else:
            await asyncio.to_thread(call.fail, ValueError("模型流未返回任何响应"))
