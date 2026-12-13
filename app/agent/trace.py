"""Persist bounded call details through the existing Agent event stream."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import islice
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.types import Command

from app.api.monitor import monitor


_PRIVATE_FIELDS = {
    "api_key", "apikey", "authorization", "access_token", "refresh_token",
    "password", "secret", "client_secret", "token", "cookie", "headers", "reasoning_content",
    "runtime", "artifact", "base64", "file_data",
}
_CREDENTIAL = re.compile(r"(?i)\b(?:bearer\s+[\w.\-]+|sk-[\w\-]{8,})")
_BAD_CHARACTER = re.compile(r"[\x00\ud800-\udfff]")


def trace_snapshot(value: Any) -> Any:
    """Bound each snapshot and omit credentials, binary data and internal state."""
    remaining = 24_000

    def copy(item: Any, depth: int) -> Any:
        nonlocal remaining
        remaining -= 8
        if remaining <= 0 or depth >= 10:
            return "[已截断]"
        if isinstance(item, str):
            if item.startswith("data:"):
                return "[已省略内嵌文件]"
            limit = min(4_000, remaining)
            preview = _BAD_CHARACTER.sub("\ufffd", item[:limit])
            preview = _CREDENTIAL.sub("[已隐藏]", preview)
            remaining -= len(preview)
            return preview + ("…[已截断]" if len(item) > limit else "")
        if item is None or isinstance(item, (bool, int)):
            return item
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if isinstance(item, BaseMessage):
            return copy({"role": item.type, "content": item.content}, depth + 1)
        if isinstance(item, Mapping):
            if item.get("type") in ("reasoning", "thinking", "redacted_thinking"):
                return {"type": "[已省略推理内容]"}
            result = {}
            for key, field_value in islice(item.items(), 64):
                if remaining <= 0:
                    break
                key = str(key)
                if key.lower().replace("-", "_") in _PRIVATE_FIELDS:
                    continue
                # The Chat Completions protocol embeds function arguments as JSON text.
                if (
                    key == "arguments"
                    and isinstance(field_value, str)
                    and len(field_value) <= remaining
                ):
                    try:
                        field_value = json.loads(field_value)
                    except (ValueError, RecursionError):
                        pass
                safe_key = copy(key, depth + 1)
                result[safe_key] = copy(field_value, depth + 1)
            if remaining <= 0 or len(item) > 64:
                result["_truncated"] = True
            return result
        if isinstance(item, (list, tuple)):
            result = []
            for entry in islice(item, 64):
                if remaining <= 0:
                    break
                result.append(copy(entry, depth + 1))
            if remaining <= 0 or len(item) > 64:
                result.append("[已截断]")
            return result
        return f"[{type(item).__name__}]"

    return copy(value, 0)


def trace_error(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": trace_snapshot(str(error))}


@dataclass
class CallTrace:
    call_id: str
    name: str
    parent_call_id: str | None = None
    started: float = field(default_factory=perf_counter)

    def emit(self, kind: str, event: str, message: str, **data: Any) -> None:
        monitor._emit(
            event,
            message,
            {
                "call_id": self.call_id,
                "parent_call_id": self.parent_call_id,
                kind: self.name,
                **data,
            },
        )

    def elapsed_ms(self) -> int:
        return round((perf_counter() - self.started) * 1000)


class ToolTraceHandler(BaseCallbackHandler):
    """Inherit through the graph so dispatched subagents are traced too."""

    def __init__(self) -> None:
        self.active: dict[UUID, CallTrace] = {}

    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None,
        inputs=None, tool_call_id=None, **kwargs,
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        call = CallTrace(str(run_id), name, str(parent_run_id) if parent_run_id else None)
        self.active[run_id] = call
        call.emit(
            "tool_name", "tool_start", f"开始执行工具 {name}",
            tool_call_id=tool_call_id, args=trace_snapshot(inputs if inputs is not None else input_str),
        )

    def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        call = self.active.pop(run_id, None)
        if call is None:
            return
        status = "success"
        if isinstance(output, ToolMessage):
            status = output.status
            output = output.content
        elif isinstance(output, Command):
            output = output.update
        event = "tool_error" if status == "error" else "tool_result"
        label = "工具执行失败" if status == "error" else "工具执行完成"
        if call.name == "internet_search" and status == "success":
            # LangChain serializes tool dictionaries when dispatching via a ToolMessage.
            if isinstance(output, str) and len(output) < 2048:
                try:
                    output = json.loads(output)
                except ValueError:
                    pass
            if isinstance(output, dict) and output.get("status") == "degraded":
                status = "degraded"
                label = "联网检索已降级"
        call.emit(
            "tool_name", event, f"{label} {call.name}",
            status=status, duration_ms=call.elapsed_ms(), output=trace_snapshot(output),
        )

    def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        call = self.active.pop(run_id, None)
        if call is not None:
            self._fail(call, "error", error)

    def close_pending(self, status: str, error: BaseException) -> None:
        for run_id in tuple(self.active):
            call = self.active.pop(run_id, None)
            if call is not None:
                self._fail(call, status, error)

    @staticmethod
    def _fail(call: CallTrace, status: str, error: BaseException) -> None:
        label = "工具调用已中止" if status == "cancelled" else "工具执行失败"
        call.emit(
            "tool_name", "tool_error", f"{label} {call.name}",
            status=status, duration_ms=call.elapsed_ms(), error=trace_error(error),
        )
