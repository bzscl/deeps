"""Bound Tavily failures at the tool boundary so the agent can finish its run."""

import logging
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient
from tavily.errors import BadRequestError, TimeoutError as TavilyTimeout, UsageLimitExceededError

from app.tools.search_breaker import get_search_breaker

load_dotenv()
logger = logging.getLogger(__name__)


def _degraded(reason: str, state: str = "unknown", retry_after_ms: int = 0) -> dict:
    logger.warning("internet_search degraded: reason=%s state=%s", reason, state)
    return {
        "status": "degraded",
        "reason": reason,
        "circuit_state": state,
        "retry_after_ms": retry_after_ms,
        "results": [],
        "message": "联网检索不可用。请停止本轮联网调用，使用已有证据继续，标明未能在线核实的内容。",
    }


@tool
def internet_search(
    query: str,
    topic: Literal["news", "finance", "general"] = "general",
    max_results: int = 5,
    include_raw_content: bool = False,
) -> dict:
    """检索公开网页、新闻或金融信息。status 为 degraded 时停止本轮联网检索，并向主智能体说明限制。"""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key or api_key == "your_tavily_api_key":
        return _degraded("not_configured")
    if not query.strip() or not 1 <= max_results <= 20:
        return _degraded("invalid_request")

    try:
        breaker = get_search_breaker()
        admission = breaker.acquire()
    except Exception as exc:
        # Do not bypass the shared gate during Redis outages or leak a URL containing credentials.
        logger.warning("Search admission unavailable: %s", type(exc).__name__)
        return _degraded("breaker_unavailable")

    if not admission.generation:
        reason = "circuit_open" if admission.state == "open" else "probe_in_progress"
        return _degraded(reason, admission.state, admission.retry_after_ms)

    reason = None
    try:
        with TavilyClient(api_key=api_key) as client:
            response = client.search(
                query=query,
                topic=topic,
                max_results=max_results,
                include_raw_content=include_raw_content,
                timeout=breaker.timeout_s,
            )
        if not isinstance(response, dict) or response.get("error") or not isinstance(response.get("results"), list):
            reason = "invalid_response"
    except BadRequestError:
        reason = "invalid_request"
    except (TavilyTimeout, TimeoutError):
        reason = "timeout"
    except UsageLimitExceededError:
        reason = "rate_limited"
    except Exception as exc:
        logger.warning("Search provider failed: %s", type(exc).__name__)
        reason = "provider_error"

    outcome = "failure" if reason else "success"
    if reason == "invalid_request":
        outcome = "ignore"
    try:
        state = breaker.record(admission, outcome)
    except Exception as exc:
        # A Redis write error must never discard evidence already retrieved.
        logger.warning("Search outcome not recorded: %s", type(exc).__name__)
        state = "unknown"
    if reason:
        return _degraded(reason, state)
    return response
