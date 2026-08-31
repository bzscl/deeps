"""
请求上下文管理模块

负责在异步请求链路中保存当前任务的 thread_id 和 session_dir
工具、智能体和监控模块可以在深层调用中读取这些值，而不需要层层传参
"""

from contextvars import ContextVar, Token
from typing import Optional

# ContextVar 是协程级上下文变量，适合 FastAPI 这类异步 Web 服务
# 它可以避免多个并发请求共用全局变量时出现 thread_id 或 session_dir 串台
_session_dir_ctx: ContextVar[Optional[str]] = ContextVar(
    "session_dir",
    default=None,
)
_thread_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "thread_id",
    default=None,
)

# conversation/thread 标识消息推送目标，run_id 标识数据库中的某一次具体执行。
# 两者分开后，同一对话的多轮 Run 可以共享 WebSocket，同时独立保存事件。
_run_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "run_id",
    default=None,
)
_user_id_ctx: ContextVar[Optional[str]] = ContextVar(
    "user_id",
    default=None,
)


def set_session_context(path: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的会话目录

    :param path: 当前任务的工作目录
    :return: reset 时需要使用的上下文 token
    """
    return _session_dir_ctx.set(path) #返回一个 Token，这个 token 记录了设置前的状态，后面 reset 时要用。


def get_session_context() -> Optional[str]:
    """
    获取当前请求链路的会话目录

    :return: 当前任务工作目录；未设置时返回 None
    """
    #在你使用了set之后，通过ContextVar本身就能够进行管理
    return _session_dir_ctx.get()


def set_thread_context(thread_id: str) -> Token[Optional[str]]:
    """
    设置当前请求链路的线程 ID

    :param thread_id: 前端连接和 Agent 执行共用的任务 ID
    :return: reset 时需要使用的上下文 token
    """
    return _thread_id_ctx.set(thread_id)


def get_thread_context() -> Optional[str]:
    """
    获取当前请求链路的线程 ID

    :return: 当前任务 ID；未设置时返回 None
    """
    return _thread_id_ctx.get()


def set_run_context(run_id: str) -> Token[Optional[str]]:
    """设置当前 Agent 执行对应的持久化 Run ID，供 monitor 关联事件。"""
    return _run_id_ctx.set(run_id)


def get_run_context() -> Optional[str]:
    """获取当前 Agent 执行对应的持久化 Run ID。"""
    return _run_id_ctx.get()


def set_user_context(user_id: str) -> Token[Optional[str]]:
    """Set the authenticated user for permission-aware Agent tools."""

    return _user_id_ctx.set(user_id)


def get_user_context() -> Optional[str]:
    """Return the authenticated user ID for the current Agent run."""

    return _user_id_ctx.get()


def reset_session_context(
    session_token: Token[Optional[str]],
    thread_token: Optional[Token[Optional[str]]] = None,
    run_token: Optional[Token[Optional[str]]] = None,
    user_token: Optional[Token[Optional[str]]] = None,
) -> None:
    """
    恢复请求上下文，避免本次任务信息残留到后续请求
    因为Web 服务会持续运⾏，不能让上⼀个请求的上下⽂残留到下⼀个请求。
    :param session_token: set_session_context 返回的 token  这个 Token 可以理解成“撤销凭证”或者“快照”：它记住了这次设置之前，变量原来是什么状态。
    :param thread_token: set_thread_context 返回的 token
    """
    _session_dir_ctx.reset(session_token)
    if thread_token is not None:
        _thread_id_ctx.reset(thread_token)
    if run_token is not None:
        # run_id 也必须恢复，否则后续任务的事件可能被写入上一轮 Run。
        _run_id_ctx.reset(run_token)
    if user_token is not None:
        # User identity must never leak into another concurrent Agent run.
        _user_id_ctx.reset(user_token)
