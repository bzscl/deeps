"""
主智能体组装与异步执行模块

负责把模型、主提示词、文件类工具和三个专家子智能体组装成 DeepAgent，
并提供 run_deep_agent 作为后续 API 层调用的统一入口。运行时还会为每个
session_id 创建独立工作目录，并把工具调用、子智能体调用和最终结果推送给前端。
"""

import asyncio
import os
import shutil
from pathlib import Path

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.llm import model
from app.agent.context_manager import prepare_agent_messages
from app.agent.prompts import main_agent_content
from app.agent.reports import save_investment_report
from app.agent.subagents.database_query_agent import database_query_agent
from app.agent.subagents.knowledge_base_agent import knowledge_base_agent
from app.agent.subagents.network_search_agent import network_search_agent
from app.agent.trace import ToolTraceHandler
from app.api.context import (
    reset_session_context,
    set_run_context,
    set_session_context,
    set_thread_context,
    set_user_context,
)
from app.api.monitor import monitor
from app.core.database import db

# 文件类工具由主智能体直接掌握，负责读取上传附件和生成最终交付文档
from app.tools.markdown_tools import generate_markdown
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content

# 主智能体是调度中心：
# 1. tools 只放最终交付相关的文件工具
# 2. subagents 放网络、数据库、RAGFlow 三类信息获取助手
# 3. checkpointer 通过 thread_id 保存同一会话中的执行上下文
main_agent = create_deep_agent(
    model=model,
    system_prompt=main_agent_content["system_prompt"],
    tools=[generate_markdown, convert_md_to_pdf, read_file_content],
    checkpointer=InMemorySaver(),
    subagents=[database_query_agent, network_search_agent, knowledge_base_agent],
)

# 当前文件位于 app/agent/main_agent.py，parents[1] 即 app 目录
project_root_path = Path(__file__).parents[1].resolve()
storage_root_path = Path(
    os.getenv("APP_STORAGE_ROOT", str(project_root_path))
).resolve()


async def run_deep_agent(
    task_query: str,
    conversation_id: str,
    run_id: str,
    history: list[dict[str, str]] | None = None,
    *,
    user_id: str | None = None,
    investment_report: bool = False,
) -> None:
    """
    异步流式执行主智能体

    API 层会为每次任务传入用户问题和 session_id。本函数负责准备会话目录、
    复制上传文件、写入 ContextVar，并在流式执行过程中把关键事件上报给前端。
    :param task_query: 前端提交的原始任务问题
    :param session_id: 当前任务 ID，同时用于 thread_id、输出目录和 WebSocket 定向推送
    """
    print(
        f"[MainAgent] 开始执行会话，conversation_id={conversation_id}, run_id={run_id}"
    )

    # 每个持久化对话独立使用工作区，重新打开历史对话时仍可访问原有文件
    session_dir = storage_root_path / "output" / f"conversation_{conversation_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 前端和工具使用绝对路径；提示词里只给模型相对路径，降低模型误用系统绝对路径的概率
    session_dir_str = str(session_dir).replace("\\", "/")
    try:
        prompt_session_path = session_dir.relative_to(project_root_path)
    except ValueError:
        prompt_session_path = Path(session_dir.name)
    relative_session_dir_str = str(prompt_session_path).replace("\\", "/")

    # 上传文件先落在 updated/session_{session_id}，执行前复制到本次 output 工作目录
    # 这样读文件工具和生成文件工具都只需要围绕同一个 session_dir 工作
    updated_dir_path = storage_root_path / "updated" / f"conversation_{conversation_id}"
    updated_info_prompt = ""
    if updated_dir_path.exists():
        files = [f.name for f in updated_dir_path.iterdir() if f.is_file()]
        if files:
            for filename in files:
                # copy2 会保留上传文件的修改时间、权限等元数据，便于后续排查文件来源
                shutil.copy2(updated_dir_path / filename, session_dir / filename)

            # 把上传文件列表注入用户消息，提醒模型先调用 read_file_content 获取附件内容
            updated_info_prompt = (
                "\n    [已上传文件] 已加载到工作目录:\n"
                + "\n".join([f"    - {f}" for f in files])
                + "\n    请优先使用工具（read_file_content）读取并参考这些文件。"
            )

    # ContextVar 让深层工具无需显式传参，也能拿到当前会话目录和 WebSocket thread_id
    session_dir_token = set_session_context(session_dir_str)
    session_id_token = set_thread_context(conversation_id)
    run_id_token = set_run_context(run_id)
    user_id_token = set_user_context(user_id) if user_id else None

    # 前端拿到工作目录后，可以展示本次任务生成的 Markdown/PDF 等产物
    monitor.report_session_dir(session_dir_str)

    # checkpointer 依赖 thread_id 区分会话记忆；同一 session_id 会复用同一条执行上下文
    # 每次 Run 使用独立的运行时 checkpoint；跨 Run 对话上下文从持久化消息恢复
    tool_trace = ToolTraceHandler()
    config = {"configurable": {"thread_id": run_id}, "callbacks": [tool_trace]}

    # 工作环境指令是运行时动态补充的，约束模型只在当前会话目录读写文件
    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}

    规则：
    1. 新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """
    if investment_report:
        path_instruction += "\n" + main_agent_content["investment_report_prompt"]

    final_result = ""
    try:
        # 这里是持久化历史进入模型的唯一入口：短对话直传，长对话使用摘要加最近消息。
        agent_messages = await prepare_agent_messages(
            task_query=task_query,
            path_instruction=path_instruction,
            conversation_id=conversation_id,
            history=history,
            summarizer=model,
            database=db,
        )
        # astream 会持续产出模型节点、工具节点和子智能体节点的状态片段
        async for chunk in main_agent.astream(
            {"messages": agent_messages},
            config=config,
        ):
            # chunk 形如 {"model": {"messages": [...]}}，这里主要关心模型最新消息
            for node_name, state in chunk.items():
                if not state or "messages" not in state:
                    continue
                messages = state["messages"]
                if messages and isinstance(messages, list):
                    last_msg = messages[-1] #最新一条消息
                    if node_name == "model":
                        if last_msg.tool_calls:
                            # DeepAgents 调用子智能体时，本质上会产生名为 task 的工具调用
                            for tool_call in last_msg.tool_calls:
                                if tool_call["name"] == "task":
                                    # 子智能体调用单独上报，前端可以展示“正在调用哪个专家助手”
                                    monitor.report_assistant(
                                        tool_call["args"]["subagent_type"],
                                        {
                                            "description": tool_call["args"][
                                                "description"
                                            ]
                                        },
                                    )
                        elif last_msg.content:
                            # 保留最后一个模型文本节点，流结束后统一持久化并推送最终结果
                            final_result = (
                                last_msg.text
                                if investment_report
                                else str(last_msg.content)
                            )

        if not final_result.strip():
            raise RuntimeError("智能体执行结束，但没有生成最终回复")
        if investment_report:
            await save_investment_report(session_dir, run_id, final_result)
        await asyncio.to_thread(db.complete_run, run_id, final_result)
        print(f"主智能体执行结果，最终结果：{final_result[:100]}")
        monitor.report_task_result(final_result)

    except asyncio.CancelledError as error:
        await asyncio.to_thread(tool_trace.close_pending, "cancelled", error)
        await asyncio.to_thread(db.finish_run, run_id, "cancelled")
        monitor.report_task_cancelled()
        raise
    except Exception as e:
        # 异步执行异常也走 monitor，保证前端能收到明确错误事件
        await asyncio.to_thread(tool_trace.close_pending, "error", e)
        await asyncio.to_thread(db.finish_run, run_id, "failed", str(e))
        monitor._emit("error", f"执行主智能发生异常信息：{str(e)}")
    finally:
        # 任务结束后恢复 ContextVar，避免后续请求复用到本次会话目录或 thread_id
        reset_session_context(
            session_dir_token,
            session_id_token,
            run_id_token,
            user_id_token,
        )


if __name__ == "__main__":
    import asyncio

    asyncio.run(
        run_deep_agent(
            "从网络查询机器人信息，并生成Markdown文件",
            "test_conversation_001",
            "test_run_001",
        )
    )
