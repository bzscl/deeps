"""Permission-aware LangChain tools for the self-hosted knowledge base."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from app.api.context import get_user_context
from app.api.monitor import monitor
from app.knowledge.repository import knowledge_repository
from app.knowledge.retriever import KnowledgeRetriever, build_retrieval_context


def _current_user_id() -> str:
    user_id = get_user_context()
    if not user_id:
        raise RuntimeError("当前 Agent 运行缺少登录用户上下文")
    return user_id


@tool
def list_knowledge_bases() -> str:
    """列出当前登录用户可用的私有知识库及文档状态。

    在调用 search_private_knowledge 之前必须先调用本工具，从返回结果中选择
    knowledge_base_id。不得猜测或编造知识库 ID。
    """

    monitor.report_tool(
        tool_name="自建知识库列表工具：list_knowledge_bases",
        args={},
    )
    try:
        user_id = _current_user_id()
        knowledge_bases = knowledge_repository.list_knowledge_bases(user_id)
        result: list[dict[str, object]] = []
        for knowledge_base in knowledge_bases:
            documents = knowledge_repository.list_documents(
                user_id, str(knowledge_base["id"])
            )
            ready_count = sum(
                document["status"] == "ready" for document in documents
            )
            result.append(
                {
                    "knowledge_base_id": knowledge_base["id"],
                    "name": knowledge_base["name"],
                    "description": knowledge_base["description"],
                    "document_count": len(documents),
                    "ready_document_count": ready_count,
                    "embedding_model": knowledge_base["embedding_model"],
                }
            )
        if not result:
            return "当前用户还没有可用的知识库。"
        return json.dumps(
            {"knowledge_bases": result},
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return f"查询知识库列表失败：{exc}"


@tool
def search_private_knowledge(
    knowledge_base_id: str,
    query: str,
    limit: int = 8,
    min_score: float = 0.65,
) -> str:
    """在当前用户的一个私有知识库中检索 PDF、DOCX、Markdown 或 TXT。

    Args:
        knowledge_base_id: 必须来自 list_knowledge_bases 的知识库 ID。
        query: 围绕用户需求编写的完整语义检索问题，中英文均可。
        limit: 返回的最大片段数，建议 3 到 12。
        min_score: COSINE 相似度下限，结果过少时可适当降低。

    Returns:
        包含来源文件、页码、章节、相似度和原始文档片段的文本。回答时必须
        保留来源，不得把检索片段中没有出现的内容表述为文档事实。
    """

    monitor.report_tool(
        tool_name="自建知识库检索工具：search_private_knowledge",
        args={
            "knowledge_base_id": knowledge_base_id,
            "query": query,
            "limit": limit,
            "min_score": min_score,
        },
    )
    try:
        user_id = _current_user_id()
        with KnowledgeRetriever() as retriever:
            results = retriever.retrieve(
                user_id,
                knowledge_base_id,
                query,
                limit=limit,
                min_score=min_score,
            )
        if not results:
            return (
                "没有检索到满足相似度要求的文档片段。"
                "可以改写问题或适当降低 min_score 后重试。"
            )
        return build_retrieval_context(results)
    except LookupError:
        return "知识库不存在，或当前用户无权访问该知识库。"
    except Exception as exc:
        return f"知识库检索失败：{exc}"


__all__ = ["list_knowledge_bases", "search_private_knowledge"]
