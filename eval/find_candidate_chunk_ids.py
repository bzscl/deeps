#!/usr/bin/env python3
"""Resolve evaluation answers to candidate chunk IDs through the knowledge API.

The script reads the JSONL dataset produced for retrieval evaluation, resolves
each ``knowledge_base`` name to the current user's knowledge-base ID, and uses
the reference answer (plus its required facts by default) as retrieval queries.
It writes a new JSONL file containing candidate chunk IDs and enough source
metadata for a human reviewer to confirm the final gold chunks.

This intentionally does not promote retrieval results to ``relevant_chunk_ids``:
using the system under evaluation to create its own gold labels would make the
evaluation circular.  Treat ``candidate_chunk_ids`` as an annotation shortlist.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import getpass
import json
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import requests


DEFAULT_INPUT = Path("eval/rag_retrieval_evaluation_dataset.jsonl")
DEFAULT_API_URL = "http://127.0.0.1:8000"


class EvaluationDataError(ValueError):
    """Raised when an evaluation sample is missing required data."""


class KnowledgeApiError(RuntimeError):
    """Raised when the knowledge API returns an unsuccessful response."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited or consecutively formatted JSON objects.

    Strict JSONL is preferred, but accepting a pretty-printed object appended
    during manual annotation makes the tool fail locally instead of discarding
    every otherwise valid sample in the file.
    """

    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break
        line_number = text.count("\n", 0, position) + 1
        try:
            row, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError as exc:
            raise EvaluationDataError(
                f"{path}:{line_number} 不是合法 JSON：{exc}"
            ) from exc
        if not isinstance(row, dict):
            raise EvaluationDataError(
                f"{path}:{line_number} 必须是 JSON 对象"
            )
        rows.append(row)
    if not rows:
        raise EvaluationDataError(f"评测集为空：{path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_with_chunk_candidates.jsonl")


def normalize_filename(value: str) -> str:
    """Normalize an uploaded filename without depending on the host OS."""

    return value.replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()


def build_queries(sample: dict[str, Any], mode: str) -> list[dict[str, str]]:
    question = str(sample.get("user_input", "")).strip()
    answer = str(sample.get("reference", "")).strip()
    raw_facts = sample.get("required_facts", [])
    facts = (
        [str(item).strip() for item in raw_facts if str(item).strip()]
        if isinstance(raw_facts, list)
        else []
    )

    if not question:
        raise EvaluationDataError(
            f"样本 {sample.get('sample_id', '<unknown>')} 缺少 user_input"
        )
    if mode != "question" and not answer:
        raise EvaluationDataError(
            f"样本 {sample.get('sample_id', '<unknown>')} 缺少 reference"
        )

    if mode == "question":
        candidates = [("question", question)]
    elif mode == "answer":
        candidates = [("answer", answer)]
    elif mode == "combined":
        candidates = [("question_and_answer", f"{question}\n{answer}")]
    elif mode == "answer-and-facts":
        candidates = [("answer", answer)] + [
            (f"required_fact_{index}", fact)
            for index, fact in enumerate(facts, start=1)
        ]
    else:  # pragma: no cover - argparse constrains this value.
        raise EvaluationDataError(f"未知 query mode：{mode}")

    # Preserve order while avoiding identical requests.
    seen: set[str] = set()
    queries: list[dict[str, str]] = []
    for label, text in candidates:
        normalized = " ".join(text.split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            queries.append({"label": label, "text": text})
    return queries


class KnowledgeApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float,
        session_cookie: str | None = None,
        cookie_name: str = "deepsearch_session",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        if session_cookie:
            self.session.cookies.set(cookie_name, session_cookie)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.request(
                method, url, timeout=self.timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise KnowledgeApiError(f"请求失败 {method} {url}：{exc}") from exc
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except (ValueError, AttributeError):
                detail = response.text
            raise KnowledgeApiError(
                f"API 返回 {response.status_code} {method} {url}：{detail}"
            )
        if response.status_code == 204:
            return {}
        try:
            payload = response.json()
        except ValueError as exc:
            raise KnowledgeApiError(f"API 未返回 JSON：{method} {url}") from exc
        if not isinstance(payload, dict):
            raise KnowledgeApiError(f"API 返回值不是 JSON 对象：{method} {url}")
        return payload

    def login(self, login: str, password: str) -> None:
        self._request(
            "POST",
            "/api/auth/login",
            json={"login": login, "password": password},
        )

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/api/knowledge-bases?limit=200")
        values = payload.get("knowledge_bases", [])
        if not isinstance(values, list):
            raise KnowledgeApiError("knowledge_bases 字段不是数组")
        return [item for item in values if isinstance(item, dict)]

    def search(
        self,
        knowledge_base_id: str,
        query: str,
        *,
        limit: int,
        min_score: float | None,
    ) -> list[dict[str, Any]]:
        body: dict[str, Any] = {
            "query": query,
            "limit": limit,
            "include_context": False,
        }
        if min_score is not None:
            body["min_score"] = min_score
        payload = self._request(
            "POST",
            f"/api/knowledge-bases/{knowledge_base_id}/search",
            json=body,
        )
        values = payload.get("results", [])
        if not isinstance(values, list):
            raise KnowledgeApiError("results 字段不是数组")
        return [item for item in values if isinstance(item, dict)]


class DirectKnowledgeClient:
    """Read-only client for local evaluation without creating an auth session."""

    def __init__(self, owner_user_id: str) -> None:
        # Import lazily so normal API mode remains a lightweight HTTP client.
        from dotenv import load_dotenv

        repository_root = Path(__file__).resolve().parents[1]
        repository_root_text = str(repository_root)
        if repository_root_text not in sys.path:
            sys.path.insert(0, repository_root_text)
        load_dotenv()
        from sqlalchemy import select

        from app.core.database import db
        from app.knowledge.models import (
            knowledge_bases,
            knowledge_chunks,
            knowledge_documents,
        )
        from app.knowledge.repository import knowledge_repository
        from app.knowledge.retriever import KnowledgeRetriever

        self.owner_user_id = owner_user_id
        self.database = db
        self.repository = knowledge_repository
        self.select = select
        self.knowledge_bases = knowledge_bases
        self.knowledge_chunks = knowledge_chunks
        self.knowledge_documents = knowledge_documents
        try:
            self.retriever = KnowledgeRetriever()
        except Exception as exc:
            raise KnowledgeApiError(f"无法初始化本地检索器：{exc}") from exc

    def close(self) -> None:
        self.retriever.close()

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        try:
            return self.repository.list_knowledge_bases(
                self.owner_user_id, limit=200
            )
        except Exception as exc:
            raise KnowledgeApiError(f"无法读取本地知识库列表：{exc}") from exc

    def search(
        self,
        knowledge_base_id: str,
        query: str,
        *,
        limit: int,
        min_score: float | None,
    ) -> list[dict[str, Any]]:
        try:
            return self.retriever.retrieve_dicts(
                self.owner_user_id,
                knowledge_base_id,
                query,
                limit=limit,
                min_score=min_score,
            )
        except Exception as exc:
            raise KnowledgeApiError(
                f"本地检索失败，knowledge_base_id={knowledge_base_id}：{exc}"
            ) from exc

    def list_source_chunks(
        self, knowledge_base_id: str, source_document: str
    ) -> list[dict[str, Any]]:
        """Load every ready Chunk in one owned source document for labeling."""

        chunks = self.knowledge_chunks
        documents = self.knowledge_documents
        bases = self.knowledge_bases
        query = (
            self.select(
                chunks,
                documents.c.filename,
                documents.c.mime_type,
            )
            .select_from(
                chunks.join(
                    documents, documents.c.id == chunks.c.document_id
                ).join(bases, bases.c.id == chunks.c.knowledge_base_id)
            )
            .where(
                chunks.c.knowledge_base_id == knowledge_base_id,
                documents.c.filename == source_document,
                documents.c.status == "ready",
                bases.c.owner_user_id == self.owner_user_id,
                bases.c.status == "active",
            )
            .order_by(chunks.c.chunk_index)
        )
        try:
            with self.database.engine.begin() as connection:
                rows = connection.execute(query).mappings().all()
        except Exception as exc:
            raise KnowledgeApiError(
                f"无法读取来源文档的 Chunk：{source_document}：{exc}"
            ) from exc

        values: list[dict[str, Any]] = []
        for row in rows:
            page_start = row.get("page_start")
            page_end = row.get("page_end")
            citation = str(row.get("filename", source_document))
            if page_start is not None:
                citation += f"，第 {page_start}"
                if page_end is not None and page_end != page_start:
                    citation += f"-{page_end}"
                citation += " 页"
            values.append(
                {
                    "chunk_id": str(row["id"]),
                    "knowledge_base_id": str(row["knowledge_base_id"]),
                    "document_id": str(row["document_id"]),
                    "filename": str(row["filename"]),
                    "mime_type": row.get("mime_type"),
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "content_hash": row["content_hash"],
                    "page_start": page_start,
                    "page_end": page_end,
                    "heading_path": row.get("heading_path") or [],
                    "citation": citation,
                    "score": 0.0,
                }
            )
        return values


def load_kb_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationDataError(f"无法读取知识库映射 {path}：{exc}") from exc
    if not isinstance(payload, dict):
        raise EvaluationDataError("知识库映射必须是 JSON 对象")
    return {str(key): str(value) for key, value in payload.items()}


def resolve_knowledge_base_ids(
    samples: list[dict[str, Any]],
    available: list[dict[str, Any]],
    explicit_map: dict[str, str],
) -> dict[str, str]:
    by_name: dict[str, list[str]] = {}
    available_ids = {str(item.get("id", "")) for item in available}
    for item in available:
        name = str(item.get("name", "")).strip()
        knowledge_base_id = str(item.get("id", "")).strip()
        if name and knowledge_base_id:
            by_name.setdefault(name.casefold(), []).append(knowledge_base_id)

    resolved: dict[str, str] = {}
    # A row may already carry a concrete ID. Only name-resolve rows that do not.
    requested_names = {
        str(sample.get("knowledge_base", "")).strip()
        for sample in samples
        if not str(sample.get("knowledge_base_id", "")).strip()
    }
    for name in sorted(requested_names):
        if not name:
            # This malformed row is reported per-sample later; it must not stop
            # valid rows from being processed.
            continue
        if name in explicit_map:
            knowledge_base_id = explicit_map[name]
            if knowledge_base_id not in available_ids:
                raise EvaluationDataError(
                    f"映射中的知识库 ID 不属于当前用户：{name} -> {knowledge_base_id}"
                )
            resolved[name] = knowledge_base_id
            continue
        matches = by_name.get(name.casefold(), [])
        if not matches:
            names = sorted(
                str(item.get("name", "")) for item in available if item.get("name")
            )
            raise EvaluationDataError(
                f"找不到名为“{name}”的知识库。当前可用知识库：{names}。"
                "如果名称不同，请使用 --kb-map-file。"
            )
        if len(matches) > 1:
            raise EvaluationDataError(
                f"当前用户存在多个同名知识库“{name}”：{matches}，"
                "请使用 --kb-map-file 明确指定 ID。"
            )
        resolved[name] = matches[0]
    return resolved


def compact_content(value: Any, max_chars: int) -> str:
    content = str(value or "")
    if max_chars > 0 and len(content) > max_chars:
        return content[:max_chars].rstrip() + "…"
    return content


def normalize_for_matching(value: Any) -> str:
    """Keep letters and numbers while removing PDF layout punctuation."""

    return "".join(
        character.casefold()
        for character in str(value or "")
        if character.isalnum() or character == "%"
    )


def lexical_match_score(query: str, content: Any) -> float:
    """Score answer evidence after dense retrieval without another model call.

    Character trigrams work for Chinese and tolerate PDF line wrapping. Numeric
    coverage receives an explicit boost because many evaluation answers are
    factual values where semantic similarity alone is insufficient.
    """

    normalized_query = normalize_for_matching(query)
    normalized_content = normalize_for_matching(content)
    if not normalized_query or not normalized_content:
        return 0.0
    exact_bonus = 1.0 if normalized_query in normalized_content else 0.0
    width = min(3, len(normalized_query))
    query_grams = {
        normalized_query[index : index + width]
        for index in range(len(normalized_query) - width + 1)
    }
    content_grams = {
        normalized_content[index : index + width]
        for index in range(len(normalized_content) - width + 1)
    }
    gram_recall = (
        len(query_grams & content_grams) / len(query_grams)
        if query_grams
        else 0.0
    )
    number_pattern = re.compile(r"(?<!\d)\d+(?:\s*\.\s*\d+)?\s*%?")

    def number_tokens(value: Any) -> set[str]:
        values: set[str] = set()
        for match in number_pattern.finditer(str(value or "")):
            token = re.sub(r"\s+", "", match.group(0))
            suffix = "%" if token.endswith("%") else ""
            number = token.removesuffix("%")
            try:
                canonical = format(Decimal(number).normalize(), "f")
            except InvalidOperation:
                canonical = number
            values.add(canonical + suffix)
        return values

    query_numbers = number_tokens(query)
    content_numbers = number_tokens(content)
    number_recall = (
        len(query_numbers & content_numbers) / len(query_numbers)
        if query_numbers
        else 0.0
    )
    if query_numbers:
        score = exact_bonus + 0.25 * gram_recall + 0.75 * number_recall
    else:
        score = exact_bonus + gram_recall
    return round(score, 6)


def merge_candidates(
    query_results: list[tuple[dict[str, str], list[dict[str, Any]]]],
    *,
    source_document: str,
    allow_cross_document: bool,
    candidate_count: int,
    content_max_chars: int,
) -> list[dict[str, Any]]:
    expected_filename = normalize_filename(source_document)
    merged: dict[str, dict[str, Any]] = {}
    primary_query_label = (
        query_results[0][0]["label"] if query_results else ""
    )

    for query, results in query_results:
        for rank, hit in enumerate(results, start=1):
            chunk_id = str(hit.get("chunk_id", "")).strip()
            if not chunk_id:
                continue
            filename = str(hit.get("filename", ""))
            document_match = normalize_filename(filename) == expected_filename
            if not allow_cross_document and not document_match:
                continue
            try:
                score = float(hit.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0

            existing = merged.get(chunk_id)
            match = {
                "query_label": query["label"],
                "query_text": query["text"],
                "rank": rank,
                "score": score,
                "lexical_score": lexical_match_score(
                    query["text"], hit.get("content")
                ),
            }
            if existing is None:
                existing = {
                    "chunk_id": chunk_id,
                    "document_id": hit.get("document_id"),
                    "filename": filename,
                    "document_match": document_match,
                    "chunk_index": hit.get("chunk_index"),
                    "page_start": hit.get("page_start"),
                    "page_end": hit.get("page_end"),
                    "heading_path": hit.get("heading_path", []),
                    "citation": hit.get("citation"),
                    "content_hash": hit.get("content_hash"),
                    "score": score,
                    "lexical_score": match["lexical_score"],
                    "primary_lexical_score": (
                        match["lexical_score"]
                        if query["label"] == primary_query_label
                        else 0.0
                    ),
                    "best_rank": rank,
                    "matched_queries": [match],
                    "content": compact_content(
                        hit.get("content"), content_max_chars
                    ),
                }
                merged[chunk_id] = existing
            else:
                existing["matched_queries"].append(match)
                existing["score"] = max(float(existing["score"]), score)
                existing["lexical_score"] = max(
                    float(existing["lexical_score"]),
                    float(match["lexical_score"]),
                )
                if query["label"] == primary_query_label:
                    existing["primary_lexical_score"] = max(
                        float(existing["primary_lexical_score"]),
                        float(match["lexical_score"]),
                    )
                existing["best_rank"] = min(int(existing["best_rank"]), rank)

    values = list(merged.values())
    values.sort(
        key=lambda item: (
            -float(item["primary_lexical_score"]),
            -float(item["lexical_score"]),
            -float(item["score"]),
            -len(item["matched_queries"]),
            int(item["best_rank"]),
        )
    )
    return values[:candidate_count]


def process_sample(
    client: KnowledgeApiClient | DirectKnowledgeClient,
    sample: dict[str, Any],
    knowledge_base_id: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    source_document = str(sample.get("source_document", "")).strip()
    if not source_document:
        raise EvaluationDataError(
            f"样本 {sample.get('sample_id', '<unknown>')} 缺少 source_document"
        )

    queries = build_queries(sample, args.query_mode)
    query_results: list[tuple[dict[str, str], list[dict[str, Any]]]] = []
    list_source_chunks = getattr(client, "list_source_chunks", None)
    if callable(list_source_chunks):
        source_chunks = list_source_chunks(knowledge_base_id, source_document)
        if not source_chunks:
            raise EvaluationDataError(
                f"知识库中没有名为 {source_document} 的 ready 文档或 Chunk"
            )
        query_results.extend((query, source_chunks) for query in queries)
        resolution_method = "full_source_document_scan"
    else:
        for query in queries:
            results = client.search(
                knowledge_base_id,
                query["text"],
                limit=args.search_limit,
                min_score=args.min_score,
            )
            query_results.append((query, results))
        resolution_method = "dense_retrieval"

    candidates = merge_candidates(
        query_results,
        source_document=source_document,
        allow_cross_document=args.allow_cross_document,
        candidate_count=args.candidate_count,
        content_max_chars=args.content_max_chars,
    )
    output = dict(sample)
    output.update(
        {
            "knowledge_base_id": knowledge_base_id,
            "chunk_query_mode": args.query_mode,
            "chunk_resolution_method": resolution_method,
            "best_candidate_chunk_id": (
                candidates[0]["chunk_id"] if candidates else None
            ),
            "candidate_chunk_ids": [item["chunk_id"] for item in candidates],
            "candidate_chunks": candidates,
            "chunk_selection_status": "needs_manual_review",
            "chunk_resolution_error": (
                None
                if candidates
                else "指定来源文档没有出现在召回结果中，请增大 --search-limit 或人工检查"
            ),
        }
    )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用标准答案在对应知识库中检索候选 chunk_id。"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output",
        type=Path,
        help="输出 JSONL；默认在输入文件名后添加 _with_chunk_candidates",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("DS_API_URL", DEFAULT_API_URL),
        help="DeepSearch API 地址（环境变量 DS_API_URL）",
    )
    parser.add_argument(
        "--login",
        default=os.getenv("DS_LOGIN"),
        help="用户名或邮箱（环境变量 DS_LOGIN）",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("DS_PASSWORD"),
        help="密码（建议使用环境变量 DS_PASSWORD；缺省时安全提示输入）",
    )
    parser.add_argument(
        "--session-cookie",
        default=os.getenv("DS_SESSION_COOKIE"),
        help="已有会话 Cookie 值；提供后无需用户名密码",
    )
    parser.add_argument(
        "--cookie-name",
        default=os.getenv("AUTH_COOKIE_NAME", "deepsearch_session"),
    )
    parser.add_argument(
        "--direct-user-id",
        default=os.getenv("DS_DIRECT_USER_ID"),
        help="本地只读直连模式的用户 ID；提供后不调用登录 API",
    )
    parser.add_argument(
        "--kb-map-file",
        type=Path,
        help='知识库名称到 ID 的 JSON 映射，例如 {"电商行业":"uuid"}',
    )
    parser.add_argument(
        "--query-mode",
        choices=("answer", "question", "combined", "answer-and-facts"),
        default="answer-and-facts",
        help="默认分别检索完整答案和每个 required_fact",
    )
    parser.add_argument("--search-limit", type=int, default=30)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--min-score", type=float)
    parser.add_argument(
        "--allow-cross-document",
        action="store_true",
        help="允许返回同一知识库内其他文档的 Chunk（默认严格匹配 source_document）",
    )
    parser.add_argument(
        "--content-max-chars",
        type=int,
        default=1000,
        help="输出中每个 Chunk 正文的最大字符数；0 表示不截断",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="任一条样本失败时立即退出；默认记录错误并继续",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.search_limit <= 100:
        parser.error("--search-limit 必须在 1 到 100 之间")
    if args.candidate_count < 1:
        parser.error("--candidate-count 必须大于 0")
    if args.content_max_chars < 0:
        parser.error("--content-max-chars 不能小于 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = args.output or default_output_path(args.input)
    try:
        samples = read_jsonl(args.input)
        unnamed_count = sum(
            not str(sample.get("sample_id", "")).strip()
            for sample in samples
        )
        if unnamed_count:
            print(
                f"跳过 {unnamed_count} 条缺少 sample_id 的非正式记录。",
                file=sys.stderr,
            )
            samples = [
                sample
                for sample in samples
                if str(sample.get("sample_id", "")).strip()
            ]
        if not samples:
            raise EvaluationDataError("没有包含 sample_id 的正式评测样本")
        kb_map = load_kb_map(args.kb_map_file)
        if args.direct_user_id:
            client: KnowledgeApiClient | DirectKnowledgeClient = (
                DirectKnowledgeClient(args.direct_user_id)
            )
        else:
            client = KnowledgeApiClient(
                args.api_url,
                timeout=60.0,
                session_cookie=args.session_cookie,
                cookie_name=args.cookie_name,
            )
            if not args.session_cookie:
                if not args.login:
                    args.login = input("登录用户名或邮箱：").strip()
                if not args.password:
                    args.password = getpass.getpass("登录密码：")
                if not args.login or not args.password:
                    raise EvaluationDataError("未提供登录凭据或会话 Cookie")
                client.login(args.login, args.password)

        available = client.list_knowledge_bases()
        resolved_ids = resolve_knowledge_base_ids(samples, available, kb_map)
        output_rows: list[dict[str, Any]] = []
        found_count = 0
        error_count = 0

        for index, sample in enumerate(samples, start=1):
            sample_id = str(sample.get("sample_id", f"row_{index}"))
            knowledge_base_name = str(sample.get("knowledge_base", "")).strip()
            try:
                knowledge_base_id = str(
                    sample.get("knowledge_base_id", "")
                ).strip() or resolved_ids.get(knowledge_base_name, "")
                if not knowledge_base_id:
                    raise EvaluationDataError(
                        f"样本 {sample_id} 缺少 knowledge_base 或 knowledge_base_id"
                    )
                result = process_sample(
                    client,
                    sample,
                    knowledge_base_id,
                    args,
                )
                if result["candidate_chunk_ids"]:
                    found_count += 1
                else:
                    error_count += 1
                output_rows.append(result)
                print(
                    f"[{index}/{len(samples)}] {sample_id}: "
                    f"{len(result['candidate_chunk_ids'])} 个候选 Chunk",
                    flush=True,
                )
            except (EvaluationDataError, KnowledgeApiError) as exc:
                if args.fail_fast:
                    raise
                failed = dict(sample)
                failed.update(
                    {
                        "knowledge_base_id": resolved_ids.get(
                            knowledge_base_name
                        ) or sample.get("knowledge_base_id"),
                        "candidate_chunk_ids": [],
                        "candidate_chunks": [],
                        "chunk_selection_status": "retrieval_failed",
                        "chunk_resolution_error": str(exc),
                    }
                )
                output_rows.append(failed)
                error_count += 1
                print(
                    f"[{index}/{len(samples)}] {sample_id}: 失败：{exc}",
                    file=sys.stderr,
                    flush=True,
                )

        write_jsonl(output_path, output_rows)
        print(
            f"完成：{found_count}/{len(samples)} 条找到候选 Chunk，"
            f"{error_count} 条需要检查。输出：{output_path}"
        )
        close = getattr(client, "close", None)
        if callable(close):
            close()
        return 0 if error_count == 0 else 2
    except (OSError, EvaluationDataError, KnowledgeApiError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
