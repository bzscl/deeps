"""FastAPI routes for the self-hosted knowledge-base workflow."""

from __future__ import annotations

import asyncio
import logging
import os
from functools import partial
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app.core.database import db
from app.core.security import hash_session_token
from app.knowledge.ingestion import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from app.knowledge.milvus_store import MilvusStore
from app.knowledge.parser import ParserMode, parse_document
from app.knowledge.repository import IngestionAlreadyActive, knowledge_repository
from app.knowledge.retriever import KnowledgeRetriever, build_retrieval_context
from app.knowledge.storage import (
    DocumentStorageError,
    EmptyUploadError,
    FileTooLargeError,
    InvalidDocumentNameError,
    UnsupportedStorageFileError,
    document_storage,
)


logger = logging.getLogger(__name__)
router = APIRouter(tags=["knowledge"])

AUTH_COOKIE_NAME = os.getenv("AUTH_COOKIE_NAME", "deepsearch_session")


def require_knowledge_user(request: Request) -> dict[str, Any]:
    """Authenticate with the same server-side session used by the main API."""

    token = request.cookies.get(AUTH_COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="请先登录")
    user = db.authenticate_session(hash_session_token(token))
    if user is None:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")
    return user


CurrentKnowledgeUser = Annotated[
    dict[str, Any], Depends(require_knowledge_user)
]


class KnowledgeBaseCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=5000)


class KnowledgeBaseUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=5000)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=20_000)
    limit: int = Field(default=8, ge=1, le=100)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    include_context: bool = True


def _knowledge_base_or_404(
    user_id: str, knowledge_base_id: str
) -> dict[str, Any]:
    knowledge_base = knowledge_repository.get_knowledge_base(
        user_id, knowledge_base_id
    )
    if knowledge_base is None:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return knowledge_base


def _document_or_404(
    user_id: str, knowledge_base_id: str, document_id: str
) -> dict[str, Any]:
    document = knowledge_repository.get_document(
        user_id, knowledge_base_id, document_id
    )
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return document


def _close_milvus(store: MilvusStore) -> None:
    close = getattr(store.client, "close", None)
    if callable(close):
        close()


async def _remove_unreferenced_upload(
    stored_path: str,
    owner_user_id: str,
    knowledge_base_id: str,
    file_hash: str,
) -> None:
    """Remove a just-uploaded file only when no document row references it.

    Source paths are content-addressed (``<sha256>.<ext>``), so a duplicate
    upload can point at the exact same file as an existing document. Deleting
    that path blindly would corrupt the existing document.
    """

    referenced = await asyncio.to_thread(
        knowledge_repository.get_document_by_hash,
        owner_user_id,
        knowledge_base_id,
        file_hash,
        include_deleted=True,
    )
    if referenced is not None and referenced.get("storage_path") == stored_path:
        return
    try:
        await asyncio.to_thread(document_storage.delete_document, stored_path)
    except Exception:
        logger.exception("Could not remove unreferenced upload: %s", stored_path)


def _run_ingestion(
    owner_user_id: str,
    knowledge_base_id: str,
    document_id: str,
    job_id: str,
    parser: ParserMode = "native",
) -> None:
    """BackgroundTask entry point; failures are persisted by the service."""

    try:
        with DocumentIngestionService(parser=partial(parse_document, parser=parser)) as service:
            service.ingest_document(
                owner_user_id,
                knowledge_base_id,
                document_id,
                job_id=job_id,
            )
    except DocumentIngestionError:
        logger.exception(
            "Knowledge ingestion failed: document_id=%s job_id=%s",
            document_id,
            job_id,
        )
    except Exception:
        # Validation/constructor errors can happen before the service creates a
        # stage error. Ensure the already-created queued job does not stay stuck.
        logger.exception(
            "Knowledge ingestion could not start: document_id=%s job_id=%s",
            document_id,
            job_id,
        )
        error_message = "后台入库任务启动失败"
        try:
            document = knowledge_repository.get_document(owner_user_id, knowledge_base_id, document_id)
            if document and document["status"] != "ready":
                knowledge_repository.update_document_status(
                    document_id, "failed", error_message=error_message
                )
            knowledge_repository.update_ingestion_job(
                job_id,
                "failed",
                0,
                "validation",
                error_message=error_message,
            )
        except Exception:
            logger.exception("Could not persist ingestion startup failure")


@router.post(
    "/api/knowledge-bases",
    status_code=status.HTTP_201_CREATED,
)
async def create_knowledge_base(
    payload: KnowledgeBaseCreateRequest,
    user: CurrentKnowledgeUser,
):
    """Create a private knowledge base bound to the configured embedding model."""

    embedding_model = os.getenv(
        "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
    )
    try:
        embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))
        knowledge_base = await asyncio.to_thread(
            knowledge_repository.create_knowledge_base,
            user["id"],
            payload.name,
            payload.description,
            embedding_model,
            embedding_dimension,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"knowledge_base": knowledge_base}


@router.get("/api/knowledge-bases")
async def list_knowledge_bases(
    user: CurrentKnowledgeUser,
    limit: int = Query(default=100, ge=1, le=200),
):
    knowledge_bases = await asyncio.to_thread(
        knowledge_repository.list_knowledge_bases, user["id"], limit
    )
    return {"knowledge_bases": knowledge_bases}


@router.get("/api/knowledge-bases/{knowledge_base_id}")
async def get_knowledge_base(
    knowledge_base_id: str,
    user: CurrentKnowledgeUser,
):
    return {
        "knowledge_base": await asyncio.to_thread(
            _knowledge_base_or_404, user["id"], knowledge_base_id
        )
    }


@router.patch("/api/knowledge-bases/{knowledge_base_id}")
async def update_knowledge_base(
    knowledge_base_id: str,
    payload: KnowledgeBaseUpdateRequest,
    user: CurrentKnowledgeUser,
):
    await asyncio.to_thread(
        _knowledge_base_or_404, user["id"], knowledge_base_id
    )
    if payload.name is None and payload.description is None:
        raise HTTPException(status_code=422, detail="至少提供一个待修改字段")
    try:
        updated = await asyncio.to_thread(
            knowledge_repository.update_knowledge_base,
            user["id"],
            knowledge_base_id,
            name=payload.name,
            description=payload.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return {
        "knowledge_base": await asyncio.to_thread(
            _knowledge_base_or_404, user["id"], knowledge_base_id
        )
    }


@router.delete(
    "/api/knowledge-bases/{knowledge_base_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_knowledge_base(
    knowledge_base_id: str,
    user: CurrentKnowledgeUser,
):
    await asyncio.to_thread(
        _knowledge_base_or_404, user["id"], knowledge_base_id
    )
    documents = await asyncio.to_thread(
        knowledge_repository.list_documents,
        user["id"],
        knowledge_base_id,
        500,
    )

    store = MilvusStore()
    try:
        await asyncio.to_thread(store.delete_knowledge_base, knowledge_base_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Milvus 向量清理失败，知识库未删除：{exc}",
        ) from exc
    finally:
        _close_milvus(store)

    deleted = await asyncio.to_thread(
        knowledge_repository.delete_knowledge_base,
        user["id"],
        knowledge_base_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="知识库不存在")

    for document in documents:
        try:
            await asyncio.to_thread(
                document_storage.delete_document, document["storage_path"]
            )
        except Exception:
            logger.exception(
                "Could not delete knowledge source file: %s",
                document["storage_path"],
            )


@router.post(
    "/api/knowledge-bases/{knowledge_base_id}/documents",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    knowledge_base_id: str,
    background_tasks: BackgroundTasks,
    user: CurrentKnowledgeUser,
    file: UploadFile = File(...),
    parser: ParserMode = "native",
):
    """Store one source file and queue its ingestion pipeline."""

    await asyncio.to_thread(
        _knowledge_base_or_404, user["id"], knowledge_base_id
    )
    try:
        stored = await asyncio.to_thread(
            document_storage.save_stream,
            file.file,
            file.filename or "",
            user["id"],
            knowledge_base_id,
            mime_type=file.content_type,
        )
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (
        EmptyUploadError,
        InvalidDocumentNameError,
        UnsupportedStorageFileError,
        ValueError,
        TypeError,
    ) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DocumentStorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()

    existing = await asyncio.to_thread(
        knowledge_repository.get_document_by_hash,
        user["id"],
        knowledge_base_id,
        stored.file_hash,
        include_deleted=True,
    )
    if existing is not None and existing["status"] != "deleted":
        # The bytes were already streamed to disk before the duplicate can be
        # be detected. Remove that temporary source to avoid orphaned files.
        await _remove_unreferenced_upload(
            stored.storage_path, user["id"], knowledge_base_id, stored.file_hash
        )
        raise HTTPException(
            status_code=409,
            detail={
                "message": "相同内容的文档已经存在",
                "document_id": existing["id"],
                "status": existing["status"],
            },
        )

    try:
        if existing is not None and existing["status"] == "deleted":
            # The schema keeps a regular unique constraint for compatibility
            # with existing SQLite/PostgreSQL databases. Reopen the tombstone
            # instead of inserting a second row with the same hash.
            document = await asyncio.to_thread(
                knowledge_repository.restore_deleted_document,
                user["id"],
                knowledge_base_id,
                existing["id"],
                **stored.repository_values(),
                metadata={"original_extension": stored.extension},
            )
            if document is None:
                await _remove_unreferenced_upload(
                    stored.storage_path, user["id"], knowledge_base_id, stored.file_hash
                )
                raise HTTPException(status_code=409, detail="相同内容的文档已经存在")
        else:
            document = await asyncio.to_thread(
                knowledge_repository.create_document,
                user["id"],
                knowledge_base_id,
                **stored.repository_values(),
                metadata={"original_extension": stored.extension},
            )
        job = await asyncio.to_thread(
            knowledge_repository.create_ingestion_job, document["id"]
        )
    except IntegrityError as exc:
        await _remove_unreferenced_upload(
            stored.storage_path, user["id"], knowledge_base_id, stored.file_hash
        )
        raise HTTPException(
            status_code=409, detail="相同内容的文档已经存在"
        ) from exc

    background_tasks.add_task(
        _run_ingestion,
        user["id"],
        knowledge_base_id,
        document["id"],
        job["id"],
        parser,
    )
    return {"document": document, "job": job}


@router.get("/api/knowledge-bases/{knowledge_base_id}/documents")
async def list_documents(
    knowledge_base_id: str,
    user: CurrentKnowledgeUser,
    limit: int = Query(default=200, ge=1, le=500),
):
    await asyncio.to_thread(
        _knowledge_base_or_404, user["id"], knowledge_base_id
    )
    documents = await asyncio.to_thread(
        knowledge_repository.list_documents,
        user["id"],
        knowledge_base_id,
        limit,
    )
    return {"documents": documents}


@router.get(
    "/api/knowledge-bases/{knowledge_base_id}/documents/{document_id}"
)
async def get_document(
    knowledge_base_id: str,
    document_id: str,
    user: CurrentKnowledgeUser,
):
    return {
        "document": await asyncio.to_thread(
            _document_or_404,
            user["id"],
            knowledge_base_id,
            document_id,
        )
    }


@router.post(
    "/api/knowledge-bases/{knowledge_base_id}/documents/{document_id}/ingest",
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_document_ingestion(
    knowledge_base_id: str,
    document_id: str,
    background_tasks: BackgroundTasks,
    user: CurrentKnowledgeUser,
    parser: ParserMode = "native",
):
    document = await asyncio.to_thread(
        _document_or_404, user["id"], knowledge_base_id, document_id
    )
    if document["status"] not in {"uploaded", "failed", "ready"}:
        raise HTTPException(
            status_code=409,
            detail=f"状态为 {document['status']} 的文档不能重新入库",
        )
    try:
        job = await asyncio.to_thread(knowledge_repository.create_ingestion_job, document_id)
    except IngestionAlreadyActive as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    background_tasks.add_task(
        _run_ingestion,
        user["id"],
        knowledge_base_id,
        document_id,
        job["id"],
        parser,
    )
    return {"document": document, "job": job}


@router.delete(
    "/api/knowledge-bases/{knowledge_base_id}/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_document(
    knowledge_base_id: str,
    document_id: str,
    user: CurrentKnowledgeUser,
):
    document = await asyncio.to_thread(
        _document_or_404, user["id"], knowledge_base_id, document_id
    )
    store = MilvusStore()
    try:
        await asyncio.to_thread(store.delete_document, document_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Milvus 向量清理失败，文档未删除：{exc}",
        ) from exc
    finally:
        _close_milvus(store)

    deleted = await asyncio.to_thread(
        knowledge_repository.delete_document,
        user["id"],
        knowledge_base_id,
        document_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="文档不存在")
    try:
        await asyncio.to_thread(
            document_storage.delete_document, document["storage_path"]
        )
    except Exception:
        logger.exception(
            "Could not delete knowledge source file: %s",
            document["storage_path"],
        )


@router.get("/api/knowledge-ingestion-jobs/{job_id}")
async def get_ingestion_job(
    job_id: str,
    user: CurrentKnowledgeUser,
):
    job = await asyncio.to_thread(
        knowledge_repository.get_ingestion_job,
        job_id,
        owner_user_id=user["id"],
    )
    if job is None:
        raise HTTPException(status_code=404, detail="入库任务不存在")
    return {"job": job}


@router.post("/api/knowledge-bases/{knowledge_base_id}/search")
async def search_knowledge_base(
    knowledge_base_id: str,
    payload: KnowledgeSearchRequest,
    user: CurrentKnowledgeUser,
):
    await asyncio.to_thread(
        _knowledge_base_or_404, user["id"], knowledge_base_id
    )
    try:
        with KnowledgeRetriever() as retriever:
            results = await asyncio.to_thread(
                retriever.retrieve,
                user["id"],
                knowledge_base_id,
                payload.query,
                limit=payload.limit,
                min_score=payload.min_score,
            )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"知识库检索服务不可用：{exc}"
        ) from exc

    response: dict[str, Any] = {
        "query": payload.query,
        "results": [result.to_dict() for result in results],
    }
    if payload.include_context:
        response["context"] = build_retrieval_context(results)
    return response


__all__ = ["router"]
