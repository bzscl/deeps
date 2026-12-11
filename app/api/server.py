"""FastAPI 服务入口：提供鉴权、持久化对话、文件和 WebSocket 接口。"""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app.agent.main_agent import run_deep_agent
from app.agent.reports import REPORTS_DIRECTORY
from app.api.knowledge import router as knowledge_router
from app.api.monitor import manager
from app.core.database import db, public_user
from app.core.security import (
    create_session_token,
    hash_password,
    hash_session_token,
    verify_password,
)
from app.knowledge.repository import knowledge_repository


# 认证与上传限制集中从环境变量读取，便于本地和生产环境使用不同策略。
AUTH_COOKIE_NAME = os.getenv("AUTH_COOKIE_NAME", "deepsearch_session")
SESSION_DAYS = max(1, int(os.getenv("AUTH_SESSION_DAYS", "7")))
COOKIE_SECURE = os.getenv("AUTH_COOKIE_SECURE", "false").lower() in {"1", "true", "yes"}
MAX_UPLOAD_BYTES = max(1, int(os.getenv("MAX_UPLOAD_MB", "25"))) * 1024 * 1024
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

# 上传文件和 Agent 产物按 conversation_id 分目录保存，避免不同对话互相覆盖。
project_root = Path(__file__).resolve().parents[1]
storage_root = Path(os.getenv("APP_STORAGE_ROOT", str(project_root))).resolve()
output_dir = storage_root / "output"
updated_dir = storage_root / "updated"
output_dir.mkdir(parents=True, exist_ok=True)
updated_dir.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """应用启动时建表、恢复中断任务，并把 WebSocket 管理器绑定到当前事件循环。"""
    await asyncio.to_thread(db.initialize)
    recovered = await asyncio.to_thread(db.recover_interrupted_runs)
    recovered_ingestions = await asyncio.to_thread(knowledge_repository.recover_interrupted_ingestions)
    loop = asyncio.get_running_loop()
    manager.set_loop(loop)
    print(f"[Server] database ready; interrupted runs recovered: {recovered}")
    if recovered_ingestions:
        print(f"[Server] interrupted knowledge ingestions recovered: {recovered_ingestions}")
    try:
        yield
    finally:
        # 关闭 PostgreSQL 连接池，保证热重载和测试退出时不遗留连接。
        await asyncio.to_thread(db.dispose)


app = FastAPI(title="DeepSearch Agents API", version="0.2.0", lifespan=lifespan)
app.include_router(knowledge_router)
# Cookie 鉴权要求前端请求携带凭证，因此 CORS 必须显式列出可信前端来源。
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Requested-With"],
)


@app.middleware("http")
async def reject_untrusted_origins(request: Request, call_next):
    """使用 Cookie 鉴权时，拒绝来自非白名单 Origin 的状态修改请求。"""
    if request.method in {"POST", "PATCH", "PUT", "DELETE"}:
        origin = request.headers.get("origin")
        if origin and origin not in ALLOWED_ORIGINS:
            return Response(status_code=403, content="不受信任的请求来源")
    return await call_next(request)


class RegisterRequest(BaseModel):
    """注册请求的长度约束；更细的格式校验在 _validate_registration 中完成。"""
    username: str = Field(min_length=3, max_length=32)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=256)


class LoginRequest(BaseModel):
    """login 字段同时接受用户名或邮箱。"""
    login: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=256)


class ConversationCreateRequest(BaseModel):
    """创建对话时允许省略标题，首次提问后会自动生成标题。"""
    title: str = Field(default="新对话", max_length=120)


class ConversationUpdateRequest(BaseModel):
    """当前只允许修改对话标题。"""
    title: str = Field(min_length=1, max_length=120)


class RunRequest(BaseModel):
    """一次 Agent 运行的用户问题，保留较高上限以支持长文档任务。"""
    query: str = Field(min_length=1, max_length=100_000)
    mode: Literal["research", "investment_report"] = "research"


def _set_auth_cookie(response: Response, token: str) -> None:
    """把原始 Session Token 写入 HttpOnly Cookie，阻止前端脚本读取。"""
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        max_age=SESSION_DAYS * 24 * 60 * 60,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        path="/",
    )


def _session_request_metadata(request: Request) -> tuple[str | None, str | None]:
    """提取登录会话审计信息，不把它作为鉴权依据。"""
    ip_address = request.client.host if request.client else None
    return ip_address, request.headers.get("user-agent")


def require_user(request: Request) -> dict[str, Any]:
    """FastAPI 依赖：校验 Cookie，并返回当前有效用户。"""
    token = request.cookies.get(AUTH_COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="请先登录")
    user = db.authenticate_session(hash_session_token(token))
    if user is None:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")
    return user


# 路由参数声明为 CurrentUser 后，会在进入业务逻辑前统一完成鉴权。
CurrentUser = Annotated[dict[str, Any], Depends(require_user)]


def _validate_registration(payload: RegisterRequest) -> tuple[str, str]:
    """规范化用户名和邮箱，并限制用户名字符集与邮箱基本格式。"""
    username = payload.username.strip()
    email = payload.email.strip().lower()
    if not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]{3,32}", username):
        raise HTTPException(status_code=422, detail="用户名只能包含中英文、数字、下划线或连字符")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(status_code=422, detail="邮箱格式不正确")
    return username, email


async def _create_login_session(
    user: dict[str, Any], request: Request, response: Response
) -> None:
    """生成登录 Token；数据库只存哈希，浏览器只接收原始 Token。"""
    token = create_session_token()
    ip_address, user_agent = _session_request_metadata(request)
    await asyncio.to_thread(
        db.create_auth_session,
        user["id"],
        hash_session_token(token),
        timedelta(days=SESSION_DAYS),
        ip_address,
        user_agent,
    )
    _set_auth_cookie(response, token)


@app.get("/api/health")
async def health():
    """供本地检查或部署探针判断 API 是否存活。"""
    return {"status": "ok"}


@app.post("/api/auth/register", status_code=201)
async def register(
    payload: RegisterRequest, request: Request, response: Response
):
    """创建用户并直接建立登录会话，注册成功后无需再次登录。"""
    username, email = _validate_registration(payload)
    # scrypt 计算属于 CPU 密集任务，放到线程池避免卡住异步事件循环。
    encoded_password = await asyncio.to_thread(hash_password, payload.password)
    try:
        user = await asyncio.to_thread(db.create_user, username, email, encoded_password)
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="用户名或邮箱已被使用") from exc
    await _create_login_session(user, request, response)
    return {"user": public_user(user)}


@app.post("/api/auth/login")
async def login(payload: LoginRequest, request: Request, response: Response):
    """使用用户名或邮箱验证密码，成功后签发新的服务端 Session。"""
    user = await asyncio.to_thread(db.get_user_by_login, payload.login)
    password_valid = user is not None and await asyncio.to_thread(
        verify_password, payload.password, user["password_hash"]
    )
    if not password_valid or user is None:
        raise HTTPException(status_code=401, detail="账号或密码错误")
    await _create_login_session(user, request, response)
    return {"user": public_user(user)}


@app.post("/api/auth/logout", status_code=204)
async def logout(request: Request, response: Response):
    """同时撤销数据库 Session 和浏览器 Cookie，避免仅清 Cookie 留下有效令牌。"""
    token = request.cookies.get(AUTH_COOKIE_NAME)
    if token:
        await asyncio.to_thread(db.revoke_auth_session, hash_session_token(token))
    response.delete_cookie(AUTH_COOKIE_NAME, path="/")


@app.get("/api/auth/me")
async def get_me(user: CurrentUser):
    """前端刷新页面时用此接口恢复当前登录用户。"""
    return {"user": public_user(user)}


@app.post("/api/conversations", status_code=201)
async def create_conversation(payload: ConversationCreateRequest, user: CurrentUser):
    """创建归属于当前用户的持久化对话。"""
    conversation = await asyncio.to_thread(
        db.create_conversation, user["id"], payload.title
    )
    return {"conversation": conversation}


@app.get("/api/conversations")
async def list_conversations(user: CurrentUser, limit: int = Query(100, ge=1, le=200)):
    """只返回当前用户的对话列表。"""
    conversations = await asyncio.to_thread(db.list_conversations, user["id"], limit)
    return {"conversations": conversations}


def _conversation_or_404(user_id: str, conversation_id: str) -> dict[str, Any]:
    """统一执行对话存在性与用户所有权校验，失败时不泄露他人对话信息。"""
    conversation = db.get_conversation(user_id, conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


def _conversation_roots(conversation_id: str) -> tuple[Path, Path]:
    """返回该对话的上传目录和输出目录。"""
    return (
        updated_dir / f"conversation_{conversation_id}",
        output_dir / f"conversation_{conversation_id}",
    )


def _list_files(conversation_id: str) -> list[dict[str, Any]]:
    """合并上传文件和 Agent 产物，输出前端统一使用的文件元数据。"""
    upload_root, output_root = _conversation_roots(conversation_id)
    files: list[dict[str, Any]] = []
    uploaded_names: set[str] = set()
    # 先记录上传文件相对路径，避免同名文件在 output 中被重复展示。
    if upload_root.exists():
        for file_path in upload_root.rglob("*"):
            if file_path.is_file():
                relative = file_path.relative_to(upload_root).as_posix()
                uploaded_names.add(relative)
                stat = file_path.stat()
                files.append(
                    {
                        "name": file_path.name,
                        "type": "file",
                        "kind": "upload",
                        "path": relative,
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )
    if output_root.exists():
        for file_path in output_root.rglob("*"):
            if file_path.is_file():
                relative_path = file_path.relative_to(output_root)
                if relative_path.as_posix() in uploaded_names:
                    continue
                stat = file_path.stat()
                item = {
                    "name": file_path.name,
                    "type": "file",
                    "kind": "output",
                    "path": relative_path.as_posix(),
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                }
                parts = relative_path.parts
                if len(parts) == 3 and parts[0] == REPORTS_DIRECTORY:
                    item["run_id"] = parts[1]
                files.append(item)
    files.sort(key=lambda item: item["mtime"], reverse=True)
    return files


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, user: CurrentUser):
    """恢复完整对话轮次、运行事件和文件列表。"""
    detail = await asyncio.to_thread(
        db.get_conversation_detail, user["id"], conversation_id
    )
    if detail is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    detail["files"] = await asyncio.to_thread(_list_files, conversation_id)
    return detail


@app.patch("/api/conversations/{conversation_id}")
async def update_conversation(
    conversation_id: str, payload: ConversationUpdateRequest, user: CurrentUser
):
    """重命名当前用户拥有的对话。"""
    updated = await asyncio.to_thread(
        db.rename_conversation, user["id"], conversation_id, payload.title
    )
    if not updated:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "conversation": await asyncio.to_thread(
            db.get_conversation, user["id"], conversation_id
        )
    }


# 只保存当前进程内正在执行的任务，用于取消操作；历史状态仍以 PostgreSQL 为准。
# 映射结构：conversation_id -> (run_id, asyncio task)
active_tasks: dict[str, tuple[str, asyncio.Task[None]]] = {}


def _forget_task(
    conversation_id: str, run_id: str, task: asyncio.Task[None]
) -> None:
    """后台任务结束后清理内存引用，并读取异常避免出现未处理警告。"""
    registered = active_tasks.get(conversation_id)
    if registered and registered[0] == run_id and registered[1] is task:
        active_tasks.pop(conversation_id, None)
    if not task.cancelled():
        try:
            task.exception()
        except Exception:
            pass


@app.delete("/api/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, user: CurrentUser):
    """软删除对话；执行中的任务必须先取消，避免任务继续写入已删除对话。"""
    _conversation_or_404(user["id"], conversation_id)
    if conversation_id in active_tasks:
        raise HTTPException(status_code=409, detail="请先取消当前正在执行的任务")
    deleted = await asyncio.to_thread(
        db.delete_conversation, user["id"], conversation_id
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")


@app.post("/api/conversations/{conversation_id}/runs", status_code=202)
async def start_run(conversation_id: str, payload: RunRequest, user: CurrentUser):
    """持久化用户问题并启动后台 Agent，立即返回 run_id 给前端。"""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=422, detail="请输入研搜任务")
    try:
        run = await asyncio.to_thread(
            db.create_run, user["id"], conversation_id, clean_query
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # 当前问题已由 create_run 写入数据库，因此恢复历史时排除本次 run，避免重复传入。
    history = await asyncio.to_thread(
        db.get_history_messages, conversation_id, run["id"]
    )
    # 长任务不阻塞 HTTP 响应；执行进度通过 WebSocket 推送并写入 run_events。
    task = asyncio.create_task(
        run_deep_agent(
            clean_query,
            conversation_id,
            run["id"],
            history,
            user_id=user["id"],
            investment_report=payload.mode == "investment_report",
        )
    )
    active_tasks[conversation_id] = (run["id"], task)
    task.add_done_callback(
        lambda finished: _forget_task(conversation_id, run["id"], finished)
    )
    return {
        "status": "started",
        "conversation_id": conversation_id,
        "thread_id": conversation_id,
        "run_id": run["id"],
    }


@app.post("/api/conversations/{conversation_id}/runs/{run_id}/cancel")
async def cancel_run(conversation_id: str, run_id: str, user: CurrentUser):
    """取消当前进程中的 Agent 任务，并等待其 finally 完成数据库状态更新。"""
    _conversation_or_404(user["id"], conversation_id)
    registered = active_tasks.get(conversation_id)
    if not registered or registered[0] != run_id or registered[1].done():
        raise HTTPException(status_code=404, detail="任务不存在或已结束")
    task = registered[1]
    task.cancel()
    try:
        # shield 防止 wait_for 超时再次取消任务；任务可继续执行自己的清理逻辑。
        await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
    except asyncio.CancelledError:
        _forget_task(conversation_id, run_id, task)
        return {"status": "cancelled", "conversation_id": conversation_id, "run_id": run_id}
    except asyncio.TimeoutError:
        return {"status": "cancelling", "conversation_id": conversation_id, "run_id": run_id}
    except Exception:
        _forget_task(conversation_id, run_id, task)
    return {"status": "cancelled", "conversation_id": conversation_id, "run_id": run_id}


@app.post("/api/conversations/{conversation_id}/files")
async def upload_files(
    conversation_id: str,
    user: CurrentUser,
    files: list[UploadFile] = File(...),
):
    """把附件保存到当前对话的隔离目录，并限制文件名和单文件大小。"""
    _conversation_or_404(user["id"], conversation_id)
    upload_root, _ = _conversation_roots(conversation_id)
    upload_root.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []
    for upload in files:
        # Path.name 丢弃客户端传来的目录部分，避免直接信任完整文件名。
        filename = Path(upload.filename or "").name.strip()
        if not filename or filename in {".", ".."}:
            raise HTTPException(status_code=422, detail="文件名无效")
        target = (upload_root / filename).resolve()
        # resolve + is_relative_to 是第二层路径穿越防护。
        if not target.is_relative_to(upload_root.resolve()):
            raise HTTPException(status_code=422, detail="文件名无效")
        size = 0
        try:
            with target.open("wb") as destination:
                # 分块写入，避免大文件一次性占用过多内存。
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"单个文件不能超过 {MAX_UPLOAD_BYTES // 1024 // 1024} MB",
                        )
                    destination.write(chunk)
        except Exception:
            # 上传中途失败时删除残缺文件。
            target.unlink(missing_ok=True)
            raise
        finally:
            await upload.close()
        saved_files.append(filename)
    return {"status": "uploaded", "files": saved_files}


@app.get("/api/conversations/{conversation_id}/files")
async def list_files(conversation_id: str, user: CurrentUser):
    """列出当前用户指定对话中的上传文件和生成文件。"""
    _conversation_or_404(user["id"], conversation_id)
    return {"files": await asyncio.to_thread(_list_files, conversation_id)}


@app.get("/api/conversations/{conversation_id}/files/download")
async def download_file(
    conversation_id: str,
    user: CurrentUser,
    path: str = Query(...),
    kind: str = Query("output", pattern="^(upload|output)$"),
):
    """下载对话文件；解析后的目标必须仍位于所属对话目录。"""
    _conversation_or_404(user["id"], conversation_id)
    upload_root, output_root = _conversation_roots(conversation_id)
    root = upload_root if kind == "upload" else output_root
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target, filename=target.name)


@app.websocket("/ws/conversations/{conversation_id}")
async def websocket_endpoint(websocket: WebSocket, conversation_id: str):
    """建立对话级事件通道，并分别校验来源、登录状态和对话所有权。"""
    # WebSocket 不经过普通 HTTP 中间件，因此这里必须重复执行 Origin 校验。
    origin = websocket.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=4403)
        return
    # 握手阶段从 HttpOnly Cookie 读取 Token，并在服务端验证哈希 Session。
    token = websocket.cookies.get(AUTH_COOKIE_NAME)
    user = (
        await asyncio.to_thread(db.authenticate_session, hash_session_token(token))
        if token
        else None
    )
    if user is None:
        await websocket.close(code=4401)
        return
    # 登录成功不代表可以订阅任意 conversation_id，还需要检查所属用户。
    conversation = await asyncio.to_thread(
        db.get_conversation, user["id"], conversation_id
    )
    if conversation is None:
        await websocket.close(code=4404)
        return

    await manager.connect(websocket, conversation_id)
    try:
        # 客户端定时发送心跳文本，服务端回复 pong 保持连接并检测断线。
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "pong", "message": data})
    except WebSocketDisconnect:
        manager.disconnect(websocket, conversation_id)
    except Exception as exc:
        print(f"[WebSocket] connection failed: {exc}")
        manager.disconnect(websocket, conversation_id)


if __name__ == "__main__":
    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=True)
