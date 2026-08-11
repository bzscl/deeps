"""SQLAlchemy persistence layer for PostgreSQL-backed application data."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    case,
    create_engine,
    exists,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, Engine


DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://deepsearch:deepsearch@127.0.0.1:55432/deepsearch_app"
)


def utc_now() -> datetime:
    """Return an aware UTC datetime suitable for PostgreSQL TIMESTAMPTZ."""

    return datetime.now(timezone.utc)


def _new_id() -> str:
    """Generate an unpredictable identifier for application-owned records."""

    return str(uuid.uuid4())


def _public_value(value: Any) -> Any:
    """Convert database-native values into JSON-friendly API values."""

    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def _row_dict(row: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """Convert a SQLAlchemy row mapping to a JSON-friendly dictionary."""

    if row is None:
        return None
    return {key: _public_value(value) for key, value in row.items()}


def _json_safe(value: Any) -> Any:
    """Normalize event payloads while preserving the legacy ``default=str`` behavior."""

    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


# Naming conventions keep generated constraint names deterministic and make a
# later Alembic migration possible without replacing the repository layer.
metadata = MetaData(
    naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)

json_type = JSON().with_variant(JSONB, "postgresql")

users = Table(
    "users",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("username", String(32), nullable=False),
    Column("email", String(254), nullable=False),
    Column("password_hash", Text, nullable=False),
    Column("status", String(20), nullable=False, server_default="active"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("last_login_at", DateTime(timezone=True)),
)
Index("uq_users_username_lower", func.lower(users.c.username), unique=True)
Index("uq_users_email_lower", func.lower(users.c.email), unique=True)

auth_sessions = Table(
    "auth_sessions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("token_hash", String(64), nullable=False, unique=True),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("last_seen_at", DateTime(timezone=True), nullable=False),
    Column("revoked_at", DateTime(timezone=True)),
    Column("ip_address", String(64)),
    Column("user_agent", String(500)),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

conversations = Table(
    "conversations",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("title", String(120), nullable=False),
    Column("status", String(20), nullable=False, server_default="active"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("last_message_at", DateTime(timezone=True)),
)

conversation_summaries = Table(
    "conversation_summaries",
    metadata,
    Column(
        "conversation_id",
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("summary", Text, nullable=False),
    Column("summarized_message_count", Integer, nullable=False, server_default="0"),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

messages = Table(
    "messages",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "conversation_id",
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    # No foreign key to runs: the user message is inserted before its run and
    # the run itself holds the authoritative user/assistant message links.
    Column("run_id", String(36)),
    Column("role", String(20), nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

runs = Table(
    "runs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "conversation_id",
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("status", String(20), nullable=False),
    Column("user_message_id", String(36), ForeignKey("messages.id"), nullable=False),
    Column("assistant_message_id", String(36), ForeignKey("messages.id")),
    Column("error_message", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
)

run_events = Table(
    "run_events",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column(
        "conversation_id",
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "run_id",
        String(36),
        ForeignKey("runs.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("event_type", String(64), nullable=False),
    Column("message", Text, nullable=False),
    Column("payload_json", json_type, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

Index("idx_auth_sessions_token", auth_sessions.c.token_hash)
Index(
    "idx_conversations_user_updated",
    conversations.c.user_id,
    conversations.c.updated_at.desc(),
)
Index(
    "idx_messages_conversation_created",
    messages.c.conversation_id,
    messages.c.created_at,
)
Index("idx_runs_conversation_created", runs.c.conversation_id, runs.c.created_at)
Index("idx_events_conversation_id", run_events.c.conversation_id, run_events.c.id)
Index("idx_events_run_id", run_events.c.run_id, run_events.c.id)


class Database:
    """Application repository backed by PostgreSQL through SQLAlchemy.

    ``database_url`` is optional so the module-level repository can resolve
    ``APP_DATABASE_URL`` lazily. Tests may explicitly pass a SQLAlchemy SQLite
    URL; deployed application instances default to PostgreSQL.
    """

    def __init__(self, database_url: str | None = None) -> None:
        self._database_url_override = database_url
        self._engine: Engine | None = None

    @property
    def database_url(self) -> str:
        """Return the configured SQLAlchemy database URL."""

        return self._database_url_override or os.getenv(
            "APP_DATABASE_URL", DEFAULT_DATABASE_URL
        )

    @property
    def engine(self) -> Engine:
        """Create the connection pool lazily to keep imports side-effect free."""

        if self._engine is None:
            connect_args: dict[str, Any] = {}
            if self.database_url.startswith("sqlite"):
                # Only used by isolated unit tests; FastAPI executes repository
                # calls from worker threads.
                connect_args["check_same_thread"] = False
            self._engine = create_engine(
                self.database_url,
                pool_pre_ping=True,
                connect_args=connect_args,
            )
        return self._engine

    @contextmanager
    def _connect(self) -> Iterator[Connection]:
        """Open one transaction and commit or roll back atomically."""

        with self.engine.begin() as connection:
            yield connection

    def initialize(self) -> None:
        """Create missing PostgreSQL tables and indexes idempotently."""

        metadata.create_all(self.engine)

    def dispose(self) -> None:
        """Close pooled connections, primarily for tests and graceful shutdown."""

        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    # Users and authentication sessions -------------------------------------
    def create_user(
        self, username: str, email: str, password_hash: str
    ) -> dict[str, Any]:
        """Create an application user with an already-hashed password."""

        now = utc_now()
        user_id = _new_id()
        with self._connect() as connection:
            connection.execute(
                insert(users).values(
                    id=user_id,
                    username=username.strip(),
                    email=email.strip().lower(),
                    password_hash=password_hash,
                    created_at=now,
                    updated_at=now,
                )
            )
        return self.get_user(user_id)  # type: ignore[return-value]

    def get_user(self, user_id: str) -> Optional[dict[str, Any]]:
        """Return one active user by ID."""

        with self._connect() as connection:
            row = (
                connection.execute(
                    select(users).where(
                        users.c.id == user_id, users.c.status == "active"
                    )
                )
                .mappings()
                .first()
            )
        return _row_dict(row)

    def get_user_by_login(self, login: str) -> Optional[dict[str, Any]]:
        """Look up an active user by case-insensitive username or email."""

        normalized = login.strip().lower()
        with self._connect() as connection:
            row = (
                connection.execute(
                    select(users).where(
                        users.c.status == "active",
                        or_(
                            func.lower(users.c.username) == normalized,
                            func.lower(users.c.email) == normalized,
                        ),
                    )
                )
                .mappings()
                .first()
            )
        return _row_dict(row)

    def create_auth_session(
        self,
        user_id: str,
        token_hash: str,
        lifetime: timedelta,
        ip_address: str | None,
        user_agent: str | None,
    ) -> dict[str, Any]:
        """Persist a server-side login session and update last-login metadata."""

        now = utc_now()
        session_id = _new_id()
        with self._connect() as connection:
            connection.execute(
                insert(auth_sessions).values(
                    id=session_id,
                    user_id=user_id,
                    token_hash=token_hash,
                    expires_at=now + lifetime,
                    last_seen_at=now,
                    ip_address=ip_address,
                    user_agent=(user_agent or "")[:500],
                    created_at=now,
                )
            )
            connection.execute(
                update(users)
                .where(users.c.id == user_id)
                .values(last_login_at=now, updated_at=now)
            )
            row = (
                connection.execute(
                    select(auth_sessions).where(auth_sessions.c.id == session_id)
                )
                .mappings()
                .one()
            )
        return _row_dict(row) or {}

    def authenticate_session(self, token_hash: str) -> Optional[dict[str, Any]]:
        """Validate a non-revoked, non-expired session and refresh last access."""

        now = utc_now()
        query = (
            select(users)
            .select_from(
                auth_sessions.join(users, users.c.id == auth_sessions.c.user_id)
            )
            .where(
                auth_sessions.c.token_hash == token_hash,
                auth_sessions.c.revoked_at.is_(None),
                auth_sessions.c.expires_at > now,
                users.c.status == "active",
            )
        )
        with self._connect() as connection:
            row = connection.execute(query).mappings().first()
            if row is not None:
                connection.execute(
                    update(auth_sessions)
                    .where(auth_sessions.c.token_hash == token_hash)
                    .values(last_seen_at=now)
                )
        return _row_dict(row)

    def revoke_auth_session(self, token_hash: str) -> None:
        """Immediately revoke a server-side login session."""

        with self._connect() as connection:
            connection.execute(
                update(auth_sessions)
                .where(
                    auth_sessions.c.token_hash == token_hash,
                    auth_sessions.c.revoked_at.is_(None),
                )
                .values(revoked_at=utc_now())
            )

    # User conversations -----------------------------------------------------
    def create_conversation(
        self, user_id: str, title: str = "新对话"
    ) -> dict[str, Any]:
        """Create an empty conversation owned by one user."""

        now = utc_now()
        conversation_id = _new_id()
        with self._connect() as connection:
            connection.execute(
                insert(conversations).values(
                    id=conversation_id,
                    user_id=user_id,
                    title=(title.strip() or "新对话")[:120],
                    created_at=now,
                    updated_at=now,
                )
            )
        return self.get_conversation(user_id, conversation_id)  # type: ignore[return-value]

    def get_conversation(
        self, user_id: str, conversation_id: str
    ) -> Optional[dict[str, Any]]:
        """Return a conversation only when it belongs to the given user."""

        run_count = (
            select(func.count())
            .select_from(runs)
            .where(runs.c.conversation_id == conversations.c.id)
            .scalar_subquery()
        )
        query = (
            select(conversations, run_count.label("run_count"))
            .where(
                conversations.c.id == conversation_id,
                conversations.c.user_id == user_id,
                conversations.c.status != "deleted",
            )
        )
        with self._connect() as connection:
            row = connection.execute(query).mappings().first()
        return _row_dict(row)

    def list_conversations(
        self, user_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        """List a user's conversations ordered by most recent activity."""

        run_count = (
            select(func.count())
            .select_from(runs)
            .where(runs.c.conversation_id == conversations.c.id)
            .scalar_subquery()
        )
        active_run = exists(
            select(1).where(
                runs.c.conversation_id == conversations.c.id,
                runs.c.status.in_(("queued", "running")),
            )
        )
        query = (
            select(
                conversations,
                run_count.label("run_count"),
                case((active_run, True), else_=False)
                .cast(Boolean)
                .label("is_running"),
            )
            .where(
                conversations.c.user_id == user_id,
                conversations.c.status != "deleted",
            )
            .order_by(
                func.coalesce(
                    conversations.c.last_message_at, conversations.c.updated_at
                ).desc()
            )
            .limit(max(1, min(limit, 200)))
        )
        with self._connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [_row_dict(row) or {} for row in rows]

    def rename_conversation(
        self, user_id: str, conversation_id: str, title: str
    ) -> bool:
        """Rename a conversation owned by the given user."""

        with self._connect() as connection:
            result = connection.execute(
                update(conversations)
                .where(
                    conversations.c.id == conversation_id,
                    conversations.c.user_id == user_id,
                    conversations.c.status != "deleted",
                )
                .values(
                    title=(title.strip() or "新对话")[:120], updated_at=utc_now()
                )
            )
        return result.rowcount == 1

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        """Soft-delete a conversation without immediately destroying its data."""

        with self._connect() as connection:
            result = connection.execute(
                update(conversations)
                .where(
                    conversations.c.id == conversation_id,
                    conversations.c.user_id == user_id,
                    conversations.c.status != "deleted",
                )
                .values(status="deleted", updated_at=utc_now())
            )
        return result.rowcount == 1

    # Agent runs, messages and events ---------------------------------------
    def create_run(
        self, user_id: str, conversation_id: str, query: str
    ) -> dict[str, Any]:
        """Atomically create a user message and one isolated Agent run."""

        now = utc_now()
        run_id = _new_id()
        message_id = _new_id()
        clean_query = query.strip()
        with self._connect() as connection:
            # PostgreSQL row locking serializes competing starts for the same
            # conversation before the active-run check.
            conversation = (
                connection.execute(
                    select(conversations)
                    .where(
                        conversations.c.id == conversation_id,
                        conversations.c.user_id == user_id,
                        conversations.c.status != "deleted",
                    )
                    .with_for_update()
                )
                .mappings()
                .first()
            )
            if conversation is None:
                raise LookupError("会话不存在")

            active = connection.execute(
                select(runs.c.id)
                .where(
                    runs.c.conversation_id == conversation_id,
                    runs.c.status.in_(("queued", "running")),
                )
                .limit(1)
            ).first()
            if active is not None:
                raise RuntimeError("当前会话已有任务正在执行")

            connection.execute(
                insert(messages).values(
                    id=message_id,
                    conversation_id=conversation_id,
                    run_id=run_id,
                    role="user",
                    content=clean_query,
                    created_at=now,
                )
            )
            connection.execute(
                insert(runs).values(
                    id=run_id,
                    conversation_id=conversation_id,
                    status="running",
                    user_message_id=message_id,
                    created_at=now,
                    started_at=now,
                )
            )

            run_count = connection.execute(
                select(func.count())
                .select_from(runs)
                .where(runs.c.conversation_id == conversation_id)
            ).scalar_one()
            title = conversation["title"]
            if run_count == 1 and title == "新对话":
                title = clean_query.replace("\n", " ")[:42] or "新对话"
            connection.execute(
                update(conversations)
                .where(conversations.c.id == conversation_id)
                .values(title=title, updated_at=now, last_message_at=now)
            )
            row = (
                connection.execute(select(runs).where(runs.c.id == run_id))
                .mappings()
                .one()
            )
        return _row_dict(row) or {}

    def get_history_messages(
        self, conversation_id: str, exclude_run_id: str | None = None
    ) -> list[dict[str, str]]:
        """Return completed user/assistant turns for the next Agent run."""

        conditions = [
            messages.c.conversation_id == conversation_id,
            messages.c.role.in_(("user", "assistant")),
            or_(messages.c.run_id.is_(None), runs.c.status == "completed"),
        ]
        if exclude_run_id:
            conditions.append(
                or_(messages.c.run_id.is_(None), messages.c.run_id != exclude_run_id)
            )
        query = (
            select(messages.c.role, messages.c.content)
            .select_from(
                messages.outerjoin(runs, runs.c.id == messages.c.run_id)
            )
            .where(and_(*conditions))
            .order_by(messages.c.created_at, messages.c.id)
        )
        with self._connect() as connection:
            rows = connection.execute(query).mappings().all()
        return [
            {"role": str(row["role"]), "content": str(row["content"])}
            for row in rows
        ]

    def get_conversation_summary(
        self, conversation_id: str
    ) -> Optional[dict[str, Any]]:
        """Return the persisted compacted context for one conversation."""

        with self._connect() as connection:
            row = (
                connection.execute(
                    select(conversation_summaries).where(
                        conversation_summaries.c.conversation_id == conversation_id
                    )
                )
                .mappings()
                .first()
            )
        return _row_dict(row)

    def save_conversation_summary(
        self, conversation_id: str, summary: str, summarized_message_count: int
    ) -> None:
        """Insert or update the compacted context for one conversation."""

        values = {
            "summary": summary,
            "summarized_message_count": max(0, summarized_message_count),
            "updated_at": utc_now(),
        }
        with self._connect() as connection:
            result = connection.execute(
                update(conversation_summaries)
                .where(conversation_summaries.c.conversation_id == conversation_id)
                .values(**values)
            )
            if result.rowcount == 0:
                connection.execute(
                    insert(conversation_summaries).values(
                        conversation_id=conversation_id, **values
                    )
                )

    def complete_run(self, run_id: str, result: str) -> None:
        """Persist the final assistant response and complete a run atomically."""

        now = utc_now()
        assistant_message_id = _new_id()
        with self._connect() as connection:
            run = (
                connection.execute(
                    select(runs).where(runs.c.id == run_id).with_for_update()
                )
                .mappings()
                .first()
            )
            if run is None or run["status"] not in ("queued", "running"):
                return
            connection.execute(
                insert(messages).values(
                    id=assistant_message_id,
                    conversation_id=run["conversation_id"],
                    run_id=run_id,
                    role="assistant",
                    content=result,
                    created_at=now,
                )
            )
            connection.execute(
                update(runs)
                .where(runs.c.id == run_id)
                .values(
                    status="completed",
                    assistant_message_id=assistant_message_id,
                    finished_at=now,
                )
            )
            connection.execute(
                update(conversations)
                .where(conversations.c.id == run["conversation_id"])
                .values(updated_at=now, last_message_at=now)
            )

    def finish_run(
        self, run_id: str, status: str, error_message: str | None = None
    ) -> None:
        """Persist a failed, cancelled or interrupted terminal state."""

        if status not in {"failed", "cancelled", "interrupted"}:
            raise ValueError("invalid terminal run status")
        now = utc_now()
        with self._connect() as connection:
            run = (
                connection.execute(
                    select(runs.c.conversation_id).where(runs.c.id == run_id)
                )
                .mappings()
                .first()
            )
            if run is None:
                return
            connection.execute(
                update(runs)
                .where(
                    runs.c.id == run_id,
                    runs.c.status.in_(("queued", "running")),
                )
                .values(
                    status=status,
                    error_message=(error_message or "")[:2000] or None,
                    finished_at=now,
                )
            )
            connection.execute(
                update(conversations)
                .where(conversations.c.id == run["conversation_id"])
                .values(updated_at=now)
            )

    def append_event(
        self,
        conversation_id: str,
        run_id: str,
        event_type: str,
        message: str,
        payload: dict[str, Any],
        created_at: str | datetime | None = None,
    ) -> int:
        """Persist one tool/assistant event and return its generated ID."""

        event_time: datetime
        if isinstance(created_at, str):
            event_time = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        else:
            event_time = created_at or utc_now()
        statement = (
            insert(run_events)
            .values(
                conversation_id=conversation_id,
                run_id=run_id,
                event_type=event_type,
                message=message,
                payload_json=_json_safe(payload),
                created_at=event_time,
            )
            .returning(run_events.c.id)
        )
        with self._connect() as connection:
            event_id = connection.execute(statement).scalar_one()
        return int(event_id)

    def get_conversation_detail(
        self, user_id: str, conversation_id: str
    ) -> Optional[dict[str, Any]]:
        """Assemble conversation metadata, turns and their persisted events."""

        conversation = self.get_conversation(user_id, conversation_id)
        if conversation is None:
            return None

        user_message = messages.alias("user_message")
        assistant_message = messages.alias("assistant_message")
        run_query = (
            select(
                runs,
                user_message.c.content.label("user_content"),
                user_message.c.created_at.label("user_created_at"),
                assistant_message.c.content.label("assistant_content"),
            )
            .select_from(
                runs.join(
                    user_message, user_message.c.id == runs.c.user_message_id
                ).outerjoin(
                    assistant_message,
                    assistant_message.c.id == runs.c.assistant_message_id,
                )
            )
            .where(runs.c.conversation_id == conversation_id)
            .order_by(runs.c.created_at, runs.c.id)
        )
        event_query = (
            select(run_events)
            .where(run_events.c.conversation_id == conversation_id)
            .order_by(run_events.c.id)
        )
        with self._connect() as connection:
            run_rows = connection.execute(run_query).mappings().all()
            event_rows = connection.execute(event_query).mappings().all()

        events_by_run: dict[str, list[dict[str, Any]]] = {}
        for event in event_rows:
            payload_data = event["payload_json"]
            if not isinstance(payload_data, dict):
                payload_data = {}
            event_payload = {
                "id": event["id"],
                "type": "monitor_event",
                "event": event["event_type"],
                "message": event["message"],
                "data": payload_data,
                "timestamp": _public_value(event["created_at"]),
                "run_id": event["run_id"],
            }
            events_by_run.setdefault(str(event["run_id"]), []).append(event_payload)

        turns = []
        for run in run_rows:
            turns.append(
                {
                    "id": run["id"],
                    "content": run["user_content"],
                    "result": run["assistant_content"] or run["error_message"] or "",
                    "status": run["status"],
                    "is_running": run["status"] in ("queued", "running"),
                    "timestamp": _public_value(run["user_created_at"]),
                    "events": events_by_run.get(str(run["id"]), []),
                }
            )
        return {"conversation": conversation, "turns": turns}

    def recover_interrupted_runs(self) -> int:
        """Mark runs left active by a server restart as interrupted."""

        with self._connect() as connection:
            result = connection.execute(
                update(runs)
                .where(runs.c.status.in_(("queued", "running")))
                .values(
                    status="interrupted",
                    error_message="服务重启，任务执行已中断",
                    finished_at=utc_now(),
                )
            )
        return result.rowcount


# Shared application repository. The connection pool is created lazily after
# environment variables have been loaded by the service entry point.
db = Database()


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    """Expose only non-sensitive user fields through the API."""

    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "created_at": user["created_at"],
    }
