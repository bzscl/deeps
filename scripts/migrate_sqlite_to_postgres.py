"""One-time migration from the legacy SQLite application DB to PostgreSQL.

The source file is opened read-only and is never modified. The destination
must be empty, which makes accidental duplicate imports fail safely.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, insert, select, text

# Allow direct execution with ``python scripts/migrate_sqlite_to_postgres.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.database import (
    DEFAULT_DATABASE_URL,
    Database,
    auth_sessions,
    conversation_summaries,
    conversations,
    messages,
    run_events,
    runs,
    users,
)


TABLES = [
    users,
    auth_sessions,
    conversations,
    messages,
    runs,
    conversation_summaries,
    run_events,
]

DATETIME_COLUMNS: dict[str, set[str]] = {
    "users": {"created_at", "updated_at", "last_login_at"},
    "auth_sessions": {
        "expires_at",
        "last_seen_at",
        "revoked_at",
        "created_at",
    },
    "conversations": {"created_at", "updated_at", "last_message_at"},
    "messages": {"created_at"},
    "runs": {"created_at", "started_at", "finished_at"},
    "conversation_summaries": {"updated_at"},
    "run_events": {"created_at"},
}


def _parse_datetime(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _read_source(source: Path) -> dict[str, list[dict[str, Any]]]:
    uri = f"file:{source.resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        existing = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        missing = [table.name for table in TABLES if table.name not in existing]
        if missing:
            raise RuntimeError(
                "旧 SQLite 缺少必要表：" + ", ".join(sorted(missing))
            )

        result: dict[str, list[dict[str, Any]]] = {}
        for table in TABLES:
            rows = [dict(row) for row in connection.execute(f'SELECT * FROM "{table.name}"')]
            for row in rows:
                for column in DATETIME_COLUMNS.get(table.name, set()):
                    row[column] = _parse_datetime(row.get(column))
                if table.name == "run_events":
                    payload = row.get("payload_json")
                    row["payload_json"] = json.loads(payload or "{}")
            result[table.name] = rows
        return result
    finally:
        connection.close()


def migrate(source: Path, database_url: str) -> dict[str, int]:
    if not source.is_file():
        raise FileNotFoundError(f"SQLite 文件不存在：{source}")

    source_rows = _read_source(source)
    destination = Database(database_url)
    destination.initialize()
    try:
        with destination._connect() as connection:
            nonempty = [
                table.name
                for table in TABLES
                if connection.execute(
                    select(func.count()).select_from(table)
                ).scalar_one()
                > 0
            ]
            if nonempty:
                raise RuntimeError(
                    "PostgreSQL 目标表不是空表，已停止迁移："
                    + ", ".join(nonempty)
                )

            for table in TABLES:
                rows = source_rows[table.name]
                if rows:
                    connection.execute(insert(table), rows)

            # Explicit legacy event IDs do not advance PostgreSQL's identity
            # sequence, so align it with the imported maximum before new events.
            connection.execute(
                text(
                    """
                    SELECT setval(
                        pg_get_serial_sequence('run_events', 'id'),
                        COALESCE((SELECT MAX(id) FROM run_events), 1),
                        EXISTS(SELECT 1 FROM run_events)
                    )
                    """
                )
            )
        return {name: len(rows) for name, rows in source_rows.items()}
    finally:
        destination.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将旧 SQLite 应用数据一次性迁移到空的 PostgreSQL 数据库"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("app/data/deepsearch.sqlite3"),
        help="旧 SQLite 文件路径",
    )
    parser.add_argument(
        "--database-url",
        default=DEFAULT_DATABASE_URL,
        help="PostgreSQL SQLAlchemy URL",
    )
    args = parser.parse_args()

    counts = migrate(args.source, args.database_url)
    print("SQLite -> PostgreSQL migration completed")
    for table_name, count in counts.items():
        print(f"  {table_name}: {count}")


if __name__ == "__main__":
    main()
