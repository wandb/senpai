"""Durable local event values and storage."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from senpai_agent.event_conflicts import (
    EventIdentityConflict,
    create_conflict_table,
    record_conflict,
    resolve_conflict,
    unresolved_conflicts,
)
from senpai_agent.inbox import EXACT_ONCE_EVENT_KINDS
from senpai_agent.PROMPTS import (
    LOCAL_EVENT_PROMPT,
    render_event_prompt,
    render_prompt,
)


_LOCAL_EVENT_STORE_SETUP_LOCK = threading.Lock()


class LocalEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    dedupe_key: str
    payload: dict[str, object]
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_user_message(self) -> str:
        payload = json.dumps(self.payload, indent=2, sort_keys=True)
        observed_at = self.observed_at.astimezone(UTC).isoformat()
        return render_prompt(
            LOCAL_EVENT_PROMPT,
            KIND=self.kind,
            OBSERVED_AT=observed_at,
            PAYLOAD=payload,
        )

    def to_inbox_message(self) -> str:
        payload = {
            key: value
            for key, value in self.payload.items()
            if key != "parent_conversation_id"
        }
        return render_event_prompt(self.kind, payload)


class LocalEventStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with _LOCAL_EVENT_STORE_SETUP_LOCK:
            self._connection = sqlite3.connect(path, check_same_thread=False)
            self._connection.execute("PRAGMA busy_timeout=5000")
            journal_mode = self._connection.execute("PRAGMA journal_mode").fetchone()
            if journal_mode != ("wal",):
                self._connection.execute("PRAGMA journal_mode=WAL")
            table_exists = self._connection.execute(
                """
                SELECT 1
                FROM sqlite_schema
                WHERE type = 'table' AND name = 'advisor_events'
                """
            ).fetchone()
            if table_exists is None:
                self._connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS advisor_events (
                        dedupe_key TEXT PRIMARY KEY,
                        event_json TEXT NOT NULL,
                        acknowledged INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                self._connection.commit()
            create_conflict_table(self._connection)
            self._connection.commit()

    def get(self, dedupe_key: str) -> LocalEvent | None:
        """Read a durable event, including one already acknowledged."""
        with self._lock:
            row = self._connection.execute(
                "SELECT event_json FROM advisor_events WHERE dedupe_key = ?",
                (dedupe_key,),
            ).fetchone()
        return LocalEvent.model_validate_json(row[0]) if row is not None else None

    def enqueue(self, event: LocalEvent) -> bool:
        with self._lock:
            try:
                with self._connection:
                    self._connection.execute("BEGIN IMMEDIATE")
                    existing = self.get(event.dedupe_key)
                    if existing is not None:
                        if (
                            existing.kind == event.kind
                            and event.kind in EXACT_ONCE_EVENT_KINDS
                            and existing.to_inbox_message() == event.to_inbox_message()
                        ):
                            return False
                        if (
                            existing.kind != event.kind
                            or existing.payload != event.payload
                        ):
                            raise EventIdentityConflict(
                                str(event.payload.get("parent_conversation_id", "")),
                                event.dedupe_key,
                                existing.model_dump_json(exclude={"observed_at"}),
                                event.model_dump_json(exclude={"observed_at"}),
                            )
                        return False
                    self._connection.execute(
                        "INSERT INTO advisor_events (dedupe_key, event_json) VALUES (?, ?)",
                        (event.dedupe_key, event.model_dump_json()),
                    )
                    return True
            except EventIdentityConflict as conflict:
                with self._connection:
                    record_conflict(self._connection, conflict)
                raise

    def pending(self) -> list[LocalEvent]:
        """Skip obsolete research snapshots queued by older runners."""

        with self._lock:
            rows = self._connection.execute(
                """
                SELECT event_json
                FROM advisor_events
                WHERE acknowledged = 0
                  AND dedupe_key NOT GLOB 'context_compacted:*'
                  AND dedupe_key NOT IN (
                      SELECT event_key FROM event_conflicts WHERE resolution IS NULL
                  )
                ORDER BY rowid
                """
            ).fetchall()
        return [LocalEvent.model_validate_json(row[0]) for row in rows]

    def pending_count(self, parent_conversation_id: str | None = None) -> int:
        with self._lock:
            pending = self._connection.execute(
                """SELECT COUNT(*) FROM advisor_events
                   WHERE acknowledged = 0
                     AND dedupe_key NOT GLOB 'context_compacted:*'
                     AND (? IS NULL OR json_extract(event_json, '$.payload.parent_conversation_id') = ?)
                     AND dedupe_key NOT IN (
                         SELECT event_key FROM event_conflicts WHERE resolution IS NULL
                     )""",
                (parent_conversation_id, parent_conversation_id),
            ).fetchone()[0]
            conflicts = self._connection.execute(
                """SELECT COUNT(*) FROM event_conflicts WHERE resolution IS NULL
                   AND (? IS NULL OR conversation_id IN ('', ?))""",
                (parent_conversation_id, parent_conversation_id),
            ).fetchone()[0]
            return pending + conflicts

    def conflicts(self) -> tuple[EventIdentityConflict, ...]:
        with self._lock:
            return unresolved_conflicts(self._connection)

    def resolve_conflict(self, identity: str, reason: str) -> None:
        with self._lock, self._connection:
            resolve_conflict(self._connection, identity, reason)

    def acknowledge(self, dedupe_key: str) -> None:
        with self._lock:
            self._connection.execute(
                "UPDATE advisor_events SET acknowledged = 1 WHERE dedupe_key = ?",
                (dedupe_key,),
            )
            self._connection.commit()

    def discard_prefix(
        self,
        dedupe_key_prefix: str,
        *,
        retained_keys: Sequence[str] = (),
    ) -> int:
        """Remove staged level-triggers absent from the current snapshot."""

        if not dedupe_key_prefix:
            raise ValueError("dedupe key prefix must not be empty")
        retained = tuple(dict.fromkeys(retained_keys))
        retention_clause = ""
        if retained:
            placeholders = ",".join("?" for _ in retained)
            retention_clause = f"AND dedupe_key NOT IN ({placeholders})"
        with self._lock:
            cursor = self._connection.execute(
                f"""
                DELETE FROM advisor_events
                WHERE substr(dedupe_key, 1, ?) = ?
                  {retention_clause}
                """,
                (len(dedupe_key_prefix), dedupe_key_prefix, *retained),
            )
            self._connection.commit()
            return cursor.rowcount

    def acknowledged(self, dedupe_keys: Sequence[str]) -> set[str]:
        if not dedupe_keys:
            return set()
        placeholders = ",".join("?" for _ in dedupe_keys)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT dedupe_key
                FROM advisor_events
                WHERE acknowledged = 1
                  AND dedupe_key IN ({placeholders})
                """,
                tuple(dedupe_keys),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()
