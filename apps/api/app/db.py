import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional

from .settings import DB_PATH, DB_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Yield a connection and always close it.

    `with sqlite3.connect(...)` only manages the transaction, not the handle, so the
    previous usage leaked a connection per call. isolation_level=None puts us in
    autocommit mode; the one multi-statement critical section (claim_next_run) opens
    its own explicit BEGIN IMMEDIATE.
    """
    conn = sqlite3.connect(DB_PATH, timeout=DB_TIMEOUT_SECONDS, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA busy_timeout={int(DB_TIMEOUT_SECONDS * 1000)}")
        yield conn
    finally:
        conn.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                run_dir TEXT,
                output_dir TEXT,
                config_path TEXT,
                job_id TEXT,
                slurm_state TEXT,
                slurm_reason TEXT,
                slurm_exit_code INTEGER,
                slurm_exit_signal INTEGER,
                slurm_elapsed TEXT,
                submitted_at TEXT,
                started_at TEXT,
                finished_at TEXT,
                message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_queue (
                run_id INTEGER PRIMARY KEY,
                state TEXT NOT NULL,
                submit INTEGER NOT NULL DEFAULT 1,
                claim_id TEXT,
                lease_expires_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_share_tokens (
                jti TEXT PRIMARY KEY,
                run_id INTEGER NOT NULL,
                created_by TEXT,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_run_share_tokens_run ON run_share_tokens (run_id)"
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)").fetchall()}
        missing = {
            "slurm_state": "TEXT",
            "slurm_reason": "TEXT",
            "slurm_exit_code": "INTEGER",
            "slurm_exit_signal": "INTEGER",
            "slurm_elapsed": "TEXT",
            "submitted_at": "TEXT",
            "started_at": "TEXT",
            "finished_at": "TEXT",
            # Username that created the run; NULL for runs created before ownership existed,
            # which only administrators can see.
            "created_by": "TEXT",
        }
        for name, column_type in missing.items():
            if name not in columns:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {column_type}")

        try:
            # Each run owns RUNS_DIR/<run_name>; the API checks first, the index closes the race.
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_run_name ON runs (run_name)")
        except sqlite3.IntegrityError:
            logger.warning("Duplicate run names exist; run names are not enforced unique by the database.")

        columns = {row["name"] for row in conn.execute("PRAGMA table_info(run_queue)").fetchall()}
        if "submit" not in columns:
            conn.execute("ALTER TABLE run_queue ADD COLUMN submit INTEGER NOT NULL DEFAULT 1")
        if "claim_id" not in columns:
            conn.execute("ALTER TABLE run_queue ADD COLUMN claim_id TEXT")
        if "lease_expires_at" not in columns:
            conn.execute("ALTER TABLE run_queue ADD COLUMN lease_expires_at TEXT")
        conn.commit()


class DuplicateRunName(ValueError):
    pass


def create_run(run_name: str, status: str = "created", created_by: Optional[str] = None) -> int:
    created = utc_now()
    with get_conn() as conn:
        try:
            cur = conn.execute(
                """
                INSERT INTO runs (run_name, status, created_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_name, status, created_by, created, created),
            )
        except sqlite3.IntegrityError as exc:
            raise DuplicateRunName(f"A run named '{run_name}' already exists.") from exc
        conn.commit()
        return int(cur.lastrowid)


def update_run(run_id: int, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = utc_now()
    columns = ", ".join([f"{key} = ?" for key in fields.keys()])
    values = list(fields.values()) + [run_id]
    with get_conn() as conn:
        conn.execute(f"UPDATE runs SET {columns} WHERE id = ?", values)
        conn.commit()


TERMINAL_STATUSES = ("succeeded", "failed", "canceled", "error")


def update_run_unless_terminal(run_id: int, **fields: Any) -> bool:
    """Compare-and-set update: leaves runs that already finished untouched. Returns True if updated."""
    if not fields:
        return False
    fields["updated_at"] = utc_now()
    columns = ", ".join([f"{key} = ?" for key in fields.keys()])
    placeholders = ", ".join("?" for _ in TERMINAL_STATUSES)
    values = list(fields.values()) + [run_id, *TERMINAL_STATUSES]
    with get_conn() as conn:
        cur = conn.execute(
            f"UPDATE runs SET {columns} WHERE id = ? AND status NOT IN ({placeholders})",
            values,
        )
        conn.commit()
        return cur.rowcount > 0


def append_run_message(run_id: int, message: str, max_chars: int = 16000) -> None:
    if not message:
        return
    run = fetch_run(run_id)
    existing = str((run or {}).get("message") or "").strip()
    incoming = message.strip()
    if not incoming:
        return
    if incoming in existing:
        return
    if existing == incoming:
        return
    combined = f"{existing}\n\n{incoming}" if existing else incoming
    if len(combined) > max_chars:
        combined = combined[-max_chars:]
    update_run(run_id, message=combined)


def run_name_exists(run_name: str) -> bool:
    with get_conn() as conn:
        # A creation attempt that failed validation (status error, never submitted) does not hold the name.
        cur = conn.execute(
            "SELECT 1 FROM runs WHERE run_name = ? AND NOT (status = 'error' AND job_id IS NULL) LIMIT 1",
            (run_name,),
        )
        return cur.fetchone() is not None


def fetch_run_by_name(run_name: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_name = ? ORDER BY id LIMIT 1", (run_name,)).fetchone()
        return dict(row) if row else None


def fetch_run(run_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
        row = cur.fetchone()
    return dict(row) if row else None


def list_runs() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute("SELECT * FROM runs ORDER BY created_at DESC")
        rows = cur.fetchall()
    return [dict(row) for row in rows]


def enqueue_run(run_id: int, submit: bool = True) -> None:
    created = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO run_queue (run_id, state, submit, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (run_id, "queued", 1 if submit else 0, created, created),
        )
        conn.commit()


def next_queued_run() -> Optional[Dict[str, int]]:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT run_id, submit FROM run_queue WHERE state = ? ORDER BY created_at ASC LIMIT 1",
            ("queued",),
        )
        row = cur.fetchone()
    return {"run_id": int(row["run_id"]), "submit": int(row["submit"])} if row else None


def mark_run_running(run_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE run_queue SET state = ?, updated_at = ? WHERE run_id = ?",
            ("running", utc_now(), run_id),
        )
        conn.commit()


def remove_from_queue(run_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM run_queue WHERE run_id = ?", (run_id,))
        conn.commit()


def claim_next_run(lease_seconds: int) -> Optional[Dict[str, Any]]:
    now = utc_now()
    lease_until = (datetime.now(timezone.utc) + timedelta(seconds=max(lease_seconds, 30))).isoformat()
    claim_id = uuid.uuid4().hex
    with get_conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        # Runs that already finished (canceled while queued, or failed on a previous claim) must never
        # be handed out again; drop their queue rows instead.
        placeholders = ", ".join("?" for _ in TERMINAL_STATUSES)
        conn.execute(
            f"""
            DELETE FROM run_queue
            WHERE run_id IN (SELECT id FROM runs WHERE status IN ({placeholders}))
               OR run_id NOT IN (SELECT id FROM runs)
            """,
            TERMINAL_STATUSES,
        )
        cur = conn.execute(
            """
            SELECT run_id, submit
            FROM run_queue
            WHERE state = 'queued'
               OR (state = 'claimed' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?)
            ORDER BY created_at ASC
            LIMIT 1
            """,
            (now,),
        )
        row = cur.fetchone()
        if not row:
            conn.commit()
            return None
        run_id = int(row["run_id"])
        submit = int(row["submit"])
        conn.execute(
            """
            UPDATE run_queue
            SET state = 'claimed', claim_id = ?, lease_expires_at = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (claim_id, lease_until, now, run_id),
        )
        conn.commit()
        return {
            "run_id": run_id,
            "submit": submit,
            "claim_id": claim_id,
            "lease_expires_at": lease_until,
        }


def complete_claim(run_id: int, claim_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT claim_id FROM run_queue WHERE run_id = ? AND state = 'claimed'",
            (run_id,),
        )
        row = cur.fetchone()
        if not row or str(row["claim_id"] or "") != claim_id:
            return False
        conn.execute("DELETE FROM run_queue WHERE run_id = ?", (run_id,))
        conn.commit()
        return True


def release_claim(run_id: int, claim_id: str, state: str = "queued") -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT claim_id FROM run_queue WHERE run_id = ? AND state = 'claimed'",
            (run_id,),
        )
        row = cur.fetchone()
        if not row or str(row["claim_id"] or "") != claim_id:
            return False
        conn.execute(
            """
            UPDATE run_queue
            SET state = ?, claim_id = NULL, lease_expires_at = NULL, updated_at = ?
            WHERE run_id = ?
            """,
            (state, utc_now(), run_id),
        )
        conn.commit()
        return True


def fetch_queue_item(run_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute("SELECT * FROM run_queue WHERE run_id = ?", (run_id,))
        row = cur.fetchone()
    return dict(row) if row else None


def record_share_token(jti: str, run_id: int, created_by: str, expires_at: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO run_share_tokens (jti, run_id, created_by, created_at, expires_at, revoked_at)
            VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (jti, run_id, created_by, utc_now(), expires_at),
        )
        conn.commit()


def fetch_share_token(jti: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute("SELECT * FROM run_share_tokens WHERE jti = ?", (jti,))
        row = cur.fetchone()
    return dict(row) if row else None


def list_share_tokens(run_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT * FROM run_share_tokens WHERE run_id = ? ORDER BY created_at DESC",
            (run_id,),
        )
        rows = cur.fetchall()
    return [dict(row) for row in rows]


def revoke_share_token(jti: str, run_id: Optional[int] = None) -> bool:
    with get_conn() as conn:
        if run_id is None:
            cur = conn.execute(
                "UPDATE run_share_tokens SET revoked_at = ? WHERE jti = ? AND revoked_at IS NULL",
                (utc_now(), jti),
            )
        else:
            cur = conn.execute(
                "UPDATE run_share_tokens SET revoked_at = ? WHERE jti = ? AND run_id = ? AND revoked_at IS NULL",
                (utc_now(), jti, run_id),
            )
        conn.commit()
        return cur.rowcount > 0


def revoke_share_tokens_for_run(run_id: int) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE run_share_tokens SET revoked_at = ? WHERE run_id = ? AND revoked_at IS NULL",
            (utc_now(), run_id),
        )
        conn.commit()
        return int(cur.rowcount)
