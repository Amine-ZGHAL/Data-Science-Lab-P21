"""Persistent, timestamp-only API pacing shared by local processes.

The database contains no credentials, payloads, model names or responses. Each
method takes a short SQLite write transaction; callers wait outside this class.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sqlite3
import stat
import time

from .storage import HarnessError


_ERROR = "Cannot access the shared API request schedule. No request was sent."


def _number(value, *, positive=False):
    try:
        return (type(value) in (int, float) and math.isfinite(value)
                and (value > 0 if positive else value >= 0))
    except OverflowError:
        return False


class SharedRequestSchedule:
    """Reserve paced starts and share provider cooldowns across restarts.

    Construction is side-effect free. The first operation creates the private
    database lazily. A failed/corrupt/locked database never grants admission.
    """

    def __init__(self, path: Path, *, clock=time.time):
        if not callable(clock):
            raise ValueError("A shared request schedule requires a clock.")
        self.path = Path(path)
        self._clock = clock

    def _now(self):
        now = self._clock()
        if not _number(now):
            raise HarnessError(_ERROR)
        return float(now)

    @contextmanager
    def _transaction(self):
        connection = None
        fd = None
        try:
            # Open without following a final symlink, then enforce permissions
            # through the descriptor. SQLite journals inherit these permissions.
            if self.path.parent.is_symlink() or self.path.is_symlink():
                raise HarnessError(_ERROR)
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT
                         | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0), 0o600)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise HarnessError(_ERROR)
            os.fchmod(fd, 0o600)
            os.close(fd)
            fd = None
            connection = sqlite3.connect(self.path, timeout=5, isolation_level=None)
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""CREATE TABLE IF NOT EXISTS request_schedule (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                next_allowed REAL NOT NULL,
                cooldown_until REAL NOT NULL
            )""")
            connection.execute("INSERT OR IGNORE INTO request_schedule VALUES (1, 0, 0)")
            row = connection.execute(
                "SELECT next_allowed, cooldown_until FROM request_schedule WHERE singleton = 1"
            ).fetchone()
            if row is None or not all(_number(value) for value in row):
                raise HarnessError(_ERROR)
            yield connection, row, self._now()
            connection.execute("COMMIT")
        except (OSError, sqlite3.Error, ValueError, OverflowError):
            raise HarnessError(_ERROR) from None
        finally:
            if fd is not None:
                os.close(fd)
            if connection is not None:
                connection.close()

    def try_acquire(self, interval_seconds) -> float:
        """Reserve now and return zero, or return the wait without reserving."""
        if not _number(interval_seconds, positive=True):
            raise ValueError("The shared request interval must be finite and positive.")
        with self._transaction() as (connection, row, now):
            wait = max(0.0, max(row) - now)
            if wait:
                return wait
            next_allowed = now + float(interval_seconds)
            if not math.isfinite(next_allowed):
                raise HarnessError(_ERROR)
            connection.execute(
                "UPDATE request_schedule SET next_allowed = ? WHERE singleton = 1",
                (next_allowed,),
            )
        return 0.0

    def defer(self, seconds) -> None:
        """Extend, but never shorten, the shared provider cooldown."""
        if not _number(seconds):
            raise ValueError("The shared cooldown must be finite and nonnegative.")
        with self._transaction() as (connection, row, now):
            until = max(row[1], now + float(seconds))
            if not math.isfinite(until):
                raise HarnessError(_ERROR)
            connection.execute(
                "UPDATE request_schedule SET cooldown_until = ? WHERE singleton = 1",
                (until,),
            )

    def snapshot(self) -> dict:
        """Return only remaining pacing and cooldown durations."""
        with self._transaction() as (_, row, now):
            return {
                "retry_after_seconds": max(0.0, max(row) - now),
                "cooldown_seconds": max(0.0, row[1] - now),
            }
