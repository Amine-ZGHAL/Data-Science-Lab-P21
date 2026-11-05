"""Synthetic isolated tests; no live credentials, inputs or API requests."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
import multiprocessing
from pathlib import Path
import sqlite3
import stat
from tempfile import TemporaryDirectory
import unittest

from eth_harness.shared_request_schedule import SharedRequestSchedule
from eth_harness.storage import HarnessError


def _process_acquire(path):
    # The same invented instant ensures exactly one process may reserve a slot.
    return SharedRequestSchedule(Path(path), clock=lambda: 1000.0).try_acquire(6.5)


class SharedRequestScheduleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "private" / "schedule.sqlite3"
        self.now = 1000.0
        self.schedule = SharedRequestSchedule(self.path, clock=lambda: self.now)

    def test_constructor_does_not_touch_filesystem(self):
        self.assertFalse(self.path.parent.exists())
        self.assertFalse(self.path.exists())

    def test_paced_reservations_survive_new_instances(self):
        self.assertEqual(self.schedule.try_acquire(6.5), 0)
        other = SharedRequestSchedule(self.path, clock=lambda: self.now)
        self.assertEqual(other.try_acquire(6.5), 6.5)
        self.now += 2
        self.assertEqual(other.try_acquire(6.5), 4.5)
        # A waiting attempt must not extend or consume the next slot.
        self.now += 4.5
        self.assertEqual(other.try_acquire(6.5), 0)
        self.assertEqual(self.schedule.snapshot(), {
            "retry_after_seconds": 6.5, "cooldown_seconds": 0.0,
        })

    def test_cooldown_is_shared_and_only_extends(self):
        self.schedule.try_acquire(6.5)
        other = SharedRequestSchedule(self.path, clock=lambda: self.now)
        self.schedule.defer(60)
        self.now += 10
        other.defer(2)
        self.assertEqual(self.schedule.snapshot(), {
            "retry_after_seconds": 50.0, "cooldown_seconds": 50.0,
        })
        self.assertEqual(other.try_acquire(6.5), 50)
        other.defer(90)
        self.assertEqual(self.schedule.try_acquire(6.5), 90)
        self.now += 90
        self.assertEqual(self.schedule.try_acquire(6.5), 0)

    def test_zero_cooldown_does_not_shorten_pacing(self):
        self.schedule.try_acquire(6.5)
        self.schedule.defer(0)
        self.assertEqual(self.schedule.try_acquire(6.5), 6.5)

    def test_database_and_created_directory_are_private(self):
        self.schedule.try_acquire(6.5)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode), 0o700)
        self.path.chmod(0o644)
        self.schedule.snapshot()
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_state_contains_only_schedule_timestamps(self):
        self.schedule.try_acquire(6.5)
        self.schedule.defer(60)
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute(
                "SELECT * FROM request_schedule"
            ).fetchall(), [(1, 1006.5, 1060.0)])
            self.assertEqual(connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall(), [("request_schedule",)])

    def test_thread_contention_reserves_once(self):
        with ThreadPoolExecutor(max_workers=12) as executor:
            waits = list(executor.map(lambda _: self.schedule.try_acquire(6.5), range(24)))
        self.assertEqual(waits.count(0), 1)
        self.assertEqual(waits.count(6.5), 23)

    def test_process_contention_reserves_once(self):
        with ProcessPoolExecutor(max_workers=4,
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            waits = list(executor.map(_process_acquire, [str(self.path)] * 12))
        self.assertEqual(waits.count(0), 1)
        self.assertEqual(waits.count(6.5), 11)

    def test_invalid_inputs_and_clock_are_rejected(self):
        for value in (0, -1, True, "6.5", None, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.schedule.try_acquire(value)
        for value in (-1, True, "5", None, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.schedule.defer(value)
        for value in (-1, True, "5", None, float("nan"), float("inf")):
            bad = SharedRequestSchedule(self.path, clock=lambda: value)
            with self.subTest(clock=value), self.assertRaises(HarnessError):
                bad.try_acquire(6.5)

    def test_corrupt_state_fails_closed_without_leaking_data(self):
        self.path.parent.mkdir()
        self.path.write_text("synthetic private marker: not a database")
        for method in (lambda: self.schedule.try_acquire(6.5),
                       lambda: self.schedule.defer(60), self.schedule.snapshot):
            with self.assertRaisesRegex(HarnessError, "shared API request schedule") as caught:
                method()
            self.assertNotIn("synthetic private marker", str(caught.exception))
            self.assertNotIn(str(self.path), str(caught.exception))

    def test_invalid_stored_timestamps_fail_closed(self):
        self.schedule.try_acquire(6.5)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("UPDATE request_schedule SET cooldown_until = ?", ("invalid",))
            connection.commit()
        with self.assertRaises(HarnessError):
            self.schedule.try_acquire(6.5)

    def test_symlink_database_is_rejected(self):
        self.path.parent.mkdir()
        target = Path(self.temporary.name) / "untouched"
        target.write_text("synthetic marker")
        self.path.symlink_to(target)
        with self.assertRaises(HarnessError):
            self.schedule.try_acquire(6.5)
        self.assertEqual(target.read_text(), "synthetic marker")

    def test_symlink_parent_is_rejected(self):
        target = Path(self.temporary.name) / "untouched"
        target.mkdir()
        self.path.parent.symlink_to(target, target_is_directory=True)
        with self.assertRaises(HarnessError):
            self.schedule.try_acquire(6.5)
        self.assertFalse((target / self.path.name).exists())


if __name__ == "__main__":
    unittest.main()
