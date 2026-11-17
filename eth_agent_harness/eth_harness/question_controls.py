"""Content-free, in-process controls for active question requests.

A stop cancels only the selected question's unfinished network calls. A restart
resumes those calls after every cancelled call has left its transport. Completed
work remains in its original worker, so answers, votes and logical retry counts
are not recreated. These controls do not impose network deadlines and do not
change saved-run formats. An in-progress local Python step can finish before its
next pause boundary; it is never replayed by this module.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import secrets
import threading

from .storage import HarnessError

_JOB = ContextVar("question_control_job", default=None)
_QUESTION = ContextVar("question_control_question", default=None)
_ATTEMPT = ContextVar("question_control_attempt", default=None)
_PHASES = frozenset({"solving", "formatting", "judging", "grading", "python"})


class _CancelledRequest(BaseException):
    """Internal signal, caught before solver/grader error classification."""


class _Attempt:
    def __init__(self, question, epoch):
        self.question = question
        self.epoch = epoch
        self.callbacks = set()


class _Question:
    def __init__(self, job_id, question_id, phase):
        self.job_id = job_id
        self.question_id = question_id
        self.phase = phase
        self.control_id = secrets.token_hex(16)
        self.condition = threading.Condition()
        self.epoch = 0
        self.revision = 0
        self.paused = False
        self.closed = False
        self.attempts = set()
        self.manual_restarts = 0
        self.interrupted_calls = 0

    def _old_attempts(self):
        return any(attempt.epoch != self.epoch for attempt in self.attempts)

    def _open(self):
        if self.closed:
            raise HarnessError("This question has finished. Refresh the active questions.")

    def _wait(self):
        self._open()
        while self.paused or self._old_attempts():
            self.condition.wait()
            self._open()

    def boundary(self):
        with self.condition:
            self._wait()

    def begin(self):
        with self.condition:
            self._wait()
            attempt = _Attempt(self, self.epoch)
            self.attempts.add(attempt)
            return attempt

    def check(self, attempt):
        with self.condition:
            if self.closed or attempt.epoch != self.epoch:
                raise _CancelledRequest()

    def end(self, attempt, *, accept=False):
        with self.condition:
            cancelled = self.closed or attempt.epoch != self.epoch
            self.attempts.discard(attempt)
            if cancelled:
                self.interrupted_calls += 1
            self.condition.notify_all()
            if accept and cancelled:
                raise _CancelledRequest()

    def finish(self, *, wait=True):
        # Linearize a successful question boundary against the next Stop. The
        # saved answer/vote remains owned by this worker while it is paused.
        with self.condition:
            if wait and not self.closed:
                self._wait()
            self.closed = True
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            if self.closed:
                state = "finished"
            elif self.paused:
                state = "stopping" if self.attempts else "stopped"
            else:
                state = "restarting" if self._old_attempts() else "running"
            return {"control_id": self.control_id, "question_id": self.question_id,
                    "phase": self.phase, "state": state, "revision": self.revision,
                    "manual_restarts": self.manual_restarts,
                    "interrupted_calls": self.interrupted_calls,
                    "active_calls": len(self.attempts)}

    def action(self, action, revision):
        with self.condition:
            self._open()
            if type(revision) is not int or revision != self.revision:
                raise HarnessError("This question changed. Refresh before trying again.")
            if action not in {"stop", "restart"}:
                raise HarnessError("Choose stop or restart for this question.")
            callbacks = []
            if action == "stop":
                if self.paused:
                    raise HarnessError("This question is already stopped or stopping.")
                self.paused = True
                self.epoch += 1
            else:
                # A restart after Stop uses the already-cancelled epoch. A
                # restart of a running question cancels that epoch first.
                if not self.paused:
                    self.epoch += 1
                self.paused = False
                self.manual_restarts += 1
            self.revision += 1
            for attempt in self.attempts:
                if attempt.epoch != self.epoch:
                    callbacks.extend(attempt.callbacks)
            self.condition.notify_all()
        # Never run socket shutdown or other callbacks while holding registry,
        # question, request-queue or UI locks.
        for callback in callbacks:
            _invoke(callback)
        return self.snapshot()


def _invoke(callback):
    try:
        callback()
    except Exception:
        # Cancellation callbacks must never expose transport details or bodies.
        pass


class QuestionControls:
    """Registry owned by one UI server; holds identifiers and state only."""

    def __init__(self):
        self._lock = threading.Lock()
        self._questions = {}

    def _enter(self, job_id, question_id, phase):
        if (not isinstance(question_id, str) or not question_id or len(question_id) > 256
                or any(ord(char) < 32 or ord(char) == 127 for char in question_id)
                or phase not in _PHASES):
            raise HarnessError("Invalid question control metadata.")
        question = _Question(job_id, question_id, phase)
        with self._lock:
            self._questions[(job_id, question.control_id)] = question
        return question

    def _leave(self, question):
        with self._lock:
            self._questions.pop((question.job_id, question.control_id), None)

    def snapshot(self, job_id):
        with self._lock:
            questions = [question for (job, _), question in self._questions.items() if job == job_id]
        return [snapshot for question in questions
                if (snapshot := question.snapshot())["state"] != "finished"]

    def action(self, job_id, control_id, action, revision):
        if not isinstance(control_id, str) or not isinstance(action, str):
            raise HarnessError("Invalid question control action.")
        with self._lock:
            question = self._questions.get((job_id, control_id))
        if question is None:
            raise HarnessError("This question has finished or changed. Refresh the active questions.")
        return question.action(action, revision)

    def close_job(self, job_id):
        with self._lock:
            questions = [self._questions.pop(key) for key in list(self._questions) if key[0] == job_id]
        for question in questions:
            with question.condition:
                question.closed = True
                callbacks = [callback for attempt in question.attempts for callback in attempt.callbacks]
                question.condition.notify_all()
            for callback in callbacks:
                _invoke(callback)


@contextmanager
def job_scope(registry, job_id):
    """Bind a UI job; copy its context explicitly when submitting workers."""
    job_token = _JOB.set((registry, job_id))
    question_token = _QUESTION.set(None)
    attempt_token = _ATTEMPT.set(None)
    try:
        yield
    finally:
        _ATTEMPT.reset(attempt_token)
        _QUESTION.reset(question_token)
        _JOB.reset(job_token)


@contextmanager
def question_scope(question_id, phase):
    job = _JOB.get()
    if job is None:
        yield
        return
    registry, job_id = job
    question = registry._enter(job_id, question_id, phase)
    token = _QUESTION.set(question)
    normal_exit = False
    try:
        yield
        normal_exit = True
    finally:
        try:
            question.finish(wait=normal_exit)
        finally:
            _QUESTION.reset(token)
            registry._leave(question)


def wait_if_paused():
    """Pause at a safe local boundary, preserving already completed work."""
    attempt = _ATTEMPT.get()
    if attempt is not None:
        attempt.question.check(attempt)
    else:
        question = _QUESTION.get()
        if question is not None:
            question.boundary()


def check_cancelled():
    attempt = _ATTEMPT.get()
    if attempt is not None:
        attempt.question.check(attempt)


def has_controlled_attempt():
    return _ATTEMPT.get() is not None


@contextmanager
def register_cancel(callback):
    """Register a nonblocking resource abort for this physical request only."""
    attempt = _ATTEMPT.get()
    if attempt is None:
        yield
        return
    question = attempt.question
    with question.condition:
        cancelled = question.closed or attempt.epoch != question.epoch
        if not cancelled:
            attempt.callbacks.add(callback)
    if cancelled:
        _invoke(callback)
        raise _CancelledRequest()
    try:
        yield
    finally:
        with question.condition:
            attempt.callbacks.discard(callback)


def controlled_call(operation):
    """Repeat only an explicitly interrupted request, after a user restart.

    A nested wrapper shares its outer attempt. A cancelled transport has fully
    unwound before the epoch barrier admits replacements, including sibling
    grading votes. Ordinary failures retain the existing error/retry policy.
    """
    question = _QUESTION.get()
    if question is None or _ATTEMPT.get() is not None:
        return operation()
    while True:
        attempt = question.begin()
        token = _ATTEMPT.set(attempt)
        ended = False
        try:
            try:
                result = operation()
            except BaseException:
                question.check(attempt)
                raise
            ended = True
            question.end(attempt, accept=True)
            return result
        except _CancelledRequest:
            pass
        finally:
            if not ended:
                question.end(attempt)
            _ATTEMPT.reset(token)
