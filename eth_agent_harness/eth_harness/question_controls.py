"""Content-free, in-process controls for active question requests.

A stop cancels only the selected question's unfinished network calls. A restart
resumes those calls after every cancelled call has left its transport. Completed
work remains in its original worker, so answers, votes and logical retry counts
are not recreated. These controls do not impose network deadlines and do not
change saved-run formats. An in-progress local Python step can finish before its
next pause boundary; it is never replayed by this module.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
import secrets
import threading
import time

from .storage import HarnessError

_JOB = ContextVar("question_control_job", default=None)
_QUESTION = ContextVar("question_control_question", default=None)
_ATTEMPT = ContextVar("question_control_attempt", default=None)
_GROUP = ContextVar("question_control_request_group", default=None)
_NETWORK_REQUEST = ContextVar("question_control_network_request", default=None)
_PHASES = frozenset({"solving", "formatting", "judging", "grading", "python"})
_TRANSPORT_PHASES = frozenset({"tls_setup", "connect", "send", "receive_headers", "read_body"})


class _CancelledRequest(BaseException):
    """Internal signal, caught before solver/grader error classification."""


class RequestGroupRestarted(BaseException):
    """An explicit Restart released a group with durable candidate answers.

    The selection owner joins all unfinished workers, then uses its saved
    answers outside this group. This is not a provider or logical attempt error.
    """


class _RequestGroup:
    """Owned terminal cancellation, independent of a user's resumable Stop."""

    def __init__(self):
        self._lock = threading.Lock()
        self._aborted = False
        self._callbacks = {}
        self._restart_recoverable = False
        self._restarted = False

    def check(self):
        with self._lock:
            if self._restarted:
                raise RequestGroupRestarted()
            if self._aborted:
                raise HarnessError("This request group was interrupted before it could finish.")

    def allow_restart_recovery(self):
        """Opt in only after the owner durably saved a usable candidate.

        Normal execution still waits for every candidate. Only a later explicit
        Restart stops this group's remaining requests without replaying them.
        """
        with self._lock:
            self._restart_recoverable = True

    def _recover_on_restart(self):
        # Called with the question condition held, before the epoch wakes any
        # waiter. Return callbacks for invocation after all question locks exit.
        with self._lock:
            if self._aborted or not self._restart_recoverable:
                return ()
            self._restarted = True
            self._aborted = True
            return tuple(self._callbacks.values())

    @contextmanager
    def register(self, callback):
        registration = object()
        with self._lock:
            aborted = self._aborted
            if not aborted:
                # Concurrent queue waiters can share the same bound wake method.
                # Each registration must outlive only its own resource scope.
                self._callbacks[registration] = callback
        if aborted:
            _invoke(callback)
            self.check()
        try:
            yield
        finally:
            with self._lock:
                self._callbacks.pop(registration, None)

    def abort(self):
        with self._lock:
            if self._aborted:
                return
            self._aborted = True
            callbacks = tuple(self._callbacks.values())
        for callback in callbacks:
            _invoke(callback)


def _check_group():
    group = _GROUP.get()
    if group is not None:
        group.check()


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
        self.request_groups = set()
        self.network_requests = {}

    def _old_attempts(self):
        return any(attempt.epoch != self.epoch for attempt in self.attempts)

    def _open(self):
        if self.closed:
            raise HarnessError("This question has finished. Refresh the active questions.")

    def _wait(self):
        self._open()
        group = _GROUP.get()
        # Register before checking/waiting: a group abort cannot be lost between
        # the flag check and Condition.wait, even while the user has paused us.
        def wake():
            with self.condition:
                self.condition.notify_all()
        with group.register(wake) if group is not None else nullcontext():
            _check_group()
            while self.paused or self._old_attempts():
                self.condition.wait()
                self._open()
                _check_group()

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
        _check_group()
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
                    "active_calls": len(self.attempts),
                    "network_requests": [request.snapshot() for request in self.network_requests.values()]}

    def action(self, action, revision, request_id=None):
        with self.condition:
            self._open()
            if type(revision) is not int or revision != self.revision:
                raise HarnessError("This question changed. Refresh before trying again.")
            if action not in {"stop", "restart", "accept_received"}:
                raise HarnessError("Choose a supported question action.")
            callbacks = []
            if action == "accept_received":
                request = self.network_requests.get(request_id)
                if (request is None or self.paused or self._old_attempts() or request.abort_read is None
                        or request.offer is None or not request.offer(choose=True)):
                    raise HarnessError("This solver request has no available answer text to accept. Refresh its status.")
                callbacks.append(request.abort_read)
                request.offer = None
            elif action == "stop":
                if self.paused:
                    raise HarnessError("This question is already stopped or stopping.")
                self.paused = True
                self.epoch += 1
            else:
                for group in self.request_groups:
                    callbacks.extend(group._recover_on_restart())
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


class _NetworkRequest:
    """Only clocks, an opaque ID, a fixed phase and a byte count; never content."""

    def __init__(self, question):
        self.question = question
        self.request_id = secrets.token_hex(16)
        self.started = self.last_activity = time.monotonic()
        self.started_at = self.last_activity_at = datetime.now(timezone.utc).isoformat()
        self.transport_phase = "tls_setup"
        self.received_bytes = 0
        self.abort_read = None
        self.offer = None

    def snapshot(self):
        now = time.monotonic()
        result = {"request_id": self.request_id,
                "started_at": self.started_at,
                "last_activity_at": self.last_activity_at,
                "elapsed_seconds": round(max(0.0, now - self.started), 3),
                "idle_seconds": round(max(0.0, now - self.last_activity), 3),
                "transport_phase": self.transport_phase,
                "received_bytes": self.received_bytes}
        if (self.offer is not None and not self.question.paused and not self.question._old_attempts()
                and self.offer(choose=False)):
            result["can_accept_received_answer"] = True
        return result


@contextmanager
def network_request_scope():
    """Expose one physical HTTP call; queue/backoff waits are outside this scope.

    This records no prompts, responses, model names, URLs or headers. It imposes
    no deadline and never causes cancellation or retry.
    """
    question = _QUESTION.get()
    if question is None:
        yield
        return
    request = _NetworkRequest(question)
    with question.condition:
        question.network_requests[request.request_id] = request
    token = _NETWORK_REQUEST.set(request)
    try:
        yield request
    finally:
        _NETWORK_REQUEST.reset(token)
        with question.condition:
            question.network_requests.pop(request.request_id, None)
            request.offer = request.abort_read = None


def offer_received_solver_answer(callback):
    """Expose an eligibility check and explicit acceptance only on this solver transport."""
    request = _NETWORK_REQUEST.get()
    if request is not None and request.abort_read is not None and request.question.phase == "solving":
        with request.question.condition:
            request.offer = callback


def record_network_activity(phase, *, received_bytes=0):
    """Record a completed transport step or incoming body fragment, safely."""
    if (not isinstance(phase, str) or phase not in _TRANSPORT_PHASES or type(received_bytes) is not int
            or received_bytes < 0):
        raise HarnessError("Invalid network activity metadata.")
    request = _NETWORK_REQUEST.get()
    if request is None:
        return
    with request.question.condition:
        request.transport_phase = phase
        request.last_activity = time.monotonic()
        request.last_activity_at = datetime.now(timezone.utc).isoformat()
        request.received_bytes += received_bytes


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

    def action(self, job_id, control_id, action, revision, *, request_id=None):
        if (not isinstance(control_id, str) or not isinstance(action, str)
                or (action == "accept_received") != (request_id is not None)
                or (request_id is not None and not isinstance(request_id, str))):
            raise HarnessError("Invalid question control action.")
        with self._lock:
            question = self._questions.get((job_id, control_id))
        if question is None:
            raise HarnessError("This question has finished or changed. Refresh the active questions.")
        return question.action(action, revision, request_id)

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
    group_token = _GROUP.set(None)
    request_token = _NETWORK_REQUEST.set(None)
    try:
        yield
    finally:
        _NETWORK_REQUEST.reset(request_token)
        _GROUP.reset(group_token)
        _ATTEMPT.reset(attempt_token)
        _QUESTION.reset(question_token)
        _JOB.reset(job_token)


@contextmanager
def request_group_scope():
    """Own concurrent requests; abort only this group on coordination failure.

    Copy this context into member workers. ``abort()`` is permanent, wakes parent
    question pauses and request-gate waits, and closes registered transports.
    It never resumes a stopped question or adds a UI control/timeout. The owner
    must still join its workers before leaving this scope.
    """
    parent = _GROUP.get()
    question = _QUESTION.get()
    group = _RequestGroup()
    if question is not None:
        with question.condition:
            question.request_groups.add(group)
    try:
        with parent.register(group.abort) if parent is not None else nullcontext():
            token = _GROUP.set(group)
            try:
                yield group
            except BaseException:
                group.abort()
                raise
            finally:
                _GROUP.reset(token)
    finally:
        if question is not None:
            with question.condition:
                question.request_groups.discard(group)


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
    _check_group()
    attempt = _ATTEMPT.get()
    if attempt is not None:
        attempt.question.check(attempt)
    else:
        question = _QUESTION.get()
        if question is not None:
            question.boundary()


def check_cancelled():
    _check_group()
    attempt = _ATTEMPT.get()
    if attempt is not None:
        attempt.question.check(attempt)


def has_controlled_attempt():
    return _ATTEMPT.get() is not None


@contextmanager
def register_cancel(callback):
    """Register a nonblocking resource abort for this physical request only."""
    group = _GROUP.get()
    with group.register(callback) if group is not None else nullcontext():
        with _register_question_cancel(callback):
            yield


@contextmanager
def _register_question_cancel(callback):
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
    _check_group()
    question = _QUESTION.get()
    if question is None or _ATTEMPT.get() is not None:
        try:
            result = operation()
        except BaseException:
            _check_group()
            raise
        _check_group()
        return result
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
            _check_group()
            ended = True
            question.end(attempt, accept=True)
            return result
        except _CancelledRequest:
            pass
        finally:
            if not ended:
                question.end(attempt)
            _ATTEMPT.reset(token)
