"""Offline Python calculations and persistent sessions in a macOS OS sandbox.

This is deliberately separate from the prototype expression calculator. There is
no unsandboxed fallback: hosts without the required macOS facilities return
``unavailable``. The child receives no inherited environment or application
paths. Its only readable user-owned files are its interpreter's standard library,
NumPy, SymPy and mpmath, and the supplied code. Other site-packages are excluded.

macOS does not implement a usable RLIMIT_AS for these interpreters. Resident
memory is therefore watched by the parent, rather than promising an instantaneous
kernel memory ceiling. Network/filesystem/process restrictions are OS enforced.
"""

from __future__ import annotations

from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid


_READY = b"\x1eETH_PYTHON_READY\x1e\n"
_MAX_CODE_BYTES = 128 * 1024
_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024
_SCIENTIFIC_PACKAGES = ("numpy", "sympy", "mpmath")
_RUNNER = """
import math, os, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[2]), int(sys.argv[2])))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
# This directory contains only links to the explicitly permitted packages.
# Keep -I -S: never add the host site-packages directory or execute .pth files.
sys.path.append(sys.argv[3])
with open(sys.argv[1], 'r', encoding='utf-8') as source_file:
    source = source_file.read()
os.write(2, b'\\x1eETH_PYTHON_READY\\x1e\\n')
scope = {'__name__': '__main__', '__file__': '<python-tool>'}
exec(compile(source, '<python-tool>', 'exec'), scope, scope)
"""

# No Jupyter server or socket is required: a session retains one Python namespace
# and communicates over inherited pipes. The OS policy is identical to a one-shot
# calculation. The parent enforces each cell's wall clock and continuously watches
# memory, including while the solver is waiting for its next model response.
_SESSION_RUNNER = r"""
import ast, io, json, os, resource, sys, threading, traceback
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
sys.path.append(sys.argv[1])
requests = sys.stdin
output, errors = sys.stdout, sys.stderr
sys.stdin = io.StringIO('')
scope = {'__name__': '__main__', '__file__': '<python-tool>'}
os.write(2, b'\x1eETH_PYTHON_READY\x1e\n')
for request_line in requests:
    request = json.loads(request_line)
    marker = request['marker'].encode('ascii')
    status = b'ok'
    sys.stdout, sys.stderr = output, errors
    try:
        tree = ast.parse(request['code'], filename='<python-tool>', mode='exec')
        final = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, '<python-tool>', 'exec'), scope, scope)
        if final is not None:
            value = eval(compile(ast.Expression(final.value), '<python-tool>', 'eval'), scope, scope)
            if value is not None:
                scope['_'] = value
                print(repr(value), file=output)
    except BaseException:
        status = b'error'
        traceback.print_exc(file=errors)
    sys.stdout, sys.stderr = output, errors
    if len(threading.enumerate()) != 1:
        errors.write('Background Python threads cannot survive a cell.\n')
        status = b'lost'
    output.flush()
    errors.flush()
    boundary = marker + status + b'\x1e\n'
    os.write(1, boundary)
    os.write(2, boundary)
    if status == b'lost':
        os._exit(0)
"""


def _quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _scientific_packages() -> dict[str, str]:
    """Locate installed dependencies without importing them or processing .pth files."""
    packages = {}
    for name in _SCIENTIFIC_PACKAGES:
        distribution = metadata.distribution(name)
        package = Path(distribution.locate_file(name)).resolve(strict=True)
        if not package.is_dir() or not (package / "__init__.py").is_file():
            raise ValueError("The required scientific package is unavailable.")
        packages[name] = str(package)
        # Some NumPy wheels keep their native libraries beside the package;
        # others keep .dylibs inside it or use system Accelerate libraries.
        if name == "numpy":
            libraries = Path(distribution.locate_file("numpy.libs"))
            if libraries.exists():
                libraries = libraries.resolve(strict=True)
                if not libraries.is_dir():
                    raise ValueError("The NumPy native libraries are unavailable.")
                packages["numpy.libs"] = str(libraries)
    return packages


def _sandbox_profile(interpreter: str, standard_library: str, scratch: str,
                     package_paths: tuple[str, ...] = ()) -> str:
    """Allow only runtime files and one synthetic, read-only working directory."""
    library_root = str(Path(standard_library).parent)
    dylibs = "^" + re.escape(library_root) + r"/[^/]+\.dylib$"
    return "\n".join([
        "(version 1)",
        "(deny default)",
        # Some process-introspection operations are permitted by macOS despite
        # deny-default. An explicit denial is essential: kern.procargs2 exposes
        # other same-user processes' arguments and environment through sysctl.
        "(deny process-info*)",
        "(deny sysctl*)",
        "(deny network*)",
        "(deny mach*)",
        "(deny process-fork)",
        "(deny signal)",
        # dyld opens the root directory itself during interpreter startup.
        f"(allow file-read* (literal \"/\") (literal {_quote(interpreter)})",
        "  (subpath \"/System/Library\") (subpath \"/usr/lib\")",
        f"  (subpath {_quote(standard_library)}) (regex {_quote(dylibs)})",
        f"  (subpath {_quote(scratch)}))",
        f"(deny file-read* (subpath {_quote(standard_library + '/site-packages')})",
        f"  (subpath {_quote(standard_library + '/dist-packages')}))",
        # Only these package trees, never their enclosing site-packages, become
        # readable. The kernel still denies reads through any escaping symlink.
        *[f"(allow file-read* (subpath {_quote(path)}))" for path in package_paths],
        # NumPy/ctypes use uname during import. Permit only OS identity queries;
        # process arguments, environments and other sysctls remain inaccessible.
        '(allow sysctl-read (sysctl-name "kern.ostype") (sysctl-name "kern.hostname")',
        '  (sysctl-name "kern.osrelease") (sysctl-name "kern.version") (sysctl-name "hw.machine"))',
        f"(allow process-exec (literal {_quote(interpreter)}))",
        "(allow file-read* file-write* (literal \"/dev/null\"))",
    ])


def _resident_bytes(pid: int) -> int | None:
    """Read only the child's RSS, never its arguments, environment or files."""
    try:
        result = subprocess.run(
            ["/bin/ps", "-o", "rss=", "-p", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "LANG": "C"},
            timeout=0.5,
            check=False,
        )
        return int(result.stdout.strip()) * 1024 if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _kill(child: subprocess.Popen) -> None:
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS can report EPERM for a group whose final process is already
        # exiting. Reap that child, or target the owned child PID directly.
        if child.poll() is None:
            try:
                child.kill()
            except ProcessLookupError:
                pass
            except PermissionError:
                child.wait(timeout=1)


class PythonTool:
    """Offer legacy one-shot calculations and separately owned persistent sessions."""

    def __init__(self, timeout_seconds: float = 10, max_output_bytes: int = 16384):
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise ValueError("timeout_seconds must be a number")
        if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be greater than zero and at most 60")
        if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int):
            raise ValueError("max_output_bytes must be an integer")
        if not 1 <= max_output_bytes <= 1024 * 1024:
            raise ValueError("max_output_bytes must be between 1 and 1048576")
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_bytes = max_output_bytes

    def session(self):
        """Create an isolated, lazy session; use it as a context manager.

        No state is shared between sessions, including sessions created by the
        same tool. ``execute`` below intentionally retains its one-shot behavior
        for saved legacy runs and availability probes.
        """
        return _PythonSession(self.timeout_seconds, self.max_output_bytes)

    def check_available(self) -> dict:
        """Probe isolation with synthetic code before credentials or inference."""
        return self.execute(
            "import numpy as np\nimport sympy as sp\n"
            "assert np.linalg.solve([[2.0]], [4.0]).tolist() == [2.0]\n"
            "x = sp.Symbol('x')\nassert sp.diff(x**2, x) == 2*x")

    def execute(self, code: str) -> dict:
        started = time.monotonic()

        def result(status: str, stdout: str = "", stderr: str = "", truncated: bool = False):
            # Decoding arbitrary byte output can expand replacement characters;
            # bound the final UTF-8 payload as well as the captured raw bytes.
            stdout_bytes = stdout.encode("utf-8", errors="replace")
            stderr_bytes = stderr.encode("utf-8", errors="replace")
            if len(stdout_bytes) + len(stderr_bytes) > self.max_output_bytes:
                stdout = stdout_bytes[:self.max_output_bytes].decode("utf-8", errors="ignore")
                remaining = self.max_output_bytes - len(stdout.encode("utf-8"))
                stderr = stderr_bytes[:remaining].decode("utf-8", errors="ignore")
                truncated = True
            return {
                "status": status,
                "stdout": stdout,
                "stderr": stderr,
                "truncated": truncated,
                "elapsed_seconds": round(time.monotonic() - started, 6),
            }

        if not isinstance(code, str):
            return result("error", stderr="Python code must be text.")
        try:
            encoded = code.encode("utf-8")
        except UnicodeEncodeError:
            return result("error", stderr="Python code must contain valid Unicode text.")
        if len(encoded) > _MAX_CODE_BYTES:
            return result("error", stderr="Python code exceeds the 128 KiB limit.")
        if sys.platform != "darwin" or not os.access("/usr/bin/sandbox-exec", os.X_OK) or not os.access("/bin/ps", os.X_OK):
            return result("unavailable", stderr="Isolated Python execution requires macOS sandbox-exec and ps.")

        interpreter = os.path.realpath(sys.executable)
        standard_library = os.path.realpath(sysconfig.get_path("stdlib"))
        try:
            packages = _scientific_packages()
        except (metadata.PackageNotFoundError, OSError, ValueError):
            return result("unavailable", stderr="The isolated Python tool requires installed NumPy, SymPy and mpmath.")
        with tempfile.TemporaryDirectory(prefix="eth-python-") as temporary:
            scratch = os.path.realpath(temporary)
            source = Path(scratch) / "calculation.py"
            source.write_bytes(encoded)
            imports = Path(scratch) / "packages"
            imports.mkdir()
            for name, path in packages.items():
                (imports / name).symlink_to(path, target_is_directory=True)
            profile = _sandbox_profile(interpreter, standard_library, scratch, tuple(packages.values()))
            environment = {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "LANG": "C.UTF-8",
                           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
            try:
                child = subprocess.Popen(
                    ["/usr/bin/sandbox-exec", "-p", profile, interpreter,
                     "-I", "-S", "-B", "-u", "-c", _RUNNER, str(source),
                     str(max(1, math.ceil(self.timeout_seconds))), str(imports)],
                    cwd=scratch,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    close_fds=True,
                    start_new_session=True,
                )
            except OSError:
                return result("unavailable", stderr="Could not start isolated Python execution.")

            outputs = {"stdout": bytearray(), "stderr": bytearray()}
            retained = 0
            truncated = False
            ready = False
            startup = bytearray()
            failure: str | None = None
            next_memory_check = time.monotonic()
            deadline = started + self.timeout_seconds
            selector = selectors.DefaultSelector()
            selector.register(child.stdout, selectors.EVENT_READ, "stdout")
            selector.register(child.stderr, selectors.EVENT_READ, "stderr")
            try:
                while selector.get_map() or child.poll() is None:
                    now = time.monotonic()
                    if child.poll() is None:
                        if now >= deadline:
                            failure = "timeout"
                            _kill(child)
                        elif now >= next_memory_check:
                            resident = _resident_bytes(child.pid)
                            next_memory_check = time.monotonic() + 0.1
                            if resident is None and child.poll() is None:
                                failure = "unavailable"
                                _kill(child)
                            elif resident is not None and resident > _MEMORY_LIMIT_BYTES:
                                failure = "memory"
                                _kill(child)
                    for key, _ in selector.select(timeout=0.05):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        if key.data == "stderr" and not ready:
                            startup.extend(chunk)
                            if len(startup) < len(_READY) and _READY.startswith(startup):
                                continue
                            if startup.startswith(_READY):
                                ready = True
                                chunk = bytes(startup[len(_READY):])
                                startup.clear()
                            else:
                                # Startup diagnostics are not returned; they can
                                # disclose local runtime installation paths.
                                failure = "unavailable"
                                _kill(child)
                                startup.clear()
                                continue
                        keep = min(len(chunk), self.max_output_bytes - retained)
                        outputs[key.data].extend(chunk[:keep])
                        retained += keep
                        truncated = truncated or keep < len(chunk)
                returncode = child.wait(timeout=1)
            finally:
                selector.close()
                if child.poll() is None:
                    _kill(child)
                    child.wait(timeout=1)
                child.stdout.close()
                child.stderr.close()

            stdout = outputs["stdout"].decode("utf-8", errors="replace")
            stderr = outputs["stderr"].decode("utf-8", errors="replace")
            if failure == "timeout" or returncode == -signal.SIGXCPU:
                return result("timeout", stdout, stderr, truncated)
            if failure == "memory":
                return result("error", stdout, "Python resident-memory budget exceeded.", truncated)
            if failure == "unavailable" or not ready:
                return result("unavailable", stderr="Python isolation or resource monitoring could not be established.")
            return result("ok" if returncode == 0 else "error", stdout, stderr, truncated)


class _PythonSession:
    """One persistent interpreter, owned by exactly one solving attempt.

    This is process isolation, not a Python object sandbox. Code can damage its
    own interpreter; that ends the session rather than silently replaying cells
    or rebuilding state. Output and memory are bounded by the parent process.
    """

    def __init__(self, timeout_seconds, max_output_bytes):
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self._child = None
        self._temporary = None
        self._monitor = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._deadline = None
        self._failure = None
        self._closed = False
        self._ready = False
        self._paused = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The Python session is already closed.")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Idempotently stop the interpreter, watchdog and temporary directory."""
        with self._lock:
            self._closed = True
            self._stop.set()
            if self._child is not None:
                if self._child.poll() is None:
                    _kill(self._child)
                self._child.wait(timeout=2)
            if self._monitor is not None and self._monitor.ident is not None:
                self._monitor.join(timeout=2)
            if self._child is not None:
                for stream in (self._child.stdin, self._child.stdout, self._child.stderr):
                    if stream is not None:
                        stream.close()
            if self._temporary is not None:
                self._temporary.cleanup()
                self._temporary = None

    def _fail(self, status, message, expected_deadline=None):
        with self._state_lock:
            if expected_deadline is not None and self._deadline != expected_deadline:
                return
            if self._failure is None:
                self._failure = (status, message)
                _kill(self._child)

    def _watch(self):
        """Keep enforcing resident memory while no cell is running, too."""
        while not self._stop.wait(0.05):
            if self._child.poll() is not None:
                return
            deadline = self._deadline
            if deadline is not None and time.monotonic() >= deadline:
                self._fail("timeout", "Python execution timed out.", expected_deadline=deadline)
                if self._failure is not None:
                    return
            resident = _resident_bytes(self._child.pid)
            if resident is None and self._child.poll() is None:
                self._fail("unavailable", "Python resource monitoring failed.")
                return
            if resident is not None and resident > _MEMORY_LIMIT_BYTES:
                self._fail("error", "Python resident-memory budget exceeded.")
                return
            # Idle output cannot be attributed to a later cell. Python threads
            # are rejected by the runner; this also catches native late writes.
            if self._lock.acquire(blocking=False):
                try:
                    if self._deadline is None and self._child.poll() is None:
                        selector = selectors.DefaultSelector()
                        try:
                            selector.register(self._child.stdout, selectors.EVENT_READ)
                            selector.register(self._child.stderr, selectors.EVENT_READ)
                            if selector.select(timeout=0):
                                self._fail("error", "Python produced output outside a running cell.")
                                return
                        finally:
                            selector.close()
                finally:
                    self._lock.release()

    def _start(self):
        if sys.platform != "darwin" or not os.access("/usr/bin/sandbox-exec", os.X_OK) or not os.access("/bin/ps", os.X_OK):
            return "Isolated Python execution requires macOS sandbox-exec and ps."
        try:
            packages = _scientific_packages()
        except (metadata.PackageNotFoundError, OSError, ValueError):
            return "The isolated Python tool requires installed NumPy, SymPy and mpmath."
        interpreter = os.path.realpath(sys.executable)
        standard_library = os.path.realpath(sysconfig.get_path("stdlib"))
        self._temporary = tempfile.TemporaryDirectory(prefix="eth-python-session-")
        scratch = os.path.realpath(self._temporary.name)
        try:
            imports = Path(scratch) / "packages"
            imports.mkdir()
            for name, path in packages.items():
                (imports / name).symlink_to(path, target_is_directory=True)
            profile = _sandbox_profile(interpreter, standard_library, scratch, tuple(packages.values()))
            self._child = subprocess.Popen(
                ["/usr/bin/sandbox-exec", "-p", profile, interpreter,
                 "-I", "-S", "-B", "-u", "-c", _SESSION_RUNNER, str(imports)],
                cwd=scratch,
                env={"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "LANG": "C.UTF-8",
                     "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                close_fds=True, start_new_session=True,
            )
            os.set_blocking(self._child.stdin.fileno(), False)
            self._monitor = threading.Thread(target=self._watch, name="eth-python-session-watch", daemon=True)
            self._monitor.start()
        except OSError:
            self.close()
            return "Could not start isolated Python execution."
        return None

    def _result(self, started, status, stdout="", stderr="", truncated=False):
        # Bound decoded output as well: replacement characters can expand bytes.
        out = stdout.encode("utf-8", errors="replace")
        err = stderr.encode("utf-8", errors="replace")
        if len(out) + len(err) > self.max_output_bytes:
            stdout = out[:self.max_output_bytes].decode("utf-8", errors="ignore")
            available = self.max_output_bytes - len(stdout.encode("utf-8"))
            stderr = err[:available].decode("utf-8", errors="ignore")
            truncated = True
        return {"status": status, "stdout": stdout, "stderr": stderr,
                "truncated": truncated, "elapsed_seconds": round(time.monotonic() - started, 6)}

    def execute(self, code):
        with self._lock:
            started = time.monotonic()
            if self._closed:
                return self._result(started, "unavailable", stderr="The Python session is closed; its state is lost.")
            if not isinstance(code, str):
                return self._result(started, "error", stderr="Python code must be text.")
            try:
                encoded = code.encode("utf-8")
            except UnicodeEncodeError:
                return self._result(started, "error", stderr="Python code must contain valid Unicode text.")
            if len(encoded) > _MAX_CODE_BYTES:
                return self._result(started, "error", stderr="Python code exceeds the 128 KiB limit.")
            if self._child is not None:
                # Check the streams before dispatch, without consuming any late
                # bytes as this cell's output.
                selector = selectors.DefaultSelector()
                try:
                    selector.register(self._child.stdout, selectors.EVENT_READ)
                    selector.register(self._child.stderr, selectors.EVENT_READ)
                    if self._child.poll() is not None or selector.select(timeout=0):
                        self._fail("unavailable", "The Python session stopped or produced unexpected output.")
                finally:
                    selector.close()
                if self._failure is not None:
                    status, reason = self._failure
                    self.close()
                    return self._result(started, status, stderr=reason + " The session is closed; its state is lost.")
            try:
                with self._state_lock:
                    self._deadline = started + self.timeout_seconds
                if self._child is None:
                    error = self._start()
                    if error is not None:
                        self.close()
                        return self._result(started, "unavailable", stderr=error)
                elif self._paused:
                    os.kill(self._child.pid, signal.SIGCONT)
                    self._paused = False
                return self._execute_cell(code, started)
            except BaseException:
                self.close()
                raise

    def _execute_cell(self, code, started):
        marker = ("\x1eETH_PYTHON_CELL_" + uuid.uuid4().hex + "|").encode("ascii")
        payload = json.dumps({"code": code, "marker": marker.decode("ascii")}, ensure_ascii=True).encode("ascii") + b"\n"
        sent = 0
        outputs = {"stdout": bytearray(), "stderr": bytearray()}
        pending = {"stdout": bytearray(), "stderr": bytearray()}
        completed = {}
        retained = 0
        truncated = False
        startup = bytearray()

        def capture(stream, chunk):
            nonlocal retained, truncated
            keep = min(len(chunk), self.max_output_bytes - retained)
            outputs[stream].extend(chunk[:keep])
            retained += keep
            truncated = truncated or keep < len(chunk)

        selector = selectors.DefaultSelector()
        selector.register(self._child.stdin, selectors.EVENT_WRITE, "stdin")
        selector.register(self._child.stdout, selectors.EVENT_READ, "stdout")
        selector.register(self._child.stderr, selectors.EVENT_READ, "stderr")
        try:
            while len(completed) != 2:
                if self._failure is not None:
                    break
                if time.monotonic() >= self._deadline:
                    self._fail("timeout", "Python execution timed out.")
                    break
                for key, _ in selector.select(timeout=0.05):
                    stream = key.data
                    if stream == "stdin":
                        try:
                            sent += os.write(key.fileobj.fileno(), payload[sent:sent + 65536])
                        except BlockingIOError:
                            continue
                        except OSError:
                            self._fail("error", "The Python interpreter stopped.")
                            break
                        if sent == len(payload):
                            selector.unregister(key.fileobj)
                        continue
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        self._fail("error" if self._ready else "unavailable", "The Python interpreter stopped.")
                        break
                    if stream == "stderr" and not self._ready:
                        startup.extend(chunk)
                        if len(startup) < len(_READY) and _READY.startswith(startup):
                            continue
                        if not startup.startswith(_READY):
                            self._fail("unavailable", "Python isolation could not be established.")
                            break
                        self._ready = True
                        chunk = bytes(startup[len(_READY):])
                        startup.clear()
                    pending[stream].extend(chunk)
                    boundary = pending[stream].find(marker)
                    if boundary < 0:
                        safe_length = max(0, len(pending[stream]) - len(marker) + 1)
                        capture(stream, pending[stream][:safe_length])
                        del pending[stream][:safe_length]
                        continue
                    capture(stream, pending[stream][:boundary])
                    del pending[stream][:boundary]
                    end = pending[stream].find(b"\x1e\n", len(marker))
                    if end < 0:
                        if len(pending[stream]) > len(marker) + 16:
                            self._fail("error", "Invalid Python session response.")
                        continue
                    status = bytes(pending[stream][len(marker):end])
                    if status not in (b"ok", b"error", b"lost") or len(pending[stream]) != end + 2:
                        self._fail("error", "Invalid Python session response or late output.")
                        break
                    completed[stream] = status
                    pending[stream].clear()
                    selector.unregister(key.fileobj)
                if self._child.poll() is not None and len(completed) != 2:
                    # Drain already-readable completion markers on the next
                    # iteration; an EOF then classifies a dead interpreter.
                    continue
        finally:
            selector.close()
        if len(completed) == 2 and len(set(completed.values())) != 1:
            self._fail("error", "Inconsistent Python session response.")
        if completed.get("stdout") == b"lost":
            self._fail("error", "Background activity invalidated the Python session.")
        if self._failure is None:
            # Freeze every thread between cells, including native-library or
            # deliberately background activity. Memory/state survives, but no
            # computation can continue through a long model/network wait. The
            # next execute arms its deadline before resuming this process.
            try:
                with self._state_lock:
                    os.kill(self._child.pid, signal.SIGSTOP)
                    self._paused = True
                    self._deadline = None
            except (ProcessLookupError, PermissionError):
                self._fail("error", "The Python interpreter could not be paused safely.")
        stdout = outputs["stdout"].decode("utf-8", errors="replace")
        stderr = outputs["stderr"].decode("utf-8", errors="replace")
        if self._failure is not None:
            status, reason = self._failure
            self.close()
            # Preserve the fixed lifecycle explanation even after large output.
            message = reason + " The session is closed; all Python state is lost."
            room = max(0, self.max_output_bytes - len(message.encode("utf-8")))
            stdout = stdout.encode("utf-8")[:room].decode("utf-8", errors="ignore")
            return self._result(started, status, stdout, message, truncated)
        return self._result(started, completed["stdout"].decode("ascii"), stdout, stderr, truncated)
