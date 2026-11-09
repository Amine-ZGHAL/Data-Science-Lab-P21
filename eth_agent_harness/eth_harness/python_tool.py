"""Fresh, offline Python calculations behind a macOS OS sandbox.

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
import time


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
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class PythonTool:
    """Execute one self-contained calculation; no state survives the call."""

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
