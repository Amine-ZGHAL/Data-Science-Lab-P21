"""Synthetic calculations and local isolation tests; no app inputs or credentials."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from unittest import mock

from eth_harness.python_tool import PythonTool, _sandbox_profile


class PythonToolConfigurationTests(unittest.TestCase):
    def test_invalid_budgets_are_rejected(self):
        for value in [0, -1, 61, float("inf"), float("nan"), True, "10"]:
            with self.subTest(timeout=value), self.assertRaises(ValueError):
                PythonTool(timeout_seconds=value)
        for value in [0, -1, 1048577, 1.5, True]:
            with self.subTest(output=value), self.assertRaises(ValueError):
                PythonTool(max_output_bytes=value)

    def test_unavailable_platform_never_launches_any_subprocess(self):
        with mock.patch("eth_harness.python_tool.sys.platform", "linux"), mock.patch("eth_harness.python_tool.subprocess.Popen") as launch:
            result = PythonTool().check_available()
        self.assertEqual(result["status"], "unavailable")
        launch.assert_not_called()

    def test_missing_sandbox_never_falls_back(self):
        with mock.patch("eth_harness.python_tool.sys.platform", "darwin"), mock.patch("eth_harness.python_tool.os.access", return_value=False), mock.patch("eth_harness.python_tool.subprocess.Popen") as launch:
            result = PythonTool().execute("print(1)")
        self.assertEqual(result["status"], "unavailable")
        launch.assert_not_called()

    def test_code_validation_happens_before_process_launch(self):
        with mock.patch("eth_harness.python_tool.subprocess.Popen") as launch:
            for code in [None, b"pass", "x" * (128 * 1024 + 1), "\ud800"]:
                with self.subTest(code_type=type(code).__name__):
                    self.assertEqual(PythonTool().execute(code)["status"], "error")
        launch.assert_not_called()

    def test_profile_denies_default_and_unlisted_third_party_packages(self):
        profile = _sandbox_profile("/runtime/bin/python", "/runtime/lib/python3.13", "/tmp/synthetic")
        self.assertIn("(deny default)", profile)
        self.assertIn("(deny process-info*)", profile)
        self.assertIn("(deny sysctl*)", profile)
        self.assertIn('(deny file-read* (subpath "/runtime/lib/python3.13/site-packages")', profile)
        self.assertNotIn("allow network", profile)
        self.assertNotIn("allow process-fork", profile)
        self.assertNotIn("(allow sysctl-read)", profile)
        self.assertNotIn('sysctl-name "kern.procargs2"', profile)
        self.assertNotIn('(allow file-read*)', profile)

    def test_missing_scientific_dependency_fails_closed_before_launch(self):
        from importlib.metadata import PackageNotFoundError
        with mock.patch("eth_harness.python_tool.sys.platform", "darwin"), \
                mock.patch("eth_harness.python_tool.os.access", return_value=True), \
                mock.patch("eth_harness.python_tool._scientific_packages", side_effect=PackageNotFoundError("sympy")), \
                mock.patch("eth_harness.python_tool.subprocess.Popen") as launch:
            result = PythonTool().check_available()
        self.assertEqual(result["status"], "unavailable")
        launch.assert_not_called()

    def test_package_exception_is_narrow_even_inside_standard_library(self):
        profile = _sandbox_profile("/runtime/bin/python", "/runtime/lib/python3.13", "/tmp/synthetic",
                                   ("/runtime/lib/python3.13/site-packages/numpy",))
        self.assertIn('(allow file-read* (subpath "/runtime/lib/python3.13/site-packages/numpy"))', profile)
        self.assertNotIn('(allow file-read* (subpath "/runtime/lib/python3.13/site-packages"))', profile)
        self.assertGreater(profile.index('(allow file-read* (subpath "/runtime/lib/python3.13/site-packages/numpy")'),
                           profile.index('(deny file-read* (subpath "/runtime/lib/python3.13/site-packages")'))


@unittest.skipUnless(sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"), "Requires the macOS OS sandbox")
class PythonToolExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tool = PythonTool()

    def assert_success(self, code):
        result = self.tool.execute(code)
        self.assertEqual(result["status"], "ok", result)
        return result

    def test_preflight_is_synthetic_and_returns_fixed_schema(self):
        result = self.tool.check_available()
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(set(result), {"status", "stdout", "stderr", "truncated", "elapsed_seconds"})
        self.assertEqual(result["stdout"], "")
        self.assertEqual(result["stderr"], "")

    def test_standard_library_calculations(self):
        result = self.assert_success("import math, decimal, fractions, statistics\nprint(math.factorial(5), decimal.Decimal('0.1') + decimal.Decimal('0.2'), fractions.Fraction(2, 3) * 3, statistics.mean([1, 3]))")
        self.assertEqual(result["stdout"].strip(), "120 0.3 2 2")

    def test_numpy_linear_algebra_and_fft(self):
        result = self.assert_success("""import numpy as np
solution = np.linalg.solve([[2., 1.], [1., 3.]], [5., 5.])
assert np.allclose(solution, [2., 1.])
assert np.allclose(np.fft.fft([1., 0., 0., 0.]), [1., 1., 1., 1.])
print(solution.tolist())
""")
        self.assertEqual(result["stdout"].strip(), "[2.0, 1.0]")

    def test_sympy_symbolic_numeric_and_numpy_interoperation(self):
        result = self.assert_success("""import sympy as sp
import numpy as np
import mpmath as mp
x = sp.Symbol('x')
assert sp.solve(x**2 - 4, x) == [-2, 2]
assert sp.integrate(x**2, (x, 0, 3)) == 9
assert abs(float(sp.nsolve(x**2 - 2, 1)) - 2**0.5) < 1e-12
f = sp.lambdify(x, sp.sin(x), 'numpy')
assert np.allclose(f(np.array([0., np.pi/2])), [0., 1.])
assert mp.almosteq(mp.sqrt(4), 2)
print('scientific calculations passed')
""")
        self.assertEqual(result["stdout"].strip(), "scientific calculations passed")

    def test_unrelated_site_packages_are_not_importable_or_readable(self):
        # This fixture lives beside the allowed packages. No real application
        # file is inspected; even a deliberate sys.path change must not expose it.
        site = Path(sysconfig.get_path("purelib"))
        with tempfile.TemporaryDirectory(prefix="eth-synthetic-unlisted-", dir=site) as directory:
            target = Path(directory) / "unlisted_module.py"
            target.write_text("CANARY = 'synthetic-package-secret'\n", encoding="utf-8")
            code = ("import numpy, sympy, sys\n"
                    + "sys.path.append(" + repr(directory) + ")\n"
                    + "try:\n import unlisted_module\nexcept (ImportError, PermissionError):\n print('import blocked')\n"
                    + "try:\n print(open(" + repr(str(target)) + ").read())\nexcept PermissionError:\n print('read blocked')")
            result = self.assert_success(code)
        self.assertEqual(result["stdout"].splitlines(), ["import blocked", "read blocked"])

    def test_numpy_cannot_read_or_write_host_files(self):
        with tempfile.TemporaryDirectory(prefix="eth-synthetic-private-") as directory:
            source = Path(directory) / "data.txt"
            source.write_text("1 2\n3 4\n", encoding="utf-8")
            target = Path(directory) / "output.npy"
            result = self.tool.execute("import numpy as np\nnp.loadtxt(" + repr(str(source)) + ")")
            self.assertEqual(result["status"], "error", result)
            # NumPy's datasource wrapper reports an unreadable path as missing.
            self.assertTrue("PermissionError" in result["stderr"] or "FileNotFoundError" in result["stderr"], result)
            self.assertEqual(result["stdout"], "")
            result = self.tool.execute("import numpy as np\nnp.save(" + repr(str(target)) + ", np.arange(3))")
            self.assertEqual(result["status"], "error", result)
            self.assertFalse(target.exists())

    def test_fresh_state_and_sanitized_environment(self):
        self.assert_success("private_variable = 9")
        with mock.patch.dict(os.environ, {"ETH_SYNTHETIC_TEST_SECRET": "synthetic-only"}):
            result = self.assert_success("import os\nprint('private_variable' in globals(), os.environ.get('ETH_SYNTHETIC_TEST_SECRET'), os.environ.get('PYTHONPATH'))")
        self.assertEqual(result["stdout"].strip(), "False None None")

    def test_host_synthetic_file_cannot_be_read(self):
        with tempfile.TemporaryDirectory(prefix="eth-synthetic-private-") as directory:
            target = Path(directory) / "fixture.txt"
            target.write_text("synthetic protected fixture", encoding="utf-8")
            result = self.tool.execute("print(open(" + repr(str(target)) + ").read())")
        self.assertEqual(result["status"], "error", result)
        self.assertNotIn("synthetic protected fixture", result["stdout"])
        self.assertIn("PermissionError", result["stderr"])

    def test_host_and_working_directory_writes_are_denied(self):
        with tempfile.TemporaryDirectory(prefix="eth-synthetic-private-") as directory:
            target = Path(directory) / "new.txt"
            result = self.tool.execute("open(" + repr(str(target)) + ", 'w').write('x')")
            self.assertFalse(target.exists())
        self.assertEqual(result["status"], "error", result)
        self.assertEqual(self.tool.execute("open('new.txt', 'w').write('x')")["status"], "error")

    def test_network_connection_to_synthetic_local_listener_is_denied(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            result = self.tool.execute(f"import numpy, sympy, socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=1)")
        self.assertEqual(result["status"], "error", result)
        self.assertIn("PermissionError", result["stderr"])

    def test_other_process_environment_introspection_is_denied(self):
        # This target receives ONLY invented data. No real process environment,
        # app arguments or credentials are ever requested by this test.
        target = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"],
            env={"ETH_SYNTHETIC_CANARY": "invented-secret-for-isolation-test"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            code = f"""import os, types
# ctypes normally queries uname during import, which is denied as well. Supply
# an invented version so this test reaches the explicit process-args syscall.
os.uname = lambda: types.SimpleNamespace(release='24.0.0')
import ctypes
system = ctypes.CDLL(None, use_errno=True)
mib = (ctypes.c_int * 3)(1, 49, {target.pid})
buffer = ctypes.create_string_buffer(65536)
length = ctypes.c_size_t(len(buffer))
rc = system.sysctl(mib, 3, buffer, ctypes.byref(length), None, 0)
print(rc, ctypes.get_errno(), b'invented-secret-for-isolation-test' in buffer.raw)
process_library = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
process_library.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
path_buffer = ctypes.create_string_buffer(4096)
ctypes.set_errno(0)
rc = process_library.proc_pidpath({target.pid}, path_buffer, len(path_buffer))
print(rc, ctypes.get_errno())
"""
            result = self.assert_success(code)
        finally:
            target.terminate()
            target.wait(timeout=5)
        lines = result["stdout"].strip().splitlines()
        parts = lines[0].split()
        self.assertEqual(parts[0], "-1", result)
        self.assertIn(parts[1], {"1", "13"}, result)
        self.assertEqual(parts[2], "False", result)
        parts = lines[1].split()
        self.assertEqual(parts[0], "0", result)
        self.assertIn(parts[1], {"1", "13"}, result)

    def test_signalling_other_synthetic_process_is_denied(self):
        target = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"],
            env={}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            result = self.tool.execute(f"import os, signal\nos.kill({target.pid}, signal.SIGTERM)")
            self.assertEqual(result["status"], "error", result)
            self.assertIn("PermissionError", result["stderr"])
            self.assertIsNone(target.poll())
        finally:
            target.terminate()
            target.wait(timeout=5)

    def test_child_process_creation_is_denied(self):
        result = self.tool.execute("import os\nos.fork()")
        self.assertEqual(result["status"], "error", result)
        self.assertTrue("PermissionError" in result["stderr"] or "BlockingIOError" in result["stderr"], result)
        result = self.tool.execute("import subprocess\nsubprocess.run(['/bin/echo', 'not permitted'], check=True)")
        self.assertEqual(result["status"], "error", result)
        self.assertNotIn("not permitted\n", result["stdout"])

    def test_output_is_bounded_across_both_streams(self):
        result = PythonTool(max_output_bytes=200).execute("import sys\nprint('a' * 10000)\nprint('b' * 10000, file=sys.stderr)")
        self.assertEqual(result["status"], "ok", result)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"].encode()) + len(result["stderr"].encode()), 200)

    def test_non_utf8_output_does_not_expand_past_output_budget(self):
        result = PythonTool(max_output_bytes=10).execute("import os\nos.write(1, b'\\xff' * 100)")
        self.assertEqual(result["status"], "ok", result)
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"].encode()) + len(result["stderr"].encode()), 10)

    def test_memory_watchdog_stops_child(self):
        with mock.patch("eth_harness.python_tool._resident_bytes", return_value=1024 * 1024 * 1024):
            result = self.tool.execute("import time\ntime.sleep(10)")
        self.assertEqual(result["status"], "error", result)
        self.assertIn("memory", result["stderr"])
        self.assertLess(result["elapsed_seconds"], 2)

    def test_monitor_failure_stops_child_and_fails_closed(self):
        with mock.patch("eth_harness.python_tool._resident_bytes", return_value=None):
            result = self.tool.execute("import time\ntime.sleep(10)")
        self.assertEqual(result["status"], "unavailable", result)
        self.assertLess(result["elapsed_seconds"], 2)

    def test_timeout_terminates_the_calculation(self):
        result = PythonTool(timeout_seconds=0.2).execute("while True: pass")
        self.assertEqual(result["status"], "timeout", result)
        self.assertLess(result["elapsed_seconds"], 2)

    def test_closing_output_pipes_cannot_bypass_timeout(self):
        result = PythonTool(timeout_seconds=0.2).execute("import os, time\nos.close(1)\nos.close(2)\ntime.sleep(10)")
        self.assertEqual(result["status"], "timeout", result)
        self.assertLess(result["elapsed_seconds"], 2)

    def test_python_errors_are_returned_without_reclassifying_as_unavailable(self):
        result = self.tool.execute("print(1 / 0)")
        self.assertEqual(result["status"], "error", result)
        self.assertIn("ZeroDivisionError", result["stderr"])

    def test_resource_limits_cannot_be_raised_by_user_code(self):
        result = self.tool.execute("import resource\nresource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))")
        self.assertEqual(result["status"], "error", result)


if __name__ == "__main__":
    unittest.main()
