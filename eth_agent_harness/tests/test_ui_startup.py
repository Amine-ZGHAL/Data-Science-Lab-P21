"""Startup errors without reading local configuration or exam data."""
import contextlib
import errno
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eth_harness import __main__ as cli
from eth_harness.storage import HarnessError
from eth_harness.ui_server import make_server, serve


class UIStartupTests(unittest.TestCase):
    def test_occupied_port_reports_actionable_error_without_provider_details(self):
        with patch("sys.argv", ["eth_harness", "ui", "--port", "8765"]), \
                patch("eth_harness.__main__.local_area", side_effect=lambda root, name: Path("/synthetic") / name), \
                patch("eth_harness.ui_server.make_server", side_effect=OSError(errno.EADDRINUSE, "SENSITIVE-SENTINEL")), \
                patch("eth_harness.storage.load_env", side_effect=AssertionError("No credential access")), \
                contextlib.redirect_stderr(io.StringIO()) as output:
            code = cli.main()
        self.assertEqual(code, 2)
        self.assertIn("Port 8765 is already in use", output.getvalue())
        self.assertIn("--port 8766", output.getvalue())
        self.assertNotIn("SENSITIVE-SENTINEL", output.getvalue())
        self.assertNotIn("local file or format problem", output.getvalue())

    def test_real_loopback_collision_uses_synthetic_workspace_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = make_server(root, port=0, exam_output=root / "invented-source")
            try:
                with self.assertRaisesRegex(HarnessError, f"Port {server.server_port} is already in use"):
                    serve(root, port=server.server_port, exam_output=root / "invented-source")
            finally:
                server.server_close()
            self.assertFalse((root / "invented-source").exists())
            self.assertFalse((root / "results").exists())

    def test_other_os_errors_keep_existing_handling(self):
        error = OSError(errno.EACCES, "SENSITIVE-SENTINEL")
        with patch("eth_harness.ui_server.make_server", side_effect=error):
            with self.assertRaises(OSError) as caught:
                serve(Path("/synthetic"))
        self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
