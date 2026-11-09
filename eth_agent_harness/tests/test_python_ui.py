"""Exercise the Python mode controls using synthetic browser state only."""
from pathlib import Path
import shutil
import subprocess
import unittest


class PythonSolverWebTests(unittest.TestCase):
    def test_synthetic_browser_cases(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is needed for the browser regression tests.")
        result = subprocess.run([node, "--test", str(Path(__file__).with_suffix(".js"))],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
