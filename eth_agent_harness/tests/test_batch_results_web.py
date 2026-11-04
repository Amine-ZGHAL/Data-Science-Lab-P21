"""Exercise the results-page scoring and rendering with invented records only."""
from pathlib import Path
import shutil
import subprocess
import unittest


class BatchResultsWebTests(unittest.TestCase):
    def test_synthetic_browser_and_score_cases(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is needed for the browser regression tests.")
        script = Path(__file__).with_suffix(".js")
        result = subprocess.run([node, "--test", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
