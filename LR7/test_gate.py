"""Model-free checks for the course regression policy."""

import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from gate import EXPECTED_TASKS, SIGNALS, compare, version_digest


def fixture(successes=6):
    manifest = {"benchmark": "test", "benchmark_package": "test"}
    return {
        "version": "fixture",
        "manifest": manifest,
        "manifest_sha256": version_digest(manifest),
        "rows": [
            {
                **dict.fromkeys(SIGNALS, 10),
                "task": task,
                "repeat": repeat,
                "success": index < successes,
            }
            for index, task in enumerate(sorted(EXPECTED_TASKS))
            for repeat in range(3)
        ],
    }


class GateTests(unittest.TestCase):
    def test_loss_not_offset_by_gain(self):
        baseline = fixture()
        candidate = deepcopy(baseline)
        for row in candidate["rows"][:3]:
            row["success"] = False
        for row in candidate["rows"][18:24]:
            row["success"] = True
        result = compare(baseline, candidate)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(len(result["lost"]), 1)
        self.assertEqual(len(result["gained"]), 2)

    def test_too_few_protected(self):
        baseline = fixture(3)
        self.assertEqual(compare(baseline, baseline)["status"], "REVIEW")

    def test_missing_episode(self):
        baseline = fixture()
        candidate = deepcopy(baseline)
        candidate["rows"].pop()
        self.assertEqual(compare(baseline, candidate)["status"], "ERROR")

    def test_bad_json_shape_still_writes_error_dashboard(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            invalid = path / "invalid.json"
            invalid.write_text("[]", encoding="utf-8")
            dashboard = path / "error.html"
            run = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("gate.py")),
                    str(invalid),
                    str(invalid),
                    "--dashboard",
                    str(dashboard),
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("LR7 regression · ERROR", dashboard.read_text("utf-8"))

    def test_majority(self):
        baseline = fixture()
        candidate = deepcopy(baseline)
        candidate["rows"][0]["success"] = False
        self.assertEqual(compare(baseline, candidate)["status"], "PASS")
        self.assertEqual(compare(baseline, candidate, 3)["status"], "FAIL")

    def test_latency_and_tests(self):
        baseline = fixture()
        candidate = deepcopy(baseline)
        for row in candidate["rows"]:
            row["elapsed_s"] = 13
        self.assertEqual(compare(baseline, candidate)["status"], "REVIEW")
        self.assertEqual(
            compare(baseline, candidate, tests_pass=False)["status"], "FAIL"
        )


if __name__ == "__main__":
    unittest.main()
