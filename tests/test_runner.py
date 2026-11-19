import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import main
from summary import METRICS


class RunnerTests(unittest.TestCase):
    def test_real_worker_error_includes_cause_and_context(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaisesRegex(main.WorkerFailure, "percent"):
                main.run_logged(output, ("knn", 42, 15), resources=False)
            failure = json.loads((output / "failures.jsonl").read_text())
            self.assertEqual(failure["error_type"], "ValueError")
            self.assertIn("percent", failure["error_message"])
            self.assertEqual((failure["model"], failure["seed"], failure["train_percent"]), ("knn", 42, 15))
            self.assertEqual(failure["mode"], "baseline")
            self.assertIsNotNone(datetime.fromisoformat(failure["timestamp_utc"]).tzinfo)

    def test_failed_job_leaves_partial_summary_and_successful_retry_preserves_log(self):
        settings = {"models": ["knn"], "seeds": [42, 43], "train_percents": [20], "order_seed": 42}
        first, second = main.jobs(settings)

        def row(job):
            return {"model": job[0], "seed": job[1], "train_percent": job[2], **dict.fromkeys(METRICS, 0.5)}

        with tempfile.TemporaryDirectory() as directory, \
                patch("main.environment", return_value={"test": True}), \
                patch("main.make_row_validator", return_value=lambda row: None), \
                patch("measurement.verify_peak_rss", return_value={}):
            output = Path(directory)
            config = {"experiment": settings}
            with patch("main.isolated_job", side_effect=[row(first), main.WorkerFailure("MemoryError", "test")]):
                with self.assertRaises(main.WorkerFailure):
                    main.run_matrix(output, config)
            history = (output / "failures.jsonl").read_bytes()
            failure = json.loads(history)
            self.assertEqual((failure["model"], failure["seed"], failure["train_percent"]), second)
            self.assertEqual(failure["error_type"], "MemoryError")
            self.assertEqual(len(main.read_rows(output / "raw_results.csv")), 1)
            partial, = main.read_rows(output / "summary.csv")
            self.assertEqual((partial["n"], partial["status"]), ("1", "incomplete"))
            self.assertIn(str(second[1]), partial["issues"])
            with patch("main.isolated_job", return_value=row(second)) as worker:
                main.run_matrix(output, config)
                worker.assert_called_once_with(*second, resources=True)
            self.assertEqual((output / "failures.jsonl").read_bytes(), history)
            full, = main.read_rows(output / "summary.csv")
            self.assertEqual((full["n"], full["status"]), ("2", "complete"))
            raw = main.read_rows(output / "raw_results.csv")
            main.verify(raw, settings, output / "summary.csv")
            full["f1_mean"] = "0.123"
            main.write_rows(output / "summary.csv", [full])
            with self.assertRaisesRegex(ValueError, "summary.csv"):
                main.verify(raw, settings, output / "summary.csv")
