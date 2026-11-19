import math
import unittest

from summary import METRICS, build_summary


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.settings = {
            "models": ["logistic_regression", "knn", "random_forest"],
            "train_percents": [20, 40, 60, 80, 100],
            "seeds": [42, 43, 44, 45, 46],
        }
        self.rows = []
        for model in self.settings["models"]:
            for percent in self.settings["train_percents"]:
                for seed in self.settings["seeds"]:
                    row = {"model": model, "train_percent": str(percent), "seed": str(seed)}
                    for i, metric in enumerate(METRICS, start=1):
                        row[metric] = str((seed - 41) * i / 100)
                    self.rows.append(row)

    def report(self, rows):
        def validate(row):
            if row.get("bad_energy"):
                raise ValueError("tutarsız enerji")

        return build_summary(rows, self.settings, validate)

    def test_mean_and_sample_standard_deviation_for_all_groups_and_metrics(self):
        report = self.report(self.rows)
        self.assertEqual(len(report), 15)
        for row in report:
            self.assertEqual((row["n"], row["expected_n"], row["status"], row["issues"]),
                             (5, 5, "complete", ""))
            # Five equally spaced samples. The variance uses the divisor 4.
            for i, metric in enumerate(METRICS, start=1):
                self.assertAlmostEqual(row[metric + "_mean"], 3 * i / 100)
                self.assertAlmostEqual(row[metric + "_std"], math.sqrt(10 / 4) * i / 100)

    def test_empty_matrix_and_single_observation_leave_undefined_statistics_blank(self):
        report = self.report(self.rows[:1])
        self.assertEqual(len(report), 15)
        self.assertEqual(report[0]["n"], 1)
        self.assertAlmostEqual(report[0]["f1_mean"], float(self.rows[0]["f1"]))
        self.assertIsNone(report[0]["f1_std"])
        for row in report[1:]:
            self.assertEqual(row["status"], "incomplete")
            self.assertEqual(row["n"], 0)
            self.assertIsNone(row["f1_mean"])
            self.assertIsNone(row["f1_std"])
            self.assertIn("42, 43, 44, 45, 46", row["issues"])

    def test_missing_duplicate_invalid_and_unexpected_rows_are_visible(self):
        inputs = [dict(self.rows[0], bad_energy=True), self.rows[1], self.rows[1],
                  self.rows[2], self.rows[3], dict(self.rows[0], seed="99"),
                  dict(self.rows[4], model="unknown"), dict(self.rows[4], train_percent="?")]
        report = self.report(inputs)
        row = report[0]
        self.assertEqual((row["n"], row["status"]), (2, "incomplete"))
        for reason in ["seed=42: tutarsız enerji", "seed=43 yinelenmiş", "CSV satırları 3, 4",
                       "Eksik tohumlar: 46", "beklenmeyen seed='99'"]:
            self.assertIn(reason, row["issues"])
        self.assertAlmostEqual(row["f1_mean"], 0.35)
        self.assertEqual([(r["model"], r["status"]) for r in report[15:]],
                         [("unknown", "unexpected"), ("logistic_regression", "unexpected")])
        self.assertIn("CSV satırı 8", report[15]["issues"])
        self.assertIn("CSV satırı 9", report[16]["issues"])

    def test_missing_non_numeric_non_finite_values_and_overlong_csv_rows(self):
        rows = [row.copy() for row in self.rows[:5]]
        del rows[0]["f1"]
        rows[1]["f1"] = "bad"
        rows[2]["f1"] = "nan"
        rows[3]["f1"] = "inf"
        rows[4][None] = ["extra"]
        row = self.report(rows)[0]
        self.assertEqual((row["status"], row["n"]), ("incomplete", 0))
        self.assertIsNone(row["f1_mean"])
        for seed in self.settings["seeds"]:
            self.assertIn(f"seed={seed}", row["issues"])


if __name__ == "__main__":
    unittest.main()
