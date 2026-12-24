import math
import unittest

import numpy as np

from scripts import audit_e8_review as audit
from tracer import bootstrap


class AuditStatsTest(unittest.TestCase):
    def test_exact_mcnemar_small_and_large(self):
        same = audit.exact_mcnemar([1, 1, 0], [1, 1, 0])
        self.assertEqual((same["n_discordant"], same["p_value"]), (0, 1.0))
        result = audit.exact_mcnemar([1] * 10 + [0], [0] * 10 + [1])
        self.assertEqual((result["b"], result["c"]), (10, 1))
        expected = 2 * sum(math.comb(11, i) for i in range(2)) / 2 ** 11
        self.assertAlmostEqual(result["p_value"], expected, places=14)
        balanced = audit.exact_mcnemar([1, 0], [0, 1])
        self.assertEqual(balanced["p_value"], 1.0)

        big = audit.exact_mcnemar([1] * 1100 + [0] * 900,
                                   [0] * 1100 + [1] * 900)
        exact = min(1.0, 2 * sum(math.comb(2000, i) for i in range(901)) / 2 ** 2000)
        self.assertAlmostEqual(big["p_value"], exact, places=12)
        self.assertEqual(big["n_discordant"], 2000)

    def test_independent_bootstrap_matches_tracer_across_chunks(self):
        values = np.asarray([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
        ratio_values = np.column_stack([np.arange(1, 9), np.arange(2, 10)])
        for statistic, x in (("mean", values), ("ratio", ratio_values)):
            expected = bootstrap.group_cluster_bootstrap(
                x, groups, n_resamples=500, seed=11,
                statistic=statistic, chunk=2000)
            actual = audit.group_bootstrap(
                x, groups, 500, seed=11, statistic=statistic, chunk=7)
            for key in ("point", "lo", "hi"):
                self.assertAlmostEqual(actual[key], expected[key], places=12,
                                       msg=f"{statistic}/{key}")

    def test_verdict_boundaries(self):
        self.assertEqual(audit.verdict(-0.005, 0.1, -0.005), "non-inferior")
        self.assertEqual(audit.verdict(-0.1, -0.001, -0.005), "worse")
        self.assertEqual(audit.verdict(-0.1, 0.1, -0.005), "inconclusive")

    def test_tiny_p_comparison_uses_relative_tolerance(self):
        self.assertTrue(audit.p_value_close(1e-20, 1.00000000001e-20))
        self.assertFalse(audit.p_value_close(0.0, 1e-20))
        self.assertFalse(audit.p_value_close(1e-20, 0.0))
        self.assertTrue(audit.p_value_close(0.0, 0.0))


class AuditRecordTest(unittest.TestCase):
    def test_compare_record_maps(self):
        full = [{"line": 0, "group": "g", "cat": "c",
                 "pol": {"halting": [1, 2], "forced_e3": [1, 4]}}]
        smoke = [{"line": 0, "group": "g", "cat": "c",
                  "pol": {"halting": [1, 2], "forced_e3": [1, 4]}}]
        cells, mismatches = audit.compare_record_maps(
            smoke, full, ("halting", "forced_e3"))
        self.assertEqual((cells, mismatches), (2, []))
        smoke[0]["pol"]["halting"] = [0, 2]
        cells, mismatches = audit.compare_record_maps(
            smoke, full, ("halting", "forced_e3"))
        self.assertEqual(cells, 2)
        self.assertEqual(len(mismatches), 1)

    def test_random_differences_are_not_deterministic_failures(self):
        policies = ("halting", "random_matched_0")
        full = [{"line": 0, "group": "g", "cat": "c",
                 "pol": {"halting": [1, 2], "random_matched_0": [1, 3]}}]
        smoke = [{"line": 0, "group": "g", "cat": "c",
                  "pol": {"halting": [1, 2], "random_matched_0": [1, 4]}}]
        result = audit.compare_smoke_records(smoke, full, policies)
        self.assertEqual(result["deterministic_failure_count"], 0)
        self.assertEqual(len(result["random_mismatches"]), 1)
        smoke[0]["pol"]["halting"] = [1, 3]  # EM stays fixed; only calls differ
        result = audit.compare_smoke_records(smoke, full, policies)
        self.assertEqual(result["deterministic_failure_count"], 1)
        self.assertEqual(len(result["deterministic_mismatches"]), 1)

    def test_random_schema_errors_are_critical(self):
        policies = ("halting", "random_matched_0")
        full = [{"line": 0, "group": "g", "cat": "c",
                 "pol": {"halting": [1, 2], "random_matched_0": [1, 3]}}]
        smoke = [{"line": 0, "group": "g", "cat": "c",
                  "pol": {"halting": [1, 2], "random_matched_0": [1, 4]}}]
        del full[0]["pol"]["random_matched_0"]
        result = audit.compare_smoke_records(smoke, full, policies)
        self.assertGreater(result["deterministic_failure_count"], 0)
        self.assertEqual(result["random_mismatches"], [])

        full = [{"line": 0, "group": "g", "cat": "c",
                 "pol": {"halting": [1, 2], "random_matched_0": [1, 0]}}]
        result = audit.compare_smoke_records(smoke, full, policies)
        self.assertGreater(result["deterministic_failure_count"], 0)
        self.assertEqual(result["random_mismatches"], [])

    def test_per_sample_path_follows_summary(self):
        path = audit.per_sample_path("results/custom.json", "gen", 2)
        self.assertEqual(path.as_posix(), "results/custom_per_sample_gen_s2.jsonl")

    def test_validate_records_rejects_bad_schema(self):
        rows = [(["A"], ["x"], "cat")]
        groups = ["group"]
        valid = [{"line": 0, "group": "group", "cat": "cat",
                  "pol": {"halting": [1, 2]}}]
        self.assertEqual(audit.validate_records(valid, rows, groups, ("halting",)), [])
        invalid = [{"line": 0, "group": "group", "cat": "cat",
                    "pol": {"halting": [2, 0]}}]
        self.assertTrue(audit.validate_records(invalid, rows, groups, ("halting",)))

    def test_deep_differences(self):
        self.assertEqual(audit.deep_differences({"x": [1.0, 2.0]},
                                                {"x": [1.0, 2.0]}), [])
        self.assertTrue(audit.deep_differences({"x": 1.0}, {"x": 2.0}))


if __name__ == "__main__":
    unittest.main()
