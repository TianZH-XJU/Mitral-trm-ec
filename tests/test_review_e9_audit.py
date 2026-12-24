import ast
import copy
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import review_e9_audit as audit
from scripts import review_e9_resource_gate as resource_gate


def naive_statistic(values, statistic):
    if statistic == "mean":
        return float(values[:, 0].mean())
    if statistic == "paired_mean":
        return float(values[:, 0].mean() - values[:, 1].mean())
    if statistic == "ratio":
        return float(values[:, 0].sum() / max(values[:, 1].sum(), 1e-12))
    if statistic == "paired_ratio":
        return float(values[:, 0].mean() / values[:, 1].mean())
    raise ValueError(statistic)


def naive_numpy(values, groups, n_resamples, seed=0, statistic="mean"):
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    by_group = {}
    if groups is None:
        groups = list(range(len(x)))
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    labels = list(by_group)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_resamples):
        selected = []
        for _ in labels:
            selected.extend(by_group[labels[int(rng.integers(0, len(labels)))]])
        out.append(naive_statistic(x[selected], statistic))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"point": naive_statistic(x, statistic), "lo": float(lo), "hi": float(hi)}


def naive_order(values, groups, n_resamples, seed=0, statistic="mean", engine="randomstate"):
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    by_group = {}
    if groups is None:
        groups = list(range(len(x)))
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    labels = list(by_group)
    rng = np.random.RandomState(seed) if engine == "randomstate" else random.Random(seed)
    out = []
    for _ in range(n_resamples):
        selected = []
        for _ in labels:
            selected.extend(by_group[rng.choice(labels)])
        out.append(naive_statistic(x[selected], statistic))
    out.sort()
    return {"point": naive_statistic(x, statistic), "lo": out[int(0.025 * n_resamples)],
            "hi": out[int(0.975 * n_resamples)]}


def naive_python_paired_em_ratio(policy, reference, policy_calls, reference_calls,
                                 groups, n_resamples, seed=0):
    x = np.column_stack([policy, reference, policy_calls, reference_calls]).astype(float)
    by_group = {}
    if groups is None:
        groups = list(range(len(x)))
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    labels = list(by_group)
    rng = random.Random(seed)
    em_out, ratio_out = [], []
    for _ in range(n_resamples):
        selected = []
        for _ in labels:
            selected.extend(by_group[rng.choice(labels)])
        draw = x[selected]
        em_out.append(float(draw[:, 0].mean() - draw[:, 1].mean()))
        ratio_out.append(float(draw[:, 2].mean() / draw[:, 3].mean()))
    em_out.sort()
    ratio_out.sort()
    return {
        "em": {"point": float(x[:, 0].mean() - x[:, 1].mean()),
               "lo": em_out[int(0.025 * n_resamples)], "hi": em_out[int(0.975 * n_resamples)]},
        "ratio": {"point": float(x[:, 2].mean() / x[:, 3].mean()),
                  "lo": ratio_out[int(0.025 * n_resamples)], "hi": ratio_out[int(0.975 * n_resamples)]},
        "choice_count": n_resamples * len(labels),
    }


class StatisticsTest(unittest.TestCase):
    def setUp(self):
        self.values = np.asarray([0, 1, 1, 0, 1, 0, 0, 1], dtype=float)
        self.reference = np.asarray([1, 1, 0, 0, 1, 0, 1, 0], dtype=float)
        self.paired = np.column_stack([self.values, self.reference])
        self.groups = ["a", "a", "a", "b", "b", "c", "c", "c"]
        self.calls = np.column_stack([np.arange(1, 9) * 2,
                                      np.arange(1, 9) * 2 + 3]).astype(float)

    def assert_result_close(self, actual, expected):
        for key in ("point", "lo", "hi"):
            self.assertAlmostEqual(actual[key], expected[key], places=12, msg=key)

    def statistic_fixtures(self):
        return (("mean", self.values), ("paired_mean", self.paired),
                ("ratio", self.calls), ("paired_ratio", self.calls))

    def test_default_rng_engine_against_naive_and_chunks(self):
        for groups in (self.groups, None):
            for statistic, values in self.statistic_fixtures():
                expected = naive_numpy(values, groups, 80, 11, statistic)
                for chunk in (1, 7, 1000):
                    actual = audit.numpy_percentile_bootstrap(
                        values, groups, 80, 11, statistic, chunk)
                    self.assert_result_close(actual, expected)

    def test_randomstate_engine_against_naive_and_chunks(self):
        for groups in (self.groups, None, list("abcdefgh")):
            for statistic, values in self.statistic_fixtures():
                expected = naive_order(values, groups, 80, 11, statistic, "randomstate")
                for chunk in (1, 7, 1000):
                    actual = audit.randomstate_order_bootstrap(
                        values, groups, 80, 11, statistic, chunk)
                    self.assert_result_close(actual, expected)

    def test_python_random_engine_against_naive(self):
        for groups in (self.groups, None, list("abcdefgh")):
            for statistic, values in self.statistic_fixtures():
                expected = naive_order(values, groups, 80, 11, statistic, "python")
                actual = audit.python_random_order_bootstrap(
                    values, groups, 80, 11, statistic)
                self.assert_result_close(actual, expected)

    def test_python_combined_em_ratio_matches_original_row_loop(self):
        for groups in (self.groups, None, list("abcdefgh")):
            expected = naive_python_paired_em_ratio(
                self.values, self.reference, self.calls[:, 0], self.calls[:, 1], groups, 80, 11)
            actual = audit.python_random_paired_em_ratio(
                self.values, self.reference, self.calls[:, 0], self.calls[:, 1], groups, 80, 11)
            self.assert_result_close(actual["em"], expected["em"])
            self.assert_result_close(actual["ratio"], expected["ratio"])
            self.assertEqual(actual["choice_count"], expected["choice_count"])

    def test_paired_margin_boundary_and_order_index_anchors(self):
        policy = np.zeros(400)
        reference = np.zeros(400)
        reference[0] = reference[200] = 1
        groups = ["a"] * 200 + ["b"] * 200
        for engine in (audit.randomstate_order_bootstrap, audit.python_random_order_bootstrap):
            result = engine(np.column_stack([policy, reference]), groups, 80, 3, "paired_mean")
            for key in ("point", "lo", "hi"):
                self.assertAlmostEqual(result[key], -0.005, places=12)
            self.assertEqual(audit.verdict(result["lo"], result["hi"], -0.005), "non-inferior")
        self.assertEqual(audit._finish_order_statistic(np.arange(100), 100), (2.0, 97.0))
        self.assertEqual(audit._finish_order_statistic(np.arange(80), 80), (2.0, 78.0))

    def test_adaptive_chunk_preserves_endpoints(self):
        with mock.patch.object(audit, "MAX_BOOTSTRAP_BYTES", 144):
            baseline = audit.numpy_percentile_bootstrap(
                self.calls, self.groups, 80, 11, "ratio", 7, False)
            capped = audit.numpy_percentile_bootstrap(
                self.calls, self.groups, 80, 11, "ratio", 1000, True)
        self.assertEqual(baseline["chunk_used"], 7)
        self.assertEqual(capped["chunk_used"], 2)
        self.assert_result_close(capped, baseline)
        self.assertLess(audit.adaptive_chunk(8431, 2, 2000), 2000)
        self.assertEqual(audit.adaptive_chunk(8431, 2, 2000, False), 2000)

    def test_exact_mcnemar_direction_and_zero(self):
        result = audit.exact_mcnemar([1, 1, 1, 0], [1, 0, 0, 0])
        self.assertEqual((result["gain"], result["loss"], result["n_discordant"]), (2, 0, 2))
        self.assertEqual(result["p_value"], 0.5)
        reverse = audit.exact_mcnemar([1, 0, 0, 0], [1, 1, 1, 0])
        self.assertEqual((reverse["gain"], reverse["loss"]), (0, 2))
        self.assertEqual(reverse["p_value"], 0.5)
        balanced = audit.exact_mcnemar([1, 0], [0, 1])
        self.assertEqual((balanced["gain"], balanced["loss"], balanced["p_value"]), (1, 1, 1.0))
        same = audit.exact_mcnemar([1, 0], [1, 0])
        self.assertEqual((same["n_discordant"], same["p_value"]), (0, 1.0))

    def test_exact_mcnemar_large_and_tiny_comparator(self):
        result = audit.exact_mcnemar([1] * 1100 + [0] * 900,
                                     [0] * 1100 + [1] * 900)
        expected = min(1.0, 2 * sum(math.comb(2000, i) for i in range(901)) / 2 ** 2000)
        self.assertEqual((result["gain"], result["loss"]), (1100, 900))
        self.assertAlmostEqual(result["p_value"], expected, places=15)
        self.assertGreater(result["p_value"], 0.0)
        self.assertTrue(audit.p_value_close(1e-196, 1.00000000001e-196))
        self.assertFalse(audit.p_value_close(0.0, 1e-196))
        self.assertFalse(audit.p_value_close(1e-196, 0.0))

    def test_finite_number_rejects_huge_integers_without_raising(self):
        self.assertTrue(audit._finite_number(0))
        self.assertTrue(audit._finite_number(0.0))
        self.assertTrue(audit._finite_number(-1.25))
        for value in (True, False, float("nan"), float("inf"), [], {}, 10 ** 1000):
            with self.subTest(value=repr(value)):
                self.assertFalse(audit._finite_number(value))

    def test_zero_upper_and_verdict_boundaries(self):
        self.assertAlmostEqual(audit.zero_discordance_upper95_pct(256), 1.1633876163163248)
        self.assertAlmostEqual(audit.zero_discordance_upper95_pct(3000), 0.09980790119965555)
        self.assertAlmostEqual(audit.zero_discordance_upper95_pct(21000), 0.014264374320194229)
        self.assertEqual(audit.verdict(-0.005, 0.1, -0.005), "non-inferior")
        self.assertEqual(audit.verdict(-0.1, 0.0, -0.005), "inconclusive")
        self.assertEqual(audit.verdict(-0.1, -0.0001, -0.005), "worse")
        self.assertEqual(tuple(audit.verdict_grid(-0.01, 0.01)), audit.MARGIN_KEYS)


class SchemaTest(unittest.TestCase):
    def test_binary_vector_rejects_non_integer_and_bad_length(self):
        errors = []
        audit._binary_vector([0, 1], 2, "x", errors)
        self.assertEqual(errors, [])
        for bad in ([True, False], [0.0, 1.0], [0, 2], [0]):
            errors = []
            audit._binary_vector(bad, 2, "x", errors)
            self.assertTrue(errors, bad)

    def test_jsonl_ids_and_numbers_reject_bool_and_float(self):
        for bad_id in (True, 0.0):
            with self.subTest(kind="e4", bad_id=bad_id), tempfile.TemporaryDirectory() as tmp:
                record = {"idx": bad_id, "group": "a", "em": 1, "ncell": 2,
                          "base_em": 0, "base_ncell": 4}
                path = Path(tmp) / "records.jsonl"
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                self.assertTrue(audit.validate_jsonl_schema(path, "e4", ["a"]))
        for bad_id in (False, 0.0):
            with self.subTest(kind="e8", bad_id=bad_id), tempfile.TemporaryDirectory() as tmp:
                pol = {name: [1, 2] for name in audit.E8_POLICIES}
                record = {"line": bad_id, "group": "a", "cat": "c", "pol": pol}
                path = Path(tmp) / "records.jsonl"
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                self.assertTrue(audit.validate_jsonl_schema(path, "e8", ["a"], ["c"]))
        with tempfile.TemporaryDirectory() as tmp:
            pol = {name: [1, 2] for name in audit.E8_POLICIES}
            pol["halting"] = [True, True]
            record = {"line": 0, "group": "a", "cat": "c", "pol": pol}
            path = Path(tmp) / "records.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertTrue(audit.validate_jsonl_schema(path, "e8", ["a"], ["c"]))

    def test_e4_jsonl_schema(self):
        records = [
            {"idx": 0, "group": "a", "em": 1, "ncell": 2, "base_em": 0, "base_ncell": 4},
            {"idx": 1, "group": "b", "em": 0, "ncell": 3, "base_em": 1, "base_ncell": 5},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            self.assertEqual(audit.validate_jsonl_schema(path, "e4", ["a", "b"]), [])
            records[0]["em"] = True
            records[1]["ncell"] = 0
            records[1]["idx"] = 0
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            errors = audit.validate_jsonl_schema(path, "e4", ["a", "b"])
            self.assertGreaterEqual(len(errors), 3)

    def test_e8_jsonl_schema_requires_all_policies(self):
        pol = {name: [1, 2] for name in audit.E8_POLICIES}
        record = {"line": 0, "group": "a", "cat": "c", "pol": pol}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertEqual(audit.validate_jsonl_schema(path, "e8", ["a"], ["c"]), [])
            del record["pol"]["halting"]
            record["pol"]["forced_e3"] = [1, 0]
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            errors = audit.validate_jsonl_schema(path, "e8", ["a"], ["c"])
            self.assertTrue(errors)

    def test_actual_e9_schema_and_layout_counts(self):
        report = audit.read_json(audit.SUPP / "e9_stats_sensitivity.json")
        self.assertEqual(audit.validate_e9_report(report), [])
        layout = audit.expected_layout()
        self.assertEqual(sum(len(comps) for rows in layout.values() for comps in rows.values()), 51)
        # Explicit grid count: Table 3 contributes only its 12 e3 rows.
        grid_count = sum(len(rows) if section == "table3_256_subset"
                         else sum(len(comps) for comps in rows.values())
                         for section, rows in layout.items())
        self.assertEqual(grid_count, 39)
        malformed = copy.deepcopy(report)
        del malformed["tables"]["test_split"]["GRU s0"]["halting_vs_forced_e3"]["mcnemar_p"]
        self.assertTrue(audit.validate_e9_report(malformed))

    def test_e9_schema_rejects_bool_nonfinite_and_malformed_calls(self):
        original = audit.read_json(audit.SUPP / "e9_stats_sensitivity.json")
        mutations = {
            "bool_n": lambda c: c.__setitem__("n", True),
            "float_n_groups": lambda c: c.__setitem__("n_groups", 256.0),
            "bool_discordance": lambda c: c.__setitem__("loss_pairs", False),
            "nan_d_em": lambda c: c.__setitem__("d_em_pp", float("nan")),
            "infinite_ci": lambda c: c.__setitem__("ci95_pp", [0.0, float("inf")]),
            "bool_p_value": lambda c: c.__setitem__("mcnemar_p", True),
            "bool_call_ratio": lambda c: c["call_ratio"].__setitem__("ratio", True),
            "nan_call_ci": lambda c: c["call_ratio"].__setitem__("ci95", [1.0, float("nan")]),
            "missing_call_ci": lambda c: c.__setitem__("call_ratio", {"ratio": 1.0}),
            "negative_call_ci": lambda c: c["call_ratio"].__setitem__("ci95", [-1.0, 1.0]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                malformed = copy.deepcopy(original)
                cell = malformed["tables"]["test_split"]["GRU s0"]["halting_vs_forced_e3"]
                mutate(cell)
                self.assertTrue(audit.validate_e9_report(malformed), name)

    def test_e9_schema_recomputes_sizes_and_handles_malformed_containers(self):
        original = audit.read_json(audit.SUPP / "e9_stats_sensitivity.json")
        for key in ("subset_256", "dev_and_test_3000", "gen_21000"):
            with self.subTest(example_size=key):
                malformed = copy.deepcopy(original)
                malformed["example_size_pp"][key] = 999
                self.assertTrue(audit.validate_e9_report(malformed))
        mutations = {
            "unhashable_verdict_value": lambda c: c["verdicts"].__setitem__("-0.5", []),
            "unhashable_primary_verdict": lambda c: c.__setitem__("verdict", []),
            "dict_discordance": lambda c: c.__setitem__("loss_pairs", {}),
            "list_discordance": lambda c: c.__setitem__("n_discordant", []),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                malformed = copy.deepcopy(original)
                cell = malformed["tables"]["test_split"]["GRU s0"]["halting_vs_forced_e3"]
                mutate(cell)
                errors = audit.validate_e9_report(malformed)
                self.assertTrue(errors, name)

    def test_stored_grid_summarization_excludes_subset_e1(self):
        report = audit.read_json(audit.SUPP / "e9_stats_sensitivity.json")
        cases = []
        for section, rows in audit.expected_layout().items():
            for row_name, comparisons in rows.items():
                for comparison in comparisons:
                    cases.append({"section": section, "comparison_name": comparison,
                                  "stored": report["tables"][section][row_name][comparison]})
        computed = audit.recompute_sensitivity_grid(cases, use_stored_verdicts=True)
        self.assertEqual(computed, report["sensitivity_grid"])

    def test_forbidden_numerical_imports_are_absent(self):
        tree = ast.parse(Path(audit.__file__).read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        forbidden = {"torch", "tracer.bootstrap", "halting_lib", "stage2_alpha_confirm",
                     "e4_dev_confirmation", "e9_stats_sensitivity", "scripts.e9_stats_sensitivity"}
        self.assertFalse(forbidden & set(imported), imported)
        self.assertIn("tracer.data", imported)


class SummaryMetadataTest(unittest.TestCase):
    def setUp(self):
        self.e4 = audit.read_json(audit.SUPP / "e4_dev_confirmation.json")
        self.e8 = audit.read_json(audit.SUPP / "e8_test_gen_baselines.json")
        counts = {"dev": (self.e4["n"], self.e4["n_groups"])}
        for split in ("test", "gen"):
            counts[split] = (self.e8["splits"][split]["n"],
                             self.e8["splits"][split]["n_groups"])
        self.pairs = {split: [None] * n for split, (n, _) in counts.items()}
        self.groups = {
            split: [f"g{i % n_groups}" for i in range(n)]
            for split, (n, n_groups) in counts.items()
        }

    def assert_rejected(self, e4_mutation=None, e8_mutation=None):
        e4 = copy.deepcopy(self.e4)
        e8 = copy.deepcopy(self.e8)
        if e4_mutation:
            e4_mutation(e4)
        if e8_mutation:
            e8_mutation(e8)
        report = audit.Report("smoke")
        with self.assertRaises(audit.AuditError):
            audit.validate_summary_metadata(report, e4, e8, self.groups, self.pairs)
        self.assertTrue(report.failures)

    def test_actual_summary_metadata_passes(self):
        report = audit.Report("smoke")
        metadata = audit.validate_summary_metadata(
            report, self.e4, self.e8, self.groups, self.pairs)
        self.assertFalse(report.failures)
        self.assertEqual(metadata["e4_boot_n"], 20000)
        self.assertEqual(metadata["e8_resamples"], 5000)

    def test_e4_metadata_rejects_float_depths_and_malformed_containers(self):
        mutations = {
            "float_frozen_depths": lambda d: d.__setitem__(
                "frozen_depths", {"0": 3.0, "1": 3.0, "2": 1.0}),
            "list_frozen_depths": lambda d: d.__setitem__("frozen_depths", []),
            "float_baseline_depth": lambda d: d["seeds"]["0"].__setitem__("baseline_depth", 3.0),
            "list_seed_cell": lambda d: d["seeds"].__setitem__("0", []),
            "int_non_inferior": lambda d: d["seeds"]["0"].__setitem__("non_inferior", 1),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                self.assert_rejected(e4_mutation=mutation)

    def test_e8_metadata_rejects_bool_false_pass_and_malformed_nested_values(self):
        mutations = {
            "bool_n": lambda d: d["arguments"].__setitem__("n", False),
            "bool_seed": lambda d: d["arguments"].__setitem__("seeds", [False, 1, 2]),
            "dict_argument_splits": lambda d: d["arguments"].__setitem__(
                "splits", {"test": 0, "gen": 1}),
            "list_split_cell": lambda d: d["splits"].__setitem__("test", []),
            "list_seed_cell": lambda d: d["splits"]["test"]["seeds"].__setitem__("0", []),
            "list_policies": lambda d: d["splits"]["test"]["seeds"]["0"].__setitem__("policies", []),
            "list_halting": lambda d: d["splits"]["test"]["seeds"]["0"]["policies"].__setitem__("halting", []),
            "list_verdict": lambda d: d["splits"]["test"]["seeds"]["0"]["policies"]["halting"]["vs_forced_e3"].__setitem__("verdict_margin_0", []),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                self.assert_rejected(e8_mutation=mutation)


class Stage2AlphaSchemaTest(unittest.TestCase):
    def test_actual_stage2_and_alpha_schemas_pass(self):
        report = audit.Report("smoke")
        for arch in audit.ARCH:
            for seed in audit.SEEDS:
                audit.load_stage2_eval(report, arch, seed)
        audit.validate_alpha_confirm(report)
        self.assertFalse(report.failures)

    def assert_stage2_rejected(self, mutation):
        data = audit.read_json(audit.STAGE2 / "gru_eval_s0.json")
        mutation(data)
        report = audit.Report("smoke")
        with mock.patch.object(audit, "read_json", return_value=data):
            with self.assertRaises(audit.AuditError):
                audit.load_stage2_eval(report, "gru", 0)
        self.assertEqual(report.checks[-1]["name"], "stage2_schema_gru_s0")

    def test_stage2_schema_rejects_bool_zero_and_malformed_summary_fields(self):
        mutations = {
            "bool_original_diff": lambda d: d["halting"].__setitem__("vs_forced_e3_diff", False),
            "bool_original_ci": lambda d: d["halting"].__setitem__("vs_forced_e3_ci95", [False, False]),
            "bool_halt_calls": lambda d: d["halting"].__setitem__("n_cell_mean", False),
            "bool_forced_calls": lambda d: d["forced_n_cell"].__setitem__("3", False),
            "bool_transfer_diff": lambda d: d["alpha_transfer"].__setitem__("vs_forced_e3_diff", False),
            "bool_transfer_ci": lambda d: d["alpha_transfer"].__setitem__("vs_forced_e3_ci95", [False, 0.1]),
            "missing_forced_call_depth": lambda d: d["forced_n_cell"].pop("3"),
            "list_forced_calls": lambda d: d.__setitem__("forced_n_cell", []),
            "list_halting": lambda d: d.__setitem__("halting", []),
            "list_transfer": lambda d: d.__setitem__("alpha_transfer", []),
            "huge_original_diff": lambda d: d["halting"].__setitem__("vs_forced_e3_diff", 10 ** 1000),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                self.assert_stage2_rejected(mutation)

    def assert_alpha_rejected(self, mutation):
        data = audit.read_json(audit.STAGE2 / "alpha_confirm.json")
        mutation(data)
        report = audit.Report("smoke")
        with mock.patch.object(audit, "read_json", return_value=data):
            with self.assertRaises(audit.AuditError):
                audit.validate_alpha_confirm(report)
        self.assertEqual(report.checks[-1]["name"], "alpha_confirm_schema")

    def test_alpha_schema_rejects_bool_zero_and_malformed_nested_cells(self):
        mutations = {
            "bool_em_diff": lambda d: d["0"].__setitem__("em_diff", False),
            "bool_s1_upper_endpoint": lambda d: d["1"]["em_diff_ci95"].__setitem__(1, False),
            "bool_lcb": lambda d: d["0"].__setitem__("lcb_pp", False),
            "bool_best_inner_em": lambda d: d["0"].__setitem__("best_inner_em", False),
            "bool_n_outer": lambda d: d["0"].__setitem__("n_outer", False),
            "float_n_outer": lambda d: d["0"].__setitem__("n_outer", 640.0),
            "int_non_inferior": lambda d: d["0"].__setitem__("non_inferior", 0),
            "empty_best_algo": lambda d: d["0"].__setitem__("best_algo", ""),
            "list_cell": lambda d: d.__setitem__("0", []),
            "missing_seed": lambda d: d.pop("2"),
            "huge_lcb": lambda d: d["0"].__setitem__("lcb_pp", 10 ** 1000),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                self.assert_alpha_rejected(mutation)

    def test_chunks_by_case_preserves_explicit_nulls(self):
        cases = [
            {"case_id": "outer", "audit": {}},
            {"case_id": "python_e4", "audit": {
                "e9_chunk_requested": 7, "e9_chunk_used": 7,
                "e9_call_chunk_requested": 7, "e9_call_chunk_used": 7,
                "original_chunk_requested": None, "original_chunk_used": None,
                "original_call_chunk_requested": None, "original_call_chunk_used": None,
            }},
        ]
        result = audit.chunks_by_case(cases)
        self.assertEqual(set(result["outer"]), set(audit.CHUNK_FIELD_NAMES))
        self.assertTrue(all(value is None for value in result["outer"].values()))
        self.assertTrue(all(result["python_e4"][name] is None for name in
                            ("original_chunk_requested", "original_chunk_used",
                             "original_call_chunk_requested", "original_call_chunk_used")))


class ManifestTest(unittest.TestCase):
    def _fixture(self, root):
        (root / "a.txt").write_bytes(b"alpha\n")
        (root / "b.txt").write_bytes(b"beta\n")
        records = []
        for name in ("a.txt", "b.txt"):
            raw = (root / name).read_bytes()
            records.append({"path": name, "bytes": len(raw),
                            "sha256": audit.sha256_bytes(raw)})
        return records

    def _write_manifest(self, root, records):
        docs = root / "docs"
        docs.mkdir(exist_ok=True)
        path = docs / "manifest.json"
        manifest = {"version": 2, "file_count": 2, "files": records}
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path, audit.sha256_path(path)

    def test_pinned_manifest_accepts_exact_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = self._fixture(root)
            path, digest = self._write_manifest(root, records)
            with (mock.patch.object(audit, "ROOT", root),
                  mock.patch.object(audit, "DEFAULT_MANIFEST", path),
                  mock.patch.object(audit, "PINNED_MANIFEST_SHA256", digest),
                  mock.patch.object(audit, "PINNED_FILE_COUNT", 2)):
                report = audit.Report("smoke")
                manifest, before, verified_digest = audit.verify_input_manifest(report, path)
            self.assertEqual(manifest["file_count"], 2)
            self.assertEqual(set(before), {"a.txt", "b.txt"})
            self.assertEqual(verified_digest, digest)
            self.assertFalse(report.failures)

    def test_manifest_rejects_duplicate_unsafe_missing_and_empty_records(self):
        mutations = {
            "duplicate": lambda r: r[1].__setitem__("path", "a.txt"),
            "parent_escape": lambda r: r[1].__setitem__("path", "../a.txt"),
            "absolute": lambda r: r[1].__setitem__("path", "C:/outside.txt"),
            "missing": lambda r: r[1].__setitem__("path", "missing.txt"),
            "bool_bytes": lambda r: r[0].__setitem__("bytes", True),
            "empty": lambda r: r.clear(),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                records = self._fixture(root)
                mutate(records)
                path, digest = self._write_manifest(root, records)
                with (mock.patch.object(audit, "ROOT", root),
                      mock.patch.object(audit, "DEFAULT_MANIFEST", path),
                      mock.patch.object(audit, "PINNED_MANIFEST_SHA256", digest),
                      mock.patch.object(audit, "PINNED_FILE_COUNT", 2)):
                    report = audit.Report("smoke")
                    with self.assertRaises(audit.AuditError):
                        audit.verify_input_manifest(report, path)
                self.assertEqual(report.checks[-1]["name"], "input_manifest")

    def test_final_hash_check_detects_input_and_extra_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = self._fixture(root)
            path, digest = self._write_manifest(root, records)
            extra = root / "extra.txt"
            extra.write_text("before", encoding="utf-8")
            with (mock.patch.object(audit, "ROOT", root),
                  mock.patch.object(audit, "DEFAULT_MANIFEST", path),
                  mock.patch.object(audit, "PINNED_MANIFEST_SHA256", digest),
                  mock.patch.object(audit, "PINNED_FILE_COUNT", 2)):
                report = audit.Report("smoke")
                manifest, before, verified_digest = audit.verify_input_manifest(report, path)
                extra_before = {path: verified_digest, extra: audit.sha256_path(extra)}
                self.assertTrue(audit.verify_input_hashes_unchanged(
                    report, manifest, before, extra_before))
                (root / "a.txt").write_bytes(b"changed\n")
                extra.write_text("after", encoding="utf-8")
                self.assertFalse(audit.verify_input_hashes_unchanged(
                    report, manifest, before, extra_before))
            changed = report.checks[-1]["details"]["changed"]
            self.assertIn("a.txt", changed)
            self.assertIn(str(extra), changed)

    def test_manifest_change_after_validation_cannot_reset_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = self._fixture(root)
            path, digest = self._write_manifest(root, records)
            with (mock.patch.object(audit, "ROOT", root),
                  mock.patch.object(audit, "DEFAULT_MANIFEST", path),
                  mock.patch.object(audit, "PINNED_MANIFEST_SHA256", digest),
                  mock.patch.object(audit, "PINNED_FILE_COUNT", 2)):
                report = audit.Report("smoke")
                manifest, before, verified_digest = audit.verify_input_manifest(report, path)
                # A -> B after validation but before the caller records extras.
                path.write_bytes(path.read_bytes() + b"\n")
                extra_before = {path: verified_digest}
                self.assertFalse(audit.verify_input_hashes_unchanged(
                    report, manifest, before, extra_before))
            self.assertEqual(verified_digest, digest)
            self.assertNotEqual(audit.sha256_path(path), verified_digest)
            self.assertIn(str(path), report.checks[-1]["details"]["changed"])

    def test_manifest_hash_and_parse_use_same_bytes_during_ab_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = self._fixture(root)
            path, digest = self._write_manifest(root, records)
            original_bytes = path.read_bytes()
            real_loads = json.loads

            def change_then_parse(text):
                # A -> B after A was hashed, before A is parsed.
                path.write_bytes(original_bytes + b"\n")
                return real_loads(text)

            with (mock.patch.object(audit, "ROOT", root),
                  mock.patch.object(audit, "DEFAULT_MANIFEST", path),
                  mock.patch.object(audit, "PINNED_MANIFEST_SHA256", digest),
                  mock.patch.object(audit, "PINNED_FILE_COUNT", 2),
                  mock.patch.object(audit.json, "loads", side_effect=change_then_parse)):
                report = audit.Report("smoke")
                manifest, before, verified_digest = audit.verify_input_manifest(report, path)
                self.assertFalse(audit.verify_input_hashes_unchanged(
                    report, manifest, before, {path: verified_digest}))
            self.assertEqual(manifest["file_count"], 2)
            self.assertEqual(verified_digest, digest)
            self.assertNotEqual(audit.sha256_path(path), digest)


class ReplayTest(unittest.TestCase):
    def _case(self, with_calls, original_method, ci_units):
        a = np.asarray([1, 0, 1, 0], dtype=float)
        b = np.asarray([0, 0, 1, 1], dtype=float)
        groups = ["a", "a", "b", "b"]
        mc = audit.exact_mcnemar(a, b)
        d_em = 100 * float((a - b).mean())
        stored = {
            "n": 4, "n_groups": 2, "policy_em_pct": 50.0,
            "reference_em_pct": 50.0, "loss_pairs": mc["loss"],
            "gain_pairs": mc["gain"], "n_discordant": mc["n_discordant"],
            "mcnemar_p": mc["p_value"], "d_em_pp": d_em,
            "ci95_pp": [-1.0, 1.0],
            "verdicts": audit.verdict_grid(-0.01, 0.01),
        }
        stored["verdict"] = stored["verdicts"][audit.margin_key(audit.PRIMARY_MARGIN_PP)]
        case = {
            "case_id": "synthetic/case", "section": "test_split",
            "row_name": "GRU s0", "comparison_name": "halting_vs_forced_e3",
            "current_table": "Table 4", "current_label": "tab:testgen",
            "source_path": "synthetic.jsonl", "stored": stored,
            "policy": a, "reference": b, "groups": groups,
            "original_groups": groups, "policy_calls": None, "reference_calls": None,
            "e9_method": "default_rng_percentile", "e9_seed": 1, "e9_unit": "template_group",
        }
        original = {
            "available": True, "replay": True, "method": original_method,
            "seed": 0, "resamples": (audit.E8_RESAMPLES if ci_units == "pp" else audit.E9_RESAMPLES),
            "ci_units": ci_units, "d_em": float(a.mean() - b.mean()),
            "d_em_pp": round(d_em, 3), "ci95": [-0.01, 0.01], "ci95_pp": [-1.0, 1.0],
            "stored_verdicts": {},
        }
        if with_calls:
            case["policy_calls"] = np.asarray([2, 4, 6, 8], dtype=float)
            case["reference_calls"] = np.asarray([1, 2, 3, 4], dtype=float)
            ratio = float(case["policy_calls"].mean() / case["reference_calls"].mean())
            stored["call_ratio"] = {"ratio": ratio, "ci95": [1.0, 3.0]}
            original.update({"call_point": ratio, "call_ci95": [1.0, 3.0]})
        case["original"] = original
        return case

    def _fake_bootstrap(self, calls):
        def fake(method, values, groups, n_resamples, seed, statistic="mean",
                 chunk=2000, adaptive=True):
            array = np.asarray(values, dtype=float)
            if statistic == "mean":
                point = float(array.mean())
            elif statistic == "paired_mean":
                point = float(array[:, 0].mean() - array[:, 1].mean())
            elif statistic == "ratio":
                point = float(array[:, 0].sum() / array[:, 1].sum())
            elif statistic == "paired_ratio":
                point = float(array[:, 0].mean() / array[:, 1].mean())
            else:
                raise AssertionError(statistic)
            calls.append({"method": method, "values": array.copy(),
                          "groups": None if groups is None else list(groups),
                          "n_resamples": n_resamples, "seed": seed,
                          "statistic": statistic, "chunk": chunk})
            return {"point": point, "lo": point - 0.01, "hi": point + 0.01,
                    "choice_count": 0, "chunk_requested": chunk, "chunk_used": chunk}
        return fake

    def test_stage2_original_statistics_and_counts_in_smoke_and_full(self):
        for mode, resamples, original_resamples, expected_calls in (
                ("smoke", 100, 25, 3), ("full", 20000, 5000, 2)):
            with self.subTest(mode=mode):
                calls = []
                case = self._case(False, "randomstate_order", "fraction")
                with mock.patch.object(audit, "run_bootstrap", side_effect=self._fake_bootstrap(calls)):
                    report = audit.Report(mode)
                    audit.audit_per_example_case(report, case, mode, resamples, original_resamples, 7)
                self.assertEqual(len(calls), expected_calls)
                original = calls[-1]
                self.assertEqual(original["method"], "randomstate_order")
                self.assertEqual(original["statistic"], "paired_mean")
                self.assertEqual(original["n_resamples"], resamples)
                self.assertEqual(original["values"].shape, (4, 2))
                row = audit.table_row(case, mode)
                self.assertEqual(row["e9_resamples_used"], resamples)
                self.assertEqual(row["original_resamples_used"], resamples)
                self.assertEqual(row["e9_chunk_used"], 7)
                self.assertEqual(row["original_chunk_used"], 7)
                if mode == "smoke":
                    self.assertEqual(case["audit"]["original_status"],
                                     "reduced_deterministic_match_ci_not_compared_to_full")

    def test_e8_original_statistics_and_counts_in_smoke_and_full(self):
        for mode, resamples, original_resamples, expected_calls in (
                ("smoke", 100, 25, 6), ("full", 20000, 5000, 4)):
            with self.subTest(mode=mode):
                calls = []
                case = self._case(True, "default_rng_percentile", "pp")
                with mock.patch.object(audit, "run_bootstrap", side_effect=self._fake_bootstrap(calls)):
                    report = audit.Report(mode)
                    audit.audit_per_example_case(report, case, mode, resamples, original_resamples, 7)
                self.assertEqual(len(calls), expected_calls)
                original_em, original_call = calls[-2:]
                self.assertEqual(original_em["statistic"], "mean")
                self.assertEqual(original_em["values"].ndim, 1)
                self.assertEqual(original_call["statistic"], "ratio")
                self.assertEqual(original_em["n_resamples"], original_resamples)
                self.assertEqual(original_call["n_resamples"], original_resamples)
                row = audit.table_row(case, mode)
                self.assertEqual(row["e9_resamples_used"], resamples)
                self.assertEqual(row["original_resamples_used"], original_resamples)
                self.assertEqual(row["e9_call_chunk_used"], 7)
                self.assertEqual(row["original_call_chunk_used"], 7)

    def test_e4_combines_em_and_ratio_choice_stream(self):
        real_combined = audit.python_random_paired_em_ratio
        for mode, resamples, original_resamples, expected_calls in (
                ("smoke", 100, 25, 4), ("full", 20000, 5000, 2)):
            with self.subTest(mode=mode):
                calls = []
                case = self._case(True, "python_random_order", "fraction")
                with (mock.patch.object(audit, "run_bootstrap", side_effect=self._fake_bootstrap(calls)),
                      mock.patch.object(audit, "python_random_paired_em_ratio", wraps=real_combined) as combined):
                    report = audit.Report(mode)
                    audit.audit_per_example_case(report, case, mode, resamples, original_resamples, 7)
                self.assertEqual(len(calls), expected_calls)
                combined.assert_called_once()
                self.assertEqual(combined.call_args.args[5], resamples)
                result = case["audit"]
                self.assertEqual(result["original_em_statistic"], "paired_mean")
                self.assertEqual(result["original_call_statistic"], "paired_ratio")
                self.assertEqual(result["original_python_choice_count"], resamples * 2)
                self.assertEqual(result["original_resamples_used"], resamples)
                self.assertIsNone(result["original_chunk_requested"])
                self.assertIsNone(result["original_chunk_used"])
                self.assertIsNone(result["original_call_chunk_requested"])
                self.assertIsNone(result["original_call_chunk_used"])

    def test_outer_endpoint_source_and_zero_resample_reporting(self):
        lo, hi, d_em = -0.005, 0.01, 0.001
        verdicts = audit.verdict_grid(lo, hi)
        case = {
            "case_id": "synthetic/outer", "section": "table7_step_size_outer_fold",
            "row_name": "GRU s0", "comparison_name": "policy_vs_alpha1",
            "current_table": "Table 8", "current_label": "tab:alpha_confirm",
            "source_path": "alpha_confirm.json", "outer": True,
            "n_groups_reconstructed": 139, "e9_method": "stored_endpoints",
            "e9_seed": None, "e9_unit": "not_resampled_by_E9",
            "stored": {"n": 640, "d_em_pp": round(100 * d_em, 4),
                       "ci95_pp": [round(100 * lo, 4), round(100 * hi, 4)],
                       "verdicts": verdicts, "verdict": verdicts["-0.5"],
                       "per_example_available": False, "source": "alpha_confirm.json"},
            "original": {"ci95": [lo, hi], "d_em": d_em, "replay": False,
                         "reason": "missing paired outcomes", "n_outer": 640,
                         "lcb_pp": 100 * lo, "non_inferior": lo >= -0.005,
                         "resamples": 20000, "method": "python_random_order", "seed": 0,
                         "source": "alpha_confirm.json"},
        }
        report = audit.Report("smoke")
        audit.audit_outer_case(report, case)
        self.assertFalse(report.failures)
        row = audit.table_row(case, "smoke")
        self.assertEqual(row["e9_required_resamples"], 0)
        self.assertEqual(row["e9_resamples_used"], 0)
        self.assertEqual(row["original_required_resamples"], 0)
        self.assertEqual(row["original_resamples_used"], 0)
        self.assertEqual(row["source_protocol_resamples"], 20000)
        self.assertEqual(row["audit_original_status"], "not_replayable_missing_paired_outcomes")
        self.assertEqual(case["audit"]["source_metadata_comparison"], "match")
        compact = audit.compact_case_result(case)
        self.assertEqual(compact["source_protocol_resamples"], 20000)
        self.assertNotIn("original_resamples", compact)

        case["stored"]["source"] = "wrong.json"
        mismatch_report = audit.Report("smoke")
        audit.audit_outer_case(mismatch_report, case)
        self.assertTrue(mismatch_report.failures)
        self.assertEqual(case["audit"]["ci_comparison"],
                         "source_endpoints_match_at_stored_rounding")
        self.assertEqual(case["audit"]["source_metadata_comparison"], "mismatch")

    def test_direct_run_enforces_mode_counts_before_io(self):
        invalid = (
            ("full", 19999, 5000, 7), ("full", 20000, 4999, 7),
            ("smoke", 0, 25, 7), ("smoke", 20000, 25, 7),
            ("smoke", 100, 0, 7), ("smoke", 100, 5000, 7),
            ("smoke", 100, 25, 0), ("other", 100, 25, 7),
            ("smoke", 100.0, 25, 7), ("smoke", 100, 25.0, 7),
            ("smoke", 100, 25, 7.0), ("full", True, 5000, 7),
            ([], 100, 25, 7),
        )
        for mode, resamples, original_resamples, chunk in invalid:
            with self.subTest(mode=mode, resamples=resamples,
                              original_resamples=original_resamples, chunk=chunk):
                with self.assertRaises(audit.AuditError):
                    audit.run(mode, Path("unused.json"), Path("unused"),
                              Path("unused-manifest.json"), resamples, original_resamples, chunk)


class OutputTest(unittest.TestCase):
    def test_exclusive_json_create(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review_e9_test.json"
            audit.write_json_new(path, {"ok": True})
            with self.assertRaises(FileExistsError):
                audit.write_json_new(path, {"ok": False})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"ok": True})

    def test_output_path_collision_and_location_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            supp = root / "supp"
            results = root / "results"
            supp.mkdir()
            results.mkdir()
            with mock.patch.object(audit, "SUPP", supp), mock.patch.object(audit, "RESULTS", results):
                out = supp / "review_e9_smoke_audit.json"
                prefix = results / "review_e9_smoke_combined"
                audit.validate_output_paths("smoke", out, prefix)
                out.write_text("existing", encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    audit.validate_output_paths("smoke", out, prefix)
                with self.assertRaises(audit.AuditError):
                    audit.validate_output_paths("smoke", root / "elsewhere.json", prefix)

    def test_publication_serializes_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "review_e9_smoke_audit_v4.json"
            prefix = root / "review_e9_smoke_combined_v4"
            result = {"mode": "smoke", "bad": float("nan"), "limitations": []}
            with mock.patch.object(audit, "write_tables") as tables:
                with self.assertRaises(ValueError):
                    audit.publish_outputs(out, prefix, result, [{"case_id": "x"}])
            tables.assert_not_called()
            self.assertFalse(out.exists())
            self.assertFalse(Path(str(prefix) + ".csv").exists())

    def test_table_failure_cannot_leave_passed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "review_e9_smoke_audit_v4.json"
            prefix = root / "review_e9_smoke_combined_v4"
            Path(str(prefix) + ".md").mkdir()
            result = {"mode": "smoke", "passed": True, "limitations": []}
            with self.assertRaises(OSError):
                audit.publish_outputs(out, prefix, result, [{"case_id": "x"}])
            self.assertFalse(out.exists())

    def test_json_commit_failure_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "review_e9_smoke_audit_v4.json"
            prefix = root / "review_e9_smoke_combined_v4"
            result = {"mode": "smoke", "passed": True, "limitations": []}
            with (mock.patch.object(audit, "write_tables"),
                  mock.patch.object(audit, "write_text_new", side_effect=OSError("injected"))):
                with self.assertRaisesRegex(OSError, "injected"):
                    audit.publish_outputs(out, prefix, result, [{"case_id": "x"}])

    def test_current_paper_mapping(self):
        report = audit.Report("smoke")
        mapping = audit.audit_paper_mapping(report)
        self.assertFalse(report.failures)
        self.assertEqual(mapping["aux_numbers"]["tab:alpha_confirm"], 8)
        self.assertEqual(mapping["aux_numbers"]["tab:trans"], 9)
        self.assertEqual(mapping["aux_numbers"]["tab:opt5"], 7)


class ResourceGateTest(unittest.TestCase):
    def test_output_guards_and_direct_run_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            supp = Path(tmp)
            out = supp / "review_e9_resource_test.json"
            with mock.patch.object(audit, "SUPP", supp):
                self.assertEqual(resource_gate.validate_output(out), out.resolve())
                out.write_text("existing", encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    resource_gate.validate_output(out)
                with self.assertRaises(audit.AuditError):
                    resource_gate.validate_output(supp / "other.json")
        for kind, resamples, chunk in (("bad", 1, 1), ("gen", 0, 1),
                                       ("gen", True, 1), ("e4", 1, 0)):
            with self.subTest(kind=kind, resamples=resamples, chunk=chunk):
                with self.assertRaises(ValueError):
                    resource_gate.run(kind, resamples, chunk, True, Path("unused.json"))

    def test_peak_rss_observer_starts_and_stops(self):
        with resource_gate.PeakRSS(interval_seconds=0.001) as peak:
            block = bytearray(1024 * 1024)
            block[0] = 1
            self.assertGreaterEqual(peak.peak, 0)
        self.assertFalse(peak.thread.is_alive())
        self.assertGreater(peak.peak, 0)


if __name__ == "__main__":
    unittest.main()
