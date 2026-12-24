"""Independent, read-only audit of the stored E9 statistical supplement.

This module intentionally does not import the original E9 comparison/main
functions, tracer.bootstrap, Stage2/E4 bootstrap functions, torch, or a model.
It recomputes statistics from stored JSON/JSONL and COGS grouping inputs only.

Modes:
  smoke  Reduced resamples; deterministic/schema checks plus labelled reduced CIs.
  full   Fixed 20,000 E9/Stage2/E4 and 5,000 original-E8 resamples.

Every output is created exclusively and must use a new review_e9_* path.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import sys
import traceback
from pathlib import Path

import numpy as np

from tracer.data import VerbSkeletonGrouper, load_cogs

ROOT = Path(__file__).resolve().parents[1]
STAGE2 = ROOT / "runs" / "gate_exp" / "stage2"
SUPP = ROOT / "runs" / "gate_exp" / "supp"
DOCS = ROOT / "docs"
RESULTS = ROOT / "results"
DEFAULT_MANIFEST = DOCS / "review_e9_input_manifest_v2.json"
PINNED_MANIFEST_SHA256 = "4abff364e3692ac2312e8932241e849e7c542dde23d17e156610ee06c558ba58"
PINNED_FILE_COUNT = 125
ARCH = {"gru": "GRU", "rnn": "Vanilla RNN", "lstm": "LSTM", "t1": "Transformer"}
SEEDS = (0, 1, 2)
MARGINS_PP = (-1.0, -0.5, -0.25, -0.1, 0.0)
MARGIN_KEYS = tuple(f"{m:g}" for m in MARGINS_PP)
PRIMARY_MARGIN_PP = -0.5
E9_RESAMPLES = 20_000
E8_RESAMPLES = 5_000
VERDICTS = {"non-inferior", "worse", "inconclusive"}
E8_POLICIES = (
    "forced_e0", "forced_e1", "forced_e3", "halting", "gate0_only",
    "entropy_matched", "margin_matched", "random_matched_0",
    "random_matched_1", "random_matched_2",
)
SECTION_LABELS = {
    "table3_256_subset": ("Table 3", "tab:halt12"),
    "table7_step_size_outer_fold": ("Table 8", "tab:alpha_confirm"),
    "table8_step_size_transfer": ("Table 9", "tab:trans"),
    "table9_dev_set": ("Development prose", ""),
    "test_split": ("Table 4", "tab:testgen"),
    "gen_split": ("Table 4", "tab:testgen"),
}
EXPECTED_TABLE_NUMBERS = {
    "tab:halt12": 3, "tab:testgen": 4, "tab:opt5": 7,
    "tab:alpha_confirm": 8, "tab:trans": 9,
}


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relpath(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def margin_key(margin):
    return f"{margin:g}"


def verdict(lo, hi, margin):
    if lo >= margin:
        return "non-inferior"
    if hi < 0:
        return "worse"
    return "inconclusive"


def verdict_grid(lo, hi):
    return {margin_key(m): verdict(lo, hi, m / 100.0) for m in MARGINS_PP}


def exact_mcnemar(policy, reference):
    """Two-sided exact binomial McNemar using integer combinatorics."""
    a = np.asarray(policy, dtype=bool)
    b = np.asarray(reference, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired outcomes must be one-dimensional and equally sized")
    gain = int(np.sum(a & ~b))
    loss = int(np.sum(~a & b))
    discordant = gain + loss
    if discordant == 0:
        p_value = 1.0
    else:
        k = min(gain, loss)
        numerator = 2 * sum(math.comb(discordant, i) for i in range(k + 1))
        p_value = min(1.0, numerator / (1 << discordant))
    return {"gain": gain, "loss": loss, "n_discordant": discordant,
            "p_value": p_value}


def zero_discordance_upper95_pct(n):
    if type(n) is not int or n <= 0:
        raise ValueError("n must be a positive integer")
    return 100.0 * (1.0 - 0.05 ** (1.0 / n))


CHUNK_FIELD_NAMES = (
    "e9_chunk_requested", "e9_chunk_used",
    "e9_call_chunk_requested", "e9_call_chunk_used",
    "original_chunk_requested", "original_chunk_used",
    "original_call_chunk_requested", "original_call_chunk_used",
)


def chunks_by_case(cases):
    """Explicit nulls preserve not-applicable fields instead of dropping them."""
    return {
        case["case_id"]: {name: case["audit"].get(name) for name in CHUNK_FIELD_NAMES}
        for case in cases
    }


def p_value_close(actual, expected, rel_tol=1e-10):
    actual, expected = float(actual), float(expected)
    if actual == 0.0 or expected == 0.0:
        return actual == expected
    return math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=0.0)


def close(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
    return math.isclose(float(actual), float(expected),
                        rel_tol=rel_tol, abs_tol=abs_tol)


def rounded(actual, expected, digits):
    return round(float(actual), digits) == expected


class AuditError(RuntimeError):
    pass


class Report:
    def __init__(self, mode):
        self.mode = mode
        self.checks = []
        self.failures = []
        self.warnings = []
        self.text_findings = []
        self.method_differences = []
        self.info = []

    def check(self, name, passed, details=None, critical=True):
        entry = {"name": name, "passed": bool(passed)}
        if details is not None:
            entry["details"] = details
        self.checks.append(entry)
        if not passed:
            (self.failures if critical else self.warnings).append(entry)
        return bool(passed)

    def require(self, name, passed, details=None):
        if not self.check(name, passed, details):
            raise AuditError(name)

    def warn(self, name, details):
        self.warnings.append({"name": name, "details": details})

    def text_finding(self, name, details, severity="critical_text"):
        self.text_findings.append({
            "name": name, "severity": severity, "details": details,
            "handling": "later reviewed text cycle; not edited in cycle B",
        })

    def method_difference(self, name, details):
        self.method_differences.append({"name": name, "details": details})

    def as_dict(self):
        return {
            "script": "review_e9_audit", "mode": self.mode,
            "passed": not self.failures,
            "n_checks": len(self.checks), "checks": self.checks,
            "failures": self.failures, "warnings": self.warnings,
            "text_findings": self.text_findings,
            "method_differences": self.method_differences,
            "info": self.info,
            "scope_note": "passed covers audit execution and numerical reproduction, not scientific claim strength",
        }


MAX_BOOTSTRAP_BYTES = 128 * 1024 ** 2
_STATISTIC_COLUMNS = {"mean": 1, "paired_mean": 2, "ratio": 2,
                      "paired_ratio": 2, "paired_em_ratio": 4}


def _prepare(values, groups, statistic):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("values must be a nonempty vector or matrix")
    if statistic not in _STATISTIC_COLUMNS:
        raise ValueError(f"unknown statistic: {statistic}")
    if x.shape[1] != _STATISTIC_COLUMNS[statistic]:
        raise ValueError(f"{statistic} needs {_STATISTIC_COLUMNS[statistic]} columns")
    n = x.shape[0]
    if groups is None:
        ids = np.arange(n, dtype=np.int64)
        n_groups = n
    else:
        if len(groups) != n:
            raise ValueError("groups and values must have equal lengths")
        labels = {}
        ids = np.empty(n, dtype=np.int64)
        for i, group in enumerate(groups):
            if not isinstance(group, str) or not group:
                raise ValueError("group keys must be nonempty strings")
            ids[i] = labels.setdefault(group, len(labels))
        n_groups = len(labels)
    sums = np.zeros((n_groups, x.shape[1]), dtype=np.float64)
    np.add.at(sums, ids, x)
    sizes = np.bincount(ids, minlength=n_groups).astype(np.float64)
    return x, sums, sizes


def _point(sums, sizes, statistic):
    total = sums.sum(axis=0)
    n = sizes.sum()
    if statistic == "mean":
        return float(total[0] / n)
    if statistic == "paired_mean":
        return float(total[0] / n - total[1] / n)
    if statistic == "ratio":
        return float(total[0] / max(total[1], 1e-12))
    if statistic == "paired_ratio":
        return float((total[0] / n) / (total[1] / n))
    raise ValueError(f"point is handled separately for {statistic}")


def _statistic_values(num, den, statistic):
    if statistic == "mean":
        return num[:, 0] / den
    if statistic == "paired_mean":
        return num[:, 0] / den - num[:, 1] / den
    if statistic == "ratio":
        return num[:, 0] / np.maximum(num[:, 1], 1e-12)
    if statistic == "paired_ratio":
        return (num[:, 0] / den) / (num[:, 1] / den)
    raise ValueError(f"vector statistic is not supported: {statistic}")


def _statistic_scalar(num, den, statistic):
    if statistic == "mean":
        return num[0] / den
    if statistic == "paired_mean":
        return num[0] / den - num[1] / den
    if statistic == "ratio":
        return num[0] / max(num[1], 1e-12)
    if statistic == "paired_ratio":
        return (num[0] / den) / (num[1] / den)
    raise ValueError(f"scalar statistic is not supported: {statistic}")


def adaptive_chunk(n_groups, n_columns, requested, adaptive=True):
    if requested <= 0:
        raise ValueError("chunk must be positive")
    if not adaptive:
        return requested
    bytes_per_replicate = n_groups * 8 * (1 + n_columns)
    return max(1, min(requested, MAX_BOOTSTRAP_BYTES // bytes_per_replicate))


def _finish_order_statistic(out, n_resamples):
    out = np.sort(np.asarray(out, dtype=np.float64))
    return float(out[int(0.025 * n_resamples)]), float(out[int(0.975 * n_resamples)])


def numpy_percentile_bootstrap(values, groups, n_resamples, seed=0,
                               statistic="mean", chunk=2000, adaptive=True):
    """Independent default_rng/percentile engine used by E9 and original E8."""
    if type(n_resamples) is not int or n_resamples <= 0 or chunk <= 0:
        raise ValueError("invalid resample count or chunk")
    x, sums, sizes = _prepare(values, groups, statistic)
    n_groups = len(sizes)
    chunk_used = adaptive_chunk(n_groups, x.shape[1], chunk, adaptive)
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        size = min(chunk_used, n_resamples - done)
        pick = rng.integers(0, n_groups, size=(size, n_groups))
        num = sums[pick].sum(axis=1)
        den = sizes[pick].sum(axis=1)
        out[done:done + size] = _statistic_values(num, den, statistic)
        done += size
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"point": _point(sums, sizes, statistic), "lo": float(lo), "hi": float(hi),
            "chunk_requested": chunk, "chunk_used": chunk_used, "adaptive": bool(adaptive)}


def randomstate_order_bootstrap(values, groups, n_resamples, seed=0,
                                statistic="mean", chunk=2000, adaptive=True):
    """Independent RandomState + sorted-order endpoint engine for Stage2.

    RandomState.choice(labels) and randint(0, n_groups) have the same draw
    sequence; tests compare this vectorized engine to a naive choice/row loop.
    """
    if type(n_resamples) is not int or n_resamples <= 0 or chunk <= 0:
        raise ValueError("invalid resample count or chunk")
    x, sums, sizes = _prepare(values, groups, statistic)
    n_groups = len(sizes)
    chunk_used = adaptive_chunk(n_groups, x.shape[1], chunk, adaptive)
    rng = np.random.RandomState(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        size = min(chunk_used, n_resamples - done)
        pick = rng.randint(0, n_groups, size=(size, n_groups))
        num = sums[pick].sum(axis=1)
        den = sizes[pick].sum(axis=1)
        out[done:done + size] = _statistic_values(num, den, statistic)
        done += size
    lo, hi = _finish_order_statistic(out, n_resamples)
    return {"point": _point(sums, sizes, statistic), "lo": lo, "hi": hi,
            "chunk_requested": chunk, "chunk_used": chunk_used, "adaptive": bool(adaptive)}


def python_random_order_bootstrap(values, groups, n_resamples, seed=0,
                                  statistic="mean"):
    """Independent Python random.Random + sorted-order engine for E4/outer."""
    if type(n_resamples) is not int or n_resamples <= 0:
        raise ValueError("invalid resample count")
    _, sums, sizes = _prepare(values, groups, statistic)
    n_groups = len(sizes)
    rng = random.Random(seed)
    group_ids = tuple(range(n_groups))
    out = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        # choice depends only on len(sequence), so integer IDs reproduce the
        # original choice(group_labels) stream without string lookups.
        pick = [rng.choice(group_ids) for _ in range(n_groups)]
        num = sums[pick].sum(axis=0)
        den = sizes[pick].sum()
        out[r] = _statistic_scalar(num, den, statistic)
    lo, hi = _finish_order_statistic(out, n_resamples)
    return {"point": _point(sums, sizes, statistic), "lo": lo, "hi": hi,
            "choice_count": n_resamples * n_groups}


def python_random_paired_em_ratio(policy, reference, policy_calls, reference_calls,
                                  groups, n_resamples, seed=0):
    """Original E4 boot_ci_pairs semantics with one shared draw per replicate."""
    if type(n_resamples) is not int or n_resamples <= 0:
        raise ValueError("invalid resample count")
    values = np.column_stack([policy, reference, policy_calls, reference_calls])
    _, sums, sizes = _prepare(values, groups, "paired_em_ratio")
    n_groups = len(sizes)
    rng = random.Random(seed)
    group_ids = tuple(range(n_groups))
    em_out = np.empty(n_resamples, dtype=np.float64)
    ratio_out = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        pick = [rng.choice(group_ids) for _ in range(n_groups)]
        num = sums[pick].sum(axis=0)
        den = sizes[pick].sum()
        em_out[r] = num[0] / den - num[1] / den
        ratio_out[r] = (num[2] / den) / (num[3] / den)
    em_lo, em_hi = _finish_order_statistic(em_out, n_resamples)
    ratio_lo, ratio_hi = _finish_order_statistic(ratio_out, n_resamples)
    total = sums.sum(axis=0)
    n = sizes.sum()
    return {
        "em": {"point": float(total[0] / n - total[1] / n), "lo": em_lo, "hi": em_hi},
        "ratio": {"point": float((total[2] / n) / (total[3] / n)),
                  "lo": ratio_lo, "hi": ratio_hi},
        "choice_count": n_resamples * n_groups,
    }


def run_bootstrap(method, values, groups, n_resamples, seed, statistic="mean",
                  chunk=2000, adaptive=True):
    if method == "default_rng_percentile":
        return numpy_percentile_bootstrap(values, groups, n_resamples, seed,
                                          statistic, chunk, adaptive)
    if method == "randomstate_order":
        return randomstate_order_bootstrap(values, groups, n_resamples, seed,
                                           statistic, chunk, adaptive)
    if method == "python_random_order":
        return python_random_order_bootstrap(values, groups, n_resamples, seed, statistic)
    raise ValueError(f"unknown bootstrap method: {method}")


def _binary_vector(value, n, label, errors):
    if not isinstance(value, list) or len(value) != n:
        errors.append(f"{label}: expected list of length {n}")
        return
    for i, item in enumerate(value):
        if type(item) is not int or item not in (0, 1):
            errors.append(f"{label}[{i}]: expected integer 0/1, got {item!r}")
            return


def _positive_int(value):
    return type(value) is int and value > 0


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _finite_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(_finite_number(x) for x in value)


def validate_jsonl_schema(path, kind, expected_groups, expected_categories=None):
    """Streaming schema validation; does not retain large official-split files."""
    errors = []
    count = 0
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            i = count
            count += 1
            try:
                record = json.loads(line)
            except Exception as exc:
                errors.append(f"line {line_no}: invalid JSON: {exc}")
                continue
            if not isinstance(record, dict):
                errors.append(f"line {line_no}: record is not an object")
                continue
            if i >= len(expected_groups):
                errors.append(f"line {line_no}: excess record")
                continue
            if kind == "e4":
                if set(record) != {"idx", "group", "em", "ncell", "base_em", "base_ncell"}:
                    errors.append(f"line {line_no}: wrong E4 fields")
                    continue
                if type(record["idx"]) is not int or record["idx"] != i:
                    errors.append(f"line {line_no}: idx={record['idx']!r} expected integer {i}")
                for key in ("em", "base_em"):
                    if type(record[key]) is not int or record[key] not in (0, 1):
                        errors.append(f"line {line_no}: invalid {key}")
                for key in ("ncell", "base_ncell"):
                    if not _positive_int(record[key]):
                        errors.append(f"line {line_no}: invalid {key}")
            elif kind == "e8":
                if set(record) != {"line", "group", "cat", "pol"}:
                    errors.append(f"line {line_no}: wrong E8 fields")
                    continue
                if type(record["line"]) is not int or record["line"] != i:
                    errors.append(f"line {line_no}: line={record['line']!r} expected integer {i}")
                if not isinstance(record["pol"], dict) or set(record["pol"]) != set(E8_POLICIES):
                    errors.append(f"line {line_no}: wrong policy set")
                    continue
                for name, value in record["pol"].items():
                    if (not isinstance(value, list) or len(value) != 2
                            or type(value[0]) is not int or value[0] not in (0, 1)
                            or not _positive_int(value[1])):
                        errors.append(f"line {line_no}: invalid policy {name}")
                if expected_categories is not None and record["cat"] != expected_categories[i]:
                    errors.append(f"line {line_no}: category mismatch")
            else:
                raise ValueError(kind)
            if record.get("group") != expected_groups[i]:
                errors.append(f"line {line_no}: group mismatch")
            if len(errors) >= 30:
                break
    if count != len(expected_groups):
        errors.append(f"row count {count} != {len(expected_groups)}")
    return errors


def expected_layout():
    layout = {}
    layout["table3_256_subset"] = {
        f"{label} s{seed}": ("halting_vs_forced_e3", "halting_vs_forced_e1")
        for label in ARCH.values() for seed in SEEDS
    }
    layout["table7_step_size_outer_fold"] = {
        f"GRU s{seed}": ("policy_vs_alpha1",) for seed in SEEDS
    }
    layout["table8_step_size_transfer"] = {
        f"{ARCH[arch]} s{seed}": ("policy_vs_alpha1",)
        for arch in ("rnn", "lstm", "t1") for seed in SEEDS
    }
    layout["table9_dev_set"] = {
        f"GRU s{seed}": ("halting_vs_base",) for seed in SEEDS
    }
    for section in ("test_split", "gen_split"):
        layout[section] = {
            f"GRU s{seed}": ("halting_vs_forced_e3", "halting_vs_forced_e1")
            for seed in SEEDS
        }
    return layout


def validate_e9_report(report):
    if not isinstance(report, dict):
        return ["top-level report is not an object"]
    errors = []
    for key in ("script", "n_resamples", "margins_pp", "primary_margin_pp",
                "note", "example_size_pp", "tables", "sensitivity_grid"):
        if key not in report:
            errors.append(f"missing top-level {key}")
    if errors:
        return errors
    if report["script"] != "e9_stats_sensitivity":
        errors.append("wrong script")
    if type(report["n_resamples"]) is not int or report["n_resamples"] != E9_RESAMPLES:
        errors.append("wrong resample count")
    if (not isinstance(report["margins_pp"], list)
            or not all(_finite_number(x) for x in report["margins_pp"])
            or report["margins_pp"] != list(MARGINS_PP)
            or not _finite_number(report["primary_margin_pp"])
            or report["primary_margin_pp"] != PRIMARY_MARGIN_PP):
        errors.append("wrong margin grid")
    if not isinstance(report["note"], str) or not report["note"]:
        errors.append("invalid note")
    example_sizes = report["example_size_pp"]
    expected_sizes = {"subset_256": round(100 / 256, 4),
                      "dev_and_test_3000": round(100 / 3000, 4),
                      "gen_21000": round(100 / 21000, 4)}
    if not isinstance(example_sizes, dict) or set(example_sizes) != set(expected_sizes):
        errors.append("invalid example sizes")
    else:
        for key, expected in expected_sizes.items():
            value = example_sizes[key]
            if not _finite_number(value) or value != expected:
                errors.append(f"invalid example size {key}: expected {expected}")
    tables = report["tables"]
    grid = report["sensitivity_grid"]
    if not isinstance(tables, dict) or not isinstance(grid, dict):
        errors.append("tables/grid are not objects")
        return errors
    layout = expected_layout()
    if set(tables) != set(layout):
        errors.append("table section set mismatch")
    comparison_count = 0
    for section, rows in layout.items():
        stored_rows = tables.get(section, {})
        if not isinstance(stored_rows, dict) or set(stored_rows) != set(rows):
            errors.append(f"{section}: row set mismatch")
            continue
        for row_name, comparisons in rows.items():
            stored_comparisons = stored_rows[row_name]
            if not isinstance(stored_comparisons, dict) or set(stored_comparisons) != set(comparisons):
                errors.append(f"{section}/{row_name}: comparison set mismatch")
                continue
            for comparison_name in comparisons:
                comparison_count += 1
                cell = stored_comparisons[comparison_name]
                label = f"{section}/{row_name}/{comparison_name}"
                if not isinstance(cell, dict):
                    errors.append(f"{label}: comparison is not an object")
                    continue
                outer = section == "table7_step_size_outer_fold"
                required = {"n", "d_em_pp", "ci95_pp", "verdicts", "verdict"}
                if outer:
                    required |= {"source", "per_example_available"}
                else:
                    required |= {"n_groups", "policy_em_pct", "reference_em_pct",
                                 "loss_pairs", "gain_pairs", "n_discordant", "mcnemar_p"}
                if not required <= set(cell):
                    errors.append(f"{label}: missing {sorted(required - set(cell))}")
                    continue
                if type(cell["n"]) is not int or cell["n"] <= 0:
                    errors.append(f"{label}: invalid n")
                if not _finite_number(cell["d_em_pp"]):
                    errors.append(f"{label}: invalid d_em_pp")
                if (not isinstance(cell["ci95_pp"], list) or len(cell["ci95_pp"]) != 2
                        or not all(_finite_number(x) for x in cell["ci95_pp"])):
                    errors.append(f"{label}: invalid CI")
                verdicts = cell["verdicts"]
                if (not isinstance(verdicts, dict)
                        or set(verdicts) != set(MARGIN_KEYS)
                        or any(not isinstance(value, str) or value not in VERDICTS
                               for value in verdicts.values())):
                    errors.append(f"{label}: invalid verdict grid")
                else:
                    primary = cell["verdict"]
                    if (not isinstance(primary, str) or primary not in VERDICTS
                            or primary != verdicts[margin_key(PRIMARY_MARGIN_PP)]):
                        errors.append(f"{label}: primary verdict mismatch")
                if outer:
                    if cell["per_example_available"] is not False:
                        errors.append(f"{label}: outer must be endpoint-only")
                    if not isinstance(cell["source"], str) or not cell["source"]:
                        errors.append(f"{label}: invalid outer source")
                else:
                    if type(cell["n_groups"]) is not int or cell["n_groups"] <= 0:
                        errors.append(f"{label}: invalid n_groups")
                    for key in ("policy_em_pct", "reference_em_pct"):
                        if not _finite_number(cell[key]) or not 0 <= cell[key] <= 100:
                            errors.append(f"{label}: invalid {key}")
                    discordance_valid = True
                    for key in ("loss_pairs", "gain_pairs", "n_discordant"):
                        if type(cell[key]) is not int or cell[key] < 0:
                            errors.append(f"{label}: invalid {key}")
                            discordance_valid = False
                    if (discordance_valid
                            and cell["n_discordant"] != cell["loss_pairs"] + cell["gain_pairs"]):
                        errors.append(f"{label}: discordance sum mismatch")
                    if not _finite_number(cell["mcnemar_p"]) or not 0 <= cell["mcnemar_p"] <= 1:
                        errors.append(f"{label}: invalid p-value")
                    zero_field = "discordance_rate_upper95_pct" in cell
                    if zero_field != (cell["n_discordant"] == 0):
                        errors.append(f"{label}: zero-upper field presence mismatch")
                    if zero_field and (not _finite_number(cell["discordance_rate_upper95_pct"])
                                       or cell["discordance_rate_upper95_pct"] < 0):
                        errors.append(f"{label}: invalid zero upper bound")
                needs_calls = section in {"table9_dev_set", "test_split", "gen_split"}
                if needs_calls:
                    call = cell.get("call_ratio")
                    if not isinstance(call, dict) or not {"ratio", "ci95"} <= set(call):
                        errors.append(f"{label}: missing call ratio")
                    elif (not _finite_number(call["ratio"]) or call["ratio"] <= 0
                          or not isinstance(call["ci95"], list) or len(call["ci95"]) != 2
                          or not all(_finite_number(x) and x > 0 for x in call["ci95"])):
                        errors.append(f"{label}: invalid call ratio")
                elif "call_ratio" in cell:
                    errors.append(f"{label}: unexpected call ratio")
    if comparison_count != 51:
        errors.append(f"comparison count {comparison_count} != 51")
    if set(grid) != set(MARGIN_KEYS):
        errors.append("sensitivity grid margins mismatch")
        return errors
    expected_grid_sizes = {"table3_256_subset": 12, "table7_step_size_outer_fold": 3,
                           "table8_step_size_transfer": 9, "table9_dev_set": 3,
                           "test_split": 6, "gen_split": 6}
    for margin in MARGIN_KEYS:
        if not isinstance(grid[margin], dict) or set(grid[margin]) != set(layout):
            errors.append(f"sensitivity grid sections mismatch at {margin}")
            continue
        for section, counts in grid[margin].items():
            if (not isinstance(counts, dict) or set(counts) != VERDICTS
                    or any(type(v) is not int or v < 0 for v in counts.values())):
                errors.append(f"invalid grid counts {margin}/{section}")
            elif sum(counts.values()) != expected_grid_sizes[section]:
                errors.append(f"grid total mismatch {margin}/{section}")
    return errors


def verify_input_manifest(report, path):
    resolved = Path(path).resolve()
    report.require("manifest_path_pinned", resolved == DEFAULT_MANIFEST.resolve(),
                   {"actual": str(resolved), "expected": str(DEFAULT_MANIFEST.resolve())})
    manifest_bytes = resolved.read_bytes()
    manifest_digest = sha256_bytes(manifest_bytes)
    report.require("manifest_sha256_pinned", manifest_digest == PINNED_MANIFEST_SHA256,
                   {"actual": manifest_digest, "expected": PINNED_MANIFEST_SHA256})
    # Hash and parse the same immutable byte string; never re-read the manifest
    # to establish a second baseline after validation.
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        report.require("input_manifest", False, ["manifest top level is not an object"])
    errors = []
    records = manifest.get("files")
    if type(manifest.get("version")) is not int or manifest.get("version") != 2:
        errors.append("manifest version mismatch")
    if (not isinstance(records, list) or not records
            or type(manifest.get("file_count")) is not int
            or manifest.get("file_count") != PINNED_FILE_COUNT
            or len(records) != PINNED_FILE_COUNT):
        errors.append("manifest is empty or does not have the pinned file count")
        records = records if isinstance(records, list) else []
    actual = {}
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            errors.append("non-object file record")
            continue
        relative = record.get("path")
        if not isinstance(relative, str) or not relative:
            errors.append("missing relative path")
            continue
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts or rel.as_posix() != relative:
            errors.append(f"unsafe path {relative}")
            continue
        if relative in seen:
            errors.append(f"duplicate path {relative}")
            continue
        seen.add(relative)
        input_path = (ROOT / rel).resolve()
        try:
            input_path.relative_to(ROOT.resolve())
        except ValueError:
            errors.append(f"path escapes root {relative}")
            continue
        if not input_path.is_file():
            errors.append(f"missing {relative}")
            continue
        raw = input_path.read_bytes()
        digest = sha256_bytes(raw)
        actual[relative] = digest
        if (type(record.get("bytes")) is not int or record["bytes"] < 0
                or len(raw) != record["bytes"] or digest != record.get("sha256")):
            errors.append(f"hash/bytes mismatch {relative}")
        if not isinstance(record.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
            errors.append(f"invalid sha256 field {relative}")
        if "sha256_crlf_to_lf" in record:
            normalized = sha256_bytes(raw.replace(b"\r\n", b"\n"))
            if normalized != record["sha256_crlf_to_lf"]:
                errors.append(f"normalized hash mismatch {relative}")
    if len(seen) != PINNED_FILE_COUNT:
        errors.append(f"unique safe path count {len(seen)} != {PINNED_FILE_COUNT}")
    path_set_digest = sha256_bytes("\n".join(sorted(seen)).encode("utf-8"))
    report.require("input_manifest", not errors,
                   {"files": len(actual), "unique_paths": len(seen),
                    "path_set_sha256": path_set_digest, "errors": errors[:30]})
    return manifest, actual, manifest_digest


def verify_input_hashes_unchanged(report, manifest, before, extra_before=None):
    errors = []
    for record in manifest["files"]:
        relative = record["path"]
        digest = sha256_path(ROOT / relative)
        if before.get(relative) != digest:
            errors.append(relative)
    for path, expected in (extra_before or {}).items():
        if sha256_path(path) != expected:
            errors.append(str(path))
    return report.check("input_hashes_unchanged", not errors, {"changed": errors})


def build_group_context():
    pairs = {
        split: load_cogs(ROOT / "data" / "cogs" / f"{split}.tsv")
        for split in ("train", "dev", "test", "gen")
    }
    grouper = VerbSkeletonGrouper(pairs["train"])
    groups = {split: [grouper(row[0]) for row in rows] for split, rows in pairs.items()}
    cogs_manifest = read_json(ROOT / "configs" / "cogs_manifest.json")
    data_info = {}
    for split, rows in pairs.items():
        raw = (ROOT / "data" / "cogs" / f"{split}.tsv").read_bytes()
        normalized = sha256_bytes(raw.replace(b"\r\n", b"\n"))
        data_info[split] = {
            "rows": len(rows), "raw_sha256": sha256_bytes(raw),
            "normalized_sha256": normalized,
            "manifest_sha256": cogs_manifest[split]["sha256"],
            "manifest_rows": cogs_manifest[split]["rows"],
        }
    return pairs, groups, data_info


def gate_rows(pairs, groups):
    split = read_json(ROOT / "configs" / "gate_split.json")["manifest"]["split"]
    rows = []
    for i, (src, tgt, cat) in enumerate(pairs["train"]):
        if split[str(i)] == "gate_train":
            rows.append({"idx": i, "src": src, "gold": tgt, "cat": cat,
                         "group": groups["train"][i]})
    return rows


def balanced_256(rows):
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)
    names = sorted(by_group)
    selected, i = [], 0
    while len(selected) < 256:
        for name in names:
            if i < len(by_group[name]) and len(selected) < 256:
                selected.append(by_group[name][i])
            if len(selected) >= 256:
                break
        i += 1
    return selected


def fold4_outer(rows, seed):
    names = sorted({row["group"] for row in rows})
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(names))
    fold = {names[i]: i % 5 for i in order}
    return [row for row in rows if fold[row["group"]] == 4]


def validate_balanced_manifest(report, selected):
    stored = read_json(STAGE2 / "crossarch_eval_manifest.json")
    expected = {
        "sample_indices": [r["idx"] for r in selected],
        "group_keys": [r["group"] for r in selected],
        "sources": [r["src"] for r in selected],
        "golds": [r["gold"] for r in selected],
    }
    errors = []
    if stored.get("n_samples") != 256 or stored.get("n_unique_groups") != 256:
        errors.append("manifest counts")
    for key, value in expected.items():
        if stored.get(key) != value:
            errors.append(key)
    report.require("balanced_256_manifest", not errors, errors)
    return stored


def validate_outer_folds(report, rows):
    result = {}
    for seed in SEEDS:
        outer = fold4_outer(rows, seed)
        first = outer[:640]
        corroboration = read_jsonl(ROOT / "runs" / "gate_exp" / "p3r" / "p3r3" /
                                   f"p3r3_1793872722_s{seed}_per_sample.jsonl")
        same_ids = [r["idx"] for r in outer] == [r["idx"] for r in corroboration]
        same_groups = [r["group"] for r in outer] == [r["group"] for r in corroboration]
        report.require(f"outer_fold_s{seed}",
                       len(outer) == 645 and len({r["group"] for r in outer}) == 140
                       and len(first) == 640 and len({r["group"] for r in first}) == 139
                       and same_ids and same_groups,
                       {"n": len(outer), "groups": len({r['group'] for r in outer}),
                        "first640_groups": len({r['group'] for r in first}),
                        "p3r3_id_order_match": same_ids, "p3r3_group_order_match": same_groups,
                        "note": "P3R3 corroborates row order only; its outcomes are a different policy"})
        result[seed] = {"all": outer, "first640": first,
                        "n_groups_first640": len({r["group"] for r in first})}
    return result


def load_stage2_eval(report, arch, seed, n=256):
    path = STAGE2 / f"{arch}_eval_s{seed}.json"
    data = read_json(path)
    errors = []
    if not isinstance(data, dict):
        report.require(f"stage2_schema_{arch}_s{seed}", False, "evaluation is not an object")
        return data
    if (type(data.get("seed")) is not int or data.get("seed") != seed
            or type(data.get("n_eval_samples")) is not int or data.get("n_eval_samples") != n):
        errors.append("seed/n_eval_samples")
    forced = data.get("forced_per_sample", {})
    if not isinstance(forced, dict) or set(forced) != {"0", "1", "2", "3"}:
        errors.append("forced depth keys")
        forced = {}
    for depth, values in forced.items():
        _binary_vector(values, n, f"forced_{depth}", errors)
    forced_n_cell = data.get("forced_n_cell", {})
    if not isinstance(forced_n_cell, dict) or set(forced_n_cell) != {"0", "1", "2", "3"}:
        errors.append("forced_n_cell keys")
        forced_n_cell = {}
    for depth, value in forced_n_cell.items():
        if not _finite_number(value) or value <= 0:
            errors.append(f"forced_n_cell[{depth}]")
    halting = data.get("halting", {})
    if not isinstance(halting, dict):
        errors.append("halting is not an object")
        halting = {}
    _binary_vector(halting.get("per_sample"), n, "halting", errors)
    if (not _finite_number(halting.get("tau0")) or halting.get("tau0") != 0.85
            or not _finite_number(halting.get("tau1")) or halting.get("tau1") != 0.90):
        errors.append("halting thresholds")
    if type(halting.get("n")) is not int or halting["n"] != n:
        errors.append("halting n")
    if not _finite_number(halting.get("n_cell_mean")) or halting["n_cell_mean"] <= 0:
        errors.append("halting n_cell_mean")
    if not _finite_number(halting.get("vs_forced_e3_diff")):
        errors.append("halting vs_forced_e3_diff")
    if not _finite_pair(halting.get("vs_forced_e3_ci95")):
        errors.append("halting vs_forced_e3_ci95")
    transfer = data.get("alpha_transfer", {})
    if not isinstance(transfer, dict):
        errors.append("alpha_transfer is not an object")
        transfer = {}
    _binary_vector(transfer.get("per_sample"), n, "alpha_transfer", errors)
    if type(transfer.get("n")) is not int or transfer["n"] != n:
        errors.append("alpha_transfer n")
    if not _finite_number(transfer.get("vs_forced_e3_diff")):
        errors.append("alpha_transfer vs_forced_e3_diff")
    if not _finite_pair(transfer.get("vs_forced_e3_ci95")):
        errors.append("alpha_transfer vs_forced_e3_ci95")
    genotype = transfer.get("genotype")
    if (not isinstance(genotype, list) or len(genotype) != 5
            or not all(_finite_number(x) for x in genotype)):
        errors.append("transfer genotype")
    report.require(f"stage2_schema_{arch}_s{seed}", not errors,
                   {"path": relpath(path), "errors": errors[:20]})
    return data


def validate_alpha_confirm(report):
    path = STAGE2 / "alpha_confirm.json"
    data = read_json(path)
    errors = []
    if not isinstance(data, dict):
        errors.append("alpha_confirm is not an object")
    else:
        if set(data) != {str(seed) for seed in SEEDS}:
            errors.append("alpha seed set")
        for seed in SEEDS:
            cell = data.get(str(seed))
            label = f"alpha s{seed}"
            if not isinstance(cell, dict):
                errors.append(f"{label} is not an object")
                continue
            for key in ("best_inner_em", "em_diff", "lcb_pp"):
                if not _finite_number(cell.get(key)):
                    errors.append(f"{label} {key}")
            if not _finite_pair(cell.get("em_diff_ci95")):
                errors.append(f"{label} em_diff_ci95")
            if type(cell.get("n_outer")) is not int or cell["n_outer"] != 640:
                errors.append(f"{label} n_outer")
            if type(cell.get("non_inferior")) is not bool:
                errors.append(f"{label} non_inferior")
            if not isinstance(cell.get("best_algo"), str) or not cell["best_algo"]:
                errors.append(f"{label} best_algo")
    report.require("alpha_confirm_schema", not errors,
                   {"path": relpath(path), "errors": errors})
    return data


def validate_all_record_schemas(report, groups, pairs):
    for seed in SEEDS:
        path = SUPP / f"e4_dev_per_sample_s{seed}.jsonl"
        errors = validate_jsonl_schema(path, "e4", groups["dev"])
        report.require(f"e4_schema_s{seed}", not errors,
                       {"path": relpath(path), "errors": errors})
    for split in ("test", "gen"):
        categories = [row[2] for row in pairs[split]]
        for seed in SEEDS:
            path = SUPP / f"e8_test_gen_baselines_per_sample_{split}_s{seed}.jsonl"
            errors = validate_jsonl_schema(path, "e8", groups[split], categories)
            report.require(f"e8_schema_{split}_s{seed}", not errors,
                           {"path": relpath(path), "errors": errors})


def validate_summary_metadata(report, e4_summary, e8_summary, groups, pairs):
    e4_errors = []
    if not isinstance(e4_summary, dict):
        e4_errors.append("E4 summary is not an object")
    else:
        if type(e4_summary.get("n")) is not int or e4_summary["n"] != len(pairs["dev"]):
            e4_errors.append("E4 n")
        if type(e4_summary.get("n_groups")) is not int or e4_summary["n_groups"] != len(set(groups["dev"])):
            e4_errors.append("E4 n_groups")
        if type(e4_summary.get("boot_n")) is not int or e4_summary["boot_n"] != E9_RESAMPLES:
            e4_errors.append("E4 boot_n")
        if e4_summary.get("criterion") != "LCB95(dEM) >= -0.5pp":
            e4_errors.append("E4 criterion")
        expected_depths = {"0": 3, "1": 3, "2": 1}
        depths = e4_summary.get("frozen_depths")
        if (not isinstance(depths, dict) or set(depths) != set(expected_depths)
                or any(type(depths.get(key)) is not int or depths[key] != expected
                       for key, expected in expected_depths.items())):
            e4_errors.append("E4 frozen depths")
        raw_dev = (ROOT / "data" / "raw" / "COGS" / "dev.tsv").read_bytes()
        if (e4_summary.get("data") != "data/raw/COGS/dev.tsv"
                or e4_summary.get("sha256_16") != sha256_bytes(raw_dev)[:16]):
            e4_errors.append("E4 raw dev path/hash")
        seeds = e4_summary.get("seeds", {})
        if not isinstance(seeds, dict) or set(seeds) != {"0", "1", "2"}:
            e4_errors.append("E4 seed set")
            seeds = {}
        for seed in SEEDS:
            cell = seeds.get(str(seed), {})
            if not isinstance(cell, dict):
                e4_errors.append(f"E4 s{seed} is not an object")
                continue
            if (type(cell.get("baseline_depth")) is not int
                    or cell["baseline_depth"] != expected_depths[str(seed)]):
                e4_errors.append(f"E4 s{seed} baseline depth")
            if type(cell.get("non_inferior")) is not bool:
                e4_errors.append(f"E4 s{seed} non_inferior type")
            for key in ("em_diff", "lcb_pp", "ncell_ratio"):
                if not _finite_number(cell.get(key)):
                    e4_errors.append(f"E4 s{seed} {key}")
            for key in ("em_diff_ci95", "ncell_ratio_ci95"):
                value = cell.get(key)
                if (not isinstance(value, list) or len(value) != 2
                        or not all(_finite_number(x) for x in value)):
                    e4_errors.append(f"E4 s{seed} {key}")
            if isinstance(cell.get("em_diff_ci95"), list) and len(cell["em_diff_ci95"]) == 2:
                lo = cell["em_diff_ci95"][0]
                if _finite_number(lo) and _finite_number(cell.get("lcb_pp")):
                    if not close(cell["lcb_pp"], 100 * lo):
                        e4_errors.append(f"E4 s{seed} lcb_pp")
                    if type(cell.get("non_inferior")) is not bool or cell["non_inferior"] != (lo >= -0.005):
                        e4_errors.append(f"E4 s{seed} non_inferior")
    report.require("e4_summary_metadata", not e4_errors, e4_errors)

    e8_errors = []
    if not isinstance(e8_summary, dict):
        e8_errors.append("E8 summary is not an object")
    else:
        arguments = e8_summary.get("arguments", {})
        if not isinstance(arguments, dict):
            e8_errors.append("E8 arguments")
            arguments = {}
        if type(arguments.get("resamples")) is not int or arguments["resamples"] != E8_RESAMPLES:
            e8_errors.append("E8 resamples")
        argument_seeds = arguments.get("seeds")
        argument_splits = arguments.get("splits")
        if (not isinstance(argument_seeds, list)
                or any(type(seed) is not int for seed in argument_seeds)
                or argument_seeds != list(SEEDS)):
            e8_errors.append("E8 seeds")
        if (not isinstance(argument_splits, list)
                or any(type(split) is not str for split in argument_splits)
                or argument_splits != ["test", "gen"]):
            e8_errors.append("E8 splits")
        if type(arguments.get("n")) is not int or arguments["n"] != 0:
            e8_errors.append("E8 full-row argument")
        splits = e8_summary.get("splits", {})
        if not isinstance(splits, dict) or set(splits) != {"test", "gen"}:
            e8_errors.append("E8 split set")
            splits = {}
        for split in ("test", "gen"):
            cell = splits.get(split, {})
            if not isinstance(cell, dict):
                e8_errors.append(f"E8 {split} is not an object")
                continue
            if type(cell.get("n")) is not int or cell["n"] != len(pairs[split]):
                e8_errors.append(f"E8 {split} n")
            if type(cell.get("n_groups")) is not int or cell["n_groups"] != len(set(groups[split])):
                e8_errors.append(f"E8 {split} n_groups")
            seeds = cell.get("seeds", {})
            if not isinstance(seeds, dict) or set(seeds) != {"0", "1", "2"}:
                e8_errors.append(f"E8 {split} seed set")
                continue
            for seed in SEEDS:
                seed_cell = seeds.get(str(seed))
                if not isinstance(seed_cell, dict):
                    e8_errors.append(f"E8 {split} s{seed} is not an object")
                    continue
                policies = seed_cell.get("policies")
                if not isinstance(policies, dict):
                    e8_errors.append(f"E8 {split} s{seed} policies")
                    continue
                halting = policies.get("halting")
                if not isinstance(halting, dict):
                    e8_errors.append(f"E8 {split} s{seed} halting")
                    continue
                for reference in ("forced_e3", "forced_e1"):
                    comparison = halting.get(f"vs_{reference}", {})
                    label = f"E8 {split} s{seed} {reference}"
                    if not isinstance(comparison, dict):
                        e8_errors.append(label)
                        continue
                    if not _finite_number(comparison.get("d_em_pp")):
                        e8_errors.append(label + " d_em")
                    if (not isinstance(comparison.get("ci95_pp"), list)
                            or len(comparison["ci95_pp"]) != 2
                            or not all(_finite_number(x) for x in comparison["ci95_pp"])):
                        e8_errors.append(label + " CI")
                    if not _finite_number(comparison.get("call_ratio")) or comparison["call_ratio"] <= 0:
                        e8_errors.append(label + " call ratio")
                    if (not isinstance(comparison.get("call_ratio_ci95"), list)
                            or len(comparison["call_ratio_ci95"]) != 2
                            or not all(_finite_number(x) and x > 0 for x in comparison["call_ratio_ci95"])):
                        e8_errors.append(label + " call CI")
                    mc = comparison.get("mcnemar", {})
                    if (not isinstance(mc, dict)
                            or any(type(mc.get(k)) is not int or mc[k] < 0 for k in ("b", "c", "n_discordant"))
                            or not _finite_number(mc.get("p_value")) or not 0 <= mc["p_value"] <= 1):
                        e8_errors.append(label + " McNemar")
                    for key in ("verdict_margin_m0.5pp", "verdict_margin_0"):
                        value = comparison.get(key)
                        if not isinstance(value, str) or value not in VERDICTS:
                            e8_errors.append(label + " " + key)
    report.require("e8_summary_metadata", not e8_errors, e8_errors)
    return {"e4_boot_n": e4_summary["boot_n"], "e8_resamples": e8_summary["arguments"]["resamples"],
            "dev_n": e4_summary["n"], "dev_groups": e4_summary["n_groups"],
            "split_n": {s: e8_summary["splits"][s]["n"] for s in ("test", "gen")},
            "split_groups": {s: e8_summary["splits"][s]["n_groups"] for s in ("test", "gen")}}


def _base_case(section, row_name, comparison_name, stored, source_path):
    table, label = SECTION_LABELS[section]
    return {
        "case_id": f"{section}/{row_name}/{comparison_name}",
        "section": section, "row_name": row_name, "comparison_name": comparison_name,
        "current_table": table, "current_label": label,
        "stored": stored, "source_path": relpath(source_path),
        "policy": None, "reference": None, "groups": None, "original_groups": None,
        "policy_calls": None, "reference_calls": None, "record_path": None,
        "record_kind": None, "policy_key": None, "reference_key": None,
        "policy_call_key": None, "reference_call_key": None,
    }


def build_cases(e9, stage2, balanced, outer, e4_summary, e8_summary, alpha):
    cases = []
    manifest_groups = [r["group"] for r in balanced]
    for arch, label in ARCH.items():
        for seed in SEEDS:
            data = stage2[(arch, seed)]
            row_name = f"{label} s{seed}"
            for depth in (3, 1):
                comp = f"halting_vs_forced_e{depth}"
                stored = e9["tables"]["table3_256_subset"][row_name][comp]
                path = STAGE2 / f"{arch}_eval_s{seed}.json"
                case = _base_case("table3_256_subset", row_name, comp, stored, path)
                case.update({
                    "policy": np.asarray(data["halting"]["per_sample"], dtype=np.float64),
                    "reference": np.asarray(data["forced_per_sample"][str(depth)], dtype=np.float64),
                    "groups": manifest_groups, "original_groups": manifest_groups,
                    "e9_seed": 0, "e9_method": "default_rng_percentile",
                    "e9_unit": "template_group",
                    "aggregate_call_ratio": float(data["halting"]["n_cell_mean"] /
                                                   data["forced_n_cell"][str(depth)]),
                })
                if depth == 3:
                    case["original"] = {
                        "available": True, "replay": True, "method": "randomstate_order",
                        "seed": 0, "resamples": E9_RESAMPLES, "ci_units": "fraction",
                        "ci95": data["halting"]["vs_forced_e3_ci95"],
                        "d_em": data["halting"]["vs_forced_e3_diff"],
                        "source": relpath(path), "unit": "template_group_unique",
                    }
                else:
                    case["original"] = {"available": False, "replay": False,
                                        "reason": "no original forced-e1 interval stored"}
                cases.append(case)
    for seed in SEEDS:
        row_name = f"GRU s{seed}"
        stored = e9["tables"]["table7_step_size_outer_fold"][row_name]["policy_vs_alpha1"]
        source = alpha[str(seed)]
        path = STAGE2 / "alpha_confirm.json"
        case = _base_case("table7_step_size_outer_fold", row_name, "policy_vs_alpha1", stored, path)
        case.update({
            "outer": True, "e9_seed": None, "e9_method": "stored_endpoints",
            "e9_unit": "not_resampled_by_E9", "n_groups_reconstructed": outer[seed]["n_groups_first640"],
            "original_groups": [r["group"] for r in outer[seed]["first640"]],
            "original": {
                "available": True, "replay": False, "method": "python_random_order",
                "seed": 0, "resamples": E9_RESAMPLES, "ci_units": "fraction",
                "ci95": source["em_diff_ci95"], "d_em": source["em_diff"],
                "source": relpath(path), "unit": "template_group",
                "reason": "paired policy/reference outcomes and selected genotype were not stored",
                "best_algo": source["best_algo"], "best_inner_em": source["best_inner_em"],
                "n_outer": source["n_outer"], "lcb_pp": source["lcb_pp"],
                "non_inferior": source["non_inferior"],
            },
        })
        cases.append(case)
    for arch in ("rnn", "lstm", "t1"):
        for seed in SEEDS:
            data = stage2[(arch, seed)]
            label = ARCH[arch]
            row_name = f"{label} s{seed}"
            stored = e9["tables"]["table8_step_size_transfer"][row_name]["policy_vs_alpha1"]
            path = STAGE2 / f"{arch}_eval_s{seed}.json"
            case = _base_case("table8_step_size_transfer", row_name, "policy_vs_alpha1", stored, path)
            case.update({
                "policy": np.asarray(data["alpha_transfer"]["per_sample"], dtype=np.float64),
                "reference": np.asarray(data["forced_per_sample"]["3"], dtype=np.float64),
                "groups": None, "original_groups": manifest_groups,
                "e9_seed": seed, "e9_method": "default_rng_percentile", "e9_unit": "example",
                "original": {
                    "available": True, "replay": True, "method": "randomstate_order",
                    "seed": 0, "resamples": E9_RESAMPLES, "ci_units": "fraction",
                    "ci95": data["alpha_transfer"]["vs_forced_e3_ci95"],
                    "d_em": data["alpha_transfer"]["vs_forced_e3_diff"],
                    "source": relpath(path), "unit": "template_group_unique",
                },
            })
            cases.append(case)
    for seed in SEEDS:
        row_name = f"GRU s{seed}"
        stored = e9["tables"]["table9_dev_set"][row_name]["halting_vs_base"]
        path = SUPP / f"e4_dev_per_sample_s{seed}.jsonl"
        case = _base_case("table9_dev_set", row_name, "halting_vs_base", stored, path)
        original = e4_summary["seeds"][str(seed)]
        case.update({
            "record_path": path, "record_kind": "e4", "policy_key": "em",
            "reference_key": "base_em", "policy_call_key": "ncell",
            "reference_call_key": "base_ncell", "e9_seed": seed,
            "e9_method": "default_rng_percentile", "e9_unit": "template_group",
            "original": {
                "available": True, "replay": True, "method": "python_random_order",
                "seed": 0, "resamples": E9_RESAMPLES, "ci_units": "fraction",
                "ci95": original["em_diff_ci95"], "d_em": original["em_diff"],
                "source": relpath(SUPP / "e4_dev_confirmation.json"), "unit": "template_group",
                "call_point": original["ncell_ratio"], "call_ci95": original["ncell_ratio_ci95"],
                "baseline_depth": original["baseline_depth"],
            },
        })
        cases.append(case)
    for split, section in (("test", "test_split"), ("gen", "gen_split")):
        for seed in SEEDS:
            row_name = f"GRU s{seed}"
            path = SUPP / f"e8_test_gen_baselines_per_sample_{split}_s{seed}.jsonl"
            original_halt = e8_summary["splits"][split]["seeds"][str(seed)]["policies"]["halting"]
            for ref in ("forced_e3", "forced_e1"):
                comp = f"halting_vs_{ref}"
                stored = e9["tables"][section][row_name][comp]
                case = _base_case(section, row_name, comp, stored, path)
                original = original_halt[f"vs_{ref}"]
                case.update({
                    "record_path": path, "record_kind": "e8", "policy_key": "halting",
                    "reference_key": ref, "e9_seed": seed,
                    "e9_method": "default_rng_percentile", "e9_unit": "template_group",
                    "original": {
                        "available": True, "replay": True, "method": "default_rng_percentile",
                        "seed": 0, "resamples": E8_RESAMPLES, "ci_units": "pp",
                        "ci95_pp": original["ci95_pp"], "d_em_pp": original["d_em_pp"],
                        "source": relpath(SUPP / "e8_test_gen_baselines.json"), "unit": "template_group",
                        "call_point": original["call_ratio"], "call_ci95": original["call_ratio_ci95"],
                        "mcnemar": original["mcnemar"],
                        "stored_verdicts": {
                            "-0.5": original["verdict_margin_m0.5pp"],
                            "0": original["verdict_margin_0"],
                        },
                    },
                })
                cases.append(case)
    if len(cases) != 51:
        raise AuditError(f"case registry has {len(cases)} rows instead of 51")
    return cases


def materialize_record_case(case, records):
    if case["record_kind"] == "e4":
        case["policy"] = np.asarray([r[case["policy_key"]] for r in records], dtype=np.float64)
        case["reference"] = np.asarray([r[case["reference_key"]] for r in records], dtype=np.float64)
        case["policy_calls"] = np.asarray([r[case["policy_call_key"]] for r in records], dtype=np.float64)
        case["reference_calls"] = np.asarray([r[case["reference_call_key"]] for r in records], dtype=np.float64)
    else:
        case["policy"] = np.asarray([r["pol"][case["policy_key"]][0] for r in records], dtype=np.float64)
        case["reference"] = np.asarray([r["pol"][case["reference_key"]][0] for r in records], dtype=np.float64)
        case["policy_calls"] = np.asarray([r["pol"][case["policy_key"]][1] for r in records], dtype=np.float64)
        case["reference_calls"] = np.asarray([r["pol"][case["reference_key"]][1] for r in records], dtype=np.float64)
    case["groups"] = [r["group"] for r in records]
    case["original_groups"] = case["groups"]


def _check_rounded(report, name, actual, expected, digits):
    return report.check(name, rounded(actual, expected, digits),
                        {"recomputed": float(actual), "stored": expected, "digits": digits})


def _check_close(report, name, actual, expected):
    return report.check(name, close(actual, expected),
                        {"recomputed": float(actual), "stored": float(expected)})


def audit_outer_case(report, case):
    stored = case["stored"]
    original = case["original"]
    lo, hi = original["ci95"]
    d_em = original["d_em"]
    label = case["case_id"]
    availability_ok = report.check(
        label + "/endpoint_only", stored.get("per_example_available") is False
        and original["replay"] is False, {"reason": original["reason"]})
    endpoint_checks = [_check_rounded(report, label + "/d_em", 100 * d_em,
                                     stored["d_em_pp"], 4)]
    for i, value in enumerate((lo, hi)):
        endpoint_checks.append(_check_rounded(
            report, f"{label}/ci_{i}", 100 * value, stored["ci95_pp"][i], 4))
    computed_verdicts = verdict_grid(lo, hi)
    endpoint_checks.append(report.check(
        label + "/verdicts", computed_verdicts == stored["verdicts"],
        {"recomputed": computed_verdicts, "stored": stored["verdicts"]}))
    endpoints_matched = all(endpoint_checks)

    stored_source = stored.get("source")
    original_source = original.get("source")
    case_source = case.get("source_path")
    source_ok = report.check(
        label + "/source_path",
        isinstance(case_source, str) and bool(case_source)
        and stored_source == original_source == case_source,
        {"stored": stored_source, "original": original_source, "case": case_source})
    n_outer = original.get("n_outer")
    n_ok = report.check(label + "/n",
                        type(n_outer) is int and stored["n"] == n_outer == 640,
                        {"stored": stored["n"], "source": n_outer})
    lcb_ok = _check_close(report, label + "/source_lcb_pp", 100 * lo, original["lcb_pp"])
    source_ni = original.get("non_inferior")
    ni_ok = report.check(label + "/source_non_inferior",
                         type(source_ni) is bool and source_ni == (lo >= -0.005),
                         {"stored": source_ni, "recomputed": lo >= -0.005})
    metadata_matched = all((availability_ok, source_ok, n_ok, lcb_ok, ni_ok))
    case["audit"] = {
        "status": "endpoints_only_not_independently_replayed",
        "ci95_pp": [100 * lo, 100 * hi], "verdicts": computed_verdicts,
        "ci_comparison": ("source_endpoints_match_at_stored_rounding" if endpoints_matched
                          else "source_endpoints_mismatch_at_stored_rounding"),
        "source_metadata_comparison": "match" if metadata_matched else "mismatch",
        "e9_required_resamples": 0, "e9_resamples_used": 0,
        "original_required_resamples": 0, "original_resamples_used": 0,
        "source_protocol_resamples": original["resamples"],
        "original_em_statistic": "paired_mean", "original_call_statistic": None,
        "original_python_choice_count": 0,
        "original_status": "not_replayable_missing_paired_outcomes",
        "original_ci95_pp": [100 * lo, 100 * hi],
        "original_verdicts": computed_verdicts,
    }


def audit_per_example_case(report, case, mode, resamples, original_resamples, chunk):
    label = case["case_id"]
    stored = case["stored"]
    a, b = case["policy"], case["reference"]
    groups = case["groups"]
    n = len(a)
    n_groups = len(set(groups)) if groups is not None else n
    mc = exact_mcnemar(a, b)
    report.check(label + "/n", stored["n"] == n, {"stored": stored["n"], "recomputed": n})
    report.check(label + "/n_groups", stored["n_groups"] == n_groups,
                 {"stored": stored["n_groups"], "recomputed": n_groups})
    _check_rounded(report, label + "/policy_em", 100 * float(a.mean()), stored["policy_em_pct"], 3)
    _check_rounded(report, label + "/reference_em", 100 * float(b.mean()), stored["reference_em_pct"], 3)
    report.check(label + "/discordance_counts",
                 (mc["loss"], mc["gain"], mc["n_discordant"])
                 == (stored["loss_pairs"], stored["gain_pairs"], stored["n_discordant"]),
                 {"recomputed": mc, "stored": {k: stored[k] for k in ("loss_pairs", "gain_pairs", "n_discordant")}})
    report.check(label + "/mcnemar_p", p_value_close(mc["p_value"], stored["mcnemar_p"]),
                 {"recomputed": mc["p_value"], "stored": stored["mcnemar_p"]})
    d_em = 100.0 * float((a - b).mean())
    _check_rounded(report, label + "/d_em", d_em, stored["d_em_pp"], 4)
    if mc["n_discordant"] == 0:
        upper = zero_discordance_upper95_pct(n)
        _check_rounded(report, label + "/zero_upper95", upper,
                       stored["discordance_rate_upper95_pct"], 3)
    diff = a - b
    e9_ci = run_bootstrap(case["e9_method"], diff, groups, resamples,
                          case["e9_seed"], "mean", chunk)
    audit_verdicts = verdict_grid(e9_ci["lo"], e9_ci["hi"])
    ci_status = "reduced_not_compared_to_full"
    verdicts_match = None
    if mode == "full":
        endpoint_checks = [
            _check_rounded(report, f"{label}/e9_ci_{i}", 100 * e9_ci[key], stored["ci95_pp"][i], 4)
            for i, key in enumerate(("lo", "hi"))
        ]
        verdicts_match = audit_verdicts == stored["verdicts"]
        report.check(label + "/e9_verdicts", verdicts_match,
                     {"recomputed": audit_verdicts, "stored": stored["verdicts"]})
        ci_status = ("independent_full_match" if all(endpoint_checks) and verdicts_match
                     else "independent_full_mismatch")
    else:
        alternative = run_bootstrap(case["e9_method"], diff, groups, resamples,
                                    case["e9_seed"], "mean", chunk + 3)
        report.check(label + "/smoke_chunk_invariance",
                     all(close(e9_ci[k], alternative[k], rel_tol=0, abs_tol=0) for k in ("point", "lo", "hi")),
                     {"chunk": chunk, "alternative_chunk": chunk + 3,
                      "ci": e9_ci, "alternative": alternative})
    audit = {
        "status": "reduced_replay" if mode == "smoke" else "full_replay",
        "e9_required_resamples": E9_RESAMPLES, "e9_resamples_used": resamples,
        "e9_chunk_requested": chunk, "e9_chunk_used": e9_ci.get("chunk_used"),
        "ci95_pp": [100 * e9_ci["lo"], 100 * e9_ci["hi"]],
        "verdicts": audit_verdicts, "ci_comparison": ci_status,
        "verdicts_match": verdicts_match, "mcnemar": mc,
        "n": n, "n_groups": n_groups, "d_em_pp": d_em,
        "policy_em_pct": 100 * float(a.mean()), "reference_em_pct": 100 * float(b.mean()),
    }
    if mc["n_discordant"] == 0:
        audit["zero_upper95_pct"] = zero_discordance_upper95_pct(n)

    if case["policy_calls"] is not None:
        call_values = np.column_stack([case["policy_calls"], case["reference_calls"]])
        call_ci = run_bootstrap(case["e9_method"], call_values, groups, resamples,
                                case["e9_seed"], "ratio", chunk)
        _check_rounded(report, label + "/call_ratio_point", call_ci["point"],
                       stored["call_ratio"]["ratio"], 4)
        call_status = "reduced_not_compared_to_full"
        if mode == "full":
            call_checks = [
                _check_rounded(report, f"{label}/call_ci_{i}", call_ci[key],
                               stored["call_ratio"]["ci95"][i], 4)
                for i, key in enumerate(("lo", "hi"))
            ]
            call_status = ("independent_full_match" if all(call_checks)
                           else "independent_full_mismatch")
        else:
            alternative = run_bootstrap(case["e9_method"], call_values, groups, resamples,
                                        case["e9_seed"], "ratio", chunk + 3)
            report.check(label + "/smoke_call_chunk_invariance",
                         all(close(call_ci[k], alternative[k], rel_tol=0, abs_tol=0)
                             for k in ("point", "lo", "hi")),
                         {"chunk": chunk, "alternative_chunk": chunk + 3})
        audit["call_ratio"] = call_ci["point"]
        audit["call_ci95"] = [call_ci["lo"], call_ci["hi"]]
        audit["call_ci_comparison"] = call_status
        audit["e9_call_chunk_requested"] = chunk
        audit["e9_call_chunk_used"] = call_ci.get("chunk_used")

    original = case["original"]
    if original.get("available") and original.get("replay"):
        # Full Stage2/E4 originals use 20,000; original E8 uses 5,000.
        # Smoke reduces Stage2/E4 with the E9 count and E8 with its own count.
        original_n = (original["resamples"] if mode == "full" else
                      original_resamples if original["ci_units"] == "pp" else resamples)
        failure_start = len(report.failures)
        original_call_ci = None
        python_choice_count = 0
        combined = (original["method"] == "python_random_order"
                    and case["policy_calls"] is not None and "call_ci95" in original)
        if combined:
            combined_result = python_random_paired_em_ratio(
                a, b, case["policy_calls"], case["reference_calls"],
                case["original_groups"], original_n, original["seed"])
            original_ci = combined_result["em"]
            original_call_ci = combined_result["ratio"]
            python_choice_count = combined_result["choice_count"]
            original_em_statistic = "paired_mean"
            original_call_statistic = "paired_ratio"
        else:
            original_em_statistic = ("mean" if original["method"] == "default_rng_percentile"
                                     else "paired_mean")
            original_values = (diff if original_em_statistic == "mean"
                               else np.column_stack([a, b]))
            original_ci = run_bootstrap(original["method"], original_values, case["original_groups"],
                                        original_n, original["seed"], original_em_statistic, chunk)
            python_choice_count += original_ci.get("choice_count", 0)
            original_call_statistic = None
        original_verdicts = verdict_grid(original_ci["lo"], original_ci["hi"])
        original_status = "reduced_not_compared_to_full"

        # Point estimates and exact tests are deterministic, so smoke checks them too.
        if original["ci_units"] == "fraction":
            _check_close(report, label + "/original_d_em", original_ci["point"], original["d_em"])
        else:
            _check_rounded(report, label + "/original_d_em", d_em, original["d_em_pp"], 3)
        if mode == "full":
            if original["ci_units"] == "fraction":
                for i, key in enumerate(("lo", "hi")):
                    _check_close(report, f"{label}/original_ci_{i}", original_ci[key], original["ci95"][i])
            else:
                for i, key in enumerate(("lo", "hi")):
                    _check_rounded(report, f"{label}/original_ci_{i}", 100 * original_ci[key],
                                   original["ci95_pp"][i], 3)
            for margin, expected in original.get("stored_verdicts", {}).items():
                report.check(f"{label}/original_verdict_{margin}",
                             original_verdicts[margin] == expected,
                             {"recomputed": original_verdicts[margin], "stored": expected})

        if case["policy_calls"] is not None and "call_ci95" in original:
            if original_call_ci is None:
                call_values = np.column_stack([case["policy_calls"], case["reference_calls"]])
                original_call_statistic = ("paired_ratio" if original["method"] == "python_random_order"
                                           else "ratio")
                original_call_ci = run_bootstrap(original["method"], call_values, case["original_groups"],
                                                 original_n, original["seed"], original_call_statistic, chunk)
                python_choice_count += original_call_ci.get("choice_count", 0)
            if original["ci_units"] == "fraction":
                _check_close(report, label + "/original_call_point",
                             original_call_ci["point"], original["call_point"])
            else:
                _check_rounded(report, label + "/original_call_point",
                               original_call_ci["point"], original["call_point"], 4)
            if mode == "full":
                if original["ci_units"] == "fraction":
                    for i, key in enumerate(("lo", "hi")):
                        _check_close(report, f"{label}/original_call_ci_{i}",
                                     original_call_ci[key], original["call_ci95"][i])
                else:
                    for i, key in enumerate(("lo", "hi")):
                        _check_rounded(report, f"{label}/original_call_ci_{i}", original_call_ci[key],
                                       original["call_ci95"][i], 4)
        if original.get("mcnemar"):
            stored_mc = original["mcnemar"]
            report.check(label + "/original_mcnemar_counts",
                         (mc["gain"], mc["loss"], mc["n_discordant"])
                         == (stored_mc["b"], stored_mc["c"], stored_mc["n_discordant"]),
                         {"recomputed": mc, "stored": stored_mc})
            report.check(label + "/original_mcnemar_p",
                         p_value_close(mc["p_value"], stored_mc["p_value"]),
                         {"recomputed": mc["p_value"], "stored": stored_mc["p_value"]})
        deterministic_matched = len(report.failures) == failure_start
        if mode == "full":
            original_status = ("independent_full_match" if deterministic_matched
                               else "independent_full_mismatch")
        else:
            original_status = ("reduced_deterministic_match_ci_not_compared_to_full"
                               if deterministic_matched else
                               "reduced_deterministic_mismatch_ci_not_compared_to_full")
        audit["original_status"] = original_status
        audit["original_required_resamples"] = original["resamples"]
        audit["original_resamples_used"] = original_n
        audit["source_protocol_resamples"] = original["resamples"]
        chunked_original = original["method"] in {"default_rng_percentile", "randomstate_order"}
        audit["original_chunk_requested"] = chunk if chunked_original else None
        audit["original_chunk_used"] = original_ci.get("chunk_used") if chunked_original else None
        audit["original_em_statistic"] = original_em_statistic
        audit["original_call_statistic"] = original_call_statistic
        audit["original_python_choice_count"] = python_choice_count
        audit["original_ci95_pp"] = [100 * original_ci["lo"], 100 * original_ci["hi"]]
        audit["original_verdicts"] = original_verdicts
        if original_call_ci is not None:
            audit["original_call_ratio"] = original_call_ci["point"]
            audit["original_call_ci95"] = [original_call_ci["lo"], original_call_ci["hi"]]
            audit["original_call_chunk_requested"] = chunk if chunked_original else None
            audit["original_call_chunk_used"] = (original_call_ci.get("chunk_used")
                                                 if chunked_original else None)
        if mode == "full":
            e9_endpoints = np.asarray([e9_ci["lo"], e9_ci["hi"]]) * 100
            original_endpoints = np.asarray([original_ci["lo"], original_ci["hi"]]) * 100
            changes = {m: {"e9": audit_verdicts[m], "original": original_verdicts[m]}
                       for m in MARGIN_KEYS if audit_verdicts[m] != original_verdicts[m]}
            difference = {
                "case_id": label, "e9_method": case["e9_method"],
                "e9_seed": case["e9_seed"], "e9_resamples": resamples,
                "original_method": original["method"], "original_seed": original["seed"],
                "original_resamples": original_n,
                "original_em_statistic": original_em_statistic,
                "e9_ci95_pp": e9_endpoints.tolist(),
                "original_ci95_pp": original_endpoints.tolist(),
                "max_abs_endpoint_difference_pp": float(np.max(np.abs(e9_endpoints - original_endpoints))),
                "verdict_changes": changes,
            }
            report.method_difference(label, difference)
            audit["method_max_abs_endpoint_difference_pp"] = difference["max_abs_endpoint_difference_pp"]
            audit["method_verdict_changes"] = changes
    else:
        audit["original_status"] = original.get("reason", "not_available")
        audit["original_required_resamples"] = 0
        audit["original_resamples_used"] = 0
        audit["original_python_choice_count"] = 0
    case["audit"] = audit


def recompute_sensitivity_grid(cases, use_stored_verdicts=False):
    grid = {m: {} for m in MARGIN_KEYS}
    sections = expected_layout()
    for margin in MARGIN_KEYS:
        for section in sections:
            counts = {v: 0 for v in sorted(VERDICTS)}
            for case in cases:
                if case["section"] != section:
                    continue
                if section == "table3_256_subset" and case["comparison_name"] != "halting_vs_forced_e3":
                    continue
                selected = case["stored"]["verdicts"] if use_stored_verdicts else case["audit"]["verdicts"]
                counts[selected[margin]] += 1
            grid[margin][section] = counts
    return grid


def audit_paper_mapping(report):
    source = (ROOT / "paper" / "acl" / "main.tex").read_text(encoding="utf-8")
    aux = (ROOT / "paper" / "acl" / "main.aux").read_text(encoding="utf-8")
    numbers = {label: int(number) for label, number in
               re.findall(r"\\newlabel\{(tab:[^}]+)\}\{\{(\d+)\}", aux)}
    positions = {label: source.find("\\label{" + label + "}") for label in EXPECTED_TABLE_NUMBERS}
    expected_order = ["tab:halt12", "tab:testgen", "tab:opt5", "tab:alpha_confirm", "tab:trans"]
    ordered = all(positions[a] >= 0 and positions[a] < positions[b]
                  for a, b in zip(expected_order, expected_order[1:]))
    report.check("paper_table_mapping",
                 all(numbers.get(label) == number for label, number in EXPECTED_TABLE_NUMBERS.items())
                 and ordered,
                 {"aux_numbers": {k: numbers.get(k) for k in EXPECTED_TABLE_NUMBERS},
                  "source_positions": positions})
    return {"aux_numbers": {k: numbers.get(k) for k in EXPECTED_TABLE_NUMBERS},
            "source_positions": positions,
            "note": "E9 section names/docstring table numbers are stale; labels and current source order govern"}


def audit_policy_provenance(report, stage2, alpha):
    records = []
    for seed in SEEDS:
        paths = sorted(STAGE2.glob(f"stage2_gru_s{seed}_*_oseed*.json"))
        report.require(f"search_file_count_s{seed}", len(paths) == 15, len(paths))
        for path in paths:
            data = read_json(path)
            if not isinstance(data, dict):
                report.require(f"search_schema_{path.name}", False, "search record is not an object")
                continue
            errors = []
            for key in ("model_seed", "algo", "opt_seed", "best_em", "baseline_em",
                        "em_vs_alpha1", "genotype", "eval_history"):
                if key not in data:
                    errors.append(f"missing {key}")
            if errors:
                report.require(f"search_schema_{path.name}", False, errors)
            if (type(data["model_seed"]) is not int or type(data["opt_seed"]) is not int
                    or not isinstance(data["algo"], str) or not data["algo"]
                    or any(not _finite_number(data[k]) for k in ("best_em", "baseline_em", "em_vs_alpha1"))
                    or not isinstance(data["genotype"], list) or len(data["genotype"]) != 5
                    or not all(_finite_number(x) for x in data["genotype"])
                    or not isinstance(data["eval_history"], list)):
                report.require(f"search_schema_{path.name}", False, "invalid field types")
            if data["model_seed"] != seed or len(data["eval_history"]) != 336:
                report.require(f"search_protocol_{path.name}", False,
                               {"model_seed": data["model_seed"], "history": len(data["eval_history"])})
            if not close(data["em_vs_alpha1"], data["best_em"] - data["baseline_em"], rel_tol=1e-9, abs_tol=1e-12):
                report.require(f"search_gain_consistency_{path.name}", False,
                               {"stored": data["em_vs_alpha1"],
                                "recomputed": data["best_em"] - data["baseline_em"]})
            records.append({"path": path, **data})
    report.require("search_file_count_total", len(records) == 45, len(records))
    ties = {}
    for seed in SEEDS:
        subset = [r for r in records if r["model_seed"] == seed]
        best = max(r["best_em"] for r in subset)
        tied = [r for r in subset if r["best_em"] == best]
        ties[str(seed)] = {
            "best_inner_em": best, "count": len(tied),
            "candidates": [{"file": relpath(r["path"]), "algo": r["algo"],
                            "opt_seed": r["opt_seed"], "genotype": r["genotype"]} for r in tied],
        }
    report.check("policy_tie_counts", {s: ties[s]["count"] for s in ties} == {"0": 7, "1": 1, "2": 2},
                 {s: ties[s]["count"] for s in ties})
    ga = next(r for r in records if r["path"].name == "stage2_gru_s0_GA_oseed0.json")
    genotype_matches = {}
    for (arch, seed), data in stage2.items():
        genotype_matches[f"{arch}_s{seed}"] = data["alpha_transfer"]["genotype"] == ga["genotype"]
    report.check("transfer_genotype_identity", all(genotype_matches.values()), genotype_matches)
    de_candidates = [r for r in records if r["model_seed"] == 0 and r["algo"] == "DE"]
    report.check("current_de_candidates_differ_from_transfer_ga",
                 len(de_candidates) == 3 and all(r["genotype"] != ga["genotype"] for r in de_candidates),
                 [relpath(r["path"]) for r in de_candidates])
    log = (STAGE2 / "alpha_confirm.log").read_text(encoding="utf-16")
    outer_identity = {}
    for seed in SEEDS:
        source = alpha[str(seed)]
        label_present = f"s{seed}: best policy = {source['best_algo']}" in log
        report.check(f"outer_log_label_s{seed}", label_present, source["best_algo"])
        outer_identity[str(seed)] = {
            "stored_best_algo": source["best_algo"],
            "status": ("unique_current_argmax_but_run_source_not_stored" if ties[str(seed)]["count"] == 1
                       else "label_only_unresolved_tie"),
            "selected_genotype_stored": False,
            "feature_stats_current_path": f"runs/gate_exp/p3r/p3r1/feat_stats_s{seed}.json",
            "feature_stats_hash_bound_by_outer_json": False,
        }
    max_record = max(records, key=lambda r: r["em_vs_alpha1"])
    over_one = [r for r in records if r["em_vs_alpha1"] > 1 / 192 + 1e-12]
    search_summary = {
        "max_em_vs_alpha1": max_record["em_vs_alpha1"],
        "max_pp": 100 * max_record["em_vs_alpha1"],
        "max_examples_of_192": 192 * max_record["em_vs_alpha1"],
        "max_file": relpath(max_record["path"]),
        "runs_over_one_example": len(over_one),
        "note": "Search JSON summary consistency only; 192-row fitness was not replayed",
    }
    if max_record["em_vs_alpha1"] > 1 / 192 + 1e-12:
        report.text_finding("abstract_at_most_one_example_contradicted", search_summary)
    main = (ROOT / "paper" / "acl" / "main.tex").read_text(encoding="utf-8")
    for name, phrase in (
        ("policy_chain_line71", "then applied unchanged to Vanilla RNN"),
        ("policy_chain_line694", "GA is the policy carried forward"),
        ("policy_chain_line705", "the same frozen policy"),
    ):
        if phrase in main:
            report.text_finding(name, {"phrase": phrase, "evidence": "outer labels/ties and transfer genotype above"})
    return {"ties": ties, "transfer_genotype_matches": genotype_matches,
            "transfer_ga_file": relpath(ga["path"]), "transfer_ga_genotype": ga["genotype"],
            "outer_identity": outer_identity, "search_summary": search_summary,
            "opt5_fitness_replayed": False}


def audit_dev_provenance(report, data_info):
    result = {}
    for split in ("train", "dev"):
        working = (ROOT / "data" / "cogs" / f"{split}.tsv").read_bytes()
        raw = (ROOT / "data" / "raw" / "COGS" / f"{split}.tsv").read_bytes()
        normalized_equal = working.replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n")
        info = data_info[split]
        report.check(f"{split}_raw_working_normalized_identity",
                     normalized_equal and info["normalized_sha256"] == info["manifest_sha256"]
                     and info["rows"] == info["manifest_rows"], info)
        result[split] = {"normalized_equal": normalized_equal, **info,
                         "raw_sha256": sha256_bytes(raw)}
    ledger = (DOCS / "p0_data_usage_ledger.md").read_text(encoding="utf-8")
    audit = (DOCS / "p0_current_experiment_audit.md").read_text(encoding="utf-8")
    historical_dev_used = "COGS dev.tsv | 已消耗" in ledger and "COGS dev.tsv（阶段七早期已用）" in audit
    report.warn("dev_usage_history_incomplete",
                {"historical_ledger_marks_dev_used": historical_dev_used,
                 "note": "Existing E4 JSON does not prove a complete one-shot history; do not call dev fresh/untouched"})
    result["historical_ledger_marks_dev_used"] = historical_dev_used
    result["usage_history"] = "incomplete"
    return result


def audit_cycle_a(report):
    path = SUPP / "review_e8_audit.json"
    data = read_json(path)
    report.check("cycle_a_e8_audit_crosscheck",
                 data.get("mode") == "full" and data.get("passed") is True
                 and not data.get("failures") and data.get("combined_row_count") == 60,
                 {"mode": data.get("mode"), "passed": data.get("passed"),
                  "failures": len(data.get("failures", [])),
                  "rows": data.get("combined_row_count")})
    return {"path": relpath(path), "passed": data.get("passed"),
            "combined_row_count": data.get("combined_row_count")}


def compact_case_result(case):
    return {
        "case_id": case["case_id"], "current_table": case["current_table"],
        "current_label": case["current_label"], "source_path": case["source_path"],
        "e9_method": case["e9_method"], "e9_seed": case["e9_seed"], "e9_unit": case["e9_unit"],
        "original_method": case["original"].get("method"),
        "original_seed": case["original"].get("seed"),
        "source_protocol_resamples": case["original"].get("resamples"),
        "audit": case["audit"],
    }


def table_row(case, mode):
    stored = case["stored"]
    audit = case["audit"]
    original = case["original"]
    row = {
        "case_id": case["case_id"], "current_table": case["current_table"],
        "current_label": case["current_label"], "source_path": case["source_path"],
        "audit_mode": mode, "stored_n": stored["n"],
        "audit_n_groups": audit.get("n_groups", case.get("n_groups_reconstructed", "")),
        "n_groups_source": ("reconstructed_outer_fold" if case.get("outer")
                            else "stored_and_recomputed_check"),
        "e9_method": case["e9_method"],
        "e9_seed": case["e9_seed"] if case["e9_seed"] is not None else "",
        "e9_unit": case["e9_unit"],
        "e9_required_resamples": audit.get("e9_required_resamples", 0),
        "e9_resamples_used": audit.get("e9_resamples_used", 0),
        "original_method": original.get("method", ""),
        "original_seed": original.get("seed", ""),
        "original_required_resamples": audit.get("original_required_resamples", 0),
        "original_resamples_used": audit.get("original_resamples_used", 0),
        "source_protocol_resamples": audit.get(
            "source_protocol_resamples", original.get("resamples", "")),
        "original_em_statistic": audit.get("original_em_statistic", ""),
        "original_call_statistic": audit.get("original_call_statistic") or "",
        "original_python_choice_count": audit.get("original_python_choice_count", 0),
        "e9_chunk_requested": audit.get("e9_chunk_requested") or "",
        "e9_chunk_used": audit.get("e9_chunk_used") or "",
        "e9_call_chunk_requested": audit.get("e9_call_chunk_requested") or "",
        "e9_call_chunk_used": audit.get("e9_call_chunk_used") or "",
        "original_chunk_requested": audit.get("original_chunk_requested") or "",
        "original_chunk_used": audit.get("original_chunk_used") or "",
        "original_call_chunk_requested": audit.get("original_call_chunk_requested") or "",
        "original_call_chunk_used": audit.get("original_call_chunk_used") or "",
        "stored_policy_em_pct": stored.get("policy_em_pct", ""),
        "stored_reference_em_pct": stored.get("reference_em_pct", ""),
        "audit_policy_em_pct": audit.get("policy_em_pct", ""),
        "audit_reference_em_pct": audit.get("reference_em_pct", ""),
        "stored_loss_pairs": stored.get("loss_pairs", ""),
        "stored_gain_pairs": stored.get("gain_pairs", ""),
        "stored_n_discordant": stored.get("n_discordant", ""),
        "stored_mcnemar_p": stored.get("mcnemar_p", ""),
        "audit_mcnemar_p": audit.get("mcnemar", {}).get("p_value", ""),
        "stored_zero_upper95_pct": stored.get("discordance_rate_upper95_pct", ""),
        "audit_zero_upper95_pct": audit.get("zero_upper95_pct", ""),
        "stored_d_em_pp": stored["d_em_pp"], "audit_d_em_pp": audit.get("d_em_pp", ""),
        "stored_e9_ci95_pp": json.dumps(stored["ci95_pp"]),
        "audit_ci95_pp": json.dumps(audit.get("ci95_pp", [])),
        "audit_ci_comparison": audit.get("ci_comparison", audit.get("status", "")),
        "stored_primary_verdict": stored["verdict"],
        "audit_primary_verdict": audit.get("verdicts", {}).get(margin_key(PRIMARY_MARGIN_PP), ""),
        "method_max_abs_endpoint_difference_pp": audit.get("method_max_abs_endpoint_difference_pp", ""),
        "method_verdict_changes": json.dumps(audit.get("method_verdict_changes", {}), sort_keys=True),
        "audit_original_status": audit.get("original_status", ""),
        "audit_original_ci95_pp": json.dumps(audit.get("original_ci95_pp", [])),
        "audit_original_call_ratio": audit.get("original_call_ratio", ""),
        "audit_original_call_ci95": json.dumps(audit.get("original_call_ci95", [])),
        "stored_call_ratio": (stored.get("call_ratio", {}).get("ratio", "")
                              if isinstance(stored.get("call_ratio"), dict) else ""),
        "stored_call_ratio_ci95": (json.dumps(stored.get("call_ratio", {}).get("ci95", []))
                                   if isinstance(stored.get("call_ratio"), dict) else ""),
        "audit_call_ratio": audit.get("call_ratio", ""),
        "audit_call_ci95": json.dumps(audit.get("call_ci95", [])),
        "audit_call_ci_comparison": audit.get("call_ci_comparison", ""),
        "source_aggregate_call_ratio": case.get("aggregate_call_ratio", ""),
    }
    for margin in MARGIN_KEYS:
        row[f"stored_verdict_{margin}"] = stored["verdicts"][margin]
        row[f"audit_verdict_{margin}"] = audit.get("verdicts", {}).get(margin, "")
    return row


def audit_limitations(mode):
    limitations = [
        "No model or decoder was loaded/run; this is a stored-result statistical audit.",
        "Outer alpha-confirm intervals are endpoint/verdict/provenance checks only; paired outcomes and selected genotypes were not stored.",
        "Stage2 arrays have positional rather than embedded IDs; alignment rests on the reconstructed manifest and generator-source convention.",
        "Exact McNemar and zero-event bounds are example-level and not cluster-adjusted; zero width does not prove token-sequence equality or scientific NI precision.",
        "E9 and original E4/E8/Stage2 intervals use different RNGs, resample counts, and/or quantile rules; method differences are reported, not tuned away.",
        "Test/gen and dev have historical usage; this audit does not create a fresh holdout or prove a one-shot history.",
    ]
    limitations.append("Smoke intervals use reduced resamples and are not full-report replacements."
                       if mode == "smoke" else
                       "Full numerical reproduction does not by itself validate every scientific wording in the paper.")
    return limitations


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_text_new(path, text):
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json_new(path, value):
    write_text_new(path, json_text(value))


def write_tables(prefix, rows, mode, limitations):
    if not rows:
        raise ValueError("no table rows")
    fieldnames = list(rows[0])
    csv_path = Path(str(prefix) + ".csv")
    md_path = Path(str(prefix) + ".md")
    with open(csv_path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    columns = ["case_id", "current_table", "current_label", "stored_n", "audit_n_groups",
               "e9_resamples_used", "original_resamples_used", "e9_chunk_used",
               "e9_call_chunk_used", "original_chunk_used", "stored_d_em_pp",
               "stored_e9_ci95_pp", "audit_ci95_pp", "audit_ci_comparison",
               "stored_primary_verdict", "audit_primary_verdict", "stored_verdict_0",
               "audit_verdict_0", "stored_call_ratio", "audit_call_ci95",
               "audit_original_status", "method_verdict_changes"]
    with open(md_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(f"# Review E9 combined audit ({mode})\n\n")
        if mode == "smoke":
            f.write("Smoke CIs use reduced resamples and are not full-report replacements. ")
        else:
            f.write("Full stored-result audit; numerical reproduction is not scientific claim sign-off. ")
        f.write("Stored fields and independent audit fields are explicitly separated.\n\n")
        f.write("| " + " | ".join(columns) + " |\n")
        f.write("|" + "|".join(["---"] * len(columns)) + "|\n")
        for row in rows:
            values = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in columns]
            f.write("| " + " | ".join(values) + " |\n")
        f.write("\n## Limitations\n\n")
        for limitation in limitations:
            f.write(f"- {limitation}\n")


def publish_outputs(out, prefix, result, table_rows):
    # Serialize before any write; tables precede the JSON commit marker.
    payload = json_text(result)
    write_tables(prefix, table_rows, result["mode"], result.get("limitations", []))
    write_text_new(out, payload)


def validate_output_paths(mode, out, prefix):
    out, prefix = Path(out).resolve(), Path(prefix).resolve()
    if out.parent != SUPP or prefix.parent != RESULTS:
        raise AuditError("outputs must be in runs/gate_exp/supp and results")
    if out.suffix != ".json" or not out.name.startswith("review_e9_"):
        raise AuditError("output JSON must use a review_e9_*.json name")
    if not prefix.name.startswith("review_e9_"):
        raise AuditError("table prefix must use review_e9_*")
    if mode == "smoke" and ("smoke" not in out.name or "smoke" not in prefix.name):
        raise AuditError("smoke outputs must be labelled smoke")
    if mode == "full" and ("smoke" in out.name or "smoke" in prefix.name):
        raise AuditError("full outputs must not be labelled smoke")
    paths = [out, Path(str(prefix) + ".csv"), Path(str(prefix) + ".md")]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise AuditError("refusing to overwrite: " + ", ".join(existing))
    return out, prefix


def run(mode, out, prefix, manifest_path, resamples, original_resamples, chunk):
    if type(mode) is not str or mode not in {"full", "smoke"}:
        raise AuditError("unknown mode")
    if any(type(value) is not int for value in (resamples, original_resamples, chunk)):
        raise AuditError("resample counts and chunk must be exact integers")
    if mode == "full" and (resamples != E9_RESAMPLES or original_resamples != E8_RESAMPLES):
        raise AuditError("full mode requires fixed 20000/5000 resamples")
    if mode == "smoke" and not (0 < resamples < E9_RESAMPLES and 0 < original_resamples < E8_RESAMPLES):
        raise AuditError("smoke resamples must be positive and below full counts")
    if chunk <= 0:
        raise AuditError("chunk must be positive")
    out, prefix = validate_output_paths(mode, out, prefix)
    manifest_path = Path(manifest_path).resolve()
    report = Report(mode)
    try:
        script_path = Path(__file__).resolve()
        extra_paths = (DOCS / "review_e9_plan.md",
                       DOCS / "review_e9_plan_amendment_1.md", script_path)
        extra_before = {path: sha256_path(path) for path in extra_paths}
        manifest, before, manifest_digest = verify_input_manifest(report, manifest_path)
        # Use the digest of the exact bytes validated above, not a fresh read.
        extra_before[manifest_path] = manifest_digest
        e9_path = SUPP / "e9_stats_sensitivity.json"
        e9 = read_json(e9_path)
        schema_errors = validate_e9_report(e9)
        report.require("e9_report_schema", not schema_errors, schema_errors[:40])
        pairs, groups, data_info = build_group_context()
        for split, info in data_info.items():
            report.check(f"cogs_manifest_{split}",
                         info["normalized_sha256"] == info["manifest_sha256"]
                         and info["rows"] == info["manifest_rows"], info)
        rows = gate_rows(pairs, groups)
        report.require("gate_train_rows", len(rows) == 2417, len(rows))
        balanced = balanced_256(rows)
        validate_balanced_manifest(report, balanced)
        outer = validate_outer_folds(report, rows)
        stage2 = {(arch, seed): load_stage2_eval(report, arch, seed)
                  for arch in ARCH for seed in SEEDS}
        alpha = validate_alpha_confirm(report)
        validate_all_record_schemas(report, groups, pairs)
        e4_summary = read_json(SUPP / "e4_dev_confirmation.json")
        e8_summary = read_json(SUPP / "e8_test_gen_baselines.json")
        summary_metadata = validate_summary_metadata(report, e4_summary, e8_summary, groups, pairs)
        cases = build_cases(e9, stage2, balanced, outer, e4_summary, e8_summary, alpha)
        report.check("case_registry", len(cases) == 51
                     and sum(not c.get("outer", False) for c in cases) == 48,
                     {"rows": len(cases), "per_example": sum(not c.get("outer", False) for c in cases)})
        paper_mapping = audit_paper_mapping(report)
        policy_provenance = audit_policy_provenance(report, stage2, alpha)
        dev_provenance = audit_dev_provenance(report, data_info)
        cycle_a = audit_cycle_a(report)
        report.warn("e9_note_overgeneralizes_clustering",
                    {"note": e9.get("note"),
                     "reason": "transfer passes groups=None; outer rows copy endpoints and do not resample"})

        i = 0
        while i < len(cases):
            case = cases[i]
            if case.get("outer"):
                audit_outer_case(report, case)
                i += 1
                continue
            if case["record_path"] is None:
                audit_per_example_case(report, case, mode, resamples, original_resamples, chunk)
                i += 1
                continue
            path = case["record_path"]
            j = i
            while j < len(cases) and cases[j]["record_path"] == path:
                j += 1
            records = read_jsonl(path)
            for k in range(i, j):
                materialize_record_case(cases[k], records)
                audit_per_example_case(report, cases[k], mode, resamples, original_resamples, chunk)
            del records
            gc.collect()
            i = j

        full_grid = mode == "full"
        computed_grid = recompute_sensitivity_grid(cases, use_stored_verdicts=not full_grid)
        report.check("sensitivity_grid", computed_grid == e9["sensitivity_grid"],
                     {"mode": "independent_full_verdicts" if full_grid else "stored_verdict_internal_check_only",
                      "recomputed": computed_grid, "stored": e9["sensitivity_grid"]})
        table_rows = [table_row(c, mode) for c in cases]
        report.check("combined_row_count", len(table_rows) == 51, len(table_rows))
        original_counts = {
            method: sum(bool(c["original"].get("replay")) and c["original"].get("method") == method
                        for c in cases)
            for method in ("randomstate_order", "python_random_order", "default_rng_percentile")
        }
        outer_count = sum(bool(c.get("outer")) for c in cases)
        unavailable_count = sum(not bool(c["original"].get("available")) for c in cases)
        report.check("replay_scope_counts",
                     original_counts == {"randomstate_order": 21, "python_random_order": 3,
                                         "default_rng_percentile": 12}
                     and outer_count == 3 and unavailable_count == 12,
                     {"original": original_counts, "outer": outer_count,
                      "unavailable_forced_e1": unavailable_count})
        python_choice_count = sum(c["audit"].get("original_python_choice_count", 0) for c in cases)
        expected_python_choices = 3 * resamples * len(set(groups["dev"]))
        report.check("e4_combined_choice_count", python_choice_count == expected_python_choices,
                     {"actual": python_choice_count, "expected": expected_python_choices,
                      "note": "one shared Python choice stream for each dev EM+ratio pair"})
        replay_scope = {
            "e9": {"rows": 48, "required_resamples": E9_RESAMPLES,
                   "actual_resamples_used": resamples,
                   "outer_endpoint_only_rows": outer_count, "outer_actual_resamples_used": 0},
            "original": {
                "randomstate_stage2": {"rows": original_counts["randomstate_order"],
                                       "required_resamples": E9_RESAMPLES,
                                       "actual_resamples_used": resamples},
                "python_e4": {"rows": original_counts["python_random_order"],
                              "required_resamples": E9_RESAMPLES,
                              "actual_resamples_used": resamples,
                              "python_choice_count": python_choice_count},
                "default_rng_e8": {"rows": original_counts["default_rng_percentile"],
                                   "required_resamples": E8_RESAMPLES,
                                   "actual_resamples_used": original_resamples},
                "outer_endpoint_only": {"rows": outer_count, "actual_resamples_used": 0},
                "unavailable_forced_e1": {"rows": unavailable_count, "actual_resamples_used": 0},
            },
            "chunk_requested": chunk, "adaptive_chunk": True,
            "chunks_by_case": chunks_by_case(cases),
            "max_bootstrap_bytes": MAX_BOOTSTRAP_BYTES,
            "model_loaded": False, "decoder_run": False,
        }
        metadata = {
            "manifest": {"path": relpath(manifest_path), "sha256": extra_before[manifest_path],
                         "file_count": manifest["file_count"]},
            "audit_code_sha256": extra_before[script_path],
            "e9_source": {"path": relpath(e9_path), "sha256": before[relpath(e9_path)]},
            "protocol_documents": {
                name: extra_before[DOCS / name] for name in
                ("review_e9_plan.md", "review_e9_plan_amendment_1.md")
            },
            "paper_mapping": paper_mapping, "policy_provenance": policy_provenance,
            "dev_provenance": dev_provenance, "cycle_a_e8_audit": cycle_a,
            "summary_metadata": summary_metadata,
        }
        additional = {
            "replay_scope": replay_scope,
            "sensitivity_grid_recomputed": computed_grid,
            "combined_row_count": len(table_rows),
            "case_results": [compact_case_result(c) for c in cases],
            "limitations": audit_limitations(mode),
        }
        # This is deliberately after every input read and before any output write.
        inputs_unchanged = verify_input_hashes_unchanged(report, manifest, before, extra_before)
        metadata["manifest"]["inputs_unchanged"] = inputs_unchanged
        result = report.as_dict()
        result.update(metadata)
        result.update(additional)
        publish_outputs(out, prefix, result, table_rows)
        summary = {"mode": mode, "passed": result["passed"], "failures": len(result["failures"]),
                   "warnings": len(result["warnings"]), "text_findings": len(result["text_findings"]),
                   "rows": len(table_rows), "out": str(out)}
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if result["passed"] else 1
    except Exception as exc:
        report.check("audit_completed", False, {"error": type(exc).__name__, "message": str(exc)})
        result = report.as_dict()
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        failure_path = out
        if out.exists():
            failure_path = out.with_name(out.stem + "_failure" + out.suffix)
        try:
            write_json_new(failure_path, result)
        except Exception as publication_exc:
            print(f"failure-report publication also failed: {publication_exc}", file=sys.stderr)
        traceback.print_exc()
        return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("smoke", "full"):
        p = sub.add_parser(mode)
        p.add_argument("--out", required=True)
        p.add_argument("--table-prefix", required=True)
        p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p.add_argument("--chunk", type=int, default=2000)
        if mode == "smoke":
            p.add_argument("--resamples", type=int, default=100)
            p.add_argument("--e8-resamples", type=int, default=25)
    args = parser.parse_args(argv)
    if args.mode == "full":
        resamples, original_resamples = E9_RESAMPLES, E8_RESAMPLES
    else:
        resamples, original_resamples = args.resamples, args.e8_resamples
        if not (0 < resamples < E9_RESAMPLES and 0 < original_resamples < E8_RESAMPLES):
            parser.error("smoke resamples must be positive and below full counts")
    if args.chunk <= 0:
        parser.error("chunk must be positive")
    return run(args.mode, args.out, args.table_prefix, Path(args.manifest),
               resamples, original_resamples, args.chunk)


if __name__ == "__main__":
    sys.exit(main())

