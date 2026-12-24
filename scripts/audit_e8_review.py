"""Independent audit of the stored E8 test/gen results.

This script does not load a model or decode text. It recomputes summary
metrics from the stored per-example JSONL, checks data/checkpoint provenance,
and independently replays the primary bootstrap comparisons. It also compares
an E8 smoke run with the corresponding records in the full run.

Usage (from the repository root):
  python scripts/audit_e8_review.py smoke \
    --smoke runs/gate_exp/supp/review_e8_smoke.json \
    --out runs/gate_exp/supp/review_e8_smoke_audit.json
  python scripts/audit_e8_review.py full \
    --out runs/gate_exp/supp/review_e8_audit.json \
    --table-prefix results/review_e8_combined

Existing outputs are never overwritten; choose a new review prefix for a rerun.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracer.data import VerbSkeletonGrouper  # noqa: E402

SUPP = ROOT / "runs" / "gate_exp" / "supp"
FULL_SUMMARY = SUPP / "e8_test_gen_baselines.json"
POLICIES = (
    "forced_e0", "forced_e1", "forced_e3", "halting", "gate0_only",
    "entropy_matched", "margin_matched", "random_matched_0",
    "random_matched_1", "random_matched_2",
)
SMOKE_POLICIES = POLICIES[:7] + ("random_matched_0",)
REFERENCES = ("forced_e3", "forced_e1")
SEEDS = (0, 1, 2)
SPLITS = ("test", "gen")
EXPECTED_ROWS = {"test": 3000, "gen": 21000}
EXPECTED_VOCAB_SHA256 = "b7fcff5f852445a4a05da0e13eb4fed4da102df8923f5ac161db3bf90f15c14c"
TABLE_FIELDS = [
    "split", "seed", "policy", "n", "exact_match_pct",
    "calls_per_example", "audit_passed", "call_ratio_vs_e3",
    "call_ratio_vs_e1", "d_em_vs_e3_pp", "ci95_vs_e3_pp",
    "ni_m0.5_vs_e3", "ni_0_vs_e3", "d_em_vs_e1_pp",
    "ci95_vs_e1_pp", "ni_m0.5_vs_e1", "ni_0_vs_e1",
    "random_call_ratio_vs_halting",
]


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def per_sample_path(summary_path, split, seed):
    """Keep each summary bound to the JSONL files next to that summary."""
    path = Path(summary_path)
    return path.with_name(f"{path.stem}_per_sample_{split}_s{seed}.jsonl")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_lf(logical_form):
    """Split on whitespace and stand-alone parentheses, as in E8."""
    out = []
    for token in logical_form.split():
        buf = ""
        for char in token:
            if char in "()":
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(char)
            else:
                buf += char
        if buf:
            out.append(buf)
    return out


def read_cogs(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}: expected three TSV columns")
            src, lf, category = parts
            rows.append((src.split(), tokenize_lf(lf), category))
    return rows


def exact_mcnemar(correct_a, correct_b):
    """Two-sided exact McNemar test, computed independently of tracer."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired outcomes must have the same shape")
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return {"b": only_a, "c": only_b, "n_discordant": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        - n * math.log(2.0)
        for i in range(k + 1)
    ]
    top = max(log_terms)
    log_tail = top + math.log(sum(math.exp(v - top) for v in log_terms))
    p_value = min(1.0, 2.0 * math.exp(log_tail)) if log_tail < 0 else 1.0
    return {"b": only_a, "c": only_b, "n_discordant": n, "p_value": p_value}


def group_bootstrap(values, groups, n_resamples, seed=0, statistic="mean", chunk=128):
    """Group bootstrap written for this audit, with bounded memory chunks."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("values must be a vector or a two-column matrix")
    labels = {}
    ids = np.empty(len(x), dtype=np.int64)
    for i, group in enumerate(groups):
        ids[i] = labels.setdefault(group, len(labels))
    n_groups = len(labels)
    sums = np.zeros((n_groups, x.shape[1]), dtype=np.float64)
    np.add.at(sums, ids, x)
    sizes = np.bincount(ids, minlength=n_groups).astype(np.float64)

    def statistic_value(num, den):
        if statistic == "mean":
            return num[:, 0] / den
        if statistic == "ratio":
            return num[:, 0] / np.maximum(num[:, 1], 1e-12)
        raise ValueError(f"unknown statistic: {statistic}")

    point = float(statistic_value(sums.sum(axis=0, keepdims=True),
                                   np.array([sizes.sum()]))[0])
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    done = 0
    while done < n_resamples:
        size = min(chunk, n_resamples - done)
        pick = rng.integers(0, n_groups, size=(size, n_groups))
        num = sums[pick].sum(axis=1)
        den = sizes[pick].sum(axis=1)
        out[done:done + size] = statistic_value(num, den)
        done += size
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi)}


def verdict(lo, hi, margin):
    if lo >= margin:
        return "non-inferior"
    if hi < 0:
        return "worse"
    return "inconclusive"


class Report:
    def __init__(self, mode):
        self.mode = mode
        self.checks = []
        self.failures = []
        self.warnings = []

    def check(self, name, passed, details=None, critical=True):
        entry = {"name": name, "passed": bool(passed)}
        if details is not None:
            entry["details"] = details
        self.checks.append(entry)
        if not passed:
            (self.failures if critical else self.warnings).append(entry)

    def warn(self, name, details):
        self.warnings.append({"name": name, "details": details})

    def as_dict(self):
        return {
            "script": "audit_e8_review", "mode": self.mode,
            "passed": not self.failures,
            "n_checks": len(self.checks),
            "checks": self.checks,
            "failures": self.failures,
            "warnings": self.warnings,
        }


def _close(actual, expected, rel=1e-10, abs_tol=1e-12):
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_tol)


def p_value_close(actual, expected):
    """Compare probabilities without an absolute tolerance that hides tiny p."""
    actual, expected = float(actual), float(expected)
    if actual == 0.0 or expected == 0.0:
        return actual == expected
    return math.isclose(actual, expected, rel_tol=1e-10, abs_tol=0.0)


def _rounded(actual, expected, digits):
    return round(float(actual), digits) == expected


def validate_records(records, rows, groups, policies):
    errors = []
    if len(records) != len(rows):
        errors.append(f"row count {len(records)} != {len(rows)}")
    for i, (record, row) in enumerate(zip(records, rows)):
        if record.get("line") != i:
            errors.append(f"record {i}: line={record.get('line')}")
        if record.get("cat") != row[2]:
            errors.append(f"record {i}: category mismatch")
        if record.get("group") != groups[i]:
            errors.append(f"record {i}: group mismatch")
        pol = record.get("pol", {})
        if set(pol) != set(policies):
            errors.append(f"record {i}: policy set mismatch")
            continue
        for name in policies:
            value = pol[name]
            if (not isinstance(value, list) or len(value) != 2
                    or type(value[0]) is not int or value[0] not in (0, 1)
                    or type(value[1]) is not int or value[1] <= 0):
                errors.append(f"record {i}: invalid {name} value {value}")
        if len(errors) >= 20:
            break
    return errors


def arrays_from_records(records, policies):
    return {
        name: (
            np.asarray([r["pol"][name][0] for r in records], dtype=np.float64),
            np.asarray([r["pol"][name][1] for r in records], dtype=np.float64),
        )
        for name in policies
    }


def audit_comparison(report, split, seed, name, reference, arrays, groups,
                     stored, resamples, independent):
    a, nc_a = arrays[name]
    b, nc_b = arrays[reference]
    label = f"{split}/s{seed}/{name}/vs_{reference}"
    mc = exact_mcnemar(a, b)
    stored_mc = stored["mcnemar"]
    report.check(label + "/mcnemar_counts",
                 all(mc[k] == stored_mc[k] for k in ("b", "c", "n_discordant")),
                 {"recomputed": mc, "stored": stored_mc})
    report.check(label + "/mcnemar_p",
                 p_value_close(mc["p_value"], stored_mc["p_value"]),
                 {"recomputed": mc["p_value"], "stored": stored_mc["p_value"]})
    d_em = 100.0 * float(np.mean(a - b))
    call_ratio = float(nc_a.sum() / nc_b.sum())
    report.check(label + "/d_em", _rounded(d_em, stored["d_em_pp"], 3),
                 {"recomputed": d_em, "stored": stored["d_em_pp"]})
    report.check(label + "/call_ratio", _rounded(call_ratio, stored["call_ratio"], 4),
                 {"recomputed": call_ratio, "stored": stored["call_ratio"]})

    if independent:
        ci = group_bootstrap(a - b, groups, resamples, statistic="mean")
        ratio_ci = group_bootstrap(np.column_stack([nc_a, nc_b]), groups,
                                   resamples, statistic="ratio")
        ci_pp = [100 * ci["lo"], 100 * ci["hi"]]
        ratio_ci_values = [ratio_ci["lo"], ratio_ci["hi"]]
        report.check(label + "/independent_ci",
                     all(_rounded(ci_pp[i], stored["ci95_pp"][i], 3) for i in (0, 1)),
                     {"recomputed": ci_pp, "stored": stored["ci95_pp"]})
        report.check(label + "/independent_call_ratio_ci",
                     all(_rounded(ratio_ci_values[i], stored["call_ratio_ci95"][i], 4)
                         for i in (0, 1)),
                     {"recomputed": ratio_ci_values, "stored": stored["call_ratio_ci95"]})
        lo, hi = ci["lo"], ci["hi"]
    else:
        ci_pp = stored["ci95_pp"]
        lo, hi = stored["ci95_pp"][0] / 100.0, stored["ci95_pp"][1] / 100.0
        report.check(label + "/call_ratio_ci_structure",
                     stored["call_ratio_ci95"][0] <= stored["call_ratio"]
                     <= stored["call_ratio_ci95"][1]
                     and stored["call_ratio_ci95"][0] <= stored["call_ratio_ci95"][1])

    verdicts = {
        "-0.5": verdict(lo, hi, -0.005),
        "0": verdict(lo, hi, 0.0),
    }
    report.check(label + "/verdict_m0.5",
                 verdicts["-0.5"] == stored["verdict_margin_m0.5pp"],
                 {"recomputed": verdicts["-0.5"], "stored": stored["verdict_margin_m0.5pp"]})
    report.check(label + "/verdict_0",
                 verdicts["0"] == stored["verdict_margin_0"],
                 {"recomputed": verdicts["0"], "stored": stored["verdict_margin_0"]})
    return {
        "d_em_pp": d_em, "ci95_pp": ci_pp, "call_ratio": call_ratio,
        "verdicts": verdicts, "mcnemar": mc,
    }


def checklist_hashes():
    text = (ROOT / "docs" / "COGS_GEN_UNSEAL_CHECKLIST.md").read_text(encoding="utf-8")
    match = re.search(r"## 9\..*?```json\s*(\{.*?\})\s*```", text, re.S)
    if not match:
        raise ValueError("could not parse checklist section 9")
    return json.loads(match.group(1))


def audit_provenance(report, summary):
    manifest = read_json(ROOT / "configs" / "cogs_manifest.json")
    hashes = {}
    for split in ("train", "dev", "test", "gen"):
        path = ROOT / "data" / "cogs" / f"{split}.tsv"
        raw = path.read_bytes()
        raw_hash = sha256_bytes(raw)
        normalized_hash = sha256_bytes(raw.replace(b"\r\n", b"\n"))
        git_blob = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"HEAD:data/cogs/{split}.tsv"],
            capture_output=True, check=True).stdout
        git_hash = sha256_bytes(git_blob)
        report.check(f"data/{split}/raw_matches_e8",
                     raw_hash.startswith(summary["data_sha256_16"][split]),
                     {"actual": raw_hash, "e8_prefix": summary["data_sha256_16"][split]})
        report.check(f"data/{split}/normalized_matches_manifest",
                     normalized_hash == manifest[split]["sha256"] == git_hash,
                     {"normalized": normalized_hash, "manifest": manifest[split]["sha256"],
                      "git_blob": git_hash})
        hashes[split] = {"raw": raw_hash, "normalized_lf": normalized_hash, "git_blob": git_hash}

    old = checklist_hashes()
    checkpoint_lineage = {}
    for seed in SEEDS:
        name = f"R2_s{seed}"
        released = ROOT / "checkpoints" / f"{name}.pt"
        gate = ROOT / "runs" / "gate_exp" / f"{name}.pt"
        cogs = ROOT / "runs" / "cogs" / f"{name}.pt"
        released_hash = sha256_path(released)
        gate_hash = sha256_path(gate)
        cogs_hash = sha256_path(cogs)
        report.check(f"checkpoint/{name}/released_matches_e8_and_gate",
                     released_hash == gate_hash
                     and released_hash.startswith(summary["checkpoint_sha256_16"][name]),
                     {"released": released_hash, "gate_exp": gate_hash,
                      "e8_prefix": summary["checkpoint_sha256_16"][name]})
        report.check(f"checkpoint/{name}/old_cogs_lineage_matches_checklist",
                     cogs_hash.startswith(old[name]),
                     {"runs_cogs": cogs_hash, "checklist_prefix": old[name]})
        checkpoint_lineage[name] = {
            "released_and_gate_exp": released_hash,
            "runs_cogs": cogs_hash,
            "checklist_section9_prefix": old[name],
        }
    vocab_released = ROOT / "checkpoints" / "vocab.json"
    vocab_gate = ROOT / "runs" / "gate_exp" / "vocab.json"
    vocab_released_hash = sha256_path(vocab_released)
    vocab_gate_hash = sha256_path(vocab_gate)
    vocab_head_hash = sha256_bytes(subprocess.run(
        ["git", "-C", str(ROOT), "show", "HEAD:checkpoints/vocab.json"],
        capture_output=True, check=True).stdout)
    vocab_e8_hash = sha256_bytes(subprocess.run(
        ["git", "-C", str(ROOT), "show", "729b75c:checkpoints/vocab.json"],
        capture_output=True, check=True).stdout)
    report.check("vocab/pinned_lineage",
                 vocab_released_hash == vocab_gate_hash == vocab_head_hash
                 == vocab_e8_hash == EXPECTED_VOCAB_SHA256,
                 {"released": vocab_released_hash, "gate_exp": vocab_gate_hash,
                  "git_head": vocab_head_hash, "git_e8": vocab_e8_hash,
                  "pinned": EXPECTED_VOCAB_SHA256})
    return {
        "data": hashes,
        "checkpoints": checkpoint_lineage,
        "vocab": {"released": vocab_released_hash, "gate_exp": vocab_gate_hash,
                  "git_head": vocab_head_hash, "git_e8": vocab_e8_hash,
                  "pinned": EXPECTED_VOCAB_SHA256},
    }


def audit_full(summary_path=FULL_SUMMARY):
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    report = Report("full")
    args = summary["arguments"]
    report.check("full_run_arguments",
                 args["n"] == 0 and args["calib_n"] == 1000
                 and args["resamples"] == 5000 and args["random_repeats"] == 3
                 and args["seeds"] == list(SEEDS) and set(args["splits"]) == set(SPLITS),
                 args)
    provenance = audit_provenance(report, summary)
    train_rows = read_cogs(ROOT / "data" / "cogs" / "train.tsv")
    grouper = VerbSkeletonGrouper(train_rows)
    table_rows = []
    random_summary = {}
    margin_agreement = []

    for split in SPLITS:
        rows = read_cogs(ROOT / "data" / "cogs" / f"{split}.tsv")
        groups = [grouper(row[0]) for row in rows]
        report.check(f"{split}/source_rows", len(rows) == EXPECTED_ROWS[split], len(rows))
        random_summary[split] = []
        for seed in SEEDS:
            print(f"auditing {split} seed {seed}", flush=True)
            seed_summary = summary["splits"][split]["seeds"][str(seed)]
            policies = tuple(seed_summary["policies"])
            report.check(f"{split}/s{seed}/policy_set", set(policies) == set(POLICIES),
                         list(policies))
            path = per_sample_path(summary_path, split, seed)
            records = read_jsonl(path)
            errors = validate_records(records, rows, groups, policies)
            report.check(f"{split}/s{seed}/records", not errors,
                         {"n": len(records), "errors": errors})
            arrays = arrays_from_records(records, policies)
            report.check(f"{split}/s{seed}/n_groups",
                         summary["splits"][split]["n_groups"] == len(set(groups)),
                         {"stored": summary["splits"][split]["n_groups"],
                          "recomputed": len(set(groups))})

            summary_errors = []
            for name in policies:
                em, calls = arrays[name]
                stored = seed_summary["policies"][name]
                if not _rounded(100 * em.mean(), stored["exact_match_pct"], 3):
                    summary_errors.append(f"{name}: EM")
                if not _rounded(calls.mean(), stored["calls_per_example"], 3):
                    summary_errors.append(f"{name}: calls")
                if stored["audit_passed"] is not True:
                    summary_errors.append(f"{name}: audit flag")
            report.check(f"{split}/s{seed}/policy_summaries", not summary_errors,
                         summary_errors)

            category_errors = []
            for category in sorted({row[2] for row in rows}):
                indices = [i for i, row in enumerate(rows) if row[2] == category]
                stored_category = seed_summary["by_category"][category]
                if stored_category["n"] != len(indices):
                    category_errors.append(f"{category}: n")
                for name in policies:
                    value = round(100 * float(arrays[name][0][indices].mean()), 2)
                    if value != stored_category[name]:
                        category_errors.append(f"{category}/{name}: {value} != {stored_category[name]}")
            report.check(f"{split}/s{seed}/category_summaries", not category_errors,
                         category_errors[:20])

            computed = {}
            for name in policies:
                computed[name] = {}
                for reference in REFERENCES:
                    stored = seed_summary["policies"][name][f"vs_{reference}"]
                    computed[name][reference] = audit_comparison(
                        report, split, seed, name, reference, arrays, groups,
                        stored, args["resamples"], independent=(name == "halting"))

            halt_calls = arrays["halting"][1].sum()
            for name in policies:
                c3 = computed[name]["forced_e3"]
                c1 = computed[name]["forced_e1"]
                random_ratio = None
                if name.startswith("random_matched_"):
                    random_ratio = float(arrays[name][1].sum() / halt_calls)
                    random_summary[split].append({
                        "seed": seed, "policy": name,
                        "random_over_halting_calls": random_ratio,
                    })
                table_rows.append({
                    "split": split, "seed": seed, "policy": name, "n": len(records),
                    "exact_match_pct": round(100 * float(arrays[name][0].mean()), 3),
                    "calls_per_example": round(float(arrays[name][1].mean()), 3),
                    "audit_passed": bool(seed_summary["policies"][name]["audit_passed"]),
                    "call_ratio_vs_e3": round(c3["call_ratio"], 4),
                    "call_ratio_vs_e1": round(c1["call_ratio"], 4),
                    "d_em_vs_e3_pp": round(c3["d_em_pp"], 3),
                    "ci95_vs_e3_pp": json.dumps([round(x, 3) for x in c3["ci95_pp"]]),
                    "ni_m0.5_vs_e3": c3["verdicts"]["-0.5"],
                    "ni_0_vs_e3": c3["verdicts"]["0"],
                    "d_em_vs_e1_pp": round(c1["d_em_pp"], 3),
                    "ci95_vs_e1_pp": json.dumps([round(x, 3) for x in c1["ci95_pp"]]),
                    "ni_m0.5_vs_e1": c1["verdicts"]["-0.5"],
                    "ni_0_vs_e1": c1["verdicts"]["0"],
                    "random_call_ratio_vs_halting": (
                        round(random_ratio, 4) if random_ratio is not None else ""),
                })

            top1_em = arrays["halting"][0]
            margin_em = arrays["margin_matched"][0]
            margin_agreement.append({
                "split": split, "seed": seed,
                "correctness_disagreements": int(np.sum(top1_em != margin_em)),
                "call_count_disagreements": int(np.sum(arrays["halting"][1] != arrays["margin_matched"][1])),
                "note": "JSONL stores correctness and calls, not predicted token sequences",
            })

        ratios = [r["random_over_halting_calls"] for r in random_summary[split]]
        if ratios and (min(ratios) < 0.95 or max(ratios) > 1.05):
            report.warn("random_call_ratio_not_exactly_matched", {
                "split": split, "min": min(ratios), "max": max(ratios),
                "note": "Probabilities were stop-rate matched on train; evaluate actual calls before claiming call matching",
            })

    result = report.as_dict()
    result.update({
        "source_summary": str(summary_path),
        "provenance": provenance,
        "random_call_matching": random_summary,
        "margin_gate_correctness": margin_agreement,
        "combined_row_count": len(table_rows),
        "audit_scope_note": (
            "Stored hook flags and summary values were checked; this script does not load a model "
            "or independently replay decoder/hooks. Decoder/hook replay is performed only by the "
            "separate E8 smoke command. Independent bootstrap replay is limited to primary halting "
            "comparisons; non-primary intervals receive internal-consistency checks only."
        ),
    })
    return result, table_rows


def deep_differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{path}/{key}: missing")
            else:
                out.extend(deep_differences(a[key], b[key], f"{path}/{key}"))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b))
                for d in deep_differences(x, y, f"{path}/{i}")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if _close(a, b, rel=1e-12, abs_tol=1e-12) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def validate_policy_schema(records, policies, label):
    """Return (error_count, capped_examples) for policy structure, not values."""
    count = 0
    examples = []

    def error(message):
        nonlocal count
        count += 1
        if len(examples) < 20:
            examples.append(message)

    for i, record in enumerate(records):
        pol = record.get("pol")
        if not isinstance(pol, dict):
            error(f"{label} record {i}: pol is not an object")
            continue
        if set(pol) != set(policies):
            error(f"{label} record {i}: policy set mismatch; "
                  f"missing={sorted(set(policies) - set(pol))}, "
                  f"extra={sorted(set(pol) - set(policies))}")
        for name in policies:
            if name not in pol:
                continue
            value = pol[name]
            if (not isinstance(value, list) or len(value) != 2
                    or type(value[0]) is not int or value[0] not in (0, 1)
                    or type(value[1]) is not int or value[1] <= 0):
                error(f"{label} record {i}/{name}: invalid value {value}")
    return count, examples


def compare_smoke_records(smoke_records, full_records, policies, full_policies=None):
    """Validate both schemas before separating deterministic and random values."""
    full_policies = policies if full_policies is None else full_policies
    result = {
        "deterministic_cells": 0, "deterministic_mismatches": [],
        "deterministic_failure_count": 0,
        "random_cells": 0, "random_mismatches": [],
    }
    for label, records, expected in (("smoke", smoke_records, policies),
                                     ("full", full_records, full_policies)):
        count, examples = validate_policy_schema(records, expected, label)
        result["deterministic_failure_count"] += count
        result["deterministic_mismatches"].extend(examples)
    if result["deterministic_failure_count"]:
        return result

    full_by_line = {record["line"]: record for record in full_records}
    for smoke in smoke_records:
        full = full_by_line.get(smoke.get("line"))
        if full is None:
            result["deterministic_failure_count"] += 1
            result["deterministic_mismatches"].append(
                f"line {smoke.get('line')}: missing in full run")
            continue
        for field in ("group", "cat"):
            if smoke.get(field) != full.get(field):
                result["deterministic_failure_count"] += 1
                result["deterministic_mismatches"].append(
                    f"line {smoke['line']}: {field} mismatch")
        for name in policies:
            random = name.startswith("random_")
            cell_key = "random_cells" if random else "deterministic_cells"
            mismatch_key = "random_mismatches" if random else "deterministic_mismatches"
            result[cell_key] += 1
            if smoke["pol"][name] != full["pol"][name]:
                if not random:
                    result["deterministic_failure_count"] += 1
                result[mismatch_key].append(
                    f"line {smoke['line']}/{name}: "
                    f"{smoke['pol'][name]} != {full['pol'][name]}")
    return result


def compare_record_maps(smoke_records, full_records, policies):
    """Backward-compatible exact comparison used by the unit tests."""
    result = compare_smoke_records(smoke_records, full_records, policies)
    cells = result["deterministic_cells"] + result["random_cells"]
    mismatches = result["deterministic_mismatches"] + result["random_mismatches"]
    return cells, mismatches


def audit_smoke(smoke_path, full_summary_path=FULL_SUMMARY):
    smoke_path = Path(smoke_path)
    full_summary_path = Path(full_summary_path)
    smoke = read_json(smoke_path)
    full = read_json(full_summary_path)
    report = Report("smoke")
    args = smoke["arguments"]
    report.check("smoke_arguments",
                 args["n"] == 32 and args["calib_n"] == 1000
                 and args["resamples"] == 100 and args["random_repeats"] == 1
                 and args["seeds"] == [0] and set(args["splits"]) == set(SPLITS), args)
    total_cells = 0
    deterministic_cells = 0
    random_cells = 0
    deterministic_failures = 0
    deterministic_mismatches = []
    random_mismatches = []
    compared = {}
    for split in SPLITS:
        seed = 0
        seed_summary = smoke["splits"][split]["seeds"][str(seed)]
        policies = tuple(seed_summary["policies"])
        report.check(f"{split}/smoke_policy_set", set(policies) == set(SMOKE_POLICIES), list(policies))
        report.check(f"{split}/smoke_audits",
                     all(p["audit_passed"] is True for p in seed_summary["policies"].values()))
        smoke_records = read_jsonl(per_sample_path(smoke_path, split, seed))
        full_records = read_jsonl(per_sample_path(full_summary_path, split, seed))
        report.check(f"{split}/smoke_rows",
                     len(smoke_records) == 32
                     and len({r["line"] for r in smoke_records}) == 32,
                     len(smoke_records))
        full_policies = tuple(full["splits"][split]["seeds"][str(seed)]["policies"])
        report.check(f"{split}/full_policy_set", set(full_policies) == set(POLICIES),
                     list(full_policies))
        comparison = compare_smoke_records(
            smoke_records, full_records, policies, full_policies=full_policies)
        cells = comparison["deterministic_cells"] + comparison["random_cells"]
        total_cells += cells
        deterministic_cells += comparison["deterministic_cells"]
        random_cells += comparison["random_cells"]
        deterministic_failures += comparison["deterministic_failure_count"]
        deterministic_mismatches.extend(
            f"{split}: {m}" for m in comparison["deterministic_mismatches"])
        random_mismatches.extend(
            f"{split}: {m}" for m in comparison["random_mismatches"])
        calibration_diffs = deep_differences(
            seed_summary["calibration"],
            full["splits"][split]["seeds"][str(seed)]["calibration"])
        report.check(f"{split}/calibration_matches_full", not calibration_diffs,
                     calibration_diffs[:20])
        summary_errors = []
        for name, stored in seed_summary["policies"].items():
            em = np.asarray([r["pol"][name][0] for r in smoke_records], dtype=np.float64)
            calls = np.asarray([r["pol"][name][1] for r in smoke_records], dtype=np.float64)
            if not _rounded(100 * em.mean(), stored["exact_match_pct"], 3):
                summary_errors.append(f"{name}: EM")
            if not _rounded(calls.mean(), stored["calls_per_example"], 3):
                summary_errors.append(f"{name}: calls")
        report.check(f"{split}/smoke_summary_values", not summary_errors, summary_errors)
        compared[split] = {
            "records": len(smoke_records), "cells": cells,
            "deterministic_cells": comparison["deterministic_cells"],
            "deterministic_mismatch_count": comparison["deterministic_failure_count"],
            "random_cells": comparison["random_cells"],
            "random_mismatch_count": len(comparison["random_mismatches"]),
        }
    report.check("deterministic_smoke_replay", deterministic_failures == 0,
                 {"compared_cells": deterministic_cells,
                  "mismatch_count": deterministic_failures,
                  "examples": deterministic_mismatches[:20]})
    if random_mismatches:
        report.warn("random_cross_batch_differences", {
            "compared_cells": random_cells,
            "mismatch_count": len(random_mismatches),
            "examples": random_mismatches[:20],
            "note": (
                "Random draws depend on batch composition and active-row order. "
                "Cross-batch EM and call differences are informational, not deterministic failures "
                "and not evidence that either EM or calls must be invariant."
            ),
        })
    result = report.as_dict()
    result.update({
        "smoke_summary": str(smoke_path), "full_summary": str(full_summary_path),
        "compared": compared, "compared_cells": total_cells,
        "deterministic_cells": deterministic_cells, "random_cells": random_cells,
        "deterministic_failure_count": deterministic_failures,
        "random_mismatch_count": len(random_mismatches),
    })
    return result


def ensure_new(paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing audit outputs: " + ", ".join(existing))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def write_json_new(path, value):
    ensure_new([path])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)
        f.write("\n")


def write_tables(prefix, rows, audit_passed):
    csv_path = Path(str(prefix) + ".csv")
    md_path = Path(str(prefix) + ".md")
    ensure_new([csv_path, md_path])
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# E8 combined audit table", "",
        f"Audit passed: **{audit_passed}**. Values are recomputed from stored per-example JSONL; "
        "confidence intervals and verdicts are from the audited E8 summary.", "",
        "Random policies were stop-rate matched on training data, not exactly call matched on each evaluation split. "
        "The final column reports their actual random/halting call ratio.", "",
    ]
    for split in SPLITS:
        for seed in SEEDS:
            lines.extend([
                f"## {split} — seed {seed}", "",
                "| Policy | EM % | Calls/ex | Ratio e3 | Δe3 pp [95% CI] | NI -0.5 / 0 | Δe1 pp [95% CI] | Ratio e1 | Random/halt calls |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for row in (r for r in rows if r["split"] == split and r["seed"] == seed):
                lines.append(
                    f"| {row['policy']} | {row['exact_match_pct']:.3f} | {row['calls_per_example']:.3f} "
                    f"| {row['call_ratio_vs_e3']:.4f} | {row['d_em_vs_e3_pp']:+.3f} {row['ci95_vs_e3_pp']} "
                    f"| {row['ni_m0.5_vs_e3']} / {row['ni_0_vs_e3']} "
                    f"| {row['d_em_vs_e1_pp']:+.3f} {row['ci95_vs_e1_pp']} "
                    f"| {row['call_ratio_vs_e1']:.4f} | {row['random_call_ratio_vs_halting']} |")
            lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--smoke", required=True, type=Path)
    smoke.add_argument("--full-summary", type=Path, default=FULL_SUMMARY)
    smoke.add_argument("--out", type=Path, required=True)
    full = sub.add_parser("full")
    full.add_argument("--summary", type=Path, default=FULL_SUMMARY)
    full.add_argument("--out", type=Path, required=True)
    full.add_argument("--table-prefix", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "smoke":
        ensure_new([args.out])
        result = audit_smoke(args.smoke, args.full_summary)
        write_json_new(args.out, result)
        print(json.dumps({"out": str(args.out), "passed": result["passed"],
                          "failures": len(result["failures"]),
                          "warnings": len(result["warnings"]),
                          "compared_cells": result["compared_cells"]}, indent=2))
        return 0 if result["passed"] else 1

    csv_path = Path(str(args.table_prefix) + ".csv")
    md_path = Path(str(args.table_prefix) + ".md")
    ensure_new([args.out, csv_path, md_path])
    result, rows = audit_full(args.summary)
    write_json_new(args.out, result)
    write_tables(args.table_prefix, rows, result["passed"])
    print(json.dumps({"out": str(args.out), "table_csv": str(csv_path),
                      "table_md": str(md_path), "passed": result["passed"],
                      "failures": len(result["failures"]),
                      "warnings": len(result["warnings"]),
                      "rows": len(rows)}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
