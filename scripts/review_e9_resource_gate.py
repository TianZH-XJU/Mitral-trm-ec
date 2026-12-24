"""Measure one full-shaped, reduced-resample E9 audit resource case.

This script loads stored JSONL outcomes only. It never loads a model or runs a
decoder. Each invocation writes a new review_e9_resource_*.json file exclusively.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from scripts import review_e9_audit as audit


class PeakRSS:
    """Sample this process's RSS while the benchmark runs."""

    def __init__(self, interval_seconds=0.005):
        self.interval_seconds = interval_seconds
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.wait(self.interval_seconds):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def load_records(kind):
    if kind == "gen":
        path = audit.SUPP / "e8_test_gen_baselines_per_sample_gen_s0.jsonl"
        records = audit.read_jsonl(path)
        return path, records, {
            "policy": [r["pol"]["halting"][0] for r in records],
            "reference": [r["pol"]["forced_e3"][0] for r in records],
            "policy_calls": [r["pol"]["halting"][1] for r in records],
            "reference_calls": [r["pol"]["forced_e3"][1] for r in records],
        }
    if kind == "e4":
        path = audit.SUPP / "e4_dev_per_sample_s0.jsonl"
        records = audit.read_jsonl(path)
        return path, records, {
            "policy": [r["em"] for r in records],
            "reference": [r["base_em"] for r in records],
            "policy_calls": [r["ncell"] for r in records],
            "reference_calls": [r["base_ncell"] for r in records],
        }
    raise ValueError(kind)


def validate_output(path):
    path = Path(path).resolve()
    if path.parent != audit.SUPP or not path.name.startswith("review_e9_resource_"):
        raise audit.AuditError("resource output must be a new review_e9_resource_*.json in supp")
    if path.suffix != ".json" or path.exists():
        raise audit.AuditError("resource output must be an unused .json path")
    return path


def run(kind, resamples, chunk, adaptive, out):
    if kind not in {"gen", "e4"}:
        raise ValueError(kind)
    if type(resamples) is not int or resamples <= 0 or type(chunk) is not int or chunk <= 0:
        raise ValueError("resamples and chunk must be positive integers")
    out = validate_output(out)
    expected_source = (audit.SUPP / ("e8_test_gen_baselines_per_sample_gen_s0.jsonl"
                       if kind == "gen" else "e4_dev_per_sample_s0.jsonl"))
    source_hash_before = audit.sha256_path(expected_source)
    with PeakRSS() as peak:
        started = time.perf_counter()
        source_path, records, columns = load_records(kind)
        if source_path != expected_source:
            raise audit.AuditError("benchmark source path changed")
        groups = [r["group"] for r in records]
        values = {key: np.asarray(value, dtype=np.float64) for key, value in columns.items()}
        if kind == "gen":
            call_values = np.column_stack([values["policy_calls"], values["reference_calls"]])
            result = audit.numpy_percentile_bootstrap(
                call_values, groups, resamples, seed=0, statistic="ratio",
                chunk=chunk, adaptive=adaptive)
            endpoints = {key: result[key] for key in ("point", "lo", "hi")}
            work_count = resamples * len(set(groups))
            work_unit = "numpy_group_draws"
            extra = {"statistic": "ratio", "method": "default_rng_percentile",
                     "chunk_requested": chunk, "chunk_used": result["chunk_used"],
                     "adaptive": adaptive, "max_bootstrap_bytes": audit.MAX_BOOTSTRAP_BYTES}
        else:
            result = audit.python_random_paired_em_ratio(
                values["policy"], values["reference"], values["policy_calls"],
                values["reference_calls"], groups, resamples, seed=0)
            endpoints = {"em": result["em"], "ratio": result["ratio"]}
            work_count = result["choice_count"]
            work_unit = "python_group_choices"
            extra = {"method": "python_random_paired_em_ratio", "adaptive": False}
        elapsed = time.perf_counter() - started
        payload = {
            "script": "review_e9_resource_gate", "kind": kind,
            "source_path": audit.relpath(source_path),
            "source_sha256": source_hash_before,
            "audit_code_sha256": audit.sha256_path(Path(audit.__file__).resolve()),
            "resource_code_sha256": audit.sha256_path(Path(__file__).resolve()),
            "n": len(records), "n_groups": len(set(groups)),
            "resamples": resamples, "work_count": work_count, "work_unit": work_unit,
            "elapsed_seconds_including_load": elapsed,
            "peak_rss_bytes": peak.peak, "endpoints": endpoints,
            "model_loaded": False, "decoder_run": False, **extra,
        }
        # Hash the source after the benchmark as well as before publication.
        payload["source_unchanged_after_run"] = (
            payload["source_sha256"] == audit.sha256_path(source_path))
        audit.write_json_new(out, payload)
    print(json.dumps({"kind": kind, "out": str(out), "elapsed_seconds": elapsed,
                      "peak_rss_bytes": peak.peak, "work_count": work_count}, ensure_ascii=False),
          flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("gen", "e4"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--resamples", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.resamples <= 0 or args.chunk <= 0:
        parser.error("resamples and chunk must be positive")
    return run(args.kind, args.resamples, args.chunk, args.adaptive, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
