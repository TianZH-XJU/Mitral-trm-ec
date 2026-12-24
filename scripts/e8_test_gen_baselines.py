"""Test-set and generalization-set evaluation of causal halting, with baselines.

Reviewer requests addressed here:
  (1) the main halting result was reported on 256 training examples; this
      script evaluates the frozen GRU checkpoints on the official COGS test
      and generalization splits;
  (2) it compares threshold halting with the fixed depths and with simpler
      halting rules.

Nothing is tuned on the evaluated splits. The alternative thresholds and the
stop probabilities of the random control are matched, on a sample of the
*training* split, to the stop rates of the frozen rule (top-1 > 0.85 at gate
0, top-1 > 0.90 at gate 1).

Policies
  forced_e0 / forced_e1 / forced_e3   every token gets 0 / 1 / 3 refinements
  halting                              the frozen two-gate rule of the paper
  gate0_only                           the first gate only; tokens that pass run to depth 3
  entropy_matched                      entropy gates with the same stop rates as the frozen rule
  margin_matched                       top-1/top-2 margin gates with the same stop rates
  random_matched (several seeds)       stop at random with the same stop rates

Primary comparisons: halting against forced e3 at the paper's margin
(-0.5 pp), and halting against forced e1. They were written down after
smoke tests and a code review had decoded sub-samples (60 to 200 examples)
of both splits, but before any full-split result was seen. Every other
cell is exploratory; no correction for multiple comparisons is applied.
McNemar p-values treat examples as independent units and are not
clustered by template, unlike the intervals.

For every policy and split the script reports exact match, executed calls per
example, the call ratio against forced e3 and forced e1, the paired exact
match difference against both with a group-cluster bootstrap interval and a
non-inferiority verdict at two margins (-0.5 pp as in the paper, and 0), and
an exact McNemar test. On the generalization split every category is
reported.

Usage:
    python scripts/e8_test_gen_baselines.py                        # seeds 0,1,2 on test and gen
    # smoke test: always pass --out, so that the full-run files are not overwritten
    python scripts/e8_test_gen_baselines.py --n 200 --resamples 200 --random_repeats 1 \
        --out <a file outside runs/>

Outputs: runs/gate_exp/supp/e8_test_gen_baselines.json and, next to it,
         e8_test_gen_baselines_per_sample_{split}_s{seed}.jsonl
         A smoke test must pass its own --out, otherwise it overwrites both.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_cogs import load_cogs  # noqa: E402
from data_scan import BOS, EOS, PAD, to_ids  # noqa: E402
from model_recursive import RecursiveSeq2Seq  # noqa: E402
from model_seq2seq import ids_to_tokens  # noqa: E402
from tracer import bootstrap, halting  # noqa: E402
from tracer.data import VerbSkeletonGrouper  # noqa: E402

TAU0, TAU1 = 0.85, 0.90
OUT = ROOT / "runs" / "gate_exp" / "supp"
MAX_LEN, BATCH = 200, 64


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_model(seed):
    v = json.load(open(ROOT / "checkpoints" / "vocab.json", encoding="utf-8"))
    model = RecursiveSeq2Seq(len(v["src_itos"]), len(v["tgt_itos"]), 64, 128, max_extra=3)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"R2_s{seed}.pt", map_location="cpu"))
    src_stoi = {t: i for i, t in enumerate(v["src_itos"])}
    return model.eval(), src_stoi, v["tgt_itos"]


def batches_of(rows, src_stoi):
    # rows are (line_number, source_tokens, target_tokens, category)
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        yield [to_ids(r[1], src_stoi) for r in chunk], [r[2] for r in chunk]


def run(model, rows, src_stoi, tgt_itos, policy, trace=None):
    decoder = halting.CausalHaltingDecoder(halting.GRUOps(model), policy,
                                           max_extra=3, max_len=MAX_LEN)
    em, n_cell, passed = [], [], True
    for srcs, golds in batches_of(rows, src_stoi):
        r = decoder.decode(srcs, bos=BOS, eos=EOS, pad=PAD, trace=trace)
        passed = passed and r.audit_passed
        for res, gold in zip(r.results, golds):
            em.append(float(ids_to_tokens(res.tokens, tgt_itos) == gold))
            n_cell.append(res.n_cell)
            # a forced depth runs exactly K + 1 calls per generated token
            k = getattr(policy, "extra", None)
            if k is not None and res.n_cell != (k + 1) * res.n_generated:
                raise RuntimeError(f"{policy.name()}: {res.n_cell} calls for "
                                   f"{res.n_generated} tokens (checkpoint or decoder mismatch)")
    return np.array(em), np.array(n_cell), passed


def calibrate(model, train_rows, src_stoi, tgt_itos):
    """Stop rates of the frozen rule and matched settings for the baselines,
    measured on training examples only."""
    trace = {"gate0": [], "gate1": [], "stop0": []}
    run(model, train_rows, src_stoi, tgt_itos,
        halting.ThresholdPolicy("top1", TAU0, "top1", TAU1), trace=trace)
    g0, g1 = trace["gate0"], trace["gate1"]
    rate0 = float(np.mean(trace["stop0"]))
    rate1 = float(np.mean([x["top1"] > TAU1 for x in g1]))
    tau = {
        "entropy": [halting.matched_threshold([x["entropy"] for x in g0], rate0, "low"),
                    halting.matched_threshold([x["entropy"] for x in g1], rate1, "low")],
        "margin": [halting.matched_threshold([x["margin"] for x in g0], rate0, "high"),
                   halting.matched_threshold([x["margin"] for x in g1], rate1, "high")]}
    # stop rates the matched thresholds reach on the calibration sample itself
    achieved = {
        "entropy": [float(np.mean([x["entropy"] <= tau["entropy"][0] for x in g0])),
                    float(np.mean([x["entropy"] <= tau["entropy"][1] for x in g1]))],
        "margin": [float(np.mean([x["margin"] > tau["margin"][0] for x in g0])),
                   float(np.mean([x["margin"] > tau["margin"][1] for x in g1]))]}
    return {"n_calibration_examples": len(train_rows), "n_tokens_gate0": len(g0),
            "n_tokens_gate1": len(g1), "stop_rate_gate0": rate0, "stop_rate_gate1": rate1,
            "tau": tau, "achieved_stop_rate": achieved}


def policies(cal, repeats):
    te0, te1 = cal["tau"]["entropy"]
    tm0, tm1 = cal["tau"]["margin"]
    out = {
        "forced_e0": lambda: halting.ForcedPolicy(0),
        "forced_e1": lambda: halting.ForcedPolicy(1),
        "forced_e3": lambda: halting.ForcedPolicy(3),
        "halting": lambda: halting.ThresholdPolicy("top1", TAU0, "top1", TAU1),
        "gate0_only": lambda: halting.Gate0OnlyPolicy(TAU0),
        "entropy_matched": lambda: halting.ThresholdPolicy("entropy", te0, "entropy", te1),
        "margin_matched": lambda: halting.ThresholdPolicy("margin", tm0, "margin", tm1),
    }
    for r in range(repeats):
        out[f"random_matched_{r}"] = (
            lambda r=r: halting.RandomPolicy(cal["stop_rate_gate0"], cal["stop_rate_gate1"], seed=r))
    return out


def compare(em_a, nc_a, em_b, nc_b, groups, resamples):
    """Policy a against reference b."""
    diff = em_a - em_b
    ci = bootstrap.group_cluster_bootstrap(diff, groups, n_resamples=resamples)
    ratio = bootstrap.call_ratio_ci(nc_a, nc_b, groups, n_resamples=resamples)
    pp = 100.0
    return {
        "d_em_pp": round(pp * float(diff.mean()), 3),
        "ci95_pp": [round(pp * ci["lo"], 3), round(pp * ci["hi"], 3)],
        "verdict_margin_m0.5pp": _verdict(ci["lo"], ci["hi"], -0.005),
        "verdict_margin_0": _verdict(ci["lo"], ci["hi"], 0.0),
        "mcnemar": bootstrap.exact_mcnemar(em_a, em_b),
        "call_ratio": round(float(ratio["point"]), 4),
        "call_ratio_ci95": [round(float(ratio["lo"]), 4), round(float(ratio["hi"]), 4)],
    }


def _verdict(lo, hi, margin):
    """Same rule as the paper: lower bound at or above the margin is
    non-inferior; otherwise an upper bound below zero is significantly
    worse; anything else is inconclusive."""
    if lo >= margin:
        return "non-inferior"
    if hi < 0:
        return "worse"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=["test", "gen"])
    ap.add_argument("--n", type=int, default=0, help="examples per split (0 = all); smoke tests only")
    ap.add_argument("--calib_n", type=int, default=1000)
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--random_repeats", type=int, default=3)
    ap.add_argument("--out", default=str(OUT / "e8_test_gen_baselines.json"))
    ap.add_argument("--approval-note", default="",
                    help="who approved opening the test and generalization splits, and when")
    args = ap.parse_args()

    torch.set_num_threads(2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data" / "cogs"
    files = {"train": data / "train.tsv", "dev": data / "dev.tsv",
             "test": data / "test.tsv", "gen": data / "gen.tsv"}
    train_pairs = load_cogs(files["train"])
    train = [(i, s, t, c) for i, (s, t, c) in enumerate(train_pairs)]
    grouper = VerbSkeletonGrouper(train_pairs)

    # The unseal record keeps the earliest evaluation time it has seen and
    # appends every later run, so repeated runs cannot move the first one.
    # A rerun that writes to an existing summary keeps the splits it does
    # not recompute, and keeps the approval note unless a new one is given.
    previous, previous_splits, previous_ckpts = {}, {}, {}
    if out_path.exists():
        try:
            old = json.load(open(out_path, encoding="utf-8"))
            if isinstance(old, dict):
                previous = old.get("unseal", {})
                previous_splits = old.get("splits", {})
                previous_ckpts = old.get("checkpoint_sha256_16", {})
        except (ValueError, OSError):
            pass          # unreadable or still being written: start a fresh record
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    unseal = {"first_evaluation_utc": previous.get("first_evaluation_utc", now),
              "approval_note": args.approval_note or previous.get("approval_note", ""),
              "note": "test and gen were not used to choose any threshold or probability. "
                      "first_evaluation_utc is the first run that wrote this summary file; "
                      "sub-samples of both splits had been decoded earlier by smoke tests "
                      "(earliest_contact_utc); smoke runs must pass their own --out",
              "earliest_contact_utc": previous.get("earliest_contact_utc", now),
              "runs_utc": previous.get("runs_utc", []) + [now]}
    report = {"script": "e8_test_gen_baselines", "frozen_rule": {"sig": "top1", "tau0": TAU0, "tau1": TAU1},
              "margin_pp": -0.5, "max_len": MAX_LEN, "batch": BATCH,
              "arguments": {"n": args.n, "calib_n": args.calib_n, "resamples": args.resamples,
                            "random_repeats": args.random_repeats, "seeds": args.seeds,
                            "splits": args.splits},
              "primary_comparisons": ["halting vs forced_e3 at margin -0.5 pp", "halting vs forced_e1"],
              "per_sample_format": "pol[name] = [exact_match (0/1), executed calls]",
              "data_sha256_16": {k: sha256_16(p) for k, p in files.items()},
              "checkpoint_sha256_16": dict(previous_ckpts),
              "unseal": unseal, "splits": dict(previous_splits)}
    for split in args.splits:
        report["splits"].pop(split, None)      # recomputed below
    print("unseal: first evaluation of test/gen at", unseal["first_evaluation_utc"], flush=True)

    for split in args.splits:
        rows = [(i, s, t, c) for i, (s, t, c) in enumerate(load_cogs(files[split]))]
        if args.n:
            rows = random.Random(0).sample(rows, args.n)
        groups = [grouper(r[1]) for r in rows]
        report["splits"][split] = {"n": len(rows), "n_groups": len(set(groups)), "seeds": {}}
        for seed in args.seeds:
            t_seed = time.time()
            model, src_stoi, tgt_itos = load_model(seed)
            report.setdefault("checkpoint_sha256_16", {})[f"R2_s{seed}"] = sha256_16(                ROOT / "checkpoints" / f"R2_s{seed}.pt")
            cal_rows = random.Random(1000 + seed).sample(train, args.calib_n)
            cal = calibrate(model, cal_rows, src_stoi, tgt_itos)
            res = {"calibration": cal, "policies": {}, "seconds": None}

            per_sample = [{"line": r[0], "group": g, "cat": r[3], "pol": {}}
                          for r, g in zip(rows, groups)]
            for name, make in policies(cal, args.random_repeats).items():
                t0 = time.time()
                em, nc, passed = run(model, rows, src_stoi, tgt_itos, make())
                for rec, e, n in zip(per_sample, em, nc):
                    rec["pol"][name] = [int(e), int(n)]
                res["policies"][name] = {
                    "exact_match_pct": round(100 * float(em.mean()), 3),
                    "calls_per_example": round(float(nc.mean()), 3),
                    "audit_passed": bool(passed), "seconds": round(time.time() - t0, 1)}
                print(f"[{split} s{seed}] {name:18s} EM {res['policies'][name]['exact_match_pct']:7.3f}  "
                      f"calls/ex {res['policies'][name]['calls_per_example']:8.3f}  "
                      f"audit {'ok' if passed else 'FAILED'}  ({res['policies'][name]['seconds']}s)", flush=True)

            ref = {n: (np.array([r["pol"][n][0] for r in per_sample], dtype=float),
                       np.array([r["pol"][n][1] for r in per_sample], dtype=float))
                   for n in ("forced_e3", "forced_e1")}
            for name in res["policies"]:
                em = np.array([r["pol"][name][0] for r in per_sample], dtype=float)
                nc = np.array([r["pol"][name][1] for r in per_sample], dtype=float)
                res["policies"][name]["vs_forced_e3"] = compare(em, nc, *ref["forced_e3"], groups, args.resamples)
                res["policies"][name]["vs_forced_e1"] = compare(em, nc, *ref["forced_e1"], groups, args.resamples)

            # every category of the split, none selected
            by_cat = {}
            for cat in sorted(set(r[3] for r in rows)):
                members = [r for r in per_sample if r["cat"] == cat]
                by_cat[cat] = {"n": len(members)}
                for name in res["policies"]:
                    by_cat[cat][name] = round(
                        100 * float(np.mean([r["pol"][name][0] for r in members])), 2)
            res["by_category"] = by_cat
            res["seconds"] = round(time.time() - t_seed, 1)
            report["splits"][split]["seeds"][str(seed)] = res
            # per-sample files live next to the summary, so a smoke run with its
            # own --out cannot overwrite the files of a full run
            per_sample_path = out_path.with_name(f"{out_path.stem}_per_sample_{split}_s{seed}.jsonl")
            with open(per_sample_path, "w", encoding="utf-8") as f:
                for r in per_sample:
                    f.write(json.dumps(r) + "\n")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)
            print(f"[{split} s{seed}] done in {res['seconds']}s", flush=True)

    print("written", args.out)


if __name__ == "__main__":
    main()
