"""Statistical supplements for the non-inferiority claims.

Reviewer request 5: "double-check the zero-width confidence intervals in
Table 3 and justify the non-inferiority margin".

The script reads stored per-example results only; nothing is decoded and no
model is loaded. For every paired comparison of a policy against a reference
it reports:

  * the discordant pairs: ``loss_pairs`` (reference right, policy wrong) and
    ``gain_pairs`` (policy right, reference wrong). A bootstrap interval of
    [0.00, 0.00] means there is no discordant pair at all;
  * the exact McNemar p-value of the discordant pairs (examples treated as
    independent units, not clustered by template);
  * when there is no discordant pair, the 95 % upper bound on the rate of
    discordant examples, 1 - 0.05 ** (1 / n);
  * the paired exact-match difference with a group-cluster bootstrap
    interval (20,000 resamples);
  * the non-inferiority verdict for a grid of margins.

Sources
  Table 3 (256-example training subset, four architectures x three seeds)
      runs/gate_exp/stage2/{gru,rnn,lstm,t1}_eval_s{seed}.json
      groups: runs/gate_exp/stage2/crossarch_eval_manifest.json
  Table 7 (outer-fold confirmation of the step-size policy)
      runs/gate_exp/stage2/alpha_confirm.json (interval endpoints only)
  Table 8 (transfer of the frozen GRU policy to nine target seeds)
      alpha_transfer.per_sample of the rnn / lstm / t1 evaluation files
  Table 9 (development set)   runs/gate_exp/supp/e4_dev_per_sample_s{seed}.jsonl
  Test and generalization splits
      runs/gate_exp/supp/e8_test_gen_baselines_per_sample_{split}_s{seed}.jsonl

Usage:
    python scripts/e9_stats_sensitivity.py
Output:
    runs/gate_exp/supp/e9_stats_sensitivity.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tracer import bootstrap  # noqa: E402

STAGE2 = ROOT / "runs" / "gate_exp" / "stage2"
SUPP = ROOT / "runs" / "gate_exp" / "supp"
ARCH = {"gru": "GRU", "rnn": "Vanilla RNN", "lstm": "LSTM", "t1": "Transformer"}
N_RESAMPLES = 20_000
MARGINS_PP = [-1.0, -0.5, -0.25, -0.1, 0.0]
PRIMARY_MARGIN_PP = -0.5


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _verdict(lo, hi, margin):
    """The paper's rule: lower bound at or above the margin is non-inferior;
    otherwise an upper bound below zero is significantly worse."""
    if lo >= margin:
        return "non-inferior"
    if hi < 0:
        return "worse"
    return "inconclusive"


def compare(policy, reference, groups=None, seed=0, policy_calls=None,
            reference_calls=None):
    """Everything reported for one paired comparison (arrays of 0/1)."""
    a = np.asarray(policy, dtype=float)
    b = np.asarray(reference, dtype=float)
    if a.shape != b.shape:
        raise ValueError("policy and reference must have the same length")
    pp = 100.0
    mc = bootstrap.exact_mcnemar(a, b)
    ci = bootstrap.group_cluster_bootstrap(a - b, groups, n_resamples=N_RESAMPLES,
                                           seed=seed)
    row = {
        "n": int(len(a)),
        "n_groups": int(len(set(groups))) if groups is not None else int(len(a)),
        "policy_em_pct": round(pp * float(a.mean()), 3),
        "reference_em_pct": round(pp * float(b.mean()), 3),
        "loss_pairs": mc["c"],
        "gain_pairs": mc["b"],
        "n_discordant": mc["n_discordant"],
        "mcnemar_p": mc["p_value"],
        "d_em_pp": round(pp * float((a - b).mean()), 4),
        "ci95_pp": [round(pp * ci["lo"], 4), round(pp * ci["hi"], 4)],
    }
    if mc["n_discordant"] == 0:
        row["discordance_rate_upper95_pct"] = round(pp * (1 - 0.05 ** (1.0 / len(a))), 3)
    row["verdicts"] = {f"{m:g}": _verdict(ci["lo"], ci["hi"], m / pp) for m in MARGINS_PP}
    row["verdict"] = row["verdicts"][f"{PRIMARY_MARGIN_PP:g}"]
    if policy_calls is not None:
        r = bootstrap.call_ratio_ci(policy_calls, reference_calls, groups,
                                    n_resamples=N_RESAMPLES, seed=seed)
        row["call_ratio"] = {"ratio": round(float(r["point"]), 4),
                             "ci95": [round(float(r["lo"]), 4), round(float(r["hi"]), 4)]}
    return row


def table3():
    """Halting against forced e3 and forced e1 on the 256-example subset."""
    groups = json.load(open(STAGE2 / "crossarch_eval_manifest.json", encoding="utf-8"))["group_keys"]
    rows = {}
    for arch, label in ARCH.items():
        for seed in (0, 1, 2):
            d = json.load(open(STAGE2 / f"{arch}_eval_s{seed}.json", encoding="utf-8"))
            halt = d["halting"]["per_sample"]
            n = d["n_eval_samples"]
            if not (len(halt) == n == len(groups)):
                raise ValueError(f"{arch} s{seed}: {len(halt)} vs {n} vs {len(groups)}")
            rows[f"{label} s{seed}"] = {
                # bootstrap seed 0 for every row, as in the original evaluation:
                # a different seed can move an endpoint by one example
                "halting_vs_forced_e3": compare(halt, d["forced_per_sample"]["3"], groups, 0),
                "halting_vs_forced_e1": compare(halt, d["forced_per_sample"]["1"], groups, 0),
            }
    return rows


def from_stored_bounds(d_em_pp, lo_pp, hi_pp, n, source):
    """A comparison whose per-example results were not kept: the verdicts
    follow from the stored interval endpoints alone, so no discordant pairs
    or exact test can be added."""
    row = {"n": n, "d_em_pp": round(d_em_pp, 4), "ci95_pp": [round(lo_pp, 4), round(hi_pp, 4)],
           "source": source, "per_example_available": False}
    row["verdicts"] = {f"{m:g}": _verdict(lo_pp / 100.0, hi_pp / 100.0, m / 100.0)
                       for m in MARGINS_PP}
    row["verdict"] = row["verdicts"][f"{PRIMARY_MARGIN_PP:g}"]
    return row


def table7():
    """Outer-fold confirmation of the step-size policy (the paper's Table 7).
    Only the interval endpoints were stored, in alpha_confirm.json."""
    stored = json.load(open(STAGE2 / "alpha_confirm.json", encoding="utf-8"))
    rows = {}
    for seed in ("0", "1", "2"):
        v = stored[seed]
        rows[f"GRU s{seed}"] = {"policy_vs_alpha1": from_stored_bounds(
            100 * v["em_diff"], 100 * v["em_diff_ci95"][0], 100 * v["em_diff_ci95"][1],
            v["n_outer"], "runs/gate_exp/stage2/alpha_confirm.json")}
    return rows


def table8():
    rows = {}
    for arch, label in ARCH.items():
        if arch == "gru":
            continue
        for seed in (0, 1, 2):
            d = json.load(open(STAGE2 / f"{arch}_eval_s{seed}.json", encoding="utf-8"))
            pol = d["alpha_transfer"]["per_sample"]
            base = d["forced_per_sample"]["3"]
            if len(pol) != len(base):
                raise ValueError(f"{arch} s{seed}: {len(pol)} vs {len(base)}")
            rows[f"{label} s{seed}"] = {"policy_vs_alpha1": compare(pol, base, None, seed)}
    return rows


def table9():
    rows = {}
    for seed in (0, 1, 2):
        recs = jsonl(SUPP / f"e4_dev_per_sample_s{seed}.jsonl")
        groups = [r["group"] for r in recs]
        rows[f"GRU s{seed}"] = {"halting_vs_base": compare(
            [r["em"] for r in recs], [r["base_em"] for r in recs], groups, seed,
            policy_calls=[r["ncell"] for r in recs],
            reference_calls=[r["base_ncell"] for r in recs])}
    return rows


def split_rows(split):
    rows = {}
    for seed in (0, 1, 2):
        recs = jsonl(SUPP / f"e8_test_gen_baselines_per_sample_{split}_s{seed}.jsonl")
        groups = [r["group"] for r in recs]
        em = lambda name: [r["pol"][name][0] for r in recs]
        calls = lambda name: [r["pol"][name][1] for r in recs]
        row = {}
        for ref in ("forced_e3", "forced_e1"):
            row[f"halting_vs_{ref}"] = compare(
                em("halting"), em(ref), groups, seed,
                policy_calls=calls("halting"), reference_calls=calls(ref))
        rows[f"GRU s{seed}"] = row
    return rows


def summarize(tables):
    """Number of comparisons that pass, are worse or inconclusive at each margin."""
    grid = {f"{m:g}": {} for m in MARGINS_PP}
    for name, rows in tables.items():
        cell = {m: {"non-inferior": 0, "worse": 0, "inconclusive": 0} for m in grid}
        for row in rows.values():
            for comp in row.values():
                for m in grid:
                    cell[m][comp["verdicts"][m]] += 1
        for m in grid:
            grid[m][name] = cell[m]
    return grid


def main():
    tables = {
        "table3_256_subset": table3(),
        "table7_step_size_outer_fold": table7(),
        "table8_step_size_transfer": table8(),
        "table9_dev_set": table9(),
        "test_split": split_rows("test"),
        "gen_split": split_rows("gen"),
    }
    # the comparison against forced e1 on the 256-example subset is not part
    # of the paper's Table 3 and is reported separately
    grid_tables = dict(tables)
    grid_tables["table3_256_subset"] = {
        k: {"halting_vs_forced_e3": v["halting_vs_forced_e3"]}
        for k, v in tables["table3_256_subset"].items()}
    report = {
        "script": "e9_stats_sensitivity", "n_resamples": N_RESAMPLES,
        "margins_pp": MARGINS_PP, "primary_margin_pp": PRIMARY_MARGIN_PP,
        "note": ("Bootstrap intervals cluster examples by template key; McNemar p-values "
                 "treat examples as independent units. loss_pairs = reference right and "
                 "policy wrong; gain_pairs = the reverse."),
        "example_size_pp": {"subset_256": round(100 / 256, 4),
                            "dev_and_test_3000": round(100 / 3000, 4),
                            "gen_21000": round(100 / 21000, 4)},
        "tables": tables,
        "sensitivity_grid": summarize(grid_tables),
    }
    out = SUPP / "e9_stats_sensitivity.json"
    json.dump(report, open(out, "w", encoding="utf-8"), indent=1)
    print("written", out)


if __name__ == "__main__":
    main()
