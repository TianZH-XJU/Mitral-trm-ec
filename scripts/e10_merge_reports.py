"""Merge per-architecture e10 report files into the aggregate report.

Parallel G2/G4 runs must NEVER write one shared output file: the last
writer would clobber the others (this happened during the G2 smoke).
Each worker therefore writes e10_*_{arch}.json and this script merges
them afterwards, validating that

  * every input is a finite-JSON e10 report (no NaN/inf anywhere),
  * top-level metadata (frozen rule, margins, data hashes) agree,
  * no (arch, split, seed) key is provided twice.

Usage:
  python scripts/e10_merge_reports.py --out runs/gate_exp/supp/e10_crossarch_official.json \
      runs/gate_exp/supp/e10_official_gru.json ...
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

META_KEYS = ("script", "frozen_rule", "margin_pp", "max_len", "batch",
             "per_sample_format", "data_sha256_16", "unseal")


def check_finite(obj, path="root"):
    """Raise ValueError on any non-finite float anywhere in obj."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite float at {path}: {obj}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    merged = None
    seen = {}
    archs_all = {}
    merged_from = []
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        check_finite(data, path)
        if data.get("script") != "e10_crossarch_official":
            raise ValueError(f"{path}: not an e10 report "
                             f"(script={data.get('script')!r})")
        if merged is None:
            merged = {k: v for k, v in data.items() if k != "archs"}
        else:
            for k in META_KEYS:
                if k == "unseal":
                    # runs_utc stamps each worker run and the note accrues
                    # informational sentences between script versions; only
                    # the semantic anchor (first contact) must agree.
                    if (data.get(k, {}).get("first_evaluation_utc") !=
                            merged.get(k, {}).get("first_evaluation_utc")):
                        raise ValueError(f"{path}: unseal.first_evaluation_utc "
                                         f"differs from the first input")
                elif data.get(k) != merged.get(k):
                    raise ValueError(f"{path}: metadata {k!r} differs from "
                                     f"the first input")
        archs = data.get("archs", {})
        prov = data.get("checkpoint_provenance", {})
        for arch, adata in archs.items():
            for split, sdata in adata.get("splits", {}).items():
                for seed in sdata.get("seeds", {}):
                    key = (arch, split, str(seed))
                    if key in seen:
                        raise ValueError(f"{path}: duplicate entry {key} "
                                         f"(already in {seen[key]})")
                    seen[key] = path
            # deep merge: an architecture may be spread across input files
            # with disjoint splits; never replace a whole arch entry.
            dst = archs_all.setdefault(arch, {"splits": {}})
            for split, sdata in adata.get("splits", {}).items():
                if split in dst["splits"]:
                    raise ValueError(f"{path}: duplicate split {arch}/{split}")
                dst["splits"][split] = sdata
        # top-level provenance (per arch) from every input
        top_prov = merged.setdefault("checkpoint_provenance", {})
        for arch, pdata in prov.items():
            top_prov.setdefault(arch, {}).update(pdata)
        merged_from.append(Path(path).name)

    if not archs_all:
        raise ValueError("no architecture data found in the inputs")
    merged["archs"] = archs_all
    merged["merged_from"] = merged_from
    if isinstance(merged.get("arguments"), dict):
        merged["arguments"]["arch"] = sorted(archs_all)
    check_finite(merged, "merged")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=1, allow_nan=False)
    keys = sorted(seen)
    print(f"merged {len(args.inputs)} files -> {out} "
          f"({len(keys)} arch/split/seed entries: "
          f"{', '.join('/'.join(k) for k in keys)})")


if __name__ == "__main__":
    main()
