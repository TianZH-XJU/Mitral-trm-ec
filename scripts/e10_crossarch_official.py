"""Cross-architecture evaluation of causal halting on the official COGS splits.

Extends e8_test_gen_baselines.py (GRU-only) to Vanilla RNN, LSTM and
Transformer with the frozen rule transferred unchanged (top-1 > 0.85 at
gate 0, top-1 > 0.90 at gate 1). Nothing is tuned on the evaluated splits:
the matched thresholds of the alternative signals and the stop
probabilities of the random control are matched, on a sample of the
*training* split, to the stop rates of the frozen rule.

Policies per architecture (see policies_for):
  forced_e0/e1/e2/e3   every token gets 0/1/2/3 refinements (e2 uses the
                       optional third gate; the other depths are unchanged)
  halting              the frozen two-gate rule, transferred as is
  gate0_only, entropy_matched, margin_matched, random_matched
                       simple baselines (rnn/lstm on test only; GRU already
                       has them in e8_test_gen_baselines)
  kl_exit_fixed_5e-4   successive-iteration KL exit with delta = 5e-4, the
                       threshold of Geiping et al. (2025): a token stops
                       after depth k when KL(p_k || p_{k-1}) <= delta. There
                       is no gate-0 exit (no successive pair exists at depth
                       0), so every token pays at least one refinement
                       before the rule can decide -- the asymmetry this
                       baseline exposes against the paper's gate 0.
  kl_exit_matched      the same rule with delta matched, on the training
                       calibration sample, to the frozen rule's gate-1 stop
                       rate.

Checkpoint provenance: several architectures have more than one candidate
checkpoint on disk (stage2/ vs crossarch_latent/). --fingerprint decodes
the fixed 256-example manifest at forced e3 and matches each candidate
against the stored Table-3 reference EM (e9_stats_sensitivity.json); the
full run refuses an architecture whose fingerprint is not resolved.

Usage:
    python scripts/e10_crossarch_official.py --fingerprint          # lock checkpoints
    python scripts/e10_crossarch_official.py --arch rnn lstm --splits test
    python scripts/e10_crossarch_official.py --arch tfm --splits gen
    # smoke: always pass --out, so the full-run files are not overwritten
    python scripts/e10_crossarch_official.py --arch rnn --n 200 --resamples 200 \
        --out <a file outside runs/>

Outputs: runs/gate_exp/supp/e10_crossarch_official.json, the fingerprint
         file runs/gate_exp/supp/e10_fingerprint.json, and per-sample files
         e10_crossarch_per_sample_{arch}_{split}_s{seed}.jsonl next to it.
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data_cogs import load_cogs  # noqa: E402
from data_scan import BOS, EOS, PAD, pad_batch, to_ids  # noqa: E402
from model_recursive import RecursiveSeq2Seq  # noqa: E402
from model_seq2seq import ids_to_tokens  # noqa: E402
from stage2_rnn_lstm import RecursiveLSTM, RecursiveRNN  # noqa: E402
from e6_transformer_pilot import RecursiveTransformer, pos_enc  # noqa: E402
from tracer import bootstrap, halting  # noqa: E402
from tracer.data import VerbSkeletonGrouper  # noqa: E402

TAU0, TAU1 = 0.85, 0.90
KL_FIXED = 5e-4
EMB, HID, D_MODEL, FF, MAX_EXTRA = 64, 128, 128, 256, 3
OUT = ROOT / "runs" / "gate_exp" / "supp"
MAX_LEN, BATCH = 200, 64
SPLIT_FILES = {"train": "train.tsv", "dev": "dev.tsv", "test": "test.tsv",
               "gen": "gen.tsv"}
ARCHS = ("gru", "rnn", "lstm", "tfm")


def sha256_16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_vocab():
    v = json.load(open(ROOT / "runs" / "gate_exp" / "vocab.json",
                       encoding="utf-8"))
    return {t: i for i, t in enumerate(v["src_itos"])}, v["tgt_itos"]


def candidate_ckpts(arch, seed):
    """All plausible checkpoints for an architecture seed, most likely first."""
    if arch == "gru":
        return [ROOT / "checkpoints" / f"R2_s{seed}.pt"]
    s2 = ROOT / "runs" / "gate_exp" / "stage2"
    ca = s2 / "crossarch_latent"
    if arch == "tfm":
        # stage2/T1_s*.pt and supp/T1_s*.pt are byte-identical
        return [s2 / f"T1_s{seed}.pt", ca / f"t1_s{seed}.pt"]
    return [s2 / f"{arch}_s{seed}.pt", ca / f"{arch}_s{seed}.pt"]


def load_model(arch, seed, ckpt):
    src_stoi, tgt_itos = load_vocab()
    n_src, n_tgt = len(src_stoi), len(tgt_itos)
    if arch == "gru":
        model = RecursiveSeq2Seq(n_src, n_tgt, EMB, HID, max_extra=MAX_EXTRA)
    elif arch == "rnn":
        model = RecursiveRNN(n_src, n_tgt)
    elif arch == "lstm":
        model = RecursiveLSTM(n_src, n_tgt)
    elif arch == "tfm":
        model = RecursiveTransformer(n_src, n_tgt, max_extra=MAX_EXTRA)
    else:
        raise ValueError(arch)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval(), src_stoi, tgt_itos


# --------------------------------------------------------------------------- #
# TensorOps adapters for the RNN / LSTM models of scripts/stage2_rnn_lstm.py.
# The LSTM carries its dual (h, c) state as one concatenated tensor so the
# audited decoder (which clones, indexes and scatters the state) is reused
# unchanged; logits read only the h half.
# --------------------------------------------------------------------------- #
class RNNOps:
    base_module = None
    refine_module = None

    def __init__(self, model):
        self.m = model
        self.base_module = model.base
        self.refine_module = model.refine

    def encode(self, src, lengths):
        enc_out, h = self.m.encode(src, lengths)
        mask = torch.arange(src.size(1))[None, :] < lengths[:, None]
        return enc_out, h, mask

    def base_step(self, prev, h_prev, enc_out, mask):
        ctx = self.m.attn(h_prev, enc_out, mask)
        h = self.m.base(torch.cat([self.m.emb(prev), ctx], dim=-1), h_prev)
        return h, ctx

    def refine(self, prev, ctx, z):
        p = torch.softmax(self.m.out(z), dim=-1)
        e_soft = p @ self.m.emb.weight
        return self.m.refine(torch.cat([self.m.emb(prev), ctx, e_soft], dim=-1), z)

    def logits(self, z):
        return self.m.out(z)


class LSTMOps:
    """Adapter for RecursiveLSTM; the dual (h, c) state travels as one
    concatenated tensor (hidden width read from the model, not hardcoded)."""
    base_module = None
    refine_module = None

    def __init__(self, model):
        self.m = model
        self.base_module = model.base
        self.refine_module = model.refine
        self.hid = model.out.in_features

    def encode(self, src, lengths):
        enc_out, (h, c) = self.m.encode(src, lengths)
        mask = torch.arange(src.size(1))[None, :] < lengths[:, None]
        return enc_out, torch.cat([h, c], dim=-1), mask

    def base_step(self, prev, hc_prev, enc_out, mask):
        h_prev, c_prev = hc_prev.split([self.hid, self.hid], dim=-1)
        ctx = self.m.attn(h_prev, enc_out, mask)
        h, c = self.m.base(torch.cat([self.m.emb(prev), ctx], dim=-1),
                           (h_prev, c_prev))
        return torch.cat([h, c], dim=-1), ctx

    def refine(self, prev, ctx, z):
        h, c = z.split([self.hid, self.hid], dim=-1)
        p = torch.softmax(self.m.out(h), dim=-1)
        e_soft = p @ self.m.emb.weight
        h2, c2 = self.m.refine(
            torch.cat([self.m.emb(prev), ctx, e_soft], dim=-1), (h, c))
        return torch.cat([h2, c2], dim=-1)

    def logits(self, z):
        return self.m.out(z.narrow(-1, 0, self.hid))


def ops_for(arch, model):
    return {"gru": halting.GRUOps, "rnn": RNNOps,
            "lstm": LSTMOps}[arch](model)


# --------------------------------------------------------------------------- #
# Transformer: per-sample decoder (own protocol, never mixed with the batched
# executor). Adapted from scripts/e6_transformer_pilot.py:decode_incremental,
# extended with forced depth 2, the KL-exit rule and signal tracing.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def tfm_decode(model, src, src_stoi, force=None, tau0=None, tau1=None,
               kl_delta=None, max_len=MAX_LEN, trace=None):
    """Greedy decode of one source; split-mode call accounting.

    force in {0,1,2,3} fixes the depth; otherwise tau0/tau1 give the frozen
    two-gate rule, or kl_delta the successive-iteration KL exit (which also
    exits after depth 2 on KL(p2||p1) <= kl_delta). Returns
    (token ids including the final EOS, n_cell, depth_hist).
    """
    srcb, slenb = pad_batch([to_ids(src, src_stoi)])
    mem, src_mask = model.encode(srcb, slenb)
    prev = BOS
    xs, tokens = [], []
    n_cell = 0
    depth_hist = {}

    def _pred(z, d):
        pred = int(model.out(z).argmax())
        depth_hist[d] = depth_hist.get(d, 0) + 1
        return pred

    for t in range(max_len):
        x_t = model.tgt_emb(torch.tensor([[prev]])) + pos_enc(t, D_MODEL)[None]
        xs.append(x_t)
        x_all = torch.cat(xs, dim=1)
        z = model.base.fwd(x_t, x_all, mem, None, src_mask)
        n_cell += 1
        logits = model.out(z)
        p0 = torch.softmax(logits, dim=-1)
        top0 = float(p0.max())
        go0 = (force >= 1) if force is not None else (
            kl_delta is not None) or not (top0 > tau0)
        if trace is not None:
            trace.setdefault("gate0", []).append(
                {"top1": top0, "margin": 0.0, "entropy": 0.0})
            trace.setdefault("stop0", []).append(not go0)
        if not go0:
            pred = _pred(z, 0)
        else:
            e_soft = p0 @ model.tgt_emb.weight
            z1 = model.refine.fwd(z + e_soft, x_all, mem, None, src_mask)
            n_cell += 1
            p1 = torch.softmax(model.out(z1), dim=-1)
            top1 = float(p1.max())
            kl1 = float((p1 * (p1.clamp_min(1e-9).log()
                                - p0.clamp_min(1e-9).log())).sum())
            if trace is not None:
                trace.setdefault("gate1", []).append(
                    {"top1": top1, "kl": kl1})
            stop1 = (force == 1) if force is not None else (
                (top1 > tau1) if kl_delta is None else kl1 <= kl_delta)
            if stop1:
                pred = _pred(z1, 1)
            else:
                e_soft = p1 @ model.tgt_emb.weight
                z2 = model.refine.fwd(z1 + e_soft, x_all, mem, None, src_mask)
                n_cell += 1
                p2 = torch.softmax(model.out(z2), dim=-1)
                stop2 = (force == 2) if force is not None else (
                    False if kl_delta is None
                    else float((p2 * (p2.clamp_min(1e-9).log()
                                      - p1.clamp_min(1e-9).log())).sum())
                    <= kl_delta)
                if stop2:
                    pred = _pred(z2, 2)
                else:
                    e_soft = p2 @ model.tgt_emb.weight
                    z3 = model.refine.fwd(z2 + e_soft, x_all, mem, None,
                                           src_mask)
                    n_cell += 1
                    pred = _pred(z3, 3)
        tokens.append(pred)
        if pred == EOS:
            break
        prev = pred
    return tokens, n_cell, depth_hist


def batches_of(rows, src_stoi):
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        yield [to_ids(r[1], src_stoi) for r in chunk], [r[2] for r in chunk]


def run(arch, model, rows, src_stoi, tgt_itos, policy, trace=None):
    """Decode all rows under one policy; returns (em, n_cell, audit_passed)."""
    em, n_cell, passed = [], [], True
    if arch == "tfm":
        force = getattr(policy, "extra", None)
        tau0 = tau1 = kl = None
        if isinstance(policy, halting.ThresholdPolicy):
            tau0, tau1 = policy.tau0, policy.tau1
        elif isinstance(policy, halting.KLExitPolicy):
            kl = policy.delta
        # Executed-call audit for the per-sample path. Forward pre-hooks are
        # unusable here: RecursiveTransformer.base/.refine are DecBlocks whose
        # fwd is a plain method, so module.__call__ (and thus hooks) is never
        # invoked. Instead the executed calls are counted by wrapping the
        # exact entry points tfm_decode uses, then restoring them; the counts
        # must satisfy the batched CallAudit contract: base == n_generated,
        # refine == n_cell - n_generated.
        hooks = {"base": 0, "refine": 0}
        orig_base, orig_ref = model.base.fwd, model.refine.fwd

        def _counted(key, orig):
            def _wrapped(*a, **kw):
                hooks[key] += 1
                return orig(*a, **kw)
            return _wrapped
        model.base.fwd = _counted("base", orig_base)
        model.refine.fwd = _counted("refine", orig_ref)
        try:
            n_gen_sum = n_cell_sum = 0
            for r in rows:
                toks, nc, _ = tfm_decode(model, r[1], src_stoi, force=force,
                                          tau0=tau0, tau1=tau1, kl_delta=kl,
                                          trace=trace)
                em.append(float(ids_to_tokens(toks, tgt_itos) == r[2]))
                n_cell.append(nc)
                n_gen_sum += len(toks)
                n_cell_sum += nc
                k = force
                if k is not None and nc != (k + 1) * len(toks):
                    raise RuntimeError(f"{policy.name()}: {nc} calls for "
                                       f"{len(toks)} tokens (decoder mismatch)")
        finally:
            model.base.fwd = orig_base
            model.refine.fwd = orig_ref
        passed = (hooks["base"] == n_gen_sum and
                  hooks["refine"] == n_cell_sum - n_gen_sum)
        return np.array(em), np.array(n_cell), passed

    decoder = halting.CausalHaltingDecoder(ops_for(arch, model), policy,
                                           max_extra=MAX_EXTRA, max_len=MAX_LEN)
    for srcs, golds in batches_of(rows, src_stoi):
        r = decoder.decode(srcs, bos=BOS, eos=EOS, pad=PAD, trace=trace)
        passed = passed and r.audit_passed
        for res, gold in zip(r.results, golds):
            em.append(float(ids_to_tokens(res.tokens, tgt_itos) == gold))
            n_cell.append(res.n_cell)
            k = getattr(policy, "extra", None)
            if k is not None and res.n_cell != (k + 1) * res.n_generated:
                raise RuntimeError(f"{policy.name()}: {res.n_cell} calls for "
                                   f"{res.n_generated} tokens (checkpoint or decoder mismatch)")
    return np.array(em), np.array(n_cell), passed


def calibrate(arch, model, train_rows, src_stoi, tgt_itos):
    """Stop rates of the frozen rule and matched settings, on training rows
    only, following e8_test_gen_baselines.calibrate (plus a matched KL)."""
    trace = {"gate0": [], "gate1": [], "stop0": []}
    run(arch, model, train_rows, src_stoi, tgt_itos,
        halting.ThresholdPolicy("top1", TAU0, "top1", TAU1), trace=trace)
    g0, g1 = trace["gate0"], trace["gate1"]
    rate0 = float(np.mean(trace["stop0"]))
    rate1 = float(np.mean([x["top1"] > TAU1 for x in g1]))
    tau = {"kl": [halting.matched_threshold([x["kl"] for x in g1], rate1, "low")]}
    achieved = {"kl": [float(np.mean([x["kl"] <= tau["kl"][0] for x in g1]))]}
    if arch in ("rnn", "lstm"):
        tau["entropy"] = [
            halting.matched_threshold([x["entropy"] for x in g0], rate0, "low"),
            halting.matched_threshold([x["entropy"] for x in g1], rate1, "low")]
        tau["margin"] = [
            halting.matched_threshold([x["margin"] for x in g0], rate0, "high"),
            halting.matched_threshold([x["margin"] for x in g1], rate1, "high")]
        achieved["entropy"] = [
            float(np.mean([x["entropy"] <= tau["entropy"][0] for x in g0])),
            float(np.mean([x["entropy"] <= tau["entropy"][1] for x in g1]))]
        achieved["margin"] = [
            float(np.mean([x["margin"] > tau["margin"][0] for x in g0])),
            float(np.mean([x["margin"] > tau["margin"][1] for x in g1]))]
    return {"n_calibration_examples": len(train_rows),
            "n_tokens_gate0": len(g0), "n_tokens_gate1": len(g1),
            "stop_rate_gate0": rate0, "stop_rate_gate1": rate1,
            "tau": tau, "achieved_stop_rate": achieved}


def policies_for(arch, split, cal, repeats):
    """Policy matrix of the G plan. GRU's simple baselines already exist in
    e8_test_gen_baselines and are not recomputed here."""
    out = {
        "forced_e0": lambda: halting.ForcedPolicy(0),
        "forced_e1": lambda: halting.ForcedPolicy(1),
        "forced_e2": lambda: halting.ForcedPolicy(2),
        "forced_e3": lambda: halting.ForcedPolicy(3),
        "halting": lambda: halting.ThresholdPolicy("top1", TAU0, "top1", TAU1),
    }
    if arch == "tfm" and split == "gen":
        # user decision 2026-12-24: Transformer gen runs three policies only
        return {"forced_e1": out["forced_e1"], "forced_e3": out["forced_e3"],
                "halting": out["halting"]}
    if arch == "gru":
        out["kl_exit_fixed_5e-4"] = lambda: halting.KLExitPolicy(KL_FIXED)
        out["kl_exit_matched"] = lambda: halting.KLExitPolicy(cal["tau"]["kl"][0])
        return out
    out["kl_exit_fixed_5e-4"] = lambda: halting.KLExitPolicy(KL_FIXED)
    out["kl_exit_matched"] = lambda: halting.KLExitPolicy(cal["tau"]["kl"][0])
    if arch in ("rnn", "lstm") and split == "test":
        te0, te1 = cal["tau"]["entropy"]
        tm0, tm1 = cal["tau"]["margin"]
        out["gate0_only"] = lambda: halting.Gate0OnlyPolicy(TAU0)
        out["entropy_matched"] = lambda: halting.ThresholdPolicy(
            "entropy", te0, "entropy", te1)
        out["margin_matched"] = lambda: halting.ThresholdPolicy(
            "margin", tm0, "margin", tm1)
        for r in range(repeats):
            out[f"random_matched_{r}"] = (
                lambda r=r: halting.RandomPolicy(
                    cal["stop_rate_gate0"], cal["stop_rate_gate1"], seed=r))
    return out


def _verdict(lo, hi, margin):
    if lo >= margin:
        return "non-inferior"
    if hi < 0:
        return "worse"
    return "inconclusive"


def compare(em_a, nc_a, em_b, nc_b, groups, resamples):
    """Policy a against reference b (same statistics as e8)."""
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
        "call_ratio_ci95": [round(float(ratio["lo"]), 4),
                            round(float(ratio["hi"]), 4)],
    }


# --------------------------------------------------------------------------- #
# checkpoint fingerprint: the fixed 256-example manifest at forced e3 must
# reproduce the stored Table-3 reference EM
# --------------------------------------------------------------------------- #
def fingerprint(args):
    manifest = json.load(open(ROOT / "runs" / "gate_exp" / "stage2" /
                              "crossarch_eval_manifest.json", encoding="utf-8"))
    t3 = json.load(open(OUT / "e9_stats_sensitivity.json",
                        encoding="utf-8"))["tables"]["table3_256_subset"]
    name = {"gru": "GRU", "rnn": "Vanilla RNN", "lstm": "LSTM",
            "tfm": "Transformer"}
    rows = [(i, s, g, "") for i, s, g in
            zip(manifest["sample_indices"], manifest["sources"],
                manifest["golds"])]
    report = {}
    ok_all = True
    for arch in args.arch:
        report[arch] = {}
        for seed in args.seeds:
            key = f"{name[arch]} s{seed}"
            expected = t3[key]["halting_vs_forced_e3"]["reference_em_pct"]
            best = None
            tried = []
            for ck in candidate_ckpts(arch, seed):
                model, src_stoi, tgt_itos = load_model(arch, seed, ck)
                em, _, _ = run(arch, model, rows[:args.fingerprint_n],
                               src_stoi, tgt_itos, halting.ForcedPolicy(3))
                got = round(100 * float(em.mean()), 3)
                tried.append({"path": str(ck.relative_to(ROOT)),
                              "sha256_16": sha256_16(ck), "em": got})
                n_sub = args.fingerprint_n
                # exact example-count equality only: a tolerance clause could
                # lock a sibling checkpoint that sits within one EM example
                if round(got / 100.0 * n_sub) == \
                        round(expected / 100.0 * n_sub):
                    best = tried[-1]
                    break
            match = bool(
                best is not None and
                round(best["em"] / 100.0 * args.fingerprint_n) ==
                round(expected / 100.0 * args.fingerprint_n))
            report[arch][str(seed)] = {
                "expected_reference_em_pct": expected,
                "resolved": best, "candidates_tried": tried,
                "n_fingerprint_examples": args.fingerprint_n,
                "match": match}
            ok_all = ok_all and report[arch][str(seed)]["match"]
            print(f"[fingerprint] {arch} s{seed}: expected {expected}  "
                  f"resolved {best['em'] if best else None}  "
                  f"match={report[arch][str(seed)]['match']}", flush=True)
    path = Path(args.out) if args.out else (OUT / "e10_fingerprint.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"script": "e10_crossarch_official", "mode": "fingerprint",
                   "manifest_n": manifest["n_samples"], "report": report,
                   "all_matched": bool(ok_all)}, f, indent=1, allow_nan=False)
    print("fingerprint written", path, "all_matched =", ok_all)
    return 0 if ok_all else 1


def resolve_ckpt(arch, seed, fingerprint_path):
    """The fingerprint file names the checkpoint a full run must use."""
    fp = json.load(open(fingerprint_path, encoding="utf-8"))
    entry = fp["report"].get(arch, {}).get(str(seed))
    if entry is None:
        raise RuntimeError(
            f"fingerprint file has no entry for {arch} s{seed}; rerun "
            f"--fingerprint (it must cover every requested architecture)")
    if not entry.get("match"):
        raise RuntimeError(
            f"checkpoint fingerprint for {arch} s{seed} did not match any "
            f"candidate; rerun --fingerprint before the full run")
    ckpt = ROOT / entry["resolved"]["path"]
    now_hash = sha256_16(ckpt)
    if now_hash != entry["resolved"]["sha256_16"]:
        raise RuntimeError(
            f"checkpoint {ckpt} changed since --fingerprint "
            f"({now_hash} != {entry['resolved']['sha256_16']}); rerun "
            f"--fingerprint before the full run")
    return ckpt, now_hash


def load_resume(out_path):
    """Previous (arch, split, seed) entries from an existing report, if any.

    Refuses non-finite resume state: it would silently republish corrupt
    numbers in the merged report (a parallel write race left NaN calibration
    entries behind during the G2 smoke).
    """
    previous, previous_ckpts = {}, {}
    if not out_path.exists():
        return previous, previous_ckpts
    try:
        with open(out_path, encoding="utf-8") as f:
            old = json.load(f)
    except (ValueError, OSError) as exc:
        print(f"[resume] could not read {out_path} ({exc}); "
              f"starting a fresh report", flush=True)
        return previous, previous_ckpts
    if not isinstance(old, dict):
        return previous, previous_ckpts
    from e10_merge_reports import check_finite
    try:
        check_finite(old, out_path.name)
    except ValueError as exc:
        raise RuntimeError(
            f"resume state {out_path} contains non-finite floats ({exc}); "
            f"delete it or recompute the affected architecture with --force "
            f"into a fresh --out") from exc
    return old.get("archs", {}), old.get("checkpoint_provenance", {})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", nargs="+", choices=ARCHS, default=list(ARCHS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--splits", nargs="+", default=["test", "gen"])
    ap.add_argument("--n", type=int, default=0,
                    help="examples per split (0 = all); smoke tests only")
    ap.add_argument("--calib_n", type=int, default=1000)
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--random_repeats", type=int, default=3)
    ap.add_argument("--out", default=None,
                    help="report path; parallel workers MUST pass distinct "
                         "paths (default: one file per architecture, which "
                         "e10_merge_reports.py combines)")
    ap.add_argument("--fingerprint", action="store_true",
                    help="only resolve checkpoint provenance, then exit")
    ap.add_argument("--fingerprint_n", type=int, default=256)
    ap.add_argument("--force", action="store_true",
                    help="recompute requested (arch, split, seed) even if present")
    ap.add_argument("--approval-note", default="")
    args = ap.parse_args()

    torch.set_num_threads(2)
    if args.fingerprint:
        sys.exit(fingerprint(args))

    fingerprint_path = OUT / "e10_fingerprint.json"
    if not fingerprint_path.exists():
        raise RuntimeError("run --fingerprint first: the full run only uses "
                           "checkpoints whose provenance was resolved")
    data = ROOT / "data" / "cogs"
    files = {k: data / v for k, v in SPLIT_FILES.items()}
    train_pairs = load_cogs(files["train"])
    train = [(i, s, t, c) for i, (s, t, c) in enumerate(train_pairs)]
    grouper = VerbSkeletonGrouper(train_pairs)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    e8 = OUT / "e8_test_gen_baselines.json"
    first_eval = (json.load(open(e8, encoding="utf-8"))["unseal"]
                  ["first_evaluation_utc"]) if e8.exists() else now
    unseal = {"first_evaluation_utc": first_eval,
              "approval_note": args.approval_note or
                  ("test and gen were first opened by e8_test_gen_baselines "
                   "(its unseal record there); this script continues the "
                   "same official evaluation on the same splits"),
              "note": "test and gen are not used to choose any threshold, "
                      "probability or checkpoint. Matched settings are "
                      "calibrated on training examples only.",
              "runs_utc": [now]}
    smoke = OUT / "review_e10_smoke.json"
    if smoke.exists():
        try:
            unseal["earliest_contact_utc"] = json.load(
                open(smoke, encoding="utf-8"))["unseal"]["runs_utc"]
            unseal["note"] += (" The G2 smoke decoded 200-example subsamples "
                               "of both splits earlier (earliest_contact_utc); "
                               "the full run is the first full-split "
                               "evaluation.")
        except (ValueError, OSError, KeyError):
            pass
    notes = [
        "tfm forced_e2 has no reference-decoder counterpart "
        "(decode_incremental has no depth-2 rung); its (k+1)-per-token "
        "billing and executed-call audit are verified instead.",
        "tfm audit semantics: executed base/refine calls are counted by "
        "wrapping model.base.fwd / model.refine.fwd (plain-method calls "
        "bypass module hooks) and checked against the CallAudit contract "
        "base == n_generated, refine == n_cell - n_generated.",
    ]

    for arch in args.arch:
        # Parallel workers must never share one report file (the G2 smoke
        # lost entries to a write race): with several architectures and no
        # explicit --out, each arch gets its own report that the merge
        # script combines afterwards.
        out_path = Path(args.out) if args.out else OUT / (
            "e10_crossarch_official.json" if len(args.arch) == 1
            else f"e10_crossarch_official_{arch}.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        previous, previous_ckpts = load_resume(out_path)
        report = {"script": "e10_crossarch_official",
                  "frozen_rule": {"sig": "top1", "tau0": TAU0, "tau1": TAU1},
                  "margin_pp": -0.5, "max_len": MAX_LEN, "batch": BATCH,
                  "arguments": vars(args),
                  "primary_comparisons": ["halting vs forced_e3 at margin -0.5 pp",
                                          "halting vs forced_e1"],
                  "per_sample_format": "pol[name] = [exact_match (0/1), executed calls]",
                  "data_sha256_16": {k: sha256_16(p) for k, p in files.items()},
                  "checkpoint_provenance": dict(previous_ckpts),
                  "unseal": unseal, "notes": notes, "archs": previous}
        print("unseal: first evaluation of test/gen at",
              unseal["first_evaluation_utc"], flush=True)
        report["archs"][arch] = report["archs"].get(arch, {"splits": {}})
        for split in args.splits:
            rows = [(i, s, t, c)
                    for i, (s, t, c) in enumerate(load_cogs(files[split]))]
            if args.n:
                rows = random.Random(0).sample(rows, args.n)
            groups = [grouper(r[1]) for r in rows]
            arch_splits = report["archs"][arch]["splits"]
            if split in arch_splits and not args.force and \
                    all(str(s) in arch_splits[split].get("seeds", {}) for s in args.seeds):
                print(f"[{arch} {split}] already present, skipping (use --force to recompute)",
                      flush=True)
                continue
            arch_splits[split] = {"n": len(rows), "n_groups": len(set(groups)),
                                  "seeds": arch_splits.get(split, {}).get("seeds", {})}
            for seed in args.seeds:
                if str(seed) in arch_splits[split]["seeds"] and not args.force:
                    print(f"[{arch} {split} s{seed}] already present, skipping", flush=True)
                    continue
                t_seed = time.time()
                ckpt, ck_hash = resolve_ckpt(arch, seed, fingerprint_path)
                model, src_stoi, tgt_itos = load_model(arch, seed, ckpt)
                report["checkpoint_provenance"].setdefault(arch, {})[str(seed)] = {
                    "path": str(ckpt.relative_to(ROOT)), "sha256_16": ck_hash}
                cal_rows = random.Random(1000 + seed).sample(train, args.calib_n)
                cal = calibrate(arch, model, cal_rows, src_stoi, tgt_itos)
                res = {"calibration": cal, "policies": {}, "seconds": None}

                per_sample = [{"line": r[0], "group": g, "cat": r[3], "pol": {}}
                              for r, g in zip(rows, groups)]
                for pname, make in policies_for(arch, split, cal,
                                                args.random_repeats).items():
                    t0 = time.time()
                    em, nc, passed = run(arch, model, rows, src_stoi, tgt_itos,
                                         make())
                    for rec, e, n in zip(per_sample, em, nc):
                        rec["pol"][pname] = [int(e), int(n)]
                    res["policies"][pname] = {
                        "exact_match_pct": round(100 * float(em.mean()), 3),
                        "calls_per_example": round(float(nc.mean()), 3),
                        "audit_passed": bool(passed),
                        "seconds": round(time.time() - t0, 1)}
                    print(f"[{arch} {split} s{seed}] {pname:20s} EM "
                          f"{res['policies'][pname]['exact_match_pct']:7.3f}  "
                          f"calls/ex {res['policies'][pname]['calls_per_example']:8.3f}  "
                          f"audit {'ok' if passed else 'FAILED'}  "
                          f"({res['policies'][pname]['seconds']}s)", flush=True)

                refs = ("forced_e3", "forced_e1")
                ref = {n: (np.array([r["pol"][n][0] for r in per_sample], dtype=float),
                           np.array([r["pol"][n][1] for r in per_sample], dtype=float))
                       for n in refs if n in per_sample[0]["pol"]}
                for pname in res["policies"]:
                    em = np.array([r["pol"][pname][0] for r in per_sample], dtype=float)
                    nc = np.array([r["pol"][pname][1] for r in per_sample], dtype=float)
                    res["policies"][pname]["vs_forced_e3"] = (
                        compare(em, nc, *ref["forced_e3"], groups, args.resamples)
                        if "forced_e3" in ref else None)
                    res["policies"][pname]["vs_forced_e1"] = (
                        compare(em, nc, *ref["forced_e1"], groups, args.resamples)
                        if "forced_e1" in ref else None)

                by_cat = {}
                for cat in sorted(set(r[3] for r in rows)):
                    members = [r for r in per_sample if r["cat"] == cat]
                    by_cat[cat] = {"n": len(members)}
                    for pname in res["policies"]:
                        by_cat[cat][pname] = round(
                            100 * float(np.mean([r["pol"][pname][0] for r in members])), 2)
                res["by_category"] = by_cat
                res["seconds"] = round(time.time() - t_seed, 1)
                arch_splits[split]["seeds"][str(seed)] = res
                per_sample_path = out_path.with_name(
                    f"{out_path.stem}_per_sample_{arch}_{split}_s{seed}.jsonl")
                with open(per_sample_path, "w", encoding="utf-8") as f:
                    for r in per_sample:
                        f.write(json.dumps(r) + "\n")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=1, allow_nan=False)
                print(f"[{arch} {split} s{seed}] done in {res['seconds']}s", flush=True)
        print("written", out_path, flush=True)


if __name__ == "__main__":
    main()
