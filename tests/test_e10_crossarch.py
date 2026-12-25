"""Tests for the cross-architecture halting adapters and the KL-exit policy.

Covers (per docs/review_crossarch_g_plan.md, step G1):
  - RNNOps / LSTMOps: the audited halting decoder with each new Ops adapter
    reproduces the architecture's own reference decode() exactly at forced
    depths 0, 1, 2 and 3 (depth 2 exercises the optional third gate);
  - executed-call identities: a forced depth k costs (k+1) calls per token;
  - the KL-exit policy: gate 0 never stops (no token at depth 0), every
    token pays at least one refinement before the rule can decide
    (n_cell >= 2 per token), and per-token calls equal depth + 1;
  - singleton-vs-batched equivalence (row independence) for the new Ops;
  - old-policy path equivalence: a two-gate policy that never stops and
    ForcedPolicy(3) produce identical output (ungated vs gated ladder).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import stage2_rnn_lstm  # noqa: E402
from e10_crossarch_official import LSTMOps, RNNOps  # noqa: E402
from model_recursive import RecursiveSeq2Seq  # noqa: E402
from model_seq2seq import ids_to_tokens  # noqa: E402
from tracer import halting  # noqa: E402

SRC_ITOS = ["<pad>", "<bos>", "<eos>", "<unk>", "a", "b", "c", "d"]
TGT_ITOS = ["<pad>", "<unk>", "<bos>", "<eos>", "x", "y", "z", "w"]
SRC_STOI = {t: i for i, t in enumerate(SRC_ITOS)}
BOS, EOS, PAD = 1, 2, 0
MAX_LEN = 24
stage2_rnn_lstm.MAX_LEN = MAX_LEN      # cap the reference decoders too

SOURCES = [["a", "b"], ["c"], ["a", "a", "b", "d"], ["b", "c", "a"],
           ["d", "d"], ["a", "b", "c", "d", "a"]]


def _make(arch, seed=0):
    torch.manual_seed(seed)
    if arch == "gru":
        return RecursiveSeq2Seq(len(SRC_ITOS), len(TGT_ITOS), 8, 12,
                                max_extra=3).eval()
    # the stage2 models hard-code EMB/HID; shrink via the module constants
    old = (stage2_rnn_lstm.EMB, stage2_rnn_lstm.HID)
    stage2_rnn_lstm.EMB, stage2_rnn_lstm.HID = 8, 12
    try:
        cls = (stage2_rnn_lstm.RecursiveRNN if arch == "rnn"
               else stage2_rnn_lstm.RecursiveLSTM)
        m = cls(len(SRC_ITOS), len(TGT_ITOS))
    finally:
        stage2_rnn_lstm.EMB, stage2_rnn_lstm.HID = old
    return m.eval()


def _decode_fixed(ops_model, arch, depth, sources):
    """Decode every source at a forced depth with the audited decoder."""
    ops = (halting.GRUOps(ops_model) if arch == "gru"
           else RNNOps(ops_model) if arch == "rnn" else LSTMOps(ops_model))
    dec = halting.CausalHaltingDecoder(ops, halting.ForcedPolicy(depth),
                                       max_extra=3, max_len=MAX_LEN)
    run = dec.decode([[SRC_STOI[t] for t in s] for s in sources],
                     bos=BOS, eos=EOS, pad=PAD)
    toks = [[t for t in r.tokens if t not in (EOS, PAD)] for r in run.results]
    return toks, run


@pytest.mark.parametrize("arch", ["gru", "rnn", "lstm"])
@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_forced_depth_matches_reference_decode(arch, depth):
    model = _make(arch)
    if arch == "gru":
        ids = [torch.tensor([[SRC_STOI[t] for t in s]]) for s in SOURCES]
        lens = [torch.tensor([len(s)]) for s in SOURCES]
        ref = [[int(t) for t in model.greedy_decode(src_ids, slen, extra=depth,
                                                    max_len=MAX_LEN)[0]]
               for src_ids, slen in zip(ids, lens)]
    else:
        ref = [model.decode(s, SRC_STOI, TGT_ITOS, depth=depth) for s in SOURCES]
    ref = [[t for t in toks if t not in (EOS, PAD)] for toks in ref]
    toks, run = _decode_fixed(model, arch, depth, SOURCES)
    assert toks == ref
    assert run.audit_passed
    for r in run.results:
        assert r.n_cell == (depth + 1) * r.n_generated


@pytest.mark.parametrize("arch", ["gru", "rnn", "lstm"])
def test_never_stop_two_gate_equals_forced_e3(arch):
    """The ungated path (no decide2) and the gated path (ForcedPolicy(3),
    whose decide2 never fires) must decode identically to depth 3."""
    model = _make(arch)
    ops = (halting.GRUOps(model) if arch == "gru"
           else RNNOps(model) if arch == "rnn" else LSTMOps(model))
    ids = [[SRC_STOI[t] for t in s] for s in SOURCES]
    a = halting.CausalHaltingDecoder(
        ops, halting.ThresholdPolicy("top1", 2.0, "top1", 2.0),
        max_extra=3, max_len=MAX_LEN).decode(ids, bos=BOS, eos=EOS, pad=PAD)
    b = halting.CausalHaltingDecoder(
        ops, halting.ForcedPolicy(3),
        max_extra=3, max_len=MAX_LEN).decode(ids, bos=BOS, eos=EOS, pad=PAD)
    assert [r.tokens for r in a.results] == [r.tokens for r in b.results]
    assert a.n_cell == b.n_cell and a.audit_passed and b.audit_passed
    assert all(3 in r.depth_hist and set(r.depth_hist) == {3}
               for r in a.results)


@pytest.mark.parametrize("arch", ["rnn", "lstm"])
def test_kl_exit_billing_floor(arch):
    """Every token pays at least one refinement before the KL rule can
    decide; per-token calls equal the exit depth + 1."""
    model = _make(arch)
    ids = [[SRC_STOI[t] for t in s] for s in SOURCES]

    big = halting.CausalHaltingDecoder(
        {"rnn": RNNOps, "lstm": LSTMOps}[arch](model),
        halting.KLExitPolicy(1e9), max_extra=3, max_len=MAX_LEN)
    run_big = big.decode(ids, bos=BOS, eos=EOS, pad=PAD)
    for r in run_big.results:
        assert set(r.depth_hist) == {1}          # every token exits at e1
        assert r.n_cell == 2 * r.n_generated
    assert run_big.audit_passed

    zero = halting.CausalHaltingDecoder(
        {"rnn": RNNOps, "lstm": LSTMOps}[arch](model),
        halting.KLExitPolicy(0.0), max_extra=3, max_len=MAX_LEN)
    run_zero = zero.decode(ids, bos=BOS, eos=EOS, pad=PAD)
    for r in run_zero.results:
        assert 0 not in r.depth_hist             # gate 0 never stops
        assert r.n_cell >= 2 * r.n_generated
        assert r.n_cell <= 4 * r.n_generated
    assert run_zero.audit_passed


@pytest.mark.parametrize("arch", ["rnn", "lstm"])
def test_kl_exit_per_token_call_identity(arch):
    """sum over depths of (depth+1)*tokens == n_cell, for every policy."""
    model = _make(arch)
    ids = [[SRC_STOI[t] for t in s] for s in SOURCES]
    for pol in [halting.ThresholdPolicy("top1", 0.85, "top1", 0.90),
                halting.KLExitPolicy(0.01), halting.ForcedPolicy(2)]:
        dec = halting.CausalHaltingDecoder(
            {"rnn": RNNOps, "lstm": LSTMOps}[arch](model), pol,
            max_extra=3, max_len=MAX_LEN)
        run = dec.decode(ids, bos=BOS, eos=EOS, pad=PAD)
        for r in run.results:
            total = sum((d + 1) * c for d, c in r.depth_hist.items())
            assert total == r.n_cell
        assert run.audit_passed


@pytest.mark.parametrize("arch", ["rnn", "lstm"])
@pytest.mark.parametrize("policy", [
    "frozen", "kl_fixed", "forced2", "gate0"])
def test_singleton_vs_batched_equivalence(arch, policy):
    model = _make(arch)
    ops_cls = {"rnn": RNNOps, "lstm": LSTMOps}[arch]
    ids = [[SRC_STOI[t] for t in s] for s in SOURCES]
    if policy == "frozen":
        pol = lambda: halting.ThresholdPolicy("top1", 0.85, "top1", 0.90)
    elif policy == "kl_fixed":
        pol = lambda: halting.KLExitPolicy(0.05)
    elif policy == "forced2":
        pol = lambda: halting.ForcedPolicy(2)
    else:
        pol = lambda: halting.Gate0OnlyPolicy(0.85)

    batched = halting.CausalHaltingDecoder(ops_cls(model), pol(),
                                           max_extra=3, max_len=MAX_LEN)
    rb = batched.decode(ids, bos=BOS, eos=EOS, pad=PAD)
    singles = []
    for src in ids:
        one = halting.CausalHaltingDecoder(ops_cls(model), pol(),
                                           max_extra=3, max_len=MAX_LEN)
        singles.append(one.decode([src], bos=BOS, eos=EOS, pad=PAD))
    assert [r.tokens for r in rb.results] == [
        r.results[0].tokens for r in singles]
    assert [r.n_cell for r in rb.results] == [
        r.results[0].n_cell for r in singles]
    assert rb.audit_passed and all(s.audit_passed for s in singles)


def test_kl_exit_policy_is_pure_gate1_gate2():
    """The KL exit never stops at gate 0 and its name carries the delta."""
    pol = halting.KLExitPolicy(5e-4)
    sig = {"top1": torch.tensor([0.99]), "kl": torch.tensor([1e-6])}
    assert not bool(pol.decide0(sig))
    assert bool(pol.decide1(sig))
    sig_hi = {"top1": torch.tensor([0.99]), "kl": torch.tensor([1.0])}
    assert not bool(pol.decide1(sig_hi))
    assert pol.name() == "kl_exit<=0.0005"


def test_forced_policy_decide2_ladder():
    sig = {"top1": torch.tensor([0.1])}
    assert not bool(halting.ForcedPolicy(2).decide0(sig))
    assert not bool(halting.ForcedPolicy(2).decide1(sig))
    assert bool(halting.ForcedPolicy(2).decide2(sig))
    assert not bool(halting.ForcedPolicy(3).decide2(sig))


# --------------------------------------------------------------------------- #
# G3-review fixes: merge-script deep merge + tfm executed-call audit
# --------------------------------------------------------------------------- #
import json  # noqa: E402
import e10_crossarch_official as e10  # noqa: E402
import e10_merge_reports  # noqa: E402


def _mini_report(arch, split, seed):
    return {
        "script": "e10_crossarch_official",
        "frozen_rule": {"sig": "top1", "tau0": 0.85, "tau1": 0.9},
        "margin_pp": -0.5, "max_len": 200, "batch": 64,
        "per_sample_format": "pol",
        "data_sha256_16": {"train": "t", "dev": "d", "test": "s", "gen": "g"},
        "checkpoint_provenance": {
            arch: {seed: {"path": f"{arch}_{seed}.pt", "sha256_16": "abc"}}},
        "unseal": {"first_evaluation_utc": "2026-12-23T23:46:26+00:00",
                   "note": "n", "runs_utc": ["2026-12-24T00:00:00+00:00"]},
        "arguments": {"arch": [arch]},
        "archs": {arch: {"splits": {split: {
            "n": 10, "n_groups": 5, "seeds": {seed: {
                "policies": {"halting": {"exact_match_pct": 90.0,
                                         "calls_per_example": 1.0,
                                         "audit_passed": True,
                                         "seconds": 1.0}}}}}}}},
    }


def _run_merge(monkeypatch, tmp_path, name, inputs, out="m.json"):
    outp = tmp_path / out
    argv = ["e10_merge_reports"] + [str(i) for i in inputs] + \
        ["--out", str(outp)]
    monkeypatch.setattr(sys, "argv", argv)
    e10_merge_reports.main()
    return json.loads(outp.read_text(encoding="utf-8"))


def test_merge_deep_merges_disjoint_splits(tmp_path, monkeypatch):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_mini_report("gru", "test", "0")))
    b.write_text(json.dumps(_mini_report("gru", "gen", "0")))
    m = _run_merge(monkeypatch, tmp_path, "dm", [a, b])
    # both splits of the same architecture must survive (G3 major defect 1)
    assert set(m["archs"]["gru"]["splits"]) == {"test", "gen"}
    assert m["checkpoint_provenance"]["gru"]["0"]["path"] == "gru_0.pt"
    assert sorted(m["arguments"]["arch"]) == ["gru"]
    assert sorted(m["merged_from"]) == ["a.json", "b.json"]


def test_merge_merges_provenance_across_arch_files(tmp_path, monkeypatch):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_mini_report("rnn", "test", "0")))
    b.write_text(json.dumps(_mini_report("lstm", "test", "0")))
    m = _run_merge(monkeypatch, tmp_path, "pv", [a, b])
    assert set(m["checkpoint_provenance"]) == {"rnn", "lstm"}
    assert set(m["archs"]) == {"rnn", "lstm"}


def test_merge_rejects_duplicate_entries(tmp_path, monkeypatch):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_mini_report("gru", "test", "0")))
    b.write_text(json.dumps(_mini_report("gru", "test", "0")))
    with pytest.raises(ValueError, match="duplicate"):
        _run_merge(monkeypatch, tmp_path, "dup", [a, b])


def test_merge_rejects_metadata_drift(tmp_path, monkeypatch):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    ra = _mini_report("gru", "test", "0")
    rb = _mini_report("rnn", "test", "0")
    rb["margin_pp"] = -0.25
    a.write_text(json.dumps(ra))
    b.write_text(json.dumps(rb))
    with pytest.raises(ValueError, match="margin_pp"):
        _run_merge(monkeypatch, tmp_path, "drift", [a, b])


def test_merge_rejects_non_finite(tmp_path, monkeypatch):
    a = tmp_path / "a.json"
    ra = _mini_report("gru", "test", "0")
    ra["archs"]["gru"]["splits"]["test"]["seeds"]["0"]["policies"][
        "halting"]["exact_match_pct"] = float("nan")
    a.write_text(json.dumps(ra))  # python json writes the NaN literal
    with pytest.raises(ValueError, match="non-finite"):
        _run_merge(monkeypatch, tmp_path, "nf", [a])


def _tfm_rows():
    return [(i, s, "x y", "cat") for i, s in enumerate(SOURCES[:2])]


def test_tfm_executed_call_audit_passes():
    import e6_transformer_pilot as e6
    torch.manual_seed(0)
    model = e6.RecursiveTransformer(len(SRC_ITOS), len(TGT_ITOS)).eval()
    rows = _tfm_rows()
    em, nc, passed = e10.run("tfm", model, rows, SRC_STOI, TGT_ITOS,
                             halting.ForcedPolicy(1))
    assert passed is True
    assert em.shape == (2,) and len(nc) == 2


def test_tfm_executed_call_audit_detects_undercount(monkeypatch):
    import e6_transformer_pilot as e6
    torch.manual_seed(0)
    model = e6.RecursiveTransformer(len(SRC_ITOS), len(TGT_ITOS)).eval()
    rows = _tfm_rows()
    real = e10.tfm_decode

    def under(model_, src, *a, **kw):
        toks, nc, dh = real(model_, src, *a, **kw)
        return toks, nc - 1, dh

    monkeypatch.setattr(e10, "tfm_decode", under)
    em, nc, passed = e10.run("tfm", model, rows, SRC_STOI, TGT_ITOS,
                             halting.ThresholdPolicy("top1", 0.85,
                                                     "top1", 0.9))
    # one under-counted call per example must trip the executed-call audit
    assert passed is False
