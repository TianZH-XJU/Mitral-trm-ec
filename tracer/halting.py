"""Causal threshold halting with an executed-call audit.

Two gates decide, per token, whether another refinement is worth running:
one after the base step and one after the first refinement. Each gate reads
only signals computed *before* the refinement it controls, so a halted
token never depends on the computation it skips.

The decoder runs the base step and each refinement only on the rows that
still need it (gather, compute, scatter back). Because the reported saving
is only real if the skipped computation really does not happen, every run
can attach forward hooks to the cells and count the rows they actually
receive. A run passes the audit when

    base rows      == number of generated tokens
    refinement rows == N_cell - base rows

with ``N_cell`` the logical count of one base call per generated token plus
one call per executed refinement.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np
import torch

HIGH_CONFIDENCE = ("top1", "margin")          # stop when the signal is high
LOW_IS_CONFIDENT = ("entropy", "kl", "dznorm")  # stop when the signal is low


def _entropy(p):
    return -(p * p.clamp_min(1e-9).log()).sum(-1)


def _cos(a, b):
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1).clamp_min(1e-12))


def gate_signals(p, p_prev=None, h_prev=None, h_cur=None, z=None):
    """Confidence signals of one decision point, all causal.

    ``p`` is the predictive distribution at the decision point. The
    update-dependent signals (``kl``, ``cos``, ``dznorm``) need the
    distribution of the previous depth, the previous hidden state, the
    current hidden state and the refined state ``z``; they are left out
    when those are not given.
    """
    top2 = torch.topk(p, 2, dim=-1).values
    sig = {"top1": top2[:, 0], "margin": top2[:, 0] - top2[:, 1],
           "entropy": _entropy(p)}
    if p_prev is not None:
        sig["kl"] = (p * (p.clamp_min(1e-9).log()
                          - p_prev.clamp_min(1e-9).log())).sum(-1)
    if z is not None and h_cur is not None:
        dz = z - h_cur
        sig["dznorm"] = dz.norm(dim=-1)
        if h_prev is not None:
            sig["cos"] = _cos(h_cur - h_prev, dz)
    return sig


class Policy(Protocol):
    def decide0(self, signals) -> torch.Tensor: ...
    def decide1(self, signals) -> torch.Tensor: ...


@dataclass
class ThresholdPolicy:
    """Two thresholds on causal signals; a row stops when it passes one.

    For ``top1`` and ``margin`` a row stops when the signal is strictly
    above the threshold; for ``entropy``, ``kl`` and ``dznorm`` it stops
    when the signal is at most the threshold; ``cos`` stops when the
    signal is below the threshold.
    """
    sig0: str = "top1"
    tau0: float = 0.85
    sig1: str = "top1"
    tau1: float = 0.90

    def __post_init__(self):
        allowed0 = ("top1", "margin", "entropy")
        allowed1 = allowed0 + ("kl", "cos", "dznorm")
        if self.sig0 not in allowed0 or self.sig1 not in allowed1:
            raise ValueError(f"unknown signal: {self.sig0}, {self.sig1}")

    @staticmethod
    def _stop(name, value, tau):
        if name in HIGH_CONFIDENCE:
            return value > tau
        if name == "cos":
            return value < tau
        return value <= tau

    def decide0(self, signals) -> torch.Tensor:
        return self._stop(self.sig0, signals[self.sig0], self.tau0)

    def decide1(self, signals) -> torch.Tensor:
        return self._stop(self.sig1, signals[self.sig1], self.tau1)

    def name(self) -> str:
        return f"{self.sig0}>{self.tau0:g}|{self.sig1}>{self.tau1:g}"


@dataclass
class ForcedPolicy:
    """Run exactly ``extra`` refinements for every token (0, 1, 2 or all).

    ``extra`` 2 requires the optional third gate (``decide2``); a decoder
    without it runs tokens that pass both gates to ``max_extra``.
    """
    extra: int

    def __post_init__(self):
        if self.extra < 0:
            raise ValueError("extra must be >= 0")

    def decide0(self, signals) -> torch.Tensor:
        return torch.full_like(signals["top1"], self.extra < 1, dtype=torch.bool)

    def decide1(self, signals) -> torch.Tensor:
        return torch.full_like(signals["top1"], self.extra < 2, dtype=torch.bool)

    def decide2(self, signals) -> torch.Tensor:
        """Optional third gate (after refinement 2): stop at depth 2 when
        the forced depth is exactly 2, otherwise run to ``max_extra``."""
        return torch.full_like(signals["top1"], self.extra < 3, dtype=torch.bool)

    def name(self) -> str:
        return f"forced_e{self.extra}"


@dataclass
class Gate0OnlyPolicy:
    """One gate after the base step; every token that passes it runs to the
    maximum depth. A simpler alternative to the two-gate rule."""
    tau0: float = 0.85
    sig0: str = "top1"

    def decide0(self, signals) -> torch.Tensor:
        return ThresholdPolicy._stop(self.sig0, signals[self.sig0], self.tau0)

    def decide1(self, signals) -> torch.Tensor:
        return torch.zeros_like(signals["top1"], dtype=torch.bool)

    def name(self) -> str:
        return f"{self.sig0}>{self.tau0:g}|none"


@dataclass
class RandomPolicy:
    """Halt each token at random, with fixed probabilities.

    A control for the confidence gates: with the same stop rates it spends
    about the same number of calls, but it cannot tell an easy token from a
    hard one. ``p0`` is the probability of stopping at gate 0 and ``p1`` the
    probability of stopping at gate 1 for a token that passed gate 0.
    """
    p0: float
    p1: float
    seed: int = 0

    def __post_init__(self):
        if not (0.0 <= self.p0 <= 1.0 and 0.0 <= self.p1 <= 1.0):
            raise ValueError("stop probabilities must lie in [0, 1]")
        gen = torch.Generator().manual_seed(self.seed)
        self._draw = lambda n: torch.rand(n, generator=gen)

    def decide0(self, signals) -> torch.Tensor:
        return self._draw(signals["top1"].shape[0]) < self.p0

    def decide1(self, signals) -> torch.Tensor:
        return self._draw(signals["top1"].shape[0]) < self.p1

    def name(self) -> str:
        return f"random({self.p0:.3f},{self.p1:.3f},seed={self.seed})"


@dataclass
class KLExitPolicy:
    """Successive-iteration KL exit, in the spirit of Geiping et al. (2025).

    A token stops after depth ``k >= 1`` when the KL divergence between the
    depth-``k`` and depth-``k-1`` predictive distributions falls to ``delta``
    or below. There is no gate-0 exit: no successive pair exists at depth 0,
    so every token must at least pay the first refinement before the rule
    can say anything -- the exact asymmetry this baseline is meant to
    expose against the paper's gate 0, which reads only the base step.
    With a decoder that supports the optional third gate the rule also
    exits after depth 2 on the same criterion.
    """
    delta: float

    def decide0(self, signals) -> torch.Tensor:
        return torch.zeros_like(signals["top1"], dtype=torch.bool)

    def decide1(self, signals) -> torch.Tensor:
        return signals["kl"] <= self.delta

    def decide2(self, signals) -> torch.Tensor:
        return signals["kl"] <= self.delta

    def name(self) -> str:
        return f"kl_exit<={self.delta:g}"


def _append_signals(store, signals, mask):
    """Append ``{signal: value}`` for the rows where ``mask`` is True."""
    for i in torch.nonzero(mask).flatten().tolist():
        store.append({k: float(v[i]) for k, v in signals.items()})


def matched_threshold(values, reference_rate, rule):
    """Threshold at which ``rule`` stops about ``reference_rate`` of the tokens.

    ``rule`` is ``"high"`` when tokens stop when the signal is above the
    threshold (``top1``, ``margin``) and ``"low"`` when they stop when it is
    at most the threshold (``entropy``). Use it to give a second signal the
    same stop rate as a reference gate on a calibration set. Among all
    observed values the one whose stop rate is closest to the target is
    returned, so ties (many tokens with the same value) are handled.
    """
    x = np.sort(np.asarray(values, dtype=np.float64))
    if x.size == 0:
        raise ValueError("no values to calibrate on")
    if not 0.0 <= reference_rate <= 1.0:
        raise ValueError("reference_rate must lie in [0, 1]")
    cands = np.unique(x)
    if cands.size > 2000:                      # keep calibration cheap on large sets
        cands = cands[np.linspace(0, cands.size - 1, 2000).astype(int)]
    # share of tokens with value <= t, for every candidate t
    at_or_below = np.searchsorted(x, cands, side="right") / x.size
    if rule == "high":
        rate = 1.0 - at_or_below
    elif rule == "low":
        rate = at_or_below
    else:
        raise ValueError("rule must be 'high' or 'low'")
    return float(cands[int(np.argmin(np.abs(rate - reference_rate)))])


class TensorOps(Protocol):
    """Row-independent operations of a recursive decoder.

    Implement these four methods for your own model. Every method must be
    row-independent: the result for one row may not depend on the other
    rows of the batch, which is what makes the gather / scatter below exact.
    """
    base_module: Optional[torch.nn.Module]
    refine_module: Optional[torch.nn.Module]

    def encode(self, src: torch.Tensor, lengths: torch.Tensor):
        """``(enc_out, h0, mask)`` with ``mask`` True at valid source positions."""

    def base_step(self, prev, h_prev, enc_out, mask):
        """One base (ordinary decoder) step; returns ``(z0, ctx)``."""

    def refine(self, prev, ctx, z):
        """One refinement of state ``z``; returns the new state."""

    def logits(self, z):
        """Output-head logits of state ``z``."""


class GRUOps:
    """Adapter for the recursive GRU of this repository (``src/model_recursive.py``):
    a model with ``encoder``, ``attn``, ``dec_cell``, ``emb``, ``refine`` and ``out``."""
    base_module = None
    refine_module = None

    def __init__(self, model):
        self.m = model
        self.base_module = model.dec_cell
        self.refine_module = model.refine

    def encode(self, src, lengths):
        enc_out, h = self.m.encoder(src, lengths)
        mask = torch.arange(src.size(1))[None, :] < lengths[:, None]
        return enc_out, h, mask

    def base_step(self, prev, h_prev, enc_out, mask):
        ctx, _ = self.m.attn(h_prev, enc_out, mask)
        h = self.m.dec_cell(torch.cat([self.m.emb(prev), ctx], dim=-1), h_prev)
        return h, ctx

    def refine(self, prev, ctx, z):
        e_soft = torch.softmax(self.m.out(z), dim=-1) @ self.m.emb.weight
        return self.m.refine(torch.cat([self.m.emb(prev), ctx, e_soft], dim=-1), z)

    def logits(self, z):
        return self.m.out(z)


class CallAudit:
    """Context manager counting, through forward pre-hooks, the rows each
    module receives. ``with CallAudit(base=model.dec_cell, refine=model.refine):``"""

    def __init__(self, **modules):
        self.modules = {k: m for k, m in modules.items() if m is not None}
        self.counts: Dict[str, int] = defaultdict(int)
        self._handles = []

    def _hook(self, name):
        def fn(module, args):
            self.counts[name] += int(args[0].shape[0])
        return fn

    def __enter__(self):
        for name, module in self.modules.items():
            self._handles.append(
                module.register_forward_pre_hook(self._hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


@dataclass
class DecodeResult:
    """One decoded sequence."""
    tokens: List[int] = field(default_factory=list)
    n_generated: int = 0
    n_cell: int = 0
    depth_hist: Dict[int, int] = field(default_factory=dict)
    eos: bool = False
    preds: Optional[Dict[int, List[int]]] = None

    @property
    def n_refinements(self) -> int:
        return self.n_cell - self.n_generated


@dataclass
class HaltingRun:
    results: List[DecodeResult]
    audit: Dict[str, int]
    n_generated: int
    n_cell: int

    @property
    def audit_passed(self) -> bool:
        """Hook-observed calls equal the logical call count."""
        base = self.audit.get("base", 0)
        refine = self.audit.get("refine", 0)
        return base == self.n_generated and refine == self.n_cell - self.n_generated

    @property
    def mean_depth_hist(self) -> Dict[int, float]:
        total = defaultdict(int)
        for r in self.results:
            for d, c in r.depth_hist.items():
                total[d] += c
        n = max(sum(total.values()), 1)
        return {d: c / n for d, c in sorted(total.items())}


class CausalHaltingDecoder:
    """Greedy decoder that runs refinements only for the tokens that need them.

    Parameters
    ----------
    ops : object implementing :class:`TensorOps`
    policy : object implementing :class:`Policy`
    max_extra : total number of refinements a token may receive (``K``).
        Gates sit after depth 0 and depth 1; tokens passing both run to
        ``max_extra``.
    max_len : maximum number of generated tokens per sequence.
    audit : attach forward hooks and count executed rows.
    """

    def __init__(self, ops: TensorOps, policy: Policy, max_extra: int = 3,
                 max_len: int = 200, audit: bool = True):
        if max_extra < 2:
            raise ValueError("max_extra must be at least 2 (two gates)")
        self.ops, self.policy = ops, policy
        self.max_extra, self.max_len, self.audit = max_extra, max_len, audit

    @torch.no_grad()
    def decode(self, srcs: Sequence[Sequence[int]], bos: int, eos: int,
               pad: int = 0, record_preds: bool = False,
               trace: Optional[Dict[str, list]] = None) -> HaltingRun:
        """Decode a batch of already-tokenized sources.

        ``srcs`` are lists of integer ids; ``bos``, ``eos`` and ``pad`` are
        the ids of the start, end and padding symbols in the caller's
        vocabulary. When ``trace`` is a dict with the lists ``"gate0"`` and
        ``"gate1"``, the signal values each gate saw are appended to them
        (as ``{signal: value}`` per token), which allows calibrating a
        threshold on one data set and applying it on another.
        """
        ops, policy, K = self.ops, self.policy, self.max_extra
        B = len(srcs)
        length = torch.tensor([len(s) for s in srcs], dtype=torch.long)
        src = torch.full((B, int(length.max())), pad, dtype=torch.long)
        for i, s in enumerate(srcs):
            src[i, :len(s)] = torch.as_tensor(list(s), dtype=torch.long)
        enc_out, h0, mask = ops.encode(src, length)

        modules = {}
        if self.audit:
            modules = {"base": ops.base_module, "refine": ops.refine_module}
        audit = CallAudit(**modules) if self.audit else CallAudit()

        n_gen = np.zeros(B, dtype=np.int64)
        n_cell = np.zeros(B, dtype=np.int64)
        tokens: List[List[int]] = [[] for _ in range(B)]
        hist = [defaultdict(int) for _ in range(B)]
        preds = ([{d: [] for d in (0, 1, K)} for _ in range(B)]
                 if record_preds else None)

        with audit:
            hh = h0.clone()
            prev = torch.full((B,), bos, dtype=torch.long)
            done = torch.zeros(B, dtype=torch.bool)
            for _ in range(self.max_len):
                active = ~done
                if not bool(active.any()):
                    break
                idx = torch.nonzero(active).flatten()
                # ---- base step, active rows only
                h_s, ctx_s = ops.base_step(prev[idx], hh[idx], enc_out[idx], mask[idx])
                h2 = hh.clone()
                h2[idx] = h_s
                ctx_full = torch.zeros(B, ctx_s.shape[-1], dtype=ctx_s.dtype)
                ctx_full[idx] = ctx_s
                n_cell[idx.numpy()] += 1

                # ---- gate 0: reads only signals of the base step
                p0 = torch.softmax(ops.logits(h2), dim=-1)
                pred0 = p0.argmax(-1)
                f0 = gate_signals(p0)
                stop0 = policy.decide0(f0) | done
                go0 = ~stop0
                if trace is not None:
                    _append_signals(trace["gate0"], f0, active)
                    trace.setdefault("stop0", []).extend(
                        (stop0 & active)[active].tolist())   # active rows only
                z_pred = h2.clone()
                extra = torch.zeros(B, dtype=torch.long)
                pred1 = None
                idx0 = torch.nonzero(go0).flatten()
                if idx0.numel():
                    # ---- first refinement, continuing rows only
                    z1 = ops.refine(prev[idx0], ctx_full[idx0], h2[idx0])
                    z_pred[idx0] = z1
                    n_cell[idx0.numpy()] += 1
                    # ---- gate 1: reads signals of the first refinement
                    p1 = torch.softmax(ops.logits(z_pred), dim=-1)
                    pred1 = p1.argmax(-1)
                    f1 = gate_signals(p1, p_prev=p0, h_prev=hh, h_cur=h2, z=z_pred)
                    if trace is not None:
                        _append_signals(trace["gate1"], f1, go0)
                    go1 = go0 & ~policy.decide1(f1)
                    idx1 = torch.nonzero(go1).flatten()
                    has2 = callable(getattr(policy, "decide2", None))
                    if idx1.numel() and not has2:
                        # ---- refinements 2 .. K (K - 1 further calls)
                        z = z_pred[idx1]
                        for _ in range(2, K + 1):
                            z = ops.refine(prev[idx1], ctx_full[idx1], z)
                            n_cell[idx1.numpy()] += 1
                        z_pred[idx1] = z
                        extra = torch.where(go1, K, torch.where(go0, 1, 0))
                    elif idx1.numel() and has2:
                        # ---- optional third gate (policy.decide2): refinements
                        # 2 .. K with a decision after each depth below K, so
                        # policies may stop rows at depth 2 .. K-1; the rest run
                        # to K. The decision reads only signals of the depth it
                        # controls (the distribution it just computed and the
                        # previous one), and the refinement it gates is already
                        # charged to N_cell above.
                        work = idx1
                        z = z_pred[work]
                        pd_prev = p1
                        depth2 = torch.full((B,), -1, dtype=torch.long)
                        for d in range(2, K + 1):
                            z = ops.refine(prev[work], ctx_full[work], z)
                            n_cell[work.numpy()] += 1
                            if d < K:
                                z_pred[work] = z
                                pd = torch.softmax(ops.logits(z_pred), dim=-1)
                                fd = gate_signals(pd, p_prev=pd_prev)
                                stopd = policy.decide2(fd) & go1
                                depth2 = torch.where(
                                    stopd, torch.full_like(depth2, d), depth2)
                                pd_prev = pd
                                work = torch.nonzero(go1 & ~stopd).flatten()
                                z = z_pred[work]
                                if not work.numel():
                                    break
                        if work.numel():
                            z_pred[work] = z
                        extra = torch.where(
                            go1, torch.where(depth2 >= 0, depth2, K),
                            torch.where(go0, 1, 0))
                    else:
                        extra = torch.where(go1, K, torch.where(go0, 1, 0))

                pred = ops.logits(z_pred).argmax(-1)
                hh = h2                                  # carried to the next step
                pred_m = torch.where(done, torch.full_like(pred, pad), pred)
                active_np, extra_np = active.numpy(), extra.numpy()
                go0_np = go0.numpy()
                for i in range(B):
                    if not active_np[i]:
                        continue
                    tokens[i].append(int(pred_m[i]))
                    n_gen[i] += 1
                    hist[i][int(extra_np[i])] += 1
                    if record_preds:
                        preds[i][0].append(int(pred0[i]))
                        if go0_np[i]:
                            preds[i][1].append(int(pred1[i]))
                        if int(extra_np[i]) == K:
                            preds[i][K].append(int(pred_m[i]))
                done |= pred == eos
                prev = pred_m                             # next input token

        results = []
        for i in range(B):
            results.append(DecodeResult(
                tokens=tokens[i], n_generated=int(n_gen[i]),
                n_cell=int(n_cell[i]), depth_hist=dict(hist[i]),
                eos=bool(tokens[i]) and tokens[i][-1] == eos,
                preds=preds[i] if record_preds else None))
        hooked = sorted(modules)
        return HaltingRun(
            results=results,
            audit={name: int(audit.counts.get(name, 0)) for name in hooked},
            n_generated=int(n_gen.sum()), n_cell=int(n_cell.sum()))

    def decode_tokens(self, srcs, bos: int, eos: int, pad: int = 0, **kw):
        """Like :func:`decode`, returning token-id lists without EOS / padding."""
        run = self.decode(srcs, bos=bos, pad=pad, **kw)
        return [[t for t in r.tokens if t not in (eos, pad)] for r in run.results], run

