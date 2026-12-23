"""Group-cluster bootstrap intervals and a non-inferiority test.

Every interval in the paper is a group-cluster paired bootstrap: whole
groups (not single examples) are resampled, so that examples sharing a
template do not count as independent evidence.
"""
from dataclasses import dataclass

import numpy as np

VERDICT_NON_INFERIOR = "non-inferior"
VERDICT_WORSE = "worse"
VERDICT_INCONCLUSIVE = "inconclusive"


def _group_index(groups, n):
    """Map hashable group labels to consecutive integer ids."""
    if groups is None:
        return np.arange(n), n
    labels = {}
    ids = np.empty(n, dtype=np.int64)
    for i, g in enumerate(groups):
        ids[i] = labels.setdefault(g, len(labels))
    return ids, len(labels)


def group_cluster_bootstrap(values, groups=None, n_resamples=20000, seed=0,
                            alpha=0.05, statistic="mean", chunk=2000):
    """Bootstrap CI of a statistic, resampling whole groups.

    Parameters
    ----------
    values : array of shape (n,) for ``statistic="mean"``, or (n, 2) for
        ``statistic="ratio"`` (column 0 is divided by column 1).
    groups : sequence of hashable labels, length n, optional
        Examples sharing a label are always drawn together. ``None`` gives a
        plain bootstrap over examples.
    statistic : ``"mean"`` (average over examples) or ``"ratio"`` (sum of
        column 0 divided by sum of column 1, used for call ratios).

    Returns
    -------
    dict with ``lo``, ``hi`` (the ``alpha``/2 and ``1 - alpha/2`` percentiles)
    and ``point`` (the statistic on the observed data).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or (statistic == "mean" and x.shape[1] != 1) \
            or (statistic == "ratio" and x.shape[1] != 2):
        raise ValueError("statistic='mean' needs shape (n,), statistic='ratio' needs (n, 2)")
    n = x.shape[0]
    ids, n_groups = _group_index(groups, n)
    sums = np.zeros((n_groups, x.shape[1]))
    np.add.at(sums, ids, x)
    sizes = np.bincount(ids, minlength=n_groups).astype(np.float64)

    def stat(num, den):
        # num: (b, k), den: (b,) -> (b,)
        if statistic == "mean":
            return num[:, 0] / den
        return num[:, 0] / np.maximum(num[:, 1], 1e-12)

    all_groups = sums.sum(axis=0, keepdims=True)          # one draw of every group
    point = float(stat(all_groups, np.array([sizes.sum()]))[0])
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples)
    done = 0
    while done < n_resamples:
        b = min(chunk, n_resamples - done)
        pick = rng.integers(0, n_groups, size=(b, n_groups))
        num = sums[pick].sum(axis=1)
        den = sizes[pick].sum(axis=1)
        out[done:done + b] = stat(num, den)
        done += b
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": point, "lo": float(lo), "hi": float(hi)}


@dataclass
class NIResult:
    """Outcome of one non-inferiority test (all values in the unit of ``diff``)."""
    point: float
    lo: float
    hi: float
    margin: float
    verdict: str

    def as_dict(self):
        return {"point": self.point, "lo": self.lo, "hi": self.hi,
                "margin": self.margin, "verdict": self.verdict}


def non_inferiority_test(diff, groups=None, margin=-0.005,
                         n_resamples=20000, seed=0):
    """Test whether a policy is no worse than its baseline.

    ``diff[i] = score_policy[i] - score_baseline[i]``. Following the rule
    fixed before the experiments in the paper:

    * ``lo >= margin``                    -> ``non-inferior``
    * otherwise, if ``hi < 0``            -> ``worse`` (significantly)
    * otherwise                           -> ``inconclusive``

    The point estimate alone never decides. With scores in [0, 1],
    ``margin=-0.005`` is the paper's -0.5 pp margin.
    """
    ci = group_cluster_bootstrap(np.asarray(diff, dtype=np.float64), groups,
                                 n_resamples=n_resamples, seed=seed)
    if ci["lo"] >= margin:
        verdict = VERDICT_NON_INFERIOR
    elif ci["hi"] < 0:
        verdict = VERDICT_WORSE
    else:
        verdict = VERDICT_INCONCLUSIVE
    return NIResult(ci["point"], ci["lo"], ci["hi"], margin, verdict)


def call_ratio_ci(n_policy, n_baseline, groups=None, n_resamples=20000,
                  seed=0):
    """Bootstrap CI of sum(N_policy) / sum(N_baseline), groups resampled."""
    both = np.column_stack([np.asarray(n_policy, dtype=np.float64),
                            np.asarray(n_baseline, dtype=np.float64)])
    return group_cluster_bootstrap(both, groups, n_resamples=n_resamples,
                                   seed=seed, statistic="ratio")
