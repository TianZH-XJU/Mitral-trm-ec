"""Latent trajectory summaries.

A trajectory ``z^(0), ..., z^(K)`` is the decoder state of one position at
every depth. The summaries below describe it in a way that stays meaningful
within one model; their absolute values are not comparable across models.
"""
import numpy as np

EPS = 1e-9


def latent_summaries(states):
    """Summaries of a batch of latent trajectories.

    Parameters
    ----------
    states : array of shape (n, K + 1, d)
        ``states[i, k]`` is the latent state of position ``i`` at depth ``k``.

    Returns
    -------
    dict of arrays, each of shape (n, K + 1):

    ``state_norm``       ``||z_k|| / sqrt(d)``
    ``update_norm``      ``||z_k - z_{k-1}|| / sqrt(d)`` (0 at ``k = 0``)
    ``relative_update``  ``update_norm_k / ||z_{k-1}||`` (0 at ``k = 0``)
    ``direction_cos``    cosine between updates ``k`` and ``k - 1``
                         (NaN for ``k < 2``: no earlier update exists)
    ``displacement``     ``||z_k - z_0|| / sqrt(d)``
    """
    z = np.asarray(states, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError("states must have shape (n, K + 1, d)")
    n, depth, d = z.shape
    scale = np.sqrt(d)
    norm = np.linalg.norm(z, axis=-1) / scale
    delta = np.zeros_like(z)
    delta[:, 1:] = z[:, 1:] - z[:, :-1]
    update = np.linalg.norm(delta, axis=-1) / scale
    relative = np.zeros_like(update)
    relative[:, 1:] = update[:, 1:] / (norm[:, :-1] + EPS)
    cos = np.full((n, depth), np.nan)
    for k in range(2, depth):
        a, b = delta[:, k], delta[:, k - 1]
        cos[:, k] = (a * b).sum(-1) / (
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + EPS)
    displacement = np.linalg.norm(z - z[:, :1], axis=-1) / scale
    return {"state_norm": norm, "update_norm": update,
            "relative_update": relative, "direction_cos": cos,
            "displacement": displacement}


def first_step_displacement_share(states):
    """Fraction of the final displacement already covered by the first step.

    Defined per position as ``||z_1 - z_0|| / ||z_K - z_0||`` and averaged,
    with positions that never move (``||z_K - z_0|| < 1e-9``) left out.
    """
    s = latent_summaries(states)
    total = s["displacement"][:, -1]
    keep = total > EPS
    if not keep.any():
        return float("nan")
    return float(np.mean(s["displacement"][keep, 1] / total[keep]))


def summarize(states):
    """Mean over positions of every summary, ignoring undefined (NaN) entries."""
    s = latent_summaries(states)
    return {k: np.nanmean(v, axis=0).tolist() for k, v in s.items()}
