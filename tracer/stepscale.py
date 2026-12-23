"""Step-size policy: rescaling a refinement at fixed depth.

Instead of applying the frozen update ``Delta z`` in full, the policy
multiplies it by a per-token step size::

    z^(k+1) = z^(k) + alpha^(k) * Delta z^(k)
    alpha^(k) = sigmoid(w0 + w1 H~ + w2 D~ + w3 A~ + w4 k/K)

with four features that are available before the update is applied: the
predictive entropy ``H``, the update magnitude ``D``, the update direction
``A`` and the normalized depth ``k / K``. Model weights and the number of
steps stay fixed, so any accuracy change comes from the latent dynamics.
"""
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-9


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class FeatureStats:
    """Mean and standard deviation used to standardize the four features."""
    mean: list = field(default_factory=lambda: [0.0] * 4)
    std: list = field(default_factory=lambda: [1.0] * 4)
    n: int = 0

    def standardize(self, features):
        f = np.asarray(features, dtype=np.float64)
        return (f - np.asarray(self.mean)) / (np.asarray(self.std) + EPS)

    @classmethod
    def fit(cls, rows):
        """Collect statistics from rows ``(H, D, A, k / K)`` recorded on
        the inner subset with the unmodified update (``alpha == 1``)."""
        f = np.asarray(rows, dtype=np.float64)
        return cls(mean=f.mean(0).tolist(), std=f.std(0).tolist(), n=len(f))


@dataclass
class StepSizePolicy:
    """The five coefficients, together with the frozen feature statistics."""
    weights: list
    stats: FeatureStats
    depth: int = 3
    mask: tuple = (1, 1, 1, 1)   # zero an entry to ablate that feature group

    def alpha(self, entropy, update_norm, direction_cos, step):
        """Step size in (0, 1) for one refinement."""
        k = self.depth
        raw = [entropy, update_norm, direction_cos, step / k]
        f = self.stats.standardize(raw) * np.asarray(self.mask, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        return float(_sigmoid(w[0] + w[1:] @ f))

    def apply(self, z, z_new, step, entropy=None, prev_update=None):
        """Rescale one unscaled refinement ``z -> z_new``.

        ``entropy`` defaults to the entropy of the distribution that the
        current output head assigns to ``z``; pass it when the head is
        outside this function. ``direction_cos`` is 0 at the first
        refinement, where no earlier update exists.
        """
        import torch

        delta = z_new - z
        d_norm = float(delta.norm()) / (delta.shape[-1] ** 0.5)
        if prev_update is None:
            cos = 0.0
        else:
            cos = float((delta * prev_update).sum() / (
                delta.norm() * prev_update.norm() + EPS))
        if entropy is None:
            raise ValueError("pass entropy=-(p * log p).sum() for the current state")
        a = self.alpha(float(entropy), d_norm, cos, step)
        return z + a * delta, delta, a


def update_features(z, z_new, prev_update=None):
    """``(D, A)`` for the update ``z -> z_new`` (the norm is divided by
    ``sqrt(d)`` so that it does not scale with the width of the state)."""
    import torch

    delta = z_new - z
    d_norm = float(delta.norm()) / (delta.shape[-1] ** 0.5)
    if prev_update is None:
        return d_norm, 0.0
    cos = float((delta * prev_update).sum() / (
        delta.norm() * prev_update.norm() + EPS))
    return d_norm, cos


def identity_weights():
    """Weights whose step size is (numerically) 1: the unmodified update."""
    return [30.0, 0.0, 0.0, 0.0, 0.0]
