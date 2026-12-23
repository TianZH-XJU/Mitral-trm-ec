"""What one more refinement step does to a prediction.

Accuracy at a fixed depth folds two opposite events together: a wrong
prediction becoming right (repair) and a right one becoming wrong (harm).
These helpers keep them apart.
"""
import numpy as np

REPAIR, HARM, PRESERVE, UNRESOLVED = "repair", "harm", "preserve", "unresolved"


def transition_counts(correct_before, correct_after):
    """Counts of the four transition types between two adjacent depths.

    Parameters
    ----------
    correct_before, correct_after : bool arrays of equal length
        Whether the prediction at each position (token or whole sequence)
        was correct at depth ``k`` and at depth ``k + 1``.
    """
    a = np.asarray(correct_before, dtype=bool)
    b = np.asarray(correct_after, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("correct_before and correct_after must have the same shape")
    return {
        REPAIR: int(np.sum(~a & b)),
        HARM: int(np.sum(a & ~b)),
        PRESERVE: int(np.sum(a & b)),
        UNRESOLVED: int(np.sum(~a & ~b)),
    }


def transition_rates(correct_before, correct_after):
    """Same as :func:`transition_counts`, as fractions that sum to one."""
    c = transition_counts(correct_before, correct_after)
    total = sum(c.values())
    return {k: (v / total if total else float("nan")) for k, v in c.items()}


def depth_transitions(correct_by_depth):
    """Transition rates for every pair of adjacent depths.

    Parameters
    ----------
    correct_by_depth : bool array of shape (n_positions, n_depths)
        ``correct_by_depth[:, k]`` is whether the position was predicted
        correctly at depth ``k``.

    Returns
    -------
    dict ``{(k, k + 1): rates}`` with the four rates and the count ``"n"``.
    """
    c = np.asarray(correct_by_depth, dtype=bool)
    if c.ndim != 2 or c.shape[1] < 2:
        raise ValueError("expected shape (n_positions, n_depths >= 2)")
    out = {}
    for k in range(c.shape[1] - 1):
        r = transition_rates(c[:, k], c[:, k + 1])
        r["n"] = int(c.shape[0])
        out[(k, k + 1)] = r
    return out


def accuracy_by_depth(correct_by_depth):
    """Mean accuracy at every depth."""
    return np.asarray(correct_by_depth, dtype=bool).mean(axis=0)


def prediction_change_rate(pred_by_depth, k):
    """Fraction of positions whose arg-max token changes from ``k-1`` to ``k``."""
    p = np.asarray(pred_by_depth)
    if k < 1 or k >= p.shape[1]:
        raise ValueError("need 1 <= k < n_depths")
    return float(np.mean(p[:, k] != p[:, k - 1]))
