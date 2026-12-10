"""Uncertainty-aware decision rules and prospective resolution analysis.

Convention: an effect is A relative to B in percent, (A/B - 1) * 100; lower mistag is
better, so negative favours A. ``margin`` is a positive practical margin in percent that
must be justified on practical grounds (cost, physics), not derived from noise alone.
"""
from statistics import NormalDist

Z = NormalDist()


def classify(estimate, se, margin, level=0.95):
    """Return the outcome of an interval-based comparison with a practical margin."""
    if se is None or se <= 0:
        raise ValueError("a positive standard error is required")
    z = Z.inv_cdf(0.5 + level / 2)
    lo, hi = estimate - z * se, estimate + z * se
    if hi < -margin:
        outcome = "A practically better"
    elif lo > margin:
        outcome = "A practically worse"
    elif -margin < lo and hi < margin:
        outcome = "equivalent within margin"
    elif hi < 0:
        outcome = "A better, practical size unresolved"
    elif lo > 0:
        outcome = "A worse, practical size unresolved"
    else:
        outcome = "inconclusive"
    return dict(estimate=estimate, se=se, lo=lo, hi=hi, margin=margin, level=level, outcome=outcome)


def contrast_se(event_paired_sd, training_sd=None, n_runs_per_arm=1, numerics_sd=0.0):
    """SE of a mean contrast between two arms with n independent runs each, on shared rows.

    Shared evaluation rows: by default the paired event term is not divided by n (conservative). If the
    event SD of the n-run mean was measured directly (bootstrap of the mean contrast), pass that instead.
    Training noise enters both arms: 2 * sigma_train^2 / n. ``training_sd=None`` means the
    component is unknown; the result is then flagged as a lower bound.
    """
    var = event_paired_sd ** 2 + numerics_sd ** 2
    if training_sd is not None:
        var += 2 * training_sd ** 2 / n_runs_per_arm
    return dict(se=var ** 0.5, lower_bound=training_sd is None)


def minimal_detectable_effect(se, alpha=0.05, power=0.8):
    """Two-sided MDE for a true effect against zero at the given power."""
    return (Z.inv_cdf(1 - alpha / 2) + Z.inv_cdf(power)) * se


def equivalence_power_ok(se, margin, alpha=0.05):
    """Whether a zero true effect can be declared equivalent: needs margin > z * se."""
    return margin > Z.inv_cdf(1 - alpha / 2) * se
