"""Variance components from available evidence only. Missing components stay missing.

Components (all on the composite, relative percent unless stated):
* event_paired: approximate row-block bootstrap SD of a contrast (resample.bootstrap).
* event_single: same, for one model's composite.
* numerics: |difference| between two inference paths applied to identical weights.
* training: run-to-run SD from replicate pairs evaluated on the same rows, corrected
  for the paired event term: sigma_train^2 = (mean(d^2) - sigma_event_paired^2) / 2.
  Seed and data-order replicates are kept separate; never pooled silently.
"""
import math


def training_sd(differences, paired_event_sd):
    """Run-to-run SD of ONE run from replicate differences d (same units as d).

    Returns dict with estimate (None if not identifiable), n and the raw mean square.
    A negative corrected variance is reported as 0 with flag 'below_event_noise'.
    """
    d = [x for x in differences if x is not None and math.isfinite(x)]
    if not d:
        return dict(estimate=None, n=0, reason="no replicate pairs")
    ms = sum(x * x for x in d) / len(d)
    var = (ms - paired_event_sd ** 2) / 2.0
    return dict(estimate=math.sqrt(max(var, 0.0)), n=len(d), mean_square=ms,
                below_event_noise=var <= 0,
                caution="n < 5: order-of-magnitude only" if len(d) < 5 else None)


def numerics(pairs):
    """pairs: list of (label, value_path_a, value_path_b) on identical weights."""
    rows = [dict(label=l, a=a, b=b, abs_relative_percent=abs(100 * (b / a - 1))) for l, a, b in pairs]
    return dict(observations=rows, max_abs_relative_percent=max(r["abs_relative_percent"] for r in rows) if rows else None,
                note="observed shifts between precision paths; not a distribution")


def combine(*sds):
    """Root-sum-square of available independent SDs; None entries are refused."""
    if any(s is None for s in sds):
        raise ValueError("a required component is unavailable; do not substitute zero")
    return math.sqrt(sum(s * s for s in sds))


def training_sd_from_replicates(values, paired_event_sd):
    """Run-to-run SD from k >= 2 replicate composites evaluated on the same rows.

    On shared rows each composite carries an event deviation whose pairwise-difference
    SD is ``paired_event_sd``; its idiosyncratic part has variance paired_event_sd^2 / 2.
    sigma_train^2 = sample_variance(values) - paired_event_sd^2 / 2 (floored at 0).
    """
    v = [x for x in values if x is not None and math.isfinite(x)]
    k = len(v)
    if k < 2:
        return dict(estimate=None, k=k, reason="fewer than two replicates")
    mean = sum(v) / k
    s2 = sum((x - mean) ** 2 for x in v) / (k - 1)
    var = s2 - paired_event_sd ** 2 / 2.0
    return dict(estimate=math.sqrt(max(var, 0.0)), k=k, sample_sd=math.sqrt(s2),
                below_event_noise=var <= 0, caution="k < 5: order-of-magnitude only" if k < 5 else None)
