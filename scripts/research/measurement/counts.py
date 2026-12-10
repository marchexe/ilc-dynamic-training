"""Counting uncertainty of a single model's composite from archived pass/total counts.

Delta method on log composite = (1/8) * sum(log m_i), with binomial
Var(log m_i) ~= (1 - p_i) / passed_i. Ignores signal-threshold (efficiency) estimation
and row correlations, so it is a LOWER BOUND on single-model event-sampling SD. It
cannot give paired (contrast) uncertainty: that needs per-row predictions.
"""
import math

PHASE1_COLUMNS = {  # runtime.py metrics.csv naming -> canonical working point
    ("bc", 0.8): "btag_c_mistag_percent_at_0p80", ("bd", 0.8): "btag_d_mistag_percent_at_0p80",
    ("bc", 0.9): "btag_c_mistag_percent_at_0p90", ("bd", 0.9): "btag_d_mistag_percent_at_0p90",
    ("cb", 0.5): "ctag_b_mistag_percent_at_0p50", ("cd", 0.5): "ctag_d_mistag_percent_at_0p50",
    ("cb", 0.8): "ctag_b_mistag_percent_at_0p80", ("cd", 0.8): "ctag_d_mistag_percent_at_0p80",
}


def composite_relative_sd(counts):
    """counts: iterable of 8 (passed, total). Returns relative SD (fraction) or None."""
    terms = []
    for passed, total in counts:
        if passed is None or total is None or passed <= 0 or total <= 0:
            return None
        p = passed / total
        terms.append((1 - p) / passed)
    if len(terms) != 8:
        return None
    return math.sqrt(sum(terms) / 64.0)


def from_phase1_row(row):
    """Counting SD from one Phase I metrics.csv row (strings), or None if counts missing."""
    pairs = []
    for col in PHASE1_COLUMNS.values():
        try:
            pairs.append((int(float(row[col + "_passed"])), int(float(row[col + "_total"]))))
        except (KeyError, TypeError, ValueError):
            return None
    return composite_relative_sd(pairs)
