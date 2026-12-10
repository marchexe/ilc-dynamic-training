"""Canonical composite mistag scorer with exact, fast weighted replicates.

The canonical definition is Weaver's ``bkg_rejection_at_eff`` (weaver-core,
``weaver/utils/nn/metrics.py``) followed by ``scripts/training/runtime.py``:

* pairwise discriminant ``s_t / max(s_t + s_b, 1e-6)`` in the score dtype (float32);
* ``sklearn.metrics.roc_curve`` with ``drop_intermediate=True``;
* first ROC point with ``tpr >= float32(eff)``, background efficiency floored at
  ``1 / (n_bkg + 1)``, rejection stored as float32, mistag = 100 / rejection;
* composite = sqrt(geomean4(c-tag points) * geomean4(b-tag points)).

``PairCurve`` sorts each pair once. A replicate is a vector of non-negative integer
row weights (bootstrap multiplicities); rows with weight 0 are removed before tie
grouping, so a replicate equals the canonical scorer applied to the materialised
resample (duplicated rows), including ties and ``drop_intermediate``. Tests check
this against Weaver's own function.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EFF_POINTS = np.asarray([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], dtype="float32")
PAIRS = {"bc": (0, 1), "bd": (0, 2), "cb": (1, 0), "cd": (1, 2)}
BTAG = (("bc", 0.8), ("bd", 0.8), ("bc", 0.9), ("bd", 0.9))
CTAG = (("cb", 0.5), ("cd", 0.5), ("cb", 0.8), ("cd", 0.8))
WORKING_POINTS = BTAG + CTAG


def key(pair, eff):
    return f"validation_{pair}_mistag_eff_{eff:.2f}_percent"


def discriminant(scores, labels, tag, bkg):
    """Rows of the pair and their discriminant, exactly as Weaver computes it."""
    sel = np.logical_or(labels == tag, labels == bkg)
    s = scores[sel]
    disc = s[:, tag] / np.maximum(s[:, tag] + s[:, bkg], 1e-6)
    return np.flatnonzero(sel), disc, labels[sel] == tag


def _first_crossing(fps, tps, eff):
    """sklearn drop_intermediate + (0,0) prepend + first tpr >= eff; returns (fpr, bkg_total)."""
    if len(fps) > 2:
        keep = np.flatnonzero(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])
        fps, tps = fps[keep], tps[keep]
    fps, tps = np.r_[0, fps], np.r_[0, tps]
    if fps[-1] <= 0 or tps[-1] <= 0:
        return None, fps[-1]
    tpr, fpr = tps / tps[-1], fps / fps[-1]
    passing = np.flatnonzero(tpr >= eff)
    if not passing.size:
        return None, fps[-1]
    return fpr[passing[0]], fps[-1]


@dataclass
class PairCurve:
    """One tag/background pair of one model, sorted once by descending discriminant."""
    rows: np.ndarray      # indices into the full sample, in canonical sort order
    disc: np.ndarray      # sorted discriminant (descending)
    truth: np.ndarray     # sorted truth (tag == True)

    @classmethod
    def build(cls, scores, labels, tag, bkg):
        rows, disc, truth = discriminant(scores, labels, tag, bkg)
        order = np.argsort(disc, kind="mergesort")[::-1]  # identical to sklearn
        return cls(rows[order], disc[order], truth[order])

    def mistag(self, eff, weights=None):
        """Mistag percent (canonical arithmetic) and background pass/total counts."""
        if weights is None:
            disc, truth, w = self.disc, self.truth, None
        else:
            w = weights[self.rows]
            nz = w > 0
            disc, truth, w = self.disc[nz], self.truth[nz], w[nz].astype(np.float64)
        if disc.size == 0:
            return None, None, None
        ends = np.r_[np.flatnonzero(np.diff(disc)), disc.size - 1]
        if w is None:
            tps = np.cumsum(truth, dtype=np.float64)[ends]
            fps = 1 + ends - tps
        else:
            tps = np.cumsum(truth * w)[ends]
            fps = np.cumsum((~truth) * w)[ends]
        fpr, bkg_total = _first_crossing(fps, tps, np.float32(eff))
        if fpr is None:
            return None, None, bkg_total
        bkg_eff = max(fpr, 1.0 / (bkg_total + 1.0))
        rejection = float(np.float32(1.0 / bkg_eff))
        passed = int(round(fpr * bkg_total))
        return 100.0 / rejection, passed, int(round(bkg_total))


class ModelScorer:
    """All four pair curves of one model on one sample."""

    def __init__(self, scores, labels):
        scores = np.asarray(scores)
        if scores.ndim != 2 or scores.shape[1] < 3:
            raise ValueError("b/c/d multiclass scores required")
        self.n = len(labels)
        self.curves = {p: PairCurve.build(scores, np.asarray(labels), *idx) for p, idx in PAIRS.items()}

    def evaluate(self, weights=None):
        out, counts = {}, {}
        for pair, eff in WORKING_POINTS:
            m, passed, total = self.curves[pair].mistag(eff, weights)
            out[key(pair, eff)] = m
            counts[key(pair, eff)] = (passed, total)
        out["composite"] = composite(out)
        return out, counts


def composite(mistags):
    def geo4(points):
        vals = [mistags.get(key(p, e)) for p, e in points]
        if any(v is None or not math.isfinite(v) or v < 0 for v in vals):
            return None
        return (vals[0] * vals[1] * vals[2] * vals[3]) ** 0.25
    c, b = geo4(CTAG), geo4(BTAG)
    return None if c is None or b is None else (c * b) ** 0.5


def ensemble(*score_arrays):
    """Equal-weight probability average, kept in float32 like the stored predictions."""
    acc = np.zeros_like(np.asarray(score_arrays[0], dtype=np.float32))
    for s in score_arrays:
        acc = acc + np.asarray(s, dtype=np.float32)
    return (acc / np.float32(len(score_arrays))).astype(np.float32)
