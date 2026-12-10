"""Fast exact replicate scoring: one pass per tag/background pair, and an optional batched GPU path.

Exactly equivalent to ``scorer.PairCurve.mistag`` (tests/test_measurement.py checks bit-identical composites):

* Tie groups of the sorted discriminant are computed once. Removing zero-weight rows and then grouping equals
  keeping the precomputed groups whose total weight is non-zero, because a group of the resample is a group of
  the full sample with at least one drawn row.
* Cumulative integer sums at group ends give sklearn's (fps, tps) on distinct thresholds exactly (float64 holds
  the integers exactly).
* sklearn ``drop_intermediate`` keeps point j iff it is first, last, or its second difference in fps or tps is
  non-zero, which depends on neighbours only. The first kept point with tpr >= eff is therefore the first kept
  point at or after the first point with tpr >= eff, found by a short forward scan.
* Both working points of a pair (e.g. 80% and 90%) reuse one pass.

``FastScorer.evaluate`` mirrors ``ModelScorer.evaluate``. ``TorchBatchScorer`` scores many replicates at once on
a CUDA device with the same arithmetic (int64 cumulative sums, float64 division, the same comparisons).
"""
from __future__ import annotations

import numpy as np

from .scorer import PAIRS, WORKING_POINTS, PairCurve, composite, key

EFFS = {}
for _p, _e in WORKING_POINTS:
    EFFS.setdefault(_p, []).append(_e)


def _finish(fpr, bkg_total):
    bkg_eff = max(fpr, 1.0 / (bkg_total + 1.0))
    rejection = float(np.float32(1.0 / bkg_eff))
    return 100.0 / rejection, int(round(fpr * bkg_total)), int(round(bkg_total))


class FastPair:
    def __init__(self, curve: PairCurve):
        self.rows = curve.rows
        self.truth = curve.truth
        self.ends = np.r_[np.flatnonzero(np.diff(curve.disc)), curve.disc.size - 1]

    def mistags(self, effs, weights=None):
        w = np.ones(self.rows.size, dtype=np.int64) if weights is None else weights[self.rows]
        A = np.cumsum(w)[self.ends]
        T = np.cumsum(np.where(self.truth, w, 0))[self.ends]
        keep = np.diff(A, prepend=0) > 0
        A, T = A[keep], T[keep]
        if A.size == 0:
            return [(None, None, None)] * len(effs)
        F = A - T
        ttot, ftot = T[-1], F[-1]
        if ftot <= 0 or ttot <= 0:
            return [(None, None, int(ftot))] * len(effs)
        tpr = T / float(ttot)
        k = T.size
        out = []
        for eff in effs:
            i = int(np.searchsorted(tpr, float(np.float32(eff)), side="left"))
            if i >= k:
                out.append((None, None, int(ftot)))
                continue
            j = i
            if k > 2:
                while 0 < j < k - 1 and F[j - 1] - 2 * F[j] + F[j + 1] == 0 and T[j - 1] - 2 * T[j] + T[j + 1] == 0:
                    j += 1
            out.append(_finish(F[j] / float(ftot), float(ftot)))
        return out


class FastScorer:
    def __init__(self, scores, labels):
        scores = np.asarray(scores)
        labels = np.asarray(labels)
        self.pairs = {p: FastPair(PairCurve.build(scores, labels, *idx)) for p, idx in PAIRS.items()}

    def evaluate(self, weights=None):
        out, counts = {}, {}
        for pair, effs in EFFS.items():
            for eff, (m, passed, total) in zip(effs, self.pairs[pair].mistags(effs, weights)):
                out[key(pair, eff)] = m
                counts[key(pair, eff)] = (passed, total)
        out["composite"] = composite(out)
        return out, counts


class TorchBatchScorer:
    """Batched replicate scoring on one CUDA device. ``weights``: (B, N) int tensor on the device."""

    def __init__(self, scores, labels, device="cuda"):
        import torch
        self.torch, self.device = torch, device
        self.pairs = {}
        for p, idx in PAIRS.items():
            c = FastPair(PairCurve.build(np.asarray(scores), np.asarray(labels), *idx))
            self.pairs[p] = (torch.as_tensor(c.rows, device=device), torch.as_tensor(c.truth, device=device),
                             torch.as_tensor(c.ends, device=device))

    def composites(self, weights):
        torch = self.torch
        mist = {}
        for pair, effs in EFFS.items():
            rows, truth, ends = self.pairs[pair]
            w = weights[:, rows].to(torch.int64)
            A = torch.cumsum(w, 1)[:, ends]
            T = torch.cumsum(w * truth, 1)[:, ends]
            del w
            prevA = torch.nn.functional.pad(A[:, :-1], (1, 0))  # cumulative before g = value at previous non-empty
            prevT = torch.nn.functional.pad(T[:, :-1], (1, 0))
            nonempty = A > prevA
            ttot, atot = T[:, -1:], A[:, -1:]
            F = A - T
            ftot = atot - ttot
            G = A.shape[1]
            idx = torch.arange(G, device=self.device).expand_as(A)
            big = torch.full_like(idx, G)
            nxt = torch.where(nonempty, idx, big).flip(1).cummin(1).values.flip(1)  # first non-empty >= g
            nxt = torch.cat([nxt[:, 1:], big[:, :1]], 1)                              # first non-empty > g
            nkept = nonempty.sum(1, keepdim=True)
            tpr = T.double() / ttot.double()
            for eff in effs:
                e = float(np.float32(eff))
                hit = tpr >= e
                found = hit.any(1)
                j = hit.to(torch.int8).argmax(1)
                rng = torch.arange(A.shape[0], device=self.device)
                for _ in range(G):
                    jn = nxt[rng, j].clamp(max=G - 1)
                    first = prevA[rng, j] == 0
                    last = A[rng, j] == atot[:, 0]
                    fp = F[rng, j]
                    t_prev = prevT[rng, j]
                    f_prev = prevA[rng, j] - t_prev
                    f_next, t_next = F[rng, jn], T[rng, jn]
                    collinear = ((f_prev - 2 * fp + f_next) == 0) & ((t_prev - 2 * T[rng, j] + t_next) == 0)
                    move = found & (nkept[:, 0] > 2) & ~first & ~last & collinear
                    if not bool(move.any()):
                        break
                    j = torch.where(move, jn, j)
                ok = (found & (ftot[:, 0] > 0) & (ttot[:, 0] > 0)).cpu().numpy()
                fj, ft = F[rng, j].cpu().numpy(), ftot[:, 0].cpu().numpy()
                # Final arithmetic on the CPU with the CPU scorer's own function: torch evaluates
                # scalar / tensor as reciprocal-multiply, which is not correctly rounded.
                mist[key(pair, eff)] = [(_finish(fj[r] / float(ft[r]), float(ft[r]))[0] if ok[r] else None)
                                        for r in range(len(ok))]
        names = [key(p, e) for p, e in WORKING_POINTS]
        out = [composite({n: mist[n][r] for n in names}) for r in range(weights.shape[0])]
        return np.array([np.nan if c is None else c for c in out])
