"""Stratified contiguous row-block bootstrap for single and paired composite metrics.

APPROXIMATE UNCERTAINTY. Validation rows carry no physical-event identifiers. A block
is a run of ``block_rows`` consecutive rows (by row identity) inside one flavour
stratum; whole blocks are resampled with replacement within each stratum, so the
per-flavour sample sizes stay fixed as in the per-flavour source files. Contiguous
blocks capture correlation between neighbouring rows only if correlated rows are
adjacent. This is NOT a certified physical-event interval; certification needs
generator-level event keys. Report block-size sensitivity with every result.
"""
from __future__ import annotations

import numpy as np

from .scorer import ModelScorer


def block_index(row_ids, labels, block_rows):
    """Block id of every row and the stratum (label) of every block.

    Rows are ordered by row identity within each flavour stratum and cut into runs of
    ``block_rows``; the last block of a stratum may be shorter.
    """
    if block_rows < 1:
        raise ValueError("block_rows must be >= 1")
    labels = np.asarray(labels)
    block_of_row = np.empty(labels.size, dtype=np.int64)
    strata, offset = [], 0
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        idx = idx[np.argsort(np.asarray(row_ids)[idx], kind="mergesort")]
        nb = -(-idx.size // block_rows)
        block_of_row[idx] = offset + np.arange(idx.size) // block_rows
        strata.extend([lab] * nb)
        offset += nb
    return block_of_row, np.asarray(strata)


def replicate_block_counts(strata, rng):
    """Multiplicity of every block for one stratified block-bootstrap replicate."""
    counts = np.zeros(strata.size, dtype=np.int64)
    for lab in np.unique(strata):
        ids = np.flatnonzero(strata == lab)
        counts[ids] = np.bincount(rng.integers(ids.size, size=ids.size), minlength=ids.size)
    return counts


def replicate_weights(block_of_row, strata, rng):
    """Integer multiplicity of every row for one stratified block-bootstrap replicate."""
    return replicate_block_counts(strata, rng)[block_of_row]


_WORK = {}


def _score_chunk(chunk):
    scorers, block_of_row = _WORK["scorers"], _WORK["block_of_row"]
    out = {k: [] for k in scorers}
    for c in chunk:
        w = c[block_of_row]
        for k, s in scorers.items():
            out[k].append(s.evaluate(w)[0]["composite"])
    return out


def replicate_composites(models, labels, row_ids, block_rows=1000, replicates=1000, seed=20261203,
                         engine="fast", workers=1):
    """Point evaluations and per-replicate composites of every model on shared replicate weights.

    Every replicate draws one weight vector and scores all models with it, so any statistic
    of several models (contrasts, averages of contrasts over training seeds) stays paired.
    Replicate block counts are drawn sequentially from one generator in the parent process,
    so the result does not depend on ``engine`` or ``workers``: "fast" (measurement.fast,
    tested bit-identical to "canonical") or "canonical" (scorer.ModelScorer).
    Returns (point, reps): point[name] = (mistags, counts); reps[name] = array of composites.
    """
    from .fast import FastScorer
    labels = np.asarray(labels)
    row_ids = np.asarray(row_ids)
    cls = {"fast": FastScorer, "canonical": ModelScorer}[engine]
    scorers = {k: cls(v, labels) for k, v in models.items()}
    point = {k: ModelScorer(v, labels).evaluate() for k, v in models.items()}
    block_of_row, strata = block_index(row_ids, labels, block_rows)
    rng = np.random.default_rng(seed)
    size = max(1, min(50, -(-replicates // (4 * workers))))

    def chunks():  # drawn lazily, in order, from the single generator
        done = 0
        while done < replicates:
            n = min(size, replicates - done)
            yield [replicate_block_counts(strata, rng) for _ in range(n)]
            done += n
    _WORK.update(scorers=scorers, block_of_row=block_of_row)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            parts = list(pool.imap(_score_chunk, chunks()))
    else:
        parts = [_score_chunk(c) for c in chunks()]
    _WORK.clear()
    reps = {k: np.asarray([x for p in parts for x in p[k]], dtype=float) for k in scorers}
    return point, reps


def bootstrap(models, labels, row_ids, contrasts=(), block_rows=1000, replicates=1000, seed=20261203,
              engine="fast", workers=1):
    """Paired bootstrap over the same rows for all models.

    ``models``: dict name -> score array (rows aligned). ``contrasts``: (a, b) names.
    Returns composite point estimates, per-model and per-contrast replicate SDs and 95%
    percentile intervals (contrasts also on the log-ratio scale, reported in percent).
    """
    full, reps = replicate_composites(models, labels, row_ids, block_rows, replicates, seed, engine, workers)
    point = {k: v[0] for k, v in full.items()}
    scorers = reps

    def summary(x):
        x = x[np.isfinite(x)]
        return dict(sd=float(np.std(x, ddof=1)), lo=float(np.percentile(x, 2.5)),
                    hi=float(np.percentile(x, 97.5)), n=int(x.size))

    out = dict(block_rows=block_rows, replicates=replicates, seed=seed, engine=engine,
               uncertainty_type="approximate stratified row-block bootstrap (not physical-event certified)",
               models={}, contrasts=[])
    for k in scorers:
        c = point[k]["composite"]
        out["models"][k] = dict(composite=c, **{f"composite_{a}": v for a, v in summary(reps[k]).items()},
                                relative_sd_percent=100 * summary(reps[k])["sd"] / c)
    for a, b in contrasts:
        diff = reps[a] - reps[b]
        logr = np.log(reps[a] / reps[b])
        d0 = point[a]["composite"] - point[b]["composite"]
        r0 = 100 * (point[a]["composite"] / point[b]["composite"] - 1)
        s_d, s_l = summary(diff), summary(logr)
        out["contrasts"].append(dict(
            a=a, b=b, delta_pp=d0, delta_sd_pp=s_d["sd"], delta_lo_pp=s_d["lo"], delta_hi_pp=s_d["hi"],
            relative_percent=r0, relative_sd_percent=100 * s_l["sd"],
            relative_lo_percent=100 * (np.exp(s_l["lo"]) - 1), relative_hi_percent=100 * (np.exp(s_l["hi"]) - 1)))
    return out, point
