#!/usr/bin/env python3
"""tailselect: CPU simulation of Weaver's training loader on the written files (pre-dispatch review findings 1 and 6).

Model of the loader (weaver/utils/dataset.py, data_fraction 1, fetch_step 0.01, infinity mode, one worker, a fresh
Weaver process per generation): fetch j loads the row-fraction [j/100, (j+1)/100) of EVERY training file; each row is
accepted with probability w_is (n_repeats = 1 when the mean weight of a fetch is above 0.5); fetches continue in order
(restarting at 0 after the last) until samples_per_epoch rows are accepted; the last fetch is consumed partly (random
subset). Repeated for 50 generations with independent draws.

Reports per arm: fetches per generation (1 pass = 100), distinct rows reached per file over 50 generations, class
shares and start-tail shares of the accepted rows.

    loader_sim.py --arms B R-71345 T-71345 [--generations 50] --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/data/suehara/part/march-campaigns/tailselect/data")
RULE = ROOT / "runs/tailselect/rule"
FLAV = ("bb", "cc", "dd")
SPE = 2_152_448
SEL_SALT = 20261206


def arm_files(arm):
    """[(flavour, w, hard)] for every training file of the arm, in Weaver's glob order."""
    out = []
    for f in FLAV:
        for p in sorted((DATA / arm).glob(f"*_{f}_train800k.parquet")):
            w = pq.read_table(p, columns=["w_is"]).column("w_is").to_numpy().astype(np.float64)
            if p.name.startswith("zz_extra_"):
                a, s = arm.split("-")
                draws = np.load(RULE / f"seed-{s}" / f"{f}_{a}.npy")
                perm = np.random.default_rng([SEL_SALT, int(s), FLAV.index(f), 1]).permutation(len(draws))
                rows, hard = np.load(RULE / f"{f}_pool_rows.npy"), np.load(RULE / f"{f}_pool_hard.npy")
                h = hard[np.searchsorted(rows, draws[perm])]
            else:
                h = np.load(RULE / f"{f}_base_hard.npy")
            assert len(w) == len(h), (p, len(w), len(h))
            out.append((f, p.name, w, h))
    return out


def simulate(files, generations, seed=0):
    rng = np.random.default_rng(seed)
    seen = [np.zeros(len(w), bool) for _, _, w, _ in files]
    fetches, cls, tail = [], np.zeros(3), np.zeros(3)
    for _ in range(generations):
        got, j = 0, 0
        while got < SPE:
            parts = []
            for i, (f, _, w, h) in enumerate(files):
                n = len(w)
                lo, hi = (j % 100) * n // 100, (j % 100 + 1) * n // 100
                idx = np.arange(lo, hi)[rng.uniform(size=hi - lo) < w[lo:hi]]
                parts += [(i, x) for x in [idx]]
            total = sum(len(x) for _, x in parts)
            take = min(total, SPE - got)
            keep = np.zeros(total, bool)
            keep[rng.choice(total, take, replace=False)] = True
            k0 = 0
            for i, idx in parts:
                sel = idx[keep[k0:k0 + len(idx)]]
                k0 += len(idx)
                seen[i][sel] = True
                fl = FLAV.index(files[i][0])
                cls[fl] += len(sel)
                tail[fl] += files[i][3][sel].sum()
            got += take
            j += 1
        fetches.append(j)
    per_file = {name: dict(rows=len(w), reached=int(s.sum()), reached_fraction=float(s.mean()), weight_sum=float(w.sum()))
                for (_, name, w, _), s in zip(files, seen)}
    distinct = {f: int(sum(s.sum() for (fl, _, _, _), s in zip(files, seen) if fl == f)) for f in FLAV}
    distinct_tail = {f: int(sum((s & h).sum() for (fl, _, _, h), s in zip(files, seen) if fl == f)) for f in FLAV}
    return dict(fetches_per_generation=dict(min=min(fetches), max=max(fetches), mean=float(np.mean(fetches))),
                expected_accepted_per_pass=float(sum(w.sum() for _, _, w, _ in files)),
                class_share=dict(zip(FLAV, (cls / cls.sum()).round(5).tolist())),
                tail_share_within_class=dict(zip(FLAV, (tail / cls).round(5).tolist())),
                distinct_rows_reached=distinct, distinct_tail_rows_reached=distinct_tail, per_file=per_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {arm: simulate(arm_files(arm), a.generations) for arm in a.arms}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(model=__doc__.split("Reports")[0].strip(), samples_per_epoch=SPE, arms=res), indent=1))
    for arm, r in res.items():
        print(arm, json.dumps({k: r[k] for k in ("fetches_per_generation", "expected_accepted_per_pass", "class_share",
                                                 "tail_share_within_class", "distinct_rows_reached", "distinct_tail_rows_reached")}))


if __name__ == "__main__":
    main()
