#!/usr/bin/env python3
"""tailall: CPU simulation of Weaver's training loader on the written files, using Weaver's OWN sampling function
(weaver.utils.dataset._get_reweight_indices with up_sample=True, its default; run with the campaign environment's
Python). Pre-dispatch review High 1: the earlier model omitted the up-sampling branch, so a low-weight arm looked
correct while Weaver copied rows and read only the first part of its files.
Model of the loader (data_fraction 1, fetch_step 0.01, infinity mode, one worker, a fresh Weaver process per
generation): fetch j loads the row-fraction [j/100, (j+1)/100) of EVERY training file; the concatenated weights go
through _get_reweight_indices; fetches continue in order (restarting at 0 after the last) until samples_per_epoch rows
are accepted; the last fetch is consumed partly (random subset). 50 generations with independent draws.
Reports per arm: fetches per generation (1 pass = 100), n_repeats seen, duplicate rows within a generation, distinct
rows reached over 50 generations, class shares and start-tail shares of the accepted rows.
    <campaign python> loader_sim.py --arms T2-71345 D-71345 M-71345 [--generations 50] --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/data/suehara/part/march-campaigns/tailall/data")
RULE = ROOT / "runs/tailselect/rule"  # the tailselect pool and hard flags (unchanged)
DATA_TS = Path("/data/suehara/part/march-campaigns/tailselect/data")
SALT = 20261207
FLAV = ("bb", "cc", "dd")
SPE = 2_152_448
SEL_SALT = 20261206


def _hard_of(f, draws):
    rows, hard = np.load(RULE / f"{f}_pool_rows.npy"), np.load(RULE / f"{f}_pool_hard.npy")
    return hard[np.searchsorted(rows, draws)]


def arm_files(arm):
    """[(flavour, name, w, hard)] for every training file of the arm (T2-S, D-S or M-S), in Weaver's glob order."""
    if arm == "A":  # positive control only: the withdrawn whole-pool arm (w = 0.163), start-tail flags not tracked
        return [(f, p.name, pq.read_table(p, columns=["w_is"]).column("w_is").to_numpy().astype(np.float64),
                 np.zeros(pq.ParquetFile(p).metadata.num_rows, bool))
                for f in FLAV for p in sorted((DATA / "A").glob(f"*_{f}_train800k.parquet"))]
    a, s = arm.split("-")
    d = DATA_TS / f"T-{s}" if a == "T2" else DATA / arm
    out = []
    for f in FLAV:
        i = FLAV.index(f)
        for p in sorted(d.glob(f"*_{f}_train800k.parquet")):
            w = pq.read_table(p, columns=["w_is"]).column("w_is").to_numpy().astype(np.float64)
            if not p.name.startswith("zz_extra_"):
                h = np.load(RULE / f"{f}_base_hard.npy")
            elif a == "T2":
                draws = np.load(RULE / f"seed-{s}" / f"{f}_T.npy")
                h = _hard_of(f, draws[np.random.default_rng([SEL_SALT, int(s), i, 1]).permutation(len(draws))])
            else:
                draws = np.load(DATA / "draws" / f"{a}-{s}_{f}.npy")
                h = _hard_of(f, draws[np.random.default_rng([SALT, int(s), i, 1 if a == "D" else 2]).permutation(len(draws))])
            assert len(w) == len(h), (p, len(w), len(h))
            out.append((f, p.name, w, h))
    return out


def simulate(files, generations, seed=0):
    from weaver.utils.dataset import _get_reweight_indices
    rng = np.random.default_rng(seed)
    seen = [np.zeros(len(w), bool) for _, _, w, _ in files]
    offs = np.cumsum([0] + [len(w) for _, _, w, _ in files])
    fetches, repeats, dups, cls, tail = [], set(), [], np.zeros(3), np.zeros(3)
    for _ in range(generations):
        got, j, taken = 0, 0, []
        while got < SPE:
            ws, gidx = [], []
            for i, (f, _, w, h) in enumerate(files):
                n = len(w)
                lo, hi = (j % 100) * n // 100, (j % 100 + 1) * n // 100
                ws.append(w[lo:hi])
                gidx.append(offs[i] + np.arange(lo, hi))
            ws, gidx = np.concatenate(ws), np.concatenate(gidx)
            kept = int((rng.uniform(size=len(ws)) < ws).sum())
            repeats.add(min(10, len(ws) // max(1, kept)))
            idx = gidx[_get_reweight_indices(ws, up_sample=True, rng=rng)]
            take = min(len(idx), SPE - got)
            idx = idx[rng.choice(len(idx), take, replace=False)]
            taken.append(idx)
            got += take
            j += 1
        idx = np.concatenate(taken)
        dups.append(int(len(idx) - len(np.unique(idx))))
        fi = np.searchsorted(offs, idx, side="right") - 1
        for i in range(len(files)):
            sel = idx[fi == i] - offs[i]
            seen[i][sel] = True
            fl = FLAV.index(files[i][0])
            cls[fl] += len(sel)
            tail[fl] += files[i][3][sel].sum()
        fetches.append(j)
    distinct = {f: int(sum(s.sum() for (fl, _, _, _), s in zip(files, seen) if fl == f)) for f in FLAV}
    rows = {f: int(sum(len(w) for (fl, _, w, _) in files if fl == f)) for f in FLAV}
    distinct_tail = {f: int(sum((s & h).sum() for (fl, _, _, h), s in zip(files, seen) if fl == f)) for f in FLAV}
    return dict(fetches_per_generation=dict(min=min(fetches), max=max(fetches), mean=float(np.mean(fetches))),
                n_repeats_seen=sorted(repeats), duplicates_per_generation=dict(max=max(dups), mean=float(np.mean(dups))),
                expected_accepted_per_pass=float(sum(w.sum() for _, _, w, _ in files)),
                class_share=dict(zip(FLAV, (cls / cls.sum()).round(5).tolist())),
                tail_share_within_class=dict(zip(FLAV, (tail / cls).round(5).tolist())),
                rows=rows, distinct_rows_reached=distinct, distinct_tail_rows_reached=distinct_tail)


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
        print(arm, json.dumps({k: r[k] for k in ("fetches_per_generation", "n_repeats_seen", "duplicates_per_generation",
                                                 "distinct_rows_reached", "distinct_tail_rows_reached", "tail_share_within_class")}))


if __name__ == "__main__":
    main()
