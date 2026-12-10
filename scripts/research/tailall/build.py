#!/usr/bin/env python3
"""tailall: build the training data of arms D and M (arm T2 re-uses the tailselect T data unchanged).

Question (follow-up of the tailselect readout and its independent review): does start-tail selection still help at
the largest random-data volume that the frozen training contract can use? Under that contract (fixed
samples_per_epoch, a fresh Weaver process per generation that restarts its fetch order at row 0, rejection sampling
with w_is) a per-fetch mean weight below 0.5 makes Weaver up-sample (copy rows, weaver/utils/dataset.py
_get_reweight_indices) and stop after the first part of every file (pre-dispatch review, High 1: a whole-pool arm A
with w = 0.163 saw the same first ~17 % of its files in every generation). Equal compute therefore caps the added
volume at about 580k-600k jets per flavour (w = keep_f * g >= 0.5). Arms (all add-only on train800k):
  T2  the tailselect T data directory of the same seed (200k start-tail jets per flavour, importance-weighted).
  D   train800k + 600,000 pool jets per flavour: the seed's tailselect R draw (200k) plus 400k further uniform draws
      (nested: R subset of D). w_is = keep_f * g_600k (0.513).
  M   train800k + the seed's tailselect T draw (200k start-tail jets) + 400k uniform draws from the rest of the pool;
      importance-weighted so that M's expected training distribution equals D's (class mass n + 600k, start-tail mass
      n_h + 600k h): hard rows x (n_h + 600k h)/(n_h + 200k + 400k h_r), easy rows x (n_e + 600k (1-h))/(n_e + 400k (1-h_r)),
      with h_r the hard fraction of the pool without the T draw (the 400k uniform rows come from there).
      M and D differ only in WHICH 600k jets are added: M has about 200k more distinct start-tail jets.
  g_600k = sum_f keep_f n_f / sum_f keep_f (n_f + 600k): sum of w equals B's for every arm (checked), and every
  arm's per-fetch mean weight is 0.513 > 0.5 (no up-sampling; checked with Weaver's own sampling function).
File layout (DATA = /data/suehara/part/march-campaigns/tailall/data): common/Dw (train800k, w = keep*g),
  common/Mw (train800k, hard/easy weights); D-<seed>/ and M-<seed>/: link to the base + zz_extra_<f>_train800k.parquet.
Commands:
  build.py select --seeds ...        # draws -> DATA/draws; prints weights and invariants
  build.py write  --seeds ...        # files (idempotent: an existing file is checked, not rewritten)
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/data/suehara/part/march-campaigns/tailall/data")
DATA_TS = Path("/data/suehara/part/march-campaigns/tailselect/data")
RULE = ROOT / "runs/tailselect/rule"
K_D, K_HARD = 600_000, 200_000
SALT = 20261207


def _ts():
    spec = importlib.util.spec_from_file_location("tsb", ROOT / "scripts/research/tailselect/build.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


TS = _ts()
FLAV, KEEP = TS.FLAV, TS.KEEP


def h_rest(s):
    """Hard fraction of the pool rows that remain after the 200k hard T draw: M's 400k uniform rows come from there."""
    return (s["n_pool_hard"] - K_HARD) / (s["n_pool"] - K_HARD)


def weights():
    """{'D': {f: w}, 'M': {f: {'hard': w, 'easy': w}}}, g, rule; asserts the pass invariant and w <= 1."""
    rule = json.loads((RULE / "rule.json").read_text())
    st = rule["stats"]
    g = TS.pass_factor(st, K_D)
    w = {"D": {f: KEEP[f] * g for f in FLAV}, "M": {}}
    k_r = K_D - K_HARD
    for f in FLAV:
        s, h, hr = st[f], st[f]["h_pool"], h_rest(st[f])
        n_h, n_e = s["n_base_hard"], s["n_base"] - s["n_base_hard"]
        w["M"][f] = dict(hard=KEEP[f] * g * (n_h + K_D * h) / (n_h + K_HARD + k_r * hr),
                         easy=KEEP[f] * g * (n_e + K_D * (1 - h)) / (n_e + k_r * (1 - hr)))
        assert max(w["M"][f].values()) <= 1.0 and n_h + K_HARD <= n_h + s["n_pool_hard"], f
    sum_b = sum(KEEP[f] * st[f]["n_base"] for f in FLAV)
    sum_d = sum(w["D"][f] * (st[f]["n_base"] + K_D) for f in FLAV)
    # M, in expectation over its uniform draws: hard rows n_h + 200k + 400k h, easy rows n_e + 400k (1 - h)
    sum_m = sum(w["M"][f]["hard"] * (st[f]["n_base_hard"] + K_HARD + k_r * h_rest(st[f]))
                + w["M"][f]["easy"] * (st[f]["n_base"] - st[f]["n_base_hard"] + k_r * (1 - h_rest(st[f]))) for f in FLAV)
    assert abs(sum_d / sum_b - 1) < 1e-9 and abs(sum_m / sum_b - 1) < 1e-9, (sum_b, sum_d, sum_m)
    assert min(w["D"].values()) > 0.5, w["D"]
    return w, g, rule


def draws_d(seed):
    """D's added rows per flavour: the tailselect R draw of the seed plus 400k further rows from the rest."""
    r = TS.draws(RULE, seed)
    out = {}
    for i, f in enumerate(FLAV):
        rows = np.load(RULE / f"{f}_pool_rows.npy")
        rest = np.setdiff1d(rows, r[f]["R"], assume_unique=True)
        rng = np.random.default_rng([SALT, int(seed), i])
        more = rng.choice(rest, K_D - len(r[f]["R"]), replace=False)
        out[f] = np.sort(np.concatenate([r[f]["R"], more]))
        assert len(np.unique(out[f])) == K_D and np.isin(r[f]["R"], out[f]).all()
    return out


def draws_m(seed):
    """M's added rows per flavour: the tailselect T draw (200k hard) plus 400k uniform rows from the rest."""
    t = TS.draws(RULE, seed)
    out = {}
    for i, f in enumerate(FLAV):
        rows = np.load(RULE / f"{f}_pool_rows.npy")
        rest = np.setdiff1d(rows, t[f]["T"], assume_unique=True)
        rng = np.random.default_rng([SALT, int(seed), i, 7])
        more = rng.choice(rest, K_D - K_HARD, replace=False)
        out[f] = np.sort(np.concatenate([t[f]["T"], more]))
        assert len(np.unique(out[f])) == K_D and np.isin(t[f]["T"], out[f]).all()
    return out


def hard_of(f, rows):
    pool, hard = np.load(RULE / f"{f}_pool_rows.npy"), np.load(RULE / f"{f}_pool_hard.npy")
    i = np.searchsorted(pool, rows)
    assert np.array_equal(pool[i], rows), f
    return hard[i]


def _sha(a):
    return hashlib.sha256(np.asarray(a).astype("<i8").tobytes()).hexdigest()


def cmd_select(a):
    w, g, rule = weights()
    d = DATA / "draws"
    d.mkdir(parents=True, exist_ok=True)
    summary = dict(weights=w, pass_factor=g, k_D=K_D, k_hard_M=K_HARD, D={}, M={})
    for s in a.seeds:
        for arm, fn in (("D", draws_d), ("M", draws_m)):
            for f, add in fn(s).items():
                np.save(d / f"{arm}-{s}_{f}.npy", add)
                summary[arm][f"{s}_{f}"] = dict(n=int(len(add)), sha256=_sha(add), hard=int(hard_of(f, add).sum()))
    (d / "select.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(weights=w, pass_factor=g), indent=1))


def row_weights(w, arm, f, hard):
    if arm == "D":
        return np.full(len(hard), w["D"][f])
    return np.where(hard, w["M"][f]["hard"], w["M"][f]["easy"])


def _link(link, target):
    if link.is_symlink() and link.readlink() != target:
        link.unlink()
    if not link.is_symlink():
        link.symlink_to(target)


def _collect(be, p3, head, f, schema, wanted):
    """One guarded pass over the verified pool blocks of flavour f; wanted: {key: sorted head rows}."""
    import pyarrow as pa
    parts = {k: [] for k in wanted}
    for _, lo, hi in be.pool_blocks(f):
        for c0 in range(lo, hi, 100_000):
            c1 = min(hi, c0 + 100_000)
            chunk = None
            for k, add in wanted.items():
                want = add[(add >= c0) & (add < c1)]
                if len(want):
                    chunk = chunk if chunk is not None else p3.read_rows(head, c0, c1, schema.names)
                    parts[k].append(chunk.take(pa.array(want - c0)))
    return {k: pa.concat_tables(v).cast(schema) for k, v in parts.items()}


def cmd_write(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    w, _, _ = weights()
    be = TS._be()
    p3 = be._p3()
    d = DATA / "draws"
    for sub in ("Dw", "Mw"):
        (DATA / "common" / sub).mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(FLAV):
        name = f"ml_flavtag_6cat_{f}_train800k.parquet"
        seen = Path(str(p3.SEEN).format(f=f))
        schema = pq.read_schema(seen)
        hb = np.load(RULE / f"{f}_base_hard.npy")
        base = None
        for arm in ("D", "M"):
            path = DATA / "common" / f"{arm}w" / name
            if path.exists():
                TS._fix_weights(path, row_weights(w, arm, f, hb))
                continue
            base = base if base is not None else pq.read_table(seen)
            assert base.num_rows == len(hb), f
            TS._atomic_write(TS._with_weight(base, row_weights(w, arm, f, hb)), path)
        del base
        head = Path(str(p3.HEAD).format(f=f))
        jobs = [(arm, s) for s in a.seeds for arm in ("D", "M")]
        for j in range(0, len(jobs), 4):  # four 600k-row files per pool pass (memory)
            todo = {}
            for arm, s in jobs[j:j + 4]:
                out = DATA / f"{arm}-{s}"
                out.mkdir(exist_ok=True)
                _link(out / name, DATA / "common" / f"{arm}w" / name)
                extra = out / f"zz_extra_{f}_train800k.parquet"
                add = np.load(d / f"{arm}-{s}_{f}.npy")
                perm = np.random.default_rng([SALT, int(s), i, 1 if arm == "D" else 2]).permutation(len(add))
                want = row_weights(w, arm, f, hard_of(f, add[perm]))
                if extra.exists():
                    TS._fix_weights(extra, want)
                    continue
                todo[(arm, s)] = add
            for (arm, s), tab in (_collect(be, p3, head, f, schema, todo) if todo else {}).items():
                add = todo[(arm, s)]
                assert tab.num_rows == K_D, (f, arm, s)
                perm = np.random.default_rng([SALT, int(s), i, 1 if arm == "D" else 2]).permutation(tab.num_rows)
                wr = row_weights(w, arm, f, hard_of(f, add[perm]))
                TS._atomic_write(TS._with_weight(tab.take(pa.array(perm)), wr),
                                 DATA / f"{arm}-{s}" / f"zz_extra_{f}_train800k.parquet")
                print(json.dumps(dict(flavour=f, arm=arm, seed=s, rows=tab.num_rows)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("select", "write"):
        p = sub.add_parser(c)
        p.add_argument("--seeds", type=int, nargs="+", default=[71345, 81345, 91345, 101345, 111345, 121345])
    a = ap.parse_args()
    cmd_select(a) if a.cmd == "select" else cmd_write(a)


if __name__ == "__main__":
    main()
