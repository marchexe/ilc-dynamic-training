#!/usr/bin/env python3
"""tailselect: build the training data of arms B, R and T (add-only, importance-weighted design).

Design (explore/20261206/REPORT_DRAFT.md §5.3 and §6; the skeptical review's changes adopted):
  B  train800k as in Stage 1.
  R  train800k + k pool jets per flavour, drawn uniformly (more distinct jets of the natural distribution).
  T  train800k + k pool jets per flavour, drawn uniformly from the start-model background tail ("hard" jets),
     importance-weighted so that T's expected training distribution equals R's. T and R differ only in WHICH
     jets are distinct: T has more distinct tail jets (each sampled less often), R more distinct bulk jets.

Hard rule (one mechanism: background tail; fixed before any training, computed on the pool only):
  for each of the 8 registered working points (pair t vs b, signal efficiency e): threshold = the (1 - e) quantile of
  the start discriminant over the pool's signal jets; m17 = the pool's start mistag rate there; cut = the
  (1 - 5 * m17) quantile of the discriminant over the pool's background jets. A jet is hard if it is a background
  jet at a working point and its discriminant is >= that cut. The same cuts are applied to the train800k rows.

Weights (column w_is; Weaver use_precomputed_weights; rejection sampling keeps a row with probability w):
  B: w = keep_f (the frozen flat class weights of data_config.auto.yaml: Stage 1 sampling exactly);
  R: w = keep_f * g;
  T: w = keep_f * g * importance: hard rows x (n_h + k h) / (n_h + k), easy rows x (n_e + k (1 - h)) / n_e, with n_h,
     n_e the hard and easy train800k rows of flavour f and h the pool's hard fraction of f (class mass n + k, as in R).
  g = sum_f keep_f n_f / sum_f keep_f (n_f + k) (pass-matching factor; pre-dispatch review finding 1): every arm then
  has the same expected number of accepted rows per pass over its files (sum of w), equal to B's. Weaver restarts its
  sequential fetch order at row fraction 0 in every generation and stops after samples_per_epoch rows, so without g
  arm R would see only the first ~80 % of every file. Invariant (checked): sum of w equal across arms.

Commands:
  build.py rule   --pool runs/tailselect/pool-scores --base runs/tailselect/base-scores --k 200000 --out DIR
  build.py select --rule DIR --seed S                      # per-seed draws (DIR/seed-S/*.npy)
  build.py write  --rule DIR --data DATA [--seeds ...]     # DATA/{common,B,R-S,T-S}
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FLAV = ("bb", "cc", "dd")
PAIRS = {"bc": (0, 1), "bd": (0, 2), "cb": (1, 0), "cd": (1, 2)}
WPS = (("bc", 0.8), ("bd", 0.8), ("bc", 0.9), ("bd", 0.9), ("cb", 0.5), ("cd", 0.5), ("cb", 0.8), ("cd", 0.8))
TAIL_FACTOR = 5.0
KEEP = {"bb": 0.8987608551979065, "cc": 0.8991746306419373, "dd": 0.8999999761581421}  # frozen reweight_hists
SEL_SALT = 20261206


def _be():
    spec = importlib.util.spec_from_file_location("be", ROOT / "scripts/research/hardbg/build_enriched.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def disc(s, t, b):
    return s[:, t] / np.maximum(s[:, t] + s[:, b], 1e-6)


def tail_cuts(scores, labels):
    """Cuts of the hard rule, from the pool only. Returns a list of dicts (one per working point)."""
    out = []
    for pair, eff in WPS:
        t, b = PAIRS[pair]
        d = disc(scores, t, b)
        thr = float(np.quantile(d[labels == t], 1 - eff))
        m17 = float((d[labels == b] >= thr).mean())
        q = 1 - min(1.0, TAIL_FACTOR * m17)
        out.append(dict(pair=pair, eff=eff, t=t, b=b, threshold=thr, m17=m17, cut=float(np.quantile(d[labels == b], q))))
    return out


def hard_flags(scores, labels, cuts):
    hard = np.zeros(len(labels), bool)
    for c in cuts:
        bk = labels == c["b"]
        hard[bk] |= disc(scores[bk], c["t"], c["b"]) >= c["cut"]
    return hard


def importance(n, n_h, k, h):
    """(weight of a hard row, weight of an easy row) for arm T, before the global scale."""
    n_e = n - n_h
    return (n_h + k * h) / (n_h + k), (n_e + k * (1 - h)) / n_e


def pass_factor(stats, k):
    """g such that sum of w of R and T equals B's: sum_f keep_f n_f / sum_f keep_f (n_f + k)."""
    return sum(KEEP[f] * s["n_base"] for f, s in stats.items()) / sum(KEEP[f] * (s["n_base"] + k) for f, s in stats.items())


def t_weights(stats, k):
    """Per flavour (w_hard, w_easy) of arm T: keep_f * g * importance factor. Returns (weights, g)."""
    g = pass_factor(stats, k)
    out = {f: tuple(KEEP[f] * g * x for x in importance(s["n_base"], s["n_base_hard"], k, s["h_pool"])) for f, s in stats.items()}
    assert max(max(v) for v in out.values()) <= 1.0, out  # rejection sampling with weight_scale 1 needs w <= 1
    return out, g


def r_weights(stats, k):
    g = pass_factor(stats, k)
    return {f: KEEP[f] * g for f in stats}


def _load(d, f):
    return [np.load(Path(d) / f / f"{x}.npy") for x in ("rows", "scores", "labels")]


def cmd_rule(a):
    pool = [_load(a.pool, f) for f in FLAV]
    sc = np.concatenate([p[1] for p in pool])
    lab = np.concatenate([p[2] for p in pool])
    cuts = tail_cuts(sc, lab)
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for i, f in enumerate(FLAV):
        rows, s, l = pool[i]
        hp = hard_flags(s, l, cuts)
        brows, bs, bl = _load(a.base, f)
        assert np.array_equal(brows, np.arange(len(brows))), f  # base = all train800k rows in file order
        hb = hard_flags(bs, bl, cuts)
        np.save(a.out / f"{f}_pool_rows.npy", rows)
        np.save(a.out / f"{f}_pool_hard.npy", hp)
        np.save(a.out / f"{f}_base_hard.npy", hb)
        stats[f] = dict(n_pool=int(len(rows)), n_pool_hard=int(hp.sum()), h_pool=float(hp.mean()),
                        n_base=int(len(brows)), n_base_hard=int(hb.sum()), h_base=float(hb.mean()))
        if stats[f]["n_pool_hard"] < a.k:
            raise SystemExit(f"{f}: {stats[f]['n_pool_hard']} hard pool jets < k = {a.k}")
    tw, g = t_weights(stats, a.k)
    rule = dict(k=a.k, tail_factor=TAIL_FACTOR, cuts=cuts, stats=stats, keep=KEEP, pass_factor=g,
                r_weights=r_weights(stats, a.k),
                t_weights={f: dict(hard=v[0], easy=v[1]) for f, v in tw.items()},
                enrichment_T={f: (s["n_base_hard"] + a.k) / s["n_base_hard"] for f, s in stats.items()},
                enrichment_R={f: (s["n_base_hard"] + a.k * s["h_pool"]) / s["n_base_hard"] for f, s in stats.items()},
                inputs=dict(pool=str(a.pool), base=str(a.base)))
    (a.out / "rule.json").write_text(json.dumps(rule, indent=1))
    print(json.dumps(dict(stats=stats, t_weights=rule["t_weights"], enrichment_T=rule["enrichment_T"]), indent=1))


def draws(rule_dir, seed):
    """Per-seed draws: pool rows added to R and to T, per flavour (sorted head-row indices)."""
    rule = json.loads((Path(rule_dir) / "rule.json").read_text())
    k = rule["k"]
    out = {}
    for i, f in enumerate(FLAV):
        rows = np.load(Path(rule_dir) / f"{f}_pool_rows.npy")
        hard = np.load(Path(rule_dir) / f"{f}_pool_hard.npy")
        rng = np.random.default_rng([SEL_SALT, int(seed), i])
        out[f] = dict(R=np.sort(rng.choice(rows, k, replace=False)), T=np.sort(rng.choice(rows[hard], k, replace=False)))
    return out


def cmd_select(a):
    d = a.rule / f"seed-{a.seed}"
    d.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f, v in draws(a.rule, a.seed).items():
        for arm, rows in v.items():
            np.save(d / f"{f}_{arm}.npy", rows)
            summary[f"{f}_{arm}"] = dict(n=int(len(rows)), sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
    (d / "select.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _with_weight(table, w):
    import pyarrow as pa
    if "w_is" in table.schema.names:
        table = table.drop(["w_is"])
    return table.append_column("w_is", pa.array(np.asarray(w, np.float32)))


def _atomic_write(table, path):
    import pyarrow.parquet as pq
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp, row_group_size=10_000)
    tmp.rename(path)


BASE_DIR = {"B": "Bw", "R": "Rw", "T": "Tw"}


def base_weights(rule, f, arm, hard):
    if arm == "B":
        return np.full(len(hard), KEEP[f])
    if arm == "R":
        return np.full(len(hard), rule["r_weights"][f])
    return np.where(hard, rule["t_weights"][f]["hard"], rule["t_weights"][f]["easy"])


def extra_weight(rule, f, arm):
    return rule["r_weights"][f] if arm == "R" else rule["t_weights"][f]["hard"]


def _fix_weights(path, w):
    """An existing file keeps its rows; its w_is column is rewritten (atomically) if it differs from the rule."""
    import pyarrow.parquet as pq
    cur = pq.read_table(path, columns=["w_is"]).column("w_is").to_numpy()
    want = np.asarray(w, np.float32)
    if len(cur) == len(want) and np.array_equal(cur, want):
        return False
    assert len(cur) == len(want), (path, len(cur), len(want))
    _atomic_write(_with_weight(pq.read_table(path), want), path)
    return True


def cmd_write(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    be = _be()
    p3 = be._p3()
    rule = json.loads((a.rule / "rule.json").read_text())
    common = a.data / "common"
    for sub in BASE_DIR.values():
        (common / sub).mkdir(parents=True, exist_ok=True)
    for f in FLAV:
        name = f"ml_flavtag_6cat_{f}_train800k.parquet"
        seen = Path(str(p3.SEEN).format(f=f))
        hb = np.load(a.rule / f"{f}_base_hard.npy")
        schema = pq.read_schema(seen)
        base = None
        for arm, sub in BASE_DIR.items():
            path, w = common / sub / name, base_weights(rule, f, arm, hb)
            if path.exists():
                if _fix_weights(path, w):
                    print(json.dumps(dict(flavour=f, base=sub, reweighted=True)), flush=True)
                continue
            base = base if base is not None else pq.read_table(seen)
            assert base.num_rows == len(hb), f
            _atomic_write(_with_weight(base, w), path)
        del base
        head = Path(str(p3.HEAD).format(f=f))
        todo = {}
        for s in a.seeds:
            for arm in ("R", "T"):
                out = a.data / f"{arm}-{s}"
                out.mkdir(parents=True, exist_ok=True)
                link = out / name
                target = common / BASE_DIR[arm] / name
                if link.is_symlink() and link.readlink() != target:
                    link.unlink()
                if not link.is_symlink():
                    link.symlink_to(target)
                extra_path = out / f"zz_extra_{f}_train800k.parquet"
                n_add = len(np.load(a.rule / f"seed-{s}" / f"{f}_{arm}.npy"))
                if extra_path.exists():
                    if _fix_weights(extra_path, np.full(n_add, extra_weight(rule, f, arm))):
                        print(json.dumps(dict(flavour=f, seed=s, arm=arm, reweighted=True)), flush=True)
                    continue
                todo[(s, arm)] = (np.load(a.rule / f"seed-{s}" / f"{f}_{arm}.npy"), [])
        for _, lo, hi in be.pool_blocks(f) if todo else []:  # one guarded pass over the verified pool blocks
            for c0 in range(lo, hi, 100_000):
                c1 = min(hi, c0 + 100_000)
                chunk = None
                for add, parts in todo.values():
                    want = add[(add >= c0) & (add < c1)]
                    if len(want):
                        chunk = chunk if chunk is not None else p3.read_rows(head, c0, c1, schema.names)
                        parts.append(chunk.take(pa.array(want - c0)))
        for (s, arm), (add, parts) in todo.items():
            extra = pa.concat_tables(parts).cast(schema)
            assert extra.num_rows == len(add), (f, arm, s)
            perm = np.random.default_rng([SEL_SALT, int(s), FLAV.index(f), 1]).permutation(extra.num_rows)
            w = np.full(extra.num_rows, extra_weight(rule, f, arm))
            _atomic_write(_with_weight(extra, w).take(pa.array(perm)), a.data / f"{arm}-{s}" / f"zz_extra_{f}_train800k.parquet")
            print(json.dumps(dict(flavour=f, seed=s, arm=arm, rows=extra.num_rows)), flush=True)
        bdir = a.data / "B"
        bdir.mkdir(parents=True, exist_ok=True)
        if not (bdir / name).is_symlink():
            (bdir / name).symlink_to(common / "Bw" / name)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("rule")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--k", type=int, default=200_000)
    s.add_argument("--out", type=Path, required=True)
    s = sp.add_parser("select")
    s.add_argument("--rule", type=Path, required=True)
    s.add_argument("--seed", type=int, required=True)
    s = sp.add_parser("write")
    s.add_argument("--rule", type=Path, required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    dict(rule=cmd_rule, select=cmd_select, write=cmd_write)[a.cmd](a)


if __name__ == "__main__":
    main()
