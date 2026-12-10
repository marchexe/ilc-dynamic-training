#!/usr/bin/env python3
"""tailselect registered readout (configs/prepared/tailselect/protocol.json). CPU only.
Copied from the verified tail-800k-stage1 readout; changed: campaign paths, arms, contrasts (level 1 - 0.05/3), and
one extra secondary (B here vs tail-800k-stage1 B, same seeds, block E).

    readout.py select --run B-71345            # composite on block M at every registered epoch -> selection.json
    readout.py analyse [--replicates 1000] [--workers 16]   # primary + secondary -> readout/result.json

Primary: per slot d_s = 100 ln(C_E(A_s)/C_E(B_s)) in log %, at each run's selected epoch; estimate = mean over
the complete slots; event SE from a paired stratified row-block bootstrap of the mean contrast on E (all models
on the same replicate weights); training SD sigma_c = max(sqrt(2)*0.54, sample SD of d_s)); SE = sqrt(SE_ev^2 +
sigma_c^2/n); PRIMARY: the single contrast T-R, two-sided at alpha 0.05; decision.classify with margin 1.0 log % at level 0.95.
SECONDARY family (pre-dispatch review finding 4): R-B and T-B with the same statistics, Holm over the 2 at alpha 0.05,
intervals at level 1 - 0.05/2. T-B = T-R + R-B per slot; it is descriptive context. Nothing here depends on the outcome.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "scripts/research"))
from measurement import decision, io, resample, scorer  # noqa: E402

CAMPAIGN = CODE / "configs/prepared/tailselect"
RUNS = Path("/data/suehara/part/march/research-worktrees/phase2/runs/tailselect")
STAGE1 = Path("/data/suehara/part/march/research-worktrees/phase2/runs/tail-800k-stage1")
MEMBER = "flat_decay_100e-6"
ARMS = ("B", "R", "T")
CONTRASTS = (("T", "R"),)
SECONDARY_CONTRASTS = (("R", "B"), ("T", "B"))
BTAG = ("bc_mistag_eff_0.80", "bd_mistag_eff_0.80", "bc_mistag_eff_0.90", "bd_mistag_eff_0.90")
CTAG = ("cb_mistag_eff_0.50", "cd_mistag_eff_0.50", "cb_mistag_eff_0.80", "cd_mistag_eff_0.80")
TRAIN_SD_FLOOR = 0.54  # per-run seed SD, log %; conservative scenario (amended after the pre-dispatch review)
ALPHA = 0.05
Z = NormalDist()


def protocol():
    return json.loads((CAMPAIGN / "protocol.json").read_text())


def pred(root, run, block, epoch):
    return root / "inference" / run / f"{block}_e{epoch}" / "predictions.parquet"


def composite(scores, labels):
    return scorer.ModelScorer(scores, labels).evaluate()[0]["composite"]


def select_epoch(composites):
    """composites: {epoch: C}. Minimum C; a tie goes to the later epoch."""
    best = min(composites.values())
    return max(e for e, c in composites.items() if c == best)


def select(run, root=RUNS):
    epochs = protocol()["checkpoint_selection"]["epochs"]
    comp = {}
    for e in epochs:
        s, y, _ = io.load(pred(root, run, "M", e))
        comp[e] = float(composite(s, y))
    out = dict(run=run, block="M", composites={str(e): c for e, c in comp.items()}, selected_epoch=select_epoch(comp),
               rule="minimum composite on M, tie -> later epoch")
    (root / "inference" / run / "selection.json").write_text(json.dumps(out, indent=1))
    return out


def holm(pvalues, alpha=ALPHA):
    """Holm step-down: returns {name: reject} for a dict of two-sided p-values."""
    order = sorted(pvalues, key=pvalues.get)
    reject, stop = {}, False
    for i, k in enumerate(order):
        ok = (not stop) and pvalues[k] <= alpha / (len(order) - i)
        reject[k] = ok
        stop = stop or not ok
    return reject


def nll_ece(scores, labels, bins=15):
    p = np.clip(scores.astype(np.float64), 1e-12, 1.0)
    p = p / p.sum(1, keepdims=True)
    y = np.asarray(labels).astype(int)
    nll = float(-np.log(p[np.arange(len(y)), y]).mean())
    edges = np.linspace(0, 1, bins + 1)

    def ece(conf, hit):
        idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
        n = np.bincount(idx, minlength=bins)
        gap = np.abs(np.bincount(idx, hit, bins) - np.bincount(idx, conf, bins))
        return float(gap.sum() / max(n.sum(), 1))
    top = ece(p.max(1), (p.argmax(1) == y).astype(float))
    per = {str(k): ece(p[:, k], (y == k).astype(float)) for k in range(p.shape[1])}
    return dict(nll=nll, ece_top_label=top, ece_per_class=per)


def contrast_stats(point, reps, slots, a, b, floor=TRAIN_SD_FLOOR):
    """point/reps keyed by run name; returns the registered primary statistics of a - b over complete slots."""
    d = [100 * math.log(point[f"{a}-{s}"] / point[f"{b}-{s}"]) for s in slots]
    n = len(d)
    est = float(np.mean(d))
    rep = np.mean([100 * np.log(reps[f"{a}-{s}"] / reps[f"{b}-{s}"]) for s in slots], axis=0)
    se_ev = float(np.std(rep, ddof=1))
    emp = float(np.std(d, ddof=1)) if n > 1 else None
    sig_c = max(math.sqrt(2) * floor, emp if emp is not None else 0.0)
    se = math.sqrt(se_ev ** 2 + sig_c ** 2 / n)
    p = 2 * (1 - Z.cdf(abs(est) / se))
    return dict(slots=list(slots), per_slot_log_percent=d, estimate_log_percent=est, event_se=se_ev,
                training_sd_empirical=emp, training_sd_used=sig_c, se=se, p_two_sided=p,
                training_sd_from_floor=emp is None or sig_c > emp)


def primary(point, reps, seeds, margin, family=CONTRASTS):
    out = {}
    for a, b in family:
        slots = [s for s in seeds if f"{a}-{s}" in point and f"{b}-{s}" in point]
        if not slots:
            out[f"{a}-{b}"] = dict(slots=[], status="no complete slot")
            continue
        out[f"{a}-{b}"] = contrast_stats(point, reps, slots, a, b)
    ps = {k: v["p_two_sided"] for k, v in out.items() if "p_two_sided" in v}
    rej = holm(ps)
    level = 1 - ALPHA / len(family)
    for k, v in out.items():
        if k in ps:
            v["holm_reject_zero"] = rej[k]
            v["decision"] = decision.classify(v["estimate_log_percent"], v["se"], margin, level)
            v["decision"]["interval"] = f"simultaneous over {len(family)} contrasts (Bonferroni, level {level:.4f})"
    return out


def load_block(root, runs, block, epochs):
    paths = {r: pred(root, r, block, epochs[r]) for r in runs if pred(root, r, block, epochs[r]).exists()}
    scores, labels, ids, mode = io.aligned(paths)
    return scores, labels, ids


def analyse(replicates=1000, workers=16, root=RUNS, seed=20261204):
    prot = protocol()
    seeds = prot["seeds"]
    margin = prot["primary"]["margin_log_percent"]
    runs = [f"{a}-{s}" for a in ARMS for s in seeds]
    sel, missing = {}, []
    for r in runs:
        f = root / "inference" / r / "selection.json"
        if f.exists() and pred(root, r, "E", json.loads(f.read_text())["selected_epoch"]).exists():
            sel[r] = json.loads(f.read_text())["selected_epoch"]
        else:
            missing.append(r)
    have = [r for r in runs if r in sel]
    res = dict(campaign=prot["campaign"], seeds=seeds, margin_log_percent=margin, runs_complete=have,
               E_nature=prot["blocks"]["E"]["nature"],
               holm_note="primary: one contrast, level 0.95; secondary family: Holm over the estimable contrasts, intervals at level 1 - 0.05/2",
               runs_missing=missing, selected_epochs=sel, replicates=replicates, bootstrap_seed=seed)
    # E: selected epoch and fixed epoch 67 on the same replicate weights, plus the B-ensemble control
    sE, yE, idE = load_block(root, have, "E", sel)
    s67, y67, id67 = load_block(root, have, "E", {r: 67 for r in have})
    assert np.array_equal(yE, y67) and np.array_equal(idE, id67), "E rows differ between epochs"
    models = {r: sE[r] for r in have}
    models.update({f"{r}@67": s67[r] for r in have if r in s67})
    bseeds = [s for s in seeds if f"B-{s}" in have]
    pairs = [(x, y) for i, x in enumerate(bseeds) for y in bseeds[i + 1:]]
    for x, y in pairs:
        models[f"ensB-{x}-{y}"] = scorer.ensemble(sE[f"B-{x}"], sE[f"B-{y}"])
    point_full, reps = resample.replicate_composites(models, yE, idE, block_rows=1000, replicates=replicates,
                                                     seed=seed, workers=workers)
    point = {k: v[0]["composite"] for k, v in point_full.items()}
    res["E_rows"] = int(len(yE))
    res["E_label_counts"] = {str(k): int(v) for k, v in zip(*np.unique(yE, return_counts=True))}
    res["primary"] = primary(point, reps, seeds, margin)
    p67 = {r: point[f"{r}@67"] for r in have if f"{r}@67" in point}
    r67 = {r: reps[f"{r}@67"] for r in have if f"{r}@67" in reps}
    res["secondary"] = dict(contrasts=primary(point, reps, seeds, margin, family=SECONDARY_CONTRASTS),
                            fixed_epoch_67=primary(p67, r67, seeds, margin),
                            fixed_epoch_67_secondary=primary(p67, r67, seeds, margin, family=SECONDARY_CONTRASTS))
    res["secondary"]["E_composite"] = {r: point[r] for r in have}
    res["secondary"]["E_mistags_percent"] = {r: {k: v for k, v in point_full[r][0].items() if k != "composite"}
                                             for r in have}
    res["secondary"]["E_tag_halves_log_percent"] = tag_halves(point_full, seeds)
    res["secondary"]["E_calibration"] = {r: nll_ece(sE[r], yE) for r in have}
    if pairs:
        ens = [100 * math.log(point[f"ensB-{x}-{y}"] / math.sqrt(point[f"B-{x}"] * point[f"B-{y}"])) for x, y in pairs]
        res["secondary"]["control_B_ensemble_vs_members_log_percent"] = dict(pairs=[f"{x}-{y}" for x, y in pairs],
                                                                            values=ens, mean=float(np.mean(ens)))
    for blk in ("V", "H0"):
        s, y, _ = load_block(root, have, blk, sel)
        res["secondary"][f"{blk}_composite"] = {r: float(composite(s[r], y)) for r in s}
    res["secondary"]["gap_E_vs_H0_log_percent"] = {
        r: 100 * math.log(point[r] / res["secondary"]["H0_composite"][r]) for r in have
        if r in res["secondary"]["H0_composite"]}
    res["secondary"]["cost"] = cost(root, have)
    res["secondary"]["B_vs_stage1_B_E_log_percent"] = stage1_b(point, have)
    out = root / "readout"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in list(res["primary"].items()) + list(res["secondary"]["contrasts"].items()):
        if "decision" in v:
            print(k, "%+.2f log %% (SE %.2f, %d slots) Holm %s: %s" % (
                v["estimate_log_percent"], v["se"], len(v["slots"]), v["holm_reject_zero"], v["decision"]["outcome"]))
    return res


def half(mistags, names):
    return math.exp(sum(math.log(mistags[f"validation_{n}_percent"]) for n in names) / len(names))


def tag_halves(point_full, seeds):
    """Point estimates per slot of the b-tag and c-tag halves of the composite (geometric means of 4 mistags each),
    for T-R and R-B (pre-dispatch review finding 7: the enrichment is asymmetric across flavours)."""
    out = {}
    for a, b in CONTRASTS + SECONDARY_CONTRASTS[:1]:
        for tag, names in (("btag", BTAG), ("ctag", CTAG)):
            d = [100 * math.log(half(point_full[f"{a}-{s}"][0], names) / half(point_full[f"{b}-{s}"][0], names))
                 for s in seeds if f"{a}-{s}" in point_full and f"{b}-{s}" in point_full]
            out[f"{a}-{b}_{tag}"] = dict(per_slot=d, mean=float(np.mean(d)) if d else None)
    return out


def stage1_b(point, have):
    """Integrity secondary: B of this campaign (w_is mechanism, fixed samples per epoch) against tail-800k-stage1 B of the
    same seed on block E, each at its own selected epoch (point estimates; the Stage 1 predictions are re-read)."""
    out = {}
    for r in have:
        if not r.startswith("B-"):
            continue
        f = STAGE1 / "inference" / r / "selection.json"
        if not f.exists():
            continue
        p = pred(STAGE1, r, "E", json.loads(f.read_text())["selected_epoch"])
        s, y, _ = io.load(p)
        out[r] = 100 * math.log(point[r] / float(composite(s, y)))
    return out


def cost(root, runs):
    out = {}
    for r in runs:
        m = root / r / "manifest.json"
        if not m.exists():
            continue
        man = json.loads(m.read_text())
        gens = man.get("generations") or []
        from datetime import datetime
        secs = [(datetime.fromisoformat(g["finished_at"]) - datetime.fromisoformat(g["started_at"])).total_seconds()
                for g in gens if isinstance(g, dict) and g.get("finished_at") and g.get("started_at")]
        out[r] = dict(started_at=man.get("started_at"), finished_at=man.get("finished_at"),
                      generations=len(gens), mean_generation_seconds=float(np.mean(secs)) if secs else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--run", required=True)
    p = sub.add_parser("analyse")
    p.add_argument("--replicates", type=int, default=1000)
    p.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "select":
        r = select(a.run)
        print(json.dumps(dict(run=r["run"], selected_epoch=r["selected_epoch"])))
    else:
        analyse(a.replicates, a.workers)


if __name__ == "__main__":
    main()
