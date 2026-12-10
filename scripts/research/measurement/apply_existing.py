"""Apply the measurement framework to existing Validation (1M) predictions and archived counts.

CPU only; reads already-produced Validation predictions (development data) and Phase I
metric tables. Never reads Test or independent-event payloads (files are selected by
explicit path and their row count is checked to be the 999,999-row Validation sample).

Groups (run separately, then ``synthesize``):
  sensitivity --block N   block-size sensitivity, B=1000, one block size per call
  plateau | 8m | 800k     main paired bootstraps, B=2000, at the pre-specified block size
  numerics                identical-weight re-evaluation shifts and count calibration
  synthesize              variance components and summary tables
Pre-specified block rule (fixed before results): main analyses use the block size in
{100, 1000, 10000} with the largest contrast SD in the sensitivity study.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement import components, counts, io, resample, scorer  # noqa: E402

PHASE2 = HERE.parents[2]
MAIN = PHASE2.parents[1]
OUT = PHASE2 / "audit/measurement-20261203"
VALIDATION_ROWS = 999999
PLATEAU = PHASE2 / "runs/plateau-ensemble-completion"
EVAL = MAIN / "runs/eval"
SOURCES = MAIN / "published/studies/phase1-retrospective/prediction_sources.csv"


def sources():
    return {r["model"]: r for r in csv.DictReader(open(SOURCES))}


def pred_path(name):
    plateau = {"SH": "primary/SH", "SL": "primary/SL", "RH": "primary/RH", "RL": "primary/RL",
               "S12345H": "matched-seed/S12345H", "S12345L": "matched-seed/S12345L"}
    if name in plateau:
        return PLATEAU / plateau[name] / "predictions.parquet"
    return MAIN / sources()[name]["prediction"]


def load_group(names):
    import pyarrow.parquet as pq
    paths = {n: pred_path(n) for n in names}
    for n, p in paths.items():
        if pq.ParquetFile(p).metadata.num_rows != VALIDATION_ROWS:
            raise ValueError(f"{n}: not the Validation (1M) sample: {p}")
    return io.aligned(paths, reference=MAIN / "runs/eval/ensemble_seed22345_v1/sel1m/s1_1e-3/predictions.parquet")


GROUPS = {
    "plateau": dict(
        models=["SH", "SL", "RH", "RL", "S12345H", "S12345L"],
        ensembles={},
        contrasts=[("RH", "SH"), ("RL", "SL"), ("S12345H", "SH"), ("S12345L", "SL"), ("SH", "SL"),
                   ("S12345H", "S12345L")]),
    "8m": dict(
        models=["s1_1e-3", "s1_3e-3", "s2_1e-3", "s2_3e-3", "s3_1e-3", "s3_3e-3",
                "std3e-3_e67", "std1e-3_e67", "pbt_best_e66", "pbtdecay_3000_e67"],
        ensembles={"ens_s1": ("s1_1e-3", "s1_3e-3"), "ens_s2": ("s2_1e-3", "s2_3e-3"),
                   "ens_s3": ("s3_1e-3", "s3_3e-3"), "ens_s1_terminal": ("std1e-3_e67", "std3e-3_e67")},
        contrasts=[("ens_s1", "s1_3e-3"), ("ens_s1", "s1_1e-3"), ("ens_s2", "s2_3e-3"), ("ens_s2", "s2_1e-3"),
                   ("ens_s3", "s3_3e-3"), ("ens_s3", "s3_1e-3"), ("ens_s1_terminal", "std3e-3_e67"),
                   ("s1_3e-3", "s1_1e-3"), ("s2_3e-3", "s2_1e-3"), ("s3_3e-3", "s3_1e-3"),
                   ("s1_3e-3", "s2_3e-3"), ("s1_3e-3", "s3_3e-3"), ("s2_3e-3", "s3_3e-3"),
                   ("s1_1e-3", "s2_1e-3"), ("s1_1e-3", "s3_1e-3"), ("s2_1e-3", "s3_1e-3"),
                   ("std3e-3_e67", "s1_3e-3"), ("pbt_best_e66", "std1e-3_e67"),
                   ("pbtdecay_3000_e67", "std3e-3_e67")]),
    "800k": dict(
        models=[f"s{i}_{m}" for i in (1, 2, 3) for m in ("fixed", "pbt", "std100e-6", "std300e-6", "std30e-6")],
        ensembles={},
        contrasts=[(f"s{i}_pbt", f"s{i}_fixed") for i in (1, 2, 3)] +
                  [(f"s{i}_pbt", f"s{i}_std100e-6") for i in (1, 2, 3)] +
                  [(f"s{i}_fixed", f"s{i}_std100e-6") for i in (1, 2, 3)] +
                  [(f"s{a}_{m}", f"s{b}_{m}") for m in ("pbt", "fixed", "std100e-6")
                   for a, b in ((1, 2), (1, 3), (2, 3))]),
}
SENSITIVITY = [dict(models=["SH", "SL", "RH", "s1_pbt", "s1_fixed", "s1_3e-3", "s1_1e-3"],
                    contrasts=[("RH", "SH"), ("SH", "SL"), ("s1_pbt", "s1_fixed"), ("s1_3e-3", "s1_1e-3")])]


ENGINE = dict(engine="fast", workers=1)


def run(models, ensembles, contrasts, block, replicates, label):
    scores, labels, ids, mode = load_group(models)
    for name, members in ensembles.items():
        scores[name] = scorer.ensemble(*(scores[m] for m in members))
    out, point = resample.bootstrap(scores, labels, ids, contrasts, block_rows=block, replicates=replicates,
                                    engine=ENGINE["engine"], workers=ENGINE["workers"])
    out["group"], out["ensembles"] = label, {k: list(v) for k, v in ensembles.items()}
    out["row_identity"] = mode
    out["working_points"] = {k: {w: v for w, v in p.items() if w != "composite"} for k, p in point.items()}
    return out


def numerics():
    """Identical weights scored by two paths; archived counts vs bootstrap calibration."""
    res = dict(same_weights=[], phase1_in_training_vs_reinference=[])
    # Phase II: in-training BF16 stage-50 validation vs FP16 re-inference (same net_epoch-67 files).
    b3 = {("12345", "large", 3e-4): "S12345H", ("12345", "large", 1e-4): "S12345L",
          ("22345", "large", 3e-4): "SH", ("22345", "large", 1e-4): "SL"}
    m = "validation_total_reference_mistag_geomean_percent"
    cells = {}
    for r in csv.DictReader(open(PHASE2 / "published/studies/b3-seed12345/cells.csv")):
        if r["stage"] == "50":
            cells[("12345", r["pool"], float(r["start_lr"]))] = float(r[m])
    for r in csv.DictReader(open(PHASE2 / "published/studies/phase2-publication/b3-seed22345-readout/trajectories.csv")):
        if r["stage"] == "50":
            cells[("22345", r["stream"], float(r["starting_lr"]))] = float(r[m])
    for k, name in b3.items():
        s, y, _ = io.load(pred_path(name))
        res["same_weights"].append(dict(label=f"B3 {k[0]} {k[1]} {k[2]:g}", path_a="in-training validation (BF16)",
                                        a=cells[k], path_b="re-inference (FP16)",
                                        b=scorer.ModelScorer(s, y).evaluate()[0]["composite"]))
    # Phase I: the same checkpoint evaluated in two separate inference campaigns.
    for a, b in (("s1_1e-3", "std1e-3_e67"), ("s1_3e-3", "std3e-3_e62")):
        va = scorer.ModelScorer(*io.load(pred_path(a))[:2]).evaluate()[0]["composite"]
        vb = scorer.ModelScorer(*io.load(pred_path(b))[:2]).evaluate()[0]["composite"]
        res["same_weights"].append(dict(label=f"{a} vs {b} (same checkpoint file)", path_a=a, a=va, path_b=b, b=vb))
    # Phase I: logged in-training composite and counts vs re-inference, same epoch.
    for name, src in sources().items():
        ck = src["checkpoint"].split("/")
        run, member, epoch = ck[2], ck[3], int(ck[4].split("-")[1].split("_")[0])
        row = next((r for r in csv.DictReader(open(MAIN / "runs/pbt" / run / "metrics.csv"))
                    if r["trial"] == member and r.get("total_mistag_score") and int(r["generation"]) == epoch - 18), None)
        s, y, _ = io.load(pred_path(name))
        mist, cnt = scorer.ModelScorer(s, y).evaluate()
        res["phase1_in_training_vs_reinference"].append(dict(
            model=name, checkpoint=src["checkpoint"], in_training=float(row["total_mistag_score"]) if row else None,
            reinference=mist["composite"],
            counting_sd_relative_percent_archived=100 * counts.from_phase1_row(row) if row and counts.from_phase1_row(row) else None,
            counting_sd_relative_percent_reinference=100 * counts.composite_relative_sd(cnt.values())))
    for r in res["same_weights"]:
        r["relative_percent"] = 100 * (r["b"] / r["a"] - 1)
    for r in res["phase1_in_training_vs_reinference"]:
        r["relative_percent"] = None if r["in_training"] is None else 100 * (r["reinference"] / r["in_training"] - 1)
    return res


def synthesize():
    def load(name):
        p = OUT / f"{name}.json"
        return json.load(open(p)) if p.exists() else None
    sens = {int(p.stem.split("-")[1]): json.load(open(p)) for p in OUT.glob("sensitivity-*.json")}
    summary = dict(block_sensitivity={}, chosen_block=None, variance_components={}, contrasts={})
    for L, s in sorted(sens.items()):
        for c in s["contrasts"]:
            summary["block_sensitivity"].setdefault(f"{c['a']} - {c['b']}", {})[L] = c["relative_sd_percent"]
        for k, m in s["models"].items():
            summary["block_sensitivity"].setdefault(f"{k} (single)", {})[L] = m["relative_sd_percent"]
    cand = [L for L in (100, 1000, 10000) if L in sens]
    if cand:
        score = {L: sum(c["relative_sd_percent"] for c in sens[L]["contrasts"]) for L in cand}
        summary["chosen_block"] = max(score, key=score.get)
    for g in ("plateau", "8m", "800k"):
        d = load(g)
        if d:
            summary["contrasts"][g] = [dict(a=c["a"], b=c["b"], relative_percent=c["relative_percent"],
                                            relative_sd_percent=c["relative_sd_percent"],
                                            lo=c["relative_lo_percent"], hi=c["relative_hi_percent"])
                                       for c in d["contrasts"]]
            summary.setdefault("single_model_sd_percent", {})[g] = {
                k: m["relative_sd_percent"] for k, m in d["models"].items()}
    vc = summary["variance_components"]
    pe = {(c["a"], c["b"]): c for g in summary["contrasts"].values() for c in g}

    def rel(g, name):
        return 100 * load(g)["models"][name]["composite"]
    if load("8m"):
        for cell in ("3e-3", "1e-3"):
            names = [f"s{i}_{cell}" for i in (1, 2, 3)]
            vals = [rel("8m", n) for n in names]
            ev = np.mean([pe[(a, b)]["relative_sd_percent"] for a, b in
                          ((names[0], names[1]), (names[0], names[2]), (names[1], names[2]))])
            mean = np.mean(vals)
            vc[f"training_seed_8m_{cell}_incl_selected_epoch"] = components.training_sd_from_replicates(
                [100 * v / mean for v in vals], ev)
    if load("800k"):
        for m in ("pbt", "fixed", "std100e-6"):
            names = [f"s{i}_{m}" for i in (1, 2, 3)]
            vals = [rel("800k", n) for n in names]
            ev = np.mean([pe[(a, b)]["relative_sd_percent"] for a, b in
                          ((names[0], names[1]), (names[0], names[2]), (names[1], names[2]))])
            mean = np.mean(vals)
            vc[f"training_seed_800k_{m}_incl_selected_epoch"] = components.training_sd_from_replicates(
                [100 * v / mean for v in vals], ev)
    if load("plateau"):
        for lab, pairs in (("training_order_b3_large", [("RH", "SH"), ("RL", "SL")]),
                           ("training_panel_seed_b3_large", [("S12345H", "SH"), ("S12345L", "SL")])):
            d = [pe[p]["relative_percent"] for p in pairs]
            ev = float(np.mean([pe[p]["relative_sd_percent"] for p in pairs]))
            vc[lab] = components.training_sd(d, ev)
    num = load("numerics")
    if num:
        vc["numerics_same_weights"] = components.numerics(
            [(r["label"], r["a"], r["b"]) for r in num["same_weights"]])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["sensitivity", "plateau", "8m", "800k", "numerics", "synthesize"])
    ap.add_argument("--block", type=int)
    ap.add_argument("--replicates", type=int)
    ap.add_argument("--engine", choices=["fast", "canonical"], default="fast")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    ENGINE.update(engine=a.engine, workers=a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.group == "sensitivity":
        parts = [run(g["models"], {}, g["contrasts"], a.block, a.replicates or 1000, "sensitivity")
                 for g in SENSITIVITY]
        r = dict(parts[0], models={k: v for p in parts for k, v in p["models"].items()},
                 contrasts=[c for p in parts for c in p["contrasts"]],
                 row_identity=[p["row_identity"] for p in parts])
        (OUT / f"sensitivity-{a.block}.json").write_text(json.dumps(r, indent=1) + "\n")
    elif a.group in GROUPS:
        g = GROUPS[a.group]
        r = run(g["models"], g["ensembles"], g["contrasts"], a.block, a.replicates or 2000, a.group)
        (OUT / f"{a.group}.json").write_text(json.dumps(r, indent=1) + "\n")
    elif a.group == "numerics":
        (OUT / "numerics.json").write_text(json.dumps(numerics(), indent=1) + "\n")
    else:
        print(json.dumps(synthesize(), indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
