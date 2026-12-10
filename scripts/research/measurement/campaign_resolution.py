#!/usr/bin/env python3
"""Prospective resolution for budget-extension-8m from existing Validation predictions (proxy contrast).

The future primary contrast is S100 vs E2T (single model vs two-model ensemble). Its closest existing proxy is
the selected two-model ensemble vs its 3e-3 member (ens_s vs s_3e-3), and the terminal pair for seed 12345.
For 1, 2 and 3 seeds this computes the event SD of the mean log-ratio contrast on shared replicate weights
(L = 1000, B = 2000): how far the event term shrinks when seeds are averaged on the same rows.
Writes audit/measurement-20261203/campaign-resolution.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from measurement import apply_existing as ax, decision, resample, scorer  # noqa: E402

names = ["s1_1e-3", "s1_3e-3", "s2_1e-3", "s2_3e-3", "s3_1e-3", "s3_3e-3", "std1e-3_e67", "std3e-3_e67"]
scores, labels, ids, _ = ax.load_group(names)
models = dict(scores)
for i in (1, 2, 3):
    models[f"ens_s{i}"] = scorer.ensemble(scores[f"s{i}_1e-3"], scores[f"s{i}_3e-3"])
models["ens_t1"] = scorer.ensemble(scores["std1e-3_e67"], scores["std3e-3_e67"])
point, reps = resample.replicate_composites(models, labels, ids, 1000, 2000, 20261203, "fast", 8)
lr = {i: 100 * np.log(reps[f"s{i}_3e-3"] / reps[f"ens_s{i}"]) for i in (1, 2, 3)}
out = dict(block_rows=1000, replicates=2000, proxy="single (3e-3 member) vs two-model ensemble, selected endpoints",
           per_seed_event_sd={str(i): float(np.std(lr[i], ddof=1)) for i in (1, 2, 3)},
           terminal_seed12345_event_sd=float(np.std(100 * np.log(reps["std3e-3_e67"] / reps["ens_t1"]), ddof=1)),
           mean_over_seeds_event_sd={str(n): float(np.std(np.mean([lr[i] for i in range(1, n + 1)], 0), ddof=1))
                                     for n in (1, 2, 3)},
           between_seed_event_correlation=float(np.corrcoef(lr[1], lr[2])[0, 1]))
sigma_t = 0.746  # net-of-event 8M training-seed SD per run (summary.json, 3e-3 cell, k = 3, upper of the two cells)
rows = {}
for n in (2, 3):
    se_event = out["mean_over_seeds_event_sd"][str(n)]
    for label, sc in (("net_of_event_training", np.sqrt(2) * sigma_t), ("conservative_raw_spread", np.sqrt(2) * 1.13)):
        se = float(np.sqrt(se_event ** 2 + sc ** 2 / n))
        rows[f"{n}_seeds_{label}"] = dict(se=se, mde_alpha05_power80=decision.minimal_detectable_effect(se),
                                          equivalence_at_1pct_reachable=decision.equivalence_power_ok(se, 1.0))
out["resolution"] = rows
need = 1.0 / 1.645
out["note"] = (f"Equivalence at +-1% needs SE <= {need:.2f}%. The event fluctuations of this contrast are nearly "
               "independent between seeds (correlation above), so its event term shrinks about as 1/sqrt(n_seeds); "
               "more evaluation events shrink it as well (about 1/sqrt(N_events)).")
(ROOT / "audit/measurement-20261203/campaign-resolution.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
