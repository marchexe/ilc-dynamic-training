#!/usr/bin/env python3
"""Descriptive reinterpretation of the 14 seed-42345 composite contrasts with borrowed noise scales.

This does NOT change the registered readout (audit/short-budget-42345/readout.json), whose criterion failed.
No predictions were saved for seed 42345, so paired event uncertainty cannot be computed for these runs. Two
borrowed scales from audit/measurement-20261203/summary.json are applied instead:

* event-only: the median paired event SD of the B3 large-pool contrasts between close models (RH-SH and,
  when present, RL-SL); this is a lower bound because it ignores training variability between arms;
* event + training: adds 2 * sigma^2 for the B3 training-order component (same pool, same seed, different
  order), when the summary reports it; otherwise the row says "unavailable" rather than assuming a value.

The single-model counting SD of each composite is also given (delta method from the archived mistags and
333,333 background jets per flavour): an unpaired lower bound on each value, not on the contrast.
Writes audit/measurement-20261203/reinterpret-42345.json.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from measurement import decision  # noqa: E402

OUT = ROOT / "audit" / "measurement-20261203"
N_BKG = 333_333
WP = ["bc_mistag_eff_0.80", "bc_mistag_eff_0.90", "bd_mistag_eff_0.80", "bd_mistag_eff_0.90",
      "cb_mistag_eff_0.50", "cb_mistag_eff_0.80", "cd_mistag_eff_0.50", "cd_mistag_eff_0.80"]


def counting_sd_percent(row):
    terms = []
    for wp in WP:
        p = float(row[f"validation_{wp}_percent"]) / 100
        passed = max(p * N_BKG, 1.0)
        terms.append((1 - p) / passed)
    return 100 * math.sqrt(sum(terms) / 64)


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    readout = json.loads((ROOT / "audit/short-budget-42345/readout.json").read_text())
    b3 = {(c["a"], c["b"]): c for c in summary["contrasts"].get("plateau", [])}
    event = sorted(b3[p]["relative_sd_percent"] for p in (("RH", "SH"), ("RL", "SL")) if p in b3)
    event_sd = event[len(event) // 2] if event else None
    order = summary["variance_components"].get("training_order_b3_large", {})
    sigma = order.get("estimate") if isinstance(order, dict) else None
    import csv
    curves = {(r["arm"], int(r["stage"])): r for r in csv.DictReader(open(ROOT / "audit/short-budget-42345/learning-curves.csv"))}
    rows = []
    for c in readout["contrasts"]:
        if c["metric"] != "validation_total_reference_mistag_geomean_percent":
            continue
        est = c["delta_relative_percent"]
        row = dict(stage=c["stage"], comparator=c["comparator"], hl_minus_comparator_relative_percent=est)
        hl = curves.get(("HL", c["stage"]))
        if hl:
            row["hl_counting_sd_percent"] = counting_sd_percent(hl)
        if event_sd:
            row["event_only"] = decision.classify(est, event_sd, 1.0)["outcome"]
            row["event_only_z"] = est / event_sd
        if event_sd and sigma is not None:
            se = math.sqrt(event_sd ** 2 + 2 * sigma ** 2)
            row["event_plus_training"] = decision.classify(est, se, 1.0)["outcome"]
            row["event_plus_training_se"] = se
        else:
            row["event_plus_training"] = "unavailable"
        rows.append(row)
    out = dict(note="descriptive; the registered criterion and its failure stand unchanged",
               borrowed_event_sd_percent=event_sd, borrowed_training_order_sd_percent=sigma,
               margin_percent_for_illustration=1.0, contrasts=rows)
    (OUT / "reinterpret-42345.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    tally = {}
    for r in rows:
        tally[r.get("event_plus_training")] = tally.get(r.get("event_plus_training"), 0) + 1
    print(json.dumps(dict(n=len(rows), event_sd=event_sd, sigma=sigma, outcomes=tally), default=float))


if __name__ == "__main__":
    main()
