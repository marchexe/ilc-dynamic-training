#!/usr/bin/env python3
"""Write the TailSelect evidence tables (CSV) from the published summaries; no other input.

    python3 scripts/publish/export_tailselect_tables.py

Outputs in published/results/tailselect/: contrasts.csv (one row per registered contrast) and
per_seed.csv (one row per contrast and seed). Values are copied, not recomputed.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "published/results/tailselect"


def main():
    rows, seeds = [], []
    for campaign in ("tailselect", "tailall"):
        s = json.loads((OUT / f"{campaign}_summary.json").read_text())
        reg = s["registration"]
        for role in ("primary", "secondary"):
            for name, c in s[role].items():
                lo, hi = c["interval"]
                rows.append(dict(campaign=campaign, contrast=name, role=role, estimate_log_percent=c["estimate_log_percent"],
                                 se=c["se"], event_se=c["event_se"], interval_low=lo, interval_high=hi,
                                 interval_definition=c["interval_definition"], margin_log_percent=c["margin_log_percent"],
                                 outcome=c["outcome"], seeds=len(s["seeds"]), evaluation_rows=s["evaluation_rows"],
                                 protocol_sha256=reg["protocol_sha256"],
                                 protocol_file=f"configs/prepared/{campaign}/protocol.json"))
                for seed, v in sorted(c["per_seed_log_percent"].items()):
                    seeds.append(dict(campaign=campaign, contrast=name, seed=seed, log_percent=v))
    for name, data in (("contrasts.csv", rows), ("per_seed.csv", seeds)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        print(f"{OUT / name}: {len(data)} rows")


if __name__ == "__main__":
    main()
