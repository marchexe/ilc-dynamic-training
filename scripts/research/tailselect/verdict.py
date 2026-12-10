#!/usr/bin/env python3
"""Compact (< 2 KB) read-only verdict of the tailselect campaign for the research coordinator's digest.

Reads only receipts the frozen supervisor, readout.py and verify.py write under runs/tailselect/; computes nothing
statistical (the registered numbers come from readout.py, the integrity verdict from verify.py)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "runs/tailselect"


def load(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def decided(v):
    if not v or "decision" not in v:
        return dict(status=(v or {}).get("status", "absent"))
    return dict(estimate_log_percent=round(v["estimate_log_percent"], 3), se=round(v["se"], 3),
                slots=len(v["slots"]), holm_reject_zero=v["holm_reject_zero"], outcome=v["decision"]["outcome"])


def main():
    camp = load(OUT / "campaign-status.json") or {}
    v = dict(campaign_state=camp.get("state"), campaign_reason=camp.get("reason"), slots={})
    for d in sorted(OUT.glob("slot-*/status.json")):
        if not d.parent.name[5:].isdigit():  # skip set-aside directories such as slot-91345.aborted-*
            continue
        st = load(d) or {}
        v["slots"][str(st.get("seed", d.parent.name))] = dict(
            node=st.get("node"), state=st.get("state"),
            arms={a: x.get("state") for a, x in (st.get("arms") or {}).items()})
    ver = load(OUT / "readout" / "verify.json")
    if ver:
        v["verify"] = ver.get("verdict")
    res = load(OUT / "readout" / "result.json")
    if res:
        v["primary"] = {k: decided(x) for k, x in res["primary"].items()}
        v["secondary"] = {k: decided(x) for k, x in res["secondary"]["contrasts"].items()}
    text = json.dumps(v, default=float, separators=(",", ":"))
    if len(text) > 2000:
        v["slots"] = {k: s["state"] for k, s in v["slots"].items()}
        text = json.dumps(v, default=float, separators=(",", ":"))
    print(text)


if __name__ == "__main__":
    main()
