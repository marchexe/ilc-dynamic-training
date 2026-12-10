#!/usr/bin/env python3
"""tailall verifier (ported from the verified tailselect verifier; changed: the readout module it imports and the arm directories): recomputes the registered decision rule from readout/result.json and checks the
inputs every number came from. Prints one verdict under 2 KB and writes it to readout/verify.json.

    verify.py [--root RUNS]
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "scripts/research/tailall"))
import readout as R  # noqa: E402

ALLOWED_INPUT = ("/tmp/march-tc1/blocks/", "_sel1m_tail.parquet")


def verify(root):
    prot = R.protocol()
    checks, notes = {}, []
    res_path = root / "readout" / "result.json"
    if not res_path.exists():
        return dict(verdict="FAIL", reason="no result.json")
    res = json.loads(res_path.read_text())
    # FREEZE.sha256 paths are relative to the repository root (make_freeze.sh); fixed 2026-12-04 (was cwd=CAMPAIGN)
    checks["freeze"] = subprocess.run(["sha256sum", "--quiet", "-c", str(R.CAMPAIGN / "FREEZE.sha256")],
                                      cwd=R.CODE, capture_output=True).returncode == 0
    checks["all_runs"] = not res["runs_missing"]
    # pre-dispatch review Low 5: the tailselect inputs of the descriptive contrasts and the build inputs are pinned
    import hashlib
    pins = dict(prot["data"]["descriptive_inputs_sha256"], **prot["data"]["build_inputs_sha256"])
    checks["pinned_inputs"] = all(Path(k).is_file() and hashlib.sha256(Path(k).read_bytes()).hexdigest() == h
                                  for k, h in pins.items())
    checks["epochs_registered"] = all(e in prot["checkpoint_selection"]["epochs"] for e in res["selected_epochs"].values())
    sel_ok = True
    for r, e in res["selected_epochs"].items():
        s = json.loads((root / "inference" / r / "selection.json").read_text())
        sel_ok &= R.select_epoch({int(k): v for k, v in s["composites"].items()}) == e
    checks["selection_rule"] = sel_ok
    checks["E_rows"] = res["E_rows"] == 6_000_000 and all(v == 2_000_000 for v in res["E_label_counts"].values())
    inputs_ok, n_jobs = True, 0
    for done in (root / "inference").glob("*/*/done.json"):
        cmd = json.loads(done.read_text())["command"]
        files = cmd[cmd.index("--data-test") + 1:cmd.index("--data-config")]
        inputs_ok &= all(any(a in f for a in ALLOWED_INPUT) for f in files) and json.loads(done.read_text())["exit"] == 0
        n_jobs += 1
    checks["inputs_E_M_H0_V_only"] = inputs_ok
    # amended 2026-12-04 after the independent review (S2): recompute everything from the stored composites; trust no
    # stored p-value, SD, Holm flag, level or contrast set
    checks["contrast_set_matches_protocol"] = (
        sorted(res["primary"]) == sorted(prot["primary"]["contrasts"]) == sorted(f"{a}-{b}" for a, b in R.CONTRASTS)
        and sorted(res["secondary"]["contrasts"]) == sorted(prot["secondary_contrasts"]["contrasts"])
        == sorted(f"{a}-{b}" for a, b in R.SECONDARY_CONTRASTS))
    margin = prot["primary"]["margin_log_percent"]
    comp = res["secondary"]["E_composite"]
    ok1, summary = family_ok(prot, res["primary"], prot["primary"]["contrasts"], comp, margin)
    ok2, summary2 = family_ok(prot, res["secondary"]["contrasts"], prot["secondary_contrasts"]["contrasts"], comp, margin)
    checks["decision_rule_recomputed"] = ok1 and ok2
    checks["runs_as_registered"], run_notes = runs_ok(root, res["runs_complete"])
    notes += run_notes
    level = 1 - R.ALPHA / len(prot["primary"]["contrasts"])
    ok = all(checks.values())
    if not checks["all_runs"]:
        notes.append(f"reduced design: missing {res['runs_missing']}")
    return dict(verdict="PASS" if ok else ("REDUCED" if all(v for k, v in checks.items() if k != "all_runs") else "FAIL"),
                checks=checks, inference_jobs=n_jobs, E_nature="unseen rows of the same generated samples; not verified independent events", primary=summary, secondary=summary2, margin_log_percent=margin,
                level=round(level, 4), notes=notes, result_sha256=R_sha(res_path))


def family_ok(prot, stored, contrasts, comp, margin):
    """Recompute one contrast family from the stored composites; trust no stored p-value, SD, Holm flag or level."""
    level = 1 - R.ALPHA / len(contrasts)
    rule_ok, summary, ps, rec = True, {}, {}, {}
    for k in contrasts:
        v = stored.get(k, {})
        a, b = k.split("-")
        slots = [s for s in prot["seeds"] if f"{a}-{s}" in comp and f"{b}-{s}" in comp]
        if not slots:
            rule_ok &= "decision" not in v
            summary[k] = "not estimable"
            continue
        if "event_se" not in v or "decision" not in v:
            rule_ok = False
            summary[k] = "missing from result"
            continue
        d = [100 * math.log(comp[f"{a}-{s}"] / comp[f"{b}-{s}"]) for s in slots]
        n = len(d)
        est = sum(d) / n
        emp = (sum((x - est) ** 2 for x in d) / (n - 1)) ** 0.5 if n > 1 else 0.0
        sig_c = max(math.sqrt(2) * R.TRAIN_SD_FLOOR, emp)
        se = math.sqrt(v["event_se"] ** 2 + sig_c ** 2 / n)
        p = 2 * (1 - R.Z.cdf(abs(est) / se))
        ps[k] = p
        rec[k] = (est, se, n)
        rule_ok &= (v.get("slots") == slots and all(abs(x - y) < 1e-9 for x, y in zip(d, v["per_slot_log_percent"]))
                    and abs(est - v["estimate_log_percent"]) < 1e-9 and abs(se - v["se"]) < 1e-9
                    and abs(p - v["p_two_sided"]) < 1e-12 and abs(v["decision"]["level"] - level) < 1e-12
                    and (v["training_sd_empirical"] is None or abs(emp - v["training_sd_empirical"]) < 1e-9))
    holm = R.holm(ps)
    for k, (est, se, n) in rec.items():
        v = stored[k]
        out = R.decision.classify(est, se, margin, level)["outcome"]
        rule_ok &= out == v["decision"]["outcome"] and holm[k] == v["holm_reject_zero"]
        summary[k] = dict(est=round(est, 2), se=round(se, 2), n=n, holm=holm[k], outcome=out)
    return rule_ok, summary


def runs_ok(root, runs):
    """Accounting (pre-dispatch review finding 6): each run used its registered dataset directory, the registered data
    config and samples_per_epoch, and every generation trained exactly samples_per_epoch rows."""
    import hashlib
    import re
    import yaml
    prot = R.protocol()
    want_spe = prot["base"]["samples_per_epoch"]
    dc_sha = hashlib.sha256((R.CODE / prot["base"]["data_config"]).read_bytes()).hexdigest()
    ok, notes = True, []
    for r in runs:
        arm, seed = r.split("-")
        if not (root / r / "resolved_config.yaml").exists():
            ok = False
            notes.append(f"{r}: no resolved_config.yaml")
            continue
        cfg = yaml.safe_load((root / r / "resolved_config.yaml").read_text())
        sh = cfg["shared"]
        want_ds = prot["data"]["arm_dirs"][arm].format(seed=seed)  # T2: the tailselect T-<seed> directory
        dc = Path(sh["data_config"])
        dc = dc if dc.is_absolute() else R.CODE / dc
        this = (sh["dataset"].rstrip("/") == want_ds and sh["samples_per_epoch"] == want_spe and dc.exists()
                and hashlib.sha256(dc.read_bytes()).hexdigest() == dc_sha)
        gens = sorted(g for g in (root / r / "logs" / R.MEMBER).glob("generation-*.log") if re.fullmatch(r"generation-\d+\.log", g.name))
        trained = []
        for g in gens:
            text = g.read_text(errors="replace")
            m = re.search(r"Epoch #\d+ training.*?Processed (\d+) entries", text, re.S)
            trained.append(int(m.group(1)) if m else None)
        complete = [x for x in trained if x is not None]
        this &= len(complete) >= 50 and all(x == want_spe for x in complete)
        # exposure gate (pre-dispatch review, Medium 2): Weaver's per-generation training audit; repeated rows within a
        # generation above 0.3 % mean up-sampling (a single up-sampled fetch gives about 0.5 %) (copied rows), which the "Processed" count alone does not reveal
        audits = sorted((root / r / "logs" / R.MEMBER).glob("generation-*.log.train.*.audit.json"))
        rep = [json.loads(x.read_text())["consumed"] for x in audits]
        this &= len(rep) >= 50 and all(c["repeated_ids"] <= 0.003 * c["count"] for c in rep)  # one up-sampled fetch: ~0.5 %
        worst = max((c["repeated_ids"] for c in rep), default=None)
        if worst is not None and worst > 0.003 * want_spe:
            notes.append(f"{r}: up to {worst} repeated rows in one generation")
        if not this:
            notes.append(f"{r}: dataset/config/steps mismatch ({len(complete)} generations logged)")
        ok &= this
    return ok, notes[:5]


def R_sha(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=R.RUNS)
    a = ap.parse_args()
    v = verify(a.root)
    text = json.dumps(v, separators=(",", ":"))
    assert len(text) < 2048, len(text)
    if (a.root / "readout").exists():
        (a.root / "readout" / "verify.json").write_text(text + "\n")
    print(text)
    sys.exit(0 if v["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
