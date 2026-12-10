#!/usr/bin/env python3
"""tailselect inference (configs/prepared/tailselect/protocol.json; copied unchanged from tail_campaign/infer.py except RUNS): one checkpoint on one block, campaign environment.

The archived Weaver FP16 deterministic test command (the cycle-3/Track B template) with: the campaign Weaver
(frozen clone's .venv), the frozen clone's tailcampaign_part.py (all options off; identical to the pretrained
network in eval mode, tested), the clone's data config, staged block files (E, M, H0) or the original
Validation (1M) files (V), and this job's checkpoint, outputs and GPU.

    infer.py --run B-71345 --epoch 67 --block M --gpu 0 [--stage-root /tmp/march-tc1/blocks] [--out-root DIR]
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
from gpuid import pin as gpu_pin  # noqa: E402  (operational revision 1: GPU UUID pinning)

CODE = Path(__file__).resolve().parents[3]
TEMPLATE = Path("/data/suehara/part/march/runs/eval/ensemble_seed22345_v1/sel1m/s1_1e-3/done.json")
RUNS = Path("/data/suehara/part/march/research-worktrees/phase2/runs/tailselect")
MEMBER = "flat_decay_100e-6"
FLAV = ("bb", "cc", "dd")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def foreign_users(gpu):
    """Users other than us with a compute process on this GPU (cluster rule: never share a GPU in use)."""
    q = lambda *a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader"], capture_output=True, text=True).stdout  # noqa: E731
    uuid = q("-i", str(gpu), "--query-gpu=uuid").strip()
    users = set()
    for line in q("--query-compute-apps=pid,gpu_uuid").splitlines():
        pid, u = [x.strip() for x in line.split(",")]
        if u == uuid:
            r = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if r and r != os.environ.get("USER", "march"):
                users.add(r)
    return users


def checkpoint(runs, run, epoch):
    return runs / run / MEMBER / f"net_epoch-{epoch}_state.pt"


def command(state, d, gpu, block, stage_root):
    cmd = list(json.loads(TEMPLATE.read_text())["command"])
    i, k = cmd.index("--data-test") + 1, cmd.index("--data-config")
    if block == "V":
        assert all(f.endswith("_sel1m_tail.parquet") for f in cmd[i:k])
    else:
        files = [str(Path(stage_root) / block / f"ml_flavtag_6cat_{f}_{block}.parquet") for f in FLAV]
        assert all(Path(f).exists() and Path(f).with_suffix(".ok").exists() for f in files), files
        cmd[i:k] = files
    cmd[0] = str(CODE / ".venv/bin/weaver")
    for flag, value in (("--data-config", str(CODE / "checkpoints/pretrained/ilc_nnqq_sgvnew_3cat_cut/data_config.auto.yaml")),
                        ("--network-config", str(CODE / "networks/tailcampaign_part.py")),
                        ("--model-prefix", str(state)), ("--log-file", str(d / "evaluation.log")),
                        ("--predict-output", str(d / "predictions.parquet")), ("--gpus", str(gpu)),
                        ("--predict-gpus", str(gpu))):  # gpu = "0": device 0 of the UUID-pinned environment
        cmd[cmd.index(flag) + 1] = value
    assert cmd[cmd.index("--amp-dtype") + 1] == "fp16" and "--deterministic" in cmd and "--save-prediction-row-ids" in cmd
    assert "--network-option" not in cmd
    return cmd


def run_job(run, epoch, block, gpu, stage_root, out_root=RUNS, runs=RUNS, state=None):
    d = out_root / "inference" / run / f"{block}_e{epoch}"
    if (d / "done.json").exists() and json.loads((d / "done.json").read_text())["exit"] == 0:
        return 0
    if (fu := foreign_users(gpu)):
        raise SystemExit(f"GPU {gpu} in use by another user: {sorted(fu)}")
    state = Path(state) if state else checkpoint(runs, run, epoch)
    if not state.exists():
        raise SystemExit(f"missing checkpoint {state}")
    d.mkdir(parents=True, exist_ok=True)
    env, dev, info = gpu_pin(gpu)  # gpu: nvidia-smi index or UUID, resolved on this node
    cmd = command(state, d, dev, block, stage_root)
    t0 = time.time()
    with open(d / "console.log", "w") as c:
        code = subprocess.run(cmd, cwd=CODE, stdout=c, stderr=subprocess.STDOUT, env=env).returncode
    rec = dict(run=run, epoch=epoch, block=block, state=str(state), sha256=sha256(state), gpu=str(gpu), gpu_uuid=info["uuid"],
               host=socket.gethostname(), exit=code, wall_seconds=round(time.time() - t0, 1), command=cmd)
    (d / "done.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("run", "epoch", "block", "exit", "wall_seconds")}), flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--block", choices=["E", "M", "H0", "V"], required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--stage-root", default="/tmp/march-tc1/blocks")
    ap.add_argument("--out-root", type=Path, default=RUNS)
    ap.add_argument("--state", help="explicit checkpoint (preflight only)")
    a = ap.parse_args()
    raise SystemExit(run_job(a.run, a.epoch, a.block, a.gpu, a.stage_root, a.out_root, state=a.state))


if __name__ == "__main__":
    main()
