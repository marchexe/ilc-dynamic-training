#!/usr/bin/env python3
"""tailall: record (or check) every training file of the campaign: bytes and sha256 of each regular file, target of
each symlink, rows and w_is summary per file. Writes configs/prepared/tailall/data-manifest.json; the supervisor's
data gate checks bytes, sha256 and links before training.

    data_manifest.py [--data DIR] [--check]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "configs/prepared/tailall/data-manifest.json"
DATA = Path("/data/suehara/part/march-campaigns/tailall/data")
DATA_TS = Path("/data/suehara/part/march-campaigns/tailselect/data")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def entries(data):
    """Every parquet path the campaign uses: all of DATA (except draws) and, for arm T2, the tailselect T-<seed>
    directories with their link targets. Keys are absolute paths."""
    seeds = json.loads((ROOT / "configs/prepared/tailall/protocol.json").read_text())["seeds"]
    out = sorted(p for p in data.rglob("*.parquet"))
    for s in seeds:
        for p in sorted((DATA_TS / f"T-{s}").iterdir()):
            out.append(p)
            if p.is_symlink():
                out.append(Path(p.readlink()))
    return sorted(set(out))


def build(data):
    files, links, summary = {}, {}, {}
    for p in entries(data):
        k = str(p)
        if p.is_symlink():
            links[k] = str(p.readlink())
            continue
        f = pq.ParquetFile(p)
        w = pq.read_table(p, columns=["w_is"]).column("w_is").to_numpy()
        files[k] = dict(bytes=p.stat().st_size, sha256=sha256(p))
        summary[k] = dict(rows=f.metadata.num_rows, w_min=float(w.min()), w_max=float(w.max()),
                          w_mean=float(w.mean()), w_values=int(len(np.unique(w))))
    return dict(data=str(data), data_T2=str(DATA_TS), files=files, links=links, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    m = build(a.data)
    if a.check:
        ref = json.loads(OUT.read_text())
        bad = [k for k in set(ref["files"]) | set(m["files"]) if ref["files"].get(k) != m["files"].get(k)]
        bad += [k for k in set(ref["links"]) | set(m["links"]) if ref["links"].get(k) != m["links"].get(k)]
        print(json.dumps(dict(files=len(m["files"]), links=len(m["links"]), mismatches=sorted(bad)[:20])))
        sys.exit(1 if bad else 0)
    OUT.write_text(json.dumps(m, indent=1) + "\n")
    rows = {}
    for k, v in m["summary"].items():
        d = str(Path(k).parent)
        rows[d] = rows.get(d, 0) + v["rows"]
    print(json.dumps(dict(files=len(m["files"]), links=len(m["links"]), rows_per_dir=rows)))


if __name__ == "__main__":
    main()
