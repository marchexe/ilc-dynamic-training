"""Rebuild results figures and compare their sources and bytes with the public copies.

Run from the repository with .venv/bin/python audit/check_supporting_figures.py.
The six archived experiment PNGs are compared with the original run output.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "published"
RUN = ROOT / "runs/pbt"
SCRIPTS = ROOT / "scripts"
FIXED = RUN / "foundation_fixed_lr_50epochs_20260916"
CONT = RUN / "fixed_lr_continuation_20260917_lr_14e-6"
PBT = RUN / "windowed_pbt_v2"
CADENCE = RUN / "cadenced_pbt_v1_50epochs"


def check(directory):
    verified = set()

    def same(source, publication):
        if source.read_bytes() != publication.read_bytes():
            raise ValueError(f"Publication differs from original or regenerated file: {publication}")
        verified.add(publication.resolve())

    def run(*args):
        env = dict(os.environ, MPLCONFIGDIR=str(directory / "mpl"), PYTHONPATH=str(SCRIPTS))
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True,
                       stdout=subprocess.DEVNULL)

    for name, target in (("export_results_summary.py", PUB / "results"),
                         ("export_large_dataset_results.py", PUB / "results/large_dataset")):
        temp = directory / name
        run(SCRIPTS / "publish" / name, "--output", temp)
        for file in sorted(temp.rglob("*")):
            if file.is_file():
                same(file, target / file.relative_to(temp))

    sel = PUB / "results/sel1m"
    run(SCRIPTS / "reports/plot_train8m_followups.py", "--output", directory / "followups")
    for file in sorted((directory / "followups").rglob("*")):
        if file.is_file():
            same(file, sel / file.relative_to(directory / "followups"))

    for method, generated, published in (
        ("sel1m_gain", "10_sel1m_gain.png", "gain_over_standard_part.png"),
        ("sel1m_working_points", "11_sel1m_working_points.png", "working_points.png"),
        ("train8m_trajectories", "12_train8m_trajectories.png", "train8m_trajectories.png"),
    ):
        run("-c", f"import sys; from reports.plot_lr_level_followups import {method}; "
                  f"{method}(sys.argv[1])", directory)
        same(directory / generated, sel / "figures" / published)

    for horizon, adaptive, control in ((50, PBT, FIXED), (100, RUN / "windowed_pbt_v2_100epochs", CONT)):
        temp = directory / f"pbt{horizon}"
        target = PUB / f"experiments/pbt-v2-{horizon}/plots"
        args = ["--baseline-prefix", FIXED] if horizon == 100 else []
        run(SCRIPTS / "reports/plot_pbt_presentation.py", adaptive, "--baseline", control,
            "--baseline-member", "lr_14e-6", "--output-dir", temp, *args)
        for name in ("01_performance_progression.png", "02_learning_rate_evolution.png"):
            same(temp / name, target / name)

        temp = directory / f"fixed{horizon}.png"
        target = PUB / f"experiments/fixed-lr-{horizon}/plots"
        args = [RUN / "fixed_lr_continuation_20260917_lr_8_5e-6", "--prefix-run", FIXED] if horizon == 100 else []
        run(SCRIPTS / "reports/plot_fixed_lr_performance.py", control, *args, "--output", temp)
        same(temp, target / "fixed_lr_performance_comparison.png")
        for name in ("mistag_score_evolution.png", "report/physics_performance.png"):
            same(control / "plots" / name, target / name)

    temp = directory / "cadence"
    (temp / "plots").mkdir(parents=True)
    run("-c", "import json, sys; from pathlib import Path; from publish.cadenced_pbt_v1 import build; "
              "a,b=map(Path,sys.argv[1:]); build(a,b,json.loads((a/'manifest.json').read_text()))", CADENCE, temp)
    target = PUB / "experiments/cadenced-pbt-v1-50"
    for file in (temp / "plots").glob("*.png"):
        same(file, target / "plots" / file.name)
    for name in ("physics_performance.png", "background_efficiency_curves.png"):
        same(CADENCE / "plots" / name, target / "plots" / name)
    for name in ("decision_history.csv", "lr_history.csv"):
        same(temp / name, target / name)
    same(temp / "exploit_history.csv", target / "public/exploit_history.csv")

    docs = ROOT / "docs"
    temp = directory / "interim"
    run(SCRIPTS / "reports/plot_pbt_interim_milestone.py", "--output", temp)
    for file in temp.iterdir():
        same(file, docs / "_static/results" / file.name)

    linked = set()
    downloads = set()
    for doc in sorted(docs.rglob("*.rst")):
        if "_build" in doc.relative_to(docs).parts:
            continue
        source = doc.read_text()
        downloads.update((doc.parent / path).resolve() for path in
                         re.findall(r":download:`[^<`]*<([^>]+\.png)>`", source))

        linked.update((doc.parent / path).resolve() for path in
                      re.findall(r"^\s*\.\. (?:figure|image):: (\S+\.png)\s*$", source, re.M))
        if doc.parent.name == "experiments":
            slug = doc.stem
            provenance = PUB / f"experiments/{slug}/public/provenance.json"
            if not provenance.is_file():
                provenance = PUB / f"experiments/{slug}/provenance.json"
            record = json.loads(provenance.read_text())
            kind = "manifest" if record["manifest_sha256"] else "summary"
            raw = ROOT / record["source_run"] / f"{kind}.json"
            assert hashlib.sha256(raw.read_bytes()).hexdigest() == record[kind + "_sha256"]
    images = {p for p in verified if p.suffix == ".png"}
    assert images == linked | downloads, images.symmetric_difference(linked | downloads)
    print(f"PASS: {len(linked)} displayed PNGs across all Sphinx sources, "
          f"{len(downloads - linked)} additional PNG(s) for download, {len(verified - images)} data or history files; "
          "all six experiment provenance hashes verified.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="ilc-supporting-figures-") as directory:
        check(Path(directory))
