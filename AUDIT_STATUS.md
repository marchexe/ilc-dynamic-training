# Audit status • November 29, 2026 JST

Scientific and editorial audit against `d9a8174` on `main`. The supervisor-facing deliverables are the [report](docs/_extra/overview.html), [log](docs/_extra/log.html) and [one-row-per-trial table](published/results/report/trials.csv). The [final audit](audit/FINAL_AUDIT.md) indexes the evidence, scientific conclusions and residual uncertainties. The [handover](HANDOVER.md) describes the publication sources. All scientific checks used original archived results or CPU replays. The owner approved the final report for publication.

## Milestones

| Workstream | Status and retained evidence |
|---|---|
| Recovery | Complete. The tracked tree was clean at takeover. The three untracked files were Claude's prototype extractor, registry and browser checker. Recovered the common brief, lead brief and exploratory scripts from the supplied scratchpad. No completed independent auditor records were present. Read the existing handover. No project AGENTS.md or CLAUDE.md was present. |
| Provenance and compute | Complete. Reconstructed the prototype's 42 runs and 44 values from source. The revised registry contains 42 main manifests, seven technical manifests, two branches, 51 distinct Test endpoints and the separate Validation screens. Verified selection by role and matched archive and original member bytes for all 49 manifest selections. [Provenance ledger](audit/registry.md) |
| Early chronology and results | Complete. Recomputed every member/epoch Validation composite in the 21 early-trial manifests and checked Test, operating points, seeds, budgets, dates and claims. [Trials 1–17](audit/trials01-17.md) |
| Later trials and statistics | Complete. Replayed all 64 campaign inference records, four extra components and three probability means from predictions. Recomputed the 156 Validation pair observations, 14 original Test intervals and five sensitivity intervals. Documented the additional retrospective #18 grid interval. [Trials 18–33](audit/trials18-33.md) |
| Figures and supporting documents | Complete. Source-audited ten report figures, byte-rebuilt nine SVGs. Rebuilt 22 supporting PNGs, matched six original PNGs, compared 17 data/history files and checked all six experiment provenance hashes. The restored archival supplement is byte-identical to its historical copy. Reconciled historical and current documentation. [Report figures](audit/report-figures.md) · [Supporting figures](audit/supporting-figures.md) |
| Editorial and browser | Complete. An independent reader reviewed all five chapters and 33 log entries. Updated the #26 rationale, distinction between Validation selection and adaptive Test reuse, and the cost/epoch labels. Corrected a 390 px trial-summary overlap and isolated horizontal plot scrolling from the caption. Chromium passed at 1440, 1280, 1000 and 390 px with the published fonts and with offline fallback. Fresh-document links and actual clicks in both directions for all 33 trials passed at all four widths. The browser check produces 21 local review screenshots. |
| Build and regression | Complete. The strict Sphinx/Furo build and full-site link and anchor checks passed. Both HTML pages, two CSVs, both included tables and all nine SVGs reproduce from source. The default repository suite discovered 719 tests, passed 715 and skipped four. All three opt-in CPU integrations then passed on mounted data. The remaining test exercises the missing-Ray error and skipped because Ray is installed. |

Known evidence limits are recorded in the final audit. They include the missing original trial 7 fixture, the unrecovered pre-Test Validation-analysis file in trial 10, incomplete historical timing, absent IDs for early pair screens and the limits of conditional Test-sample intervals.

The latest provenance replay matched all model tensors in the seven ensembles and one control screened for trial 27. The pair audit also matched the 24 exploratory component paths to the evaluation logs and used component file hashes to deduplicate the 156 scored observations.

## Publication approval

The scientific audit is complete for the surviving records. The owner approved all seven editorial refinements and the final revision for publication.

## Final editorial review

The report now limits the constant-LR claims to the sampled grids and names the two methods compared at 8M. Chapter 3 distinguishes matched member-epochs from recorded GPU-hours. Chapter 5 gives the timing of the three-seed pooling rule, and Figure 10 identifies the two Validation screens without row IDs. The log attributes trial 7’s number to the historical fixture and limits trial 32’s conclusion to its single-seed, 15-epoch distillation test. The original measurements and protocol files are intact.

The working-tree review found no credential patterns, private contact details or generated caches among the files proposed for publication. The two HTML pages and downloadable tables use repository-relative and public links. The registry extractor derives the original checkout location from a frozen protocol and translates its paths to the current checkout. Replay commands below use the current checkout and normal tool entry points.

The regenerated pages passed the strict Sphinx build, numerical and link consistency checks, and the deterministic nine-SVG comparison. Chromium passed at all four widths with published fonts and offline fallback. The 21 local review screenshots were refreshed. All 33 trial dates, headline values and sample labels match the approved copy.

## Rendered evidence

The browser command below recreates 21 local review captures in `audit/screenshots/`, including both pages at 1440, 1280, 1000 and 390 px, all five chapters and opened supporting sections. The report uses Source Sans 3 and Source Serif 4. The log uses Lato and Source Serif 4.

## Exact resume and replay

Use the checked-out files in this workspace. Read the ledgers before retrying historical checks. The numerical checks used Python 3.10.12 and the versions in `requirements-lock.txt`, including Matplotlib 3.10.9, NumPy 2.2.6 and PyArrow 25.0.0. The registry can be validated offline on a copy of the repository. The extraction and the deeper numerical replays require the original local `runs/pbt`, `runs/eval`, `runs/branch` and checkpoint/data trees. These commands are read-only with respect to the scientific archives.

```bash
cd "$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES=''
export MPLCONFIGDIR=/tmp/march-mpl
.venv/bin/python scripts/reports/report_data.py --offline
.venv/bin/python scripts/reports/report_data.py
.venv/bin/python audit/check_early.py
.venv/bin/python audit/check_predictions.py
.venv/bin/python audit/check_late.py --predictions
.venv/bin/python audit/check_intervals.py
.venv/bin/python audit/check_intervals.py --ensemble
.venv/bin/python audit/check_intervals.py --sensitivity
.venv/bin/python audit/check_supporting_figures.py
```

To rebuild the pages from the tracked inputs and verify them against a fresh local site, run the following. The audit used Sphinx 8.2.3, Furo 2025.12.19, Playwright 1.65.2 and Chromium 159.0.8154.6. Run `sphinx-build` from an environment with `docs/requirements.txt`, and the final `python` command from a Playwright environment with its matching Chromium installed. The browser needs a loopback listener, browser subprocesses and native clipboard permissions. The optional web-font check also needs access to Google's font servers. Omitting `--web-fonts` exercises the offline fallback.

```bash
cd "$(git rev-parse --show-toplevel)"
export MPLCONFIGDIR=/tmp/march-mpl
.venv/bin/python scripts/reports/publication_figures.py
.venv/bin/python scripts/reports/build_report.py
.venv/bin/python scripts/reports/build_log.py
.venv/bin/python scripts/reports/export_report_trials.py
sphinx-build -E -n -W --keep-going -q -b html docs docs/_build/scientific-audit
.venv/bin/python scripts/reports/check_report.py --html docs/_build/scientific-audit --originals --figures
python scripts/reports/check_report_browser.py \
  --html docs/_build/scientific-audit --shots audit/screenshots --web-fonts
```

The extraction check compares the JSON in memory. If original records intentionally change, `report_data.py --refresh` writes the registry and `publication_figures.py --refresh` refreshes the trajectory/figure data and renders the SVGs. For a change in the loss series or supporting plots, use the exact plot-specific export commands in [the supporting-figure check](audit/check_supporting_figures.py).

The broader repository tests need local sockets for the ROOT reader's asynchronous worker, sufficient disk space for the Stage 2A preflight (10 GiB), and the mounted sources for the opt-in integrations. On this host the project volume has the required space.

```bash
cd "$(git rev-parse --show-toplevel)"
mkdir -p logs
audit_tmp=$(mktemp -d "$PWD/logs/scientific-audit-XXXXXXXX")
export TMPDIR="$audit_tmp" MPLCONFIGDIR=/tmp/march-mpl CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m unittest discover -s tests -t .
STAGE2B_CPU_INTEGRATION=1 .venv/bin/python -m unittest \
  tests.test_stage2b_cpu_integration tests.test_full_state_weaver_integration
```

Open `docs/_build/scientific-audit/overview.html` and `log.html` for the locally linked version. No production action is necessary for review.
