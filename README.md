# Fine-Tuning a Particle Transformer for ILC Jet-Flavour Tagging

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://marchexe.github.io/ilc-dynamic-training/)
[![Checks](https://github.com/marchexe/ilc-dynamic-training/actions/workflows/checks.yml/badge.svg)](https://github.com/marchexe/ilc-dynamic-training/actions/workflows/checks.yml)

A pretrained Particle Transformer (ParT) separates b, c and light-quark jets in simulated ILC
events. This repository holds the code, configurations, records and documentation of two
research directions that fine-tune that model to lower the background mistag at fixed signal
efficiency. Full documentation: <https://marchexe.github.io/ilc-dynamic-training/>.

## Two research directions

| | **TailSelect** (current) | **Adaptive learning rates, Phase I** (archive) |
|---|---|---|
| Question | Which extra training jets lower the mistag at equal compute? | Does Population Based Training (PBT) of the learning rate beat standard training? |
| Period | December 2026 | July–November 2026 |
| Status | Registered comparisons verified; further comparisons under review | Complete, kept as an archive |
| Pages | [TailSelect page](https://marchexe.github.io/ilc-dynamic-training/tailselect.html) | [PBT summary](https://marchexe.github.io/ilc-dynamic-training/pbt.html) · [Progress report, July–November 2026](https://marchexe.github.io/ilc-dynamic-training/overview.html) · [Results](https://marchexe.github.io/ilc-dynamic-training/results.html) · [Experiment log](https://marchexe.github.io/ilc-dynamic-training/log.html) |

### TailSelect

TailSelect adds 200,000 unused *tail* jets per flavour: background jets that the starting model
scores close to the working-point cuts. Weights keep the expected training mixture and the
compute the same as when adding 200,000 random jets. It builds on established ideas (hard-example
mining, importance weighting); the contribution here is a controlled test, not a new algorithm.

- Against adding the same number of random jets, TailSelect lowered the composite mistag by
  3.68 log % (standard error 0.38). The comparison was pre-registered, used six seeds, and
  held at all eight working points.
- 200,000 tail jets plus 400,000 random jets beat 600,000 random jets by 1.85 log %
  (standard error 0.35). With a more conservative t-quantile the interval would end at
  −0.96 log %, so this margin depends on the registered quantile.
- The evaluation jets are unseen rows of the same simulated production, not independent
  events. The study does not show that TailSelect reduces simulation cost.

### Phase I: adaptive learning rates

Changes are in relative %. With Training (800k), PBT lowered the Test (2.8M) composite mistag by
0.81% on average against standard ParT over three seeds (95% Test-sampling interval
0.34–1.34%); against a constant-LR grid the gain ranged from 0.03% to 0.94%. With Training (8M),
on one seed, PBT was 10.8% worse than the five-model standard scan of the same seed, and 1.2%
worse after later changes. Against a later single standard model at a higher learning rate it
was 12.4% and 2.7% worse. Averaging the predictions of two standard models lowered the mistag
by 5.01% on average against the better component over three seeds. Later experiments reused the
same Test jets.

## Where to start

All reports in this repository are web pages of the documentation site; no PDF report or proceedings
version is published here.

| Need | Link |
|---|---|
| TailSelect (current): registered and verified comparisons only | [TailSelect page](https://marchexe.github.io/ilc-dynamic-training/tailselect.html) |
| Phase I (adaptive learning rates, complete) | [PBT summary](https://marchexe.github.io/ilc-dynamic-training/pbt.html) · [Progress report, July–November 2026](https://marchexe.github.io/ilc-dynamic-training/overview.html) · [Results](https://marchexe.github.io/ilc-dynamic-training/results.html) · [All trials](https://marchexe.github.io/ilc-dynamic-training/report.html) · [Experiment log](https://marchexe.github.io/ilc-dynamic-training/log.html) |
| Method and statistics | [Methodology](https://marchexe.github.io/ilc-dynamic-training/method.html) · [Evaluation](https://marchexe.github.io/ilc-dynamic-training/evaluation.html) |
| Registered protocols | TailSelect: [`configs/prepared/tailselect`](configs/prepared/tailselect) · [`configs/prepared/tailall`](configs/prepared/tailall); Phase I: [`configs/prepared`](configs/prepared) |
| Code | Fine-tuning: [`scripts/training`](scripts/training) · TailSelect: [`scripts/research/tailselect`](scripts/research/tailselect), [`scripts/research/tailall`](scripts/research/tailall) · statistics: [`scripts/research/measurement`](scripts/research/measurement) · model: [`networks`](networks) |
| Evidence tables | TailSelect: [`contrasts.csv`](published/results/tailselect/contrasts.csv), [`per_seed.csv`](published/results/tailselect/per_seed.csv), [summaries](published/results/tailselect) · Phase I: [`published/results`](published/results) |
| Repository map and commands | [Reproducibility](https://marchexe.github.io/ilc-dynamic-training/reproducibility.html) |

## Repository layout

| Path | Content |
|---|---|
| `docs/` | Sphinx sources of the website |
| `published/` | Published result tables, figures and experiment summaries |
| `configs/prepared/` | Registered experiment configurations (frozen; do not edit) |
| `scripts/`, `networks/`, `weaver-core/` | Training, evaluation and report code; the model definition; the vendored Weaver framework |
| `tests/` | CPU-only unit tests |
| `checkpoints/pretrained/` | The supervising group's pretrained starting checkpoint |
| `audit/` | Replay checks of the Phase I reported numbers |

Fine-tuned model weights are not published. No licence has been assigned to this repository yet.

## Run the checks (CPU only)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c requirements-lock.txt
.venv/bin/python -m unittest discover -s tests -t .
python3 -m venv .venv-docs && .venv-docs/bin/python -m pip install -r docs/requirements.txt
.venv-docs/bin/sphinx-build -W -b html docs docs/_build/html
```

Training needs GPUs, the simulated samples and a machine-specific file
(`cp configs/site.example.json configs/local/site.json`, untracked); none of these are part of
the public checks.
