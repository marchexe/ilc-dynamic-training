# Fine-Tuning a Particle Transformer for ILC Jet-Flavour Tagging

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://marchexe.github.io/ilc-dynamic-training/)

A pretrained Particle Transformer (ParT) is fine-tuned to separate b, c and light-quark jets in
simulated ILC events.

**Current work: training-data selection (TailSelect).** Adding 200,000 unused *tail* jets per
flavour (background jets that the starting model scores close to the working-point cuts), with
weights that keep the expected training mixture and compute the same, lowered composite mistag by
3.68 log % (standard error 0.38) against adding the same number of random jets. The comparison was
pre-registered, used six seeds, and held at all eight working points. The evaluation jets were
unseen rows of the same simulated production, not independent events. A follow-up control is
running. [TailSelect page](https://marchexe.github.io/ilc-dynamic-training/tailselect.html).

**Phase I archive: adaptive learning rates (July–November 2026).** With Training (800k), PBT
reduced Test (2.8M) composite mistag by 0.81% on average against standard ParT across three seeds
(95% Test-sampling interval 0.34–1.34%); against a constant-LR grid the gain ranged from 0.03% to
0.94%. With Training (8M), PBT was 10.8% worse than the initial standard scan on one seed and 2.7%
worse after later changes. Averaging two standard models reduced mistag by 5.01% on average
against the better component across three seeds. Later experiments reused the same Test jets.
The [research report](https://marchexe.github.io/ilc-dynamic-training/overview.html) and the
[experiment log](https://marchexe.github.io/ilc-dynamic-training/log.html) cover the 33 trials.

- [TailSelect](https://marchexe.github.io/ilc-dynamic-training/tailselect.html)
- [Methodology](https://marchexe.github.io/ilc-dynamic-training/method.html) ·
  [Evaluation](https://marchexe.github.io/ilc-dynamic-training/evaluation.html)
- Phase I: [results and limitations](https://marchexe.github.io/ilc-dynamic-training/results.html) ·
  [follow-up studies](https://marchexe.github.io/ilc-dynamic-training/ongoing.html)
- [Repository map and commands](https://marchexe.github.io/ilc-dynamic-training/reproducibility.html)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c requirements-lock.txt
cp configs/site.example.json configs/local/site.json   # machine-specific, untracked
.venv/bin/python -m unittest discover -s tests -t .
```
