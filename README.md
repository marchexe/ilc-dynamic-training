# Adaptive Learning-Rate Training for ILC Jet-Flavour Tagging

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://marchexe.github.io/ilc-dynamic-training/)

The [research report](https://marchexe.github.io/ilc-dynamic-training/overview.html) follows 33 trials of
learning-rate adaptation for a pretrained Particle Transformer in simulated ILC jet-flavour tagging.
The [experiment log](https://marchexe.github.io/ilc-dynamic-training/log.html) gives the dates,
configurations, checkpoint selections and results.

With Training (800k), five models and 50 epochs per method, PBT reduced Test (2.8M) composite
mistag by 0.81% on average against standard ParT across three seeds (95% Test-sampling interval
0.34–1.34%). Against a constant-LR grid the gain ranged from 0.03% to 0.94%. Two seeds selected
the highest constant LR available. With Training (8M), original PBT was 10.8% worse against the
initial five-model standard scan on one seed. An additional standard model increased the deficit
to 12.4%. Probes, then a final decay coupled with higher learning rates, narrowed it to 2.7%.
Averaging two standard models reduced mistag by 5.01% on average against the better component
across three seeds, at two forward passes per jet. The training sample names count source entries
per flavour file. Later experiments reused the same Test jets.

- [Results and limitations](https://marchexe.github.io/ilc-dynamic-training/results.html)
- [Methodology](https://marchexe.github.io/ilc-dynamic-training/method.html) ·
  [Evaluation](https://marchexe.github.io/ilc-dynamic-training/evaluation.html) ·
  [Ongoing study](https://marchexe.github.io/ilc-dynamic-training/ongoing.html)
- [Repository map and commands](https://marchexe.github.io/ilc-dynamic-training/reproducibility.html)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c requirements-lock.txt
cp configs/site.example.json configs/local/site.json   # machine-specific, untracked
.venv/bin/python -m unittest discover -s tests -t .
```
