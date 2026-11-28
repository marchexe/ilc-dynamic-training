# Research report handover

Updated November 29, 2026 JST. The 33 numbered trials cover September–November 2026. Earlier work in July and August established the training and restart implementation. The owner approved the scientific audit and final editorial corrections against `d9a8174` for publication. Additional GPU experiments require separate approval. The existing Pages workflow publishes changes pushed to `main`.

Start with the [research report](docs/_extra/overview.html), [experiment log](docs/_extra/log.html), [trial table with interpretations](published/results/report/trials.csv) and [final audit](audit/FINAL_AUDIT.md). [Audit status and replay commands](AUDIT_STATUS.md) identify the required local archives and the browser environment. The fully linked Sphinx site built for review is at `docs/_build/scientific-audit/` on this machine.

All archive, figure and browser checks passed. The repository suite passed 715 tests in its default configuration and all three opt-in mounted-data tests passed on CPU. The missing-Ray test is inapplicable on this host.

## What the experiments support

| Comparison | Result on Test and scope |
|---|---|
| Early PBT vs constant learning rates | The September advantage of 1.36% at 50 epochs shrank after tuning the grid. The 100-epoch arms used 500 and 350 member-epochs. The Nov 9–10 comparison reversed when both seed and grid changed. |
| Training (800k), five models × 50 epochs | Across three seeds PBT improved by 0.81% on average against standard ParT (95% Test-sample interval 0.34–1.34%). Against the tested constant grid it improved by 0.65%, 0.03% and 0.94%. Two grid winners were at the highest rate. The pooled constant-grid interval added in this audit is retrospective. |
| Training (8M), seed 12345 | Original PBT was 10.8% worse than the five-model standard scan, and 12.4% worse than its six-model extension. Cool-down probes reduced the latter deficit to 5.4%. Probes together with higher LRs and a final decay reduced it to 2.7%. The seventh standard candidate in #33 scored better on Test but ranked lower on Validation. |
| Two-model probability ensemble, Training (8M) | Selected among seven ensembles and one control on Validation. The mean improvement against the better component was 5.01% (95% Test-sample interval 4.17–5.84%). The pairs used training epochs 45+50, 50+45 and 49+48. Separate weights within each seed saw the same ordered training jets. Inference uses two forward passes. |
| Exploratory ensemble pairs | There were 105 distinct 800k and 50 distinct 8M pairs. One of 51 scored 8M pairs appears in two sources. An 8M pair with a 6.1324% quality gap gained over 1%. Estimates across pairs share checkpoints and jets. |

Training (800k) and Training (8M) count source entries per flavour file. Lower composite mistag is better. Changes above are relative to the stated comparator. Validation selects checkpoints. Test (2.8M) was scored in 15 fresh inference campaigns and one further saved-prediction ensemble analysis. Bootstrap intervals describe these fixed checkpoints on that sample. They omit seed-population variation and adaptive reuse. The data do not measure physics-analysis sensitivity or isolate a cause for the 800k–8M difference.

## Editing and provenance

- The approved P4 page progresses from summary and vertical roadmap to five question-led chapters, followed by conclusions and definitions. Keep the existing trial, phase and figure anchors stable. Each primary record supplies its dates, configuration, result and interpretation. Retain the distinction between a written motivation, an observation and a mechanism.
- `scripts/reports/report_data.py` extracts the registry from original manifests, protocols, checkpoint bytes and evaluation records. `build_log.py` consumes it for members, dates, roles, timing and missing endpoints. Source records for individual trials are indexed in the [early](audit/trials01-17.md) and [late](audit/trials18-33.md) ledgers. `export_report_trials.py` maps trials to runs and emits the Sphinx tables, 33-row trial CSV and 42-row run CSV.
- `build_report.py`, `report_template.html`, `report_text.py` and `report_cards.py` supply layout and copy. Trial descriptions are shared with the log. The new Chapter 3 pooled grid interval comes from `audit/pooled_constant_lr.json`. All dates are JST. In particular, the selected #10 checkpoints completed Test (9.0M) on Oct 25, and the descriptive Test (2.8M) jobs completed on Nov 3.
- `publication_figures.py` renders nine deterministic SVGs from `published/results/report/figure_data.json` and the full-precision loss series in `published/results/sel1m/train8m_followups.json`. Figure 1 remains the HTML roadmap. Figure numbers derive from the order on the page. The semantic anchors in order are `fig-1`, `fig-pbt`, `fig-baseline`, `fig-seed-effect`, `fig-2`, `fig-trajectory`, `fig-changes`, `fig-3`, `fig-ensemble` and `fig-4`. These include the four original figure anchors.
- Use training epoch numbers in prose. Standard fine-tuning starts after Weaver checkpoint 17. Scratch, capped generations and sub-epoch checks use their own origins or units. Read the unit in the registry before converting an index.
- GPU-hours in the log measure timed single-GPU worker spans. They include recorded probe pauses. Extra training examples and elapsed worker-hours have different denominators. #4 reuses #3's first 50 epochs. The separately logged branches have lower bounds.
- Some source bytes and historical timestamps cannot be recovered, as detailed in the [registry audit](audit/registry.md). Preserve those qualifications if editing. Header dates distinguish the research status from the report revision.

## Conventions to preserve

- Use Training (800k / 8M), Validation (150k / 1M) and Test (2.8M / 9.0M). Express relative changes as “better” or “worse” against the named comparator. Compute them from the original full-precision metrics. The rounded numbers printed in a campaign report can give a different final digit.
- The approved roadmap is variant B. Preserve its chapter sequence, trial links and reasons for the next investigation. Standard ParT uses a blue filled circle, constant LR a grey open circle, PBT an orange square and the ensemble a green diamond. A line joining two measured values requires the same seed, sample and comparator.
- The HTML reading experience takes priority. The anchor script in `docs/_extra/pub/anchors.js` opens collapsed evidence on direct navigation. The browser regression covers these anchors, the reciprocal trial links, search and clipboard, including on mobile.
- The published [report](https://marchexe.github.io/ilc-dynamic-training/overview.html) and [log](https://marchexe.github.io/ilc-dynamic-training/log.html) are the public reading copies. The historical P4 layout and earlier editorial decisions remain available in the `d9a8174` version of this file. The optional GPU sub-epoch equivalence follow-up remains a separate proposed experiment in [ongoing work](docs/ongoing.rst).
