# Measurement and uncertainty library

A shared, deterministic library for every readout from now on. CPU by default; an optional exact CUDA batch path exists. Tests: `python -m unittest tests.test_measurement` (15 tests; the GPU test runs only where CUDA is available).

| Module | What it does |
|---|---|
| `scorer.py` | The canonical composite. It reproduces Weaver's `bkg_rejection_at_eff` exactly: a float32 discriminant `s_t/(s_t+s_b)`, sklearn `roc_curve` with `drop_intermediate`, a prepended (0,0) point, the first point with tpr ≥ float32(eff), a background floor at 1/(n_bkg+1), and rejection stored as float32. It accepts integer row weights, so bootstrap replicates need not be materialised. Tests cover ties, the zero-pass floor, and weighted versus materialised resamples. On real Validation predictions it matched the stored composites bit for bit. `ensemble()` averages class probabilities in float32. |
| `resample.py` | Stratified contiguous row-block bootstrap. Blocks are runs of consecutive row ids within one flavour; whole blocks are resampled within each flavour. `replicate_composites` scores every model on the same weight vector per replicate, so contrasts and averages over seeds stay paired. `bootstrap` adds SDs and percentile intervals for models and contrasts (absolute, and relative on the log scale). |
| `fast.py` | The same scores, about 4× faster per core: one pass per pair, precomputed tie groups, and a local `drop_intermediate` check. `TorchBatchScorer` scores replicate batches on CUDA (about 560× faster on an A100), with the final arithmetic on the CPU. Both are tested bit-identical to `scorer.py`. `replicate_composites(..., engine="fast", workers=N)` parallelises over processes without changing the replicate stream. See the [benchmark](../../../audit/measurement-20261203/compute-benchmark.md). |
| `io.py` | Loads predictions and aligns files by `__weaver_row_id__`. Older positional files borrow ids from a reference file only if their labels are identical. |
| `counts.py` | Delta-method counting SD of the composite from archived passed/total counts. Used only where no predictions exist; it is a lower bound and gives no paired uncertainty. |
| `components.py` | Variance components from replicate runs. The training-seed SD is net of paired event noise, floored at 0, and flagged when n < 5 or the result is below event noise. `combine` refuses unknown components rather than inventing them. |
| `decision.py` | `classify(estimate, se, margin)`: practically better or worse, equivalent within margin, direction known but size unresolved, or inconclusive. It also provides `contrast_se` (by default the event term is not divided by the number of runs, which is conservative on shared rows; pass the measured event SD of the mean where available; returns a lower bound if the training term is unknown), `minimal_detectable_effect` and `equivalence_power_ok`. |
| `apply_existing.py` | Applies the library to existing Validation predictions and archived counts. Writes to `audit/measurement-20261203/`. |

## Two kinds of uncertainty, never mixed

- **Approximate row-block uncertainty**, which is what this library computes. Validation rows carry no generator-event keys, so correlated jets (for example, two jets from one event) are captured only if they lie in the same contiguous block. Every result therefore reports its block-size sensitivity. Its label is always "approximate stratified row-block bootstrap (not physical-event certified)".
- **Certified physical-event uncertainty** needs generator-level event keys carried into the jet files. Until a production provides them, no interval in this project is certified.

## Rules for new readouts

1. Persist the inputs needed to reproduce every endpoint:
   - `predictions.parquet` with `__weaver_row_id__` (Weaver `--save-prediction-row-ids`);
   - the 8 mistags with passed/total counts;
   - the checkpoint sha256, command, git commit, host and GPU model.
2. Report the composite and all 8 working points. Compute contrasts on shared replicate weights.
3. Keep variance components separate: event sampling (bootstrap), training seed (replicate runs, net of event noise), data order, and numerical precision (same weights on different precision paths). A component that was not measured is reported as unavailable, never assumed to be zero.
4. Before a campaign, register a practical margin justified on cost or physics grounds, and a resolution check (`minimal_detectable_effect`, `equivalence_power_ok`). If the design cannot resolve the margin, say so in the registration.
5. Use `classify`. Never use strict inequality of point estimates as a decision rule.
