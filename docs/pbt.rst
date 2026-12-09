Adaptive Learning Rates (PBT): Phase I
======================================

**Question.** Does Population Based Training (PBT) of the learning rate lower the jet-tagging
mistag of a fine-tuned Particle Transformer, compared with standard training at the same cost?
PBT trains a small population of copies of the model with different learning rates and, at fixed
intervals, replaces poorly performing members by copies of better ones (:doc:`method`). This
direction ran from July to November 2026 and is complete. The current direction is
:doc:`tailselect`.

**Answer.** PBT gave no reliable gain. With Training (800k) it was better than standard ParT on
every seed, but not practically better than a tuned constant learning rate. With Training (8M),
on one seed, it was worse than standard training.

Changes are relative %, on Test (2.8M) composite mistag. A negative change means that PBT (or the
ensemble) has fewer mistags. Test jets were reused by later experiments, so these are
development results (:doc:`evaluation`).

.. list-table:: Main comparisons
   :header-rows: 1
   :widths: 24 34 42
   :class: glance

   * - Training sample
     - Comparison
     - Change
   * - 800k, three seeds
     - PBT against standard ParT
     - −0.81% on average (95% interval −1.34 to −0.34; Test sampling only); better on every seed
   * - 800k, three seeds
     - PBT against the tuned constant-LR grid
     - −0.65%, −0.03% and −0.94% by seed; not an established, practically meaningful advantage
   * - 8M, one seed
     - Original PBT against the five-model standard scan of the same seed (primary)
     - +10.8% (worse)
   * - 8M, one seed
     - Original PBT against a later single standard model at a higher learning rate (secondary)
     - +12.4% (worse)
   * - 8M, one seed
     - PBT after probes, final decay and higher rates, same two comparators
     - +1.2% (scan) and +2.7% (single model); the individual contributions are unresolved
   * - 8M, three seeds
     - Prediction average of two standard models (start rates 3×10⁻³ and 1×10⁻³) against the better of the two
     - −5.01% on average (95% interval −5.84 to −4.17; Test sampling only)

.. figure:: ../published/results/sel1m/figures/gain_over_standard_part.png
   :alt: Test (2.8M) improvement of the constant-LR grid and of PBT over standard ParT, per seed
   :width: 100%

   Training (800k): improvement over standard ParT of the same seed, for the constant-LR grid and
   for PBT. The green line is standard ParT.

.. figure:: ../published/results/sel1m/figures/train8m_trajectories.png
   :alt: Best Validation mistag so far and learning rates versus training epoch for the 8M comparison
   :width: 100%

   Training (8M), seed 12345: the lowest Validation (1M) mistag seen up to each training epoch,
   and the learning rates of the standard member and of the PBT population.

What the evidence does not show
-------------------------------

* The 8M result rests on one seed. The size of the deficit depends on the comparator, which is why
  both comparators are given.
* Why PBT lost at 8M is not established. A preference for short-term gains is one hypothesis.
* Several design changes were tested together at 8M, so their separate effects are unknown.
* The averaging of two standard models costs twice the compute of one model.

Where to read more
------------------

* `Research report <overview.html>`_: the questions, decisions and results in time order.
* `Experiment log <log.html>`_: the 33 trials with dates, configurations and measurements.
* :doc:`results`: every completed comparison, the 8M study, supporting studies and limitations.
* :doc:`ongoing`: follow-up studies (all complete or stopped).
* :doc:`report`: every trial in time order.
