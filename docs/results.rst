Phase I Results and Limitations
===============================

This page is part of the Phase I archive (adaptive learning rates). The current work is
:doc:`tailselect`.

Results give composite mistag in percent (lower is better). Percent changes are relative
to the specified reference. :doc:`evaluation` defines the endpoints. The
`experiment log <log.html>`_ and :repo:`published/results/report/registry.json` connect
these values to the original run, member, epoch and Test campaign.

.. _pbt-vs-standard-part:

PBT versus standard ParT training (Phase I main result)
-------------------------------------------------------

**Result.** With three training seeds, the fast windowed PBT is better on Test (2.8M) than
standard ParT training on every seed: 0.67%, 0.85% and 0.91% lower composite mistag, 0.81% on
average (95% interval 0.34–1.34%, test sampling only). It is better at seven of eight
working points on average. PBT also has a lower mistag than the tuned constant-LR grid on all
three seeds (0.65%, 0.03% and 0.94%), but on seed 22345 the difference is negligible (95%
interval −0.74% to +0.57%). This is a numerical improvement on every seed, not an established,
practically meaningful advantage over tuned constant-LR training. With Training (8M), on one
seed, the result reverses, and the size of the deficit depends on the comparator. The original PBT is 10.8% worse than the five-model standard scan of the same
seed (#22) and 12.4% worse than a later single standard model with start LR 3×10⁻³ (#24)
(:ref:`pbt-vs-standard-part-8m`). Fixes close most but not all of that gap: after them PBT is
1.2% and 2.7% worse against the same two comparators (:ref:`probe-scored-pbt`). The late training–Validation loss gap is larger in the 800k example. Its role in the
PBT difference is an untested hypothesis (:ref:`no-overfitting-at-8m`).

**Runs.** Each seed has three runs. All start from the same pretrained checkpoint, train on the
same Training (800k) sample for 50 epochs with five members (250 member-epochs each). Each run
keeps the checkpoint (epoch and member) with the best value on Validation (1M), taken
from training-file rows that the 800k training does not use. Test (2.8M) is used only
after checkpoint selection; the test specifications were committed before training and
the selected checkpoints were frozen before the test evaluation
(:repo:`configs/prepared/holdout_sel1m_v1`, :repo:`configs/prepared/holdout_sel1m_seed32345_v1`).

* **Standard ParT**: Weaver's flat+decay learning-rate schedule (constant, then ×0.01 over the
  last 15 epochs), restarted from the pretrained checkpoint with start learning rates 1×10⁻⁵,
  3×10⁻⁵, 1×10⁻⁴, 3×10⁻⁴ and 1×10⁻³. The best member was the 1×10⁻⁴ one for every seed.
* **Constant learning rates**: five members from 6×10⁻⁵ to 1.6×10⁻⁴. Seeds 12345 and 32345 selected the upper boundary; 22345 selected 1.2×10⁻⁴. Higher LRs might change this comparison.
* **Fast windowed PBT**: five members starting log-spaced over 1×10⁻⁵–3.5×10⁻⁴, bounds
  5×10⁻⁶–5×10⁻⁴, decisions every two epochs from epoch 4, mutation ×0.5 or ×2, and fallback
  copies (×0.7 or ×1.4) when both mutations give a learning rate already in use.

.. list-table:: Test (2.8M) composite mistag (%), selected checkpoints
   :header-rows: 1
   :widths: 25 18 18 18 21

   * - Seed
     - Standard ParT
     - Constant LRs
     - Fast PBT
     - PBT − standard (95% interval)
   * - 12345
     - 0.3029
     - 0.3028
     - 0.3008
     - −0.67% (−1.50, +0.05)
   * - 22345
     - 0.3038
     - 0.3013
     - 0.3012
     - −0.85% (−1.43, −0.24)
   * - 32345
     - 0.3024
     - 0.3024
     - 0.2996
     - −0.91% (−1.75, −0.15)
   * - Mean of the seeds
     -
     -
     -
     - **−0.81% (−1.34, −0.34)**

.. figure:: ../published/results/sel1m/figures/gain_over_standard_part.png
   :alt: Test (2.8M) improvement of the constant-LR grid and of PBT over standard ParT, per seed
   :width: 100%

   Test (2.8M) improvement over standard ParT of the same seed; the green line is standard ParT.

.. figure:: ../published/results/sel1m/figures/working_points.png
   :alt: Test (2.8M) improvement of PBT over standard ParT at each working point
   :width: 100%

   The same comparison at each working point: bar, mean of the seeds; dots, single seeds. The
   exception is c-tag against light jets at 50% efficiency (1.1% worse on average).

**Intervals.** The paired bootstrap resamples blocks of 100 adjacent rows within flavour
files. Nearby jets can share an event, but event IDs are unavailable and block boundaries can
split events. The same blocks are drawn for all seeds when estimating the mean. A block-size
sensitivity check covered the standard–PBT comparison on seed 32345. These are approximate
95% Test-sampling intervals conditional on the checkpoints. They exclude training-seed
variation, adaptive Test reuse and multiple-comparison adjustment
(:repo:`scripts/experiments/holdout_block_bootstrap.py`, :repo:`published/results/sel1m`).

**What did not help.** Adding Weaver's final decay to PBT (no decisions in the last 15
epochs) selected the same checkpoints as PBT without it. Weight averaging of nearby checkpoints
or of population members improved the Validation value only for standard ParT, by 0.09% and 0.30%
(seeds 12345, 22345), and not for the constant-LR grid or PBT; it was not evaluated on Test. Training standard
ParT from random initialization reached only 0.378 on Validation (1M), against about 0.30
from the pretrained checkpoint. The scratch arm also used a different LR grid, optimizer
initialization and BatchNorm setting.

.. _pbt-vs-standard-part-8m:

With Training (8M)
~~~~~~~~~~~~~~~~~~

The 8M comparison used two of the three methods from trial 18, standard ParT and fast PBT.
Both used seed 12345, the 8M training set (``train8m`` without the selection-set rows), Validation (1M) and Test (2.8M)
(:repo:`configs/prepared/holdout_sel1m_train8m_v1`). Standard ParT trained first, then PBT.
Because the best standard ParT member had the highest start learning rate, one more
standard ParT member with start learning rate 3×10⁻³ trained afterwards; its test
specification was committed before it started and fixes that the 8M standard ParT result is
the better of the two on Validation (1M)
(:repo:`configs/prepared/holdout_sel1m_train8m_lr3e-3_v1`).

One change was made after standard ParT had trained 31 of 50 epochs and before PBT started. With
Training (8M), standard ParT was best at its highest start learning rate, 1×10⁻³, above the PBT upper
bound of 5×10⁻⁴ used at 800k. PBT therefore got the learning-rate range of standard ParT: the
same five start learning rates (1×10⁻⁵–1×10⁻³) and an upper bound of 1×10⁻³
(:repo:`configs/experiments/sel1m_train8m_fast_pbt.yaml`). The other PBT rules are unchanged.

.. list-table:: Composite mistag (%), selected checkpoints, Training (8M)
   :header-rows: 1
   :widths: 30 25 25 20

   * - Run
     - Validation (1M)
     - Test (2.8M)
     - Training epoch
   * - Standard ParT (start LR 3×10⁻³)
     - 0.1584
     - **0.1611**
     - 45
   * - Standard ParT (start LR 1×10⁻³)
     - 0.1619
     - 0.1635
     - 50
   * - Fast PBT
     - 0.1844
     - 0.1811
     - 49
   * - PBT − standard (3×10⁻³)
     - +16.4%
     - **+12.4%**
     -

.. figure:: ../published/results/sel1m/figures/train8m_trajectories.png
   :alt: Best Validation mistag so far and learning rates versus training epoch for trials 22 and 23
   :width: 100%

   The original five-model comparison on Training (8M), seed 12345 (#22 and #23).
   Left shows the lowest Validation (1M) mistag seen up to each training epoch. Right shows
   the learning rate of the 1×10⁻³ standard ParT member and the range across the PBT members.

The 3×10⁻³ member is 1.4% better on Test (2.8M) than the 1×10⁻³ member (0.1611 against
0.1635) and also better on Validation (1M), so it is the 8M standard ParT result. A further
member at 1×10⁻², again fixed before training (:repo:`configs/prepared/holdout_sel1m_train8m_lr1e-2_v1`),
was worse on Validation (1M) (0.1631 against 0.1584), so 3×10⁻³ stays the result; on Test (2.8M)
it was 0.76% better (0.1599). The rankings differ by sample. The 3×10⁻³ model ranged from 0.1597 to 0.1623 over three seeds. Trial 33 tested a seventh model. The
Validation rule retained the sixth (#24) as the reference.

The original PBT population scored 10.8% worse against the five-member standard scan (#22).
The deficit was 12.4% against the sixth standard model (#24). The PBT population used a lower
LR range after training epoch 10. The `Validation trajectories <overview.html#fig-trajectory>`_
show how the populations' best current mistags changed through training. A preference for
short-term gains is one hypothesis. One seed and the joint policy changes do not identify
a cause. No Test-sampling interval was reported for this comparison.

.. _probe-scored-pbt:

Fixes tried on 8M: cool-down probes and a final decay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two changes address the short decision horizon. Each was fixed in a test specification
before its run started (:repo:`configs/prepared/holdout_sel1m_probe_v1`,
:repo:`configs/prepared/holdout_sel1m_probe_decay_v1`).

* **Cool-down probes.** At each decision a copy of every member trains a quarter epoch at
  0.1× its learning rate, and the decision ranks the members on these copies. A high learning
  rate is then judged after a short decay, to test whether this scoring rule favours different rates. The copies never
  return to the population and are never selected
  (:repo:`scripts/training/pbt/planning/window_probe.py`). The probe settings were chosen after
  the 8M result and are not tuned.
* **Final decay.** In the last 15 of 50 epochs PBT makes no decisions, and every member's
  learning rate decays by ×0.01 as in standard ParT. This run also had the learning-rate range of
  standard ParT including 3×10⁻³.

.. list-table:: Test (2.8M) composite mistag (%), Training (8M), seed 12345
   :header-rows: 1
   :widths: 46 18 36

   * - Run
     - Test (2.8M)
     - Against standard ParT (3×10⁻³)
   * - Standard ParT, start LR 3×10⁻³
     - **0.1611**
     -
   * - PBT
     - 0.1811
     - +12.4%
   * - PBT + probes
     - 0.1699
     - +5.4%
   * - PBT + probes + final decay + higher LRs
     - 0.1655
     - +2.7%

.. figure:: ../published/results/sel1m/figures/train8m_holdout_overview.png
   :alt: Test (2.8M) mistag for five single-model selections and one probability mean, seed 12345, trials 22–27
   :width: 100%

   Six predictors trained on Training (8M), seed 12345 (#22–27). The dashed line marks the
   standard model with start LR 3×10⁻³. The ensemble averages two sets of probabilities
   as described in :ref:`prediction-ensemble`.

Against #22 the probe run was 3.92% worse. Against #24 it was 5.43% worse. The next run
changed both the final decay and the LR range, reducing the deficit against #24 to 2.7% and
against #22 (0.1635) to 1.2%. The scan comparison is the primary one. #24 was added
afterwards, at a learning rate above the scan's range that was chosen after the scan results
were seen.
Their individual contributions are unresolved. Probe work added about 12% and 8.5% respectively
to the number of training examples processed.

At 800k the probes changed little: 0.3024 on Test (2.8M), against 0.3029 for standard ParT and
0.3008 for PBT without probes (seed 12345).

These are development runs: seed 12345 and the 8M training set had already been used for
earlier PBT variants. Configurations and a test specification for two new seeds were committed
in advance, with the rule that they run only if the last run is not clearly worse than standard
ParT (:repo:`configs/prepared/holdout_sel1m_train8m_seeds_v1`). At +2.7% it is clearly worse, so
the new seeds were not started.

.. _no-overfitting-at-8m:

Why 8M may differ from 800k: overfitting (hypothesis)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The loss on the training data and on Validation (1M) (data the model never trains on) shows
the difference between the two training sets.

.. figure:: ../published/results/sel1m/figures/overfitting.png
   :alt: Training and selection-set loss per epoch of the best standard ParT member at 800k and 8M
   :width: 100%

   Loss per epoch of the best standard ParT member (start learning rate 1×10⁻⁴ at 800k,
   3×10⁻³ at 8M), on the training data and on Validation (1M).

* With Training (800k), the selected standard model's training loss kept falling late in training
  while Validation loss flattened. With Training (8M) the two losses were closer. Training loss
  is measured during updates with dropout active. Validation loss is measured in evaluation mode.
  These curves motivate an overfitting hypothesis, without isolating its effect on PBT.
* Weight averaging on saved 8M checkpoints did not reliably identify the stronger final model
  before the decay or beat the best checkpoint after the decay (Validation only).

.. _prediction-ensemble:

Prediction ensemble of two standard ParT models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The mean of the class probabilities of the two 8M standard ParT models of one training seed
(start learning rates 3×10⁻³ and 1×10⁻³) is better on Test (2.8M) than the better single model
for each of three training seeds: by 5.05%, 4.86% and 5.14%, **5.01% on average (95% interval
4.17–5.84%)**. The first pair came from #22 and #24. Trial 28 trained only these two start rates
for each new seed. Every ensemble needs two forward passes per jet.

.. list-table:: Test (2.8M) composite mistag (%), Training (8M)
   :header-rows: 1
   :widths: 16 18 18 18 30

   * - Seed
     - Standard ParT 3×10⁻³
     - Standard ParT 1×10⁻³
     - Ensemble
     - Ensemble − 3×10⁻³ (95% interval)
   * - 12345
     - 0.1611
     - 0.1635
     - 0.1530
     - −5.05% (−6.36, −3.75)
   * - 22345
     - 0.1597
     - 0.1623
     - 0.1519
     - −4.86% (−6.37, −3.54)
   * - 32345
     - 0.1623
     - 0.1634
     - 0.1540
     - −5.14% (−6.45, −3.88)
   * - Mean of the seeds
     -
     -
     -
     - **−5.01% (−5.84, −4.17)**

In every seed the 3×10⁻³ model was the better single model on Validation (1M) and is the
reference. Against the last PBT run (0.1655, seed 12345) the ensemble of the same seed is 7.54%
better.

**How it was found and checked.** On seed 12345, seven candidate ensembles and one single-model control were
scored on Validation (1M) only; this one was the best there (0.1515 against 0.1584 for the
single 3×10⁻³ model). Its test comparison was then fixed and committed before the ensemble was
scored on Test (2.8M) (:repo:`configs/prepared/ensemble_8m_dev_v1/spec.json`). Seeds 22345 and
32345 were trained afterwards to test it, under a fixed per-seed comparison and checkpoint selection rule. The pooled three-seed rule was
added with the seed-32345 specification, after training of seed 22345 had begun
(:repo:`configs/prepared/ensemble_seed22345_v1/spec.json`,
:repo:`configs/prepared/ensemble_seed32345_v1/spec.json`; analysis:
:repo:`scripts/experiments/ensemble_seed_analysis.py`,
:repo:`scripts/experiments/ensemble_seed32345_analysis.py`). No other ensemble was scored on the
test. The intervals use the block bootstrap described above; the interval of the mean uses the
same resampled blocks for all three seeds.

**Shared training history.** The two tested members of the last PBT run scored 0.1605
together against 0.1604 for the better member alone on Validation (1M). Weight averaging
two separately trained standard models gave about 0.39. These examples compare specific
checkpoints and combination rules.

.. _ensemble-diversity:

Where the gain comes from
^^^^^^^^^^^^^^^^^^^^^^^^^

On Validation (1M) (all models of the three seeds), two checkpoints of the same run, or two
members of the same PBT run, disagree on 0.2–0.4% of the jets and give no ensemble gain; two
separately trained standard ParT models disagree on 1.49–2.14% (pairs that include a PBT model of
another run: 1.02–2.32%, with ensemble changes from 2.0% worse to 4.7% better). Pairs with the same start learning rate and
different seeds gain 3.56% on average, and pairs with different start learning rates 4.65%. The
pre-registered rule counts a difference above 1 percentage point as a contribution of the learning
rate. The observed 1.08-point difference just cleared that threshold (0.41 points in
the two-seed analysis). These pairs share checkpoints and jets. They do not give independent
replications of an LR effect. Of 51 scored Training (8M) pairs, one appeared in two analyses,
leaving 50 distinct pairs. Among those gaining over 1%, the largest gap between the
weaker and better component was 6.13%. Adding the 105 Training (800k) pairs gives 155 distinct pairs. See the exploratory
`pair comparison <overview.html#fig-4>`_.

.. _distillation:

Distillation during the final 15 epochs on seed 12345
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Distillation trains one model on the mean class probabilities of the ensemble, so that it could
keep part of the gain at the cost of one model. The loss was half the usual cross-entropy on the
true labels and half the cross-entropy on the ensemble probabilities of seed 12345
(:repo:`networks/distill_particle_transformer.py`, :repo:`networks/distill_ensemble_8m_s12345.py`).
A test repeated only the final decay of standard ParT at 3×10⁻³ (training epochs 36–50) from its saved
training-epoch-35 checkpoint with this loss (Validation (1M) only). The distilled model was 2–3% ahead in the
first epochs of the decay, but the plain run caught up: best 0.1600 against 0.1584, and 0.1603
against 0.1597 at the last epoch. The full distillation run
(:repo:`configs/experiments/sel1m_train8m_distill_s12345.yaml`) was therefore not started.

.. _ensemble-800k:

Ensembles with Training (800k)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The same check on the 800k runs, with three training seeds (Validation (1M) only; no test
evaluation). Fifteen finished models were scored: per seed, the standard ParT members with start
learning rates 1×10⁻⁴, 3×10⁻⁴ and 3×10⁻⁵ at their best epoch, and the selected PBT and
constant-learning-rate checkpoints. Gains are against the better model of each pair (negative is
better); disagreement is the share of jets on which the two models predict different classes.

.. list-table:: Ensembles of two models, Training (800k), Validation (1M)
   :header-rows: 1
   :widths: 52 22 26

   * - Pair
     - Gain (mean)
     - Disagreement
   * - Standard ParT 1×10⁻⁴, two different seeds (3 pairs)
     - 0.0%
     - 0.6–0.7%
   * - Standard ParT 3×10⁻⁴, two different seeds (3 pairs)
     - −1.0%
     - 1.2–1.3%
   * - Standard ParT 1×10⁻⁴ and 3×10⁻⁴, same seed (3 pairs)
     - −0.3%
     - 1.0–1.4%
   * - PBT and standard ParT 1×10⁻⁴, same seed (3 pairs)
     - +0.5%
     - 0.6–0.8%
   * - PBT of two different seeds (3 pairs)
     - −0.2%
     - 0.7%

The three pairs of 10⁻⁴ standard models trained with different seeds had near-zero mean
gain. Some other pairs improved on their components. The best ensemble among all 105 gained about 0.9% against the best single model on the same Validation sample used to search
the pairs. There was no Test evaluation of these ensembles.

.. _two-regimes:

Summary across training samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See the `conclusions <overview.html#conclusions>`_ for matched comparisons and scope.
The 8M PBT measurements use one seed. The 8M prediction ensemble and the 800k policy
comparison each cover three seeds on Test (2.8M).

.. _correction-of-earlier-comparisons:

Correction of the earlier comparisons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With Training (800k), windowed PBT lowered the mean of the final ten epoch-wise population minima
on Validation by 1.26% at 50 epochs and 1.69% at 100 epochs, relative to the original constant-LR comparators. The corresponding
Test (2.8M) reductions were 1.36% and 1.44%. The 100-epoch comparison had unequal training
budgets. On Training (8M), #10 measured a 7.67% reduction on the separate Test (9.0M).

The original fixed rates spanned 3×10⁻⁶–1.4×10⁻⁵. Raising the grid to 3×10⁻⁵–8×10⁻⁵
gave 0.3018 on Test (2.8M), compared with 0.3225 for 50-epoch windowed PBT on the
same Training (800k) sample. Fast PBT then gained 0.51% against this higher grid on
seed 12345. With both a new seed and a re-centred grid it was 0.47% worse on Test,
despite a 1.4% advantage on Validation (150k). This rank reversal at a small gap
motivated increasing Validation to 1M jets for model selection and PBT decisions.

.. _main-comparisons:

Main comparisons
----------------

.. note::

   Superseded by :ref:`pbt-vs-standard-part`; the comparators here used learning rates that
   were too low (:ref:`correction-of-earlier-comparisons`).

Treatment − comparator; negative favours the treatment. The validation column is the
population endpoint (final-10 current-best); the Test (2.8M) column is one selected
checkpoint per run (:ref:`endpoints`). The two describe different quantities.

.. list-table::
   :header-rows: 1
   :widths: 32 17 17 17 17

   * - Comparison
     - Validation final-10
     - Difference
     - Test (2.8M), selected checkpoint
     - Difference
   * - Windowed PBT vs fixed-LR population, 50 epochs
     - 0.341219 / 0.345568
     - −0.004350 (−1.26%)
     - 0.322484 / 0.326934
     - −0.004450 (−1.36%)
   * - Windowed PBT vs fixed LR 1.4 × 10⁻⁵, 100 epochs [#asym]_
     - 0.326944 / 0.332571
     - −0.005627 (−1.69%)
     - 0.311050 / 0.315582
     - −0.004533 (−1.44%)
   * - Every-epoch vs every-five-epochs PBT, seed 12345
     - 0.332391 / 0.333758
     - −0.001366 (−0.41%)
     - 0.317738 / 0.316246
     - **+0.001492 (+0.47%)**
   * - Every-epoch vs every-five-epochs PBT, seed 22345
     - 0.332398 / 0.334040
     - −0.001642 (−0.49%)
     - 0.316731 / 0.316314
     - **+0.000418 (+0.13%)**
   * - Every-epoch vs windowed PBT, 50 epochs [#policy]_
     - 0.332391 / 0.341219
     - −0.008827 (−2.59%)
     - 0.317738 / 0.322484
     - −0.004746 (−1.47%)

.. [#asym] The fixed endpoint uses the stronger of two continuations. Five fixed members to epoch 50
   plus two to epoch 100 consumed 350 member-epochs. All five PBT members continued, for 500 member-epochs.
.. [#policy] The policies differ in several rules, not only cadence.

.. figure:: ../published/results/figures/matched_differences.png
   :alt: Treatment minus comparator on validation and on Test (2.8M)
   :width: 100%

.. _windowed-vs-fixed:

Windowed PBT versus fixed learning rates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both early comparisons favoured windowed PBT against the initial grid. The 100-epoch PBT population trained 500 member-epochs; five fixed-rate models to epoch 50 plus two continuations used 350.
At 50 epochs the current-best trajectories are identical through epoch 15; afterwards PBT
is lower in 28 of 35 epochs. Its selected checkpoint mistags fewer test background jets
at seven of eight working points and the same number at the eighth. Learning rates moved
above the initial grid, reaching the upper bound in the 100-epoch run.

.. figure:: ../published/results/figures/current_best_trajectories.png
   :alt: Current-best validation trajectories, windowed PBT and fixed learning rate
   :width: 100%

   Current-best validation value per epoch; shaded: final-10 window.

.. note::

   Earlier reports gave 0.327181% and −1.62% for 100-epoch windowed PBT. That is the
   final-10 mean of the ``lr_3e-6`` member alone. The population endpoint is 0.326944%
   (−1.69%).

.. _adaptation-frequency:

Adaptation frequency: ranking reversed on Test (2.8M)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every-epoch and every-five-epochs PBT are otherwise identical (:ref:`learning-rate-policies`)
and were run with two training seeds each. On validation, every-epoch PBT is better for
both seeds, by 0.0014 and 0.0016 pp in the population endpoint and by 0.0004 and
0.0008 pp in its selected checkpoint. On Test (2.8M), the same selected checkpoints rank
the other way for both seeds: every-epoch PBT is worse by 0.0015 pp (seed 12345) and
0.0004 pp (seed 22345). In the paired counts, every-epoch PBT mistags more background jets
at seven of eight working points for seed 12345; for seed 22345 the working points are
split (four worse, three better, one equal).

The data do not identify a cause. Three properties of the design are compatible with the
reversal and are not separated by these runs:

* every-epoch PBT has 48 eligible boundaries per run versus nine at five-epoch cadence, and applied more copies
  (32 and 25 against 9 and 8), each chosen on the same validation set used for the
  endpoint and for checkpoint selection, so its validation values can be more optimistic;
* the differences are of the size by which checkpoints of similar quality reorder between
  validation and test (below);
* two matched seed comparisons provide limited information about seed-to-seed variation.

Adaptation frequency is therefore reported as inconclusive.

.. _independent-holdout:

Test (2.8M) results
---------------------------

Checkpoints evaluated in the 12 October JST Test (2.8M) campaign, 2,825,125 jets (:ref:`holdout-protocol`).
The final-10 column is the population endpoint of the same run, given for context; it is
not a property of the selected checkpoint.

.. list-table::
   :header-rows: 1
   :widths: 36 12 17 17 18

   * - Selected checkpoint
     - Training epoch
     - Validation, selected
     - Validation, final-10
     - Test (2.8M)
   * - Pretrained start
     - 0
     - 0.456705
     - —
     - 0.438151
   * - Fixed-LR population, 50 epochs
     - 44
     - 0.344561
     - 0.345568
     - 0.326934
   * - Windowed PBT, 50 epochs
     - 50
     - 0.337727
     - 0.341219
     - 0.322484
   * - Windowed PBT, 100 epochs
     - 89
     - 0.321381
     - 0.326944
     - 0.311050
   * - Fixed LR 1.4 × 10⁻⁵, 100 epochs (single member)
     - 99
     - 0.331445
     - 0.332571
     - 0.315582
   * - Every-epoch PBT, seed 12345
     - 42
     - 0.330931
     - 0.332391
     - 0.317738
   * - Every-five-epochs PBT, seed 12345
     - 47
     - 0.331369
     - 0.333758
     - 0.316246
   * - Every-epoch PBT, seed 22345
     - 44
     - 0.330665
     - 0.332398
     - 0.316731
   * - Every-five-epochs PBT, seed 22345
     - 49
     - 0.331417
     - 0.334040
     - 0.316314

.. _validation-vs-holdout:

**Validation versus test.** Every selected checkpoint scores 0.010–0.019 pp lower on
Test (2.8M), a different sample. Rank correlation across the nine evaluated checkpoints
is 0.70: the best and the three weakest keep their ranks, the five in between (test
0.3156–0.3177%) reorder. Validation differences of about 0.001 pp did not consistently predict the Test
ordering within this panel.

.. figure:: ../published/results/figures/holdout_selected_checkpoints.png
   :alt: Validation (150k) and Test (2.8M) of eight selected fine-tuned checkpoints
   :width: 80%

   The figure shows the eight fine-tuned checkpoints. The table also includes their pretrained starting point.

Per-checkpoint values, eight working points and paired counts:
:repo:`published/results/holdout_checkpoints.csv`,
:repo:`published/results/holdout_paired_counts.csv`. The evaluation protocol is frozen in
:repo:`configs/prepared/stage2a_holdout_v1/protocol.json`.

.. _large-dataset-comparison:

Large-dataset comparison
------------------------

.. note::

   Arm A selected its highest fixed learning rate (1.4×10⁻⁵). All five PBT members finished
   above that grid. On Test (9.0M), PBT gained 7.7% over this fixed grid. In the later
   Training (8M) study with Validation (1M), the fast PBT policy (#23) scored 10.8% worse
   than standard ParT #22 on Test (2.8M), and 12.4% worse than its extended baseline #24
   (:ref:`pbt-vs-standard-part-8m`).

Windowed PBT (arm B) against a matched fixed-learning-rate population (arm A), both
trained on ``train8m``, ten times the training data of the comparisons above, with a
Test (9.0M) evaluation started after both arms had completed and passed the preregistered
validity checks. Values are exported from the campaign's integrity-checked final report
by :repo:`scripts/publish/export_large_dataset_results.py`; tables, paired counts and
trajectories are in :repo:`published/results/large_dataset`.

.. _large-dataset-status:

.. _large-dataset-results:

Results
~~~~~~~

All ten preregistered validity checks passed, including both determinism checks: the
gate state was reproduced by both arms, and all 70 same-lineage states before a member's
first copy were identical.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 30

   * - Quantity
     - Fixed LR (A)
     - Windowed PBT (B)
     - B − A
   * - Validation final-10 current-best (primary)
     - 0.274333
     - 0.258390
     - −0.015943 (−5.81%)
   * - Validation, selected checkpoint
     - 0.271205
     - 0.251662
     - −0.019543 (−7.21%)
   * - Validation, final-population mean
     - 0.287927
     - 0.254161
     - −0.033766 (−11.73%)
   * - **Test (9.0M), selected checkpoint**
     - 0.257172
     - 0.237459
     - **−0.019714 (−7.67%)**
   * - Test (9.0M), final-population mean
     - 0.277489
     - 0.240671
     - −0.036818 (−13.27%)
   * - Test (2.8M), selected checkpoint (descriptive)
     - 0.253010
     - 0.235949
     - −0.017060 (−6.74%)

.. figure:: ../published/results/large_dataset/figures/current_best_trajectories.png
   :alt: Current-best validation trajectories of the fixed-learning-rate and windowed-PBT arms on train8m
   :width: 100%

   Current-best validation value per epoch; shaded: final-10 window.

The current-best trajectories are identical through epoch 11 (the first copies follow
epoch 10); windowed PBT is lower at every later epoch. The primary difference exceeds
the 0.002 pp policy margin. Both selected checkpoints come from epoch 50: in arm A the
member with the highest learning rate of the grid (1.4 × 10⁻⁵), in arm B the member
named ``lr_3e-6``, which had been copied into twice and ended at 3 × 10⁻⁵.

On Test (9.0M) (8,970,477 jets) every final member of arm B scores lower than its
namesake in arm A (by 0.015–0.067 pp; names are identities, and members of B were
overwritten by copies). For the selected checkpoints, arm B mistags fewer background jets
at all eight working points:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Working point
     - Mistagged by A only
     - Mistagged by B only
   * - b-tag 80%, c background
     - 448
     - 113
   * - b-tag 80%, d background
     - 142
     - 57
   * - b-tag 90%, c background
     - 9,096
     - 3,277
   * - b-tag 90%, d background
     - 430
     - 164
   * - c-tag 50%, b background
     - 1,327
     - 654
   * - c-tag 50%, d background
     - 141
     - 75
   * - c-tag 80%, b background
     - 6,084
     - 2,768
   * - c-tag 80%, d background
     - 2,467
     - 1,017

.. figure:: ../published/results/large_dataset/figures/sealed_test_differences.png
   :alt: Windowed PBT minus fixed learning rate on Test (9.0M), paired by checkpoint role
   :width: 80%

   Seven role comparisons use ten distinct final models. In each arm the selected and best-final roles
   coincide, and each is also one of that arm’s five final members.

**Learning rates.** Arm B applied ten copies. Its final learning rates are 1.86–3.0 ×
10⁻⁵, all above the fixed grid (3.0–14.0 × 10⁻⁶); one member reached the upper bound
3 × 10⁻⁵. In arm A the best member is the one at the top of the grid. The comparison
therefore establishes the gain of windowed PBT over this grid; it does not separate the
benefit of adapting the learning rate during training from that of reaching learning
rates above the grid.

**Compute.** Both arms trained the same 250 member-epochs on identical accepted rows
(5,378,150,375 each) with the same number of batches; the optimizer-step counts differ
only by steps skipped for loss-scale overflow (2,331 and 2,295). Worker time was 172.6 and
180.3 GPU-hours (median 2,481 and 2,605 s per member-epoch); the arms ran at different
times on different GPU sets. Together the two arms accounted for 352.9 completed worker-hours.
Including both full-epoch gate attempts gives 354.27 recorded worker-hours. Partial interrupted
work and test scoring are outside these totals.

**Scope.** One training seed; no event-level confidence interval (jets only, no event
identifier); repeated decisions on Validation can favour arm B on that set; Test (2.8M) had been inspected in earlier
diagnostics and is reported descriptively only.

.. _large-dataset-design:

Design
~~~~~~

Preregistered before training (prose:
:repo:`configs/prepared/stage3_train8m_v1/PROTOCOL.md`; binding:
:repo:`configs/prepared/stage3_train8m_v1/protocol_v2.json`):

* training on ``train8m``, 23,921,449 jets; selection on ``val50k_tail``; Test (9.0M)
  ``test3000k``, 8,970,477 jets (:ref:`data-splits`);
* arm A fixed learning rate, arm B windowed PBT, both as in :ref:`learning-rate-policies`:
  five members each, 50 epochs (250 member-epochs per arm), identical start, seed
  schedule and accepted training rows; the policy is the only difference;
* primary endpoint: final-10 current-best, B − A; a difference below the 0.002 pp policy
  margin is reported as within selection noise;
* Test (9.0M) opened only after both arms complete and pass the validity checks; the
  evaluated checkpoints are frozen by hash beforehand;
* determinism checks: same-named members identical across arms until a member's first
  copy in arm B, and the gate's state after training epoch 1 reproduced by both arms
  (:ref:`checkpoint-identity`); a failure is reported as "determinism not confirmed" and
  qualifies, but does not invalidate, the comparison;
* every launch re-verified the hashes of the protocol, configurations, data manifests,
  starting checkpoint and 29 execution files; every resume first checked the bundle it
  resumed from against a ledger of committed checkpoint hashes.

.. _full-epoch-gate:

Full-epoch gate
~~~~~~~~~~~~~~~

One real ``train8m`` epoch of the highest-learning-rate member must pass preregistered
checks (finite losses and metrics, step and row accounting, memory, timing, clean
termination) before the arms start. Attempt 1 failed because of a verifier defect.
Weaver's maximum gradient norm is taken over all steps, including the steps skipped by
the loss scaler for overflow (7 of 21,012); after unscaling, a skipped step's gradient is
non-finite, so the logged maximum was ``inf`` and the check rejected the epoch. The
check now accepts ``inf`` only if the number of skipped steps agrees between the log, the
run manifest and the data-audit accounting and is at least one; NaN, other non-finite
values and every other criterion fail as before, and no threshold changed
(:repo:`configs/prepared/stage3_train8m_v1/gate_revision_1.json`). Attempt 2 passed, and
its epoch reproduced attempt 1 bit for bit (model, optimizer and loss-scaler files).
Measured 2,473–2,496 s per member-epoch; projected campaign cost about 460 GPU-hours.

.. _execution-record:

Execution record
~~~~~~~~~~~~~~~~

The campaign ran on shared GPUs without a batch scheduler. GPUs are leased
cooperatively, and the campaign stops its own processes when the monitor detects an external allocation on a leased GPU.
Three interruptions occurred during training:

.. list-table::
   :header-rows: 1
   :widths: 40 26 34

   * - Interruption
     - Committed at the time
     - Handling
   * - Campaign processes terminated by the host's memory-pressure service
     - arm A, 18 epochs
     - launcher changed to run outside that service's scope; epoch 19 recomputed
   * - Processes outside the campaign allocated memory on GPUs leased to arm A
     - arm A, 47 epochs
     - campaign stopped; epoch 48 recomputed
   * - A process outside the campaign allocated memory on a GPU selected for arm B
       during its initial evaluation
     - arm A complete; arm B none
     - campaign stopped; initial evaluation repeated

Each resumption continued from the last committed epoch after the ledger check
(:ref:`restart-semantics`); an interrupted epoch is recomputed from its starting bundle
with the same seed and data order, and completed epochs are not retrained. Each arm
completed 250 member-epochs. The GPU-hours reported for each arm exclude time spent on interrupted attempts.

Two further stops occurred after training. The validation analysis first reported the
campaign invalid because of a verifier defect (:ref:`configuration-verification`); the
Test (9.0M) stayed closed. After the correction, five of the twelve Test (9.0M)
evaluations stopped because more evaluations were started in parallel than GPUs were
free and the bounded wait for a GPU expired. They were rerun; the seven completed
evaluations were reused after verification of their recorded hashes. Both selected endpoints
and seven Test (9.0M) roles in total completed on 25 October JST. The remaining five roles
and the descriptive Test (2.8M) evaluation finished on 3 November JST. The frozen
checkpoint list was identical on resumption. The freeze records a SHA-256 for the original
Validation analysis. The surviving copy was regenerated on resumption and has different
bytes. The audit independently matched the checkpoint inventory, actual selected states
and Test records. See the :repo:`checkpoint provenance ledger <audit/registry.md>`.

.. _determinism-verification:

Correction of the determinism checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two preregistered determinism checks originally compared SHA-256 hashes of the
model files. Identical states saved on different GPU indices are different files
(:ref:`checkpoint-identity`): the gate trained on one GPU, while the gate member in arm A
ran on another device index, so the gate check would have reported a mismatch for
identical states, and the lineage check would do so for members placed on different
devices in the two arms. Both checks now compare the full restart bundle in content —
model, optimizer and loss-scaler state — which also makes them stricter, since the
optimizer and loss scaler were not compared before. The correction was made after arm A
completed and before any arm-B generation, and does not depend on any PBT outcome.
Applied to the completed arm A, the gate member's bundle after training epoch 1 equals
the gate's in content although the files differ. Record:
:repo:`configs/prepared/stage3_train8m_v1/analysis_revision_1.json`.

.. _configuration-verification:

Correction of the configuration check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The required check that each arm's configuration equals the frozen protocol hashed the
configuration stored in the run manifest. After the initial evaluation the training
runner records the measured baseline value of the primary metric in that stored
configuration, so both arms failed the check although the fingerprints recorded at run
creation, and verified at every resume, equal the frozen ones and no other field
differed. The check now requires both the recorded fingerprint and the fingerprint of
the stored configuration, with exactly this baseline record undone (only if it equals
the initial evaluation), to equal the frozen fingerprint; any other difference fails.
The correction was made after both arms had completed and the validation analysis had
run once with this failure, but before any checkpoint selection was frozen or the sealed
test was opened; the arm endpoints computed by that run were not read. Record:
:repo:`configs/prepared/stage3_train8m_v1/analysis_revision_2.json`.

.. _supporting-studies:

Supporting studies
------------------

**Validation proxy.** Of nine frozen subsets of Validation (150k), tested on
38 checkpoints, the 60,000-jet representative subset had a rank correlation of 0.961
with the full set and an evaluation speedup of 5.3× in the qualification measurements.
Its direction of change agreed with the full set in 18 of 25 within-trajectory comparisons (72%). Summary:
:download:`qualification_summary.json <_static/proxy_validation/qualification_summary.json>`.

**Adaptive controller, shadow mode: not evaluable.** A rule-based controller read that
proxy after each of 96 generations of eight fixed-LR members and logged, without
applying, ×1.05 / ×0.95 proposals. It proposed two increases, both cancelled by a
configured bound, and no decreases. This run used the earlier contract (120,000 training
jets per generation, damped optimizer start). Audit:
:repo:`published/studies/controller-shadow-audit/report.md`.

.. _sub-epoch-restart-test:

**Sub-epoch restarts.** The original checkpoint lost Lookahead state. Trial 11 verified the
corrected restart on GPU. No reported PBT population used sub-epoch decisions (:doc:`ongoing`).

**Training from random initialization.** The later 800k run reached 0.378 on Validation.
Its optimizer setup, LR grid and BatchNorm policy also changed (`trial 20 <log.html#t20>`_).

.. _cost:

Cost
----

For the early 800k comparison with Validation (150k):

The 50-epoch fixed grid and windowed PBT used 16.16 and 15.89 recorded worker-hours.
Median times for most early runs were 225–233 s per member-epoch. The 100-epoch
windowed run and the seed-12345 every-epoch run had medians of 321 and 351 s. The
seed-22345 every-epoch run took 226 s. Training rows and scheduled validation passes
were matched within each cadence pair. The runs did not isolate the cause of timing differences.

.. _limitations:

Limitations
-----------

The reported intervals condition on the trained checkpoints and reused Test sample. The
`research report <overview.html#conclusions>`_ details the seed counts, baseline-search
budgets, repeated evaluations and exploratory decisions. Trial 10 used a separate Test
(9.0M) protocol. Its selected endpoints completed on October 25 JST. The remaining
final-member jobs and its descriptive Test (2.8M) evaluation finished on November 3.

.. _open-questions:

Open questions
--------------

The relative contributions of final decay and a higher LR range in trial 26, and the effect
of sub-epoch decisions on tagging, remain open. No training is in progress.
