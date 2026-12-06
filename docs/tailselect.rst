.. _tailselect:

Data-Centric Fine-Tuning: TailSelect
====================================

Since December 2026 the study has changed its question. It no longer asks *how* to train
(learning-rate schedules, PBT). It asks *which jets* to train on. The learning-rate work is
complete and is kept in the :ref:`archive <phase1-archive>`.

This page reports only **verified** results. For these, the test design and decision rule
were fixed before the runs, and an independent check recomputed the result from the recorded
predictions. Work that is still running is marked **ongoing** and has no result yet.

Origin of the model and our contribution
-----------------------------------------

* **Architecture and software (prior work).** The tagger is the Particle Transformer (ParT) of
  H. Qu, C. Li and S. Qian, *Particle Transformer for Jet Tagging*, ICML 2022
  (`arXiv:2202.03772 <https://arxiv.org/abs/2202.03772>`_). Training uses the Weaver framework by
  the same authors (`weaver-core <https://github.com/hqucms/weaver-core>`_), vendored with patches
  in this repository.
* **Pretrained model (prior work, not trained in this project).** All fine-tuning starts from a
  ParT checkpoint that our supervising group pretrained for ILC b/c/light tagging. We used its
  epoch-17 state, trained on an earlier (2025-02) SGV sample (:ref:`data-and-model`).
* **Simulation (prior work).** Events are simulated with the SGV fast detector simulation
  (M. Berggren, `arXiv:1203.0217 <https://arxiv.org/abs/1203.0217>`_).
* **This project.** We designed and ran the fine-tuning studies on this site: the learning-rate
  studies (Phase I archive), the TailSelect data-selection method and its compute- and
  mixture-matched comparison, and the evaluation protocol with its pre-registered decision rule.

Method
------

.. figure:: _static/tailselect/fig6_schematic.png
   :target: _static/tailselect/fig6_schematic.png
   :alt: Six steps: unused pool, score once, working-point tail, uniform draw, weights, fine-tune
   :width: 100%

   TailSelect in six steps. The comparison method (R) adds the same number of random jets.

1. Take simulated jets from the same production that the Training (800k) sample does not use.
2. Score them once with the starting model. This is the pretrained checkpoint where fine-tuning
   also starts.
3. Mark the *tail*. A background jet is in the tail if, at one or more of the eight working
   points, its score is above the cut that gives five times the starting model's mistag.
4. Draw 200,000 jets per flavour at random from the tail. Add them to Training (800k).
5. Give each jet a weight so that the expected training mixture is the same as when 200,000
   random jets are added. Only *which* jets are distinct changes. The number of training steps
   and the compute are the same.
6. Fine-tune as usual.

The extra cost is one forward pass over the pool, about 6% of the GPU time of one fine-tuning
run.

Registered comparison (verified)
--------------------------------

Three methods, six training seeds each, 18 runs:

* **B**: Training (800k) only.
* **R**: Training (800k) plus 200,000 random unused jets per flavour.
* **T**: Training (800k) plus 200,000 tail jets per flavour (TailSelect).

The evaluation used 2 million jets per flavour. These jets were never used for training, for
checkpoint selection or for any other decision in these runs. They come from the same generated
samples as the training jets, so they are *unseen rows*, not verified independent events.
Test (2.8M) and Test (9.0M) were not used.

Changes are in log %: 100 × ln(new composite / old composite). −3.7 log % is about 3.6% fewer
mistags. The pre-registered decision rule used a practical margin of ±1 log %.

.. list-table::
   :header-rows: 1
   :widths: 30 20 15 35

   * - Comparison
     - Change (log %)
     - Standard error
     - Registered outcome
   * - T vs R (primary)
     - −3.68
     - 0.38
     - practically better
   * - R vs B
     - −2.41
     - 0.36
     - practically better
   * - T vs B
     - −6.09
     - 0.42
     - practically better

.. figure:: _static/tailselect/fig1_contrasts.png
   :target: _static/tailselect/fig1_contrasts.png
   :alt: Estimates and 95% intervals for T−R, R−B and T−B, with the six seed values as dots
   :width: 100%

   Registered contrasts. Large dot: mean over six seeds; bar: 95% interval; small dots: single
   seeds; grey band: the ±1 log % margin. :download:`PDF <_static/tailselect/fig1_contrasts.pdf>`

.. figure:: _static/tailselect/fig2_working_points.png
   :target: _static/tailselect/fig2_working_points.png
   :alt: T−R and R−B at each of the eight working points; all values are negative
   :width: 100%

   T − R and R − B at each working point, mean over six seeds with ±1.96 standard errors.
   T − R is negative at all eight working points.
   :download:`PDF <_static/tailselect/fig2_working_points.pdf>`

Relation to earlier work
------------------------

Training on difficult examples and correcting the training mixture with weights are
established ideas. TailSelect builds on them and does not claim to introduce them:

* bootstrapping of hard negatives at a target false-positive rate (Viola and Jones, 2001) and
  online hard-example mining (Shrivastava, Gupta and Girshick, CVPR 2016,
  `arXiv:1604.03540 <https://arxiv.org/abs/1604.03540>`_);
* importance sampling with unbiased weights, in survey statistics (Horvitz and Thompson, 1952)
  and for neural-network training (Katharopoulos and Fleuret, ICML 2018,
  `arXiv:1803.00942 <https://arxiv.org/abs/1803.00942>`_);
* data selection and pruning by example difficulty, for example EL2N (Paul, Ganguli and
  Dziugaite, NeurIPS 2021, `arXiv:2107.07075 <https://arxiv.org/abs/2107.07075>`_).

Our contribution is narrower. It is a controlled test of selection by working point for
jet-flavour tagging: the expected mixture and the compute are the same as for random
addition, the scoring model is the fine-tuning start point, and the decision rule was
fixed before the runs.

Limitations
-----------

* One simulation (SGV), one architecture (ParT) and one training size (800k).
* The evaluation jets are unseen rows of the same production, not independent events.
* Why it works is not established. The gain can come from the selection itself or from more
  distinct difficult jets.
* No model weights are published.

Ongoing: follow-up control
--------------------------

A second registered campaign, with six seeds, is running. It asks whether the gain needs the
tail selection or only more added jets. It compares 600,000 random added jets, 200,000 tail
jets plus 400,000 random jets, and a repeat of TailSelect. The result will be added here after
its independent check.
