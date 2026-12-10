.. _tailselect:

Data-Centric Fine-Tuning: TailSelect
====================================

Since December 2026 the study has changed its question. It no longer asks *how* to train
(learning-rate schedules, PBT). It asks *which jets* to train on. The learning-rate work is
complete and is kept in the :ref:`archive <phase1-archive>`.

This page reports only **verified** results. For these, the test design and decision rule
were fixed before the runs, and an independent check recomputed the result from the recorded
predictions. Work that is still running is marked **ongoing** and has no result yet. The
numbers on this page, with the per-seed values and the registration identifiers, are in
:head:`published/results/tailselect/tailselect_summary.json` and
:head:`published/results/tailselect/tailall_summary.json`.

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
* The evaluation jets are unseen rows of the same production, not independent events. They come
  from the same generated samples as the pool. If jets of one event are split between the pool
  and the evaluation rows, the selection could gain through correlated partner jets. That
  would inflate the effect sizes themselves, not only their precision. Only independently
  generated events can exclude this.
* All runs fine-tune from one starting checkpoint, and the same checkpoint defines the tail.
  A second starting model has not been tested.
* Why it works is not established. The follow-up below favours more distinct difficult jets
  over general regularisation, but whether *difficulty* matters, rather than diversity of any
  added subset, has not been tested.
* Fine-tuned model weights are not published. The repository contains the pretrained starting
  checkpoint of the supervising group (``checkpoints/pretrained/``).

Follow-up control: tail jets against more random jets (verified)
-----------------------------------------------------------------

A second registered campaign (six seeds, 18 runs, the same evaluation rows) asked whether the
gain needs the tail selection or only more added jets. All arms have the same compute and the
same expected training mixture:

* **D**: Training (800k) plus 600,000 random unused jets per flavour.
* **M**: Training (800k) plus 200,000 tail jets and 400,000 random jets per flavour.
* **T2**: a repeat of TailSelect (T). It reproduced T bit for bit on all six seeds.

.. list-table::
   :header-rows: 1
   :widths: 30 20 15 35

   * - Comparison
     - Change (log %)
     - Standard error
     - Registered outcome
   * - M vs D (primary)
     - −1.85
     - 0.35
     - practically better
   * - T2 vs D
     - −1.06
     - 0.35
     - better; size unresolved (not robust, see below)
   * - M vs T2
     - −0.79
     - 0.33
     - better; size unresolved (not robust, see below)

M − D is negative at all eight working points. With the registered normal-quantile rule its 95%
interval is −2.54 to −1.17 log %, entirely below the −1 log % margin. With a more conservative
t-quantile for six seeds the upper end would be −0.96, so the "practically better" outcome
depends on the registered quantile.

The intervals of the two secondary comparisons are simultaneous over both. Adding the 200,000
tail jets alone (T2) gave fewer mistags than adding 600,000 random jets (D), by 1.06 log %, but
the size of this difference is not resolved: its interval (−1.85 to −0.27 log %) extends to both
sides of the −1 log % margin, and with a t-quantile it includes zero, as does the interval of
M vs T2. These data therefore do not show that 200,000 tail jets are equivalent to, or
practically better than, 600,000 random jets. The random comparison is also limited to 600,000
added jets per flavour by the data loader.

Protocols, code and evidence tables
-----------------------------------

Each verified number on this page can be traced to a registered protocol and a table.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - What
     - Where
   * - Registered protocols (frozen before the runs)
     - :head:`configs/prepared/tailselect/protocol.json` and
       :head:`configs/prepared/tailall/protocol.json`. Their SHA-256 values are the
       ``protocol_sha256`` fields of the summaries below. Each folder also has the per-run
       configurations (``runs/``), the data manifest and the frozen file hashes (``FREEZE.sha256``).
   * - Selection, inference, readout and verification code
     - :head:`scripts/research/tailselect`, :head:`scripts/research/tailall` and the shared
       statistics library :head:`scripts/research/measurement`. The cluster launchers are not
       included. They depend on the local GPU set-up, and ``FREEZE.sha256`` still lists them.
   * - Evidence tables
     - :head:`published/results/tailselect/contrasts.csv` (one row per registered contrast:
       estimate, standard errors, interval, outcome, protocol hash) and
       :head:`published/results/tailselect/per_seed.csv` (one row per contrast and seed), written
       by :head:`scripts/publish/export_tailselect_tables.py` from the summaries
       :head:`published/results/tailselect/tailselect_summary.json` and
       :head:`published/results/tailselect/tailall_summary.json`.

The per-jet predictions, the model weights and the simulated samples are not published.

Comparison with established methods: not yet reported
-----------------------------------------------------

A third registered campaign compares TailSelect with adding the whole tail, with selection by
a standard difficulty score (EL2N), with oversampling of difficult jets and with a focal loss.
It is under independent review. No result of this campaign is reported on this site.
