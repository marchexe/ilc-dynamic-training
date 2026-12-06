.. _tailselect:

Data-Centric Fine-Tuning: TailSelect
====================================

Since December 2026 the study has changed its question. It no longer asks *how* to train
(learning-rate schedules, PBT). It asks *which jets* to train on. The learning-rate work is
complete and is kept in the :ref:`archive <phase1-archive>`.

Each result on this page has one of three labels:

* **Verified**: the test design and decision rule were fixed before the runs. An independent
  check recomputed the result from the recorded predictions.
* **Exploratory**: an analysis chosen after the result was known. It suggests explanations but
  does not establish them.
* **Ongoing**: the runs are not complete. No result is reported.

Method
------

.. figure:: _static/tailselect/fig6_schematic.png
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
   :alt: Estimates and 95% intervals for T−R, R−B and T−B, with the six seed values as dots
   :width: 100%

   Registered contrasts. Large dot: mean over six seeds; bar: 95% interval; small dots: single
   seeds; grey band: the ±1 log % margin. :download:`PDF <_static/tailselect/fig1_contrasts.pdf>`

.. figure:: _static/tailselect/fig2_working_points.png
   :alt: T−R and R−B at each of the eight working points; all values are negative
   :width: 100%

   T − R and R − B at each working point, mean over six seeds with ±1.96 standard errors.
   T − R is negative at all eight working points.
   :download:`PDF <_static/tailselect/fig2_working_points.pdf>`

Exploratory findings
--------------------

* On a separate set of unused development jets, T − R was −3.72 ± 0.41 log %. This repeats
  the registered value but uses the same production.
* A large part of the gain (27–77%, depending on the working point) is at jets that the
  *starting* model classified correctly. Fine-tuning with random jets makes some of them new
  mistags; fine-tuning with tail jets makes fewer of them. This split was chosen after the
  result was known.
* In practice the tail is close to one loose working point per flavour. For b and light jets it
  is almost the same set as the "hardest examples" by a generic difficulty score (EL2N). For c
  jets the two sets differ.

Relation to earlier work
------------------------

Training on difficult examples and correcting the mixture with weights are established ideas:
hard-example mining in object detection, importance sampling in survey statistics and Monte
Carlo, and data pruning by difficulty scores. The contribution here is narrower. It is a
controlled test, with the same expected mixture and compute, of operating-point-aware data
selection for jet-flavour tagging, with a pre-registered decision rule.

Limitations
-----------

* One simulation (SGV), one architecture (ParT) and one training size (800k).
* The evaluation jets are unseen rows of the same production, not independent events.
* The mechanism is not established: the gain can come from the selection or from more distinct
  difficult jets.
* No model weights are published.

Ongoing: follow-up control
--------------------------

A second registered campaign, with six seeds, is running. It asks whether the gain needs the
tail selection or only more added jets. It compares 600,000 random added jets, 200,000 tail
jets plus 400,000 random jets, and a repeat of TailSelect. The result will be added here after
its independent check.
