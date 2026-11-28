Research History
================

Timeline
--------

Dates are JST. The `experiment log <log.html>`_ covers all 33 numbered trials.

* **Jul–Aug 2026, exploratory phase:** smooth-LR populations, a LinUCB controller,
  exploit-and-mutate and anchor-copy PBT, a learning-rate/mistag correlation study.
  These runs used an earlier contract (samples capped per epoch, damped optimizer
  start, BatchNorm not frozen at first) and are not comparable with :doc:`results`.
  The archived showcases and Git history record those earlier policies.
* **2026-09-16 to 09-19:** deterministic full-epoch contract; fixed-LR and windowed-PBT
  runs to 50 and 100 epochs.
* **2026-09-20 to 09-21:** validation-proxy qualification; adaptive controller replay and
  shadow audit.
* **2026-09-23 to 09-28:** every-epoch versus every-five-epochs PBT, two seeds; sub-epoch
  adaptation found blocked. :doc:`Interim report <archive/index>`, 2026-10-01.
* **2026-10-12:** Test (2.8M) evaluation.
* **2026-10-13:** large-dataset study preregistered and launched (:ref:`large-dataset-design`).
* **2026-10-14:** documentation reorganised; 100-epoch endpoint corrected.
* **2026-10-14 to 10-19:** large-dataset study, fixed-learning-rate arm completed after
  two interruptions; the PBT arm was interrupted before its first epoch and resumed on
  2026-10-19 (:ref:`execution-record`). Determinism checks corrected to compare
  checkpoint contents (:ref:`determinism-verification`).
* **2026-10-17 to 10-19:** full-state restart format for sub-epoch adaptation developed on
  a separate branch.
* **2026-10-21:** PBT arm completed; the validation analysis stopped on a
  configuration-check defect, corrected before Test (9.0M) was opened
  (:ref:`configuration-verification`).
* **2026-10-25 and 11-03:** selected Test (9.0M) results completed October 25. The remaining
  final checkpoints and descriptive Test (2.8M) results completed November 3 (:ref:`large-dataset-results`).
  The full-state GPU restart check also ran November 3 (:ref:`sub-epoch-adaptation`).
* **November 3–13:** higher constant-LR grids, the faster PBT policy, then a three-seed
  comparison with standard ParT using Validation (1M).
* **November 14–25:** scaling to Training (8M), probe and decay trials, then the prediction
  ensemble and follow-up checks.

Internal names
--------------

Directory, configuration and record names keep development labels, because frozen
records hash them.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Name in paths and records
     - Meaning
   * - Stage 2A, ``stage2a_holdout_v1``
     - Test (2.8M) evaluation
   * - Stage 2B, ``stage2b_train8m_v1``
     - ``train8m`` preparation and GPU smoke test
   * - Stage 3, ``stage3_train8m_v1``
     - large-dataset study
   * - Variant A / cadence5 control
     - every-epoch / every-five-epochs PBT
   * - Variant B
     - sub-epoch adaptation (implemented, not yet run)
   * - "control proxy", "full reference" for ``val50k_tail``
     - Validation (150k)
   * - generation
     - one full epoch in the main comparisons; a capped generation in #5 and a one-fifth slice in one #11 check

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Run directory (``runs/pbt/``, local)
     - Experiment
   * - ``foundation_fixed_lr_50epochs_20260916``
     - fixed-LR population, 50 epochs
   * - ``fixed_lr_continuation_20260917_lr_14e-6``, ``..._lr_8_5e-6``
     - fixed-LR members, epochs 51–100
   * - ``windowed_pbt_v2``, ``windowed_pbt_v2_100epochs``
     - windowed PBT, 50 and 100 epochs
   * - ``cadenced_pbt_v1_50epochs``, ``cadenced_pbt_v1_seed22345_50epochs``
     - every-epoch PBT, seeds 12345, 22345
   * - ``cadenced_pbt_v1_cadence5_50epochs``, ``cadenced_pbt_v1_cadence5_seed22345_50epochs``
     - every-five-epochs PBT, seeds 12345, 22345
   * - ``pretrained_fixed_lr_8gpu_representative60k_shadow``
     - controller shadow audit

.. toctree::
   :hidden:

   archive/index
