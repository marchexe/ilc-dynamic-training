Archived Reports
================

The :download:`1 October 2026 interim report <PBT_INTERIM_TECHNICAL_STATUS.md>`
describes trials 6 and 7 as they stood on that date. Internal names are explained in
:doc:`../history`.

Every-epoch PBT had a lower mean of the last ten per-epoch Validation (150k) population
minima than five-epoch PBT on both seeds. On 12 October JST, the Validation-selected
checkpoints reversed that ranking on Test (2.8M) for both seeds. The two comparisons
use different endpoints. See :ref:`adaptation-frequency`.

.. image:: ../_static/results/pbt_interim_final10_matched_seeds.png
   :alt: Final-10 Validation population means for every-epoch and five-epoch PBT, paired by training seed
   :width: 70%

.. image:: ../_static/results/pbt_interim_current_best_trajectories.png
   :alt: Lowest Validation score among the five members at each training epoch, for both cadences and seeds
   :width: 100%

The interim report also recorded a CPU restart problem with the original Lookahead
checkpoint. On 3 November JST, trial 11 reproduced an uninterrupted GPU training epoch
with five restarted slices after saving the full optimizer state and data position.
Those checks used one model and did not measure the tagging performance of sub-epoch
PBT decisions. See the :ref:`restart test results <sub-epoch-restart-test>`.

:download:`Interim metrics and provenance <../_static/results/pbt_interim_metrics.json>`
and the :download:`copy-count and ancestry figure <../_static/results/pbt_interim_behavior_summary.png>`
accompany the archived report.
