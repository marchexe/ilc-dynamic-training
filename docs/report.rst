.. _report:

Phase I research report and trial records
=========================================

The `Research Report <overview.html>`_ follows the five experimental questions. The
`Experiment Log <log.html>`_ records the configuration, results, interpretation and source
records for each trial. These replace the abbreviated November 26 summary.

.. _report-step-1:

* `Initial constant-LR comparison <overview.html#phase-1>`_

.. _report-step-2:

* `Retuning the constant-LR baseline <overview.html#phase-2>`_

.. _report-step-3:

* `PBT and standard ParT with Training (800k) <overview.html#phase-3>`_

.. _report-step-4:

* `Scaling to Training (8M) <overview.html#phase-4>`_

.. _report-step-5:

* `Ensembling and follow-up checks <overview.html#phase-5>`_

.. _report-interpretation:
.. _report-corrections:
.. _report-open:

See the `conclusions and limitations <overview.html#conclusions>`_ for the effects of baseline
tuning, the one-seed 8M comparisons and repeated Test use.

.. _report-terms:

See `setup and definitions <overview.html#setup-definitions>`_ for sample sizes, metrics and budgets.

.. _report-details:
.. _report-trials:

All trials
----------

July and August covered implementation and debugging. The numbered trials began in September.
Dates below are JST. The log also distinguishes training from checkpoint evaluation dates.
The :download:`33-trial table with interpretations (CSV) <../published/results/report/trials.csv>`
gives each configuration, result, comparator and interpretation in a single row.

.. include:: report_trials.inc

.. _report-runs:

Run records
-----------

The table covers the 42 numbered-trial population and diagnostic manifests. Branches and
evaluation-only analyses have separate records in the log. GPU-hours sum timed workers and
probe jobs. The LR column shows the start rate for standard ParT and the selected rate for PBT.
The final column is the Test (2.8M) result for the selected checkpoint where available.
Download :download:`the run table <../published/results/report/runs.csv>` or
:download:`the full checkpoint and evaluation registry <../published/results/report/registry.json>`.

.. include:: report_runs.inc
