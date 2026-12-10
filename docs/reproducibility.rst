Reproducibility and Experiment Records
======================================

.. toctree::
   :maxdepth: 1

   experiments
   history

Repository map
--------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Path
     - Content
   * - :repo:`networks`, :repo:`weaver-core`
     - model; vendored and patched Weaver
   * - :repo:`scripts/training/pbt`
     - population training engine: ``planning/`` policies, ``state/`` checkpoints and
       continuation, ``execution/`` Weaver processes, ``reporting/`` endpoints and
       reports, ``runner.py``
   * - :repo:`scripts/launch/experiment.py`
     - start and resume a run from a configuration
   * - :repo:`scripts/validation`
     - run verifiers, checkpoint evaluation, proxy construction and qualification
   * - :repo:`scripts/experiments`
     - campaign launchers: ``stage2a`` Test (2.8M) evaluation, ``stage2b`` ``train8m``
       preparation, ``stage3`` large-dataset study (names: :doc:`history`)
   * - :repo:`scripts/publish`, :repo:`scripts/reports`
     - exporters for ``published/``; plotting library
   * - :repo:`scripts/research`, :repo:`scripts/data`, :repo:`scripts/cluster`
     - audit tools; dataset conversion; GPU status
   * - :head:`scripts/research/tailselect`, :head:`scripts/research/tailall`,
       :head:`scripts/research/measurement`
     - TailSelect selection, inference, readout and verification; shared statistics library
       (cluster launchers not included)
   * - :head:`configs/prepared/tailselect`, :head:`configs/prepared/tailall`
     - registered TailSelect protocols; evidence tables in
       :head:`published/results/tailselect` (:doc:`tailselect`)
   * - :repo:`configs/experiments`
     - configurations of the reported experiments and smoke tests
   * - :repo:`configs/prepared`
     - frozen protocols and preparation records, one directory per study
   * - :repo:`configs/site.example.json`
     - template for machine-specific settings, copied to the untracked
       ``configs/local/site.json``
   * - :repo:`datasets/manifests`
     - row counts and hashes of the local datasets
   * - :repo:`published`
     - ``results/`` tables and figures, ``experiments/`` run records, ``studies/`` audits
   * - :repo:`tests`
     - unit, integration and provenance tests

Data, checkpoints and run directories are not tracked; manifests and protocols record
their hashes.

Commands
--------

.. code-block:: sh

   # Environment (Python 3.10, GPU node)
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt -c requirements-lock.txt
   cp configs/site.example.json configs/local/site.json

   # Inspect, start and resume a run
   .venv/bin/python scripts/training/run_pbt.py --config <config.yaml> --dry-run
   .venv/bin/python scripts/launch/experiment.py start  --config <config.yaml>
   .venv/bin/python scripts/launch/experiment.py resume --config <config.yaml>

   # Large-dataset study (read-only modes)
   bash scripts/experiments/run_stage3_train8m.sh --dry-run
   bash scripts/experiments/run_stage3_train8m.sh --status

   # Verify
   .venv/bin/python -m unittest discover -s tests -t .
   .venv/bin/python scripts/validation/verify_fixed_lr.py runs/pbt/<run>   # any completed run
   .venv/bin/python scripts/validation/verify_stage2a_provenance.py        # Test (2.8M) evaluation

   # Publish
   .venv/bin/python scripts/publish/export_results_summary.py
   .venv/bin/python scripts/publish/export_large_dataset_results.py
   .venv/bin/python scripts/publish/export_run.py runs/pbt/<run> --slug <slug> --title "<title>"
   .venv/bin/python scripts/publish/public_copies.py

   # Documentation
   .venv/bin/python -m sphinx -n -W -b html docs docs/_build/html

The supervisor report and log rebuild from the exported checkpoint registry and figure
inputs. With the project Python environment active, run these commands from the
repository root. The originals check also requires the local experiment archives.

.. code-block:: sh

   python scripts/reports/report_data.py --offline
   python scripts/reports/publication_figures.py
   python scripts/reports/build_report.py
   python scripts/reports/build_log.py
   python scripts/reports/export_report_trials.py
   sphinx-build -W -b html docs /tmp/ilc-report-html
   python scripts/reports/check_report.py --html /tmp/ilc-report-html --figures
   # With the original runs mounted
   python scripts/reports/check_report.py --originals

:repo:`AUDIT_STATUS.md` gives the CPU prediction, bootstrap and browser replay commands.
The :ref:`report-runs` downloads contain the run table and the full registry.

Phase II records (TailSelect)
-----------------------------

Each verified TailSelect campaign has a path-free summary record:
:head:`published/results/tailselect/tailselect_summary.json` and
:head:`published/results/tailselect/tailall_summary.json`. A record contains, for every
registered contrast, the per-seed values, the event-sampling standard error, the training
standard deviation that was used, the interval and its definition, the registered outcome, and
the verification verdict with the registration identifiers. Predictions, paths and evaluation
rows are not published.

Every published number follows from the record with the registered rule:

* estimate: mean of the per-seed values :math:`d_s` (log %, negative = fewer mistags);
* training spread: :math:`\sigma = \max(\sqrt{2}\times 0.54,\ \mathrm{SD}(d_s))` log %;
* standard error: :math:`\mathrm{SE} = \sqrt{\mathrm{SE}_\mathrm{event}^2 + \sigma^2/n}` with
  :math:`n` seeds;
* interval: estimate :math:`\pm z\,\mathrm{SE}`, with the normal quantile :math:`z` of the level
  stated in ``interval_definition``;
* outcome: "practically better" if the whole interval is below −1 log %.

The following script needs only the Python standard library. Run it from the repository root;
it recomputes the estimates, standard errors and intervals and prints them next to the recorded
intervals. They agree to within 0.01 log %, because the record stores its inputs rounded to three
decimals.

.. code-block:: python

   import json, math, statistics as st
   from pathlib import Path

   for camp in ("tailselect", "tailall"):
       rec = json.loads(Path(f"published/results/tailselect/{camp}_summary.json").read_text())
       for group in ("primary", "secondary"):
           for name, c in rec[group].items():
               d = list(c["per_seed_log_percent"].values())
               sigma = max(math.sqrt(2) * 0.54, st.stdev(d))
               se = math.sqrt(c["event_se"] ** 2 + sigma ** 2 / len(d))
               level = float(c["interval_definition"].rsplit("level ", 1)[1].rstrip(")"))
               z = st.NormalDist().inv_cdf(0.5 + level / 2)
               est = st.mean(d)
               print(f"{camp:10s} {name:5s} {est:+.2f} SE {se:.2f} "
                     f"[{est - z * se:+.2f}, {est + z * se:+.2f}]  recorded {c['interval']}")

Completed runs are never modified. A continuation is a new run that pins the source
manifest hash. Frozen protocols are never edited; changes are recorded as revisions citing
the original hash (for example :repo:`configs/prepared/stage3_train8m_v1/gate_revision_1.json`,
:repo:`configs/prepared/stage3_train8m_v1/analysis_revision_2.json` and
:repo:`configs/prepared/stage3_train8m_v1/execution_revision_1.json`).
