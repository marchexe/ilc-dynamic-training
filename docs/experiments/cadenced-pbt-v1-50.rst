Every-Epoch PBT — 50 epochs
===========================

Every-epoch PBT (``cadenced_pbt_v1`` with an adaptation interval of one epoch), seed 12345: copy and
learning-rate mutation opportunities after completed epochs 2–49, five members and 50 training epochs. The matched every-five-epochs control and the second seed are reported in
:doc:`../results`; their Validation ranking reverses on Test for both seeds. On 12 October JST this run’s selected
checkpoint reached ``0.317738`` on Test (2.8M).

Primary results
---------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Quantity
     - Recorded value
   * - Final-10 current-best validation mean
     - ``0.3323913294200741``
   * - Global-best validation value
     - ``0.3309306510368319``
   * - Global-best training epoch / Weaver epoch
     - ``42`` / ``59``
   * - Global-best member / LR
     - ``lr_5_75e-6`` / ``1.9200000000000003e-05``
   * - Final-best member / score
     - ``lr_8_5e-6`` / ``0.3330581809576899``

Method and dynamics
-------------------

* Generation length: one epoch.
* Copy and LR mutation opportunity: after each completed training epoch from 2 through 49.
* Initialization: pretrained epoch 17; training seed ``12345``.
* Exploit / mutation / copy-only counts: ``32`` / ``28`` / ``4``.
* Initial-lineage collapse: completed epoch ``5``.
* Five unique live learning rates remained present at every completed epoch.

The figures describe recorded temporal relationships and do not claim that a particular learning-rate mutation caused a later performance improvement.

Performance progression
-----------------------

.. image:: ../../published/experiments/cadenced-pbt-v1-50/plots/01_performance_progression.png
   :alt: Cadenced PBT v1 — 50 epochs — performance progression

Population learning rates
-------------------------

.. image:: ../../published/experiments/cadenced-pbt-v1-50/plots/02_population_lr_trajectories.png
   :alt: Cadenced PBT v1 — 50 epochs — population learning-rate trajectories

Post-boundary LR changes take effect in the following training epoch.

Global-best LR lineage
----------------------

.. image:: ../../published/experiments/cadenced-pbt-v1-50/plots/03_global_best_lr_lineage.png
   :alt: Cadenced PBT v1 — 50 epochs — global-best learning-rate lineage

Physics performance
-------------------

.. image:: ../../published/experiments/cadenced-pbt-v1-50/plots/physics_performance.png
   :alt: Cadenced PBT v1 — 50 epochs — physics performance

.. image:: ../../published/experiments/cadenced-pbt-v1-50/plots/background_efficiency_curves.png
   :alt: Cadenced PBT v1 — 50 epochs — background efficiency curves

Both physics figures show the checkpoint selected by the primary Validation (150k) score,
member ``lr_5_75e-6`` at training epoch 42 (generation 41, Weaver epoch 59).
The auxiliary physics ranking selected ``lr_14e-6`` at training epoch 43 (generation 42).

Metrics and history
-------------------

* :download:`Recorded metrics <../../published/experiments/cadenced-pbt-v1-50/public/metrics.csv>`
* :download:`Learning-rate history <../../published/experiments/cadenced-pbt-v1-50/lr_history.csv>`
* :download:`Boundary decisions <../../published/experiments/cadenced-pbt-v1-50/decision_history.csv>`
* :download:`Applied exploit history <../../published/experiments/cadenced-pbt-v1-50/public/exploit_history.csv>`

Models
------

* ``global_best_state.pt`` — best checkpoint according to the primary validation metric, SHA256 ``ab44b098b5f7b11b4b730e4530e5c60d2c616387dbe2fd0761ee070ecf2c60f2``
* ``global_best_optimizer.pt`` — optimizer paired with the primary-metric global best, SHA256 ``d3afc5e126d7dac1398fc449b35ac7f1f6cca8e6e6e8a0b4e425ed02b73de35c``
* ``global_best_scaler.pt`` — AMP scaler paired with the primary-metric global best, SHA256 ``aed8e45e70dd8e00fa34c78942f17fbb24bb11056588b327fe641b57e10c938f``
* ``final_best_state.pt`` — top-ranked population member at the final horizon, SHA256 ``54e015db0508c45e1c3e95ebb39825ede4ad9cb6867f546c6ee6fd511489a8df``

Model files are local release assets and are intentionally excluded from the Pages build.

Provenance and reproducibility
------------------------------

* Run directory (local, not published): ``runs/pbt/cadenced_pbt_v1_50epochs``
* Source commit: ``90fa89d7eeb351fa2c787489f77faea286bbb31a``
* Source manifest SHA256: ``57dcee6b08b7e429adcee6c7c88e2af633fa1a932875bd340a1c88d577ab82a5``
* :download:`Resolved configuration <../../published/experiments/cadenced-pbt-v1-50/public/config.yaml>`
* :download:`Publication provenance <../../published/experiments/cadenced-pbt-v1-50/public/provenance.json>`
