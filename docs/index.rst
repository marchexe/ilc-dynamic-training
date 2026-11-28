Adaptive Learning-Rate Training for ILC Jet-Flavour Tagging
===========================================================

A pretrained Particle Transformer (ParT) separates b, c and light-quark jets in simulated
ILC events. The study asks whether Population Based Training (PBT) can improve the learning-rate
schedule during fine-tuning.

* The `research report <overview.html>`_ follows the questions, decisions and results from July
  through November 2026.
* The `experiment log <log.html>`_ lists all 33 trials with dates, configurations, measurements
  and checkpoint provenance.

With Training (800k), PBT reduced Test mistag by 0.81% against standard ParT on average over
three seeds. The smallest gain against a constant-LR grid was 0.03%. With Training (8M), PBT
was 10.8% worse than the initial standard scan on one seed. Expanding the reference increased
the deficit to 12.4%, and subsequent PBT changes narrowed it to 2.7%. Averaging the predictions
of two standard models gave a 5.01% mean reduction against the better component over three
seeds. Each change is relative to its stated comparator. Training sample names count source
entries per flavour file. Repeated use of Test (2.8M) informed later choices.

Contents
--------

.. toctree::
   :maxdepth: 1

   report
   results
   ongoing
   method
   evaluation
   reproducibility

* :doc:`report`: every trial in time order, with dates, configuration, short results and an
  interpretation.
* :doc:`results`: all completed comparisons, the 8M study, supporting studies and limitations.
* :doc:`ongoing`: completed technical checks and open research questions.
* :doc:`method`: data, model, training and the learning-rate policies.
* :doc:`evaluation`: splits, metrics, endpoints and statistical rules used everywhere.
* :doc:`reproducibility`: repository map, commands, experiment records and history.
