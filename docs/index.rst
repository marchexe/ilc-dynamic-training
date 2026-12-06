Fine-Tuning a Particle Transformer for ILC Jet-Flavour Tagging
==============================================================

A pretrained Particle Transformer (ParT) separates b, c and light-quark jets in simulated ILC
events. The study fine-tunes it to lower the background mistag at fixed signal efficiency.

**Current work: which jets to train on.** TailSelect adds 200,000 unused simulated jets per
flavour from the *tail*: background jets that the starting model scores close to the working-point
cuts. Weights keep the expected training mixture and the compute the same as adding 200,000 random
jets. In a pre-registered comparison over six seeds, TailSelect lowered the composite mistag by
3.68 log % (standard error 0.38) against random addition, at all eight working points. The
evaluation jets were unseen rows of the same simulated production, not independent events. A
follow-up control is running. See :doc:`tailselect`.

**Phase I (July–November 2026): how to train.** Population Based Training (PBT) of the learning
rate gave no reliable gain. With Training (800k), PBT reduced Test mistag by 0.81% against
standard ParT on average over three seeds; the smallest gain against a constant-LR grid was 0.03%.
With Training (8M), PBT was 10.8% worse than the initial standard scan on one seed, and 2.7% worse
after later changes. Averaging the predictions of two standard models gave a 5.01% mean reduction
against the better component over three seeds. These results are complete and kept in the
:ref:`archive <phase1-archive>`.

Current
-------

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Current

   tailselect

* :doc:`tailselect`: origin of the pretrained model, method, verified result, prior work,
  limitations and the running follow-up.

Shared definitions
------------------

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Shared definitions

   method
   evaluation
   reproducibility

* :doc:`method`: data, model and training.
* :doc:`evaluation`: data splits, metrics, endpoints and statistical rules.
* :doc:`reproducibility`: repository map, commands, experiment records and history.

.. _phase1-archive:

Phase I archive: adaptive learning rates
----------------------------------------

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Phase I archive

   report
   results
   ongoing

* The `research report <overview.html>`_ follows the Phase I questions, decisions and results.
* The `experiment log <log.html>`_ lists the 33 Phase I trials with dates, configurations,
  measurements and checkpoint provenance.
* :doc:`report`: every Phase I trial in time order.
* :doc:`results`: all completed Phase I comparisons, the 8M study, supporting studies and
  limitations.
* :doc:`ongoing`: Phase I follow-up studies (all complete or stopped).
