Fine-Tuning a Particle Transformer for ILC Jet-Flavour Tagging
==============================================================

A pretrained Particle Transformer (ParT) separates b, c and light-quark jets in simulated ILC
events. This study fine-tunes it to lower the background mistag at fixed signal efficiency. It
has two research directions. They ask different questions and are documented separately.

.. raw:: html

   <div class="directions">
   <section class="direction" aria-labelledby="dir-tailselect">
   <h2 id="dir-tailselect">TailSelect <span class="tag">current</span></h2>
   <p><em>Which extra training jets lower the mistag at equal compute?</em></p>
   <p class="finding">Adding 200,000 tail jets per flavour beat adding 200,000 random jets by
   3.68 log % (standard error 0.38), at all eight working points.</p>
   <ul>
   <li>Pre-registered, six seeds, mixture and compute matched.</li>
   <li>200,000 tail plus 400,000 random jets beat 600,000 random jets by 1.85 log % (standard error 0.35).</li>
   <li>Evaluation on unseen rows of the same simulated production, not independent events.</li>
   </ul>
   <p><a href="tailselect.html">Read the TailSelect page</a></p>
   </section>
   <section class="direction" aria-labelledby="dir-pbt">
   <h2 id="dir-pbt">Adaptive learning rates (PBT) <span class="tag archive">Phase I, complete</span></h2>
   <p><em>Does Population Based Training of the learning rate beat standard training?</em></p>
   <p class="finding">No reliable gain: 0.81% better than standard ParT with Training (800k), 10.8% worse with Training (8M).</p>
   <ul>
   <li>Against a tuned constant-LR grid the 800k gain was 0.03% to 0.94%.</li>
   <li>With Training (8M) the deficit was 1.2% after later changes (scan) and 2.7% (later single model).</li>
   <li>Averaging two standard models lowered the mistag by 5.01% against the better one.</li>
   </ul>
   <p><a href="pbt.html">Read the PBT summary</a></p>
   </section>
   </div>

The TailSelect numbers are in log %, the PBT numbers in relative % (:doc:`evaluation`). The
TailSelect evaluation jets were unseen rows, not independent events. A comparison of TailSelect
with established methods is under independent review and is not reported here.

Research directions
-------------------

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Research directions

   tailselect
   pbt

* :doc:`tailselect`: origin of the pretrained model, method, verified results, prior work,
  limitations and the status of the comparison with established methods.
* :doc:`pbt`: question, main comparisons and what the evidence does not show.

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

PBT records (Phase I archive)
-----------------------------

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: PBT records (Phase I)

   report
   results
   ongoing

* The `research progress report <overview.html>`_ (web page, July–November 2026) follows the Phase I
  questions, decisions and results.
* The `experiment log <log.html>`_ lists the 33 Phase I trials with dates, configurations,
  measurements and checkpoint provenance.
* :doc:`report`: every Phase I trial in time order.
* :doc:`results`: all completed Phase I comparisons, the 8M study, supporting studies and
  limitations.
* :doc:`ongoing`: Phase I follow-up studies (all complete or stopped).

This site was built from commit |build_commit| on |today|.
