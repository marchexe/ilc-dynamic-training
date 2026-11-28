"""Reader-facing text of the research report (docs/_extra/overview.html), rendered by build_report.py.

The checkpoint registry, original run and evaluation records, and tracked figure data supply the results. Trial numbers are
those of the experiment log. Wording rules: HANDOVER.md. {fig:<key>} is replaced by the figure number at build time.
Each chapter follows one reading order: question → answer → evidence (figure or table, explanation beside it) →
interpretation → experiment table → supporting experiments (collapsed) → next decision.
"""
GH = 'https://github.com/marchexe/ilc-dynamic-training/blob/main/'

TITLE = 'Adapting the learning rate with PBT when fine-tuning ParT'
DEK = ('Experiments with a pretrained Particle Transformer for jet-flavour '
       'tagging, July–November 2026')
META = [('Trials', '33 across five research stages'), ('Research status', '26 November 2026 (no run in progress)'),
        ('Report revised', '29 November 2026'),
        ('Records', '<a href="log.html">experiment log</a> · <a href="results.html">detailed results</a> · '
                    '<a href="#setup-definitions">definitions</a>')]

QUESTION = ('Can Population Based Training (PBT) reduce jet mistag compared with the standard ParT recipe '
            'when each method trains five models for 50 epochs?')

OUTCOMES = [
    ('−0.81%', 'PBT vs standard ParT', 'Training (800k) · three seeds',
     'PBT improved on every seed. The 95% Test-sample interval for the mean reduction was 0.34–1.34%.'),
    ('+2.7%', 'Best tested PBT vs expanded standard ParT', 'Training (8M) · one seed',
     'Original PBT was 10.8% worse against five models and 12.4% worse against the expanded reference.'),
    ('−5.01%', 'Two-model ensemble vs its better component', 'Training (8M) · three seeds',
     'The mean reduction interval was 4.17–5.84%, at two forward passes per jet.'),
]

# Figure 1 links each dated chapter to the decision that motivated the next one.
TIMELINE = dict(
    title='How the investigation evolved',
    pre=('Jul – Aug', 'Implementation and debugging. Two defects were fixed. Results from this period are excluded.'),
    stages=[
        ('Initial PBT experiments', 'The best constant LR repeatedly sat at the grid boundary. Higher constant rates could explain the apparent PBT advantage.'),
        ('Baseline retuning', 'Higher rates narrowed the gap. A change of seed and grid reversed the ranking, motivating a controlled comparison with three seeds.'),
        ('Controlled comparison', 'PBT edged out standard ParT on all three seeds. Would the gain survive a tenfold increase in training data?'),
        ('Scaling and corrective experiments', 'PBT fell behind at 8M. Two corrective experiments narrowed the deficit, prompting a search for gains outside the LR schedule.'),
        ('Model ensembling', 'Averaging two independently trained standard models improved on their better component on each of three seeds.'),
    ])

_PBT_TABLE = (
    '<table class="par"><thead><tr><th></th><th>windowed PBT (#3, #4, #10)</th><th>fast PBT (#15 onward)</th></tr></thead>'
    '<tbody><tr><td>decision every</td><td>5 epochs</td><td>2 epochs</td></tr>'
    '<tr><td>ranked on the mean of</td><td>last 3 epochs</td><td>last 2 epochs</td></tr>'
    '<tr><td>new LR</td><td>×0.8 or ×1.2</td><td>×0.5 or ×2</td></tr>'
    '<tr><td>LR bounds</td><td>2×10⁻⁶–3×10⁻⁵</td><td>5×10⁻⁶–5×10⁻⁴*</td></tr></tbody></table>'
    '<p class="src">* Upper bound 10⁻³ in #23 and #25, 3×10⁻³ in #26. Fallback copies begin in #17. The probe runs in #25–#26 replace the two-epoch mean with one Validation score per disposable cool-down copy. '
    f'Code: <a href="{GH}scripts/training/pbt/reference/windowed_v2.py">windowed_v2.py</a>; configurations: '
    f'<a href="{GH}configs/experiments/windowed_pbt_v2.yaml">windowed</a>, '
    f'<a href="{GH}configs/experiments/windowed_pbt_v2_fast.yaml">fast</a>.</p>')

FIGURES = {  # key: (file, anchor id, title, caption beside the figure)
    'pbt': ('fig_pbt.svg', 'fig-pbt', 'How PBT adapts the learning rate',
            'The five models (the population) start from the same pretrained model at different LRs. At each decision '
            'they are ranked by their mean Validation mistag over the scoring window. A model whose value is worse than the '
            'best by more than 0.002 percentage points in two successive windows becomes eligible to copy the weights and optimizer state of the best model and '
            'continues at its LR times a factor. At most two models are replaced per decision; there is no '
            'copy at the last boundary. Duplicate LR proposals can prevent a copy. The table compares the two versions.', _PBT_TABLE),
    'baseline': ('fig_baseline.svg', 'fig-baseline', 'Tuning the constant-LR baseline',
                 'Test (2.8M) mistag of the best constant-LR model of each grid, seed 12345, with the PBT results of '
                 'September (#3) and November (#15). As the grid moved to higher rates, the constant learning rate '
                 'passed the September PBT result and came within 0.5–1.0% of the faster November PBT. The separate #16 panel shows the comparison in '
                 'which the seed (22345) and the grid (6×10⁻⁵–1.6×10⁻⁴) changed together; there PBT was 0.47% '
                 'worse. The dates on the axis are training dates. The September models first scored on Test on Oct 12, and #16 on Nov 10.'),
    'seed_effect': ('fig_seed_effect.svg', 'fig-seed-effect', 'PBT against two baselines on Training (800k)',
                    'Each point compares two Validation-selected checkpoints from the same seed on Test (2.8M). '
                    'Right of zero favours PBT. Whiskers are paired 95% Test-sample intervals. The middle seed '
                    'illustrates how much the conclusion depends on the comparator.'),
    'trajectory': ('fig_trajectory.svg', 'fig-trajectory', 'Validation mistag during Training (8M)',
                   'Each line shows the lowest mistag at that epoch among the five population members, or the '
                   'single standard ParT model of #24. The lines can rise. Dots mark the lowest value over the '
                   'whole run, which selected the checkpoint for Test. Seed 12345, Validation (1M). Probe copies '
                   'are excluded from selection.'),
    'lr': ('fig_lr.svg', 'fig-2', 'PBT learning rates with Training (800k) and (8M)',
           'Learning rate per epoch, seed 12345. Blue: the best standard ParT model, which keeps its start LR for 35 '
           'epochs and then decays it (shaded); dotted: its start LR. Orange: the range of the five PBT models. With '
           'Training (800k), PBT keeps its learning rates around the best standard ParT start LR, 10⁻⁴. With Training '
           '(8M) the best start LR is 3×10⁻³, and from epoch 11 PBT stays more than ten times below it. The '
           'comparison is with the start LR, not with the decaying LR of epochs 36–50.'),
    'changes': ('fig_changes.svg', 'fig-changes', 'Changes to PBT with Training (8M)',
                'How much higher the Test mistag of each PBT run is than that of standard ParT (#24), seed 12345. Each '
                'change reduced the deficit; none removed it.'),
    'regimes': ('fig4_regimes.svg', 'fig-3', 'Training and Validation loss, Training (800k) and (8M)',
                'Best standard ParT model of seed 12345 (start LR 10⁻⁴ with Training (800k), 3×10⁻³ with Training '
                '(8M)); loss on the training data (dashed) and on Validation (1M) (solid). With Training (800k) the '
                'training loss falls below Validation loss. With Training (8M) the gap is small at the end. The training '
                'loss is measured during updates with dropout active, and Validation loss is measured after the epoch in evaluation mode. An '
                'observation; its link to the PBT result is a hypothesis.'),
    'ensemble': ('fig_ensemble_gain.svg', 'fig-ensemble', 'Averaging two standard ParT models',
                 'Test (2.8M) mistag per seed of the better of the two standard ParT models (start LR 3×10⁻³, blue) '
                 'and of the average of the two (green). Each change is against the better of the two models, not the '
                 'weaker one. The best PBT run (#26, seed 12345) for comparison.'),
    'pairs': ('fig6_ensemble.svg', 'fig-4', 'Which pairs of models gain from averaging',
              'Each panel shows the same 155 distinct Validation pairs: 105 with Training (800k) and 50 with Training '
              '(8M). The 8M sources scored 36 pairs of nine checkpoints and 15 pairs of six standard models. They '
              'shared the #22–#24 pair. Rings identify the three pairs taken to Test. Among 8M pairs gaining over 1%, '
              'the largest quality gap was 6.13%. Pairs reuse checkpoints and jets, so these points do not give '
              'independent evidence of a threshold. The 105-pair and 36-pair screens lacked row IDs in their '
              'Validation predictions. Pairing relied on row order within each flavour, cross-checked against '
              'predictions with IDs for the two #27 models.'),
}

# Compact primary-trial rows: date, experiment, registry endpoint ID, result.
ROWS = {
    '1': ('Sep 16', 'Constant-LR grid, 3×10⁻⁶–1.4×10⁻⁵', 'fixed50_s12345', 'best model at the highest rate'),
    '2': ('Sep 17–18', 'Two of five grid models continued to 100 epochs', 'fixed14_100_s12345', 'higher-LR continuation selected'),
    '3': ('Sep 18', 'Windowed PBT', 'windowed50_s12345', '1.4% better than #1'),
    '4': ('Sep 19', 'All five PBT members continued to 100 epochs', 'windowed100_s12345', '1.4% better than #2 with more training'),
    '10': ('Oct 14–21', 'Preregistered comparison, Training (8M)', 'test9m_windowed_pbt_v2__selected_best', '7.7% better than the grid (0.2572)'),
    '12': ('Nov 3', 'Constant LRs 1.4×10⁻⁵–3×10⁻⁵', 'fixed_high50_s12345', 'best at the highest rate again'),
    '13': ('Nov 3–4', 'Constant LRs 3×10⁻⁵–8×10⁻⁵', 'fixed_ceiling50_s12345', 'lower than the earlier 50-epoch PBT runs on Training (800k)'),
    '14': ('Nov 4', 'Constant LRs 8×10⁻⁵–3.2×10⁻⁴', 'fixed_top50_s12345', 'best rate inside the grid'),
    '15': ('Nov 4', 'Fast PBT', 'windowed_fast50_s12345', '0.5% better than #13, 1.0% than #14'),
    '16': ('Nov 9', 'Seed 22345 and a re-centred grid', 'windowed_fast50_s22345', '0.47% worse than the grid (0.3027)'),
    '22': ('Nov 14–15', 'Standard ParT, start rates 10⁻⁵–10⁻³', 'standard_sel1m_8m_s12345', 'best at the highest start rate'),
    '23': ('Nov 15–17', 'PBT', 'pbt_sel1m_8m_s12345', '10.8% worse than #22, 12.4% worse than #24'),
    '24': ('Nov 19–20', 'Standard ParT, start rate 3×10⁻³', 'standard3e3_sel1m_8m_s12345', 'expanded reference, best of six on Validation'),
    '25': ('Nov 19–21', 'PBT with cool-down probes', 'pbt_probe_sel1m_8m_s12345', '5.4% worse than #24'),
    '26': ('Nov 20–23', 'Probes, final decay and higher rates', 'pbt_probe_decay_sel1m_8m_s12345', '2.7% worse than #24'),
}
TABLE_NOTE = 'Test (2.8M) mistag (%) of the model selected on Validation. The trial number opens the run records.'

# Blocks of a chapter body, in reading order: ('fig', key), ('p', html), ('table', note), ('seed18', note),
# ('seed28', note), ('note', id, html), ('analysis', summary, figure key, html after the figure).
CHAPTERS = [
    dict(phase=1, when='Sep 16 – Nov 3', trials='#1–#11',
         meta='Training (800k), then (8M) · Validation (150k) · seed 12345, with a second seed in #6',
         q='Is PBT better than training at a constant learning rate?',
         a='In these comparisons, yes: by 1.4% and 7.7%. But the best constant learning rate was always the highest one '
           'tried.',
         primary=['1', '2', '3', '4', '10'], support=['5', '6', '7', '8', '9', '11'],
         body=[
             ('fig', 'pbt'),
             ('p', 'Five models trained for 50 epochs at constant learning rates between 3×10⁻⁶ and 1.4×10⁻⁵. '
                   'PBT started from the same five rates and scored 1.36% better on Test (2.8M). After 100 epochs '
                   'its advantage was 1.44%, with unequal budgets. Only two constant-LR models continued past epoch '
                   '50, compared with all five PBT members. That gives 350 and 500 model-epochs respectively. '
                   'Both comparisons were scored on 12 October (#8).'),
             ('p', 'The preregistered repeat on Training (8M) gave each method five models and 50 epochs. Its primary '
                   'endpoint averaged the best Validation mistag in each of the last ten epochs. PBT scored 5.81% '
                   'lower on that measure. The Validation-selected checkpoints scored 7.67% apart on the separate '
                   'Test (9.0M) and 6.74% apart in a descriptive comparison on Test (2.8M), both in favour of PBT.'),
             ('p', 'The advantage was observed, but against a limited baseline. In every one of these comparisons the '
                   'best constant-LR model was the one with the highest rate of its grid, and the model PBT selected '
                   'had moved above that rate. The gain could therefore come from reaching a higher learning rate '
                   'rather than from adapting it.'),
             ('note', 'phase-0', '<span id="setup"></span><b>Before this, July–August:</b> first PBT implementations '
                      'and LR controllers with an older training set-up. Two defects were found (BatchNorm statistics '
                      'were updated although they should be frozen; an LR controller overwrote the LR set by PBT), and '
                      'these runs are excluded from comparisons. The September reference runs used deterministic '
                      'full epochs. The controller diagnostic (#5) retained the short-epoch setup.'),
             ('table', TABLE_NOTE + ' Dates in the table refer to training. Test for #1–#4 was measured on 12 October. '
                       'The selected checkpoints of #10 were scored on Test (9.0M) on 25 October and on Test '
                       '(2.8M) on 3 November.'),
         ]),
    dict(phase=2, when='Nov 3 – Nov 9', trials='#12–#17', meta='Training (800k) · Validation (150k) · seed 12345, except #16',
         q='Was the PBT gain only a higher learning rate?',
         a='Against grids of higher constant rates, PBT was 0.5–1.0% better on one seed and 0.47% worse on '
           'another.',
         primary=['12', '13', '14', '15', '16'], support=['17'],
         body=[
             ('fig', 'baseline'),
             ('p', 'Each new grid tested five rates. The middle grid (#13) already surpassed the earlier 50-epoch PBT '
                   'runs on Training (800k). In the third grid (#14), 1.2×10⁻⁴ had the lowest Validation mistag '
                   'among the five rates tested on this seed. An untested rate could still give a lower mistag. The fast '
                   'PBT comparison had specified whichever of those grids scored better on Validation. That rule chose '
                   '#14 (0.3141%, against 0.3166% for #13), although #13 scored better on Test.'),
             ('p', 'To reach the higher rates, #15 widened the PBT starting range and bounds, shortened decisions '
                   'from five to two epochs and allowed LR changes by a factor of two. It scored 1.00% better than '
                   'the prespecified reference and 0.51% better than #13. Each run trained five members, but the '
                   'baseline search accumulated several grids, and the faster PBT design also used earlier results.'),
             ('p', 'With a second seed and a re-centred grid (#16), PBT scored 1.38% better on Validation (150k) '
                   'and 0.47% worse on Test. Both the grid and the seed changed. Because this small Validation sample '
                   'also drove PBT decisions and checkpoint selection, the next comparison enlarged it to 1M and '
                   'repeated training over three seeds.'),
             ('p', 'The original mutation factors left 24 eligible replacements unapplied in #15. One member remained '
                   'at 5×10⁻⁴ for epochs 5–36 and ranked last throughout epochs 13–36. Trial #17 allowed fallback '
                   'factors of ×0.7 or ×1.4 and used four fallback copies. Its Test '
                   'mistag was 0.78% worse on this seed. Later populations retained the fallback to address the skipped '
                   'replacements.'),
             ('table', TABLE_NOTE),
         ]),
    dict(phase=3, when='Nov 10 – Nov 13', trials='#18–#21', meta='Training (800k) · Validation (1M) · three seeds',
         q='Does PBT beat the standard training recipe?',
         a='Slightly: better than standard ParT on each of three seeds, by 0.81% on average.',
         primary=['18'], support=['19', '20', '21'],
         body=[
             ('fig', 'seed_effect'),
             ('p', 'Each of the three methods trained five models for 50 epochs per seed. Recorded GPU-hours varied by run. '
                   'Standard ParT held each start rate for 35 epochs, then decayed it 100-fold over 15 epochs. '
                   'The other arms used a fixed-rate grid and the fast PBT policy. The larger Validation sample '
                   'ranked the five models, guided PBT and selected each arm’s checkpoint.'),
             ('seed18', 'Below each change: 95% Test-sample interval. It does not include seed-to-seed variation, which '
                        'the three rows show. Seed 32345 was trained after the comparison was fixed: a replication '
                        'with a new training seed under a fixed protocol, evaluated on the same Test sample.'),
             ('p', 'The constant grid selected its highest rate, 1.6×10⁻⁴, on seeds 12345 and 32345. A higher '
                   'constant rate could therefore change those comparisons. On seed 22345 the grid selected an '
                   'interior rate, and the 0.03% difference left the methods effectively tied.'),
         ]),
    dict(phase=4, when='Nov 14 – Nov 23', trials='#22–#26', meta='Training (8M) · Validation (1M) · seed 12345',
         q='Does the small gain hold with Training (8M)?',
         a='No: with Training (8M) PBT is 12.4% worse, on one seed. Two tested changes reduce the deficit to 2.7% but '
           'do not remove it.',
         primary=['22', '23', '24', '25', '26'], support=[],
         body=[
             ('fig', 'trajectory'),
             ('p', 'Of the three methods in #18, standard ParT and PBT were compared at 8M on seed 12345. '
                   'With five models per method, PBT scored 10.8% worse than standard ParT. Its '
                   'starting learning rates and upper bound had already been raised after the standard run’s interim results. Its rates then fell early, while the highest standard start rate remained the grid winner. Adding one '
                   'higher-rate standard model improved Validation and widened the Test deficit to 12.4%. One '
                   'hypothesis was that two-epoch decisions favoured immediate gains from lowering the rate.'),
             ('fig', 'changes'),
             ('p', 'To test an alternative ranking, #25 scored disposable copies after a quarter epoch at one-tenth LR, '
                   'adding 12% more training rows. Rates stayed higher and the deficit against the six-model '
                   'reference fell to 5.4%. Standard ParT improved during its final decay, and the new higher start rate '
                   'won on Validation. These observations motivated testing both changes together with probes in #26. '
                   'The combined change narrowed the deficit to 2.7%, with 8.5% extra training rows. The experiment '
                   'does not separate the two changes. All three 8M PBT runs used seed 12345.'),
             ('table', TABLE_NOTE),
             ('analysis', 'Learning-rate trajectories at both training scales', 'lr', ''),
             ('analysis', 'Supporting analysis: training and Validation loss', 'regimes', ''),
         ]),
    dict(phase=5, when='Nov 23 – Nov 25', trials='#27–#33', meta='Training (8M) · Validation (1M) · three seeds for #28 · #29 uses Training (800k)',
         q='Can we gain without changing the learning-rate schedule?',
         a='Yes: averaging two independently trained standard ParT models is better than the better of the two on each '
           'of three seeds, by 5.01% on average.',
         primary=['27', '28'], support=['29', '30', '31', '32', '33'],
         body=[
             ('fig', 'ensemble'),
             ('p', 'We scored seven candidate ensembles and a single-model control on Validation. The lowest '
                   'mistag came from averaging the class probabilities of two standard ParT models with start rates '
                   '3×10⁻³ and 10⁻³. The two models shared a pretrained start and saw the same ordered training jets within each seed. '
                   'They evolved separate weights at different rates. Their saved Test predictions gave the first result, on seed 12345.'),
             ('p', 'For each new seed, the two models trained side by side in one run with their own weights. '
                   'Each comparison was fixed before its seed started training. The rule for pooling all three seeds '
                   'was added while seed 22345 was training, before seed 32345 started. The mean includes the '
                   'development seed and uses the same Test jets throughout. At inference the gain costs a '
                   'second forward pass per jet.'),
             ('seed28', 'Epoch: training epoch of the checkpoint with the best Validation (1M) value of that model. The '
                        '3×10⁻³ model was the better one on Validation (the preregistered reference) and on Test, on '
                        'every seed. Run names, members and checkpoint files: <a href="log.html#t28">experiment '
                        'log</a>.'),
             ('analysis', 'Supporting analysis: which pairs of models gain', 'pairs', ''),
         ]),
]

CONCLUSION = ('The most reproducible single-model gain in this study was small: on Training (800k), PBT reduced '
              'mistag by 0.81% on average against standard ParT. Against constant-LR training the ordering depended '
              'on the grid and seed. On Training (8M), the strongest result came from combining predictions: the '
              'two-model ensemble improved on its better component on all three seeds, at twice the forward passes.')
LIMITS = [
    '<b>Training variation.</b> Three seeds inform the 800k comparison and 8M ensemble result. All 8M PBT variants '
    'used seed 12345. No policy-level confidence interval or physics-analysis sensitivity was measured.',
    '<b>Search and selection.</b> Early constant-LR grids ended at their selected rate. Even with Validation (1M), '
    'two of three seeds selected the highest constant LR. The larger 8M reference included an extra standard model '
    'and the modified PBT runs spent additional work on probes.',
    '<b>Mechanism.</b> The loss curves and LR histories suggest explanations for the difference between training '
    'samples. The experiments did not isolate overfitting, decision horizon or the individual changes in #26.',
    '<b>Test reuse.</b> Later designs used earlier Test results. New training seeds test repeatability on the same '
    'jets. The intervals omit this design history, seed variation and selection across comparisons.',
]

SETUP = [  # (label, html): definitions, budget and uncertainty
    ('Training samples', 'The names give source entries, not jets. Training (800k) holds the first 800 thousand source '
     'entries of each of the three flavour files (b, c, light): 2,392,232 jets after preselection. Training (8M) holds '
     'the first 8 million entries of each file: 23,921,449 jets. These are eligible jet rows before training reweighting. Training (800k) is a subset of Training (8M). From 10 '
     'November the last 333,333 rows of each Training (8M) file form Validation (1M) and are not trained on, so '
     'Training (8M) then has 22,921,450 training jets, about ten times Training (800k).'),
    ('Validation and Test', 'Validation (150k, until 9 November) and Validation (1M, from 10 November) select the model '
     'and drive PBT. Test (2.8M) contains 2,825,125 jets. Checkpoints were frozen within each campaign. The '
     'separate Test (9.0M), 8,970,477 jets, was used for the preregistered 8M comparison in #10.'),
    ('Metric', 'The mistag is in % (0.3018 means 0.3018%): the geometric mean of the background mistag rates at b-tag '
     '80% and 90% (against c and light jets) and c-tag 50% and 80% (against b and light jets). Lower is better. “1.4% '
     'better” is a relative change of the mistag. Absolute values of Training (800k) and Training (8M) models differ by '
     'about a factor two and are not compared with each other.'),
    ('Compute budget', 'The main comparisons matched the number of models and epochs. The <a href="log.html#t18">log</a> '
     'gives the elapsed GPU-hours summed across training workers for each run. At 100 epochs, '
     'only two constant-rate models continued after epoch 50 (350 member-epochs in total, versus 500 for PBT). '
     'The sixth standard model (#24) expanded the 8M reference. A separate seventh (#33) scored worse on Validation '
     'and did not change it. The probes in #25 and #26 added about 12% and 8.5% more training examples respectively. '
     'The log records their additional GPU-hours. The two new seeds in #28 trained only the two ensemble components.'),
    ('Uncertainty', 'Paired 95% intervals resample 100 adjacent Test rows at a time within flavour files. Blocks '
     'approximate event clustering because physical event IDs are missing. The mean uses the same draws across '
     'seeds, which share Test jets. Intervals describe sampling for these fixed checkpoints.'),
    ('Use of the Test sample', 'Between 12 October and 25 November, 15 campaigns ran inference on Test (2.8M). '
     'A sixteenth (#27) scored an ensemble from saved predictions. The same jets guided later designs, including '
     'the 8M changes to PBT and the move to ensemble studies. Validation selected the pair in #27. Seed 32345 in #18 and seeds 22345 and 32345 in #28 '
     'repeat fixed per-seed comparisons on those jets.'),
    ('Reading the report', 'Trial dates and times are JST. Primary tables give training or analysis dates. In #8, '
     'September checkpoints first scored on Test on 12 October. The two selected #10 checkpoints finished on '
     'Test (9.0M) on 25 October. The remaining final-member jobs and the descriptive Test (2.8M) evaluation '
     'finished on 3 November. The <a href="log.html">experiment log</a> records individual evaluation dates.'),
]

# Default reading path. The detailed stage records above retain the original evidence.
HISTORY = [
    ('Initial PBT experiments', [
        'In September I compared five constant learning rates with a population of five models starting at '
        'the same rates. Every five epochs, PBT ranked the models on Validation. A persistently poor '
        'performer could copy the best member and continue at a different learning rate. This let the '
        'population explore rates outside its starting grid.',
        'At 50 epochs, PBT gave a 1.36% lower mistag on Test (2.8M). Continuing to 100 epochs also favoured '
        'PBT, but all five PBT members continued and only two constant-rate models did. Changing how often '
        'PBT made decisions gave opposite rankings on Validation and Test. The October repeat on Training '
        '(8M) favoured PBT by 7.67% on a separate Test (9.0M).',
        'The same pattern appeared in both training samples. The winning constant rate was always the highest '
        'one tried, and the selected PBT member had moved above it. I could not tell whether adaptation '
        'helped or whether PBT simply reached a better range of rates.']),
    ('Retuning the baseline', [
        'I moved the five-rate grid upwards in three steps. The second grid already beat the September PBT '
        'result on Training (800k). The third selected an interior rate for the first time. I used the grid '
        'that won on Validation as the reference, although the second grid scored better on Test.',
        'I also widened the PBT range and allowed larger changes every two epochs. On the first seed this '
        'version beat the two retuned grids by 0.5–1.0% on Test (2.8M). On a second seed, against a '
        're-centred grid, it was 0.47% worse despite winning on Validation (150k). Both the seed and grid had '
        'changed. This left the ordering unresolved and gave me a reason to enlarge Validation and repeat a '
        'fixed comparison.']),
    ('A controlled comparison with standard ParT', [
        'The previous experiments asked whether PBT beat a constant rate. The more relevant benchmark was the '
        'standard ParT schedule, which holds the starting rate for 35 epochs and decays it over the last 15. '
        'I compared that schedule, the constant-rate grid and fast PBT on Training (800k). Each method '
        'trained five models for 50 epochs per seed. This matched model and epoch counts, although recorded '
        'GPU-hours varied.',
        'Validation (1M) guided PBT and selected one checkpoint per method. PBT beat standard ParT on each of '
        'three seeds. Against the constant-rate grid the result was more sensitive to the seed: the '
        'difference was only 0.03% on the seed that selected an interior constant rate. The other two '
        'selected the highest rate tested. The evidence for a small gain was clearest against the standard '
        'schedule, so I took that comparison to the larger training sample.']),
    ('Training on ten times more data', [
        'At Training (8M) I compared standard ParT and PBT on seed 12345. With five models per method, PBT '
        'was 10.8% worse on Test (2.8M). The standard run selected its highest starting rate. Adding one '
        'higher-rate standard model improved Validation and widened the Test deficit to 12.4%. PBT reduced '
        'its learning rates early, while the standard model continued to improve during its final decay.',
        'I tested whether the two-epoch ranking favoured rates that paid off quickly. In #25 I ranked '
        'disposable copies after a short cool-down. Rates stayed higher and the deficit against the expanded '
        'reference fell to 5.4%, with 12% more training rows. In #26 I kept the probes, raised the starting '
        'rates and added final decay. This narrowed the gap further, with 8.5% extra training rows. The '
        'combined change cannot tell us which adjustment helped. With none of these variants ahead, I looked '
        'at combining the standard models already trained.']),
    ('Combining predictions', [
        'I scored seven candidate ensembles and a single-model control on Validation (1M). The best pair '
        'averaged the class probabilities of standard ParT models trained at starting rates of 0.003 and '
        '0.001. Within a seed they saw the same ordered jets and started from the same pretrained weights, '
        'but their weights evolved separately. The comparison was against the stronger component, which also '
        'won on Validation.',
        'The first Test result used saved predictions from the development seed. I then trained the same two '
        'models on two new seeds, fixing each comparison before that seed started. The rule for combining the '
        'three seed results was added during training of the second seed, before the third started. All three '
        'comparisons used the same Test jets. The exploratory pair analysis suggests why partner choice '
        'matters: disagreement alone did not identify pairs that benefited from averaging.']),
]

SHORT_CAPTIONS = {
    'baseline': 'Higher constant rates closed much of the initial gap on Test (2.8M). In the separate #16 comparison both the grid and the seed changed.',
    'seed_effect': 'Each seed compares the selected PBT checkpoint with two baselines on Test (2.8M). Right of zero favours PBT. Whiskers give paired 95% Test-sample intervals.',
    'trajectory': 'Validation (1M) mistag by epoch on seed 12345. Dots mark the checkpoints selected for Test, using the lowest member mistag for each PBT run.',
    'ensemble': 'Each line joins the better single model to the ensemble on the same Test (2.8M) jets. Averaging reduced mistag on all three seeds.',
}
