"""Short, scannable descriptions for the research report and the experiment log.

CARD: trial -> (name, key change, headline value, sample, comparison). The full configuration, result and
interpretation of every trial stay in build_report.PHASES; these cards only lead the eye. Values are the mistag in
% of the selected model unless the value itself is a relative change.
NEXT_DECISION supplies the transition at the end of each chapter.
"""


from export_report_trials import registry
from report_text import ROWS

_TEST_IDS = {trial: row[2] for trial, row in ROWS.items()}
_TEST_IDS.update({'17': 'windowed_fallback50_s12345', '27': 'ens_s1_pair'})


def _test(trial):
    endpoint = registry()['test'][_TEST_IDS[trial]]
    return f'{endpoint["value"]:.4f}'


def _lr(m, e):
    return (f'{m}×' if m != '1' else '') + f'10<sup>−{e}</sup>'


T, V, T9 = 'Test', 'Validation', 'Test (9.0M)'

CARD = {
    '–': ('Initial implementation', 'First PBT versions and LR controllers', 'No usable result', '', 'two defects fixed'),
    '1': ('Constant-LR grid', f'Five models, each at one constant LR from {_lr("3", 6)} to {_lr("1.4", 5)}; 50 epochs',
          _test('1'), T, 'reference for windowed PBT (#3); best model at the highest LR of the grid'),
    '2': ('Constant LR, 100 epochs', f'The {_lr("1.4", 5)} and {_lr("8.5", 6)} models of the grid trained on to epoch 100',
          _test('2'), T, 'reference for 100-epoch PBT (#4)'),
    '3': ('Windowed PBT', 'Five models with the same starting rates as the grid. Every five epochs up to two '
          'persistent losers can copy the best member', _test('3'), T, '1.36% better than the constant-LR grid (#1)'),
    '4': ('Windowed PBT, 100 epochs', 'All five members continued to epoch 100', _test('4'), T,
          '1.44% better than #2, which continued two members'),
    '5': ('LR controller, observe only', 'Proposals logged, not applied', 'Not evaluable', '',
          'almost no proposals'),
    '6': ('PBT decision frequency', 'Every epoch against every 5 epochs; 2 seeds', '0.47% and 0.13% worse', T,
          'every epoch vs every 5 epochs; Validation shows the opposite'),
    '7': ('Restart within an epoch', 'Five restarted parts against one epoch', 'Weights differ', '',
          'Lookahead state missing on restart'),
    '8': ('First Test evaluation', 'Pretrained start and eight fixed checkpoints of #1–#4 and #6', 'Rank correlation 0.70', '',
          'between Validation and Test across nine checkpoints'),
    '9': ('8M data preparation', 'Training (8M) prepared and separate Test (9.0M) checked', 'Data checked', '', 'GPU readiness test passed'),
    '10': ('Preregistered 8M comparison', 'The same constant-LR grid and windowed PBT, trained on Training (8M); selected '
           'checkpoints evaluated on the separate Test (9.0M)', _test('10'), T9,
           '7.67% better than the constant-LR grid (0.2572); again the best constant LR was the highest of the grid'),
    '11': ('Full-state checkpoints', 'Lookahead state saved for exact restarts', 'Bit-identical', '',
           'not used in a PBT run'),
    '12': ('Higher constant LRs, step 1', f'Five constant LRs from {_lr("1.4", 5)} to {_lr("3", 5)}', _test('12'), T,
           f'best model at the highest LR ({_lr("3", 5)}) again'),
    '13': ('Higher constant LRs, step 2', f'Five constant LRs from {_lr("3", 5)} to {_lr("8", 5)}', _test('13'), T,
           f'lower than earlier 50-epoch PBT on Training (800k). The highest LR ({_lr("8", 5)}) was selected again'),
    '14': ('Higher constant LRs, step 3', f'Five constant LRs from {_lr("8", 5)} to {_lr("3.2", 4)}', _test('14'), T,
           f'best model at {_lr("1.2", 4)}, inside the grid for the first time'),
    '15': ('Fast PBT', f'Decisions every 2 epochs instead of 5, LR ×0.5 or ×2, start LRs {_lr("1", 5)}–{_lr("3.5", 4)}, '
           f'upper bound {_lr("5", 4)}', _test('15'), T,
           '1.0% better than the step-3 grid (#14, the preregistered reference) and 0.5% better than the step-2 grid (#13)'),
    '16': ('Second seed, re-centred grid', f'Seed 22345: fast PBT unchanged; constant-LR grid moved to {_lr("6", 5)}–'
           f'{_lr("1.6", 4)} around the earlier grid winners', _test('16'), T,
           '0.47% worse than the constant-LR grid (0.3027); seed and grid changed together'),
    '17': ('Fast PBT with fallback copies', 'Extra LR factors when both usual choices collide', _test('17'), T, '0.78% worse than #15'),
    '18': ('PBT against standard ParT', f'Selection on Validation (1M); standard ParT (start LRs {_lr("1", 5)}–'
           f'{_lr("1", 3)}), the constant-LR grid and fast PBT, each with seeds 12345, 22345, 32345',
           '0.81% better', T, 'PBT than standard ParT, mean of three seeds (better on each: 0.67%, 0.85%, 0.91%); '
           'against the selected model from each constant-LR grid, 0.65%, 0.03%, 0.94% better. Per seed in the table below'),
    '19': ('PBT with final LR decay', 'No decisions in the last 15 epochs', 'Same models as #18', T, ''),
    '20': ('No pretraining', 'Standard ParT from random weights', '0.378', V, 'against about 0.30 from the pretrained '
           'model'),
    '21': ('Weight averaging', 'Averages of nearby checkpoints and of members', 'At most 0.30% better', V,
           'standard ParT only; not evaluated on Test'),
    '22': ('Standard ParT, 8M', f'Standard ParT on Training (8M), start LRs {_lr("1", 5)} to {_lr("1", 3)}',
           _test('22'), T, f'best model at the highest start LR ({_lr("1", 3)})'),
    '23': ('PBT, 8M', f'Fast PBT as in #18 on Training (8M), start LRs and upper bound as standard ParT '
           f'({_lr("1", 5)}–{_lr("1", 3)})', _test('23'), T, '10.8% worse than #22, 12.4% worse than the expanded reference #24'),
    '24': (f'Standard ParT, start LR {_lr("3", 3)}', 'One more standard ParT model, added by a rule fixed in advance',
           _test('24'), T, 'the 8M reference: better than #22 on Validation'),
    '25': ('PBT with cool-down probes', 'PBT as #23, but each LR is judged on a copy trained a quarter epoch at '
           '0.1× that LR', _test('25'), T, '5.4% worse than standard ParT (#24)'),
    '26': ('PBT with probes, final decay and higher LRs', f'Probe PBT (#25) plus the final LR decay of standard ParT, '
           f'and start LRs moved up to {_lr("3", 5)}–{_lr("3", 3)}', _test('26'), T,
           '2.7% worse than standard ParT (#24); the two changes are not separated'),
    '27': ('Ensemble of two standard ParT models', f'Average output of the {_lr("1", 3)} model (#22) and the '
           f'{_lr("3", 3)} model (#24), seed 12345', _test('27'), T,
           '5.05% better than the better of the two models (#24, 0.1611)'),
    '28': ('Ensemble on two new seeds', f'The same pair ({_lr("3", 3)} and {_lr("1", 3)}) trained with seeds 22345 '
           'and 32345, with the comparison fixed before each run', '5.01% better', T, 'than the better of the two models, mean of three '
           'seeds (5.05%, 4.86%, 5.14%); interval 4.17–5.84%. Models and checkpoints in the table below'),
    '29': ('Ensembles, Training (800k)', '105 pairs of 15 checkpoints drawn from #18', 'No consistent gain', V,
           'the best pair 0.87% below the best single model among the 15'),
    '30': ('Ensemble gains across model pairs', '51 scores of 50 distinct 8M checkpoint pairs', 'Similar quality', V,
           'the pairs gaining over 1% had component mistags at most 6.13% apart (rounded). Four pairs sharing a model or PBT '
           'population history showed no gain'),
    '31': ('No dropout in the final decay', 'Decay of #24 repeated with dropout 0', '0.1730', V,
           'against 0.1595 with dropout'),
    '32': ('Distillation', 'Equal weight on labels and ensemble predictions during the final 15 epochs, seed 12345',
           '0.1600', V, 'against 0.1584 without distillation'),
    '33': (f'Standard ParT, start LR {_lr("1", 2)}', 'One more model, by a rule fixed in advance', '0.1631', V,
           'worse than #24 (0.1584). On Test it was 0.76% better (0.1599)'),
}


NEXT_DECISION = {
    1: 'Check whether higher constant LRs explain the gain.',
    2: 'Select on a larger Validation sample (1M), compare with standard ParT, use three seeds.',
    3: 'Compare PBT with standard ParT using ten times more training data.',
    4: 'Look for a gain outside the LR schedule.',
}
