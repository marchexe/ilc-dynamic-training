#!/usr/bin/env python3
"""Figures of the research publication docs/_extra/overview.html (written to docs/_extra/pub/*.svg).

    .venv/bin/python scripts/reports/publication_figures.py             # from tracked data only
    .venv/bin/python scripts/reports/publication_figures.py --refresh   # first re-extract the data from runs/

The published figure inputs support an offline build. Loss curves come from published/results/sel1m/train8m_followups.json; LR and Validation
trajectories and the model-pair analyses come from published/results/report/figure_data.json, which --refresh
extracts from the local run manifests (runs/pbt) and pair analyses (runs/eval). Nothing is fitted or smoothed.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for _f in Path('/usr/share/fonts/truetype/lato').glob('Lato-*.ttf'):  # system Lato; DejaVu Sans is the fallback
    font_manager.fontManager.addfont(str(_f))

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/_extra/pub'
RUNS = ROOT / 'runs/pbt'
DATA = ROOT / 'published/results/report/figure_data.json'
PRIMARY = 'validation_total_reference_mistag_geomean_percent'

INK, MUTED, GRID = '#202c2c', '#536460', '#dbe2df'
STD, PBT, ENS, CONST = '#2b5797', '#a94726', '#197058', '#646d70'
plt.rcParams['svg.hashsalt'] = 'ilc-report'  # deterministic element ids: same data, same file
plt.rcParams.update({
    'font.family': ['Lato', 'DejaVu Sans'], 'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 11.5,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.linewidth': 0.8,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 4, 'ytick.major.size': 4,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'svg.fonttype': 'path', 'figure.facecolor': 'white', 'axes.facecolor': 'white'})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight', pad_inches=0.08, metadata={'Date': None})
    preview = __import__('os').environ.get('FIG_PREVIEW')  # optional PNG copies for review
    if preview:
        fig.savefig(Path(preview) / name.replace('.svg', '.png'), bbox_inches='tight', pad_inches=0.08, dpi=110)
    plt.close(fig)


def grid(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, lw=0.65)
    ax.set_axisbelow(True)


def trajectory(run, members=None):
    m = json.loads((RUNS / run / 'manifest.json').read_text())
    out, best = [], None
    for g in m['generations']:
        ws = {k: w for k, w in g['workers'].items() if members is None or k in members}
        vals = [w['metrics'][PRIMARY] for w in ws.values() if (w.get('metrics') or {}).get(PRIMARY) is not None]
        if vals:
            best = min(vals) if best is None else min(best, min(vals))
        lrs = sorted(w['lr'] for w in ws.values())
        out.append((g['epoch'] - 17, lrs[0], lrs[-1], best, min(vals) if vals else None))
    return out


def fig_regimes(mobile=False):
    """Training and Validation loss of the best standard ParT model at 800k and 8M jets."""
    data = json.loads((ROOT / 'published/results/sel1m/train8m_followups.json').read_text())['loss_curves']
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2, figsize=(4.3, 6.5) if mobile else (9, 3.4), layout='constrained')
    for ax, key, title in zip(axes, ('800k', '8M'), ('Training (800k)', 'Training (8M)')):
        pts = data[key]['epochs']
        e = [p['epoch'] - 17 for p in pts]
        tr, va = [p['train'] for p in pts], [p['selection'] for p in pts]
        ax.plot(e, tr, color=STD, lw=1.8, ls=(0, (4, 2)))
        ax.plot(e, va, color=STD, lw=2)
        ax.set_xlim(1, 50)
        ax.set_xlabel('epoch')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        grid(ax, 'y')
    axes[0].set_ylabel('cross-entropy loss')
    axes[0].legend(['Training', 'Validation'], loc='upper right')
    save(fig, 'fig4_regimes_mobile.svg' if mobile else 'fig4_regimes.svg')
    if not mobile:
        fig_regimes(mobile=True)


def extract_pairs():
    """Model pairs on Validation (1M): (label, n pairs, disagreement %, improvement % = −(ensemble/best − 1)).
    Sources: runs/eval/diversity_8m_explore_v1, ensemble_800k_explore_v1 and ensemble_seed32345_v1 (all seeds)."""
    ev = ROOT / 'runs/eval'
    p8 = json.loads((ev / 'diversity_8m_explore_v1/pairs.json').read_text())['pairs']
    p800 = json.loads((ev / 'ensemble_800k_explore_v1/pairs.json').read_text())['pairs']
    qa = json.loads((ev / 'ensemble_seed32345_v1/result.json').read_text())['question_A']

    def pick(pairs, test):
        sel = [x for x in pairs if test(x['a'], x['b'])]
        return [x['disagree_percent'] for x in sel], [-x['gain_vs_best_percent'] for x in sel]

    ckpt = pick(p8, lambda a, b: {a, b} == {'std3e-3_e62', 'std3e-3_e67'})
    pbt = pick(p8, lambda a, b: a.startswith('pbtdecay_') and b.startswith('pbtdecay_'))
    k800 = pick(p800, lambda a, b: a.endswith('_std100e-6') and b.endswith('_std100e-6'))
    same = ([x['disagree_percent'] for x in qa['same_lr']], [-x['gain_percent'] for x in qa['same_lr']])
    diff = ([x['disagree_percent'] for x in qa['different_lr']], [-x['gain_percent'] for x in qa['different_lr']])
    return [('Checkpoints of one run, 8M', ckpt, False), ('Models of one PBT run, 8M', pbt, False),
            ('Separate seeds, 800k', k800, False),
            ('Separate runs, 8M: same LR', same, True), ('Separate runs, 8M: different LR', diff, True)]


def _test(campaign):
    """Test (2.8M) composite mistag (%) of every checkpoint of one evaluation campaign, full precision."""
    a = json.loads((ROOT / 'runs/eval' / campaign / 'analysis.json').read_text())
    return {k: v[PRIMARY] for k, v in a['metrics'].items()}


def _scan(run):
    """Constant-LR run: (start LR, best Validation mistag of that member over the run), sorted by LR."""
    m = json.loads((RUNS / run / 'manifest.json').read_text())
    best = {}
    for g in m['generations']:
        for k, w in g['workers'].items():
            v = (w.get('metrics') or {}).get(PRIMARY)
            if v is not None:
                best[k] = min(best.get(k, v), v)
    lr0 = {k: w['lr'] for k, w in m['generations'][0]['workers'].items()}
    return sorted((lr0[k], v) for k, v in best.items())


def _selected_lr(run):
    """LR at the selected (Validation global best) member-epoch of a run."""
    m = json.loads((RUNS / run / 'manifest.json').read_text())
    return min((w['metrics'][PRIMARY], w['lr']) for g in m['generations'] for w in g['workers'].values()
               if (w.get('metrics') or {}).get(PRIMARY) is not None)[1]


def extract_overview():
    """Values of the research-overview figure (Figure 1), each from its original record."""
    ev = ROOT / 'runs/eval'
    hi, ce, fa, s2 = (_test(c) for c in ('holdout_high_lr_grid_v1', 'holdout_fixed_lr_ceiling_v1',
                                         'holdout_fast_pbt_v1', 'holdout_fast_pbt_seed22345_v1'))
    sealed_records = json.loads((ev / 'stage3_train8m_v1/report/analysis.json').read_text())['sealed_test']['metrics']
    sealed = {k: v[PRIMARY] for k, v in sealed_records.items()}
    boot = json.loads((ev / 'holdout_block_bootstrap_v1/block100.json').read_text())['comparisons']
    pooled = json.loads((ev / 'holdout_block_bootstrap_v1/pooled_block100.json').read_text())
    t8, t8b, pr, pd = (_test(c) for c in ('holdout_sel1m_train8m_v1', 'holdout_sel1m_train8m_lr3e-3_v1',
                                          'holdout_sel1m_probe_v1', 'holdout_sel1m_probe_decay_v1'))
    e1 = json.loads((ev / 'holdout_ensemble_8m_dev_v1/result.json').read_text())
    e3 = json.loads((ev / 'ensemble_seed32345_v1/result.json').read_text())
    seeds = ('12345', '22345', '32345')

    def bs(left, right, seed):
        c = next(c for c in boot if c['left'] == left and c['right'] == right and c['seed'] == 's' + seed)
        return dict(left=c['left_primary'], right=c['right_primary'], change=c['change_percent'],
                    interval=c['interval_percent'])
    models = e3['models']
    other = {'12345': e1['values']['standard_sel1m_8m_s12345'],  # Test value of the 10^-3 model of each seed
             '22345': json.loads((ev / 'ensemble_seed22345_v1/holdout/s2_1e-3/done.json').read_text())['metric'],
             '32345': json.loads((ev / 'ensemble_seed32345_v1/holdout/s3_1e-3/done.json').read_text())['metric']}
    ens = []
    for i, seed in enumerate(seeds, 1):
        q = e3['question_B']['per_seed'][f's{i}']
        interval = (q.get('interval_percent') or (e1['comparisons'][0]['interval_percent'] if i == 1 else
                    json.loads((ev / 'ensemble_seed22345_v1/result.json').read_text())['question_B']['interval_percent']))
        ens.append(dict(seed=seed, trial='27' if i == 1 else '28', better=q['left_holdout'], other=other[seed],
                        ensemble=q['ensemble'],
                        change=q['change_percent'], interval=interval,
                        model_3e3={k: models[f's{i}_3e-3'][k] for k in ('run', 'member', 'epoch')},
                        model_1e3={k: models[f's{i}_1e-3'][k] for k in ('run', 'member', 'epoch')}))
    return dict(
        sources='runs/eval/<campaign>/analysis.json (Test (2.8M)); runs/eval/stage3_train8m_v1/'
                'report/analysis.json (Test (9.0M)); runs/eval/holdout_block_bootstrap_v1 (intervals); '
                'runs/eval/holdout_ensemble_8m_dev_v1, ensemble_seed22345_v1, ensemble_seed32345_v1 (ensembles); '
                'runs/pbt/<run>/manifest.json (Validation (150k) per constant-LR model and selected LRs). '
                'Epochs of ensemble models are Weaver epochs (training epoch + 17).',
        initial=dict(const_800k=hi['fixed50_s12345'], pbt_800k=hi['windowed50_s12345'],
                     const_8m=sealed['fixed_lr__selected_best'], pbt_8m=sealed['windowed_pbt_v2__selected_best'],
                     grid=[3e-6, 1.4e-5], const_lr=_selected_lr('foundation_fixed_lr_50epochs_20260916'),
                     pbt_lr_800k=_selected_lr('windowed_pbt_v2'), pbt_lr_8m=_selected_lr('stage3_train8m_windowed_pbt_v2_v1')),
        grid_test={'1': hi['fixed50_s12345'], '12': hi['fixed_high50_s12345'], '13': ce['fixed_ceiling50_s12345'],
                   '14': fa['fixed_top50_s12345']},
        scan={'1': _scan('foundation_fixed_lr_50epochs_20260916'), '12': _scan('fixed_lr_high_grid_50epochs'),
              '13': _scan('fixed_lr_ceiling_grid_50epochs'), '14': _scan('fixed_lr_top_grid_50epochs'),
              '16': _scan('fixed_lr_best_grid_50epochs_seed22345')},
        baseline=[  # (label, trial line, constant-LR Test, PBT Test, seed)
            ('September', '#1 grid vs PBT #3', hi['fixed50_s12345'], hi['windowed50_s12345'], '12345'),
            ('November', '#13 grid vs fast PBT #15', ce['fixed_ceiling50_s12345'], fa['windowed_fast50_s12345'], '12345'),
            ('November', '#14 grid vs fast PBT #15', fa['fixed_top50_s12345'], fa['windowed_fast50_s12345'], '12345'),
            ('November 9', '#16 new grid vs fast PBT', s2['fixed_best50_s22345'], s2['windowed_fast50_s22345'], '22345')],
        sel800k=dict(seeds=[dict(seed=s, standard=bs('standard', 'pbt', s)['left'], constant=bs('fixed', 'pbt', s)['left'],
                                 pbt=bs('standard', 'pbt', s)['right'], pbt_vs_standard=bs('standard', 'pbt', s),
                                 pbt_vs_constant=bs('fixed', 'pbt', s)) for s in seeds],
                     mean_change=pooled['mean_change_percent'], mean_interval=pooled['mean_interval_percent']),
        train8m=dict(std_1e3=t8['standard_sel1m_8m_s12345'], pbt=t8['pbt_sel1m_8m_s12345'],
                     std_3e3=t8b['standard3e3_sel1m_8m_s12345'], probe=pr['pbt_probe_sel1m_8m_s12345'],
                     probe_decay=pd['pbt_probe_decay_sel1m_8m_s12345']),
        ensemble=dict(seeds=ens, mean_change=e3['question_B']['mean_change_percent'],
                      mean_interval=e3['question_B']['pooled_interval_percent']))


def extract_all_pairs():
    """Every scored model pair on Validation (1M): 36 pairs of nine seed-12345 8M models (#30), 15 pairs of the six
    8M standard ParT models of three seeds (#28/#30), 105 pairs of the fifteen 800k models of #18 (#29). The one pair
    present in two sources (#24 epoch 45 with the #22 10^-3 model) is kept once. gap: how much worse the weaker model
    of the pair is than the better one, in %."""
    ev = ROOT / 'runs/eval'
    run = {'std1e-3_e67': 'std22', 'std3e-4_e67': 'std22', 'std3e-3_e62': 'std24', 'std3e-3_e67': 'std24',
           'pbt_best_e66': 'pbt23', 'pbtprobe_best_e67': 'pbt25'}
    out = []

    def add(sample, group, a, b, single_a, single_b, dis, imp):
        lo, hi = sorted((single_a, single_b))
        out.append(dict(sample=sample, group=group, a=a, b=b, disagreement=dis, improvement=imp,
                        gap=100 * (hi / lo - 1)))
    for x in json.loads((ev / 'diversity_8m_explore_v1/pairs.json').read_text())['pairs']:
        a, b = x['a'], x['b']
        if {a, b} == {'std3e-3_e62', 'std1e-3_e67'}:
            continue  # the same pair is in the three-seed set below
        ra, rb = run.get(a, 'pbt26'), run.get(b, 'pbt26')
        group = ('one_run' if ra == rb and (ra != 'std22') else
                 'separate_standard' if ra.startswith('std') and rb.startswith('std') else 'with_pbt')
        add('8M', group, a, b, x['single_a'], x['single_b'], x['disagree_percent'], -x['gain_vs_best_percent'])
    qa = json.loads((ev / 'ensemble_seed32345_v1/result.json').read_text())['question_A']
    for x in qa['same_lr'] + qa['different_lr']:
        add('8M', 'separate_standard', *x['pair'], x['left'], x['right'], x['disagree_percent'], -x['gain_percent'])
    for x in json.loads((ev / 'ensemble_800k_explore_v1/pairs.json').read_text())['pairs']:
        add('800k', '800k', x['a'], x['b'], x['single_a'], x['single_b'], x['disagree_percent'],
            -x['gain_vs_best_percent'])
    return out


def extract():
    """Read original records without modifying the tracked figure inputs."""
    return dict(
        description='Inputs of the report figures, extracted from runs/pbt manifests and runs/eval pair analyses by '
                    'scripts/reports/publication_figures.py --refresh. Trajectories: (training epoch, lowest LR, '
                    'highest LR, best Validation (1M) mistag so far, best at this epoch, both in %). Pairs: disagreement on Validation (1M) in % '
                    'and ensemble improvement in % (mistag reduction against the better model of the pair).',
        trajectories_8m_seed12345={
            'standard_part_3e-3 (#24)': trajectory('sel1m_train8m_standard_part_3e-3'),
            'pbt (#23)': trajectory('sel1m_train8m_fast_pbt'),
            'pbt_probe (#25)': trajectory('sel1m_train8m_fast_pbt_probe'),
            'pbt_probe_decay (#26)': trajectory('sel1m_train8m_fast_pbt_probe_decay')},
        trajectories_800k_seed12345={
            'standard_part_1e-4 (#18)': trajectory('sel1m_standard_part', ['flat_decay_100e-6']),
            'pbt (#18)': trajectory('sel1m_fast_pbt')},
        ensemble_pairs=[dict(label=lab, disagreement_percent=dis, improvement_percent=imp, gain=gain)
                        for lab, (dis, imp), gain in extract_pairs()],
        overview=extract_overview(),
        pairs=extract_all_pairs())



_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = json.loads(DATA.read_text())
    return _DATA


def fig_ensemble(mobile=False):
    """Every scored model pair on Validation (1M): ensemble improvement against disagreement (left) and against the
    quality gap between the two models (right). Exploratory: the pairs were scored after the models were trained."""
    pairs = data()['pairs']
    groups = [  # (group, label, style); drawn in this order
        ('800k', '800k · two of the #18 models',
         dict(marker='o', ms=4.5, color='#b9b9bf', mfc='#b9b9bf', mew=0)),
        ('with_pbt', '8M · PBT + separately trained partner',
         dict(marker='s', ms=6.5, color=PBT, mfc='white', mew=1.4)),
        ('one_run', '8M · same model or PBT population',
         dict(marker='^', ms=7.5, color=INK, mfc='white', mew=1.4)),
        ('separate_standard', '8M · independent standard ParT models',
         dict(marker='D', ms=6, color=ENS, mfc=ENS, mew=0)),
    ]
    chosen = [{'s1_3e-3', 's1_1e-3'}, {'s2_3e-3', 's2_1e-3'}, {'s3_3e-3', 's3_1e-3'}]  # the #27/#28 ensembles
    fig, (a, b) = plt.subplots(2 if mobile else 1, 1 if mobile else 2, figsize=(4.4, 8.1) if mobile else (9.3, 4.3), sharey=True, layout='constrained')
    for g, lab, st in groups:
        sel = [x for x in pairs if x['group'] == g]
        cnt = f'{lab} · {len(sel)} pairs'
        for ax, key in ((a, 'disagreement'), (b, 'gap')):
            ax.plot([x[key] for x in sel], [x['improvement'] for x in sel], ls='none', zorder=3 if g != '800k' else 2,
                    label=cnt if ax is a else None, **st)
    ring = [x for x in pairs if {x['a'], x['b']} in chosen]
    for ax, key in ((a, 'disagreement'), (b, 'gap')):
        ax.plot([x[key] for x in ring], [x['improvement'] for x in ring], 'o', ms=12, mfc='none', color=INK, mew=1.2,
                zorder=4)
        ax.axhline(0, color=INK, lw=0.9, zorder=1)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        grid(ax, 'both')
    a.set_xlim(0, 2.45)
    a.set_xlabel('Jets with a different predicted class (%)')
    a.set_title('A   Prediction disagreement', loc='left', fontweight='bold')
    b.set_xlim(-0.5, 17)
    b.set_xticks([0, 5, 10, 15], ['0', '5%', '10%', '15%'])
    a.set_xticks([0, 0.5, 1, 1.5, 2], ['0', '0.5%', '1%', '1.5%', '2%'])
    b.set_xlabel('Excess mistag of weaker partner (%)')
    b.set_title('B   Component quality gap', loc='left', fontweight='bold')
    ticks = [-2, 0, 2, 4, 6]
    a.set_yticks(ticks)
    a.set_ylabel('Reduction vs better component (%)')
    a.set_ylim(-2.7, 7)
    if mobile:
        b.tick_params(labelleft=True)
        b.set_ylabel(a.get_ylabel())
    handles, labels = a.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], marker='o', ls='none', mfc='none', mec=INK, ms=10))
    labels.append('Ring · pair taken to Test')
    fig.legend(handles, labels, loc='outside lower left', ncol=1 if mobile else 2,
               fontsize=10.5, handletextpad=0.4, columnspacing=1.2)
    save(fig, 'fig6_ensemble_mobile.svg' if mobile else 'fig6_ensemble.svg')
    if not mobile:
        fig_ensemble(mobile=True)


# ---------------------------------------------------------------------------------------------------------------
# Main-text figures: one idea each, drawn at a larger type size for the 780 px figure column of the report.
# Encoding (MARK): standard ParT blue filled circle, constant LR grey open circle, PBT orange square, ensemble green
# diamond. Values of different seeds, samples or comparators are never joined by a line.
# ---------------------------------------------------------------------------------------------------------------
from functools import wraps  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

MARK = dict(std=dict(marker='o', color=STD, mfc=STD), const=dict(marker='o', color=CONST, mfc='white'),
            pbt=dict(marker='s', color=PBT, mfc=PBT), ens=dict(marker='D', color=ENS, mfc=ENS))
LARGE = {'font.size': 13, 'axes.labelsize': 13, 'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
         'axes.titlesize': 13.5}


def large(f):
    @wraps(f)
    def run(*a, **k):
        with plt.rc_context(LARGE):
            return f(*a, **k)
    return run


def _word(c, digits=1):
    return f'{abs(c):.{digits}f}% {"better" if c < 0 else "worse"}'


def _rel(a, b):
    """Relative change of a against b, in %."""
    return 100 * (a / b - 1)


@large
def fig_pbt():
    """How one PBT decision works (windowed PBT, scripts/training/pbt/reference/windowed_v2.py): five models train
    at their own LR; at a decision the models are ranked on Validation; a model that lost two decisions in a row
    copies the weights and optimizer state of the best model and continues at the best model's LR times a factor."""
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ranks = [2, 1, 4, 5, 3]
    x0, xd, x1 = 0.0, 3.2, 6.0
    for k, rank in enumerate(ranks):
        y = 4 - k
        ax.text(x0 - 0.15, y, f'model {k + 1}', ha='right', va='center', fontsize=12, color=INK)
        ax.plot([x0, xd - 0.35], [y, y], color=PBT, lw=3, alpha=0.5, solid_capstyle='butt')
        ax.plot([xd + 0.55, x1], [y, y], color=PBT, lw=3, alpha=1 if rank == 5 else 0.5, solid_capstyle='butt')
        ax.text(xd + 0.1, y, str(rank), ha='center', va='center', fontsize=11.5, color='white' if rank == 1 else INK,
                fontweight='bold', zorder=4,
                bbox=dict(boxstyle='circle,pad=0.28', fc=INK if rank == 1 else 'white', ec=INK, lw=1.2))
    ax.add_patch(FancyBboxPatch((xd - 0.22, -0.42), 0.64, 4.84, boxstyle='round,pad=0.02,rounding_size=0.25',
                                fc='#f3f3f5', ec='none', zorder=0))
    ax.text(xd + 0.1, -0.62, '2   Rank on\nValidation', ha='center', va='top', fontsize=11.5, color=INK,
            fontweight='bold', linespacing=1.15)
    ax.text((x0 + xd - 0.35) / 2, 4.55, '1   Train at own LR', ha='center', va='bottom', fontsize=11.5,
            color=MUTED)
    ax.text((xd + 0.55 + x1) / 2, 4.55, 'Next window', ha='center', va='bottom', fontsize=11.5, color=MUTED)
    ax.add_patch(FancyArrowPatch((xd + 0.42, 2.92), (xd + 0.95, 1.12), connectionstyle='arc3,rad=-0.3',
                                 arrowstyle='-|>', mutation_scale=16, lw=1.6, color=INK, zorder=5))
    ax.text(x1 + 0.3, 1.0, '3   Eligible after two losses\n4   Copy model 2 weights + optimizer',
            fontsize=11.5, color=INK, va='bottom', linespacing=1.2)
    ax.text(x1 + 0.3, 0.88, '5   Mutate LR: ×0.8 or ×1.2', fontsize=11.5, color=PBT,
            va='top', fontweight='bold')
    ax.text(x1 + 0.3, 3.0, 'Continue at current LR', fontsize=11.5, color=MUTED, va='center')
    ax.set_xlim(-1.25, x1 + 4.6)
    ax.set_ylim(-1.35, 4.95)
    ax.axis('off')
    save(fig, 'fig_pbt.svg')
    fig, ax = plt.subplots(figsize=(4.1, 4.2))
    steps = [('Train', 'Five models, each at its own LR'),
             ('Rank', 'Compare windowed Validation mistag'),
             ('Check eligibility', 'A model trails the best twice in a row'),
             ('Copy', 'Take the best weights and optimizer state'),
             ('Mutate LR', 'Best LR × 0.8 or × 1.2, then train again')]
    for i, (label, detail) in enumerate(steps):
        y = 4 - i
        ax.plot(0, y, marker='s', color=PBT, ms=6)
        ax.text(.05, y, label, va='center', fontweight='bold')
        ax.text(.05, y-.28, detail, va='center', fontsize=11)
    ax.vlines(0, 0, 4, color=PBT, lw=1)
    ax.set(xlim=(-.03, 1), ylim=(-.55, 4.4))
    ax.axis('off')
    save(fig, 'fig_pbt_mobile.svg')


@large
def fig_baseline(mobile=False):
    """Best constant-LR model of each grid (seed 12345) against the PBT results of September and November; inset: the
    #16 comparison with seed 22345 and a re-centred grid (both changed together)."""
    o = data()['overview']
    g, b = o['grid_test'], o['baseline']
    test = [('#1', 'Sep 16', '≤ 1.4×10⁻⁵', g['1']), ('#12', 'Nov 3', '≤ 3×10⁻⁵', g['12']),
            ('#13', 'Nov 3–4', '≤ 8×10⁻⁵', g['13']), ('#14', 'Nov 4', '≤ 3.2×10⁻⁴', g['14'])]
    if mobile:
        fig, (ax, ins) = plt.subplots(2, 1, figsize=(4.5, 6.6), sharey=True, layout='constrained')
    else:
        fig, (ax, ins) = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True,
                                      gridspec_kw=dict(width_ratios=[4.4, 1.25], wspace=0.12))
    xs = range(len(test))
    ax.plot(xs, [q[3] for q in test], color=CONST, lw=1.6, zorder=2)
    for x, (tr, date, grid_, v) in zip(xs, test):
        ax.plot(x, v, ls='none', ms=10, mew=2, zorder=3, **MARK['const'])

    ax.set_xticks(list(xs), [f'{q[0]} · {q[1]}\n{q[2]}' for q in test], fontsize=9 if mobile else 12)
    for v, lab, ls, x, ha in ((b[0][3], f'September PBT  ·  #3   {b[0][3]:.4f}', (0, (5, 3)), 3.45, 'right'),
                              (b[1][3], f'Fast PBT  ·  #15   {b[1][3]:.4f}', '-', -0.3, 'left')):
        ax.axhline(v, color=PBT, lw=1.8, ls=ls, zorder=1)
        ax.text(x, v + 0.0006, lab, ha=ha, va='bottom', fontsize=11.5, color=PBT)
    ax.set_xlim(-0.35, 3.5)
    ax.set_ylim(0.2985, 0.3295)
    ax.set_ylabel('Test mistag (%), lower is better')
    ax.set_title('Best constant-LR model of each grid · seed 12345', loc='left', fontsize=12.5, color=MUTED, pad=10)
    grid(ax, 'y')
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='x', length=0, pad=8)
    _, _, c16, p16, _ = b[3]
    ins.set_facecolor('#f6f6f8')
    ins.plot(0, c16, ls='none', ms=10, mew=2, zorder=3, **MARK['const'])
    ins.plot(1, p16, ls='none', ms=10, mew=2, zorder=3, **MARK['pbt'])
    ins.text(0, c16 - 0.0011, f'{c16:.4f}', ha='center', va='top', fontsize=11, color=MUTED)
    ins.text(1, p16 + 0.0008, f'{p16:.4f}', ha='center', va='bottom', fontsize=11, color=PBT)
    ins.text(0.5, 0.3105, f'PBT\n{_word(_rel(p16, c16), 2)}', ha='center', va='bottom', fontsize=12.5, color=INK,
             fontweight='bold', linespacing=1.25)
    ins.set_xticks([0, 1], ['constant\nLR', 'fast\nPBT'])
    ins.set_xlim(-0.6, 1.6)
    ins.set_title('#16  Nov 9', loc='left', fontsize=12.5, color=INK, fontweight='bold', pad=40)
    ins.text(0, 1.02, 'seed 22345 and a\nnew grid, changed together', transform=ins.transAxes, fontsize=10.5,
             color=MUTED, va='bottom', linespacing=1.15)
    ins.tick_params(axis='x', length=0, pad=8)
    ins.tick_params(axis='y', length=0)
    for s in ('left', 'bottom'):
        ins.spines[s].set_visible(False)
    save(fig, 'fig_baseline_mobile.svg' if mobile else 'fig_baseline.svg')
    if not mobile:
        fig_baseline(mobile=True)


@large
def fig_lr(mobile=False):
    """LR per epoch of the best standard ParT model and the range of the five PBT models, seed 12345, with Training
    (800k) (#18) and Training (8M) (#23 against #24)."""
    d = data()
    t8, t1 = d['trajectories_8m_seed12345'], d['trajectories_800k_seed12345']
    panels = ((t1['standard_part_1e-4 (#18)'], t1['pbt (#18)'], 'Training (800k)'),
              (t8['standard_part_3e-3 (#24)'], t8['pbt (#23)'], 'Training (8M)'))
    fig, axes = plt.subplots(2 if mobile else 1, 1 if mobile else 2, figsize=(4.4, 6.3) if mobile else (9, 3.4), layout='constrained', sharey=True)
    for ax, (s, p, title) in zip(axes, panels):
        ax.axvspan(35.5, 50, color='#f3f3f5', zorder=0)
        ax.fill_between([q[0] for q in p], [q[1] for q in p], [q[2] for q in p], color=PBT, alpha=0.25, lw=0, step='mid')
        ax.plot([q[0] for q in s], [q[1] for q in s], color=STD, lw=2.4)
        ax.axhline(s[0][1], color=STD, lw=1, ls=(0, (2, 2)), xmin=0.7, zorder=1)
        ax.set_yscale('log')
        ax.set_ylim(8e-7, 8e-3)
        ax.set_xlim(1, 50)
        ax.set_xlabel('epoch')
        ax.set_title(title, loc='left', fontweight='bold')

        ax.text(36.5, 1.2e-6, 'final\ndecay', fontsize=11, color=MUTED, va='bottom')
        grid(ax, 'y')
    axes[0].set_ylabel('learning rate')
    from matplotlib.patches import Patch
    axes[0].legend([axes[0].lines[0], Patch(facecolor=PBT, alpha=.25)], ['Standard ParT', 'PBT range'],
                   loc='upper right', fontsize=10)
    if mobile:
        axes[1].tick_params(labelleft=True)
        axes[1].set_ylabel('learning rate')
    save(fig, 'fig_lr_mobile.svg' if mobile else 'fig_lr.svg')
    if not mobile:
        fig_lr(mobile=True)


@large
def fig_changes():
    """How much worse each PBT run with Training (8M) is than standard ParT #24 (seed 12345, Test (2.8M))."""
    t = data()['overview']['train8m']
    ref = t['std_3e3']
    rows = [('PBT (#23)', '', t['pbt']), ('+ cool-down probes (#25)', '+12% training rows', t['probe']),
            ('+ final decay and higher LRs (#26)', '+8.5% training rows', t['probe_decay'])]
    fig, ax = plt.subplots(figsize=(8.6, 2.7))
    for k, (lab, cost, v) in enumerate(rows):
        y = len(rows) - 1 - k
        c = _rel(v, ref)
        ax.hlines(y, 0, c, color=PBT, lw=2)
        ax.plot(c, y, 's', color=PBT, ms=6)
        ax.text(c + 0.25, y, _word(c), va='center', fontsize=12.5, color=INK, fontweight='bold')
        ax.text(-0.3, y, lab, ha='right', va='center', fontsize=12.5, color=INK)
        if cost:
            ax.text(c + 3.85, y, cost, va='center', fontsize=11.5, color=MUTED)
    ax.axvline(0, color=STD, lw=2)
    ax.text(0.15, 2.55, 'standard ParT (#24) = 0', ha='left', va='bottom', fontsize=11.5, color=STD)
    ax.set_xlim(0, 15)
    ax.set_ylim(-0.5, 2.9)
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10, 15], ['0', '5%', '10%', '15%'])
    ax.set_xlabel('PBT mistag above standard ParT · Training (8M), Test, one seed')
    ax.spines['left'].set_visible(False)
    grid(ax)
    save(fig, 'fig_changes.svg')
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    for k, (label, cost, value) in enumerate(rows):
        y = 2 - k
        change = _rel(value, ref)
        ax.hlines(y, 0, change, color=PBT)
        ax.plot(change, y, 's', color=PBT)
        ax.text(0, y+.18, label, fontsize=10)
        ax.text(change+.25, y, f'{change:.1f}%', va='center', fontsize=10)
        if cost:
            ax.text(0, y-.23, cost, va='center', fontsize=9, color=MUTED)
    ax.set(xlim=(0,15), ylim=(-.5,2.6), yticks=[], xlabel='Excess Test mistag vs #24 (%)')
    grid(ax)
    save(fig, 'fig_changes_mobile.svg')


@large
def fig_ensemble_gain(mobile=False):
    """Per seed: the better of the two standard ParT models and the average of the two; best PBT run for comparison."""
    o = data()['overview']
    en, pbt = o['ensemble']['seeds'], o['train8m']['probe_decay']
    fig, ax = plt.subplots(figsize=(4.2, 3.7) if mobile else (8.6, 3.0))
    for k, s in enumerate(en):
        y = 2 - k
        ax.plot([s['ensemble'], s['better']], [y, y], color='#9eb8af', lw=2, zorder=1)
        ax.plot(s['better'], y, ls='none', ms=11, zorder=3, **MARK['std'])
        ax.plot(s['ensemble'], y, ls='none', ms=10, zorder=3, **MARK['ens'])
        ax.text(1.02, y, _word(s['change'], 2), transform=ax.get_yaxis_transform(), ha='left', va='center',
                fontsize=12.5, color=ENS, fontweight='bold')
        ax.text(-0.02, y, f'seed {s["seed"]}', transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=12.5, color=INK)
    ax.plot(pbt, 2, ls='none', ms=10, zorder=3, **MARK['pbt'])
    if mobile:
        ax.legend([ax.lines[i] for i in (1,2,-1)], ['Better component', 'Two-model ensemble', 'Best PBT (#26)'],
                  loc='lower left', bbox_to_anchor=(0,1), fontsize=11)
    else:
        ax.text(pbt, 2.33, 'best PBT (#26)', ha='center', va='bottom', fontsize=11, color=PBT)
        ax.text(en[0]['better'], 2.33, 'Better component', ha='center', va='bottom', fontsize=11, color=STD)
        ax.text(en[0]['ensemble'], 2.33, 'Two-model ensemble', ha='center', va='bottom', fontsize=11, color=ENS)
    ax.set_xlim(0.1500, 0.1675)
    ax.set_ylim(-0.5, 2.85)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xticks([0.152, 0.156, 0.160, 0.164])
    ax.set_xlabel('Test mistag (%)   ·   lower is better')
    grid(ax)
    save(fig, 'fig_ensemble_gain_mobile.svg' if mobile else 'fig_ensemble_gain.svg')
    if not mobile:
        fig_ensemble_gain(mobile=True)


@large
def fig_seed_effect(mobile=False):
    seeds = data()['overview']['sel800k']['seeds']
    fig, ax = plt.subplots(figsize=(4.2, 3.1) if mobile else (8.4, 2.75))
    for key, label, mark, offset in [('pbt_vs_standard', 'Standard ParT', 'std', 0.15),
                                      ('pbt_vs_constant', 'Constant-LR grid', 'const', -0.15)]:
        for i, row in enumerate(seeds):
            result = row[key]
            point = -result['change']
            lo, hi = (-v for v in reversed(result['interval']))
            ax.errorbar(point, 2 - i + offset, xerr=[[point - lo], [hi - point]], capsize=4,
                        markersize=7, lw=1.6, label=label if i == 0 else None, **MARK[mark])
    ax.axvline(0, color=INK, ls=(0,(4,2)), lw=1.5)
    ax.set_yticks([2, 1, 0], [f"Seed {row['seed']}" for row in seeds])
    ax.axhspan(0.55, 1.45, color='#f5f7f6', zorder=-1)
    ax.set_ylim(-0.43, 2.44)
    ax.set_xlabel('Test mistag reduction (%)' if mobile else 'Relative reduction in Test mistag with PBT (%)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=10 if mobile else 13)
    grid(ax)
    save(fig, 'fig_seed_effect_mobile.svg' if mobile else 'fig_seed_effect.svg')
    if not mobile:
        fig_seed_effect(mobile=True)


@large
def fig_trajectory(mobile=False):
    curves = data()['trajectories_8m_seed12345']
    fig, ax = plt.subplots(figsize=(4.1, 4.0) if mobile else (8.6, 3.6))
    for key, label, colour, style in [
        ('standard_part_3e-3 (#24)', 'Standard ParT, 3×10⁻³', STD, '-'),
        ('pbt (#23)', 'Original PBT', PBT, (0,(1,1))),
        ('pbt_probe (#25)', 'PBT + probes', '#9d6424', '--'),
        ('pbt_probe_decay (#26)', 'Probes + final decay + higher LRs', '#693e59', '-.'),
    ]:
        pts = curves[key]
        ax.plot([q[0] for q in pts], [q[4] for q in pts], color=colour, ls=style, label=label)
        best = min(pts, key=lambda q: q[4])
        ax.plot(best[0], best[4], 'o', color=colour, ms=5, clip_on=False)
    ax.set_xlim(1, 50)
    ax.set_xlabel('Training epoch')
    ax.set_ylabel('Validation (1M) mistag (%)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0,1.01), ncol=1 if mobile else 2, fontsize=11)
    grid(ax, 'y')
    save(fig, 'fig_trajectory_mobile.svg' if mobile else 'fig_trajectory.svg')
    if not mobile:
        fig_trajectory(mobile=True)


FIGURES = (fig_pbt, fig_baseline, fig_seed_effect, fig_lr, fig_trajectory, fig_changes, fig_ensemble_gain, fig_regimes, fig_ensemble)

if __name__ == '__main__':
    import sys
    if '--refresh' in sys.argv:
        DATA.write_text(json.dumps(extract(), indent=1) + '\n')
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        f()
    print(sorted(p.name for p in OUT.glob('*.svg')))
