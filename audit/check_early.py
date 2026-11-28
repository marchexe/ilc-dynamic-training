"""Read-only regression audit for trials 1–17. Run with the repository Python.

Compare the selected training endpoints to the original Test jobs, both pages'
source rows and the recorded per-generation operating points. For costs, report
only the new worker intervals when a continuation embeds its parent's history.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/reports'))
from report_cards import CARD
from report_text import ROWS
from export_report_trials import registry
from report_data import local

RUN = ROOT / 'runs/pbt'
EV = ROOT / 'runs/eval'
SPEC = ROOT / 'configs/prepared'
PRIMARY = 'validation_total_reference_mistag_geomean_percent'
JST = timezone(timedelta(hours=9))
STAGE2 = 'stage2a_holdout_v1'
STAGE3 = 'stage3_train8m_v1'
FAST = 'holdout_fast_pbt_v1'
FAST2 = 'holdout_fast_pbt_seed22345_v1'
HIGH = 'holdout_high_lr_grid_v1'
CEIL = 'holdout_fixed_lr_ceiling_v1'

# Run identifier, Test campaign, checkpoint role. Unscored runs have no role.
RUNS = {
    1: [('foundation_fixed_lr_50epochs_20260916', STAGE2, 'fixed50_s12345')],
    2: [('fixed_lr_continuation_20260917_lr_14e-6', STAGE2, 'fixed14_100_s12345'),
        ('fixed_lr_continuation_20260917_lr_8_5e-6', None, None)],
    3: [('windowed_pbt_v2', STAGE2, 'windowed50_s12345')],
    4: [('windowed_pbt_v2_100epochs', STAGE2, 'windowed100_s12345')],
    5: [('pretrained_fixed_lr_8gpu_representative60k_shadow', None, None)],
    6: [(f'cadenced_pbt_v1{cad}{suffix}_50epochs', STAGE2, f'cadence{interval}_s{seed}')
        for suffix, seed in [('', 12345), ('_seed22345', 22345)]
        for cad, interval in [('', 1), ('_cadence5', 5)]],
    10: [(f'stage3_train8m_{arm}_v1', f'{STAGE3}/sealed_test', f'{arm}__selected_best')
         for arm in ('fixed_lr', 'windowed_pbt_v2')],
    11: [('full_state_gpu_one_epoch', None, None), ('full_state_gpu_fifths', None, None)],
    12: [('fixed_lr_high_grid_50epochs', HIGH, 'fixed_high50_s12345')],
    13: [('fixed_lr_ceiling_grid_50epochs', CEIL, 'fixed_ceiling50_s12345')],
    14: [('fixed_lr_top_grid_50epochs', FAST, 'fixed_top50_s12345')],
    15: [('windowed_pbt_v2_fast', FAST, 'windowed_fast50_s12345')],
    16: [('windowed_pbt_v2_fast_seed22345', FAST2, 'windowed_fast50_s22345'),
         ('fixed_lr_best_grid_50epochs_seed22345', FAST2, 'fixed_best50_s22345')],
    17: [('windowed_pbt_v2_fast_fallback', FAST2, 'windowed_fallback50_s12345')],
}


def read(path):
    return json.loads(path.read_text())


def manifest(name):
    return read(RUN / name / 'manifest.json')


def job(campaign, role):
    return read(EV / campaign / 'evaluations' / role / 'result.json')


def worker_hours(generations):
    return sum((datetime.fromisoformat(w['finished_at']) - datetime.fromisoformat(w['started_at'])).total_seconds()
               for g in generations for w in g['workers'].values()) / 3600


def jst(date):
    return datetime.fromisoformat(date).astimezone(JST).strftime('%m-%d %H:%M')


def verify_metric(metrics):
    values = [metrics[f'validation_{pair}_mistag_eff_{eff:.2f}_percent']
              for pair in ('bc', 'bd', 'cb', 'cd')
              for eff in ((0.8, 0.9) if pair.startswith('b') else (0.5, 0.8))]
    assert math.isclose(metrics[PRIMARY], math.prod(values) ** (1 / 8), rel_tol=1e-12)
    return metrics[PRIMARY]


def change(value, ref):
    return (value / ref - 1) * 100


def main():
    values = {}
    for trial, entries in RUNS.items():
        for name, campaign, role in entries:
            m = manifest(name)
            s = m['config']['shared']
            gs = m['generations']
            seed = 12395 if trial == 2 else 22345 if '22345' in name else 12345
            assert s['seed'] == seed
            assert s['train_suffix'] == ('train8m' if trial == 10 else 'train800k')
            assert s['validation_suffix'] == 'val50k_tail' and s['freeze_batch_norm'] and s['deterministic']
            assert (s['batch_size'], s['optimizer'], s['use_amp']) == (1024, 'ranger', True)
            assert s['initial_optimizer_mode'] == ('damped' if trial == 5 else 'raw')
            assert len(gs) == s['generations']
            for g in gs:
                assert g['seed'] == seed + g['index'] // (s.get('generations_per_epoch') or 1)
            best, epoch, member = min((verify_metric(w['metrics']), g['epoch'], k)
                                      for g in gs for k, w in g['workers'].items())
            assert (best, epoch, member) == (m['best']['metric_value'], m['best']['epoch'], m['best']['member'])
            extra = ''
            if role:
                r = job(campaign, role)
                assert r['status'] == 'completed'
                assert r['checkpoint_sha256'] == hashlib.sha256(local(m['best']['state_path']).read_bytes()).hexdigest()
                values[role] = verify_metric(r['metrics'])
                extra = f'Test {values[role]:.12f} measured {jst(r["finished_at"])}'
            new = gs[50:] if trial == 4 else gs
            print(f'#{trial:2} {name} {jst(m["started_at"])}–{jst(m["finished_at"])} JST | '
                  f'{len(gs[0]["workers"])} members | base seed {seed} | {worker_hours(new):.3f} new worker-h | '
                  f'best {member} at Weaver {epoch}: {best:.12f} | {extra}')

    roles = {n: entries[0][2] for n, entries in RUNS.items()}
    roles[10] = 'windowed_pbt_v2__selected_best'
    for n in (1, 2, 3, 4, 10, 12, 13, 14, 15, 16, 17):
        expected = f'{values[roles[n]]:.4f}'
        assert CARD[str(n)][2] == expected, (n, expected)
        if str(n) in ROWS:
            assert f'{registry()["test"][ROWS[str(n)][2]]["value"]:.4f}' == expected, (n, expected)
    pairs = [('windowed50_s12345', 'fixed50_s12345', -1.36),
             ('windowed100_s12345', 'fixed14_100_s12345', -1.44),
             ('cadence1_s12345', 'cadence5_s12345', 0.47), ('cadence1_s22345', 'cadence5_s22345', 0.13),
             ('windowed_pbt_v2__selected_best', 'fixed_lr__selected_best', -7.67),
             ('windowed_fast50_s12345', 'fixed_ceiling50_s12345', -0.51),
             ('windowed_fast50_s12345', 'fixed_top50_s12345', -1.00),
             ('windowed_fast50_s22345', 'fixed_best50_s22345', 0.47),
             ('windowed_fallback50_s12345', 'windowed_fast50_s12345', 0.78)]
    for right, left, rounded in pairs:
        actual = change(values[right], values[left])
        print(f'{right} vs {left}: {actual:+.7f}%')
        assert round(actual, 2) == rounded
    continuation = manifest('windowed_pbt_v2_100epochs')
    assert continuation['generations'][:50] == manifest('windowed_pbt_v2')['generations']
    fixed = [manifest(row[0]) for row in RUNS[2]]
    for run in fixed:
        assert [g['seed'] for g in run['generations']] == list(range(12395, 12445))
        assert run['config']['shared']['initial_epoch'] == 67
    shadow = manifest(RUNS[5][0][0])
    actions = [a for g in shadow['generations'] for a in g['controller_actions'].values()]
    assert Counter(a['action'] for a in actions) == {'keep': 766, 'lr_mul_1_05': 2}
    assert all(not a['applied'] and a['bounded_lr'] == a['lr_before'] for a in actions)
    panel = read(EV / 'proxy_qualification_v1/summary.json')['candidates']['representative_60k']
    assert panel['n'] == 38 and round(panel['spearman'], 2) == .96
    assert (panel['temporal_direction']['agreeing'], panel['temporal_direction']['comparisons']) == (18, 25)

    stage2 = read(EV / STAGE2 / 'analysis.json')
    rows = stage2['rows']
    assert len(rows) == 9
    val = sorted(rows, key=lambda r: r['original_validation_primary'])
    test = sorted(rows, key=lambda r: r['independent_holdout_primary'])
    rho = 1 - 6 * sum((i - test.index(r)) ** 2 for i, r in enumerate(val)) / (len(rows) * (len(rows)**2 - 1))
    assert math.isclose(rho, stage2['spearman_rank_correlation']) and round(rho, 2) == .70
    assert all(c['confidence']['interval'] is None for c in stage2['matched_comparisons'])
    assert read(EV / 'stage2b_train8m_readiness_v1/readiness.json')['dataset']['rows_total'] == 23921449
    assert read(SPEC / STAGE3 / 'test3000k_provenance.json')['rows_total'] == 8970477

    stage3 = read(EV / STAGE3 / 'report/analysis.json')
    assert len(stage3['validity']) == 10 and all(x['passed'] for x in stage3['validity'])
    final10 = []
    for name, campaign, role in RUNS[10]:
        gs = manifest(name)['generations']
        endpoint = mean(min(w['metrics'][PRIMARY] for w in g['workers'].values()) for g in gs[-10:])
        arm = role.split('__')[0]
        assert math.isclose(endpoint, stage3['summaries'][arm]['final10_current_best'])
        final10.append(endpoint)
        assert jst(job(campaign, role)['finished_at']).startswith('10-25')
    assert round(change(final10[1], final10[0]), 2) == -5.81
    desc = stage3['holdout']['metrics']
    assert round(change(desc[roles[10]][PRIMARY], desc['fixed_lr__selected_best'][PRIMARY]), 2) == -6.74
    cohort = read(EV / STAGE3 / 'sealed_test/status.json')['checkpoints']
    assert Counter(jst(r['finished_at'])[:5] for r in cohort.values()) == {'10-25': 7, '11-03': 5}
    eq = read(EV / 'reproduction_checks/full_state_gpu_equivalence.json')
    assert eq['equivalent'] and not eq['bundles']['differences']
    assert sum(eq['partition']['batches']) == eq['partition']['reference_batches'] == 2102
    assert round(sum(eq['cost']['restarted_seconds']) / eq['cost']['uninterrupted_seconds'], 2) == 3.06

    g15 = manifest(RUNS[15][0][0])['generations']
    assert sum(item['reason'] == 'no_distinct_mutation' for g in g15 if g.get('windowed_pbt_v2')
               for item in g['windowed_pbt_v2']['members'].values()) == 24
    assert all(g['workers']['lr_10e-6']['lr'] == 5e-4 for g in g15[4:36])
    assert all(max(g['workers'], key=lambda k: g['workers'][k]['metrics'][PRIMARY]) == 'lr_10e-6' for g in g15[12:36])
    copies = [e for g in manifest(RUNS[17][0][0])['generations'] for e in g['exploit']]
    assert sum(bool(e.get('fallback')) for e in copies) == 4
    print('Early-trial checks passed.')


if __name__ == '__main__':
    main()
