#!/usr/bin/env python3
"""Trial tables of docs/report.rst, with exact dates and links to the run configurations.

    .venv/bin/python scripts/reports/export_report_trials.py

Builds the Sphinx tables and CSV from the audited registry and shared trial descriptions. Times are JST (UTC+9).
"""
import csv
from functools import lru_cache
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JST = timezone(timedelta(hours=9))

CONFIG = {  # runs whose configuration is not in configs/experiments under the run's own name
    'foundation_fixed_lr_50epochs_20260916': 'configs/experiments/foundation_fixed_lr_50epochs.yaml',
    'fixed_lr_continuation_20260917_lr_14e-6': 'configs/prepared/fixed_lr_continuation_20260917/lr_14e-6.yaml',
    'fixed_lr_continuation_20260917_lr_8_5e-6': 'configs/prepared/fixed_lr_continuation_20260917/lr_8_5e-6.yaml',
    'windowed_pbt_v2_100epochs': 'configs/prepared/windowed_pbt_v2_100epochs',
    'cadenced_pbt_v1_50epochs': 'configs/experiments/cadenced_pbt_v1.yaml',
    'cadenced_pbt_v1_cadence5_50epochs': 'configs/experiments/cadenced_pbt_v1_cadence5.yaml',
    'cadenced_pbt_v1_seed22345_50epochs': 'configs/experiments/cadenced_pbt_v1_seed22345.yaml',
    'cadenced_pbt_v1_cadence5_seed22345_50epochs': 'configs/experiments/cadenced_pbt_v1_cadence5_seed22345.yaml',
    'stage3_train8m_fixed_lr_v1': 'configs/experiments/stage3_train8m_fixed_lr.yaml',
    'stage3_train8m_windowed_pbt_v2_v1': 'configs/experiments/stage3_train8m_windowed_pbt_v2.yaml',
}
# Trial number, source links and named population manifests. Scientific results live in the registry.
PHASES = [
    ('Initial comparisons', 'Training (800k), then (8M)', 'Validation (150k)', [
        (1, [':doc:`run page <experiments/fixed-lr-50>`'], ['foundation_fixed_lr_50epochs_20260916']),
        (2, [':doc:`run page <experiments/fixed-lr-100>`'], ['fixed_lr_continuation_20260917_lr_14e-6', 'fixed_lr_continuation_20260917_lr_8_5e-6']),
        (3, [':doc:`run page <experiments/pbt-v2-50>`'], ['windowed_pbt_v2']),
        (4, [':doc:`run page <experiments/pbt-v2-100>`'], ['windowed_pbt_v2_100epochs']),
        (5, [':repo:`audit <published/studies/controller-shadow-audit/report.md>`'], ['pretrained_fixed_lr_8gpu_representative60k_shadow']),
        (6, [':doc:`run page <experiments/cadenced-pbt-v1-50>`'], ['cadenced_pbt_v1_50epochs', 'cadenced_pbt_v1_cadence5_50epochs', 'cadenced_pbt_v1_seed22345_50epochs', 'cadenced_pbt_v1_cadence5_seed22345_50epochs']),
        (7, [':ref:`result <sub-epoch-restart-test>`'], []),
        (8, [':repo:`protocol <configs/prepared/stage2a_holdout_v1>`'], []),
        (9, [':repo:`records <configs/prepared/stage2b_train8m_v1>`'], []),
        (10, [':repo:`protocol <configs/prepared/stage3_train8m_v1>`', ':ref:`result <large-dataset-results>`'], ['stage3_train8m_fixed_lr_v1', 'stage3_train8m_windowed_pbt_v2_v1']),
        (11, [':ref:`details <sub-epoch-adaptation>`'], ['full_state_gpu_one_epoch', 'full_state_gpu_fifths']),
    ]),
    ('Retuning the baseline', 'Training (800k)', 'Validation (150k)', [
        (12, [':repo:`test spec <configs/prepared/holdout_high_lr_grid_v1>`'], ['fixed_lr_high_grid_50epochs']),
        (13, [':repo:`test spec <configs/prepared/holdout_fixed_lr_ceiling_v1>`'], ['fixed_lr_ceiling_grid_50epochs']),
        (14, [':repo:`test spec <configs/prepared/holdout_fast_pbt_v1>`'], ['fixed_lr_top_grid_50epochs']),
        (15, [':repo:`test spec <configs/prepared/holdout_fast_pbt_v1>`'], ['windowed_pbt_v2_fast']),
        (16, [':repo:`test spec <configs/prepared/holdout_fast_pbt_seed22345_v1>`'], ['windowed_pbt_v2_fast_seed22345', 'fixed_lr_best_grid_50epochs_seed22345']),
        (17, [':repo:`test spec <configs/prepared/holdout_fast_pbt_seed22345_v1>`'], ['windowed_pbt_v2_fast_fallback']),
    ]),
    ('Three-seed comparison', 'Training (800k)', 'Validation (1M)', [
        (18, [':repo:`plan <configs/prepared/sel1m_plan.md>`', ':repo:`test spec <configs/prepared/holdout_sel1m_v1>`', ':repo:`seed 32345 <configs/prepared/holdout_sel1m_seed32345_v1>`', ':ref:`result <pbt-vs-standard-part>`'], ['sel1m_standard_part', 'sel1m_fixed_lr_grid', 'sel1m_fast_pbt', 'sel1m_standard_part_seed22345', 'sel1m_fixed_lr_grid_seed22345', 'sel1m_fast_pbt_seed22345', 'sel1m_standard_part_seed32345', 'sel1m_fixed_lr_grid_seed32345', 'sel1m_fast_pbt_seed32345']),
        (19, [], ['sel1m_fast_pbt_decay', 'sel1m_fast_pbt_decay_seed22345']),
        (20, [], ['sel1m_scratch_standard_part']),
        (21, [':repo:`spec <configs/prepared/weight_averaging_sel1m_v1/spec.json>`'], []),
    ]),
    ('Scaling the training sample', 'Training (8M), with an 800k check in #25', 'Validation (1M)', [
        (22, [':repo:`test spec <configs/prepared/holdout_sel1m_train8m_v1>`'], ['sel1m_train8m_standard_part']),
        (23, [':repo:`test spec <configs/prepared/holdout_sel1m_train8m_v1>`', ':ref:`result <pbt-vs-standard-part-8m>`'], ['sel1m_train8m_fast_pbt']),
        (24, [':repo:`test spec <configs/prepared/holdout_sel1m_train8m_lr3e-3_v1>`'], ['sel1m_train8m_standard_part_3e-3']),
        (25, [':repo:`test spec <configs/prepared/holdout_sel1m_probe_v1>`', ':ref:`result <probe-scored-pbt>`'], ['sel1m_train8m_fast_pbt_probe', 'sel1m_fast_pbt_probe']),
        (26, [':repo:`test spec <configs/prepared/holdout_sel1m_probe_decay_v1>`'], ['sel1m_train8m_fast_pbt_probe_decay']),
    ]),
    ('Ensembles and follow-ups', 'Training (8M), except #29 (800k)', 'Validation (1M)', [
        (27, [':repo:`spec <configs/prepared/ensemble_8m_dev_v1/spec.json>`', ':ref:`result <prediction-ensemble>`'], []),
        (28, [':repo:`spec 22345 <configs/prepared/ensemble_seed22345_v1/spec.json>`', ':repo:`spec 32345 <configs/prepared/ensemble_seed32345_v1/spec.json>`'], ['sel1m_train8m_standard_part_seed22345', 'sel1m_train8m_standard_part_seed32345']),
        (29, [':ref:`result <ensemble-800k>`'], []),
        (30, [':ref:`result <ensemble-diversity>`'], []),
        (31, [':ref:`result <dropout-branch>`'], []),
        (32, [':repo:`network <networks/distill_particle_transformer.py>`', ':ref:`result <distillation>`'], []),
        (33, [':repo:`test spec <configs/prepared/holdout_sel1m_train8m_lr1e-2_v1>`'], ['sel1m_train8m_standard_part_1e-2']),
    ]),
]


def ts(text):
    return datetime.fromisoformat(text).astimezone(JST)


@lru_cache(maxsize=1)
def registry():
    return json.loads((ROOT / 'published/results/report/registry.json').read_text())


def run_record(name):
    db = registry()
    rec = db['runs'][name]
    selected = rec['selected']
    config = CONFIG.get(name, f'configs/experiments/{name}.yaml')
    if not (ROOT / config).exists():
        raise ValueError(f'{name}: missing configuration {config}')
    tests = [db['test'][ident] for ident in selected['test_ids']]
    value = next((t['value'] for t in tests if t['sample'] == 'Test (2.8M)'), None)
    return dict(run=name, config=config, start=ts(rec['start']), end=ts(rec['end']), member=selected['member'],
                lr=selected['lr'], start_lr=selected['start_lr'], epoch=selected['epoch'], unit=rec['epoch_unit'],
                validation=selected['validation'], gpu_hours=rec['gpu_hours'], epochs=rec['epochs'], test=value)


def sci(x):
    m, e = f'{x:.3e}'.split('e')
    sup = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    return f'{float(m):g}×10{str(int(e)).translate(sup)}'


def shown_lr(r):
    """Start LR for standard ParT (its LR decays by schedule), else the LR at the selected epoch."""
    if r['member'].startswith('flat_decay_'):
        return 'start ' + sci(r['start_lr'])
    return sci(r['lr'])


def plain(s):
    import html
    import re
    superscript = str.maketrans('−-0123456789', '⁻⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
    s = re.sub(r'<sup>([^<]+)</sup>', lambda m: m[1].translate(superscript), s)
    return html.unescape(re.sub(r'<[^>]+>', '', s))


def write_tables(destination=ROOT):
    from build_report import PHASES as descriptions
    from report_cards import CARD
    details = {n: (date, config, result, interp) for _, _, trials in descriptions
               for n, date, config, result, interp in trials}
    out = ['.. Generated by scripts/reports/export_report_trials.py.', '']
    rows = []
    summary_rows = []
    for i, (title, data, validation, trials) in enumerate(PHASES, 1):
        out += [f'.. _report-trials-step-{i}:', '', f'**{title}** · {data} · {validation}', '',
                '.. list-table::', '   :header-rows: 1', '   :widths: 5 16 36 43', '',
                '   * - Trial', '     - Dates (JST)', '     - Configuration', '     - Brief result']
        for number, records, runs in trials:
            rows.extend(dict(trial=number, **run_record(r)) for r in runs)
            name, change, value, sample, versus = CARD[str(number)]
            date, config, _, interpretation = details[str(number)]
            sample = 'Test (2.8M)' if sample == 'Test' else sample
            versus = versus.removesuffix('. Per seed in the table below').removesuffix('. Models and checkpoints in the table below')
            summary_rows.append([number, *map(plain, (date, name, config, value, sample, versus, interpretation))])
            brief = ' '.join(v for v in (value, sample, versus) if v)
            out += [f'   * - `{number} <log.html#t{number}>`__', f'     - {plain(date)}',
                    f'     - **{plain(name)}.** {plain(change)}', f'     - {plain(brief)}']
        out.append('')
    (destination / 'docs').mkdir(parents=True, exist_ok=True)
    (destination / 'docs/report_trials.inc').write_text('\n'.join(out) + '\n')

    run_table = ['.. This file is generated by scripts/reports/export_report_trials.py; do not edit.', '',
                 '.. list-table::', '   :header-rows: 1', '   :widths: 4 32 20 8 16 10 10', '',
                 '   * - #', '     - Run (configuration)', '     - Start → end (JST)', '     - GPU-h',
                 '     - Selected model, LR, epoch', '     - Validation', '     - Test (2.8M)']
    for r in rows:
        run_table += [f'   * - {r["trial"]}', f'     - :repo:`{r["run"]} <{r["config"]}>`',
                      f'     - {r["start"]:%b %d %H:%M} → {r["end"]:%b %d %H:%M}', f'     - {r["gpu_hours"]:.0f}' if r['gpu_hours'] >= 1 else '     - <1',
                      f'     - {r["member"]}, {shown_lr(r)}, {r["unit"]} {r["epoch"]}', f'     - {r["validation"]:.4f}',
                      f'     - {r["test"]:.4f}' if r['test'] is not None else '     - —']
    (destination / 'docs/report_runs.inc').write_text('\n'.join(run_table) + '\n')

    path = destination / 'published/results/report/runs.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / 'trials.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['trial', 'dates_jst', 'experiment', 'configuration', 'headline', 'sample', 'comparison', 'interpretation'])
        writer.writerows(summary_rows)
    with open(path, 'w', newline='') as handle:
        w = csv.writer(handle)
        w.writerow(['trial', 'run', 'config', 'start_jst', 'end_jst', 'epochs', 'gpu_hours', 'selected_member',
                    'selected_lr', 'selected_epoch', 'validation', 'test_2p8m'])
        for r in rows:
            w.writerow([r['trial'], r['run'], r['config'], f'{r["start"]:%Y-%m-%d %H:%M}', f'{r["end"]:%Y-%m-%d %H:%M}',
                        r['epochs'], f'{r["gpu_hours"]:.1f}', r['member'], f'{r["lr"]:.3g}', r['epoch'], f'{r["validation"]:.6f}',
                        '' if r['test'] is None else f'{r["test"]:.4f}'])
    return len(rows)


if __name__ == '__main__':
    print(f'{write_tables()} runs')
