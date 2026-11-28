"""Replay 500-draw Test intervals from row-ID-aligned prediction files on CPU.

Each ROC cut is located using a narrow band of sorted signal scores around the
nominal efficiency. Counts outside the band are aggregated by block exactly.
The check fails if a bootstrap cut leaves its band. This avoids sorting millions
of scores again on each draw. Requires the original local prediction Parquets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'runs/eval'


def load(path):
    return json.loads(path.read_text())


def prediction(path):
    tab = pq.read_table(path)
    ids = tab['__weaver_row_id__'].to_numpy()
    order = np.argsort(ids)
    assert np.array_equal(ids[order], np.arange(len(ids)))
    scores = tab['scores'].combine_chunks().flatten().to_numpy().reshape(len(ids), 3)
    return tab['_label_'].to_numpy()[order], scores[order]


class WorkingPoint:
    def __init__(self, ratio, label, block, tag, background, efficiency, n_blocks):
        self.eff = np.float32(efficiency)
        signal = label == tag
        noise = label == background
        sv = ratio[signal]
        order = np.argsort(-sv)
        n = len(sv)
        ilo = int(n * (efficiency - .015))
        ihi = int(n * (efficiency + .015))
        # Include every tie at both edges. Search by score, not index.
        lo, hi = sv[order[ihi]], sv[order[ilo]]

        def counts(mask):
            return np.bincount(block[mask], minlength=n_blocks)

        self.s_total = counts(signal)
        self.b_total = counts(noise)
        self.s_above = counts(signal & (ratio > hi))
        self.b_above = counts(noise & (ratio > hi))
        middle = (ratio >= lo) & (ratio <= hi)
        self.s_scores, self.s_blocks = self.band(ratio, block, middle & signal)
        self.b_scores, self.b_blocks = self.band(ratio, block, middle & noise)

    @staticmethod
    def band(ratio, block, mask):
        score = -ratio[mask]
        order = np.argsort(score)
        return score[order], block[mask][order]

    def mistag(self, w):
        required = float(self.eff) * float(w @ self.s_total) - w @ self.s_above
        # sklearn's f64 TPR threshold is compared with the stored f32 efficiency.
        if required <= 0:
            raise ValueError('ROC cut exceeds upper edge of signal band')
        cumulative = np.cumsum(w[self.s_blocks])
        ix = np.searchsorted(cumulative, required, side='left')
        if ix == len(cumulative):
            raise ValueError('ROC cut exceeds lower edge of signal band')
        stop = np.searchsorted(self.b_scores, self.s_scores[ix], side='right')
        passed = (w @ self.b_above) + w[self.b_blocks[:stop]].sum()
        n = w @ self.b_total
        background_efficiency = max(passed / n, 1 / (n + 1))
        return 100.0 / float(np.float32(1 / background_efficiency))


def cuts(scores, labels, blocks):
    ret = []
    for tag, bkg, effs in [(0, 1, (.8, .9)), (0, 2, (.8, .9)), (1, 0, (.5, .8)), (1, 2, (.5, .8))]:
        ratio = scores[:, tag] / np.maximum(scores[:, tag] + scores[:, bkg], 1e-6)
        for eff in effs:
            ret.append(WorkingPoint(ratio, labels, blocks, tag, bkg, eff, blocks[-1] + 1))
    return ret


def metric(cuts, w):
    return np.prod([c.mistag(w) for c in cuts]) ** .125


def prepare(ensemble=False, block_size=100, sensitivity=False):
    """Use one verified sequence of jets and block IDs for every checkpoint."""
    models = {}
    sample = None
    blocks = None

    def read_aligned(path):
        nonlocal sample, blocks
        labels, scores = prediction(path)
        if sample is None:
            sample = labels
            boundaries = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
            assert len(boundaries) == 4
            offset = 0
            blocks = np.empty(len(labels), dtype=int)
            for first, stop in zip(boundaries[:-1], boundaries[1:]):
                blocks[first:stop] = offset + np.arange(stop - first) // block_size
                offset = blocks[stop - 1] + 1
        else:
            np.testing.assert_array_equal(labels, sample)
        return scores

    def campaign_prediction(directory):
        attempt = load(directory / 'result.json')['attempt']
        return directory / f'attempt-{attempt:03d}/evaluation.predictions.parquet'

    for i, seed in enumerate((12345, 22345, 32345), 1):
        if sensitivity and seed != 32345:
            continue
        if ensemble:
            if i == 1:
                spec = load(ROOT / 'configs/prepared/ensemble_8m_dev_v1/spec.json')
                paths = [campaign_prediction(ROOT / m['predictions']) for m in spec['ensemble']['members']]
            else:
                folder = EVAL / f'ensemble_seed{seed}_v1/holdout'
                paths = [folder / f's{i}_{rate}/predictions.parquet' for rate in ('3e-3', '1e-3')]
            a, b = [read_aligned(path) for path in paths]
            models[(seed, 'standard')] = cuts(a, sample, blocks)
            models[(seed, 'ensemble')] = cuts((a + b) / 2, sample, blocks)
        else:
            campaign = 'holdout_sel1m_seed32345_v1' if i == 3 else 'holdout_sel1m_v1'
            for method in (('standard', 'pbt') if sensitivity else ('standard', 'fixed', 'pbt')):
                directory = EVAL / campaign / 'evaluations' / f'{method}_sel1m_s{seed}'
                scores = read_aligned(campaign_prediction(directory))
                models[(seed, method)] = cuts(scores, sample, blocks)
    return models


def draws(models, replicates, seed):
    n_blocks = len(next(iter(models.values()))[0].s_total)
    rng = np.random.default_rng(seed)
    distribution = {key: [] for key in models}
    for _ in range(replicates):
        counts = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)
        for key, model in models.items():
            distribution[key].append(metric(model, counts))
    return {key: np.array(values) for key, values in distribution.items()}


def audit(ensemble, write_retrospective=False):
    models = prepare(ensemble)
    n = len(next(iter(models.values()))[0].s_total)
    ones = np.ones(n, dtype='int64')
    points = {k: metric(m, ones) for k, m in models.items()}
    samples = draws(models, 500, 20261012)
    ens = load(EVAL / 'ensemble_seed32345_v1/result.json')['question_B']
    bootdir = EVAL / 'holdout_block_bootstrap_v1'
    if ensemble:
        first = load(EVAL / 'holdout_ensemble_8m_dev_v1/result.json')['comparisons'][0]
        second = load(EVAL / 'ensemble_seed22345_v1/result.json')['question_B']
        third = ens['per_seed']['s3']
        comparisons = [(seed, 'standard', 'ensemble', ens['per_seed'][f's{i}']['left_holdout'],
                        ens['per_seed'][f's{i}']['ensemble'], record['interval_percent'])
                       for i, (seed, record) in enumerate(zip((12345, 22345, 32345), (first, second, third)), 1)]
    else:
        comparisons = [(int(c['seed'][1:]), c['left'], c['right'], c['left_primary'],
                        c['right_primary'], c['interval_percent'])
                     for c in load(bootdir / 'block100.json')['comparisons']]
    for seed, left, right, lv, rv, interval in comparisons:
        l = (seed, left)
        r = (seed, right)
        np.testing.assert_allclose([points[l], points[r]], [lv, rv], rtol=1e-10)
        actual = 100 * np.quantile(samples[r] - samples[l], [.025, .975]) / lv
        print(seed, left, right, actual, interval, flush=True)
        np.testing.assert_allclose(actual, interval, rtol=1e-7, atol=1e-8)
    cmp = 'ensemble' if ensemble else 'pbt'
    start = 20261012 if ensemble else 20261115
    # The pooled output lacks the original parallel partition. Using five RNG
    # streams for #18 and nine for #28 reproduces the recorded endpoints.
    worker_count = 9 if ensemble else 5
    pooled = []
    grid_pooled = []
    for worker in range(worker_count):
        size = 500 // worker_count + (worker < 500 % worker_count)
        seed = start + worker
        chunk = samples if seed == 20261012 else draws(models, size, seed)
        per_seed = [100 * (chunk[(s, cmp)][:size] / chunk[(s, 'standard')][:size] - 1)
                    for s in (12345, 22345, 32345)]
        pooled.extend(np.mean(per_seed, axis=0))
        if not ensemble:
            grid_changes = [100 * (chunk[(s, 'pbt')] / chunk[(s, 'fixed')] - 1)
                            for s in (12345, 22345, 32345)]
            grid_pooled.extend(np.mean(grid_changes, axis=0))
    actual = np.quantile(pooled, [.025, .975])
    expected = (ens['pooled_interval_percent'] if ensemble else
                load(bootdir / 'pooled_block100.json')['mean_interval_percent'])
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
    print('Pooled interval', worker_count, 'streams', actual)
    if grid_pooled:
        # Retrospective secondary contrast first computed for this audit.
        interval = np.quantile(grid_pooled, [.025, .975])
        seeds = [12345, 22345, 32345]
        observed = [100 * (points[(s, 'pbt')] / points[(s, 'fixed')] - 1) for s in seeds]
        result = {
            'trial': 18, 'status': 'retrospective audit calculation, 2026-11-29',
            'training': 'Training (800k)', 'selection': 'Validation (1M)', 'sample': 'Test (2.8M)',
            'left': 'fixed', 'right': 'pbt', 'seeds': seeds,
            'definition': 'Arithmetic mean across seeds of 100 * (PBT mistag / constant-grid mistag - 1). '
                          'Negative means lower mistag with PBT.',
            'method': 'Paired percentile bootstrap, one shared draw of adjacent Test blocks per replicate across '
                      'all six selected checkpoints, matching the pooled PBT-versus-standard calculation.',
            'confidence_level': .95, 'block_rows': 100, 'replicates': 500,
            'rng_seeds': list(range(start, start + worker_count)), 'draws_per_stream': 100,
            'change_percent_per_seed': observed, 'mean_change_percent': float(np.mean(observed)),
            'mean_interval_percent': interval.tolist(),
        }
        path = ROOT / 'audit/pooled_constant_lr.json'
        if write_retrospective:
            path.write_text(json.dumps(result, indent=2) + '\n')
        stored = load(path)
        for field, value in result.items():
            if field in ('mean_change_percent', 'mean_interval_percent', 'change_percent_per_seed'):
                np.testing.assert_allclose(stored[field], value, rtol=1e-10, atol=1e-12)
            else:
                assert stored[field] == value, field
        print('Retrospective pooled PBT vs constant LR', result['mean_change_percent'], interval.tolist())


def check_sensitivity():
    records = load(EVAL / 'holdout_block_bootstrap_v1/sensitivity.json')
    for row in records['comparisons']:
        models = prepare(block_size=row['block'], sensitivity=True)
        sample = draws(models, records['replicates'], row['bootstrap']['seed'])
        differences = sample[(32345, 'pbt')] - sample[(32345, 'standard')]
        actual = 100 * np.quantile(differences, [.025, .975]) / row['left_primary']
        np.testing.assert_allclose(actual, row['interval_percent'], rtol=1e-7, atol=1e-8)
        print('Sensitivity', row['block'], 'rows per block', actual, flush=True)
        del models


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--ensemble', action='store_true', help='check #27–28 instead of #18')
    choices.add_argument('--sensitivity', action='store_true', help='check the five 100-draw block sizes')
    choices.add_argument('--write-retrospective', action='store_true',
                         help='regenerate audit/pooled_constant_lr.json while checking #18')
    options = parser.parse_args()
    if options.sensitivity:
        check_sensitivity()
    else:
        audit(options.ensemble, options.write_retrospective)
