"""CPU-only reconstruction of the eight operating points from recorded Test predictions.

Run from any directory with the repository Python. Reads every completed inference
result in the Test campaigns and the four additional #28 component predictions.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'runs/eval'
PRIMARY = 'validation_total_reference_mistag_geomean_percent'


def read(path):
    return json.loads(path.read_text())


def arrays(path, n):
    tbl = pq.read_table(path, columns=['_label_', 'scores', '__weaver_row_id__'])
    ids = tbl['__weaver_row_id__'].to_numpy()
    order = np.argsort(ids)
    assert len(ids) == n and np.array_equal(ids[order], np.arange(n)), path
    scores = tbl['scores'].combine_chunks().values.to_numpy().reshape(n, 3)
    return tbl['_label_'].to_numpy()[order], scores[order]


def score(labels, predictions):
    values = {}
    for pair, tag, background in [('bc', 0, 1), ('bd', 0, 2), ('cb', 1, 0), ('cd', 1, 2)]:
        mask = (labels == tag) | (labels == background)
        a, b = predictions[mask, tag], predictions[mask, background]
        truth = labels[mask] == tag
        fpr, tpr, _ = roc_curve(truth, a / np.maximum(a + b, 1e-6))
        for eff in ((0.8, 0.9) if tag == 0 else (0.5, 0.8)):
            idx = np.searchsorted(tpr, np.float32(eff))
            # Match the archived ROC export's float32 rejection before conversion to %.
            rejection = np.float32(1 / max(fpr[idx], 1 / (np.count_nonzero(~truth) + 1)))
            values[f'validation_{pair}_mistag_eff_{eff:.2f}_percent'] = 100 / float(rejection)
    values[PRIMARY] = np.prod(list(values.values())) ** (1 / 8)
    return values


def main():
    seen = 0
    jobs = sorted(EV.glob('*/evaluations/*/result.json')) + sorted(
        (EV / 'stage3_train8m_v1').glob('*/evaluations/*/result.json'))
    for job in jobs:
        rec = read(job)
        if 'prediction_path' not in rec:
            raise ValueError(job)
        pred = job.parent / f"attempt-{rec['attempt']:03}" / Path(rec['prediction_path']).name
        item = next(a for a in rec['artifacts'] if Path(a['path']).name == pred.name)
        with pred.open('rb') as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(4 << 20), b''):
                digest.update(chunk)
        assert digest.hexdigest() == item['sha256'], job
        n = 8970477 if 'sealed_test' in job.parts else 2825125
        got = score(*arrays(pred, n))
        for key, value in got.items():
            np.testing.assert_allclose(value, rec['metrics'][key], rtol=1e-11, err_msg=str(job))
        seen += 1
        print(f'{seen} {job.relative_to(EV)} {got[PRIMARY]:.12f}', flush=True)

    spec = read(ROOT / 'configs/prepared/ensemble_8m_dev_v1/spec.json')
    final = read(EV / 'ensemble_seed32345_v1/result.json')['question_B']['per_seed']
    for i in (1, 2, 3):
        if i == 1:
            dirs = [ROOT / m['predictions'] for m in spec['ensemble']['members']]
            paths = []
            for d in dirs:
                result = read(d / 'result.json')
                paths.append(d / f"attempt-{result['attempt']:03}" / Path(result['prediction_path']).name)
        else:
            dirs = [EV / f'ensemble_seed{i}2345_v1/holdout/s{i}_{lr}' for lr in ['3e-3', '1e-3']]
            paths = [d / 'predictions.parquet' for d in dirs]
        (labels, a), (other, b) = [arrays(p, 2825125) for p in paths]
        assert np.array_equal(labels, other)
        if i > 1:
            for d, component in zip(dirs, [a, b]):
                np.testing.assert_allclose(score(labels, component)[PRIMARY], read(d / 'done.json')['metric'], rtol=1e-11)
        result = score(labels, (a + b) / 2)[PRIMARY]
        np.testing.assert_allclose(result, final[f's{i}']['ensemble'], rtol=1e-11)
        print(f'pair {i}: {result:.12f}', flush=True)
    print(f'{seen} inference records, four new-seed components and three probability averages passed')


if __name__ == '__main__':
    main()
