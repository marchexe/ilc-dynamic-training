"""CPU audit of trials 18–33 against local experimental records.

Run .venv/bin/python audit/check_late.py [--predictions]. With --predictions,
rescore the retained individual and ensemble predictions, including all 156
pair observations. No training, inference, or writes to original records.
"""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/reports'))
from report_data import digest, local

EVAL = ROOT / 'runs/eval'
RUN = ROOT / 'runs/pbt'
P = 'validation_total_reference_mistag_geomean_percent'


def load(path):
    return json.loads(path.read_text())


def close(x, y):
    if not isclose(x, y, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f'{x} != {y}')


def change(value, reference):
    return 100 * (value / reference - 1)


def sha(path):
    return digest(local(path))


def check_development_ensembles():
    import torch

    directory = EVAL / 'ensemble_8m_explore_v1'
    results = load(directory / 'results.json')
    arities = []
    for name, value in results.items():
        job = directory / name
        sources = load(job / 'sources.json')
        record = load(job / 'score.json')
        close(value, record['metrics'][P])
        close(value, record['metric'])
        command = record['command']
        model = command[command.index('--model-prefix') + 1]
        assert local(model) == job / 'state.pt'
        assert f'Loading model {model} for eval' in (job / 'test.log').read_text()
        assert command[command.index('--network-option') + 1:] == ['num_members', str(len(sources))]
        packed = torch.load(local(model), map_location='cpu', weights_only=True)
        keys = set()
        for i, source in enumerate(sources):
            weights = torch.load(local(source), map_location='cpu', weights_only=True)
            for key, tensor in weights.items():
                slot = f'members.{i}.{key}'
                assert packed[slot].dtype == tensor.dtype and torch.equal(packed[slot], tensor), (name, slot)
                keys.add(slot)
        assert keys == packed.keys()
        arities.append(len(sources))
    assert arities.count(1) == 1 and len(arities) == 8
    assert min(results, key=results.get) == 'std_3e-3+1e-3'


def campaign_records():
    metrics = {}
    for directory in sorted(EVAL.glob('holdout_sel1m*')):
        analysis = load(directory / 'analysis.json')
        for cid, row in analysis['metrics'].items():
            source = load(directory / 'evaluations' / cid / 'result.json')
            close(row[P], source['metrics'][P])
            if cid in metrics:
                close(metrics[cid][P], row[P])
            metrics[cid] = row
    return metrics


def check_runs():
    scratch = load(RUN / 'sel1m_scratch_standard_part/manifest.json')
    assert [g['epoch'] for g in scratch['generations']] == list(range(50))
    assert scratch['best']['generation'] + 1 == 32
    for suffix in ('', '_seed22345'):
        orig = load(RUN / f'sel1m_fast_pbt{suffix}/manifest.json')['best']
        decay = load(RUN / f'sel1m_fast_pbt_decay{suffix}/manifest.json')['best']
        assert (decay['member'], decay['generation']) == (orig['member'], orig['generation'])
        assert decay['generation'] < 35
        states = [x['checkpoint']['state'] for x in (orig, decay)]
        assert sha(states[0]['path']) == sha(states[1]['path']) == states[0]['sha256'] == states[1]['sha256']

    for n, count in [('sel1m_fast_pbt_probe', 120), ('sel1m_train8m_fast_pbt_probe', 120),
                     ('sel1m_train8m_fast_pbt_probe_decay', 85)]:
        m = load(RUN / n / 'manifest.json')
        probes = [g['probes'] for g in m['generations'] if g.get('probes')]
        workers = [w for p in probes for w in p['members'].values()]
        assert len(workers) == count and all(p['status'] == 'completed' for p in probes)
        def consumed(w):
            return w['metrics']['train_data_audit']['consumed']['count']
        regular = sum(consumed(w) for g in m['generations'] for w in g['workers'].values())
        print(f'{n}: {count} probes, {100 * sum(map(consumed, workers)) / regular:.5f}% extra training rows')
    weights = load(EVAL / 'weight_averaging_sel1m_v1/selection.json')
    for r in weights['runs']:
        sel = min(r['candidates'], key=lambda c: c['metric'])
        close(r['selection_metric'], sel['metric'])
        print(r['id'], sel['recipe'], change(sel['metric'], r['candidates'][0]['metric']))
    assert not weights['errors'] and len(weights['runs']) == 6
    for name, method, end in [('dropout0_std3e-3_from52','dropout0',61), ('distill_std3e-3_from52','distill',67)]:
        r = load(ROOT / 'runs/branch' / name / 'results.json')
        assert sorted(map(int, r)) == list(range(53,end+1))
        base = load(RUN / 'sel1m_train8m_standard_part_3e-3/manifest.json')
        for epoch, point in r.items():
            close(point['original'], base['generations'][int(epoch)-18]['workers']['flat_decay_3000e-6']['metrics'][P])
        print(name, 'best', min(x[method] for x in r.values()), 'last', r[str(end)])


def check_results(metrics):
    block = load(EVAL / 'holdout_block_bootstrap_v1/block100.json')
    fixed = []
    standard = []
    for b in block['comparisons']:
        base = metrics[f"{b['left']}_sel1m_{b['seed']}"][P]
        value = metrics[f"{b['right']}_sel1m_{b['seed']}"][P]
        ch = change(value, base)
        close(b['change_percent'], ch)
        assert b['bootstrap']['valid_replicates'] == 500 and b['block'] == 100
        for delta, pct in zip(b['bootstrap']['intervals'][P], b['interval_percent']):
            close(100 * delta / base, pct)
        if b['right'] == 'pbt':
            (standard if b['left'] == 'standard' else fixed).append(ch)
    pooled = load(EVAL / 'holdout_block_bootstrap_v1/pooled_block100.json')
    close(mean(standard), pooled['mean_change_percent'])
    print('#18 vs standard',standard,'vs grid',fixed,'pooled',pooled['mean_interval_percent'])
    for seed, campaign, high in [(12345,'holdout_sel1m_v1',True),(22345,'holdout_sel1m_v1',False),
                                 (32345,'holdout_sel1m_seed32345_v1',True)]:
        protocol = load(ROOT / 'configs/prepared' / campaign / 'protocol.json')
        ck = next(c for c in protocol['checkpoints'] if c['id'] == f'fixed_sel1m_s{seed}')
        assert (ck['member'] == 'lr_160e-6') == high
    wps = [k for k in metrics['pbt_sel1m_s12345'] if k.startswith('validation_') and '_mistag_eff_' in k]
    mean_changes = {k: mean(change(metrics[f'pbt_sel1m_s{s}'][k], metrics[f'standard_sel1m_s{s}'][k])
                            for s in (12345,22345,32345)) for k in wps}
    assert len(mean_changes) == 8 and sum(x < 0 for x in mean_changes.values()) == 7
    print('#18 by working point',mean_changes)
    c = {n:metrics[key+'_sel1m_8m_s12345'][P] for n,key in [(22,'standard'),(23,'pbt'),(24,'standard3e3'),
                                                            (25,'pbt_probe'),(26,'pbt_probe_decay'),(33,'standard1e2')]}
    print('#22–26 and #33, absolute', c)
    print('relative to #22, #24', {n:[change(c[n],c[i]) for i in (22,24)] for n in (23,25,26,33)})
    print('fraction of absolute gap recovered', (c[23]-c[26])/(c[23]-c[24]))
    check_development_ensembles()
    ens = load(EVAL/'ensemble_seed32345_v1/result.json')
    for tag, m in ens['models'].items():
        assert sha(m['checkpoint']) == m['sha256']
        g = load(RUN / m['run'] / 'manifest.json')['generations']
        value, epoch = min((row['workers'][m['member']]['metrics'][P], row['epoch']) for row in g)
        assert epoch == m['epoch']
        other = ens['models'][tag.split('_')[0]+'_1e-3']
        if tag.endswith('_3e-3'):
            gen = load(RUN / other['run'] / 'manifest.json')['generations']
            assert value < min(row['workers'][other['member']]['metrics'][P] for row in gen)
    for seed, b in ens['question_B']['per_seed'].items():
        assert b['left']==f'{seed}_3e-3'
        close(change(b['ensemble'],b['left_holdout']),b['change_percent'])
    close(mean(b['change_percent'] for b in ens['question_B']['per_seed'].values()),ens['question_B']['mean_change_percent'])
    print('#27–28', ens['question_B'])


def check_pairs():
    fig = load(ROOT / 'published/results/report/figure_data.json')
    sources = {}
    measurements = {}
    def insert(names, models, lo, hi, ensemble, dis, gain, sample):
        key = frozenset(sha(p) for p in models)
        assert len(key)==2
        close(change(ensemble,min(lo,hi)), gain)
        if key in sources:
            for x,y in zip(measurements[key],(ensemble,dis,gain)): close(x,y)
        sources.setdefault(key, []).append(names)
        measurements[key] = (ensemble,dis,gain)
        return (sample,dis,-gain,change(max(lo,hi),min(lo,hi)))
    expected = {}
    for directory,sample in [('ensemble_800k_explore_v1','800k'),('diversity_8m_explore_v1','8M')]:
        d = EVAL / directory
        rec = load(d/'pairs.json')
        models = {}
        for name in rec['single']:
            model = (d / name / 'source.txt').read_text().strip()
            assert f'Loading model {model} for eval' in (d / name / 'test.log').read_text()
            source = local(model)
            if sample == '800k':
                manifest = load(source.parents[1] / 'manifest.json')
                if name.endswith(('_pbt', '_fixed')):
                    assert sha(model) == manifest['best']['checkpoint']['state']['sha256']
                else:
                    member = source.parent.name
                    _, epoch = min((g['workers'][member]['metrics'][P], g['epoch']) for g in manifest['generations'])
                    assert source.name == f'net_epoch-{epoch}_state.pt'
            else:
                epoch = int(name.rsplit('_e', 1)[1])
                assert source.name == f'net_epoch-{epoch}_state.pt'
            models[name] = model
        for x in rec['pairs']:
            a,b = x['a'],x['b']
            key = frozenset((a,b))
            expected[(sample,key)] = insert(key,[models[a],models[b]],
                        x['single_a'],x['single_b'],x['ensemble'],x['disagree_percent'],x['gain_vs_best_percent'],sample)
    ens = load(EVAL/'ensemble_seed32345_v1/result.json')
    qa = ens['question_A']
    for x in qa['same_lr']+qa['different_lr']:
        names = frozenset(x['pair'])
        expected[('8M',names)] = insert(names,[ens['models'][k]['checkpoint'] for k in x['pair']],
                x['left'],x['right'],x['ensemble'],x['disagree_percent'],x['gain_percent'],'8M')
    assert Counter(map(len,sources.values())) == {1:154, 2:1}
    shared_key, = [key for key in sources if len(sources[key])==2]
    del expected[('8M',sources[shared_key][0])]
    points = {(x['sample'],frozenset((x['a'],x['b']))):x for x in fig['pairs']}
    assert set(points) == set(expected)
    for key,(sample,dis,gain,gap) in expected.items():
        x = points[key]
        close(x['disagreement'],dis)
        close(x['improvement'],gain)
        close(x['gap'],gap)
    main = [x for x in points.values() if x['sample']=='8M']
    assert len(main)==50 and len(points)==155
    close(max(x['gap'] for x in main if x['improvement']>1), 6.132410331794458)
    print('#30 group counts', Counter(x['group'] for x in main))
    print('#30 same/different start LR means',mean(x['gain_percent'] for x in qa['same_lr']),
          mean(x['gain_percent'] for x in qa['different_lr']))


def predictions():
    import numpy as np
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT/'scripts'))
    from experiments.stage2a.analysis import score_metrics

    def get(path, sorted_ids=False):
        tab = pq.read_table(path)
        labels = tab['_label_'].to_numpy()
        scores = tab['scores'].combine_chunks().flatten().to_numpy().reshape(len(labels),3)
        if sorted_ids:
            ids = tab['__weaver_row_id__'].to_numpy()
            order = np.argsort(ids)
            assert np.array_equal(ids[order],np.arange(len(ids)))
            return labels[order],scores[order]
        return labels,scores

    def score(labels,scores):
        return score_metrics(labels,scores)[P]

    for directory in sorted(EVAL.glob('holdout_sel1m*')):
        if not (directory/'analysis.json').exists(): continue
        for p in sorted(directory.glob('evaluations/*/result.json')):
            r = load(p)
            lab, val = get(p.parent/f"attempt-{r['attempt']:03d}/evaluation.predictions.parquet",True)
            assert len(lab)==2825125
            close(score(lab,val),r['metrics'][P])
        print('rescored Test',directory.name,flush=True)
    for directory in ['ensemble_800k_explore_v1','diversity_8m_explore_v1']:
        d = EVAL/directory
        rec = load(d/'pairs.json')
        arrays = {}
        labels = None
        for k,v in rec['single'].items():
            lab, val = get(d/k/'predictions.parquet')
            if labels is not None: assert np.array_equal(lab,labels)
            labels = lab
            arrays[k] = val.astype(np.float64)
            close(score(lab,arrays[k]),v)
        for x in rec['pairs']:
            a,b=arrays[x['a']],arrays[x['b']]
            close(score(labels,(a+b)/2),x['ensemble'])
            close(100*np.mean(a.argmax(1)!=b.argmax(1)),x['disagree_percent'])
        print('rescored Validation',directory,len(rec['pairs']),'pair observations',flush=True)

    ens = load(EVAL/'ensemble_seed32345_v1/result.json')
    h = {}
    for k in ens['models']:
        num = int(k[1])
        dir_name = 'ensemble_seed22345_v1' if num<3 else 'ensemble_seed32345_v1'
        vlab, val = get(EVAL/dir_name/'sel1m'/k/'predictions.parquet', True)
        if h: assert np.array_equal(vlab, previous_labels)
        previous_labels=vlab
        h[k]=val
    for x in ens['question_A']['same_lr']+ens['question_A']['different_lr']:
        a,b=(h[k] for k in x['pair'])
        close(score(vlab,(a+b)/2),x['ensemble'])
        close(100*np.mean(a.argmax(1)!=b.argmax(1)),x['disagree_percent'])
    del h
    dev = load(ROOT/'configs/prepared/ensemble_8m_dev_v1/spec.json')['ensemble']['members']
    for num,q in enumerate(ens['question_B']['per_seed'].values(),1):
        if num==1:
            paths = []
            for m in dev:
                job = ROOT / m['predictions']
                result = load(job / 'result.json')
                paths.append(job / f"attempt-{result['attempt']:03d}" / Path(result['prediction_path']).name)
        else:
            d = EVAL/f'ensemble_seed{num}2345_v1'/'holdout'
            paths = [d/f's{num}_{k}'/'predictions.parquet' for k in ('3e-3','1e-3')]
        lab,a = get(paths[0],True)
        l,b = get(paths[1],True)
        assert len(lab)==2825125 and np.array_equal(l,lab)
        close(score(lab,a),q['left_holdout'])
        close(score(lab,(a+b)/2),q['ensemble'])
    print('rescored 15 three-seed Validation pairs and 3 Test ensembles',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',action='store_true')
    args = parser.parse_args()
    check_runs()
    check_results(campaign_records())
    check_pairs()
    if args.predictions:
        predictions()
    print('Late-trial checks passed.')
