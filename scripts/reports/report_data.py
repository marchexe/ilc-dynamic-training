#!/usr/bin/env python3
"""Extract the numbered-trial training records and the completed Test evaluations.

With the private records present, --refresh rebuilds the public registry and the default
command compares it to the records. --offline checks the public identities and arithmetic.
For a separate CPU replay of the Test metrics, run audit/check_predictions.py.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs/pbt'
EVAL = ROOT / 'runs/eval'
PREP = ROOT / 'configs/prepared'
OUT = ROOT / 'published/results/report/registry.json'
PRIMARY = 'validation_total_reference_mistag_geomean_percent'
JST = timezone(timedelta(hours=9))
SMALL = 'Test (2.8M)'
LARGE = 'Test (9.0M)'
SIZES = {SMALL: 2825125, LARGE: 8970477}


def read(path):
    return json.loads(path.read_text())


def rel(path):
    return str(Path(path).relative_to(ROOT))


@lru_cache(maxsize=1)
def recorded_root():
    """Find the original checkout from the frozen protocol's own specification path."""
    protocol = PREP / 'holdout_sel1m_v1/protocol.json'
    suffix = protocol.with_name('spec.json').relative_to(ROOT)
    recorded = Path(read(protocol)['spec']['path'])
    if not recorded.is_absolute() or not recorded.match(str(suffix)):
        raise ValueError(f'Unexpected specification location in {rel(protocol)}')
    return recorded.parents[len(suffix.parts) - 1]


def local(path):
    """Rebase absolute paths in the original records onto this checkout."""
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(recorded_root())
    return ROOT / path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, context):
    if actual != expected:
        raise ValueError(f'{context}: {actual!r} != {expected!r}')


def near(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12),
            f'{context}: {actual} != {expected}')


@lru_cache(maxsize=None)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked_file(rec):
    path = local(rec['path'])
    same(digest(path), rec['sha256'], str(path))
    if 'size_bytes' in rec:
        same(path.stat().st_size, rec['size_bytes'], str(path))
    return path


def jst(stamp):
    instant = datetime.fromisoformat(stamp)
    require(instant.tzinfo is not None, f'Missing time zone: {stamp}')
    return instant.astimezone(JST)


def iso(stamp):
    return jst(stamp).isoformat(timespec='seconds')


def duration(record):
    diff = jst(record['finished_at']) - jst(record['started_at'])
    require(diff.total_seconds() >= 0, 'Negative worker duration')
    return diff.total_seconds() / 3600


def run_record(path):
    m = read(path)
    same(m['status'], 'completed', str(path))
    gens = m['generations']
    shared = m['config']['shared']
    offset = -1 if shared.get('initialization_mode') == 'scratch' else 17
    unit = ('one-fifth slice' if shared.get('generations_per_epoch') == 5
            else 'capped epoch' if shared.get('samples_per_epoch') else 'epoch')
    members = {}
    main_hours = inherited_hours = probe_hours = 0.0
    probe_workers = probe_rounds = main_jets = probe_jets = 0
    for g in gens:
        for k, w in g['workers'].items():
            hours = duration(w)
            # #4's manifest contains #3's original immutable generation records.
            if jst(w['started_at']) < jst(m['started_at']):
                require(path.parent.name == 'windowed_pbt_v2_100epochs', f'Unexpected reused worker: {path}')
                inherited_hours += hours
            else:
                main_hours += hours
            v = w['metrics'][PRIMARY]
            require(v is not None and math.isfinite(v), f'{path}: missing {k}/{g["epoch"]}')
            main_jets += w['metrics'].get('train_data_audit', {}).get('consumed', {}).get('count', 0)
            if k not in members or v < members[k]['validation']:
                members[k] = dict(validation=v, epoch=g['epoch'] - offset, weaver_epoch=g['epoch'], lr=w['lr'],
                                  start_lr=gens[0]['workers'][k]['lr'])
        if g.get('probes'):
            probe = g['probes']
            same(probe['status'], 'completed', str(path))
            manifest = read(local(probe['directory']) / 'probe_manifest.json')
            probe_rounds += 1
            for pg in manifest['generations']:
                same(set(pg['workers']), set(probe['members']), str(path))
                for name, worker in pg['workers'].items():
                    probe_hours += duration(worker)
                    probe_workers += 1
                    same((worker['status'], worker['returncode']), ('completed', 0), f'{path}: probe {name}')
                    count = worker['metrics']['train_data_audit']['consumed']['count']
                    same(count, probe['members'][name]['metrics']['train_data_audit']['consumed']['count'], name)
                    probe_jets += count
    if inherited_hours:
        previous = read(RUNS / 'windowed_pbt_v2/manifest.json')['generations']
        same(gens[:len(previous)] == previous, True, 'continuation prefix')
    winner = min(members, key=lambda k: members[k]['validation'])
    selected = dict(member=winner, **members[winner])
    b = m['best']
    same((winner, selected['weaver_epoch'], selected['validation'], PRIMARY),
         (b['member'], b['epoch'], b['metric_value'], b['metric']), str(path))
    checkpoint = local(b['state_path'])
    selected.update(sha256=digest(checkpoint), checkpoint=rel(checkpoint), test_ids=[])
    source = local(b['source_state_path'])
    same(source, path.parent / winner / f'net_epoch-{b["epoch"]}_state.pt', rel(path))
    same(digest(source), selected['sha256'], rel(source))
    selected['source_checkpoint'] = rel(source)
    if b.get('source_checkpoint', {}).get('state'):
        checked_file(b['source_checkpoint']['state'])
    if b.get('checkpoint', {}).get('state'):
        checked_file(b['checkpoint']['state'])
        same(selected['sha256'], b['checkpoint']['state']['sha256'], str(path))
    return dict(source=rel(path), start=iso(m['started_at']), end=iso(m['finished_at']),
                gpu_hours=main_hours + probe_hours, worker_gpu_hours=main_hours, probe_gpu_hours=probe_hours,
                inherited_gpu_hours=inherited_hours, manifest_gpu_hours=main_hours + inherited_hours + probe_hours,
                probe_rounds=probe_rounds, probe_workers=probe_workers, probe_jets=probe_jets, main_jets=main_jets or None,
                epochs=len(gens), epoch_unit=unit, first_epoch=gens[0]['epoch'] - offset, last_epoch=gens[-1]['epoch'] - offset,
                seed=shared['seed'], train_suffix=shared['train_suffix'], validation_suffix=shared['validation_suffix'],
                models=len(members), members=dict(sorted(members.items(), key=lambda kv: kv[1]['start_lr'])),
                selected=selected, final_validation={k: w['metrics'][PRIMARY] for k, w in gens[-1]['workers'].items()})


def check_sample(audit, dataset):
    same(audit['dataset']['fingerprint'], dataset['audit_fingerprint'], 'Test dataset fingerprint')
    same((audit['dataset']['total_rows'], audit['consumed']['unique_ids'], audit['consumed']['count'],
          audit['consumed']['repeated_ids'], audit['exhausted']),
         (dataset['rows'], dataset['rows'], dataset['rows'], 0, True), 'Test row coverage')


def evaluation(path, ck, protocol, protocol_sha, metric):
    r = read(path)
    same((r['status'], r['returncode'], r['checkpoint_id'], r['checkpoint_sha256'], r['protocol_sha256']),
         ('completed', 0, ck['id'], ck['checkpoint']['sha256'], protocol_sha), rel(path))
    same(local(r['checkpoint']), checked_file(ck['checkpoint']), rel(path))
    check_sample(r['metrics']['validation_data_audit'], protocol['dataset'])
    near(r['metrics'][PRIMARY], metric, rel(path))
    if protocol.get('frozen_at'):
        require(jst(protocol['frozen_at']) <= jst(r['started_at']), f'{path}: checkpoint freeze postdates inference')
    return dict(source=rel(path), id=ck['id'], finished=iso(r['finished_at']), started=iso(r['started_at']),
                gpu_hours=duration(r), prediction=rel(local(r['prediction_path'])), type='inference')


class Inventory:
    """One endpoint per sample and checkpoint content, with all IDs and evaluation records attached."""
    def __init__(self):
        self.test = {}
        self.keys = {}

    def add(self, alias, sample, value, role, campaign, obs, *, run=None, member=None, epoch=None,
            sha=None, components=()):
        key = sample, sha or tuple(sorted(components))
        if key not in self.keys:
            require(alias not in self.test, f'ID reused for another checkpoint: {alias}')
            self.keys[key] = alias
            self.test[alias] = dict(sample=sample, value=value, run=run, member=member, epoch=epoch,
                                    sha256=sha, components=list(components), first_date=None, aliases=[],
                                    roles=[], campaigns=[], observations=[])
        canonical = self.keys[key]
        t = self.test[canonical]
        same((run, member, epoch), (t['run'], t['member'], t['epoch']), alias)
        near(t['value'], value, alias)
        for field, item in [('aliases', alias), ('roles', role), ('campaigns', campaign)]:
            if item not in t[field]:
                t[field].append(item)
        obs = dict(campaign=campaign, **obs)
        if obs not in t['observations']:
            t['observations'].append(obs)
        dates = [o['finished'] for o in t['observations'] if o.get('finished')]
        t['first_date'] = min(dates, default=None)
        return canonical


def manifest_identity(runs, ck, role):
    state = checked_file(ck['checkpoint'])
    if role == 'pretrained':
        same((ck['member'], ck['weaver_epoch'], state.name), ('initial_resume', 17, 'net_epoch-17_state.pt'), ck['id'])
        return dict(run=None, member='initial_resume', epoch=0, sha=digest(state))
    name = state.relative_to(RUNS).parts[0]
    if ck.get('run'):
        same(ck['run'], name, ck['id'])
    r = runs[name]
    m = ck['member']
    epoch = ck.get('weaver_epoch', ck.get('epoch'))
    if role == 'final member':
        same(epoch - 17, r['last_epoch'], ck['id'])
        expected = r['final_validation'][m]
        same(state.parent.name, m, ck['id'])
        same(state.name, f'net_epoch-{epoch}_state.pt', ck['id'])
    elif role == 'member best':
        expected = r['members'][m]['validation']
        same((m, epoch, state), (state.parent.name, r['members'][m]['weaver_epoch'],
                                 RUNS / name / m / f'net_epoch-{epoch}_state.pt'), ck['id'])
    else:
        s = r['selected']
        same((m, epoch, digest(state)), (s['member'], s['weaver_epoch'], s['sha256']), ck['id'])
        expected = s['validation']
    validation = ck.get('validation_metric', ck.get('global_best_validation_metric'))
    if validation is not None:
        near(validation, expected, ck['id'])
    if ck.get('training_seed') is not None:
        same(ck['training_seed'], r['seed'], ck['id'])
    return dict(run=name, member=m, epoch=epoch - 17, sha=digest(state))


def frozen_campaigns(inv, runs):
    protocols = {p.parent.name: p for p in PREP.glob('*/protocol.json') if 'checkpoints' in read(p)}
    discovered = {p.parent.name for p in EVAL.glob('*/evaluations')}
    same(set(protocols), discovered, 'frozen campaign coverage')
    for name, p in sorted(protocols.items(), key=lambda item: read(item[1])['frozen_at']):
        prot = read(p)
        protocol_sha = digest(p)
        same(protocol_sha, p.with_suffix('.sha256').read_text().strip(), rel(p))
        output = EVAL / name
        analysis = read(output / 'analysis.json')
        if 'rows' in analysis:
            same(analysis['protocol_sha256'], protocol_sha, name)
            values = {row['checkpoint_id']: row['independent_holdout_primary'] for row in analysis['rows']}
            for row in analysis['rows']:
                ck = next(c for c in prot['checkpoints'] if c['id'] == row['checkpoint_id'])
                same((row['checkpoint_sha256'], row['weaver_epoch'], row['training_seed']),
                     (ck['checkpoint']['sha256'], ck['weaver_epoch'], ck['training_seed']), row['checkpoint_id'])
        else:
            values = {k: v[PRIMARY] for k, v in analysis['metrics'].items()}
        checks = {ck['id']: ck for ck in prot['checkpoints']}
        same(set(checks), set(values), name)
        same(set(checks), {dir.name for dir in (output / 'evaluations').iterdir() if dir.is_dir()}, name)
        for cid, ck in checks.items():
            for evidence in ck.get('provenance', []):
                checked_file(evidence)
            role = 'run best'
            identity_ck = ck
            if ck['selection'] == 'stage2a_reference':
                ref = checked_file(ck['stage2a_result'])
                source = checked_file(ck['source_protocol']) if ck.get('source_protocol') else protocols['stage2a_holdout_v1']
                identity_ck = next(c for c in read(source)['checkpoints'] if c['id'] == read(ref)['checkpoint_id'])
                same(identity_ck['checkpoint']['sha256'], ck['checkpoint']['sha256'], cid)
                near(read(ref)['metrics'][PRIMARY], ck['stage2a_holdout_metric'], cid)
                role = 're-evaluated reference'
            elif ck['selection'] == 'original_pretrained_epoch17':
                role = 'pretrained'
            else:
                same(ck['selection'], 'validation_primary_global_best', cid)
            identity = manifest_identity(runs, identity_ck, role)
            same(prot['dataset']['rows'], SIZES[SMALL], name)
            path = output / 'evaluations' / cid / 'result.json'
            obs = evaluation(path, ck, prot, protocol_sha, values[cid])
            inv.add(cid, SMALL, values[cid], role, name, obs, **identity)
            for path in sorted(output.glob(f'failed_launches/*/{cid}.result.json')):
                if read(path)['status'] == 'completed':
                    archived = evaluation(path, ck, prot, protocol_sha, values[cid])
                    if archived['started'] != obs['started'] or archived['finished'] != obs['finished']:
                        inv.add(cid, SMALL, values[cid], role, name, archived, **identity)
                    else:
                        same(read(path), read(output / 'evaluations' / cid / 'result.json'), 'archived result copy')


def stage3(inv, runs):
    out = EVAL / 'stage3_train8m_v1'
    report = read(out / 'report/analysis.json')
    freeze = read(out / 'sealed_test/selection_freeze.json')
    same(freeze['checkpoints'], report['sealed_test']['checkpoints'], 'Stage 3 selection freeze')
    same(freeze['protocol_sha256'], digest(PREP / 'stage3_train8m_v1/protocol_v2.json'), 'Stage 3 plan')
    for folder, key, sample, prefix in [('sealed_test', 'sealed_test', LARGE, 'test9m_'),
                                         ('holdout_descriptive', 'holdout', SMALL, 'test28m_')]:
        root = out / folder
        prot = read(root / 'evaluation_protocol.json')
        protocol_sha = hashlib.sha256(json.dumps(prot, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        expected = [c for c in freeze['checkpoints'] if key == 'sealed_test' or c['role'] == 'validation_global_best']
        same(prot['checkpoints'], expected, folder)
        ids = {c['id'] for c in expected}
        same(ids, set(report[key]['metrics']), folder)
        same(ids, {p.parent.name for p in root.glob('evaluations/*/result.json')}, folder)
        same(prot['dataset']['rows'], SIZES[sample], folder)
        for ck in expected:
            cid = ck['id']
            role = {'validation_global_best': 'run best', 'final_member': 'final member'}[ck['role']]
            identity = manifest_identity(runs, ck, role)
            value = report[key]['metrics'][cid][PRIMARY]
            obs = evaluation(root / 'evaluations' / cid / 'result.json', ck, prot, protocol_sha, value)
            require(jst(freeze['frozen_at']) <= jst(obs['started']), f'{cid}: checkpoint freeze postdates inference')
            inv.add(prefix + cid, sample, value, role, f'{out.name}/{folder}', obs, **identity)


def ensembles(inv, runs):
    dev = 'holdout_ensemble_8m_dev_v1'
    spec = read(PREP / 'ensemble_8m_dev_v1/spec.json')
    dpath = EVAL / dev / 'result.json'
    d = read(dpath)
    comp = []
    for model in spec['ensemble']['members']:
        cid = model['id']
        t = inv.test[cid]
        require(t['sha256'].startswith(model['checkpoint_sha256_prefix']), cid)
        same(read(local(model['predictions']) / 'result.json')['checkpoint_sha256'], t['sha256'], cid)
        near(t['value'], d['values'][cid], cid)
        comp.append(cid)
    for contrast in d['comparisons']:
        near(contrast['left_value'], inv.test[contrast['left']]['value'], contrast['left'])
        near(contrast['right_value'], d['values']['ensemble'], dev)
        near(contrast['change_percent'], 100 * (contrast['right_value'] / contrast['left_value'] - 1), dev)
    # The result has no time field. Its score already appears in the follow-up
    # spec dated Nov 23, the day the development spec selected the pair.
    pair_value = d['values']['ensemble']
    inv.add('ens_s1_pair', SMALL, pair_value, 'prediction mean', dev,
            dict(source=rel(dpath), finished='2026-11-23', date_basis='dated development and follow-up specifications',
                 type='scored saved predictions'), components=comp)
    canonical = {f's1_{lr}': k for lr, k in zip(['3e-3', '1e-3'], comp)}
    for seed, group in [(22345, 's2'), (32345, 's3')]:
        name = f'ensemble_seed{seed}_v1'
        directory = EVAL / name
        path = directory / 'result.json'
        result = read(path)
        plan = local(result['spec'])
        same(digest(plan), result['spec_sha256'], name)
        planned = read(plan)
        same(set(planned['models']), set(result['models']), name)
        dr = directory / 'holdout'
        expected = {k for k in result['models'] if k.startswith(group + '_')}
        same({p.parent.name for p in dr.glob('*/done.json')}, expected, name)
        for k, model in result['models'].items():
            run, member, epoch = model['run'], model['member'], model['epoch']
            rule = planned['models'][k]
            require(rule.startswith(f'{run}, member {member},'), f'{name}: {k} protocol')
            if match := re.search(r', epoch (\d+)\b', rule):
                same(int(match.group(1)), epoch, k)
            else:
                require('the epoch with its best sel1m_tail value' in rule, f'{name}: unrecognized selection rule')
            info = dict(id=k, member=member, epoch=epoch, checkpoint=dict(path=model['checkpoint'], sha256=model['sha256']),
                        validation_metric=model.get('training_time_sel1m'), run=run)
            ident = manifest_identity(runs, info, 'member best')
            if k not in expected:
                t = inv.test[canonical[k]]
                same(t['sha256'], ident['sha'], k)
                if 'member best' not in t['roles']:
                    t['roles'].append('member best')
                continue
            done = read(dr / k / 'done.json')
            cmd = done['command']
            same(local(cmd[cmd.index('--model-prefix') + 1]), local(model['checkpoint']), k)
            dataset = read(PREP / 'holdout_sel1m_train8m_lr3e-3_v1/protocol.json')['dataset']
            check_sample(read(dr / k / 'evaluation.log.validation.None.audit.json'), dataset)
            obs = dict(source=rel(dr / k / 'done.json'), finished=iso(done['finished_at']), type='inference',
                       prediction=rel(dr / k / 'predictions.parquet'))
            canonical[k] = inv.add('ens_' + k, SMALL, done['metric'], 'member best', name, obs, **ident)
        q = result['question_B']
        if group == 's2':
            qseed = dict(left=q['left'], left_holdout=q['holdout'][q['left']], ensemble=q['ensemble'],
                         change_percent=q['change_percent'])
            for k, v in q['holdout'].items():
                near(v, inv.test[canonical[k]]['value'], k)
        else:
            for old in ('s1', 's2'):
                prev = q['per_seed'][old]
                near(prev['ensemble'], inv.test['ens_' + old + '_pair']['value'], old)
                near(prev['left_holdout'], inv.test[canonical[prev['left']]]['value'], old)
            qseed = q['per_seed'][group]
        left = min(expected, key=lambda k: result['models'][k]['training_time_sel1m'])
        same(qseed['left'], left, name)
        near(qseed['left_holdout'], inv.test[canonical[left]]['value'], name)
        near(qseed['change_percent'], 100 * (qseed['ensemble'] / qseed['left_holdout'] - 1), name)
        components = [canonical[k] for k in sorted(expected, reverse=True)]
        last_component = max(inv.test[c]['first_date'] for c in components)
        if group == 's2':
            # This program set finished_at before Test inference. The seed-32345
            # analysis reads this result; its completion bounds the scoring date.
            upper = iso(read(EVAL / 'ensemble_seed32345_v1/result.json')['finished_at'])
            same(last_component[:10], upper[:10], 'cannot bound seed-22345 scoring to one day')
            date, basis = upper[:10], 'between component completion and the three-seed analysis'
        else:
            date, basis = iso(result['finished_at']), 'three-seed result completion'
            require(date >= last_component, 'ensemble completion predates components')
        inv.add('ens_' + group + '_pair', SMALL, qseed['ensemble'], 'prediction mean', name,
                dict(source=rel(path), finished=date, date_basis=basis,
                     type='scored saved predictions'), components=components)
    for k, cid in canonical.items():
        if 'ens_' + k not in inv.test[cid]['aliases']:
            inv.test[cid]['aliases'].append('ens_' + k)


def trial_runs():
    # Imported lazily so the static report renderer can also import load().
    if __package__:
        from . import export_report_trials as trials
    else:
        import export_report_trials as trials
    return [r for _, _, _, items in trials.PHASES for item in items for r in item[2]]


def worker_log_bounds(path):
    raw = path.read_text()
    stamps = re.findall(r'^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\]', raw, re.M)
    require(re.search(r"'gpus', '\d+'", raw) is not None, f'{path}: expected one GPU')
    require(len(stamps) >= 2, f'{path}: missing worker timestamps')
    return [datetime.strptime(t, '%Y-%m-%d %H:%M:%S,%f').replace(tzinfo=JST) for t in (stamps[0], stamps[-1])]


def ancillary_timing():
    # Only private worker logs for observed additional jobs. CPU pair scoring
    # and bootstrap time are outside these single-GPU measurements.
    groups = [(21, 'weight_averaging_sel1m_v1', '**/test.log', 'Validation weight averages and anchor'),
              (27, 'ensemble_8m_explore_v1', '*/test.log', 'Validation ensemble screen'),
              (28, 'ensemble_seed22345_smoke', '*/evaluation.log', 'Validation smoke check'),
              (28, 'ensemble_seed22345_v1', 'sel1m/*/evaluation.log', 'Validation component predictions'),
              (28, 'ensemble_seed32345_v1', 'sel1m/*/evaluation.log', 'Validation component predictions'),
              (28, 'ensemble_seed22345_v1', 'holdout/*/evaluation.log', 'Test component predictions'),
              (28, 'ensemble_seed32345_v1', 'holdout/*/evaluation.log', 'Test component predictions'),
              (29, 'ensemble_800k_explore_v1', '*/test.log', 'Validation component predictions'),
              (30, 'diversity_8m_explore_v1', '*/test.log', 'Validation component predictions'),
              (None, 'averaging_8m_explore_v1', '*/test.log', 'Validation weight averages and controls')]
    records = []
    for trial, campaign, pattern, purpose in groups:
        directory = EVAL / campaign
        logs = sorted(directory.glob(pattern))
        require(logs, f'No logs: {directory}/{pattern}')
        hours = sum((end - start).total_seconds() / 3600 for start, end in map(worker_log_bounds, logs))
        records.append(dict(trial=trial, purpose=purpose, source=f'{rel(directory)}/{pattern}', workers=len(logs),
                            gpu_hours_lower_bound=hours))
    path = ROOT / 'runs/branch/distill_smoke/train.log'
    start, end = worker_log_bounds(path)
    records.append(dict(trial=32, purpose='Distillation smoke check', source=rel(path), workers=1,
                        gpu_hours_lower_bound=(end - start).total_seconds() / 3600))
    return records


def weight_average_screen():
    path = EVAL / 'averaging_8m_explore_v1'
    report = read(path / 'results.json')
    same(report['errors'], {}, str(path))
    values = report['results']
    same(set(values), {p.parent.name for p in path.glob('*/score.json')}, str(path))
    for job, value in values.items():
        rec = read(path / job / 'score.json')
        near(value, rec['metric'], job)
        near(value, rec['metrics'][PRIMARY], job)
        checked_file(rec['checkpoint'])
        for ck in read(path / job / 'sources.json')['sources']:
            checked_file(ck)
    return dict(source=rel(path / 'results.json'), sample='Validation (1M)', values=values)


def branch_records():
    """Read the branch's original per-epoch summary and its single-GPU worker logs.

    The branch runner has no per-worker start/exit ledger. The time bracket per
    log omits process startup/exit and can truncate an interrupted worker.
    The timestamp convention is confirmed by matching the parent run's worker
    log to the same worker's UTC start and finish in its manifest.
    """
    parent = 'sel1m_train8m_standard_part_3e-3'
    parent_run = RUNS / parent
    member = 'flat_decay_3000e-6'
    source_weights = parent_run / member / 'net_epoch-52_state.pt'
    orig = {g['epoch']: g['workers'][member] for g in read(parent_run / 'manifest.json')['generations']}
    result = {}
    started, ended = worker_log_bounds(local(orig[53]['log']))
    require(jst(orig[53]['started_at']) <= started <= ended <= jst(orig[53]['finished_at']), 'worker log timezone')
    for run, key in [('dropout0_std3e-3_from52', 'dropout0'), ('distill_std3e-3_from52', 'distill')]:
        path = ROOT / 'runs/branch' / run
        rows = read(path / 'results.json')
        for ep, row in rows.items():
            same((row['original'], row['lr']), (orig[int(ep)]['metrics'][PRIMARY], orig[int(ep)]['lr']), run)
        same(digest(path / 'net/net_epoch-52_state.pt'), digest(source_weights), run)
        timed = [(int(log.stem.split('-')[1]), *worker_log_bounds(log)) for log in sorted(path.glob('epoch-[0-9][0-9].log'))]
        best = min(rows, key=lambda ep: rows[ep][key])
        result[run] = dict(source=rel(path / 'results.json'), parent=parent, parent_member=member,
                           parent_epoch=35, parent_sha256=digest(source_weights), epochs=len(rows),
                           start=timed[0][1].isoformat(timespec='seconds'), last_logged=timed[-1][2].isoformat(timespec='seconds'),
                           gpu_hours_lower_bound=sum((end - start).total_seconds() / 3600 for _, start, end in timed),
                           incomplete_epochs=[ep - 17 for ep, _, _ in timed if str(ep) not in rows],
                           validation=rows[best][key], epoch=int(best) - 17,
                           selected_sha256=digest(path / 'net' / f'net_epoch-{best}_state.pt'))
    return result


def extract(run_names):
    runs = {r: run_record(RUNS / r / 'manifest.json') for r in sorted(set(run_names))}
    inv = Inventory()
    frozen_campaigns(inv, runs)
    stage3(inv, runs)
    ensembles(inv, runs)
    for r in runs.values():
        s = r['selected']
        s['test_ids'] = [k for k, t in inv.test.items() if t['sha256'] == s['sha256']]
        s['test_status'] = ('evaluated' if any(inv.test[k]['run'] == Path(r['source']).parent.name
                                              for k in s['test_ids']) else
                            'identical evaluated weights' if s['test_ids'] else 'no recorded Test evaluation')
    gates = sorted((EVAL / 'stage2b_train8m_readiness_v1/pbt').glob('*/manifest.json'))
    gates += sorted((EVAL / 'stage3_train8m_v1/gate').glob('*/manifest.json'))
    require(len(gates) >= 3, 'Missing readiness or gate records')
    gates += sorted(RUNS.glob('*smoke*/manifest.json'))
    return dict(schema_version=2, metric=PRIMARY, runs=runs, test=dict(sorted(inv.test.items())),
                technical_runs={p.parent.name: run_record(p) for p in gates}, branches=branch_records(),
                ancillary_timing=ancillary_timing(), averaging_8m=weight_average_screen())


def validate(data):
    same(data['schema_version'], 2, 'registry schema')
    tests = data['test']
    identities = set()
    aliases = set()
    for cid, t in tests.items():
        require(cid in t['aliases'] and not aliases.intersection(t['aliases']), cid)
        aliases.update(t['aliases'])
        require(math.isfinite(t['value']) and t['value'] > 0, cid)
        if t['components']:
            require(len(set(t['components'])) == 2 and t['sha256'] is None, cid)
            for c in t['components']:
                same(tests[c]['sample'], t['sample'], cid)
            ident = tuple(sorted(t['components']))
        else:
            require(len(t['sha256']) == 64 and len(bytes.fromhex(t['sha256'])) == 32, cid)
            ident = t['sha256']
            if t['run'] is None:
                same(t['roles'], ['pretrained'], cid)
            else:
                r = data['runs'][t['run']]
                for role in t['roles']:
                    if role in ('run best', 're-evaluated reference'):
                        same((t['member'], t['epoch'], t['sha256']),
                             (r['selected']['member'], r['selected']['epoch'], r['selected']['sha256']), cid)
                    elif role == 'member best':
                        same(t['epoch'], r['members'][t['member']]['epoch'], cid)
                    elif role == 'final member':
                        same(t['epoch'], r['last_epoch'], cid)
                    else:
                        raise ValueError(f'{cid}: unknown role {role}')
        key = t['sample'], ident
        require(key not in identities and t['sample'] in SIZES, cid)
        identities.add(key)
        same(t['first_date'], min(o['finished'] for o in t['observations']), cid)
    by_alias = {a: t for t in tests.values() for a in t['aliases']}
    for path in sorted(PREP.glob('*/protocol.json')):
        for ck in read(path).get('checkpoints', []):
            t = by_alias[ck['id']]
            same(t['sha256'], ck['checkpoint']['sha256'], ck['id'])
            same(t['sample'], SMALL, ck['id'])
            require(any(o.get('id') == ck['id'] and o['campaign'] == path.parent.name
                        for o in t['observations']), rel(path))
    with (ROOT / 'published/results/large_dataset/sealed_test_checkpoints.csv').open() as stream:
        for row in csv.DictReader(stream):
            t = by_alias['test9m_' + row['id']]
            same((t['member'], t['sample']), (row['member'], LARGE), row['id'])
            near(t['value'], float(row['primary']), row['id'])
            if row['role'] == 'validation_global_best':
                small = by_alias['test28m_' + row['id']]
                same((small['sha256'], small['sample']), (t['sha256'], SMALL), row['id'])
    for c in ('ensemble_seed22345_v1', 'ensemble_seed32345_v1'):
        for k in read(PREP / c / 'spec.json')['models']:
            t = by_alias['ens_' + k]
            require(any(tests[component] is t for component in by_alias['ens_' + k[:2] + '_pair']['components']), k)
    for name, r in {**data['runs'], **data['technical_runs']}.items():
        s = r['selected']
        winner = r['members'][s['member']]
        same((winner['epoch'], winner['weaver_epoch']), (s['epoch'], s['weaver_epoch']), name)
        near(winner['validation'], s['validation'], name)
        same(set(r['members']), set(r['final_validation']), name)
        same(len(r['members']), r['models'], name)
        near(s['validation'], min(m['validation'] for m in r['members'].values()), name)
        same(set(s['test_ids']), {k for k, t in tests.items() if t['sha256'] == s['sha256']}, name)
        near(r['gpu_hours'], r['worker_gpu_hours'] + r['probe_gpu_hours'], name)
        near(r['manifest_gpu_hours'], r['gpu_hours'] + r['inherited_gpu_hours'], name)
    same(set(data['runs']), set(trial_runs()), 'trial run coverage')


def load():
    return read(OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.offline or not RUNS.is_dir():
        require(not args.refresh, 'Raw run records required for refresh')
        validate(load())
        print('Registry internal consistency verified (offline).')
        return
    fresh = extract(trial_runs())
    validate(fresh)
    if args.refresh:
        OUT.write_text(json.dumps(fresh, indent=1, allow_nan=False) + '\n')
    else:
        require(load() == fresh, 'Registry differs from original records. Review --refresh output.')
    print(f'{len(fresh["runs"])} training manifests, {len(fresh["technical_runs"])} technical manifests, '
          f'{len(fresh["test"])} distinct Test endpoints checked.')


if __name__ == '__main__':
    main()
