#!/usr/bin/env python3
"""Regression checks for report data, rendered pages and semantic links.

Use --html DIR after a Sphinx build to resolve all local links. --figures
renders all nine SVGs into a temporary directory and compares their bytes.
--originals checks tracked plot data and loss trajectories against the manifests.
"""
import argparse
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
import json
from math import isclose
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import build_log
import build_report
import export_report_trials as trials
import publication_figures as figures
import report_data
import report_text

ROOT = build_report.ROOT
TRIAL_IDS = {f't{i}' for i in range(1, 34)}


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.ids = []
        self.links = set()
        self.figure_ids = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.append(a['id'])
            if tag == 'figure':
                self.figure_ids.append(a['id'])
        for key in ('href', 'src', 'srcset'):
            if a.get(key):
                self.links.add(a[key])


@lru_cache(maxsize=None)
def parsed(path):
    return Page(path.read_text())


def check_links(path, full_site):
    for link in parsed(path).links:
        url = urlsplit(link)
        if url.netloc or url.scheme:
            project = '/marchexe/ilc-dynamic-training/'
            if url.netloc == 'github.com' and url.path.startswith(project):
                parts = url.path.removeprefix(project).split('/', 2)
                if len(parts) == 3 and parts[:2] in (['tree', 'main'], ['blob', 'main']):
                    assert (ROOT / unquote(parts[2])).exists(), (path, link)
            continue
        dest = path.parent / unquote(url.path) if url.path else path
        if not full_site and dest.suffix == '.html' and dest.name not in ('log.html', 'overview.html'):
            continue
        if not full_site and dest.name == 'trials.csv' and '_downloads' in dest.parts:
            dest = ROOT / 'published/results/report/trials.csv'
        assert dest.is_file(), (path, link)
        if url.fragment and dest.suffix == '.html':
            assert unquote(url.fragment) in parsed(dest).ids, (path, link)


def check_pages(site, full_site):
    for name, render, other in [('overview', build_report.render, 'log'), ('log', build_log.render, 'overview')]:
        path = site / f'{name}.html'
        source = path.read_text()
        assert source == render(), f'Stale {path}'
        doc = parsed(path)
        assert len(doc.ids) == len(set(doc.ids)), [k for k, v in Counter(doc.ids).items() if v > 1]
        assert TRIAL_IDS == {s for s in doc.ids if re.fullmatch(r't\d+', s)}, name
        assert {f'{other}.html#{s}' for s in TRIAL_IDS} <= doc.links, (name, 'trial link missing')
        if name == 'overview':
            order = ['fig-1'] + [report_text.FIGURES[key][1] for key in build_report.FIGNO if key != 'timeline']
            assert order == doc.figure_ids, 'Duplicate, missing or reordered semantic figure IDs'
            assert 'data-anchor="fig-1">Research timeline' in source
            for key, n in build_report.FIGNO.items():
                anchor = report_text.FIGURES[key][1]
                assert f'data-anchor="{anchor}">Figure {n}.' in source, (anchor, n)
        assert '{fig:' not in source
        if name == 'log':
            db = trials.registry()
            for key, endpoint in db['test'].items():
                assert f'<code>{key}</code>' in source, f'Missing Test endpoint {key}'
                if endpoint['sha256']:
                    assert endpoint['sha256'] in source, f'Missing checkpoint SHA for {key}'
            for inventory in (db['runs'], db['technical_runs']):
                for run, item in inventory.items():
                    assert run in source and item['selected']['sha256'] in source, run
            for branch in db['branches'].values():
                assert branch['selected_sha256'] in source and branch['parent_sha256'] in source
            assert not re.search(r'\bFigure \d+', source), 'Use semantic report links in the log'
        if name == 'log' and full_site:
            download, = (link for link in doc.links if link.endswith('/trials.csv'))
            assert (site / download).read_bytes() == (ROOT / 'published/results/report/trials.csv').read_bytes()
        check_links(path, full_site)
    if full_site:
        for path in site.rglob('*.html'):
            if '_static' not in path.parts:
                check_links(path, True)


def same(a, b):
    assert isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (a, b)


def check_numbers(db):
    report_data.validate(db)
    fig = figures.data()['overview']
    tests = db['test']
    # Cross-check the independently extracted figure and table sources.
    for row in fig['sel800k']['seeds']:
        for method, prefix in [('standard', 'standard'), ('constant', 'fixed'), ('pbt', 'pbt')]:
            same(row[method], tests[f'{prefix}_sel1m_s{row["seed"]}']['value'])
        for contrast, ref in [('pbt_vs_standard', 'standard'), ('pbt_vs_constant', 'constant')]:
            same(row[contrast]['change'], 100 * (row['pbt'] / row[ref] - 1))
    grid = json.loads((ROOT / 'audit/pooled_constant_lr.json').read_text())
    same(grid['mean_change_percent'], sum(row['pbt_vs_constant']['change'] for row in fig['sel800k']['seeds']) / 3)
    for i, row in enumerate(fig['ensemble']['seeds'], 1):
        t = tests[f'ens_s{i}_pair']
        same(row['ensemble'], t['value'])
        comps = [tests[k] for k in t['components']]
        for field, score in [('model_3e3', 'better'), ('model_1e3', 'other')]:
            m = row[field]
            c, = (t for t in comps if (t['run'], t['member'], t['epoch'] + 17) ==
                  (m['run'], m['member'], m['epoch']))
            same(c['value'], row[score])
        same(row['change'], 100 * (row['ensemble'] / row['better'] - 1))
    for trial, score in fig['grid_test'].items():
        same(score, tests[report_text.ROWS[trial][2]]['value'])
    for trial, key in [(22, 'std_1e3'), (23, 'pbt'), (24, 'std_3e3'), (25, 'probe'), (26, 'probe_decay')]:
        same(fig['train8m'][key], tests[report_text.ROWS[str(trial)][2]]['value'])
    all_trials = [str(n) for _, _, _, items in trials.PHASES for n, _, _ in items]
    assert all_trials == list(map(str, range(1, 34)))
    assert sorted(all_trials) == sorted(n for ch in report_text.CHAPTERS for n in ch['primary'] + ch['support'])
    assert sorted(build_log.REPORT) == sorted(all_trials)


def check_originals():
    assert json.loads(json.dumps(figures.extract())) == figures.data(), 'Stale figure_data.json'
    curves = json.loads((ROOT / 'published/results/sel1m/train8m_followups.json').read_text())['loss_curves']
    for key, run, member in [('800k', 'sel1m_standard_part', 'flat_decay_100e-6'),
                             ('8M', 'sel1m_train8m_standard_part_3e-3', 'flat_decay_3000e-6')]:
        gen = json.loads((figures.RUNS / run / 'manifest.json').read_text())['generations']
        assert len(gen) == len(curves[key]['epochs']) == 50
        for g, pt in zip(gen, curves[key]['epochs']):
            w = g['workers'][member]['metrics']
            assert (pt['epoch'], pt['train'], pt['selection']) == (g['epoch'], w['train_loss'], w['validation_loss'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--html', type=Path)
    ap.add_argument('--originals', action='store_true')
    ap.add_argument('--figures', action='store_true')
    args = ap.parse_args()
    check_numbers(trials.registry())
    check_pages(args.html or ROOT / 'docs/_extra', bool(args.html))
    with TemporaryDirectory() as dest:
        rebuilt = Path(dest)
        assert trials.write_tables(rebuilt) == len(trials.registry()['runs'])
        for path in ('docs/report_trials.inc', 'docs/report_runs.inc', 'published/results/report/runs.csv',
                     'published/results/report/trials.csv'):
            assert (rebuilt / path).read_bytes() == (ROOT / path).read_bytes(), f'Stale {path}'
    if args.originals:
        check_originals()
    if args.figures:
        src = figures.OUT
        with TemporaryDirectory() as dest:
            figures.OUT = Path(dest)
            try:
                for plot in figures.FIGURES:
                    plot()
                expected = {v[0] for v in report_text.FIGURES.values()}
                expected |= {name.replace('.svg', '_mobile.svg') for name in expected}
                assert expected == {f.name for f in figures.OUT.glob('*.svg')}
                for name in expected:
                    assert (src / name).read_bytes() == (figures.OUT / name).read_bytes(), f'Stale figure: {name}'
            finally:
                figures.OUT = src
    print('Report data, page content and links passed' + ('; deterministic SVG rebuild passed' if args.figures else ''))


if __name__ == '__main__':
    main()
