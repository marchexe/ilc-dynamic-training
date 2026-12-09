#!/usr/bin/env python3
"""Build the experiment log docs/_extra/log.html: every trial with its runs, dates and configuration files.

    .venv/bin/python scripts/reports/build_log.py

The trials, results and links are those of export_report_trials.py; run dates (JST), GPU time and the selected
model come from the run manifests in runs/pbt. Static HTML; it uses the style of the research overview.
"""
import html
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_report_trials as T  # noqa: E402
import build_report as R  # noqa: E402  (trial descriptions shared with the report)
from report_cards import CARD  # noqa: E402,F401

# trial number -> (configuration, result, interpretation), exactly as in the research report
REPORT = {n: (d, c, r, i) for _, _, rows in R.PHASES for n, d, c, r, i in rows if n != '–'}

ROOT = T.ROOT
REPO = 'https://github.com/marchexe/ilc-dynamic-training/blob/664f7f6a1bef34092214afb6480956b35d9454e2/'
REF_PAGE = {'sub-epoch-restart-test': 'results', 'large-dataset-results': 'results', 'sub-epoch-adaptation': 'ongoing',
            'pbt-vs-standard-part': 'results', 'pbt-vs-standard-part-8m': 'results', 'probe-scored-pbt': 'results',
            'prediction-ensemble': 'results', 'ensemble-800k': 'results', 'ensemble-diversity': 'results',
            'dropout-branch': 'ongoing', 'distillation': 'results'}
SECTION = {  # step of export_report_trials -> (heading, section of the overview)
    1: ('PBT against constant learning rates', 'baseline'),
    2: ('Higher constant learning rates', 'baseline'),
    3: ('PBT against standard ParT, Training (800k)', 'small'),
    4: ('PBT against standard ParT, Training (8M)', 'large'),
    5: ('Ensembles and other ways to gain, Training (8M)', 'ensemble'),
}


def link(markup):
    role, label, target = re.fullmatch(r':(\w+):`([^<]+) <([^>]+)>`', markup).groups()
    label = html.escape(label.strip())
    if role == 'repo':
        return f'<a href="{REPO}{target}">{label}</a>'
    if role == 'doc':
        return f'<a href="{target}.html">{label}</a>'
    return f'<a href="{REF_PAGE[target]}.html#{target}">{label}</a>'


def table(headings, rows):
    if not rows:
        return ''
    head = ''.join(f'<th scope="col">{v}</th>' for v in headings)
    body = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in row) + '</tr>' for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def when(stamp):
    if 'T' not in stamp:
        return stamp
    return T.ts(stamp).strftime('%b %d %H:%M')


def run_tables(name, r, config):
    sel = r['selected']
    where = f'<a href="{REPO}{config}">{name}</a>' if config else f'<code>{name}</code>'
    origin = f'{r["first_epoch"]}–{r["last_epoch"]}' if r["epochs"] > 1 else str(r['first_epoch'])
    title = (f'<p><b>{where}</b> · seed {r["seed"]} · {r["models"]} {"member" if r["models"] == 1 else "members"} · {r["epoch_unit"]} {origin}'
             f'<br>{when(r["start"])} → {when(r["end"])} JST · {r["gpu_hours"]:.2f} GPU-h')
    if r['probe_workers']:
        title += f' including {r["probe_gpu_hours"]:.2f} for {r["probe_workers"]} probe jobs'
    if r['inherited_gpu_hours']:
        title += f' additional ({r["manifest_gpu_hours"]:.2f} including the inherited first 50 epochs)'
    rows = []
    for member, m in r['members'].items():
        rows.append([html.escape(member), T.sci(m['start_lr']), f'{m["validation"]:.5f}',
                     str(m['epoch']), T.sci(m['lr']), f'{r["final_validation"][member]:.5f}'])
    return (title + f'</p>' + table(['Member', 'Start LR', 'Best Validation (%)', r['epoch_unit'].capitalize(),
                                    'LR at best', 'Final Validation (%)'], rows)
            + f'<p>Lowest Validation over this run: {sel["member"]}, {r["epoch_unit"]} {sel["epoch"]}. '
              f'Checkpoint <code>{sel["checkpoint"]}</code>, SHA-256 <code>{sel["sha256"]}</code>.</p>')


def test_table(db, number, runs):
    ids = {key for key, t in db['test'].items() if t['run'] in runs}
    for name in runs:
        ids.update(db['runs'][name]['selected']['test_ids'])  # includes identical reused checkpoints in #19
    if number == 8:
        ids.update(k for k, t in db['test'].items() if 'stage2a_holdout_v1' in t['campaigns'])
    if number in (27, 28):
        for key, t in db['test'].items():
            if t['components'] and (key == 'ens_s1_pair') == (number == 27):
                ids.update([key, *t['components']])
    rows = []
    for key in sorted(ids, key=lambda k: (db['test'][k]['first_date'], k)):
        t = db['test'][key]
        is_pair = bool(t['components'])
        model = 'Mean of ' + ' and '.join(t['components']) if is_pair else (t['member'] or key)
        epoch = t['epoch'] if t['epoch'] is not None else '—'
        if t['run']:
            model += f'<br><code>{t["run"]}</code>'
        src = ', '.join(t['roles'])
        evidence = []
        for obs in sorted(t['observations'], key=lambda o: o['finished']):
            cost = f' · {obs["gpu_hours"]:.2f} GPU-h' if 'gpu_hours' in obs else ''
            evidence.append(f'{when(obs["finished"])} · {obs["campaign"]}{cost}')
        identity = (f'<code>{key}</code><br>' + (f'<code>{t["sha256"]}</code>' if t['sha256'] else ''))
        rows.append([f'{model}<br>{src}', str(epoch), t['sample'], f'{t["value"]:.6f}', identity, '<br>'.join(evidence)])
    if not rows:
        return '<p>No Test endpoint is recorded for this trial.</p>'
    return ('<h3>Recorded Test endpoints</h3>' +
            table(['Model or pair', 'Training epoch', 'Sample', 'Mistag (%)', 'Checkpoint ID and SHA-256',
                   'Evaluation dates (JST) and campaigns'], rows))


# Include interpretation where the result and comparator alone leave a decision unclear.
COMPACT_NOTES = {
    1: 'Motivated extending the grid.',
    3: 'The selected member exceeded the grid’s highest rate.',
    4: 'Only two constant-rate models continued, versus all five PBT members.',
    6: 'The samples disagreed on the ordering.',
    7: 'Later CPU check confirmed the restart defect. Original fixture unavailable.',
    10: 'PBT could reach higher rates than the grid.',
    14: 'The Validation and Test rankings of the grid winners differed.',
    16: 'The reversal cannot be attributed to the seed alone.',
    17: 'Kept the fallback to avoid stuck members.',
    18: 'The comparison with the constant grid was nearly tied on one seed.',
    19: 'No better checkpoint on the two tested seeds.',
    20: 'Rates and BatchNorm treatment changed too.',
    25: 'Probes added training work.',
    26: 'The individual effects remain unresolved.',
    27: 'Pair selected on this seed.',
    28: 'Replicated on two new seeds. Two forward passes per jet.',
    29: 'Best pair chosen after scoring.',
    31: 'One run.',
    32: 'No Validation gain for this distillation setup.',
}


def render():
    import json
    db = T.registry()
    figdata = json.loads(R.FIGDATA.read_text())
    extra_tables = {18: R.table_18(figdata), 28: R.table_28(figdata).split('<p class="tnote">')[0]}
    parts = []
    for k, (title, data, validation, items) in enumerate(T.PHASES, 1):
        heading, _ = SECTION[k]
        compact = []
        detailed = []
        parts.append(f'<section data-stage="{k}"><h2 id="phase-{k}" data-anchor="phase-{k}">{heading}</h2>\n<p class="sub">{data} · {validation} · '
                     f'<a href="overview.html#phase-{k}">chapter {k} in the report</a></p>')
        for number, records, runs in items:
            date, what_html, result_html, interp_html = REPORT[str(number)]
            name, change, value, sample, versus = CARD[str(number)]
            detail = []
            for run in runs:
                config = T.CONFIG.get(run, f'configs/experiments/{run}.yaml')
                detail.append(run_tables(run, db['runs'][run], config))
            for run, r in db['technical_runs'].items():
                prefix = {6: 'cadenced_', 9: 'stage2b_', 10: 'stage3_', 25: 'sel1m_fast_pbt_probe_smoke'}.get(number)
                if prefix and run.startswith(prefix):
                    detail.append(run_tables(run, r, None))
            if number in (31, 32):
                branch = 'dropout0_std3e-3_from52' if number == 31 else 'distill_std3e-3_from52'
                br = db['branches'][branch]
                detail.append(f'<p><b>{branch}</b> · {when(br["start"])} → {when(br["last_logged"])} JST '
                              f'(last log entry). At least {br["gpu_hours_lower_bound"]:.2f} GPU-h, '
                              f'{br["epochs"]} completed epochs. Parent at training epoch {br["parent_epoch"]}, '
                              f'SHA-256 <code>{br["parent_sha256"]}</code>. Best Validation {br["validation"]:.6f}% '
                              f'at epoch {br["epoch"]}, SHA-256 <code>{br["selected_sha256"]}</code>.</p>')
            if number == 21:
                screen = db['averaging_8m']
                recipe, best = min(screen['values'].items(), key=lambda v: v[1])
                parent = db['runs']['sel1m_train8m_standard_part_3e-3']
                single = parent['selected']
                last = parent['final_validation'][single['member']]
                detail.append(f'<h3>Later weight averaging on Training (8M)</h3><p>On Nov 23 a separate screen '
                              f'tested {len(screen["values"])} recipes and controls on Validation (1M). The best, '
                              f'<code>{recipe}</code>, averaged #24 epochs 46–50 and scored {best:.6f}%. '
                              f'Epoch 50 alone scored {last:.6f}%, and the selected individual epoch '
                              f'{single["epoch"]} scored {single["validation"]:.6f}%. All 44 scores are in the '
                              '<a href="report.html#report-runs">downloadable registry</a>.</p>')
            for op in db['ancillary_timing']:
                if op['trial'] == number or (number == 21 and op['trial'] is None):
                    label = op['purpose'] if op['trial'] else 'Later 8M screen, ' + op['purpose']
                    detail.append(f'<p>{label} · {op["workers"]} archived worker logs · at least '
                                  f'{op["gpu_hours_lower_bound"]:.2f} GPU-h. <code>{op["source"]}</code></p>')
            extra = ' · '.join(link(m) for m in records)
            endpoints = test_table(db, number, runs)
            technical = ''.join(detail) + endpoints
            if detail or '<table' in endpoints:
                technical = (f'<details class="records"><summary>Run records and checkpoint evidence</summary>'
                             f'<div class="record-list">{technical}</div></details>')
            sample = {'Test': 'Test (2.8M)', 'Validation': 'Validation (1M)'}.get(sample, sample)
            smp = f' <span class="smp">{sample}</span>' if sample else ''
            comparison = versus.split('. Per seed')[0].split('. Models and checkpoints')[0]
            headline = value + '%' if re.fullmatch(r'[0-9]+\.[0-9]+', value) else value
            if number in (18, 28):
                comparison = comparison.split(' (')[0]
            note = COMPACT_NOTES.get(number, '')
            compact.append(f'<tr data-row="{number}"><td><a href="#t{number}">#{number}</a></td><td>{date}</td>'
                           f'<td><b>{name}</b></td><td>{change}</td><td><b>{headline}</b> {sample}'
                           f'<small>{comparison}</small></td><td>{note}<span class="hit" hidden>'
                           'Match in technical evidence</span></td></tr>')
            detailed.append(f'<details class="trial" id="t{number}"><summary><span class="no" data-anchor="t{number}">{number}</span>'
                         f'<span class="when">{date}</span><span class="what"><b>{name}</b></span>'
                         f'<span class="res"><b>{value}</b>{smp} <span class="versus">{versus}</span><span class="hit" hidden>Match in technical evidence</span></span></summary>'
                         f'<div class="body"><div class="trial-reading"><p><b>Configuration.</b> <span>{what_html}</span></p><p><b>Result.</b> <span>{result_html}</span></p>'
                         f'<p class="interp"><b>Interpretation.</b> <span>{interp_html}</span></p></div>{extra_tables.get(number, "")}'
                         f'{technical}<p class="sources">{extra} · '
                         f'<a href="overview.html#t{number}">trial {number} in the report</a></p></div></details>')
        parts.append('<div class="compact-wrap scroll"><table class="archive"><thead><tr>'
                     '<th>Trial</th><th>Date (JST)</th><th>Experiment</th><th>Configuration</th><th>Result / comparator</th>'
                     '<th>Interpretation</th></tr></thead><tbody>'
                     + ''.join(compact) + '</tbody></table></div>' + ''.join(detailed) + '</section>')
    page = TEMPLATE.replace('<!--TRIALS-->', '\n'.join(parts))
    import hashlib
    for name in ('style.css', 'anchors.js'):  # content hash in the URL: no stale cached copies
        h = hashlib.sha256((ROOT / 'docs/_extra/pub' / name).read_bytes()).hexdigest()[:12]
        page = page.replace(f'pub/{name}"', f'pub/{name}?v={h}"')
    return page


def main():
    page = render()
    out = ROOT / 'docs/_extra/log.html'
    out.write_text(page)
    print(f'{out.relative_to(ROOT)}: {len(page) // 1024} kB')


TEMPLATE = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Experiment Log</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Lato:wght@400;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap">
<link rel="stylesheet" href="pub/style.css">
<script defer src="pub/anchors.js"></script>
<style>
:root { --sans: "Lato", "Helvetica Neue", Arial, sans-serif; }
.masthead { margin-bottom: 18px; }
.masthead .dek { max-width: 61ch; }
.log-guide { color: var(--muted); font-size: 14px; }
.log-guide > p { display: inline; }
.log-guide details { display: inline-block; margin-left: 12px; vertical-align: top; }
.log-guide details[open] { display: block; margin: 10px 0 0; max-width: 75ch; }
.log-guide summary { font-size: 14px; }
.log-guide details p { margin-top: 8px; }
.lognav { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 20px; margin: 30px 0 0;
  padding: 13px 0; border-block: 1px solid var(--rule); font: 15px/1.4 var(--sans); }
.lognav a { text-decoration: none; }
.lognav a:hover { text-decoration: underline; }
.lognav input { margin-left: auto; width: 15em; max-width: 100%; font: inherit; color: var(--ink);
  background: #fff; border: 1px solid #a2b3af; border-radius: 4px; padding: 8px 11px; }
.log h2 { margin: clamp(42px, 5vw, 72px) 0 6px; }
.sub { margin-bottom: 22px; color: var(--muted); font: 14px/1.5 var(--sans); }
.trial { border-top: 1px solid var(--rule); }
.trial > summary { display: grid; grid-template-columns: 35px minmax(0,1.08fr) minmax(0,1.25fr) 12px;
  grid-template-areas: "id name result arrow" "id date result arrow"; align-items: baseline;
  gap: 1px clamp(12px, 2vw, 28px); padding: 15px 4px; list-style: none; color: var(--ink); }
.trial > summary::-webkit-details-marker { display: none; }
.trial > summary::after { content: ""; grid-area: arrow; align-self: center; justify-self: center;
  width: 7px; height: 7px; border: solid var(--muted); border-width: 0 1.5px 1.5px 0; transform: rotate(45deg); }
.trial[open] > summary::after { transform: rotate(225deg); }
.trial > summary:hover { text-decoration: none; background: var(--tint); }
.trial > summary .no { grid-area: id; color: var(--muted); font: 14px/1.5 var(--sans); white-space: nowrap; }
.trial > summary .what { grid-area: name; font: 600 17px/1.35 var(--sans); overflow-wrap: anywhere; }
.trial > summary .when { grid-area: date; color: var(--muted); font: 14px/1.5 var(--sans); }
.trial > summary .res { grid-area: result; font: 15px/1.45 var(--sans); }
.res > b { font: 600 20px/1.2 var(--serif); font-variant-numeric: lining-nums tabular-nums; }
.res .smp { margin-left: 4px; font: 14px/1.4 var(--sans); color: var(--muted); }
.res .versus { display: block; color: var(--muted); margin-top: 3px; }
.res .versus:empty { display: none; }
.trial[open] > summary { background: var(--tint); }
.trial .body { padding: 20px clamp(12px, 4.5vw, 66px) 28px; }
.trial-reading { max-width: 780px; }
.trial-reading p { display: grid; grid-template-columns: 108px minmax(0,1fr); gap: 12px;
  margin-bottom: 12px; font: 17px/1.55 var(--serif); }
.trial-reading p > b:first-child { color: var(--muted); font: 600 14px/1.6 var(--sans); }
.trial-reading .interp { color: var(--ink); }
.body h3 { margin: 22px 0 8px; font: 600 18px/1.3 var(--sans); }
.records { margin-top: 18px; }
.record-list { margin-top: 16px; }
.body code { overflow-wrap: anywhere; font-size: .88em; }
.record-list p { margin: 12px 0; font: 14.5px/1.55 var(--sans); overflow-wrap: anywhere; }
.body table { font-size: 14px; }
.body .table-wrap { margin: 18px 0 12px; }
.body .cmp { min-width: 720px; }
.body .tnote, .sources { color: var(--muted); font: 14px/1.55 var(--sans); }
.sources { margin-top: 16px; }
#nomatch { margin-top: 25px; }
@media screen and (max-width: 760px) {
  .lognav { gap: 8px 16px; }
  .lognav input { flex: 1 0 100%; }
  .trial > summary { grid-template-columns: 30px minmax(0,1fr) 12px; grid-template-areas:
    "id name arrow" "id date arrow" ". result ."; gap: 2px 9px; }
  .trial > summary .res { margin-top: 6px; }
  .trial .body { padding-inline: 3px; }
  .trial-reading p { display: block; }
  .trial-reading p > b:first-child { display: block; margin-bottom: 3px; }
  .record-list table { min-width: 610px; }
}
@media print {
  #nomatch { display: none; }
  .log-guide details { display: block; margin: 4pt 0; }
  .log h2 { margin: 16pt 0 4pt; }
  .sub { margin-bottom: 6pt; }
  .trial > summary { grid-template-columns: 20pt 1fr 1.5fr; grid-template-areas: "id name result" "id date result";
    padding: 5pt 0; gap: 1pt 6pt; }
  .trial > summary::after { display: none; }
  .trial > summary .what, .res > b { font-size: 11pt; }
  .trial > summary .res, .trial > summary .when, .sub, .trial-reading p, .record-list p, .sources { font-size: 9pt; }
  .trial .body { padding: 5pt 0 10pt; }
  .trial-reading p { display: block; margin: 4pt 0; }
  .trial-reading p > b:first-child, .res .smp { font-size: 8.5pt; }
  .records, .record-list, .body .table-wrap { margin: 6pt 0; }
  .record-list table { table-layout: fixed; }
}
.lognav {gap:8px 14px}
.lognav button,.lognav select {font:inherit;color:var(--link);background:white;border:1px solid var(--rule);padding:8px;cursor:pointer}
.modes {display:inline-flex}
.modes button[aria-pressed=true] {background:var(--link);color:white}
.lognav input {width:12em;margin-left:0}
.archive {min-width:640px;table-layout:fixed}
.archive th:first-child {width:5%}
.archive th:nth-child(2) {width:10%}
.archive th:nth-child(3) {width:16%}
.archive th:nth-child(4),.archive th:nth-child(5) {width:25%}
.archive td {padding-block:10px}
.archive small,.hit {display:block;color:var(--muted);font:14px/1.4 var(--sans);margin-top:3px}
.hit {color:var(--link);font-style:italic}
@media screen {
.log[data-view=compact] .trial,.log[data-view=detail] .compact-wrap {display:none}
}
@media screen and (max-width:650px) {
  .archive {min-width:0}
  .archive thead {position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  .archive tr {display:grid;grid-template-columns:55px minmax(0,1fr);gap:4px 12px;padding:14px 0;border-bottom:1px solid var(--rule)}
  .archive td {display:block;padding:0;border:0}
  .archive td:first-child {grid-row:span 5}
  .archive td:nth-child(n+2) {grid-column:2}
  .archive td:nth-child(3) small {display:inline;margin-left:6px}
  .archive td:nth-child(4) {font-size:14px}
  .log h2 {margin-top:30px}
  .lognav {margin-top:14px}
}
@media print {.compact-wrap,.hit {display:none!important}}
</style>
</head>
<body>
<div class="page">
<nav class="site" aria-label="Publication"><a class="site-name" href="index.html">ILC dynamic training</a>
  <div><a href="overview.html">Research report</a><span aria-current="page">Experiment log</span></div></nav>
<header class="masthead">
  <h1>Experiment log</h1>
  <p class="dek">33 trials, September–November 2026. Absolute mistags are percentages. “Better” and “worse” give relative changes against the named comparator.</p>
</header>
<main class="log">
<div class="log-guide"><p>Select a trial number to inspect its evidence.</p><details><summary>Dates, metrics and GPU time</summary><p>Dates are JST. The heading gives the trial dates. Each run lists its training times, each Test endpoint its evaluation dates.
Mistags are percentages. Member tables report the minimum over epochs and the final Validation measurement.
Only recorded Test endpoints are listed. Identical checkpoints can recur under another protocol or trial.
Training GPU-hours sum recorded worker elapsed times, including probes and any pauses. Available inference times and branch log bounds are listed separately. Queue time and work outside recorded intervals are unmeasured. July–August setup is in the <a href="overview.html#phase-0">report</a>.</p></details></div>
<nav class="lognav" aria-label="Archive controls">
  <div class="modes"><button type="button" data-mode="compact" aria-pressed="true">Compact table</button>
  <button type="button" data-mode="detail" aria-pressed="false">Detailed view</button></div>
  <select id="stage" aria-label="Research stage"><option value="">All research stages</option>
  <option value="1">1 · Initial PBT experiments</option><option value="2">2 · Baseline retuning</option>
  <option value="3">3 · Controlled comparison</option><option value="4">4 · Scaling</option>
  <option value="5">5 · Ensembles</option></select>
  <input type="search" id="logsearch" placeholder="Search all records" aria-label="Search all trial content">
  <button id="reset" type="button">Reset</button><output id="count" aria-live="polite">33 trials</output>
  <a href="_downloads/90010daa6bd9d51e5cad958018e50455/trials.csv" download>Download CSV</a>
</nav>
<!--TRIALS-->
<p id="nomatch" hidden>No trial matches.</p>
</main>
<script>
const log = document.querySelector('main.log');
const box = document.querySelector('#logsearch');
const stage = document.querySelector('#stage');
const entries = Array.from(log.querySelectorAll('.trial'), trial => {
  const row = log.querySelector('[data-row="' + trial.id.slice(1) + '"]');
  return {trial, row, section: trial.closest('section'),
          text: (trial.textContent + ' ' + row.textContent).toLowerCase(),
          evidence: (trial.querySelector('.records')?.textContent || '').toLowerCase()};
});
function view(mode) {
  log.dataset.view = mode;
  log.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === mode));
}
function filter() {
  const query = box.value.trim().toLowerCase();
  let count = 0;
  for (const e of entries) {
    const show = (!stage.value || stage.value === e.section.dataset.stage) && e.text.includes(query);
    e.trial.hidden = e.row.hidden = !show;
    for (const el of [e.trial, e.row]) el.querySelector('.hit').hidden = !(query && e.evidence.includes(query));
    if (show) count++;
  }
  for (const section of log.querySelectorAll('[data-stage]')) section.hidden = !section.querySelector('tr[data-row]:not([hidden])');
  document.querySelector('#count').value = count + (count === 1 ? ' trial' : ' trials');
  document.querySelector('#nomatch').hidden = count > 0;
}
function reset() { box.value = stage.value = ''; filter(); }
function target() {
  const entry = entries.find(e => '#' + e.trial.id === location.hash);
  if (entry) {
    if (entry.trial.hidden) reset();
    view('detail');
    entry.trial.open = true;
    entry.trial.scrollIntoView();
  }
}
log.querySelectorAll('[data-mode]').forEach(b => b.onclick = () => view(b.dataset.mode));
log.addEventListener('click', e => {
  const link = e.target.closest('.archive a');
  if (link && link.hash === location.hash) target();
});
box.oninput = stage.onchange = filter;
document.querySelector('#reset').onclick = reset;
window.addEventListener('hashchange', target);
view('compact');
target();
</script>
<footer class="end wide">Generated by scripts/reports/build_log.py from the <a href="report.html#report-runs">checkpoint registry</a> and trial records. Detailed results:
<a href="results.html">results</a>; frozen test specifications:
<a href="https://github.com/marchexe/ilc-dynamic-training/tree/664f7f6a1bef34092214afb6480956b35d9454e2/configs/prepared">configs/prepared</a>.</footer>
</div>
</body>
</html>
'''

if __name__ == '__main__':
    main()
