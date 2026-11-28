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
REPO = 'https://github.com/marchexe/ilc-dynamic-training/blob/main/'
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


def render():
    import json
    db = T.registry()
    figdata = json.loads(R.FIGDATA.read_text())
    extra_tables = {18: R.table_18(figdata), 28: R.table_28(figdata).split('<p class="tnote">')[0]}
    parts = []
    for k, (title, data, validation, items) in enumerate(T.PHASES, 1):
        heading, _ = SECTION[k]
        parts.append(f'<h2 id="phase-{k}" data-anchor="phase-{k}">{heading}</h2>\n<p class="sub">{data} · {validation} · '
                     f'<a href="overview.html#phase-{k}">chapter {k} in the report</a></p>')
        for number, records, runs in items:
            date, what_html, result_html, interp_html = REPORT[str(number)]
            name, _, value, sample, versus = CARD[str(number)]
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
            smp = f' <span class="smp">{sample}</span>' if sample else ''
            parts.append(f'<details class="trial" id="t{number}"><summary><span class="no" data-anchor="t{number}">{number}</span>'
                         f'<span class="when">{date}</span><span class="what"><b>{name}</b></span>'
                         f'<span class="res"><b>{value}</b>{smp} {versus}</span></summary>'
                         f'<div class="body"><p><b>Configuration.</b> {what_html}</p><p><b>Result.</b> {result_html}</p>'
                         f'<p class="interp"><b>Interpretation.</b> {interp_html}</p>{extra_tables.get(number, "")}'
                         f'{"".join(detail)}{test_table(db, number, runs)}<p>{extra} · '
                         f'<a href="overview.html#t{number}">trial {number} in the report</a></p></div></details>')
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
.trial .body code { overflow-wrap: anywhere; font-size: .88em; }
.trial .body h3 { font-size: 1.05em; }
nav.lognav { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; font: 14px/1.4 var(--sans);
  padding: 10px 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 8px 0 4px; }
nav.lognav a { color: var(--link); text-decoration: none; }
nav.lognav a:hover { text-decoration: underline; }
nav.lognav input { margin-left: auto; font: 14px var(--sans); padding: 4px 8px; border: 1px solid var(--rule);
  border-radius: 4px; min-width: 15em; color: var(--ink); background: #fff; }
@media (max-width: 760px) { nav.lognav input { margin-left: 0; width: 100%; } }
table.cmp { font: 13.8px/1.4 var(--sans); border-collapse: collapse; margin: 10px 0 2px; min-width: 760px; }
table.cmp caption { text-align: left; font-weight: 700; color: var(--ink); padding-bottom: 6px; }
table.cmp .iv { display: block; font-size: 12.5px; color: var(--muted); }
table.cmp tr.mean td { border-top: 1.5px solid var(--ink); }
p.tnote { font: 13px/1.45 var(--sans); color: var(--muted); }
</style>
</head>
<body>
<div class="page">
<div class="site wide"><a href="index.html">ILC dynamic training</a> &nbsp;/&nbsp; <a href="overview.html">Research report</a> &nbsp;/&nbsp; Experiment log</div>
<header class="title wide" style="padding-block:48px 8px">
  <h1 style="font-size:38px">Experiment log</h1>
  <p class="dek">Every trial from September to November 2026, with its runs, dates, GPU time, selected model and
  configuration files. The summary and interpretation are in the <a href="overview.html">report</a>.</p>
</header>
<main class="log wide">
<p style="font:15px/1.55 var(--sans);color:var(--muted);max-width:780px">Click a trial to show its runs. Dates are JST. The heading gives the trial dates. Each run lists its training times, each Test endpoint its evaluation dates.
Mistags are percentages. Member tables report the minimum over epochs and the final Validation measurement.
Only recorded Test endpoints are listed. Identical checkpoints can recur under another protocol or trial.
Training GPU-hours sum recorded worker elapsed times, including probes and any pauses. Available inference times and branch log bounds are listed separately. Queue time and work outside recorded intervals are unmeasured. July–August setup is in the <a href="overview.html#phase-0">report</a>.</p>
<nav class="lognav" aria-label="Phases and search">
  <a href="#phase-1">1 Constant LRs</a><a href="#phase-2">2 Higher constant LRs</a><a href="#phase-3">3 Training (800k)</a>
  <a href="#phase-4">4 Training (8M)</a><a href="#phase-5">5 Ensembles</a>
  <input type="search" id="logsearch" placeholder="Filter trials…" aria-label="Filter trials">
</nav>
<!--TRIALS-->
<p id="nomatch" hidden>No trial matches.</p>
</main>
<script>
(function () {  // filter trials by text; open the matching ones so the matching runs are visible
  var box = document.getElementById('logsearch'), none = document.getElementById('nomatch');
  if (!box) return;
  var trials = Array.prototype.slice.call(document.querySelectorAll('details.trial'));
  var heads = Array.prototype.slice.call(document.querySelectorAll('main.log h2, main.log p.sub'));
  box.addEventListener('input', function () {
    var q = box.value.trim().toLowerCase(), shown = 0;
    trials.forEach(function (t) {
      var hit = !q || t.textContent.toLowerCase().indexOf(q) >= 0;
      t.hidden = !hit; if (hit) shown++;
      t.open = !!q && hit;
    });
    heads.forEach(function (h) { h.hidden = !!q; });
    none.hidden = shown > 0;
  });
})();
</script>
<footer class="end wide">Generated by scripts/reports/build_log.py from the <a href="report.html#report-runs">checkpoint registry</a> and trial records. Detailed results:
<a href="results.html">results</a>; frozen test specifications:
<a href="https://github.com/marchexe/ilc-dynamic-training/tree/main/configs/prepared">configs/prepared</a>.</footer>
</div>
</body>
</html>
'''

if __name__ == '__main__':
    main()
