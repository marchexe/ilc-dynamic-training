#!/usr/bin/env python3
"""Exercise the actual report and log in Chromium using Python Playwright.

    python check_report_browser.py --html /path/to/sphinx/html --shots audit/screenshots

Serves the built pages on loopback. External web fonts are disabled for reproducible
offline screenshots unless --web-fonts is supplied. Clipboard checks use a native browser click, write and read with
clipboard permission in the headless session. Desktop clipboard integration is outside
this test. No page scripts or clipboard handlers are replaced.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WIDTHS = (1440, 1280, 1000, 390)
TRIALS = [f't{i}' for i in range(1, 34)]
PHASES = [f'phase-{i}' for i in range(1, 6)]
REPORT = ['summary', 'timeline', 'phase-0', 'setup', 'setup-definitions', 'conclusions',
          'fig-1', 'fig-pbt', 'fig-baseline', 'fig-seed-effect', 'fig-2', 'fig-trajectory',
          'fig-changes', 'fig-3', 'fig-ensemble', 'fig-4']


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_page(page, base, name, width, shots, web_fonts):
    url = f'{base}/{name}.html'
    page.goto(url)
    if web_fonts:
        loaded = page.evaluate("""async () => {
            await document.fonts.ready;
            return Array.from(document.fonts).filter(f => f.status === 'loaded').map(f => f.family);
        }""")
        sans = 'Source Sans 3' if name == 'overview' else 'Lato'
        assert {family.strip('"').strip("'") for family in loaded} >= {sans, 'Source Serif 4'}, loaded
    expect(page.locator('details[open]')).to_have_count(0)
    assert page.evaluate('window.innerWidth') == width
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (name, width, 'overflow')
    assert page.evaluate('Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)')
    assert page.locator('[data-anchor]').evaluate_all("""els => els.every(el => {
        const id = el.dataset.anchor;
        const button = el.querySelector('a.anchor');
        return document.getElementById(id) && button && button.getAttribute('href') === '#' + id;
    })"""), (name, width, 'copy-link target')
    if name == 'log':
        # Overall scroll width misses text painted over the neighbouring grid cell.
        assert page.locator('summary .what').evaluate_all("""els => els.every(el => {
            const range = document.createRange(); range.selectNodeContents(el);
            return range.getBoundingClientRect().right <= el.getBoundingClientRect().right + 1;
        })"""), (name, width, 'overlapping trial summary')
    if shots:
        page.screenshot(path=shots / f'{name}_{width}.png', full_page=True)
        if name == 'overview' and width == 1440:
            for target in ['summary', 'timeline', *PHASES, 'conclusions', 'setup-definitions']:
                page.locator(f'#{target}').screenshot(path=shots / f'section_{target}.png')
    for target in TRIALS + PHASES + (REPORT if name == 'overview' else []):
        # Changing the query forces a fresh document with the fragment already present.
        page.goto(f'{url}?direct={target}#{target}')
        item = page.locator(f'[id="{target}"]')
        expect(item).to_have_count(1)
        expect(item).to_be_in_viewport()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (url, target, width)
        assert item.evaluate("""el => {for (let n=el;n;n=n.parentElement)
            if(n.tagName==='DETAILS' && !n.open)return false; return true;}"""), (url, target)
        if name == 'overview' and target in TRIALS:
            item.locator(f'a[href="log.html#{target}"]').first.click()
            expect(page).to_have_url(f'{base}/log.html#{target}')
            expect(page.locator(f'#{target}')).to_have_attribute('open', '')
            page.locator(f'#{target} a[href="overview.html#{target}"]').click()
            expect(page).to_have_url(f'{url}#{target}')
            expect(page.locator(f'#{target}')).to_be_in_viewport()
    page.goto(url)
    # A sentinel catches a no-op write or a result left behind by the previous width.
    page.evaluate("navigator.clipboard.writeText('audit sentinel')")
    button = page.locator('a.anchor:visible').first
    expected = button.get_attribute('href')
    button.click()
    expect(button).to_have_text('✓')
    assert page.url == url + expected
    assert page.evaluate('navigator.clipboard.readText()') == page.url


def check_timeline(page, base, width):
    page.goto(f'{base}/overview.html')
    targets = ['summary', 'phase-0', *PHASES, 'conclusions', 'setup-definitions']
    rail = page.locator('#timeline')
    select = rail.locator('select')
    active = rail.locator('a[aria-current="location"]')
    expect(active).to_have_attribute('href', '#summary')
    if select.is_visible():
        select.select_option('#phase-4')
    else:
        rail.locator('a[href="#phase-4"]').click()
    expect(page).to_have_url(f'{base}/overview.html#phase-4')
    for target in targets + targets[-2::-1]:
        section = page.locator('#' + target)
        if target in ('conclusions', 'setup-definitions'):
            if select.is_visible():
                select.select_option('#' + target)
            else:
                rail.locator(f'a[href="#{target}"]').click()
        else:
            section.evaluate('el => el.scrollIntoView()')
        expect(active).to_have_attribute('href', '#' + target)
        expect(select).to_have_value('#' + target)
        expect(rail.locator('li.past')).to_have_count(targets.index(target))
        assert rail.evaluate('el => el.getBoundingClientRect().top >= -1')
        if target in PHASES:
            table = section.locator('table:visible')
            expect(table).to_have_count(1)
            assert table.evaluate('el => el.scrollWidth <= el.parentElement.clientWidth + 1'), (width, target)
    page.locator('#phase-3 > details').evaluate('d => d.open = true')
    page.locator('#phase-3 > details').evaluate('d => d.scrollIntoView()')
    expect(active).to_have_attribute('href', '#phase-3')
    page.goto(f'{base}/overview.html#fig-3')
    expect(active).to_have_attribute('href', '#phase-4')


def check_navigation(page, base, shots, width):
    page.goto(f'{base}/log.html')
    box = page.get_by_role('searchbox')
    visible = page.locator('details.trial:visible')
    rows = page.locator('tr[data-row]:visible')
    expect(rows).to_have_count(33)
    expect(visible).to_have_count(0)
    page.locator('#stage').select_option('3')
    expect(rows).to_have_count(4)
    expect(page.locator('#count')).to_have_text('4 trials')
    page.get_by_role('button', name='Reset').click()
    box.fill('distillation')
    assert 0 < rows.count() < 33
    expect(page.locator('[data-row="32"]')).to_be_visible()
    page.get_by_role('button', name='Detailed view').click()
    expect(page.locator('#t32')).to_be_visible()
    assert visible.evaluate_all('xs=>xs.every(x=>!x.open)')
    checkpoint = page.locator('#t18 .record-list code').filter(has_text='checkpoints/').first.text_content()
    box.fill(checkpoint)
    expect(page.locator('#t18 .hit')).to_be_visible()
    expect(page.locator('#t18 .record-list')).to_be_hidden()
    # Printing during a search includes the full archive and restores the reader's filter.
    matches = visible.count()
    page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
    expect(visible).to_have_count(33)
    assert page.locator('main details').evaluate_all('xs=>xs.every(x=>x.open)')
    page.evaluate("window.dispatchEvent(new Event('afterprint'))")
    expect(visible).to_have_count(matches)
    box.fill('zzqqxx')
    expect(visible).to_have_count(0)
    expect(page.locator('#nomatch')).to_be_visible()
    box.fill('')
    expect(visible).to_have_count(33)
    expect(page.locator('#nomatch')).to_be_hidden()
    page.goto(f'{base}/overview.html#fig-pbt')
    parameters = page.locator('#fig-pbt .parameters')
    parameters.locator('summary').click()
    expect(parameters.locator('table')).to_be_visible()
    if width == 390:
        page.goto(f'{base}/overview.html#fig-4')
        plot = page.locator('#fig-4 > div')
        assert plot.evaluate("el => el.scrollWidth <= el.clientWidth && el.querySelector('img').currentSrc.includes('_mobile.svg')")
        assert page.locator('#fig-4 figcaption').evaluate(
            'el => el.getBoundingClientRect().left >= 0 && el.getBoundingClientRect().right <= innerWidth')
        plot.evaluate('el => el.scrollLeft = 0')
    if shots and width in (1440, 390):
        for name, target in [('log', 't18'), ('overview', 'fig-4')]:
            page.goto(f'{base}/{name}.html#{target}')
            page.screenshot(path=shots / f'open_{name}_{target}_{width}.png')
    if width == 390:
        page.set_viewport_size({'width': 320, 'height': 844})
        for name in ('overview', 'log'):
            page.goto(f'{base}/{name}.html')
            page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (name, '320px expanded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html', type=Path, default=ROOT / 'docs/_extra')
    parser.add_argument('--shots', type=Path)
    parser.add_argument('--web-fonts', action='store_true', help='Use the original Google web fonts and verify both families loaded')
    args = parser.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=args.html)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                for width in WIDTHS:
                    with browser.new_context(viewport={'width': width, 'height': 900}, reduced_motion='reduce') as ctx:
                        ctx.grant_permissions(['clipboard-read', 'clipboard-write'], origin=base)
                        # Deterministic fallback typography, without a request to Google.
                        if not args.web_fonts:
                            ctx.route('https://fonts.googleapis.com/**', lambda route: route.fulfill(
                                status=200, content_type='text/css', body=''))
                        page = ctx.new_page()
                        errors = []
                        page.on('pageerror', lambda err: errors.append(str(err)))
                        page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
                        page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
                        for name in ('overview', 'log'):
                            check_page(page, base, name, width, args.shots, args.web_fonts)
                        check_timeline(page, base, width)
                        check_navigation(page, base, args.shots, width)
                        assert not errors, errors
                        print(f'{width}px passed in Chromium {browser.version}', flush=True)
                browser.close()
        finally:
            server.shutdown()


if __name__ == '__main__':
    main()
