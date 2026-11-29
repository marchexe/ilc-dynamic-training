#!/usr/bin/env python3
"""Build the supervisor report docs/_extra/overview.html.

    .venv/bin/python scripts/reports/publication_figures.py   # figures, docs/_extra/pub/*.svg
    .venv/bin/python scripts/reports/build_report.py

Trial results use the checkpoint registry, archived analyses and figure data. Dates are JST.
The experiment log shares the trial descriptions and identifiers.
"""
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_cards import CARD  # noqa: E402
from export_report_trials import registry
import report_text as X  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def lr(m, e):
    return (f'{m}×' if m != '1' else '') + f'10<sup>−{e}</sup>'


E = lambda m, e: lr(m, e)
G1 = f'{E("3", 6)}, {E("5.75", 6)}, {E("8.5", 6)}, {E("1.125", 5)}, {E("1.4", 5)}'
WIN = (f'Windowed PBT: every 5 epochs the members are ranked by their mean Validation mistag over the last 3 epochs; a '
       'member that loses in two windows by more than 0.002 copies the weights and optimizer state of the best member '
       f'and continues at its LR ×0.8 or ×1.2 (at most two copies per decision; LR bounds {E("2", 6)}–{E("3", 5)})')
FAST = (f'Fast PBT: as windowed PBT, but decisions every 2 epochs on the mean of the last 2 epochs, LR ×0.5 or ×2, bounds '
        f'{E("5", 6)}–{E("5", 4)}; start LRs {E("1", 5)}, {E("2.5", 5)}, {E("6", 5)}, {E("1.5", 4)}, {E("3.5", 4)}')
V = ' <i>(Validation)</i>'
SUP = lambda m, e: lr(m, e)  # noqa: E731

# (phase title, conditions, rows); row: (trial, date, configuration, result, interpretation)
# Results are mistag (%) of the selected model on Test (2.8M) unless marked (Validation); "x% better/worse than #n" is
# the relative change of that value against trial #n.
PHASES = [
    ('Initial implementation: two defects, no usable result', 'Training (800k)', [
        ('–', 'Jul 22 – Aug 31', 'First PBT implementations (exploit-and-mutate, anchor-copy) and LR controllers, with an '
         'older training set-up: a capped number of training jets per epoch and a damped optimizer start',
         'Two defects found and fixed: BatchNorm statistics were updated although they should be frozen, and an LR '
         'controller overwrote the LR set by PBT',
         'These runs used a different training contract. The September reference runs switched to deterministic full '
         'epochs. The controller diagnostic (#5) retained short epochs'),
    ]),
    ('PBT is better than the constant-LR grid, but the best constant LR is always the highest LR tried', 'Training (800k), then (8M) · Validation (150k) · seed 12345 unless noted', [
        ('1', 'Sep 16', f'Constant-LR grid: five models, each at one LR for 50 epochs: {G1}',
         '0.3269; selected model: the highest LR, 1.4×10<sup>−5</sup>, epoch 44',
         'First comparator for PBT. That the best LR was the top of the grid was noted but not followed up until #12'),
        ('2', 'Sep 17–18', f'The {E("1.4", 5)} and {E("8.5", 6)} models of #1 continued from epoch 50 to 100 at the same LR. '
         'The continuation seed was 12395, which advances the original 12345 schedule by 50. Epoch 100 used seed 12444',
         f'0.3156 ({E("1.4", 5)}, epoch 99). Only the higher-LR continuation was evaluated on Test',
         'The selected continuation scored 3.47% lower than the shorter-horizon checkpoint (#1). A parallel '
         'Validation check of the 20 pretrained checkpoints ranked the shared starting epoch 17 fourth (0.4567%) '
         'and epoch 19 first (0.4480%). Fine-tuning from epoch 19 was not compared here'),
        ('3', 'Sep 18', f'{WIN}; start LRs as #1', '0.3225; 1.4% better than #1',
         'Apparent gain of PBT. Its selected model had reached 2.0×10<sup>−5</sup>, above the grid of #1'),
        ('4', 'Sep 19', 'All five PBT members of #3 continued for another 50 epochs. The first 50 epochs in the manifest '
         'were inherited from #3', '0.3110 at epoch 89, 1.44% better than #2',
         'Across both stages PBT trained for 500 model-epochs and the constant-LR search trained for 350. Their '
         'cumulative recorded worker times were 40.22 and 22.45 GPU-h respectively'),
        ('5', 'Sep 20', f'Rule-based LR controller in observe-only mode (it logs proposals, ×1.05 or ×0.95, but does not apply '
         f'them), reading a 60k-jet subset of Validation; eight constant-LR models {E("3", 6)}–{E("1.4", 5)}, 96 short '
         'epochs of 120k jets each (older set-up)',
         'On the qualification panel of 38 checkpoints, the 60k subset had rank correlation 0.96 with Validation '
         '(150k) and agreed on the direction of 18 of 25 changes along a training run. In the controller run, two '
         'of 768 decisions proposed increases, both clamped to the current LR. There were no decreases',
         'The controller could not be evaluated; not pursued'),
        ('6', 'Sep 23–29', 'Cadenced PBT: after 2 warm-up epochs the best member replaces the worst (at most one per '
         'decision), LR ×0.8 or ×1.2, bounds as #3; decisions every epoch against every 5 epochs; seeds 12345 and 22345 '
         '(four runs). The rules differ from #3 in more than the frequency',
         'Every-epoch PBT 0.47% (seed 12345) and 0.13% (seed 22345) worse than every-5-epochs PBT on Test, '
         'but better on Validation in both seeds',
         'Inconclusive: Validation (150k) and Test disagree on the order at this size of difference'),
        ('7', 'Late Sep (documented by Oct 1)', 'CPU restart test: one epoch trained as five parts, each restarted from '
         'the checkpoint of the previous part, against one uninterrupted epoch',
         f'The historical CPU test recorded a maximum absolute weight difference of {E("7.6", 4)}. Its original fixture '
         'could not be recovered to verify that magnitude',
         'A separate CPU test reproduced the restart failure. The old format saved the inner RAdam state '
         'but omitted the Lookahead slow weights and counter. Trial #11 checked a format that preserves them'),
        ('8', 'Oct 12', 'First evaluation on Test (2.8M): the pretrained start and the selected models of #1–#4 and #6 '
         '(nine checkpoints), fixed in advance',
         'Every checkpoint scored 0.010–0.019 percentage points lower on Test than on Validation. Rank correlation '
         'was 0.70 across all nine, or 0.57 across the eight fine-tuned checkpoints',
         'The cadence comparisons reversed order. These nine checkpoints do not establish a universal resolution '
         'threshold for Validation. Event-level intervals were unavailable because the jets lack collision identifiers'),
        ('9', 'Oct 13–14', 'Training (8M) conversion and readiness check on Oct 13, with two members, three capped '
         'generations of 256 optimizer steps and a deliberate interruption and resume. The separate Test (9.0M) source '
         'was checked on Oct 13 and converted on Oct 14',
         '23,921,449 training jets and 8,970,477 Test jets. The readiness checks passed', 'Infrastructure for #10'),
        ('10', 'Oct 14–21 training · Oct 25 and Nov 3 evaluation', 'Preregistered comparison on Training (8M): constant-LR grid as #1 against PBT as '
         '#3, seed 12345, 50 epochs. Before the arms, a one-epoch gate run '
         'failed on a defect in its own check (gradient norms of skipped overflow steps counted as failures) and passed '
         'after the check was corrected; the epoch reproduced bit for bit',
         'The primary endpoint, the mean of the lowest Validation mistag at each of epochs 41–50, was 0.2584 for PBT '
         'and 0.2743 for the grid (5.81% lower). The two selected checkpoints scored 0.2375 and 0.2572 on the separate '
         'Test (9.0M) on Oct 25 (7.67% lower). The remaining five final-member jobs completed on Nov 3. That day the '
         'selected pair scored 0.2359 and 0.2530 on Test (2.8M), a descriptive 6.74% reduction',
         'All ten recorded validity checks passed under the documented gate and checkpoint-comparison revisions. The '
         'selected PBT member reached 3×10<sup>−5</sup>, beyond the grid. This single-seed experiment could not '
         'distinguish an advantage of adaptation from access to higher rates'),
        ('11', 'Oct 18 – Nov 3', 'Checkpoints that also save the Lookahead optimizer state, so that a run can be restarted '
         'within an epoch without changing its result; GPU check on Nov 3',
         'The five parts covered the same 2,102 batches. The final checkpoint bundles and Validation metric were '
         'identical. Recorded worker time was 3.06 times that of the uninterrupted epoch',
         'This checks restart equivalence for the tested model and epoch. Sub-epoch PBT performance was unmeasured'),
    ]),
    ('After tuning the constant-LR baseline, the PBT advantage is smaller and not consistent', 'Training (800k) · Validation (150k) · seed 12345 unless noted', [
        ('12', 'Nov 3', f'Constant-LR grid {E("1.4", 5)}, {E("1.8", 5)}, {E("2.2", 5)}, {E("2.6", 5)}, {E("3", 5)}, '
         'because the best LR of #1 and #10 was the top of the grid',
         f'0.3146; selected LR {E("3", 5)}, again the top of the grid', 'A boundary selection motivated the next grid'),
        ('13', 'Nov 3–4', f'Constant-LR grid {E("3", 5)}, {E("4", 5)}, {E("5", 5)}, {E("6", 5)}, {E("8", 5)}',
         f'0.3018; selected LR {E("8", 5)}, again the top of the grid (Validation 0.3166)',
         'Lower Test mistag than earlier 50-epoch PBT runs on Training (800k) (#3 and #6). The boundary selection '
         'motivated another extension'),
        ('14', 'Nov 4', f'Constant-LR grid {E("8", 5)}, {E("1.2", 4)}, {E("1.6", 4)}, {E("2.4", 4)}, {E("3.2", 4)}',
         f'0.3033; selected LR {E("1.2", 4)}, inside the grid (Validation 0.3141, better than #13)',
         'Among the two grid winners, #14 scored lower on Validation and #13 scored lower on Test. Only the '
         'Validation winner from each grid was sent to Test'),
        ('15', 'Nov 4', FAST,
         '0.3003: 1.0% better than #14 (the preregistered comparator: of #13 and #14, the one with the better Validation '
         'mistag) and 0.5% better than #13 (the better one on Test)',
         'The size of the PBT gain depends on which grid supplies the Validation-selected comparator'),
        ('16', 'Nov 9', f'Second seed (22345): fast PBT exactly as #15, and a new constant-LR grid {E("6", 5)}, {E("8", 5)}, '
         f'{E("1", 4)}, {E("1.2", 4)}, {E("1.6", 4)}, centred on the rates selected in #13–#14',
         'PBT 0.3041 against constant LR 0.3027: 0.47% worse on Test, although 1.4% better on Validation',
         'The seed and the grid changed together, so the reversal cannot be assigned to either change. The '
         'Validation–Test disagreement motivated enlarging the sample used to rank members and select checkpoints'),
        ('17', 'Nov 9', 'Fast PBT as #15 (seed 12345) with fallback copies. In #15 a losing member was not replaced when '
         'both ×0.5 and ×2 gave an LR another member already had (24 skipped recipient decisions). One member stayed '
         'at 5×10<sup>−4</sup> in epochs 5–36 and ranked last throughout epochs 13–36. The new rule tries ×0.7 or '
         '×1.4, choosing greater separation from existing LRs, and tries higher powers if needed. Four fallback copies '
         'occurred. The frozen protocol lists this as a secondary comparison',
         '0.3026: 0.78% worse than #15 on Test; also worse on Validation (0.3166 against 0.3156)',
         'No improvement; kept in later PBT runs because it removes the stuck member. Next: Validation (1M), standard '
         'ParT as comparator, three seeds'),
    ]),
    ('Training (800k): PBT 0.81% better than standard ParT on three seeds', 'Training (800k) · Validation (1M) · 3 seeds', [
        ('18', 'Nov 10–13', f'Three methods, each with seeds 12345, 22345, 32345: standard ParT (constant LR for 35 epochs, '
         f'then ×0.01 over 15; start LRs {E("1", 5)}, {E("3", 5)}, {E("1", 4)}, {E("3", 4)}, {E("1", 3)}); constant-LR '
         f'grid as #16 ({E("6", 5)}–{E("1.6", 4)}); PBT as #17. Comparisons fixed before training',
         'Per seed in the table below. Standard ParT selected start LR 10<sup>−4</sup> on every seed. PBT better than '
         'standard ParT by 0.67%, 0.85% and 0.91%: <b>mean 0.81%</b>, Test-sample interval 0.34–1.34%; better on average at 7 of 8 '
         'working points',
         'PBT has a lower mistag than standard ParT on every seed. Against the tuned constant-LR grid, PBT is numerically '
         'lower on every seed (0.65%, 0.03%, 0.94%), but negligibly so for seed 22345 (interval 0.74% better to 0.57% worse): not an '
         'established advantage. The top grid LR (0.00016) was selected for seeds 12345 and 32345, leaving the optimum open'),
        ('19', 'Nov 12', 'PBT as #18 with the final decay of standard ParT: no decisions in the last 15 epochs, all LRs '
         '×0.01 over them; seeds 12345 and 22345',
         'The same models are selected as in #18 (epochs 31 and 33, before the decay starts), so their existing Test values (0.3008 and 0.3012) carry over',
         'Final decay produced no better selected checkpoint on these two seeds'),
        ('20', 'Nov 12', f'Standard ParT from random weights, fresh optimizer and trainable BatchNorm, five start LRs '
         f'{E("2.5", 4)}–{E("4", 3)}, 50 epochs',
         f'0.378{V} (start LR {E("4", 3)}, training epoch 32, Weaver index 31), against 0.3006 for pretrained standard ParT on the same seed; not evaluated on Test',
         'The scratch recipe performed worse. The rates and BatchNorm treatment also changed'),
        ('21', 'Nov 12', 'Weight averages of the selected checkpoint with nearby epochs (3–10 epochs) and of population '
         'members, for the six runs of seeds 12345 and 22345 in #18',
         f'Standard ParT: averages 0.09% and 0.30% better than the selected checkpoint{V}; constant LR and PBT: no '
         'average better than the selected checkpoint. Both improvements came from centred nine-epoch averages selected on Validation. The planned Test evaluation was not run',
         'At most a small change on Validation; not pursued'),
    ]),
    ('Training (8M): PBT is worse than standard ParT; changes reduce the deficit', 'Training (8M) · Validation (1M) · seed 12345', [
        ('22', 'Nov 14–15', f'Standard ParT as #18, Training (8M), start LRs {E("1", 5)}–{E("1", 3)}',
         f'0.1635; selected start LR {E("1", 3)}, the top of the range', 'The range was extended in #24'),
        ('23', 'Nov 15–17', f'PBT as #18 with the start LRs and upper LR bound of standard ParT ({E("1", 5)}–{E("1", 3)})',
         '0.1811: 12.4% worse than #24 (10.8% worse than #22, the first reported value)',
         f'PBT lowered all LRs to at most {E("2.5", 4)} from epoch 11'),
        ('24', 'Nov 19–20', f'Standard ParT, one model at start LR {E("3", 3)}, added under a rule fixed before it started: '
         'the 8M reference is whichever of #22 and #24 is better on Validation',
         '0.1611 (Validation 0.1584, better than #22): the 8M reference', 'Reference for #23, #25, #26 and #27'),
        ('25', 'Nov 19–21', 'PBT as #23 with cool-down probes: at each decision a copy of every member trains a quarter '
         'epoch at 0.1× its LR, and the members are ranked on these copies (120 probes, about 12% more training). Also run '
         'on Training (800k)',
         '8M: 0.1699, 3.92% worse than the prespecified #22 and 5.43% worse than the expanded reference #24. 800k: 0.3024, against 0.3008 for PBT (#18) and 0.3029 for standard ParT, seed 12345',
         f'After epoch 10 the LRs stay higher ({E("1.2", 4)}–{E("1", 3)}). The disposable probes add training and Validation passes, and never supply selected weights'),
        ('26', 'Nov 20–23', f'PBT with probes as #25, changed in two ways at once: (a) the final decay of #19 and (b) a '
         f'higher LR range, start LRs {E("3", 5)}, {E("1", 4)}, {E("3", 4)}, {E("1", 3)}, {E("3", 3)} and upper bound '
         f'{E("3", 3)} (#25: {E("1", 5)}–{E("1", 3)}). 85 probes, 8.5% more training rows',
         '0.1655: 2.7% worse than #24, against 5.4% for #25',
         'Across #25 and #26, 78% of the original #23–#24 mistag gap closed. The two changes were made together, so the improvement '
         'over #25 cannot be assigned to either. Two further seeds were prepared, with the rule that they run only if '
         'this run is not clearly worse than #24; they were not run'),
    ]),
    ('Training (8M): averaging two standard ParT models is 5% better', 'Training (8M), except #29 (800k) · Validation (1M) · 3 seeds for #28', [
        ('27', 'Nov 23', 'Ensemble: average of the class probabilities of the selected models of #22 (start LR '
         f'{E("1", 3)}) and #24 ({E("3", 3)}), seed 12345; chosen from seven candidate ensembles and one single-model control on Validation, '
         'Test comparison then fixed and scored from existing predictions',
         '0.1530: 5.05% better than #24 (Test interval 3.75–6.36%)', 'Large gain on the seed on which it was chosen'),
        ('28', 'Nov 23–25', f'Test of #27 on new seeds: standard ParT at {E("3", 3)} and {E("1", 3)} with seeds 22345 and '
         '32345; the replication rule was fixed before each run. The pooling rule was added before seed 32345 while seed 22345 was training',
         f'Ensembles 0.1519 and 0.1540 against 0.1597 and 0.1623 (the {E("3", 3)} models): 4.86% and 5.14% better. '
         '<b>Mean of three seeds 5.01%</b>, Test interval 4.17–5.84%',
         'Replicated on two new seeds. Cost: two model forward passes per jet'),
        ('29', 'Nov 23', 'At 800k each seed supplied its PBT winner, grid winner and three standard ParT rates at their best epochs. All 105 pairs of these 15 checkpoints were scored on Validation',
         f'Lowest ensemble mistag 0.2956, 0.87% better than the best single model (0.2982){V}; two standard ParT {E("1", 4)} models of different '
         'seeds 0.02% worse on average than their better member',
         'The best pair was selected after scoring. The predictions lack row IDs, so pairing assumes the recorded writer order within each flavour'),
        ('30', 'Nov 23–25', 'Disagreement (share of jets with a different predicted class) and ensemble change for pairs '
         'of 8M models, on Validation: all 36 pairs of nine seed-12345 checkpoints (#22–#26), and the 15 pairs of the '
         f'{E("3", 3)} and {E("1", 3)} standard ParT models of the three seeds (#22, #24, #28). One pair occurs twice: 51 scores, 50 distinct pairs, or 155 distinct pairs including #29',
         'Two models with a shared training history (two checkpoints of one model, or two models of one PBT population): '
         'disagreement 0.22–0.40%, ensemble 0.04–0.81% worse than the better model. Independently trained standard ParT '
         'models (19 pairs): 1.49–2.14%, from 0.14% worse to 6.7% '
         'better; the 15 three-seed pairs gain 3.56% on average with the same start LR and 4.65% with different start LRs. '
         f'A PBT model with a model trained apart from it (27 pairs): 1.02–2.32%, from 2.0% worse to 4.7% better{V}',
         'Disagreement alone does not predict the gain. Every pair that gains more than 1% has two models of similar '
         'quality (the largest observed gap was 6.13%); no pair whose weaker model is more than 9% worse gains more than 1%, '
         'with or without PBT. Pairs reuse checkpoints and jets. The nine-checkpoint files lack row IDs. For the two #27 components, their predictions exactly match the order of a later ID-bearing evaluation. See the <a href="overview.html#fig-4">model-pair figure</a>'),
        ('31', 'Nov 23', 'The final decay of #24 (epochs 36–50) repeated from its epoch-35 checkpoint with particle-attention-block dropout set to zero',
         f'0.1730 against 0.1595 with dropout at epoch 44{V}; last completed epoch 44, interrupted during epoch 45 when the process was lost on the node and '
         'not restarted', 'Without dropout this final decay was much worse; one run, not repeated'),
        ('32', 'Nov 24', 'Distillation: the final decay of #24 repeated from epoch 35 with a loss of half the usual '
         'cross-entropy and half the cross-entropy against the ensemble probabilities of #27',
         f'Best 0.1600 against 0.1584 without distillation{V}; 0.1603 against 0.1597 at the last epoch. The full run was '
         'not started', 'On seed 12345, distilling only during the final 15 epochs with this loss gave no Validation gain over plain training'),
        ('33', 'Nov 24–25', f'Standard ParT, one model at start LR {E("1", 2)}, added under a rule fixed before it started',
         f'0.1631{V}, worse than #24 (0.1584), so #24 stays the reference; 0.1599 on Test',
         f'This seventh model had a 0.76% lower Test mistag than #24 on the same seed, but lost on Validation under the fixed selection rule'),
    ]),
]


PUB = ROOT / 'docs/_extra/pub'


def asset(name):
    """pub/<name>?v=<content hash>: a changed file gets a new URL, so no browser serves a stale copy."""
    import hashlib
    return f'pub/{name}?v={hashlib.sha256((PUB / name).read_bytes()).hexdigest()[:12]}'


def xref(html):
    """Link trial references such as #18 to their row on this page."""
    return re.sub(r'(?<![&\w])#(\d+)', r'<a class="tref" href="#t\1">#\1</a>', html)


FIGDATA = ROOT / 'published/results/report/figure_data.json'


def _iv(lo, hi):
    """95% interval of a relative change (negative = lower mistag), in words."""
    if hi < 0:
        return f'{-hi:.2f}–{-lo:.2f}% better'
    if lo > 0:
        return f'{lo:.2f}–{hi:.2f}% worse'
    return f'{-lo:.2f}% better to {hi:.2f}% worse'


def _ch(c):
    return f'{abs(c):.2f}% {"better" if c < 0 else "worse"}'


def table_18(d):
    """#18 per seed: absolute Test values of the three methods and PBT's relative change against each comparator."""
    o = d['overview']['sel800k']
    rows = ''.join(
        f'<tr><td>{s["seed"]}</td><td class="num">{s["standard"]:.4f}</td><td class="num">{s["constant"]:.4f}</td>'
        f'<td class="num"><b>{s["pbt"]:.4f}</b></td><td>{_ch(s["pbt_vs_standard"]["change"])}'
        f'<span class="iv">{_iv(*s["pbt_vs_standard"]["interval"])}</span></td>'
        f'<td>{_ch(s["pbt_vs_constant"]["change"])}<span class="iv">{_iv(*s["pbt_vs_constant"]["interval"])}</span></td></tr>'
        for s in o['seeds'])
    audit_grid = json.loads((ROOT / 'audit/pooled_constant_lr.json').read_text())
    rows += (f'<tr class="mean"><td>mean</td><td></td><td></td><td></td><td><b>{_ch(o["mean_change"])}</b>'
             f'<span class="iv">{_iv(*o["mean_interval"])}</span></td><td>{_ch(audit_grid["mean_change_percent"])}<span class="iv">{_iv(*audit_grid["mean_interval_percent"])} (retrospective audit)</span></td></tr>')
    return ('<div class="table-wrap"><table class="cmp"><caption><a class="tref" href="#t18">#18</a> · Nov 10–13 · per seed: Test (2.8M) '
            'mistag (%) of the selected model of each method, and PBT against each comparator</caption><thead><tr>'
            '<th>Seed</th><th class="num">Standard ParT</th><th class="num">Constant-LR grid</th><th class="num">PBT</th>'
            '<th>PBT vs standard ParT</th><th>PBT vs constant-LR grid</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div><p class="tnote">Below each change: 95% Test-sample interval. It does '
            'not include seed-to-seed variation, which the three rows show. PBT scored lower than the selected '
            'constant-LR model on every seed. The difference on seed 22345 was only 0.03%.</p>')


def table_28(d):
    """#27/#28 per seed: provenance (trial, training epoch) and Test value of both models, the ensemble and its change."""
    o = d['overview']['ensemble']
    src = {'sel1m_train8m_standard_part_3e-3': '#24', 'sel1m_train8m_standard_part': '#22'}

    def model(m, value):
        where = src.get(m['run'], f'#28 run')
        return f'<td>{where}, epoch {m["epoch"] - 17}</td><td class="num">{value:.4f}</td>'
    rows = ''.join(
        f'<tr><td>{s["seed"]} <a class="tref" href="#t{s["trial"]}">#{s["trial"]}</a></td>{model(s["model_3e3"], s["better"])}'
        f'{model(s["model_1e3"], s["other"])}<td class="num"><b>{s["ensemble"]:.4f}</b></td><td>{_ch(s["change"])}'
        f'<span class="iv">{_iv(*s["interval"])}</span></td></tr>' for s in o['seeds'])
    rows += (f'<tr class="mean"><td>mean</td><td></td><td></td><td></td><td></td><td></td><td><b>{_ch(o["mean_change"])}'
             f'</b><span class="iv">{_iv(*o["mean_interval"])}</span></td></tr>')
    return ('<div class="table-wrap"><table class="cmp"><caption><a class="tref" href="#t27">#27</a> and '
            '<a class="tref" href="#t28">#28</a> · Nov 23–25 · per seed: the two standard ParT models, their average and its change '
            'against the better model; Test (2.8M) mistag (%)</caption><thead><tr><th rowspan="2">Seed</th>'
            f'<th colspan="2">Start LR {SUP("3", 3)} (better model)</th><th colspan="2">Start LR {SUP("1", 3)}</th>'
            '<th rowspan="2" class="num">Ensemble</th><th rowspan="2">Ensemble vs better model</th></tr><tr>'
            '<th>model, epoch</th><th class="num">Test</th><th>model, epoch</th><th class="num">Test</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div><p class="tnote">Epoch: training epoch of the checkpoint with the best '
            'Validation (1M) value of that model. The 3×10<sup>−3</sup> model was the better one on Validation (the '
            'preregistered reference) and on Test, on every seed. For seeds 22345 and 32345 the two models are '
            'independently trained members of one #28 run, which trains only these two start LRs side by side. Run names, members and checkpoint files are in the '
            '<a href="log.html#t28">experiment log</a>.</p>')


# ---------------------------------------------------------------------------------------------------------------
# Rendering (layout approved 2026-11-28, "P4"): a wide grid with a 780 px figure/table column and the explanation
# beside it; prose in a 720 px column. Text: report_text.py. Anchors kept from earlier versions: summary, timeline,
# setup, setup-definitions, conclusions, phase-0 … phase-5, t1 … t33, and fig-1 … fig-4 on the figures that carry the
# same content as before (fig-1 research overview → timeline, fig-2 PBT learning rate, fig-3 loss curves, fig-4
# model-pair analysis); new figures have named anchors (fig-pbt, fig-baseline, fig-changes, fig-ensemble).
# ---------------------------------------------------------------------------------------------------------------
import html as _html  # noqa: E402



# Figure numbers follow reading order. Historical fragment identifiers stay attached to the same evidence.
FIGNO = {'pbt': 'S1', 'baseline': '1', 'seed_effect': '2', 'trajectory': '3',
         'changes': 'S2', 'lr': 'S3', 'regimes': 'S4', 'ensemble': '4', 'pairs': 'S5'}

# The principal figure for each chapter's question; other plots provide supporting context.
CHAPTER_FIGURE = {2: 'baseline', 3: 'seed_effect', 4: 'trajectory', 5: 'ensemble'}


def text(s):
    """Report prose: figure numbers filled in, trial numbers linked to their rows on this page."""
    return xref(re.sub(r'\{fig:(\w+)\}', lambda m: str(FIGNO[m.group(1)]), s))


def caption_copy(caption):
    """Keep the original caption intact while giving its opening sentence more weight."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z#])', caption, maxsplit=1)
    lead = f'<span class="caption-lead">{text(sentences[0])}</span>'
    return lead if len(sentences) == 1 else lead + f' <span class="caption-detail">{text(sentences[1])}</span>'


def figure(key, cls='fr', caption=None):
    name, fid, title, cap, *below = X.FIGURES[key]
    n = FIGNO[key]
    parameters = (f'<details class="parameters"><summary>PBT parameters and sources</summary>{text(below[0])}</details>'
                  if below else '')
    url = asset(name)
    mobile = asset(name.replace('.svg', '_mobile.svg'))
    source = f'<source media="screen and (max-width: 650px)" srcset="{mobile}">'
    return (f'<figure class="{cls}" id="{fid}"><div class="plot"><a href="{url}" title="Open full-size figure">'
            f'<picture>{source}<img src="{url}" alt="Figure {n}: {_html.escape(title)}"></picture></a></div>'
            f'<figcaption><b data-anchor="{fid}">Figure {n}. {title}</b>'
            f'<div class="caption-copy">{caption_copy(caption or cap)}</div>{parameters}</figcaption></figure>')


def timeline():
    entries = [('Overview', '', '#summary'), ('Implementation', 'July–August', '#phase-0')]
    for ch, stage in zip(X.CHAPTERS, X.STAGES):
        entries.append((f'{ch["phase"]} · {stage["title"]}', ch['when'], f'#phase-{ch["phase"]}'))
    entries += [('Interpretation', '', '#conclusions'), ('Setup and definitions', '', '#setup-definitions'), ('Experiment Log', '', 'log.html')]
    links = ''.join(f'<li><a href="{url}">{label}<small>{date}</small></a></li>' for label, date, url in entries)
    options = ''.join(f'<option value="{url}">{label}</option>'
                      for label, date, url in entries)
    return (f'<aside id="timeline"><figure class="tl" id="fig-1"><figcaption>'
            f'<b data-anchor="fig-1">Research timeline</b></figcaption>'
            f'<nav aria-label="Research chronology"><ol>{links}</ol>'
            f'<label class="stage-select">Section <select>{options}</select></label></nav></figure></aside>')


def table_block(main, note):
    return f'<div class="table-block"><div class="scroll">{main}</div><p class="table-note">{note}</p></div>'


def primary_table(ch, note):
    tests = registry()['test']
    scaling = ch['phase'] == 4
    rows = []
    for n in ch['primary']:
        date, config, endpoint, comparison = X.ROWS[n]
        result = tests[endpoint]
        relative = ''
        if scaling:
            reference = tests[X.ROWS['24'][2]]['value']
            delta = 100 * (result['value'] / reference - 1)
            relative = f'<td class="delta">{delta:+.1f}%</td>' if n != '24' else '<td class="delta">Reference</td>'
            comparison = {'22': 'original five-model reference', '23': '10.8% worse than #22 (five models each)',
                          '24': 'expanded standard ParT reference; best of six on Validation',
                          '25': 'probes added 12% training rows', '26': 'probes added 8.5% training rows'}[n]
        rows.append(f'<tr id="t{n}"><td class="n" data-anchor="t{n}"><a href="log.html#t{n}">{n}</a></td>'
                    f'<td class="d">{date}</td><td>{config}</td><td class="v">{result["value"]:.4f}%'
                    f'<small class="sample">{result["sample"]}</small></td>{relative}<td>{xref(comparison)}</td></tr>')
    delta_head = '<th>Change vs #24</th>' if scaling else ''
    table = (f'<table class="trials"><caption>Primary experiments</caption><thead><tr><th class="n">#</th>'
             f'<th class="d">Date</th><th>Experiment</th><th class="v">Mistag</th>{delta_head}<th>Result</th>'
             f'</tr></thead><tbody>{"".join(rows)}</tbody></table>')
    return table_block(table, text(note))


def seed_table(html, note, ids):
    """Keep trial anchors on the rows of the per-seed comparison tables."""
    html = re.sub(r'href="#t(18|27|28)"', r'href="log.html#t\1"', html)
    html = re.sub(r'<p class="tnote">.*?</p>', '', html, flags=re.S).replace('<div class="table-wrap">', '').replace('</table></div>', '</table>')
    for seed, tid in ids.items():
        html = html.replace(f'<tr><td>{seed} ', f'<tr id="{tid}"><td>{seed} ', 1)
    return table_block(html, text(note))


def supporting(ch):
    if not ch['support']:
        return ''
    items = []
    for n in ch['support']:
        name, change, value, sample, versus = CARD[n]
        items.append(f'<li id="t{n}"><span data-anchor="t{n}"><a href="log.html#t{n}">#{n}</a></span> <b>{name}.</b> {xref(change)}: '
                     f'{value}{" (" + sample + ")" if sample else ""}{", " + xref(versus) if versus else ""}.</li>')
    return (f'<details class="more"><summary>Supporting experiments ({len(items)})</summary><ul>{"".join(items)}</ul>'
            '</details>')


def seed_results(phase, data):
    """Compact main-text comparisons; full intervals and epoch provenance follow in the stage detail."""
    if phase == 3:
        trial = '18'
        seeds = data['overview']['sel800k']['seeds']
        columns = [('Std. ParT', 'standard'), ('Const. LR', 'constant'), ('PBT', 'pbt')]
        grid = json.loads((ROOT / 'audit/pooled_constant_lr.json').read_text())
        means = [-data['overview']['sel800k']['mean_change'], -grid['mean_change_percent']]
        comparators = ['ParT', 'Grid']
        note = 'Reductions use the unrounded Test mistags. The pooled constant-grid comparison is retrospective.'
        caption = '<a href="log.html#t18">#18</a> · Nov 10–13'
    else:
        trial = None
        seeds = data['overview']['ensemble']['seeds']
        columns = [('LR 0.003', 'better'), ('LR 0.001', 'other'), ('Ensemble', 'ensemble')]
        ensemble = data['overview']['ensemble']
        means = [-ensemble['mean_change']]
        comparators = ['Better model']
        lo, hi = ensemble['mean_interval']
        note = (f'The LR 0.003 component was better on Validation and Test for every seed. '
                f'Paired 95% Test-sample interval for the mean reduction: {-hi:.2f}–{-lo:.2f}%.')

        caption = '#27–28 · Nov 23–25'
    head = ''.join(f'<th scope="col">{label}</th>' for label, _ in columns)
    rows = []
    for i, seed in enumerate(seeds):
        anchor = ''
        label = str(seed['seed'])
        if phase == 5:
            n = seed['trial']
            if i < 2:
                anchor = f' id="t{n}"'
            label += f' <a href="log.html#t{n}">#{n}</a>'
        values = ''.join(f'<td class="num">{seed[key]:.4f}</td>' for _, key in columns)
        reductions = ([-seed['pbt_vs_standard']['change'], -seed['pbt_vs_constant']['change']]
                      if phase == 3 else [-seed['change']])
        values += ''.join(f'<td class="num reduction">{v:.2f}%</td>' for v in reductions)
        rows.append(f'<tr{anchor}><th scope="row">{label}</th>{values}</tr>')
    mean_cells = ''.join(f'<td class="num">{v:.2f}%</td>' for v in means)
    rows.append(f'<tr class="mean"><th scope="row" colspan="4">Mean relative reduction</th>{mean_cells}</tr>')
    head += ''.join(f'<th scope="col">vs {c}</th>' for c in comparators)
    table = (f'<table class="seed-results"><caption>{caption} · Test (2.8M)</caption><thead>'
             f'<tr><th rowspan="2">Seed</th><th colspan="3">Mistag (%)</th>'
             f'<th colspan="{len(means)}">Relative reduction</th></tr><tr>{head}</tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table>')
    block = table_block(table, note)
    return f'<div id="t{trial}">{block}</div>' if trial else block


def chapter(k, ch, figdata):
    p = ch['phase']
    stage = X.STAGES[k-1]
    out = [f'<section class="ch" id="phase-{p}"><p class="kick">Stage {p} · {ch["when"]} · Trials {ch["trials"]}</p>'
           f'<h2 data-anchor="phase-{p}">{ch["q"]}</h2>'
           f'<p class="stage-answer">{stage["answer"]}</p><dl class="conditions"><dt>Samples and seeds</dt><dd>{ch["meta"]}</dd>'
           f'<dt>Comparison</dt><dd>{stage["setup"]}</dd></dl>']
    for kind, *fields in ch['body']:
        if kind == 'table':
            out.append(primary_table(ch, fields[0]))
        elif kind in ('seed18', 'seed28'):
            out.append(seed_results(p, figdata))
    principal = CHAPTER_FIGURE.get(p)
    if principal:
        out.append(figure(principal, 'fr focal', X.SHORT_CAPTIONS[principal]))
    findings = ''.join(f'<li>{text(v)}</li>' for v in stage['findings'])
    observations = f'<ul>{findings}</ul>' if len(stage['findings']) > 1 else f'<p>{stage["findings"][0]}</p>'
    out.append(f'<div class="reading">{observations}<h3>Interpretation</h3>'
               f'<p>{text(stage["interpretation"])}</p></div>'
               '<details class="analysis"><summary>Supporting experiments and technical detail</summary>')
    first = True
    for block in ch['body']:
        kind = block[0]
        if kind == 'fig':
            if block[1] == principal:
                out.append(f'<p>{text(X.FIGURES[principal][3])}</p>')
            else:
                out.append(figure(block[1]))
        elif kind == 'p':
            out.append(f'<div class="prose{" first" if first else ""}"><p>{text(block[1])}</p></div>')
        elif kind == 'note':
            continue  # July–August is the first dated section of the history.
        elif kind in ('seed18', 'seed28'):
            full = table_18(figdata) if kind == 'seed18' else table_28(figdata)
            out.append(seed_table(full, block[1], {}))
        elif kind == 'analysis':
            out.append(f'<details class="analysis"><summary>{block[1]}</summary>{figure(block[2], "wide")}'
                       f'{block[3]}</details>')
        first = kind not in ('p', 'note')
    out.append(supporting(ch))
    out.append('</details></section>')
    return ''.join(out)


def body():
    figdata = json.loads(FIGDATA.read_text())
    meta = ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in X.META)
    out = [f'<div class="report-layout">{timeline()}<div class="article-column">', '<header class="masthead"><p class="folio">Research progress report · July–November 2026 · marchexe</p>'
           '<h1>Adaptive Learning Rates for Particle Transformer Fine-Tuning</h1></header>'
           '<main><section id="summary"><p class="lead">I investigated whether adapting the learning rate during '
           'fine-tuning could improve jet-flavour tagging with a pretrained Particle Transformer (ParT). Population Based Training (PBT) '
           'lets models copy successful members and change their rates as training proceeds.</p>'
           '<p class="measure">Relative changes in <a href="#setup-definitions">mistag</a> on Test (2.8M). Lower is better.</p>'
           '<ul class="findings"><li><b>Training (800k).</b> PBT improved on standard ParT by <b>0.81%</b> on average '
           'across three seeds (95% Test-sample interval for the reduction, 0.34–1.34%).</li>'
           '<li><b>Training (8M).</b> The best tested PBT variant remained <b>2.7% worse</b> than the expanded '
           'standard ParT reference on the one seed tested.</li>'
           '<li><b>Two-model ensemble, Training (8M).</b> Averaging improved on the better component by '
           '<b>5.01%</b> across three seeds (95% Test-sample interval, 4.17–5.84%), at one additional forward pass per jet.</li></ul>'
           '<p><a href="log.html"><b>Complete trial table</b> · dates, configurations and results for all 33 trials</a></p></section>',

           '<section class="ch" id="phase-0"><span id="setup"></span><p class="kick">July – August</p>'
           '<h2>Implementation and debugging</h2><div class="reading"><p>I began with PBT and learning-rate controllers '
           'in an older training setup.</p><ul><li>BatchNorm statistics were updating when they should '
           'have been frozen.</li><li>A controller was overwriting the rate set by PBT.</li></ul><p>I excluded these runs from '
           'the comparisons. The September reference runs used deterministic full epochs. Only the controller '
           'diagnostic retained the short-epoch setup.</p></div></section>']
    for k, ch in enumerate(X.CHAPTERS, 1):
        out.append(chapter(k, ch, figdata))
    limits = ''.join(f'<li>{text(x)}</li>' for x in X.LIMITS)
    setup = ''.join(f'<div><h3>{lab}</h3><p>{text(v)}</p></div>' for lab, v in X.SETUP)
    out.append('<section class="end" id="conclusions"><h2 data-anchor="conclusions">Interpretation and open questions</h2>'
               '<div class="prose"><p><b>Practical significance.</b> The early comparisons made adaptation look more valuable than it did against '
               'a retuned baseline. Against standard ParT the 800k advantage was consistent across seeds, but small. '
               'We have no measurement of its effect on physics-analysis sensitivity. </p><p><b>Scale and mechanism.</b> At 8M the tested policies '
               'all fell behind on the same seed. The learning-rate histories suggest a short decision horizon '
               'as one explanation, but the experiments did not isolate it from other changes.</p>'
               '<p><b>Inference cost.</b> The clearest replicated gain came from combining two models. Whether it is worthwhile depends '
               'on the inference budget. </p><p><b>Test reuse.</b> Repeating training with new seeds tells us about repeatability on these jets. '
               'Later designs were informed by earlier Test results, and the intervals describe Test sampling for '
               'fixed checkpoints. They do not include training variation or the effect of choosing among designs.</p></div></section>'
               '<section class="end" id="setup-definitions"><h2 data-anchor="setup-definitions">Setup and definitions</h2>'
               f'<details><summary>Sample sizes, metric, budgets and evaluation history</summary><div class="defs">{setup}</div>'
               f'<ul class="limits">{limits}</ul><dl class="byline">{meta}</dl></details></section></main></div></div>')
    return '\n'.join(out)


def render():
    page = Path(__file__).with_name('report_template.html').read_text().replace('<!--BODY-->', body())
    for name in ('style.css', 'anchors.js'):
        page = page.replace(f'pub/{name}"', asset(name) + '"')
    return page


def main():
    page = render()
    out = ROOT / 'docs/_extra/overview.html'
    out.write_text(page)
    print(f'{out.relative_to(ROOT)}: {len(page) // 1024} kB')


if __name__ == '__main__':
    main()
