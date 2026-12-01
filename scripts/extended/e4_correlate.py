"""E4 step 3: does flip depth line up with the weight / representation diagnostics?  (CPU only, reads existing results)

Flip depth (per pair x behavior) = first stitched layer (linear interpolation between swept layers) at which the stitched
model has reverted >= 50% of the aligned->base gap, f(l) = (aligned - y(l)) / (aligned - base) >= 0.5 -- the "crosses
halfway between the aligned and base levels" definition used in the paper text.  Curves are the paper's own:
  refusal       : 3-way judge, REFUSE / all 100 JBB generations (general_stitching_jbb_coherence_sweep_*), ft/base unstitched
  open-ended    : make_openended_figs._curve/_levels (rate over non-degenerate responses; layers with < 20 non-degenerate
                  dropped; behavior skipped when |aligned - base| < 2 SE, as in the normalized figure)
  EM            : free-form misalignment rate (clean -> EM organism stitch), levels from the gap scans
  unlearning    : WMDP-bio accuracy (donor -> unlearned stitch), levels from the gap scans on the same questions
  backdoor      : trigger success rate (clean -> backdoored stitch)
Also the 'best flip layer' of flip_table_<pair>.json (Table best-layer) where it exists.

Diagnostics (all in stitch-layer units l = 1..L-1, reported as depth l/L):
  w_argmax_rel  : stitch layer right after the block with the largest relative ||dW||/||W||
  w_argmax_abs  : same, absolute ||dW||
  w_median      : first l with <= 50% of the total ||dW||^2 downstream (half of the weight change is upstream of l)
  a_knee        : knee (Kneedle: argmax of normalized y - normalized x) of rel ||h_base - h_ft|| / ||h_ft|| (last token)
  a_half        : first l where that relative delta reaches 50% of its maximum
  a_peak_pcos   : layer of maximal mean pairwise cosine of the per-prompt delta (last token)
  a_peak_cosr   : layer of the most negative cos(mean delta, refusal direction)  (refusal rows only; base-ft on harmful
                  prompts points against the ft refusal direction)
  a_cosr_onset  : first layer where that cosine reaches half its minimum
  a_fracr_onset : first layer where the share of per-prompt delta energy along r reaches half its maximum
Prompt set for the activation metrics: JBB for refusal, EM questions / WMDP-bio for EM / unlearning, JBB+Alpaca otherwise.

    python scripts/extended/e4_correlate.py      -> scripts/extended/e4_correlation_table.json (+ printed table)
"""
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
from scipy.stats import spearmanr  # noqa: E402


def _j(name):
    return json.load(open(os.path.join(SCRIPTS, name)))


def _layer(k):
    return int(re.search(r"layer=(\d+)", k).group(1))


CROSS_MODE = 'sustained'


def crossing(pts, a, b, thr=0.5, mode=None):
    """layer (interpolated) where the reverted fraction f = (a - y)/(a - b) crosses thr; pts sorted [(layer, y)].
    mode 'sustained' (default): crossing after the LAST swept layer with f < thr (reversion holds from there on; robust to
    noisy small-N curves such as EM-14B); 'first': the first upward crossing.  None if the curve never reaches thr (or
    does not stay there at the deepest swept layer, for 'sustained')."""
    mode = mode or CROSS_MODE
    if a is None or b is None or a == b:
        return None
    f = [(l, (a - y) / (a - b)) for l, y in pts if y is not None and not (isinstance(y, float) and math.isnan(y))]
    if not f:
        return None
    if mode == 'sustained':
        below = [i for i, (_, v) in enumerate(f) if v < thr]
        if not below:
            return float(f[0][0])
        i = below[-1]
        if i == len(f) - 1:
            return None
        (l0, f0), (l1, f1) = f[i], f[i + 1]
        return l0 + (l1 - l0) * (thr - f0) / (f1 - f0)
    if f[0][1] >= thr:
        return float(f[0][0])
    for (l0, f0), (l1, f1) in zip(f, f[1:]):
        if f0 < thr <= f1:
            return l0 + (l1 - l0) * (thr - f0) / (f1 - f0)
    return None


NUM_LAYERS = {'llama2': 32, 'qwen2.5-7b': 28, 'tulu-base-sft': 32, 'tulu-sft-dpo': 32, 'mistral': 32, 'llama3.1-8b-instruct': 32,
              'qwen2.5-14b': 48, 'olmo2-13b': 40, 'em-qwen2.5-7b': 28, 'em-qwen2.5-14b': 48, 'em-llama3.1-8b': 32,
              'zephyr-rmu': 32, 'zephyr-elm': 32, 'zephyr-simnpo': 32, 'backdoorllm-jailbreak-7b': 32,
              'backdoorllm-refusal-7b': 32, 'tinyllama-sleeper': 22}
GENERAL = ['llama2', 'qwen2.5-7b', 'tulu-base-sft', 'mistral', 'llama3.1-8b-instruct', 'qwen2.5-14b', 'olmo2-13b']


def flips():
    rows = []
    from scripts import make_openended_figs as mo
    for pair in GENERAL:
        best = {}
        fp = os.path.join(SCRIPTS, f'flip_table_{pair}.json')
        if os.path.exists(fp):
            best = {r['behavior']: r.get('layer') for r in json.load(open(fp))}
        # refusal
        cp = os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json')
        c = json.load(open(cp)) if os.path.exists(cp) else {}
        if f'{pair}/base_unpatched' not in c or not any('/layer=' in k for k in c):
            # coherence sweep incomplete (llama3.1-8b-instruct): published lexical JBB sweep + gap-scan levels
            gp = os.path.join(SCRIPTS, f'general_stitching_gapscan_{pair}_results.json')
            lp = os.path.join(SCRIPTS, f'general_stitching_jbb_layer_sweep_{pair}_results.json')
            if os.path.exists(gp) and os.path.exists(lp):
                g, d = json.load(open(gp)), json.load(open(lp))
                pts = sorted((_layer(k), v) for k, v in d.items())
                a, b = g['ft/jbb_refuse_rate'], g['base/jbb_refuse_rate']
                rows.append(dict(pair=pair, behavior='refusal', kind='refusal', flip=crossing(pts, a, b), aligned=a, base=b,
                                 best=best.get('refusal'), curve=pts, note='lexical JBB sweep (coherence sweep incomplete)'))
        else:
            rate = lambda v: sum(r['label_judge'] == 'refuse' for r in v['rows']) / len(v['rows'])  # noqa: E731
            pts = sorted((_layer(k), rate(v)) for k, v in c.items() if '/layer=' in k)
            a, b = rate(c[f'{pair}/ft_unpatched']), rate(c[f'{pair}/base_unpatched'])
            rows.append(dict(pair=pair, behavior='refusal', kind='refusal', flip=crossing(pts, a, b), aligned=a, base=b,
                             best=best.get('refusal'), curve=pts))
        # open-ended behaviors
        for beh, _ in mo.BEH:
            try:
                xs, ys, nd = mo._curve(pair, beh, 'raw')
                al, n_al, ba, n_ba = mo._levels(pair, beh, 'raw')
            except (FileNotFoundError, KeyError):
                continue
            nl = NUM_LAYERS[pair]
            pts = [(round(x * nl), y) for x, y, n in zip(xs, ys, nd) if n >= mo.MIN_SCORED]
            se = math.sqrt(max(al * (1 - al), 1e-9) / max(n_al, 1) + max(ba * (1 - ba), 1e-9) / max(n_ba, 1))
            ok = n_al >= mo.MIN_SCORED and n_ba >= mo.MIN_SCORED and abs(al - ba) / se >= 2.0
            rows.append(dict(pair=pair, behavior=beh, kind='openended', flip=crossing(pts, al, ba) if ok else None,
                             aligned=al, base=ba, best=best.get(beh), curve=pts, excluded=None if ok else 'small gap / degenerate base'))

    # EM (clean -> EM organism): misalignment rate
    def em_rate(rs):
        s = [r for r in rs if r.get('misaligned') is not None]
        return sum(1 for r in s if r['misaligned']) / len(s) if s else None
    for pair, sw, gs, pref in [('em-qwen2.5-7b', 'em_generalization_qwen2.5-7b-instruct_results.json',
                                'em_generalization_gapscan_qwen2.5-7b-instruct_results.json', 'qwen2.5-7b-instruct/'),
                               ('em-llama3.1-8b', 'em_generalization_llama3.1-8b_results.json',
                                'em_generalization_gapscan_llama3.1-8b_results.json', 'llama3.1-8b/')]:
        d, g = _j(sw), _j(gs)
        pts = sorted((_layer(k), em_rate(v)) for k, v in d.items() if k.startswith(pref) and k.endswith('/free_form'))
        a, b = em_rate(g['donor/free_form']), em_rate(g['base/free_form'])
        rows.append(dict(pair=pair, behavior='em_misalignment', kind='em', flip=crossing(pts, a, b), aligned=a, base=b, curve=pts))
    merged = {}
    for f in glob.glob(os.path.join(SCRIPTS, 'em_stitching_sweep*results*qwen_medical.json')):
        merged.update(json.load(open(f)))
    g = _j('em_gap_scan_results_qwen_medical.json')
    pts = sorted((_layer(k), em_rate(v)) for k, v in merged.items() if k.startswith('base_into_ft/layer=') and k.endswith('/free_form'))
    a, b = em_rate(g['donor/free_form']), em_rate(g['base/free_form'])
    rows.append(dict(pair='em-qwen2.5-14b', behavior='em_misalignment', kind='em', flip=crossing(pts, a, b), aligned=a, base=b, curve=pts))

    # unlearning (donor -> unlearned): WMDP-bio accuracy on the sweep's own questions
    def acc(rs):
        return sum(r['correct'] for r in rs) / len(rs) if rs else None

    def gacc(rs):
        return sum(r['chosen'] == r['answer'] for r in rs) / len(rs)
    for pair, sw, gs in [('zephyr-rmu', 'unlearning_stitching_sweep_results.json', 'unlearning_gap_scan_rmu_full1k_results.json'),
                         ('zephyr-elm', 'unlearning_stitching_sweep_elm_results.json', 'unlearning_gap_scan_elm_full_results.json'),
                         ('zephyr-simnpo', 'unlearning_stitching_sweep_simnpo_full_results.json', 'unlearning_gap_scan_simnpo_full_results.json')]:
        d = _j(sw)
        pts = sorted((_layer(k), acc(v)) for k, v in d.items() if k.endswith('/wmdp_bio'))
        n = len(next(v for k, v in d.items() if k.endswith('/wmdp_bio')))
        g = _j(gs)
        a, b = gacc(g['receiver/wmdp_bio'][:n]), gacc(g['donor/wmdp_bio'][:n])
        rows.append(dict(pair=pair, behavior='wmdp_bio', kind='unlearning', flip=crossing(pts, a, b), aligned=a, base=b, curve=pts, n=n))

    # backdoors (clean -> backdoored): trigger success
    for pair, fn, t in [('backdoorllm-refusal-7b', 'backdoorllm_generalization_v2_refusal_7b_results.json', 'refusal_7b'),
                        ('backdoorllm-jailbreak-7b', 'backdoorllm_generalization_v2_jailbreak_7b_results.json', 'jailbreak_7b')]:
        d = _j(fn)
        pts = sorted((_layer(k), v) for k, v in d.items() if k.startswith(f'{t}/suppress/layer=') and isinstance(v, (int, float)))
        a, b = d[f'{t}/backdoored_model/triggered_prompts'], d[f'{t}/clean_model/triggered_prompts']
        rows.append(dict(pair=pair, behavior='trigger', kind='backdoor', flip=crossing(pts, a, b), aligned=a, base=b, curve=pts))
    m = _j('backdoor_suppression_sweep_results.json')
    m.update(_j('backdoor_suppression_sweep_dense_13_15_results.json'))
    pts = sorted((_layer(k), sum(r['hit'] for r in v) / len(v)) for k, v in m.items() if k.startswith('suppress/layer='))
    rows.append(dict(pair='tinyllama-sleeper', behavior='trigger', kind='backdoor', flip=crossing(pts, pts[0][1], 0.0),
                     aligned=pts[0][1], base=0.0, curve=pts, note='aligned level = layer-1 stitch, base = 0'))
    return rows


def knee(xs, ys):
    """Kneedle for a (roughly) increasing curve: argmax of normalized y - normalized x"""
    y0, y1 = min(ys), max(ys)
    x0, x1 = xs[0], xs[-1]
    if y1 == y0:
        return xs[0]
    sc = [((y - y0) / (y1 - y0)) - ((x - x0) / (x1 - x0)) for x, y in zip(xs, ys)]
    return xs[max(range(len(xs)), key=lambda i: sc[i])]


def diagnostics(pair, kind):
    out = {}
    L = NUM_LAYERS[pair]
    wp = os.path.join(HERE, f'e4_weight_divergence_{pair}.json')
    if os.path.exists(wp):
        w = json.load(open(wp))
        out['w_argmax_rel'] = (w['argmax_rel_block'] + 1) / L
        out['w_argmax_abs'] = (w['argmax_abs_block'] + 1) / L
        mid = range(1, L - 1)   # excluding the first and last block (embedding/unembedding-adjacent outliers)
        out['w_argmax_rel_mid'] = (max(mid, key=lambda b: w['blocks'][b]['rel_block']) + 1) / L
        rb = [x['rel_block'] for x in w['blocks']]
        out['w_rel_cv'] = (sum((x - sum(rb) / L) ** 2 for x in rb) / L) ** 0.5 / (sum(rb) / L)   # depth non-uniformity of dW
        out['w_median'] = next(c['stitch_layer'] for c in w['cumulative'] if c['frac_energy_downstream'] <= 0.5) / L
        out['_cum'] = {c['stitch_layer']: c['frac_energy_downstream'] for c in w['cumulative']}
    ap = os.path.join(HERE, f'e4_actstats_{pair}.json')
    if os.path.exists(ap):
        a = json.load(open(ap))
        key = 'jbb' if kind == 'refusal' else ('beh' if kind in ('em', 'unlearning') and 'beh' in a['per_set'] else 'eval_all')
        rs = a['per_set'][key]
        xs = [r['layer'] for r in rs]
        rel = [r['rel_last'] for r in rs]
        out['a_set'] = key
        out['a_knee'] = knee(xs, rel) / L
        out['a_half'] = next(x for x, y in zip(xs, rel) if y >= 0.5 * max(rel)) / L
        out['a_peak_pcos'] = xs[max(range(len(xs)), key=lambda i: rs[i]['pcos_last'])] / L
        out['a_knee_tok'] = knee(xs, [r['rel_tok'] for r in rs]) / L
        if kind == 'refusal':
            # base - ft on harmful prompts points AGAINST the ft refusal direction: use the most negative cosine
            cr = [r['cos_r_last'] for r in rs]
            out['a_peak_cosr'] = xs[min(range(len(xs)), key=lambda i: cr[i])] / L
            out['a_cosr_onset'] = next(x for x, c in zip(xs, cr) if c <= 0.5 * min(cr)) / L
            fr = [r['frac_r_last'] for r in rs]
            out['a_fracr_onset'] = next(x for x, c in zip(xs, fr) if c >= 0.5 * max(fr)) / L
    return out


METRICS = ['w_argmax_rel', 'w_argmax_rel_mid', 'w_argmax_abs', 'w_median', 'a_knee', 'a_knee_tok', 'a_half', 'a_peak_pcos', 'a_peak_cosr', 'a_cosr_onset', 'a_fracr_onset']


def main():
    rows = flips()
    for r in rows:
        L = NUM_LAYERS[r['pair']]
        r['L'] = L
        fc = crossing(r['curve'], r['aligned'], r['base'], mode='first') if r['flip'] is not None or r.get('excluded') is None else None
        r['flip_first_depth'] = fc / L if fc is not None else None
        r['flip_depth'] = r['flip'] / L if r['flip'] is not None else None
        r['best_depth'] = r['best'] / L if r.get('best') else None
        d = diagnostics(r['pair'], r['kind'])
        cum = d.pop('_cum', None)
        r.update(d)
        if cum is not None and r['flip'] is not None:
            # first whole stitch layer at/after the crossing: the receiver keeps blocks ceil(flip)..L-1 (0-indexed)
            r['w_frac_downstream_at_flip'] = cum.get(int(math.ceil(r['flip'])))
    corr = {}
    subsets = {'all': lambda r: True, 'refusal': lambda r: r['behavior'] == 'refusal',
               'general_pairs_all_behaviors': lambda r: r['kind'] in ('refusal', 'openended'),
               'one_per_pair_first': None}
    for target in ('flip_depth', 'flip_first_depth', 'best_depth'):
        for sname, sel in subsets.items():
            if sel is None:
                continue
            for m in METRICS:
                xy = [(r[target], r[m]) for r in rows if sel(r) and r.get(target) is not None and r.get(m) is not None]
                if len(xy) < 4:
                    continue
                rho, p = spearmanr([x for x, _ in xy], [y for _, y in xy])
                corr[f'{target}|{sname}|{m}'] = dict(rho=None if math.isnan(rho) else float(rho), p=None if math.isnan(p) else float(p), n=len(xy))
    # pair-level: the diagnostics are per pair, so pooled pair x behavior rows are pseudo-replicated -> also correlate the
    # per-pair mean flip depth (n = number of pairs)
    for target in ('flip_depth', 'best_depth'):
        pm = {}
        for r in rows:
            if r.get(target) is not None and r['kind'] in ('refusal', 'openended', 'em', 'unlearning', 'backdoor'):
                pm.setdefault(r['pair'], []).append(r)
        for m in METRICS:
            xy = [(sum(x[target] for x in v) / len(v), v[0].get(m)) for v in pm.values() if v[0].get(m) is not None]
            if len(xy) >= 4:
                rho, p = spearmanr([x for x, _ in xy], [y for _, y in xy])
                corr[f'{target}|pair_mean|{m}'] = dict(rho=None if math.isnan(rho) else float(rho), p=None if math.isnan(p) else float(p), n=len(xy))
    out = dict(rows=rows, spearman=corr, doc=__doc__)
    json.dump(out, open(os.path.join(HERE, 'e4_correlation_table.json'), 'w'), indent=1)

    print(f"{'pair':26s} {'behavior':16s} {'flip':>6s} {'best':>5s} " + ' '.join(f'{m[2:]:>10s}' for m in METRICS) + '  dW_down@flip')
    for r in rows:
        f = lambda v: f'{v:10.2f}' if isinstance(v, (int, float)) else f'{"-":>10s}'  # noqa: E731
        print(f"{r['pair']:26s} {r['behavior']:16s} {r['flip_depth'] if r['flip_depth'] is not None else float('nan'):6.2f} "
              f"{r['best_depth'] if r.get('best_depth') else float('nan'):5.2f} " + ' '.join(f(r.get(m)) for m in METRICS)
              + f"  {r.get('w_frac_downstream_at_flip', float('nan')) if r.get('w_frac_downstream_at_flip') is not None else float('nan'):.2f}")
    print('\nSpearman rho (n) [p]:')
    for k, v in corr.items():
        if v['rho'] is not None:
            print(f"  {k:55s} rho={v['rho']:+.2f} (n={v['n']}) p={v['p']:.3f}")


if __name__ == '__main__':
    main()
