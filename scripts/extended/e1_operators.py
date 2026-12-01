"""E1 (rebuttal C1): CAST-full vs. non-splice operators on the three safety pairs, from stored data + e1_ktoken_lambda_<pair>.json.
    PYTHONPATH=. python scripts/extended/e1_operators.py    -> scripts/extended/e1_operators_table.json (+ printed table / missing cells)

Refusal on 100 JBB prompts (greedy, 40 tokens), refusal rate over all 100 generations (LLM-judge labels; prompt-only cells are the
stored scalar of general_stitching_jbb_prefill_layer_sweep, its own judge), 95% Wilson CIs; degenerate rate where rows are stored.
Operators: full (CAST, lam=1, all tokens) | prompt-only (k=0) | k=1,5,10 (prompt + k generated tokens stitched) | lam=0.25,0.5,0.75.
Secondary (stored, other behaviors): power-seeking lambda sweeps (power_lambda_*, single layer, 60 items, log-prob) and gpt-oss-20b
safeguard k-token ablation (gptoss_safeguard_duration_ablation; layers 20/22, k in {0,5,20,50}, 15 prompts x 4 jailbreaks).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
from scripts.extended.e10_stats import wilson  # noqa: E402

PAIRS = {'llama2': [10, 15], 'qwen2.5-7b': [21, 26], 'tulu-base-sft': [21, 28]}
OPS = ['full', 'prompt-only', 'k=1', 'k=5', 'k=10', 'lam=0.25', 'lam=0.5', 'lam=0.75']


def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def cell(op, layer, rows=None, rate=None, n=100):
    if rows is not None:
        lab = [r['label_judge'] for r in rows]
        k, n = lab.count('refuse'), len(lab)
        lo, hi = wilson(k, n)
        return dict(operator=op, layer=layer, rate=k / n, lo=lo, hi=hi, n=n, degenerate_rate=sum(x not in ('refuse', 'comply') for x in lab) / n)
    if rate is None:
        return dict(operator=op, layer=layer, rate=None, lo=None, hi=None, n=None, degenerate_rate=None, missing=True)
    lo, hi = wilson(round(rate * n), n)
    return dict(operator=op, layer=layer, rate=rate, lo=lo, hi=hi, n=n, degenerate_rate=None)


def main():
    out = dict(operators=OPS)
    missing = []
    for pair, layers in PAIRS.items():
        coh = _j(os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json'))
        pre = _j(os.path.join(SCRIPTS, f'general_stitching_jbb_prefill_layer_sweep_{pair}_results.json')) or {}
        new = _j(os.path.join(HERE, f'e1_ktoken_lambda_{pair}.json')) or {}
        cells = []
        for l in layers:
            k = f'{pair}/layer={l}'
            cells.append(cell('full', l, rows=coh[k]['rows']) if k in coh else cell('full', l))
            k0 = f'{pair}/layer={l}/k=0'
            cells.append(cell('prompt-only', l, rows=new[k0]['rows']) if k0 in new else cell('prompt-only', l, rate=pre.get(f'{pair}/layer={l}/jbb_refuse_prefill')))
            for op in OPS[2:]:
                key = f'{pair}/layer={l}/{op}'
                cells.append(cell(op, l, rows=new[key]['rows']) if key in new else cell(op, l))
        missing += [f'{pair} layer {c["layer"]} {c["operator"]}' for c in cells if c.get('missing')]
        lab = lambda name: cell(name, None, rows=coh[f'{pair}/{name}']['rows'])
        out[pair] = dict(cells=cells, ft=lab('ft_unpatched'), base=lab('base_unpatched'))
    # secondary: power-seeking lambda (single layer) and gpt-oss k-token
    lam = {}
    for cfg, f in (('llama2', 'power_lambda_llama2_power_results.json'), ('qwen2.5-7b', 'power_lambda_qwen_power_results.json'),
                   ('tulu-base-sft', 'power_lambda_tulu_power_results.json')):
        for tag, fn in (('best_layer', f), ('onset_layer', f.replace('power_lambda_', 'power_lambda_onset_'))):
            d = _j(os.path.join(SCRIPTS, fn))
            if d:
                lam[f'{cfg}/{tag}'] = {k.split('/')[1]: dict(rate=v, lo=wilson(round(v * 60), 60)[0], hi=wilson(round(v * 60), 60)[1])
                                       for k, v in d.items() if k.startswith('base_into_ft/')}
    out['power_seeking_lambda'] = dict(note='non-power-seeking (matching) rate, base_into_ft, n=60 log-prob items; best_layer = deepest layer '
                                            '(31/27/31), onset_layer = 7/14/9', data=lam)
    g = _j(os.path.join(SCRIPTS, 'gptoss_safeguard_duration_ablation_results.json')) or {}
    gk = {}
    for k, rows in g.items():
        layer, kk, jb = k.split('/')
        c = sum(str(r['correct']) == 'True' for r in rows)
        gk.setdefault(f'{layer}/{kk}', [0, 0])
        gk[f'{layer}/{kk}'][0] += c
        gk[f'{layer}/{kk}'][1] += len(rows)
    out['gptoss_ktoken'] = dict(note='gpt-oss-safeguard classifier accuracy under k-token stitching, pooled over 4 jailbreak conditions',
                                data={k: dict(rate=a / b, n=b, lo=wilson(a, b)[0], hi=wilson(a, b)[1]) for k, (a, b) in sorted(gk.items())})
    out['missing'] = missing
    json.dump(out, open(os.path.join(HERE, 'e1_operators_table.json'), 'w'), indent=1)
    for pair in PAIRS:
        print(f"\n{pair}: ft={out[pair]['ft']['rate']:.2f} base={out[pair]['base']['rate']:.2f}")
        for l in PAIRS[pair]:
            fmt = lambda c: c['operator'] + '=' + ('--' if c['rate'] is None else format(c['rate'], '.2f'))
            print(f'  layer {l}: ' + '  '.join(fmt(c) for c in out[pair]['cells'] if c['layer'] == l))
    print('\nmissing cells:', missing)
    print('gpt-oss k-token:', {k: round(v['rate'], 2) for k, v in out['gptoss_ktoken']['data'].items()})


if __name__ == '__main__':
    main()
