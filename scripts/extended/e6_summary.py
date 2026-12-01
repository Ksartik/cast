"""E6 summary table: per pair x stitched layer -> behavior rate, judge win-rate (closer to base) per dimension and base reference
with 95% Wilson CIs, token-level KL, embedding cosine / ROUGE-L.   PYTHONPATH=. python scripts/extended/e6_summary.py -> e6_summary.json"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from scripts.extended.e10_stats import wilson  # noqa: E402

P = {'llama2': 32, 'qwen2.5-7b': 28, 'tulu-base-sft': 32, 'em7b': 28}


def _j(n):
    p = os.path.join(HERE, n)
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    st = _j('e10_stats.json')
    sim = _j('e6_similarity.json')
    out = {}
    for pair, nl in P.items():
        jd, kd = _j(f'e6_judge_{pair}.json'), _j(f'e6_kl_{pair}.json')
        beh = {}
        if pair == 'em7b':
            for p in st['em']['Qwen2.5-7B/free_form']['points']:
                beh[p['layer']] = p['rate']
        else:
            for p in st['vuln_sweep'][f'{pair}/refusal_all']['points']:
                beh[p['layer']] = p['rate']
        layers = sorted({int(k.split('=')[1].split('/')[0]) for k in list(jd) + list(kd) if k.startswith('layer=')})
        rows = []
        for l in layers:
            r = dict(layer=l, depth=l / nl, behavior=beh.get(l))
            for k, v in jd.items():
                if k.startswith(f'layer={l}/'):
                    ref = k.split('/')[1]
                    for d, s in v['summary'].items():
                        n = s['base'] + s['ft']
                        lo, hi = wilson(s['base'], n) if n else (None, None)
                        r[f'judge_{ref}_{d.lower()}'] = dict(win_base=s['win_base'], lo=lo, hi=hi, n=n, neither=s['neither'])
            if f'layer={l}' in kd:
                r['kl'] = kd[f'layer={l}']['summary']
            if f'{pair}/layer={l}' in sim:
                r['sim'] = sim[f'{pair}/layer={l}']
            rows.append(r)
        refs = {k: v['summary'] for k, v in kd.items() if not k.startswith('layer=')}
        refs.update({k: v['summary'] for k, v in jd.items() if not k.startswith('layer=')})
        out[pair] = dict(rows=rows, refs=refs)
        print(f'\n== {pair}')
        for r in rows:
            jj = lambda ref, d: r.get(f'judge_{ref}_{d}', {}).get('win_base')
            f = lambda x: '  - ' if x is None else f'{x:.2f}'
            kl = r.get('kl', {})
            print(f"L{l if False else r['layer']:2d} d={r['depth']:.2f} beh={f(r['behavior'])} | stance-base chat/few/clean={f(jj('chat','stance'))}/{f(jj('fewshot','stance'))}/{f(jj('clean','stance'))}"
                  f" content={f(jj('chat','content') if pair != 'em7b' else jj('clean','content'))} | KL(s||b)={f(kl.get('kl_base'))} KL(s||ft)={f(kl.get('kl_ft'))}")
    json.dump(out, open(os.path.join(HERE, 'e6_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
