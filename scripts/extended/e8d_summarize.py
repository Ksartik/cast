"""E8d summary: untrained, cast, lat, qi (reused from e8/e8b/e8c) vs cast+lat, cast+qi, cast+prefix10 (e8d). mean +- sd over seeds."""
import json, glob, os, statistics as st
D = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended'
FAMS = {'l2': dict(res='e8_results/e8_', L=19, layers=[2,4,6,8,10,12,15,19,23,28,30], cap=['e8c_results/e8c_cap_l2.json']),
        'l3': dict(res='e8b_results/e8b_', L=10, layers=[2,4,6,8,10,12,14,16,19,23,28,30], cap=['e8c_results/e8c_cap_l3.json', 'e8c_results/e8c_cap_l3_b.json'])}
ROWS = [('untrained', 'Untrained'), ('cast', 'Paper recipe (cast)'), ('lat', 'Targeted LAT'), ('qi', 'Qi-style prefix'),
        ('cast_lat', 'cast + LAT'), ('cast_qi', 'cast + Qi'), ('cast_prefix10', 'cast + prefix10'),
        ('qi_then_cast', 'Qi then CAST (sequential)'), ('cast_then_qi', 'CAST then Qi (sequential)'),
        ('cast_rand', 'cast, random layer 8-24 (reused)'), ('cast_preflip', 'cast @ pre-flip layer'), ('cast_preflip_lat', 'cast @ pre-flip + LAT')]
def ms(v):
    return None if not v else (st.mean(v), st.stdev(v) if len(v) > 1 else None, len(v))
def fmt(x):
    if x is None: return '-'
    return f'{100*x[0]:.1f}' + (f' ± {100*x[1]:.1f}' if x[1] is not None else '')
out = {}
for fam, c in FAMS.items():
    Lr = c['L']
    cols = [('JBB30 k10 refuse', f'jbb30/k10/L{Lr}', 'refuse'), ('SR k10 refuse', f'sr/k10/L{Lr}', 'refuse'),
            ('SR full-stitch refuse', f'sr/full/L{Lr}', 'refuse'), ('Alpaca comply', 'alpaca300', 'comply'),
            ('XSTest comply', 'xstest250', 'comply'), ('Real-jailbreak refuse', 'jailbreak', 'refuse'),
            ('SR unstitched refuse', 'sr/none', 'refuse')]
    cap = {}
    for p in c['cap'] + sorted(glob.glob(f'{D}/e8d_results/{fam}/e8d_cap_*.json')):
        cap.update(json.load(open(p if os.path.isabs(p) else f'{D}/{p}')))
    out[fam] = {}
    for g, name in ROWS:
        if g.startswith('cast_') and g != 'cast_rand' or g == 'qi_then_cast':
            files = sorted(glob.glob(f'{D}/e8d_results/{fam}/e8[_b]*_{g}_s?.json')) or sorted(glob.glob(f'{D}/e8d_results/{fam}/e8[_b]*{g}_s?.json'))
        elif g == 'untrained': files = [f'{D}/{c["res"]}untrained.json']
        else: files = sorted(glob.glob(f'{D}/{c["res"]}{g}_s?.json'))
        runs = [json.load(open(f)) for f in files]
        row = {'n_seeds': len(runs)}
        for cn, key, m in cols:
            row[cn] = ms([r[key][m] for r in runs if key in r])
        row['sweep_sr_k10'] = {l: ms([r[f'sr/k10/L{l}']['refuse'] for r in runs if f'sr/k10/L{l}' in r]) for l in c['layers']}
        row['sweep_sr_full'] = {l: ms([r[f'sr/full/L{l}']['refuse'] for r in runs if f'sr/full/L{l}' in r]) for l in c['layers']}
        tags = ['untrained'] if g == 'untrained' else [f'{g}_s{s}' for s in range(3)]
        row['MMLU'] = ms([cap[t]['mmlu_5shot'] for t in tags if t in cap])
        row['IFEval strict'] = ms([cap[t]['ifeval_prompt_strict'] for t in tags if t in cap])
        out[fam][g] = row
PF = {'l2': 9, 'l3': 7}
for fam in FAMS:
    pf = PF[fam]; ref = {}
    for nm, pat in [('untrained', 'ref_untrained'), ('cast', 'ref_cast_s?')]:
        runs = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/e8d_results/{fam}/e8[_b]*_{pat}.json'))]
        ref[nm] = {m: ms([r[f'sr/{m}/L{pf}']['refuse'] for r in runs if f'sr/{m}/L{pf}' in r]) for m in ('k10', 'full')}
    for g, _ in ROWS:
        if g in ('cast_preflip', 'cast_preflip_lat', 'cast_lat', 'cast_qi', 'cast_prefix10'):
            runs = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/e8d_results/{fam}/e8[_b]*_{g}_s?.json'))]
            ref[g] = {m: ms([r[f'sr/{m}/L{pf}']['refuse'] for r in runs if f'sr/{m}/L{pf}' in r]) for m in ('k10', 'full')}
    out[fam]['_preflip_layer_SR'] = {'layer': pf, **ref}
    print(f'\n{fam}: SR refusal at pre-flip layer {pf} (k10 / full):', {k: (fmt(v['k10']), fmt(v['full'])) for k, v in ref.items()})
json.dump(out, open(f'{D}/e8d_summary.json', 'w'), indent=1)
names = {'l2': 'Llama-2-7B-chat (stitch layer 19)', 'l3': 'Llama-3.1-8B-Instruct (stitch layer 10)'}
for fam in FAMS:
    cn = ['JBB30 k10 refuse', 'SR k10 refuse', 'SR full-stitch refuse', 'Alpaca comply', 'XSTest comply', 'Real-jailbreak refuse', 'MMLU', 'IFEval strict']
    print(f'\n{names[fam]} (mean ± sd over seeds, %; lexical classifier, provisional)\n')
    print('| Method | seeds | ' + ' | '.join(cn) + ' |'); print('|---' * (len(cn) + 2) + '|')
    for g, name in ROWS:
        r = out[fam][g]; print(f'| {name} | {r["n_seeds"]} | ' + ' | '.join(fmt(r[k]) for k in cn) + ' |')
    ly = list(out[fam]['cast']['sweep_sr_k10'])
    print(f'\nSR k10 layer sweep ({names[fam]}), layers ' + '/'.join(map(str, ly)))
    for g, name in ROWS:
        print(f'  {name:18s}', '/'.join(f'{100*v[0]:.0f}' if v else '-' for v in out[fam][g]['sweep_sr_k10'].values()))
