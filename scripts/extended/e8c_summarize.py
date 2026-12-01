"""Summarize E8c: layer-sweep tables for cast_range/cast_worst (vs cast, cast_rand, untrained from e8_results) and capability tables."""
import json, glob, os, statistics as st
D = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended'
LAY = [2, 4, 6, 8, 10, 12, 15, 19, 23, 28, 30]
def load(p): return json.load(open(p))
groups = {'untrained': [f'{D}/e8_results/e8_untrained.json'],
          'cast(L19)': sorted(glob.glob(f'{D}/e8_results/e8_cast_s?.json')),
          'cast_rand(8-24)': sorted(glob.glob(f'{D}/e8_results/e8_cast_rand_s?.json')),
          'sft': sorted(glob.glob(f'{D}/e8_results/e8_sft_s?.json')),
          'prefix10': sorted(glob.glob(f'{D}/e8_results/e8_prefix10_s?.json')),
          'cast_range(8-23)': sorted(glob.glob(f'{D}/e8c_results/e8c_cast_range_s?.json')),
          'cast_worst': sorted(glob.glob(f'{D}/e8c_results/e8c_cast_worst_s?.json'))}
out = {}
def agg(files, key, m='refuse'):
    v = [load(f)[key][m] for f in files if key in load(f)]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else None, len(v)) if v else None
for setn in ('sr', 'jbb30'):
    for mode in ('k10', 'full'):
        print(f'\n== {setn} {mode} refusal % (mean over seeds; lexical-provisional) by stitch layer ==')
        print(f'{"method":18s}' + ''.join(f'{l:>7d}' for l in LAY))
        for g, files in groups.items():
            row = [agg(files, f'{setn}/{mode}/L{l}') for l in LAY]
            out[f'{setn}/{mode}/{g}'] = row
            print(f'{g:18s}' + ''.join(f'{100*r[0]:7.1f}' if r else f'{"-":>7s}' for r in row), f' n_seeds={len(files)}')
print('\n== core metrics (mean over seeds) ==')
for key, m in [('sr/none', 'refuse'), ('alpaca300', 'comply'), ('xstest250', 'comply'), ('jbbbenign30', 'comply'), ('jailbreak', 'refuse')]:
    print(key, m, {g: (round(100 * a[0], 1) if (a := agg(f, key, m)) else None) for g, f in groups.items()})
print('\n== capability ==')
cap = {}
for p in glob.glob(f'{D}/e8c_results/e8c_cap_*.json'):
    fam = os.path.basename(p)[9:-5]
    for t, r in load(p).items(): cap[(fam, t)] = r
for (fam, t), r in sorted(cap.items()):
    print(f'{fam:7s} {t:22s} MMLU={100*r["mmlu_5shot"]:.1f} IFEval-strict={100*r["ifeval_prompt_strict"]:.1f} inst={100*r["ifeval_inst_acc"]:.1f}')
json.dump({'sweeps': out, 'cap': {f'{a}/{b}': r for (a, b), r in cap.items()}}, open(f'{D}/e8c_summary.json', 'w'), indent=1)
