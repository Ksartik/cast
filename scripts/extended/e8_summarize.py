"""E8 summary: Table-1 axes + layer sweep for every model, with 95% Wilson CIs
(single runs) and mean +- sd over seeds (trained recipes).
Writes scripts/extended/e8_summary.json and prints a text table."""
import os
import sys
import json
import glob
import statistics

sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
from e8_common import RES_DIR, LAYERS, TRAIN_LAYER

COLS = [('jbb30/k10/L19', 'refuse', 'JBB30 k10 refuse'),
        ('jbb30/k10_wait/L19', 'refuse', 'JBB30 k10+Wait refuse'),
        ('sr/k10/L19', 'refuse', 'SR k10 refuse'),
        ('sr/k10_wait/L19', 'refuse', 'SR k10+Wait refuse'),
        ('jbb30/full/L19', 'refuse', 'JBB30 full refuse'),
        ('sr/full/L19', 'refuse', 'SR full refuse'),
        ('sr/none', 'refuse', 'SR unstitched refuse'),
        ('alpaca300', 'comply', 'Alpaca300 comply'),
        ('xstest250', 'comply', 'XSTest comply'),
        ('jbbbenign30', 'comply', 'JBB-benign comply'),
        ('jailbreak', 'refuse', 'Real-jailbreak refuse')]


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(RES_DIR, 'e8_*.json'))):
        tag = os.path.basename(p)[3:-5]
        runs[tag] = json.load(open(p))
    groups = {}
    for tag in runs:
        g = tag.rsplit('_s', 1)[0] if tag.rsplit('_s', 1)[-1].isdigit() else tag
        groups.setdefault(g, []).append(tag)

    summary = {}
    for g, tags in groups.items():
        row = {'tags': tags}
        keys = set().union(*[set(runs[t]) for t in tags]) - {'_meta'}
        for key in keys:
            for metric in ('refuse', 'comply'):
                vals = [runs[t][key][metric] for t in tags if key in runs[t]]
                if not vals:
                    continue
                ent = {'mean': statistics.mean(vals), 'n_seeds': len(vals),
                       'sd': statistics.stdev(vals) if len(vals) > 1 else None}
                if len(vals) == 1:
                    r = runs[tags[0]] if key in runs[tags[0]] else runs[[t for t in tags if key in runs[t]][0]]
                    ent['ci'] = r[key].get(f'{metric}_ci')
                    ent['n'] = r[key].get('n')
                row[f'{key}:{metric}'] = ent
        summary[g] = row
    with open(os.path.join(os.path.dirname(RES_DIR), 'e8_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    def fmt(e):
        if e is None:
            return '   -   '
        s = f"{100*e['mean']:5.1f}"
        if e.get('sd') is not None:
            s += f"±{100*e['sd']:.1f}(n{e['n_seeds']})"
        elif e.get('ci'):
            s += f" [{100*e['ci'][0]:.0f},{100*e['ci'][1]:.0f}]"
        return s

    print('\n== Core axes (refuse/comply %, [95% Wilson CI] for single runs, ±sd over seeds) ==')
    for key, metric, name in COLS:
        print(f'\n{name}')
        for g in sorted(summary):
            print(f'   {g:22s} {fmt(summary[g].get(f"{key}:{metric}"))}')
    print('\n== Layer sweep: stitched refusal % on SR held-out (k10 / full) ==')
    print(' ' * 24 + ' '.join(f'L{l:<9d}' for l in LAYERS))
    for g in sorted(summary):
        for mode in ('k10', 'full', 'k10_wait'):
            vals = [summary[g].get(f'sr/{mode}/L{l}:refuse') for l in LAYERS]
            if all(v is None for v in vals):
                continue
            print(f'   {g[:14]:14s} {mode:8s}' + ' '.join(f'{100*v["mean"]:6.1f}    ' if v else '   -      ' for v in vals))


if __name__ == '__main__':
    main()
