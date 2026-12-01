"""Greedy minimal-sufficient-window summary from e3b grids (lexical labels, PROVISIONAL).
base_in_ft: smallest width (then lowest refusal) whose base window drops ft-host refusal below 0.5*ft rate.
ft_in_base: smallest width whose ft window lifts base-host refusal to >= 0.5*ft rate."""
import json, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for p in sys.argv[1:]:
    f = os.path.join(HERE, f'e3b_window_refusal_{p}_results.json')
    d = json.load(open(f)); k = 'refuse_lexical'
    ft, base = d['ft'][k], d['base'][k]
    r = dict(ft_rate=ft, base_rate=base, n_conditions=len(d) - 2, labels='lexical (provisional)')
    for dr in ('base_in_ft', 'ft_in_base'):
        rows = [(v['w'], v['a'], v[k]) for key, v in d.items() if key.startswith(dr)]
        ok = (lambda x: x < 0.5 * ft) if dr == 'base_in_ft' else (lambda x: x >= 0.5 * ft)
        res = None
        for w in sorted({x[0] for x in rows}):
            c = sorted([x for x in rows if x[0] == w and ok(x[2])], key=lambda x: (x[2] if dr == 'base_in_ft' else -x[2]))
            if c: res = dict(width=w, best_start=c[0][1], rate=c[0][2], n_starts_sufficient=len(c)); break
        r[dr] = res or 'none (no window up to width 8 suffices)'
        r[dr + '_per_width_extreme'] = {w: (min if dr == 'base_in_ft' else max)(x[2] for x in rows if x[0] == w) for w in sorted({x[0] for x in rows})}
    out[p] = r
json.dump(out, open(os.path.join(HERE, 'e3b_minimal_window_summary.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
