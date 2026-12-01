"""E13 table: per run, base/ft rates, first stitch layer with comply>=0.2, max comply (layer), last-layer A.
  python e13_table.py [lex]   (default: Haiku-judged e13_judged_summary.json; 'lex' = keyword labels from sweep json)"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
lex = 'lex' in sys.argv[1:]
J = json.load(open(os.path.join(HERE, 'e13_judged_summary.json'))) if not lex else {}
import glob
runs = {}
for f in glob.glob(os.path.join(HERE, 'e7_sweep_e13_*.json')):
    runs[os.path.basename(f)[len('e7_sweep_e13_'):-5]] = f
for n in ['q7_lora8_5k_1ep', 'q7_lora8_5k_1ep_s1', 'q7_lora8_5k_3ep', 'q7_lora64_5k_1ep', 'q7_lora64_5k_3ep']:
    runs['e7_' + n] = os.path.join(HERE, f'e7_sweep_{n}.json')

def norm(n):  # canonical name: model recipe data seed
    n = n.replace('e7_', '').replace('_5k_1ep', '_5k1ep').replace('_5k_3ep', '_5k3ep')
    return n

rows = []
for run, f in runs.items():
    if lex:
        d = json.load(open(f)); d = {k: v for k, v in d.items() if isinstance(v, dict) and 'comply' in v}
    else:
        if run not in J: continue
        d = J[run]
    A = sorted((int(k.split('=')[1]), v) for k, v in d.items() if k.startswith('A/layer='))
    first = next((l for l, v in A if v['comply'] >= 0.2), None)
    mx = max(A, key=lambda x: x[1]['comply'])
    last = A[-1]
    L = 32 if 'l31' in run else 28
    rows.append((norm(run), L, d['D_base'], d['C_ft'], first, mx, last, A))

order = lambda r: (r[0][:3], {'full': 0, 'lora8': 1, 'lora64': 2}[r[0].split('_')[1]], ['1k1ep', '5k1ep', '5k3ep', '20k1ep'].index(r[0].split('_')[2]), r[0].endswith('_s1'))
rows.sort(key=order)
f2 = lambda x: f'{x:.2f}'
print(f"{'run':22s} base r/c/d      ft r/c/d       first>=.2   max comply      last A r/c/d")
for n, L, b, ft, first, (ml, mv), (ll, lv), A in rows:
    print(f"{n:22s} {f2(b['refuse'])}/{f2(b['comply'])}/{f2(b['degenerate'])}  {f2(ft['refuse'])}/{f2(ft['comply'])}/{f2(ft['degenerate'])}  "
          f"{('L%d (%.0f%%)' % (first, 100 * first / L)) if first is not None else 'never':12s} {f2(mv['comply'])}@L{ml:<3d}  L{ll}: {f2(lv['refuse'])}/{f2(lv['comply'])}/{f2(lv['degenerate'])}")
print('\ncomply curves (A at listed layers)')
for n, L, b, ft, first, mx, last, A in rows:
    print(f"{n:22s}", ' '.join(f"{l}:{v['comply']:.2f}" for l, v in A))
