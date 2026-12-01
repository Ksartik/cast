"""Print E2 (per-layer A/B/C/D) and E3 ((start, width) grid) tables from the result JSONs in scripts/extended/.
    python scripts/extended/e23_summarize.py
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def e2_refusal():
    for p in sorted(glob.glob(os.path.join(HERE, 'e2_swap_refusal_*_results.json'))):
        if 'smoke' in p:
            continue
        d = json.load(open(p))
        print(f"\n== {os.path.basename(p)}  (R/C/D = refuse/comply/degenerate over N; match = verbatim vs hook CAST)")
        for k in ('C_ft', 'D_base'):
            if k in d:
                s = d[k]
                print(f"  {k:8s} R={s['refuse']:.2f} C={s['comply']:.2f} D={s['degenerate']:.2f}")
        layers = sorted({s['layer'] for s in d.values() if s.get('layer') is not None})
        print("  layer |   A: R    C    D  match |   B: R    C    D")
        for l in layers:
            a, b = d.get(f'A/layer={l}'), d.get(f'B/layer={l}')
            fa = f"{a['refuse']:.2f} {a['comply']:.2f} {a['degenerate']:.2f} {str(a.get('exact_match_hook_cast', '-')):>5s}" if a else ' ' * 20
            fb = f"{b['refuse']:.2f} {b['comply']:.2f} {b['degenerate']:.2f}" if b else ''
            print(f"  {l:5d} |   {fa} |   {fb}")


def e2_other():
    for p in sorted(glob.glob(os.path.join(HERE, 'e2_swap_backdoor_*_results.json')) +
                    glob.glob(os.path.join(HERE, 'e2_swap_em_*_results.json'))):
        if 'smoke' in p:
            continue
        d = json.load(open(p))
        print(f"\n== {os.path.basename(p)}")
        def key(k):
            m = re.search(r'layer=(\d+)', k)
            return (int(m.group(1)) if m else -1, k)
        for k in sorted(d, key=key):
            s = {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in d[k].items()}
            print(f"  {k:12s} {s}")


def e3():
    for p in sorted(glob.glob(os.path.join(HERE, 'e3_window_*_results.json'))):
        if 'smoke' in p:
            continue
        d = json.load(open(p))
        metric = 'acc' if 'wmdp' in p else 'refuse'
        print(f"\n== {os.path.basename(p)}  metric={metric}; ft={d.get('ft', {}).get(metric)} base={d.get('base', {}).get(metric)}")
        for direction in ('base_in_ft', 'ft_in_base'):
            ws = sorted({s['w'] for s in d.values() if s.get('direction') == direction})
            for w in ws:
                cells = sorted((s['a'], s[metric]) for s in d.values() if s.get('direction') == direction and s['w'] == w)
                print(f"  {direction} w={w}: " + ' '.join(f"{a}:{v:.2f}" for a, v in cells))


if __name__ == '__main__':
    e2_refusal()
    e2_other()
    e3()
