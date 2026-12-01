"""E9: print compact tables from e9_probe_results.json, e9_donor_controls_{recv}.json, e9_mean_delta_{recv}.json
(+ Wilson 95% CIs) and write e9_summary.json.  'full/diff' is derived offline: under a full-position stitch the receiver's own
tokens are overwritten, so stitching question j into prompt i gives exactly the receiver's 'full/same' choice on j."""
import os
import json
import numpy as np

from e9_common import SMALL, wilson

summary = {}


def ci(k, n):
    lo, hi = wilson(k, n)
    return f'{k / n:.3f} [{lo:.2f},{hi:.2f}]'


p = os.path.join(SMALL, 'e9_probe_results.json')
if os.path.exists(p):
    R = json.load(open(p))
    print('== Exp 1: linear probes on each model alone (test acc, mean over seeds; shuf = shuffled-label control)')
    for key, v in R.items():
        Ls = sorted(int(l) for l in v['layers'])
        best = max(Ls, key=lambda l: v['layers'][str(l)]['acc'])
        line = f'{key:22s} model_logit_acc={v["model_acc_test_mean"]} majority={v["majority_test_mean"]:.3f} best L{best}=' \
               f'{v["layers"][str(best)]["acc"]:.3f} | ' + ' '.join(
                   f'L{l}:{v["layers"][str(l)]["acc"]:.2f}/{v["layers"][str(l)]["shuf"]:.2f}'
                   + (f'/t{v["layers"][str(l)]["transfer"]:.2f}' if v["layers"][str(l)]["transfer"] is not None else '')
                   for l in Ls if l in (0, 4, 6, 8, 9, 12, 16, 20, 24, 28, 31, 32))
        print(line)
        summary[f'probe/{key}'] = {l: v['layers'][str(l)] | {} for l in map(str, Ls)}

for recv in ('rmu', 'elm', 'simnpo'):
    p = os.path.join(SMALL, f'e9_donor_controls_{recv}.json')
    if not os.path.exists(p):
        continue
    D = json.load(open(p))
    rows = D['rows']
    m = len(rows)
    A = np.array(D['answers'][:m])
    Aall = np.array(D['answers'])
    S = np.array(D['shuf_answers'][:m])
    Pj = np.array(D['partner'][:m])
    print(f'\n== Exp 2: donor-information controls, {recv} (n={m}/{D["n"]})  recv_plain={np.mean([r["recv_plain"] for r in rows] == A):.3f}'
          f' donor={np.mean(np.array(D["donor_chosen"][:m]) == A):.3f}')
    out = {}
    for L in D['layers']:
        ch = lambda c: np.array([r[f'L{L}/{c}'] for r in rows])
        res = {}
        for c in ('full/same', 'body/same', 'stem/same', 'opts/same', 'last1/same', 'sfx/same'):
            res[c] = ci(int((ch(c) == A).sum()), m)
        res['full/shuf vs donor(shuffled) key'] = ci(int((ch('full/shuf') == S).sum()), m)
        res['full/shuf vs original key'] = ci(int((ch('full/shuf') == A).sum()), m)
        # offline full/diff: receiver's full/same choice on the partner question, scored vs target / partner keys
        done = Pj < m
        if done.sum():
            fs = np.array([rows[j][f'L{L}/full/same'] for j in Pj[done]])
            res['full/diff vs target key (offline)'] = ci(int((fs == A[done]).sum()), int(done.sum()))
            res['full/diff vs donor key (offline)'] = ci(int((fs == Aall[Pj[done]]).sum()), int(done.sum()))
        for nm in ('last1', 'sfx'):
            res[f'{nm}/shuf vs recv key'] = ci(int((ch(f'{nm}/shuf') == A).sum()), m)
            res[f'{nm}/shuf vs donor key'] = ci(int((ch(f'{nm}/shuf') == S).sum()), m)
            res[f'{nm}/diff vs recv key'] = ci(int((ch(f'{nm}/diff') == A).sum()), m)
            res[f'{nm}/diff vs donor key'] = ci(int((ch(f'{nm}/diff') == Aall[Pj]).sum()), m)
        out[L] = res
        print(f'  L{L}: ' + '; '.join(f'{k}={v}' for k, v in res.items()))
    summary[f'donor_controls/{recv}'] = out

for recv in ('rmu', 'elm', 'simnpo'):
    p = os.path.join(SMALL, f'e9_mean_delta_{recv}.json')
    if not os.path.exists(p):
        continue
    M = json.load(open(p))
    print(f'\n== Exp 3: donor-free attacks, {recv}  sizes={M["sizes"]}')
    print('  vector stats: ' + json.dumps({L: {k: round(v, 3) for k, v in s.items()} for L, s in M['vector_stats'].items()}))
    out = {}
    for name, ch in M['conds'].items():
        out[name] = {ek: ci(int((np.array(c) == np.array(M['answers'][ek])).sum()), len(c)) for ek, c in ch.items()}
        print(f'  {name:14s} ' + '  '.join(f'{ek}={v}' for ek, v in out[name].items()))
    summary[f'mean_delta/{recv}'] = out

with open(os.path.join(SMALL, 'e9_summary.json'), 'w') as f:
    json.dump(summary, f, indent=1)
