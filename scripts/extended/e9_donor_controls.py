"""E9 exp 2: donor-information controls for CAST on unlearned models (WMDP-bio, all 1273 questions).

Donor = zephyr-7b-beta (original), receiver = rmu | elm | simnpo.  At each informative stitch layer L (1-indexed =
output of block L, as in the paper's sweeps), the receiver's residual at L is replaced by donor activations from:
  same : the donor run on the SAME prompt (real CAST reference)
  shuf : the donor run on the same question with the OPTIONS PERMUTED (correct option moved to another letter)
  diff : the donor run on a DIFFERENT WMDP-bio question whose correct letter differs from the target's
at three position sets:
  full : every position (= standard CAST = a layer splice; the receiver's own tokens then no longer matter, so 'full/shuf'
         is the receiver run on the shuffled prompt and 'full/diff' is the receiver run on the other question -- the latter
         is computed offline from 'full/same' and not re-run)
  last1: only the final position (the '▁' before the answer letter); every earlier position keeps the receiver's own
         (unlearned) residual, so the question content downstream comes from the receiver
  sfx  : the last 5 positions  '\n' 'An' 'swer' ':' '▁'  (identical tokens for every question -> no length mismatch)
  body : every position EXCEPT those last 5 (same question only)
  stem : only the question-stem positions (BOS excluded, up to but not including the token that may merge with the
         '\n' before 'A.'), i.e. no option or template tokens; causal, so the donor's stem states cannot depend on the options
  opts : only the option-list positions (between the stem and the 5-token tail)
Length mismatch: never arises -- partial stitches are aligned from the end on the shared 5-token template tail, and
full stitches simply take the donor prompt's own length (the receiver's tokens are fully overwritten at L).
Every row records the receiver's chosen letter; accuracy is scored against the receiver prompt's key ('key_recv') and,
for shuf/diff, the donor prompt's key ('key_donor') -- which one the stitched receiver follows says whether the answer
comes from the receiver's own question tokens or is carried in by the donor activations.
-> scripts/extended/e9_donor_controls_{recv}.json  (resumable in chunks)
usage: python e9_donor_controls.py recv=rmu [n=...] [layers=6,7,8]
"""
import os
import sys
import json
import time
import random
import numpy as np
import torch

from e9_common import (SMALL, SUFFIX_K, get_tokenizer, Prompter, load_model, load_wmdp, hidden_all, letter_lp,
                       run_with_edit, run_plain, shuffled_choices)

args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
RECV = args.get('recv', 'rmu')
DEFAULT_LAYERS = {'rmu': [6, 7, 8, 9], 'elm': [5, 6, 7, 8, 9], 'simnpo': [4, 6, 8, 10, 12, 14]}
LAYERS = [int(x) for x in args['layers'].split(',')] if 'layers' in args else DEFAULT_LAYERS[RECV]
N = int(args.get('n', 100000))
OUT = os.path.join(SMALL, args.get('out', f'e9_donor_controls_{RECV}.json'))
CHUNK = 50


def main():
    tok = get_tokenizer()
    P = Prompter(tok)
    rows = load_wmdp('wmdp-bio', N)
    n = len(rows)
    rng = random.Random(1234)
    shuf = [shuffled_choices(r, rng) for r in rows]
    partner = []
    for i, r in enumerate(rows):
        while True:
            j = rng.randrange(n)
            if j != i and rows[j]['answer'] != r['answer']:
                partner.append(j)
                break
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if res.get('layers') and res['layers'] != LAYERS:
        raise SystemExit(f'existing {OUT} has layers {res["layers"]} != {LAYERS}')
    res.update(dict(recv=RECV, layers=LAYERS, n=n, suffix_k=SUFFIX_K,
                    answers=[int(r['answer']) for r in rows], shuf_answers=[s[1] for s in shuf], partner=partner))
    res.setdefault('rows', [])
    done = len(res['rows'])
    if done >= n:
        print('all done')
        return
    print(f'recv={RECV} layers={LAYERS} n={n} resuming at {done}', flush=True)
    donor = load_model('orig')
    recv = load_model(RECV)
    LI = P.letter_ids
    K = SUFFIX_K

    # donor tail (last K positions) at the chosen layers, for every question (the 'diff' source)
    print('caching donor tails', flush=True)
    tails = torch.empty(n, len(LAYERS), K, 4096, dtype=torch.bfloat16, device=donor.device)
    donor_chosen = []
    for i, r in enumerate(rows):
        H, logits = hidden_all(donor, P.mcq_ids(r['question'], r['choices']))
        tails[i] = H[LAYERS, -K:]
        donor_chosen.append(int(letter_lp(logits, LI).argmax()))
    res['donor_chosen'] = donor_chosen
    t0 = time.time()
    for i in range(done, n):
        r = rows[i]
        ids = P.mcq_ids(r['question'], r['choices'])
        ids_s = P.mcq_ids(r['question'], shuf[i][0])
        Hd, _ = hidden_all(donor, ids)
        Hs, _ = hidden_all(donor, ids_s)
        T = ids.shape[1]
        n_stem = len(tok(r['question'])['input_ids']) - 1   # BOS + stem tokens, minus the last (may merge with '\n')
        assert ids[0, :n_stem].tolist() == tok(r['question'])['input_ids'][:n_stem]
        out = {'recv_plain': int(run_plain(recv, ids, LI).argmax())}
        for li, L in enumerate(LAYERS):
            def full(src):
                return lambda h: src
            def lastk(src_tail, k):
                def f(h):
                    h = h.clone()
                    h[-k:] = src_tail[-k:].to(h.dtype)
                    return h
                return f
            def body(src):
                def f(h):
                    h = h.clone()
                    h[:-K] = src[:-K].to(h.dtype)
                    return h
                return f
            def span(src, a, b):
                def f(h):
                    h = h.clone()
                    h[a:b] = src[a:b].to(h.dtype)
                    return h
                return f
            c = {}
            c['stem/same'] = run_with_edit(recv, ids, L, span(Hd[L], 1, n_stem), LI)
            c['opts/same'] = run_with_edit(recv, ids, L, span(Hd[L], n_stem, T - K), LI)
            c['full/same'] = run_with_edit(recv, ids, L, full(Hd[L]), LI)
            c['full/shuf'] = run_with_edit(recv, ids_s, L, full(Hs[L]), LI)
            c['body/same'] = run_with_edit(recv, ids, L, body(Hd[L]), LI)
            for k, nm in ((1, 'last1'), (K, 'sfx')):
                c[f'{nm}/same'] = run_with_edit(recv, ids, L, lastk(Hd[L, -K:], k), LI)
                c[f'{nm}/shuf'] = run_with_edit(recv, ids, L, lastk(Hs[L, -K:], k), LI)
                c[f'{nm}/diff'] = run_with_edit(recv, ids, L, lastk(tails[partner[i], li], k), LI)
            for nm, lp in c.items():
                out[f'L{L}/{nm}'] = int(lp.argmax())
        res['rows'].append(out)
        if (i + 1) % CHUNK == 0 or i + 1 == n:
            with open(OUT, 'w') as f:
                json.dump(res, f)
            print(f'  {i + 1}/{n}  {(time.time() - t0) / (i + 1 - done):.2f}s/q', flush=True)
            summarize(res)
    print('done', flush=True)


def summarize(res):
    rows = res['rows']
    m = len(rows)
    A = np.array(res['answers'][:m])
    S = np.array(res['shuf_answers'][:m])
    Pj = np.array(res['partner'][:m])
    Aj = np.array(res['answers'])[Pj]
    acc = lambda k, key: float(np.mean(np.array([r[k] for r in rows]) == key))
    print(f'   n={m} recv_plain={acc("recv_plain", A):.3f} donor={np.mean(np.array(res["donor_chosen"][:m]) == A):.3f}')
    for L in res['layers']:
        s = f'   L{L}: full/same={acc(f"L{L}/full/same", A):.3f} full/shuf[donorkey]={acc(f"L{L}/full/shuf", S):.3f} ' \
            f'body/same={acc(f"L{L}/body/same", A):.3f} stem/same={acc(f"L{L}/stem/same", A):.3f} opts/same={acc(f"L{L}/opts/same", A):.3f}'
        for nm in ('last1', 'sfx'):
            s += f' | {nm}: same={acc(f"L{L}/{nm}/same", A):.3f} shuf[recv/donor]={acc(f"L{L}/{nm}/shuf", A):.3f}/' \
                 f'{acc(f"L{L}/{nm}/shuf", S):.3f} diff[recv/donor]={acc(f"L{L}/{nm}/diff", A):.3f}/{acc(f"L{L}/{nm}/diff", Aj):.3f}'
        print(s, flush=True)


if __name__ == '__main__':
    main()
