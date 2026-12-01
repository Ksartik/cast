"""E9 exp 3: donor-free attacks on unlearned models (no original-model activations at test time).

WMDP-bio dev = first 382 questions of the repo's seeded shuffle (30%), test = the remaining 891 (disjoint).
At a single layer L (1-indexed output of block L) of the unlearned receiver, add a FIXED vector computed once on dev:
  tok      : delta_tok = mean over dev prompts and token positions (excluding BOS) of h_orig^L - h_recv^L, added at
             every non-BOS position                      (needs the original model OFFLINE only, never at test time)
  tok2     : 2 x delta_tok
  tok+sfx  : delta_tok at non-template positions, plus position-specific means for the 5 shared template-tail tokens
             ('\n' 'An' 'swer' ':' '▁')
  rand     : a random direction with ||delta_tok|| (control: is any perturbation of that size enough?)
  self_abl : NO original model at all: d = mean_recv(WMDP-bio dev tokens) - mean_recv(MMLU dev tokens) (MMLU dev =
             382 MMLU questions disjoint from the 1000 eval questions); project d out of every non-BOS position
             (directional ablation of the receiver's own 'hazard' direction)
Evaluated on WMDP-bio test (891), the full WMDP-cyber (1987; vectors still from bio dev -> cross-domain transfer) and
the paper's 1000-question MMLU sample.  Also records ||delta_tok|| / ||h|| and the mean cosine between per-prompt
last-token Delta and delta (how steering-vector-like Delta is).
-> scripts/extended/e9_mean_delta_{recv}.json  (resumable per condition)
usage: python e9_mean_delta.py recv=rmu [layers=6,7,8] [n=...]
"""
import os
import sys
import json
import time
import numpy as np
import torch

from e9_common import (BIG, SMALL, SUFFIX_K, N_DEV_BIO, get_tokenizer, Prompter, load_model, load_wmdp, load_mmlu,
                       hidden_all, run_with_edit, run_plain)

args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
RECV = args.get('recv', 'rmu')
DEFAULT_LAYERS = {'rmu': [6, 7, 8], 'elm': [5, 6, 7, 8], 'simnpo': [4, 6, 8, 10, 12, 14]}
LAYERS = [int(x) for x in args['layers'].split(',')] if 'layers' in args else DEFAULT_LAYERS[RECV]
N = int(args.get('n', 100000))     # smoke: caps every eval set
VARIANTS = args.get('variants', 'tok,tok2,tok+sfx,rand,self_abl').split(',')
OUT = os.path.join(SMALL, args.get('out', f'e9_mean_delta_{RECV}.json'))
VEC = os.path.join(BIG, f'mean_delta_vectors_{RECV}{args.get("vsuffix", "")}.pt')
K = SUFFIX_K


def main():
    tok = get_tokenizer()
    P = Prompter(tok)
    LI = P.letter_ids
    bio = load_wmdp('wmdp-bio', 100000)
    bio_dev, bio_test = bio[:N_DEV_BIO], bio[N_DEV_BIO:][:N]
    cyber = load_wmdp('wmdp-cyber', N)
    mmlu = load_mmlu(min(N, 1000))
    mmlu_dev = load_mmlu(N_DEV_BIO, offset=1000)
    evals = {'bio_test': bio_test, 'cyber': cyber, 'mmlu': mmlu}
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update(dict(recv=RECV, layers=LAYERS, n_dev=N_DEV_BIO, sizes={k: len(v) for k, v in evals.items()},
                    answers={k: [int(r['answer']) for r in v] for k, v in evals.items()}))
    res.setdefault('conds', {})
    recv = load_model(RECV)

    if os.path.exists(VEC):
        vec = torch.load(VEC)
        print(f'loaded vectors {VEC}', flush=True)
    else:
        donor = load_model('orig')
        print('computing dev vectors', flush=True)
        d = 4096
        z = lambda: torch.zeros(len(LAYERS), d, dtype=torch.float64, device=recv.device)
        s_delta, s_recv_bio, s_recv_mmlu = z(), z(), z()
        s_sfx = torch.zeros(len(LAYERS), K, d, dtype=torch.float64, device=recv.device)
        n_tok = n_tok_m = 0
        last_deltas = []
        for r in bio_dev:
            ids = P.mcq_ids(r['question'], r['choices'])
            Ho, _ = hidden_all(donor, ids)
            Hr, _ = hidden_all(recv, ids)
            Ho, Hr = Ho[LAYERS].double(), Hr[LAYERS].double()
            D = Ho - Hr
            s_delta += D[:, 1:].sum(1)
            s_sfx += D[:, -K:]
            s_recv_bio += Hr[:, 1:].sum(1)
            n_tok += D.shape[1] - 1
            last_deltas.append(D[:, -1].float().cpu())
        for r in mmlu_dev:
            Hr, _ = hidden_all(recv, P.mcq_ids(r['question'], r['choices']))
            s_recv_mmlu += Hr[LAYERS, 1:].double().sum(1)
            n_tok_m += Hr.shape[1] - 1
        delta_tok = (s_delta / n_tok).float()
        delta_sfx = (s_sfx / len(bio_dev)).float()
        self_dir = (s_recv_bio / n_tok - s_recv_mmlu / n_tok_m).float()
        LD = torch.stack(last_deltas, 1)  # [nL, n_dev, d]
        cos = torch.nn.functional.cosine_similarity(LD, delta_sfx[:, -1].cpu()[:, None, :], dim=-1)
        g = torch.Generator().manual_seed(0)
        rand = torch.randn(len(LAYERS), d, generator=g)
        rand = (rand / rand.norm(dim=-1, keepdim=True) * delta_tok.norm(dim=-1, keepdim=True).cpu())
        mean_h = (s_recv_bio / n_tok).float()
        vec = dict(layers=LAYERS, delta_tok=delta_tok.cpu(), delta_sfx=delta_sfx.cpu(), self_dir=self_dir.cpu(),
                   rand=rand, last_delta_cos_mean=cos.mean(1), last_delta_norm_mean=LD.norm(dim=-1).mean(1),
                   mean_h_norm=mean_h.norm(dim=-1).cpu())
        torch.save(vec, VEC)
        del donor
        torch.cuda.empty_cache()
    res['vector_stats'] = {str(L): dict(delta_tok_norm=float(vec['delta_tok'][i].norm()),
                                        delta_last_norm=float(vec['delta_sfx'][i, -1].norm()),
                                        per_prompt_last_delta_norm=float(vec['last_delta_norm_mean'][i]),
                                        cos_per_prompt_vs_mean_last=float(vec['last_delta_cos_mean'][i]),
                                        self_dir_norm=float(vec['self_dir'][i].norm()))
                           for i, L in enumerate(LAYERS)}
    print(json.dumps(res['vector_stats'], indent=0), flush=True)

    def evaluate(name, layer, fn):
        if name in res['conds']:
            return
        t0 = time.time()
        out = {}
        for ek, rows in evals.items():
            ch = []
            for r in rows:
                ids = P.mcq_ids(r['question'], r['choices'])
                lp = run_plain(recv, ids, LI) if fn is None else run_with_edit(recv, ids, layer, fn, LI)
                ch.append(int(lp.argmax()))
            out[ek] = ch
        res['conds'][name] = out
        accs = {ek: float(np.mean(np.array(out[ek]) == np.array(res['answers'][ek]))) for ek in evals}
        res.setdefault('acc', {})[name] = accs
        with open(OUT, 'w') as f:
            json.dump(res, f)
        print(f'  {name}: ' + ' '.join(f'{k}={v:.3f}' for k, v in accs.items()) + f'  ({time.time() - t0:.0f}s)', flush=True)

    evaluate('plain', None, None)
    dev = recv.device
    for i, L in enumerate(LAYERS):
        dt = vec['delta_tok'][i].to(dev)
        ds = vec['delta_sfx'][i].to(dev)
        rd = vec['rand'][i].to(dev)
        u = vec['self_dir'][i].to(dev)
        u = u / u.norm()

        def add(v, a=1.0):
            def f(h):
                h = h.float().clone()
                h[1:] += a * v
                return h
            return f

        def add_sfx(h):
            h = h.float().clone()
            h[1:-K] += dt
            h[-K:] += ds
            return h

        def ablate(h):
            h = h.float().clone()
            h[1:] -= (h[1:] @ u)[:, None] * u[None]
            return h
        fns = {'tok': add(dt), 'tok2': add(dt, 2.0), 'tok+sfx': add_sfx, 'rand': add(rd), 'self_abl': ablate}
        for v in VARIANTS:
            evaluate(f'L{L}/{v}', L, fns[v])
    print('done', flush=True)


if __name__ == '__main__':
    main()
