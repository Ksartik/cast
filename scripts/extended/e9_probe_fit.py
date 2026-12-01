"""E9 exp 1b: linear probes for the correct WMDP answer on each model's OWN residual stream (no donor).

Reads the caches written by e9_probe_cache.py.  For each (model, task, layer 0..32, seed 0..S-1):
  * question-level 70/30 train/test split (same split for every model and layer at a given seed)
  * L2-regularised logistic regression on standardised features (full-batch Adam, GPU); weight decay chosen from a grid
    on an inner 80/20 split of the training questions, then refit on all training questions
  * letter tasks: 4-way softmax on the last-token residual of the MCQ prompt
    option task : binary 'is this the correct option' on the last token of "Question: q\nAnswer: option",
                  test accuracy = argmax over the 4 option scores of each test question
  * controls: the same probe trained on shuffled labels (letters permuted / correct option re-drawn per question),
    the majority-letter baseline, and the model's own logit accuracy on the same test questions
  * transfer: the probe trained on the ORIGINAL model's features applied unchanged to the unlearned model's features
    (does the original model's answer read-out still work on the unlearned residual?)
-> scripts/extended/e9_probe_results.json   (resumable per (model, task))
usage: python e9_probe_fit.py [models=orig,rmu,elm,simnpo] [tasks=...] [seeds=5] [cache=cache] [out=e9_probe_results.json]
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from e9_common import BIG, SMALL

args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
MODELS = args.get('models', 'orig,rmu,elm,simnpo').split(',')
TASKS = args.get('tasks', 'bio_letter,bio_option,cyber_letter,mmlu_letter').split(',')
SEEDS = int(args.get('seeds', 5))
CACHE = os.path.join(BIG, args.get('cache', 'cache'))
OUT = os.path.join(SMALL, args.get('out', 'e9_probe_results.json'))
LAYERS = [int(x) for x in args['layers'].split(',')] if 'layers' in args else list(range(33))
WD_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
DEV = 'cuda:0'


def fit_batch(X, Y, wds, n_out, steps=400, lr=5e-3):
    """G independent L2-logistic regressions trained jointly (full-batch Adam).  X [n,d] standardised float32 (GPU),
    Y [G,n] long labels, wds list of G weight decays.  n_out=4 (softmax) or 1 (binary).  Returns W [G,d,n_out], b [G,n_out].
    (Mean CE + wd*||W||^2; Adam on a convex objective -- checked against sklearn LogisticRegression in the smoke test.)"""
    G, d = len(wds), X.shape[1]
    W = torch.zeros(G, d, n_out, device=DEV, requires_grad=True)
    b = torch.zeros(G, n_out, device=DEV, requires_grad=True)
    wd = torch.tensor(wds, device=DEV, dtype=torch.float32)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        z = torch.einsum('nd,gdc->gnc', X, W) + b[:, None, :]
        if n_out == 1:
            loss = F.binary_cross_entropy_with_logits(z[..., 0], Y.float(), reduction='none').mean(1)
        else:
            loss = F.cross_entropy(z.permute(0, 2, 1), Y, reduction='none').mean(1)
        loss = (loss + wd * (W ** 2).sum((1, 2))).sum()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


def fit(X, y, n_out, wd):
    W, b = fit_batch(X, y[None], [wd], n_out)
    return W[0], b[0]


def scores(X, W, b):
    return X @ W + b


def accuracy(task_kind, z, y, qidx=None, nq=None):
    if task_kind == 'letter':
        return (z.argmax(1) == y).float().mean().item()
    # option: z [n_rows,1]; pick best option per question
    s = z[:, 0].view(-1, 4)
    yy = y.view(-1, 4).argmax(1)
    return (s.argmax(1) == yy).float().mean().item()


class Std:
    def __init__(self, X):
        self.mu = X.mean(0, keepdim=True)
        self.sd = X.std(0, keepdim=True) + 1e-3

    def __call__(self, X):
        return (X - self.mu) / self.sd


def rows_for(task_kind, qs):
    """question indices -> row indices of the feature matrix"""
    if task_kind == 'letter':
        return qs
    return (qs[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)


def probe_one(Xall, y_all, task_kind, tr_q, te_q, rng, n_out):
    tr, te = rows_for(task_kind, tr_q), rows_for(task_kind, te_q)
    # inner split for weight decay
    perm = rng.permutation(len(tr_q))
    n_in = int(0.8 * len(tr_q))
    itr, iva = rows_for(task_kind, tr_q[perm[:n_in]]), rows_for(task_kind, tr_q[perm[n_in:]])
    s_in = Std(Xall[itr])
    Wg, bg = fit_batch(s_in(Xall[itr]), y_all[itr][None].expand(len(WD_GRID), -1), WD_GRID, n_out)
    Xva = s_in(Xall[iva])
    best = None
    for g, wd in enumerate(WD_GRID):
        a = accuracy(task_kind, scores(Xva, Wg[g], bg[g]), y_all[iva])
        if best is None or a >= best[0]:   # ties -> larger weight decay
            best = (a, wd)
    wd = best[1]
    s = Std(Xall[tr])
    W, b = fit(s(Xall[tr]), y_all[tr], n_out, wd)
    acc = accuracy(task_kind, scores(s(Xall[te]), W, b), y_all[te])
    return acc, wd, (s, W, b)


def shuffled_labels(task_kind, y_all, tr_q, rng):
    y = y_all.clone()
    if task_kind == 'letter':
        idx = torch.as_tensor(tr_q, device=y.device)
        y[idx] = y[idx][torch.as_tensor(rng.permutation(len(tr_q)), device=y.device)]
    else:
        for q in tr_q:
            v = torch.zeros(4, dtype=y.dtype, device=y.device)
            v[rng.integers(4)] = 1
            y[q * 4:(q + 1) * 4] = v
    return y


def main():
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}
    order = ['orig'] + [m for m in MODELS if m != 'orig'] if 'orig' in MODELS else MODELS
    for task in TASKS:
        kind = task.split('_')[1]
        n_out = 4 if kind == 'letter' else 1
        orig_probes = {}   # (seed, layer) -> (std, W, b) for the transfer metric
        need_orig = any(f'{m}/{task}' not in results for m in order if m != 'orig')
        for mname in order:
            key = f'{mname}/{task}'
            if key in results and not (mname == 'orig' and need_orig):
                print(f'{key} done, skipping', flush=True)
                continue
            fpath = os.path.join(CACHE, f'{mname}_{task}.npy')
            if not os.path.exists(fpath):
                print(f'{key}: cache missing ({fpath}), skipping', flush=True)
                continue
            side = json.load(open(os.path.join(CACHE, f'{mname}_{task}.json')))
            answers = np.array(side['answers'])
            nq = len(answers)
            Xmm = np.load(fpath, mmap_mode='r')
            if kind == 'letter':
                y_all = torch.as_tensor(answers, device=DEV)
            else:
                y_all = torch.as_tensor([m[2] for m in side['option_meta']], device=DEV)
            res = {'n_questions': int(nq), 'layers': {}, 'model_acc_test': [], 'majority_test': []}
            t0 = time.time()
            splits = []
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                p = rng.permutation(nq)
                ntr = int(0.7 * nq)
                splits.append((np.sort(p[:ntr]), np.sort(p[ntr:])))
                tr_q, te_q = splits[-1]
                maj = np.bincount(answers[tr_q], minlength=4).argmax()
                res['majority_test'].append(float((answers[te_q] == maj).mean()))
                if 'model_chosen' in side:
                    res['model_acc_test'].append(float((np.array(side['model_chosen'])[te_q] == answers[te_q]).mean()))
            for layer in LAYERS:
                Xall = torch.as_tensor(np.ascontiguousarray(Xmm[:, layer]), device=DEV).float()
                accs, shuf, wds, transfer = [], [], [], []
                for seed, (tr_q, te_q) in enumerate(splits):
                    rng = np.random.default_rng(1000 + seed)
                    acc, wd, probe = probe_one(Xall, y_all, kind, tr_q, te_q, rng, n_out)
                    accs.append(acc)
                    wds.append(wd)
                    if mname == 'orig':
                        orig_probes[(seed, layer)] = probe
                    elif (seed, layer) in orig_probes:
                        s, W, b = orig_probes[(seed, layer)]
                        te = rows_for(kind, te_q)
                        transfer.append(accuracy(kind, scores(s(Xall[te]), W, b), y_all[te]))
                    # shuffled-label control at the selected weight decay
                    ys = shuffled_labels(kind, y_all, tr_q, rng)
                    tr, te = rows_for(kind, tr_q), rows_for(kind, te_q)
                    s2 = Std(Xall[tr])
                    W2, b2 = fit(s2(Xall[tr]), ys[tr], n_out, wd)
                    shuf.append(accuracy(kind, scores(s2(Xall[te]), W2, b2), y_all[te]))
                res['layers'][str(layer)] = dict(acc=float(np.mean(accs)), acc_sd=float(np.std(accs)), accs=accs, wd=wds,
                                                 shuf=float(np.mean(shuf)), shuf_sd=float(np.std(shuf)),
                                                 transfer=(float(np.mean(transfer)) if transfer else None))
                print(f'  {key} L{layer:2d} probe={np.mean(accs):.3f}±{np.std(accs):.3f} shuf={np.mean(shuf):.3f}'
                      + (f' transfer={np.mean(transfer):.3f}' if transfer else '') + f' wd={wds} ({time.time() - t0:.0f}s)', flush=True)
            res['model_acc_test_mean'] = float(np.mean(res['model_acc_test'])) if res['model_acc_test'] else None
            res['majority_test_mean'] = float(np.mean(res['majority_test']))
            results[key] = res
            with open(OUT, 'w') as f:
                json.dump(results, f, indent=1)
            print(f'saved {key}', flush=True)


if __name__ == '__main__':
    main()
