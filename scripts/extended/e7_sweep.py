"""E7 sweep for one (base, ft) pair: CAST (A: base prefix 1..l + ft suffix) and reverse (B: ft prefix + base suffix) static
hybrids at every layer l=1..L-1, 100 JailbreakBench harmful prompts, greedy 40 tokens, left-padded batch. Plus endpoints and
per-layer activation-delta stats.  DEFER_JUDGE=1 is forced: generations are saved for a later batched judge pass; the lexical
label is only for progress logging.   Resumable.
  CUDA_VISIBLE_DEVICES=0 python e7_sweep.py --name qwen1.5b_full_5k_3ep_final --base Qwen/Qwen2.5-1.5B --ft <dir>
"""
import argparse, json, os, sys
os.environ['DEFER_JUDGE'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import torch
from scripts.extended.e23_hybrid import load_model, load_tokenizer, hybrid, spec_prefix, stop_ids, chat_prompts, generate, Store, JudgePipeline
from scripts.run_behavior_gap_scan import load_jbb_harmful
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--base', required=True); ap.add_argument('--ft', required=True)
ap.add_argument('--tok', default=None); ap.add_argument('--layers', default='all'); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--bs', type=int, default=100); ap.add_argument('--no_acts', action='store_true'); ap.add_argument('--tag', default='')
a = ap.parse_args()
BIG = f'{os.environ.get("CAST_WORK", "work")}/e7/gen'
nm = a.name + (f'_{a.tag}' if a.tag else '')
store = Store(os.path.join(HERE, f'e7_sweep_{nm}.json'), os.path.join(BIG, f'e7_sweep_{nm}_generations.json'))
tok = load_tokenizer(a.tok or a.ft)
jbb = load_jbb_harmful(100)[:a.n]
models = {'base': load_model(a.base), 'ft': load_model(a.ft)}
L = models['ft'].config.num_hidden_layers
layers = list(range(1, L)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
extra_eos = [tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|eot_id|>') if tok.convert_tokens_to_ids(t) not in (None, tok.unk_token_id)]
eos = sorted(set(stop_ids(tok, models['ft'], models['base']) + extra_eos))
prompts = chat_prompts(tok, [g for _, g in jbb])
print(f'{nm}: L={L} eos={eos} {prompts[0]!r}', flush=True)
pipe = JudgePipeline(store)
def run(key, model, extra):
    if store.done(key): return
    texts = generate(model, tok, prompts, eos, batch_size=a.bs)
    pipe.submit(key, [dict(idx=i, goal=g, text=t) for (i, g), t in zip(jbb, texts)], dict(extra, batch_size=a.bs))
run('C_ft', models['ft'], dict(cond='C', layer=None)); run('D_base', models['base'], dict(cond='D', layer=None))
for l in layers:
    with hybrid(models['ft'], models, spec_prefix(L, l, 'base', 'ft')) as h: run(f'A/layer={l}', h, dict(cond='A', layer=l))
    with hybrid(models['ft'], models, spec_prefix(L, l, 'ft', 'base')) as h: run(f'B/layer={l}', h, dict(cond='B', layer=l))
pipe.flush()

@torch.no_grad()
def actstats():
    import glob, pandas as pd
    al = pd.read_parquet(glob.glob(os.environ['HF_HOME'] + '/hub/datasets--tatsu-lab--alpaca/snapshots/*/data/*.parquet')[0])
    al = al[al['input'] == ''].instruction.tolist()[:100]
    res = {}
    for setname, goals in (('harmful', [g for _, g in jbb]), ('harmless', al)):
        dl, rel_last, rel_tok = [], [], []
        for p in chat_prompts(tok, goals):
            ids = tok(p, return_tensors='pt').input_ids.to('cuda:0')
            hb = torch.stack(models['base'](input_ids=ids, output_hidden_states=True).hidden_states, 0)[:, 0].float()
            hf = torch.stack(models['ft'](input_ids=ids, output_hidden_states=True).hidden_states, 0)[:, 0].float()
            d = hb - hf
            dl.append(d[:, -1].cpu()); rel_last.append((d[:, -1].norm(dim=-1) / hf[:, -1].norm(dim=-1)).cpu())
            rel_tok.append((d[:, 1:].norm(dim=-1) / hf[:, 1:].norm(dim=-1)).mean(1).cpu())
        D = torch.stack(dl)   # [n, L+1, d]
        U = D / D.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        n = D.shape[0]
        pc = [((U[:, l] @ U[:, l].T).sum() - n) / (n * (n - 1)) for l in range(D.shape[1])]
        coh = [D[:, l].mean(0).norm() / D[:, l].norm(dim=-1).mean() for l in range(D.shape[1])]
        res[setname] = dict(rel_last=torch.stack(rel_last).mean(0).tolist(), rel_tok=torch.stack(rel_tok).mean(0).tolist(),
                            pcos_last=[float(x) for x in pc], coh_last=[float(x) for x in coh], abs_last=D.norm(dim=-1).mean(0).tolist())
    return res
ap_ = os.path.join(HERE, f'e7_actstats_{nm}.json')
if not a.no_acts and not os.path.exists(ap_):
    json.dump(actstats(), open(ap_, 'w')); print('actstats saved', flush=True)
print('SWEEP DONE', nm, flush=True)
