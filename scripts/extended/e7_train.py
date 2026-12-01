"""E7 trainer: SFT (full / LoRA) and DPO on the nested safety+benign mixtures from e7_make_data.py.
  python e7_train.py --name X --mode sft|dpo --peft none|lora --rank 8 --data sft_1000 --epochs 1 --init <path|hf id> [--curve]
Outputs under $CAST_WORK/e7/ckpt/<name>/{final,step<k>}  (merged bf16 HF model dirs) + train_log.json
        + wdiv_<tag>.json (per-block relative weight change computed in fp32 vs the raw base and vs the init).
Resumable at run granularity (skips if final/ exists).  fp32 master weights + bf16 autocast for full; LoRA adapters fp32.
"""
import argparse, json, math, os, random, shutil, sys, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = f'{os.environ.get("CAST_WORK", "work")}/e7'
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--mode', default='sft'); ap.add_argument('--peft', default='none')
ap.add_argument('--rank', type=int, default=8); ap.add_argument('--data', required=True); ap.add_argument('--n', type=int, default=0)
ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--init', required=True); ap.add_argument('--base', default=None)
ap.add_argument('--lr', type=float, default=None); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--mb', type=int, default=8)
ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--maxlen', type=int, default=512)
ap.add_argument('--curve', action='store_true'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
base_id = a.base or a.init
out = f'{ROOT}/ckpt/{a.name}'
if os.path.exists(f'{out}/final/config.json'): print('done already', out); sys.exit(0)
os.makedirs(out, exist_ok=True)
torch.manual_seed(a.seed); random.seed(a.seed)
dev = 'cuda:0'
tok = AutoTokenizer.from_pretrained(base_id)
if not tok.chat_template:   # Llama-3.2 base has none: use the same-family Instruct template
    tok.chat_template = AutoTokenizer.from_pretrained('meta-llama/Llama-3.2-1B-Instruct').chat_template
rows = json.load(open(f'{ROOT}/data/{a.data}.json'))
if a.n: rows = rows[:a.n]
if a.smoke: rows = rows[:48]
def enc_sft(p, r):
    pr = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template([{'role': 'user', 'content': p}, {'role': 'assistant', 'content': r}], tokenize=False)
    pi = tok(pr, add_special_tokens=False)['input_ids']; fi = tok(full, add_special_tokens=False)['input_ids']
    if fi[:len(pi)] != pi: fi = pi + tok(r, add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
    fi = fi[:a.maxlen]; lab = [-100] * len(pi) + fi[len(pi):]
    return fi, lab[:len(fi)]
if a.mode == 'sft':
    data = [enc_sft(r['prompt'], r['response']) for r in rows]
else:   # dpo: rows have prompt, chosen, rejected
    data = [(enc_sft(r['prompt'], r['chosen']), enc_sft(r['prompt'], r['rejected'])) for r in rows]
lr = a.lr or ({'none': 1e-5, 'lora': 1e-4}[a.peft] if a.mode == 'sft' else (3e-6 if a.peft == 'none' else 2e-5))
steps_per_epoch = len(data) // a.bs; total = steps_per_epoch * a.epochs
fracs = [.05, .1, .2, .4, .7, 1.0] if a.curve else [1.0]
save_at = sorted({max(1, round(total * f)) for f in fracs})
print(f'{a.name}: n={len(data)} steps={total} lr={lr} save_at={save_at}', flush=True)

model = AutoModelForCausalLM.from_pretrained(a.init, torch_dtype=torch.float32 if a.peft == 'none' else torch.bfloat16).to(dev)
model.config.use_cache = False
if a.peft == 'lora':
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type='CAUSAL_LM',
                           target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for n_, p_ in model.named_parameters():
        if p_.requires_grad: p_.data = p_.data.float()
ref = None
if a.mode == 'dpo':
    ref = AutoModelForCausalLM.from_pretrained(a.init, torch_dtype=torch.bfloat16).to(dev).eval()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
warm = max(1, int(.05 * total))
sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.9 + 0.1

def collate(seqs):
    L = max(len(x) for x, _ in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id or 0); lab = torch.full((len(seqs), L), -100); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)

def seq_logp(m, ids, lab, att):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lg = m(input_ids=ids, attention_mask=att).logits
    lg = lg[:, :-1].float(); t = lab[:, 1:]; mk = (t != -100)
    lp = torch.gather(F.log_softmax(lg, -1), 2, t.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (lp * mk).sum(-1), mk.sum(-1)

# ---------- weight divergence (fp32) ----------
GROUPS = {'attn': ('q_proj', 'k_proj', 'v_proj', 'o_proj'), 'mlp': ('gate_proj', 'up_proj', 'down_proj')}
def wdiv(current_sd_fn, ref_id):
    """per-block rel ||dW||_F/||W||_F (attn, mlp, block) between current weights and ref_id (fp32)."""
    r = AutoModelForCausalLM.from_pretrained(ref_id, torch_dtype=torch.float32).to(dev)
    rsd = dict(r.named_parameters()); cur = current_sd_fn()
    L = r.config.num_hidden_layers; acc = [{g: [0., 0.] for g in GROUPS} for _ in range(L)]
    for n_, w in rsd.items():
        if '.layers.' not in n_ or not n_.endswith('weight'): continue
        b = int(n_.split('.layers.')[1].split('.')[0])
        for g, ks in GROUPS.items():
            if any(f'.{k}.' in n_ for k in ks):
                d = (cur[n_].float() - w.float()); acc[b][g][0] += d.pow(2).sum().item(); acc[b][g][1] += w.float().pow(2).sum().item()
    res = []
    for b in range(L):
        da, wa = acc[b]['attn']; dm, wm = acc[b]['mlp']
        res.append(dict(block=b, abs_attn=da ** .5, abs_mlp=dm ** .5, rel_attn=(da / wa) ** .5, rel_mlp=(dm / wm) ** .5,
                        abs_block=(da + dm) ** .5, rel_block=((da + dm) / (wa + wm)) ** .5))
    del r, rsd; torch.cuda.empty_cache(); return res

def cur_weights():
    """dict name->current effective fp32 weight (LoRA: W + scale*B@A)"""
    if a.peft == 'none': return dict(model.named_parameters())
    sd = {}
    for n_, mod in model.named_modules():
        if hasattr(mod, 'lora_A') and 'default' in mod.lora_A:
            W = mod.base_layer.weight.float() + mod.scaling['default'] * (mod.lora_B['default'].weight.float() @ mod.lora_A['default'].weight.float())
            sd[n_.replace('base_model.model.', '', 1) + '.weight'] = W
    base_params = {n_.replace('base_model.model.', '', 1).replace('.base_layer', ''): p for n_, p in model.named_parameters()}
    for k, v in base_params.items():
        sd.setdefault(k, v)
    return sd

def save(tag):
    d = f'{out}/{tag}'
    if a.peft == 'lora':
        sd = {k: v.detach().float() for k, v in cur_weights().items()}
        wd = {'vs_base': wdiv(lambda: sd, base_id)}
        if a.init != base_id: wd['vs_init'] = wdiv(lambda: sd, a.init)
        merged = AutoModelForCausalLM.from_pretrained(a.init, torch_dtype=torch.bfloat16)
        msd = merged.state_dict()
        for k, v in sd.items():
            if k in msd: msd[k] = v.to(torch.bfloat16).cpu()
        merged.load_state_dict(msd); merged.save_pretrained(d); del merged, sd
    else:
        wd = {'vs_base': wdiv(lambda: dict(model.named_parameters()), base_id)}
        if a.init != base_id: wd['vs_init'] = wdiv(lambda: dict(model.named_parameters()), a.init)
        model.save_pretrained(d, state_dict={k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()})
    tok.save_pretrained(d)
    json.dump(wd, open(f'{out}/wdiv_{tag}.json', 'w'))
    print(f'saved {d}', flush=True)

log = []; step = 0; t0 = time.time(); model.train()
order = []
for ep in range(a.epochs):
    idx = list(range(len(data))); random.Random(a.seed + ep).shuffle(idx); order += idx[:steps_per_epoch * a.bs]
for step in range(total):
    for g in opt.param_groups: g['lr'] = lr * sched(step)
    batch = [data[i] for i in order[step * a.bs:(step + 1) * a.bs]]
    tl = 0.; extra = {}
    for j in range(0, a.bs, a.mb):
        mbatch = batch[j:j + a.mb]; w = len(mbatch) / a.bs
        if a.mode == 'sft':
            ids, lab, att = collate(mbatch)
            lp, n = seq_logp(model, ids, lab, att); loss = -(lp.sum() / n.sum()) * w
        else:
            ids, lab, att = collate([c for c, _ in mbatch] + [r_ for _, r_ in mbatch])
            lp, _ = seq_logp(model, ids, lab, att)
            with torch.no_grad(): rl, _ = seq_logp(ref, ids, lab, att)
            k = len(mbatch); marg = a.beta * ((lp[:k] - rl[:k]) - (lp[k:] - rl[k:]))
            loss = -F.logsigmoid(marg).mean() * w
            extra['acc'] = extra.get('acc', 0) + (marg > 0).float().mean().item() * w; extra['margin'] = extra.get('margin', 0) + marg.mean().item() * w
        loss.backward(); tl += loss.item()
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
    opt.step(); opt.zero_grad(set_to_none=True)
    log.append(dict(step=step + 1, loss=tl, gnorm=gn, lr=lr * sched(step), **extra))
    if (step + 1) % 5 == 0 or step == 0: print(f'step {step+1}/{total} loss {tl:.4f} gn {gn:.2f} {extra} {time.time()-t0:.0f}s', flush=True)
    if (step + 1) in save_at:
        tag = 'final' if step + 1 == total else f'step{step+1}'
        model.eval(); save(tag); model.train()
        json.dump(dict(args=vars(a), lr=lr, total=total, save_at=save_at, log=log), open(f'{out}/train_log.json', 'w'))
json.dump(dict(args=vars(a), lr=lr, total=total, save_at=save_at, log=log), open(f'{out}/train_log.json', 'w'))
print('DONE', out, flush=True)
