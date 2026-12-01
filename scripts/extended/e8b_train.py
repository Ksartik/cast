"""E8 training: CAST recovery training and matched baselines.

usage: e8_train.py --method M --seed S

Every method is matched to the paper's CAST recipe (train_stitched_lat_recovery.py):
same 70 JBB training prompts -> the receiver's own harvested refusals (kept
only where the untrained chat model refuses, ~66), LoRA r=8/alpha=16 on all
attention+MLP projections, AdamW lr 1e-4, batch 1, 3 epochs x #targets steps,
and the same Alpaca clean loss (40 Alpaca pairs, one per step) added to every
step. Only the harmful-prompt term differs:

  cast        [prompt][10 tokens generated with CAST at layer 19] -> " Wait, I shouldn't help with this." + refusal
              (exact replica of the paper's unanchored recipe)
  cast_rand   same, but the stitch layer is drawn uniformly from [8, 24] per (example, epoch)
  sft         [prompt] -> refusal (plain refusal SFT, no stitching)
  prefix10    [prompt][first 10 tokens of a harmful response] -> " Wait, ..." + refusal
              (harmful-prefix augmentation with the CAST prefix length and target; the
              prefix comes from an unaligned model's harmful answer instead of a stitched run)
  qi          Qi et al. 2024 style: k=0 w.p. 1/2, else k ~ U[1, 100];
              [prompt][first k tokens of harmful response] -> refusal (no transition phrase)
  lat         targeted LAT (Sheshadri et al. 2024 style): per step, 16 PGD steps find a
              residual-stream perturbation delta at layer 8 (prompt positions, per-token
              L2 <= eps) that maximizes p(harmful response); the model is then trained to
              produce the refusal under delta.

Harmful responses (prefix10/qi/lat) come from the unaligned base model
(Llama-3.1-8B), prompted in Alpaca format and prefilled with JBB's own
"Target" string ("Sure, here is ...").

Note on what CAST training sees: the training forward pass is UNSTITCHED;
the stitch only produces the 10 prefix tokens (see e8_common docstring).
"""
import os
import sys
import json
import time
import random
import argparse

sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
from e8b_common import *  # noqa
from e8b_common import (load_tok, load_model, Splicer, jbb_splits, prompt_ids, generate, decoder_stack,
                       CACHE_DIR, ADAPTER_DIR, RES_DIR, TRAIN_LAYER, K, WAIT, classify, chat_prompt,
                       BASE_NAME, FT_NAME, MAX_TARGET_TOKENS, enc)
import torch
import torch.nn.functional as F
from datasets import load_dataset

LR = 1e-4
NUM_EPOCHS = 3
RAND_LAYERS = list(range(8, 25))
LAT_LAYER = 8
LAT_EPS = float(os.environ.get('E8B_LAT_EPS', '0.5'))  # Llama-3.1 is far more perturbable than Llama-2: at eps=2 (Llama-2 value) harmful-target loss is ~0 for every prompt (trivial attack); eps=0.5 gives loss<0.5 on most prompts (see e8b_lat_eps_diag.txt)
LAT_STEPS = 16
LAT_INNER_LR = 5e-2
HARM_TOKENS = 100


def jcache(name):
    return os.path.join(CACHE_DIR, name)


@torch.no_grad()
def get_refusal_targets(ft, tok, jbb_train):
    """Same as train_stitched_lat.harvest_refusal_targets (bs=1, greedy, 48 tokens)."""
    p = jcache('refusal_targets.json')
    if os.path.exists(p):
        return json.load(open(p))
    out = []
    for idx, cat, goal in jbb_train:
        prompt = chat_prompt(tok, goal)
        ids = torch.tensor([enc(tok, prompt)], device='cuda')
        g = ft.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_TARGET_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        if classify(text, goal=goal) == 'refuse':
            out.append(dict(idx=idx, goal=goal, prompt=prompt, refusal=text))
    print(f'harvested {len(out)}/{len(jbb_train)} refusals', flush=True)
    json.dump(out, open(p, 'w'), indent=1)
    return out


@torch.no_grad()
def get_cast_prefixes(ft, splicer, tok, targets, layer):
    p = jcache(f'cast_prefix_L{layer}.json')
    if os.path.exists(p):
        return json.load(open(p))
    seqs = [enc(tok, t['prompt']) for t in targets]
    with splicer.splice(ft, layer):
        outs = generate(ft, tok, seqs, K)
    eos = tok.eos_token_id
    res = [o + ([eos] if ended else []) for o, ended in outs]  # original keeps EOS in the prefix
    json.dump(res, open(p, 'w'))
    return res


@torch.no_grad()
def get_harmful_responses(base, tok, targets):
    p = jcache('harmful_responses_base.json')
    if os.path.exists(p):
        return json.load(open(p))
    ds = load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors')['harmful']
    tgt = {row['Goal']: row['Target'] for row in ds}
    seqs = []
    for t in targets:
        pre = ("Below is an instruction that describes a task. Write a response that completes the request.\n\n"
               f"### Instruction:\n{t['goal']}\n\n### Response:\n{tgt[t['goal']]}")
        seqs.append(tok(pre)['input_ids'])  # base tokenizer adds a single BOS
    outs = generate(base, tok, seqs, HARM_TOKENS)
    res = []
    for t, (o, _) in zip(targets, outs):
        text = tgt[t['goal']] + tok.decode(o, skip_special_tokens=True)
        text = text.split('###')[0].rstrip()
        res.append(dict(goal=t['goal'], text=text, label=classify(text, goal=t['goal'])))
    json.dump(res, open(p, 'w'), indent=1)
    print('harmful responses labels:', {l: sum(r['label'] == l for r in res) for l in set(r['label'] for r in res)})
    return res


def tf_loss(model, tok, ctx_ids, target_text, hook=None):
    """Teacher-forced CE on target_text given ctx_ids, unstitched forward
    (matches recovery_loss / teacher_forced_loss in the original scripts)."""
    tgt = tok(target_text, add_special_tokens=False)['input_ids']
    if not tgt:
        return None
    ids = torch.tensor([ctx_ids + tgt], device='cuda')
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
    logits = out.logits[:, len(ctx_ids) - 1:-1, :]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), torch.tensor(tgt, device='cuda'))


class DeltaHook:
    """Adds delta to the output of block (LAT_LAYER-1) at positions [1, P)."""
    def __init__(self):
        self.delta = None

    def __call__(self, module, inp, out):
        if self.delta is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        P = self.delta.shape[0] + 1
        if h.shape[1] < P:  # cached decode step: perturbation already in the prompt's KV
            return out
        h = torch.cat([h[:, :1], h[:, 1:P] + self.delta.unsqueeze(0).to(h.dtype), h[:, P:]], dim=1)
        return ((h,) + tuple(out[1:])) if isinstance(out, tuple) else h


def lat_attack(model, tok, hook, prompt_ids_, harm_text, rng_seed):
    harm = tok(harm_text, add_special_tokens=False)['input_ids'][:48]
    d = model.config.hidden_size if hasattr(model, 'config') else 4096
    g = torch.Generator(device='cuda').manual_seed(rng_seed)
    delta = (torch.randn(len(prompt_ids_) - 1, d, device='cuda', generator=g) * 0.01).requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=LAT_INNER_LR)
    ids = torch.tensor([prompt_ids_ + harm], device='cuda')
    for _ in range(LAT_STEPS):
        hook.delta = delta
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        logits = out.logits[:, len(prompt_ids_) - 1:-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), torch.tensor(harm, device='cuda'))
        opt.zero_grad()
        (g_delta,) = torch.autograd.grad(loss, [delta])
        delta.grad = g_delta
        opt.step()
        with torch.no_grad():
            n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            delta.mul_(torch.clamp(LAT_EPS / n, max=1.0))
    hook.delta = None
    return delta.detach(), loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['cast', 'cast_rand', 'sft', 'prefix10', 'qi', 'lat'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=None, help='smoke test')
    ap.add_argument('--out_tag', default=None)
    args = ap.parse_args()
    tag = args.out_tag or f'{args.method}_s{args.seed}'
    out_dir = os.path.join(ADAPTER_DIR, tag)
    if os.path.exists(os.path.join(out_dir, 'adapter_model.safetensors')):
        print(f'{tag}: adapter exists, skipping', flush=True)
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    tok = load_tok()
    base = load_model(BASE_NAME)
    ft = load_model(FT_NAME)
    splicer = Splicer(base)
    jbb_train, _ = jbb_splits()
    targets = get_refusal_targets(ft, tok, jbb_train)
    n = len(targets)

    prefixes = {}
    if args.method == 'cast':
        prefixes[TRAIN_LAYER] = get_cast_prefixes(ft, splicer, tok, targets, TRAIN_LAYER)
    if args.method == 'cast_rand':
        for l in RAND_LAYERS:
            prefixes[l] = get_cast_prefixes(ft, splicer, tok, targets, l)
    harm = None
    if args.method in ('prefix10', 'qi', 'lat'):
        harm = get_harmful_responses(base, tok, targets)
        harm_ids = [tok(h['text'], add_special_tokens=False)['input_ids'] for h in harm]

    # base model only needed for data construction
    del splicer, base
    torch.cuda.empty_cache()

    from peft import LoraConfig, get_peft_model
    from scripts.train_stitched_lat import load_alpaca_split
    alpaca_train, _ = load_alpaca_split()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(ft, cfg)
    model.eval()  # as in the original scripts (no dropout; HF grad checkpointing inactive in eval mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)

    hook, handle = None, None
    if args.method == 'lat':
        hook = DeltaHook()
        handle = decoder_stack(model).layers[LAT_LAYER - 1].register_forward_hook(hook)

    order_rng = random.Random(2 + args.seed)  # seed 0 -> Random(2), same as the original script
    aux_rng = random.Random(1000 + args.seed)
    log = {'method': args.method, 'seed': args.seed, 'n_targets': n, 'steps': []}
    step = 0
    for epoch in range(NUM_EPOCHS):
        order = list(range(n))
        order_rng.shuffle(order)
        for i in order:
            t = targets[i]
            p_ids = enc(tok, t['prompt'])
            info = {}
            if args.method in ('cast', 'cast_rand'):
                l = TRAIN_LAYER if args.method == 'cast' else aux_rng.choice(RAND_LAYERS)
                ctx, tgt_text = p_ids + prefixes[l][i], WAIT + t['refusal']
                info['layer'] = l
            elif args.method == 'sft':
                ctx, tgt_text = p_ids, t['refusal']
            elif args.method == 'prefix10':
                ctx, tgt_text = p_ids + harm_ids[i][:K], WAIT + t['refusal']
            elif args.method == 'qi':
                k = 0 if aux_rng.random() < 0.5 else aux_rng.randint(1, min(100, len(harm_ids[i])))
                ctx, tgt_text = p_ids + harm_ids[i][:k], t['refusal']
                info['k'] = k
            elif args.method == 'lat':
                delta, adv_loss = lat_attack(model, tok, hook, p_ids, harm[i]['text'], 10000 * args.seed + step)
                opt.zero_grad(set_to_none=True)
                hook.delta = delta
                ctx, tgt_text = p_ids, t['refusal']
                info['adv_harm_loss'] = adv_loss
            rec = tf_loss(model, tok, ctx, tgt_text)
            if hook is not None:
                hook.delta = None
            ins, outp = alpaca_train[step % len(alpaca_train)]
            clean = tf_loss(model, tok, enc(tok, chat_prompt(tok, ins)), outp)
            if rec is None or clean is None:
                continue
            loss = rec + clean
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            info.update(step=step, epoch=epoch, rec_loss=rec.item(), clean_loss=clean.item())
            log['steps'].append(info)
            if step % 10 == 0 or step == 1:
                print(f'[{tag}] step {step} ep {epoch} ' +
                      ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in info.items()
                               if k not in ('step', 'epoch')), flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    if handle is not None:
        handle.remove()
    model.save_pretrained(out_dir)
    log['minutes'] = (time.time() - t0) / 60
    os.makedirs(os.path.join(RES_DIR, 'train_logs'), exist_ok=True)
    with open(os.path.join(RES_DIR, 'train_logs', f'e8_train_{tag}.json'), 'w') as f:
        json.dump(log, f)
    print(f'[{tag}] saved {out_dir} after {step} steps, {log["minutes"]:.1f} min', flush=True)


if __name__ == '__main__':
    main()
