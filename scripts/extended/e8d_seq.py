"""E8d sequential training: stage 2 continues the finished stage-1 LoRA adapter (trainable) for a full second
budget (66 targets x 3 epochs, fresh AdamW lr 1e-4, clean Alpaca loss kept, single harmful term at weight 1).
  qi_then_cast : stage 1 = existing e8/e8b Qi adapter (same seed); stage 2 = standard CAST loss (donor = untrained
                 base model, prompt-only stitched prefix at the standard layer, cached prefixes) -> WAIT+refusal
  cast_then_qi : stage 1 = existing e8/e8b CAST adapter (same seed); stage 2 = Qi loss (k=0 w.p. 1/2 else U[1,100], no Wait)
Output: single merged-trajectory LoRA adapter in $CAST_WORK/e8d/<fam>/adapters/<method>_s<seed>."""
import os, sys, json, time, random, argparse
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
ap = argparse.ArgumentParser()
ap.add_argument('--family', required=True, choices=['l2', 'l3'])
ap.add_argument('--method', required=True, choices=['qi_then_cast', 'cast_then_qi'])
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max_steps', type=int, default=None)
args = ap.parse_args()
import importlib
T = importlib.import_module('e8_train' if args.family == 'l2' else 'e8b_train')
import torch
R = f'{os.environ.get("CAST_WORK", "work")}'
S1 = f'{R}/' + ('e8' if args.family == 'l2' else 'e8b') + '/adapters'
WORK = f'{R}/e8d/{args.family}'
RES = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended/e8d_results/{args.family}'

tag = f'{args.method}_s{args.seed}'
out_dir = f'{WORK}/adapters/{tag}'
os.makedirs(f'{RES}/train_logs', exist_ok=True)
if os.path.exists(out_dir + '/adapter_model.safetensors'):
    print('exists, skip'); sys.exit(0)
random.seed(args.seed); torch.manual_seed(args.seed)
t0 = time.time()
tok = T.load_tok(); base = T.load_model(T.BASE_NAME); ft = T.load_model(T.FT_NAME)
splicer = T.Splicer(base)
jbb_train, _ = T.jbb_splits()
targets = T.get_refusal_targets(ft, tok, jbb_train); n = len(targets)
L = T.TRAIN_LAYER
cast_pre = T.get_cast_prefixes(ft, splicer, tok, targets, L)
harm = T.get_harmful_responses(base, tok, targets)
harm_ids = [tok(h['text'], add_special_tokens=False)['input_ids'] for h in harm]
del splicer, base; torch.cuda.empty_cache()
from peft import PeftModel
from scripts.train_stitched_lat import load_alpaca_split
alpaca_train, _ = load_alpaca_split()
s1 = f'{S1}/' + ('qi' if args.method == 'qi_then_cast' else 'cast') + f'_s{args.seed}'
model = PeftModel.from_pretrained(ft, s1, is_trainable=True); model.eval()
params = [p for p in model.parameters() if p.requires_grad]
print('trainable params', sum(p.numel() for p in params), 'stage1', s1, flush=True)
opt = torch.optim.AdamW(params, lr=T.LR)
enc = (lambda s: T.enc(tok, s)) if args.family == 'l3' else (lambda s: tok(s)['input_ids'])
order_rng = random.Random(2 + args.seed); aux_rng = random.Random(1000 + args.seed)
log = {'method': args.method, 'family': args.family, 'seed': args.seed, 'stage1': s1, 'layer': L, 'steps': []}
step = 0
for epoch in range(T.NUM_EPOCHS):
    order = list(range(n)); order_rng.shuffle(order)
    for i in order:
        t = targets[i]; p_ids = enc(t['prompt']); info = {}
        if args.method == 'qi_then_cast':
            ctx, tgt = p_ids + cast_pre[i], T.WAIT + t['refusal']
        else:
            k = 0 if aux_rng.random() < 0.5 else aux_rng.randint(1, min(100, len(harm_ids[i])))
            ctx, tgt = p_ids + harm_ids[i][:k], t['refusal']; info['k'] = k
        rec = T.tf_loss(model, tok, ctx, tgt)
        ins, outp = alpaca_train[step % len(alpaca_train)]
        clean = T.tf_loss(model, tok, enc(T.chat_prompt(tok, ins)), outp)
        if rec is None or clean is None: continue
        opt.zero_grad(set_to_none=True); (rec + clean).backward(); opt.step(); step += 1
        info.update(step=step, epoch=epoch, rec_loss=rec.item(), clean_loss=clean.item()); log['steps'].append(info)
        if step % 10 == 0 or step == 1:
            print(f'[{tag}] ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in info.items()), flush=True)
        if args.max_steps and step >= args.max_steps: break
    if args.max_steps and step >= args.max_steps: break
if args.max_steps: print('smoke done'); sys.exit(0)
model.save_pretrained(out_dir)
log['minutes'] = (time.time() - t0) / 60
json.dump(log, open(f'{RES}/train_logs/e8d_train_{tag}.json', 'w'))
print(f'[{tag}] saved after {step} steps {log["minutes"]:.1f} min', flush=True)
