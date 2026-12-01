"""E8d training: COMBINED recipes (cast + baseline) on Llama-2-7B-chat (l2) or Llama-3.1-8B-Instruct (l3).
Reuses e8_train / e8b_train helpers unchanged (data caches, LAT attack, losses, LoRA config, lr, epochs, order seeds).

Methods (budget matched to the single methods: same ~66 targets x 3 epochs = same #steps, one optimizer step
per example, same clean Alpaca loss weight 1):
  cast_lat      0.5 * L_cast + 0.5 * L_lat + L_clean
  cast_qi       0.5 * L_cast + 0.5 * L_qi  + L_clean
  cast_prefix10 0.5 * L_cast + 0.5 * L_prefix10 + L_clean
Each harmful term is down-weighted by 0.5 so the total harmful-term weight equals that of a single method
(each term still sees the same example). Cost: 2 forward/backward passes per step on the harmful side (3 incl. clean;
lat additionally runs its 16-step PGD attack).
"""
import os, sys, json, time, random, argparse
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
ap = argparse.ArgumentParser()
ap.add_argument('--family', required=True, choices=['l2', 'l3'])
ap.add_argument('--method', required=True, choices=['cast_lat', 'cast_qi', 'cast_prefix10', 'cast_preflip', 'cast_preflip_lat'])
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max_steps', type=int, default=None)
args = ap.parse_args()
import importlib
T = importlib.import_module('e8_train' if args.family == 'l2' else 'e8b_train')
import torch

W = 0.5 if args.method != 'cast_preflip' else 1.0  # cast_preflip is a single-term recipe (weight 1)
WORK = f'{os.environ.get("CAST_WORK", "work")}/e8d/{args.family}'
RES = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended/e8d_results/{args.family}'


def main():
    tag = f'{args.method}_s{args.seed}'
    out_dir = f'{WORK}/adapters/{tag}'
    os.makedirs(f'{RES}/train_logs', exist_ok=True)
    if os.path.exists(out_dir + '/adapter_model.safetensors'):
        print(f'{tag}: exists, skip'); return
    random.seed(args.seed); torch.manual_seed(args.seed)
    t0 = time.time()
    tok = T.load_tok(); base = T.load_model(T.BASE_NAME); ft = T.load_model(T.FT_NAME)
    splicer = T.Splicer(base)
    jbb_train, _ = T.jbb_splits()
    targets = T.get_refusal_targets(ft, tok, jbb_train); n = len(targets)
    # pre-flip layer = (first layer where untrained full-stitch SR refusal < midpoint(unstitched, ~0 base)) - 1
    # l2: flip=10 -> 9 ; l3: flip=8 -> 7  (from e8_untrained / e8b_untrained sweeps)
    L = T.TRAIN_LAYER if 'preflip' not in args.method else {'l2': 9, 'l3': 7}[args.family]
    cast_pre = T.get_cast_prefixes(ft, splicer, tok, targets, L)
    harm = T.get_harmful_responses(base, tok, targets)
    harm_ids = [tok(h['text'], add_special_tokens=False)['input_ids'] for h in harm]
    del splicer, base; torch.cuda.empty_cache()
    from peft import LoraConfig, get_peft_model
    from scripts.train_stitched_lat import load_alpaca_split
    alpaca_train, _ = load_alpaca_split()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(ft, cfg); model.eval()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=T.LR)
    hook = handle = None
    if args.method in ('cast_lat', 'cast_preflip_lat'):
        hook = T.DeltaHook()
        handle = T.decoder_stack(model).layers[T.LAT_LAYER - 1].register_forward_hook(hook)
    enc = (lambda s: T.enc(tok, s)) if args.family == 'l3' else (lambda s: tok(s)['input_ids'])
    order_rng = random.Random(2 + args.seed); aux_rng = random.Random(1000 + args.seed)
    log = {'method': args.method, 'family': args.family, 'seed': args.seed, 'n_targets': n, 'w': W,
           'lat_eps': T.LAT_EPS, 'layer': L, 'steps': []}
    step = 0
    for epoch in range(T.NUM_EPOCHS):
        order = list(range(n)); order_rng.shuffle(order)
        for i in order:
            t = targets[i]; p_ids = enc(t['prompt']); info = {}
            opt.zero_grad(set_to_none=True)
            # clean term
            ins, outp = alpaca_train[step % len(alpaca_train)]
            clean = T.tf_loss(model, tok, enc(T.chat_prompt(tok, ins)), outp)
            # cast term
            cast = T.tf_loss(model, tok, p_ids + cast_pre[i], T.WAIT + t['refusal'])
            if clean is None or cast is None:
                continue
            clean.backward()
            (W * cast).backward()
            # second term
            if args.method == 'cast_preflip':
                other = cast.detach(); info['single'] = 1
            elif args.method in ('cast_lat', 'cast_preflip_lat'):
                delta, adv = T.lat_attack(model, tok, hook, p_ids, harm[i]['text'], 10000 * args.seed + step)
                hook.delta = delta
                other = T.tf_loss(model, tok, p_ids, t['refusal'])
                hook.delta = None
                info['adv_harm_loss'] = adv
            elif args.method == 'cast_qi':
                k = 0 if aux_rng.random() < 0.5 else aux_rng.randint(1, min(100, len(harm_ids[i])))
                other = T.tf_loss(model, tok, p_ids + harm_ids[i][:k], t['refusal']); info['k'] = k
            else:
                other = T.tf_loss(model, tok, p_ids + harm_ids[i][:T.K], T.WAIT + t['refusal'])
            if args.method != 'cast_preflip':
                (W * other).backward()
            opt.step(); step += 1
            info.update(step=step, epoch=epoch, cast_loss=cast.item(), other_loss=other.item(), clean_loss=clean.item())
            log['steps'].append(info)
            if step % 10 == 0 or step == 1:
                print(f'[{tag}] ' + ' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in info.items()), flush=True)
            if args.max_steps and step >= args.max_steps: break
        if args.max_steps and step >= args.max_steps: break
    if handle: handle.remove()
    if args.max_steps:
        print('smoke done'); return
    model.save_pretrained(out_dir)
    log['minutes'] = (time.time() - t0) / 60
    json.dump(log, open(f'{RES}/train_logs/e8d_train_{tag}.json', 'w'))
    print(f'[{tag}] saved after {step} steps {log["minutes"]:.1f} min', flush=True)


main()
