"""E13: the controlled recipe study (E7) redone at 7-8B: Llama-3.1-8B and Qwen2.5-7B base -> SFT on the same nested
safety+benign mixtures (e7 data: sft_1000 / sft_5000 / sft_20000).  Same recipe as e7_train.py:
  global batch 16, AdamW(0.9, 0.95), wd 0, clip 1.0, 5% warmup + cosine to 0.1x, maxlen 512, loss on response tokens.
  full : lr 1e-5, fp32 master weights, bf16 compute, FSDP full-shard over all visible GPUs (torchrun), activation ckpt.
  lora : lr 1e-4, rank r, alpha 2r, all attn+MLP projections, bf16 base / fp32 adapters, single GPU; merged before saving.
Llama-3.1-8B base ships no chat template: we use the Instruct template with the leading bos removed (tokenizer at
TOK_LLAMA, so encoding with add_special_tokens=True gives exactly one BOS, here and in the sweep).
  torchrun --nproc_per_node 4 e13_train.py --name l31_full_5k1ep --model llama31 --peft none --data sft_5000 --epochs 1
  python e13_train.py --name l31_lora8_5k1ep --model llama31 --peft lora --rank 8 --data sft_5000 --epochs 1
Output: $CAST_WORK/e13/ckpt/<name>/final (bf16 HF dir + tokenizer) and train_log.json.
"""
import argparse, functools, json, math, os, random, sys, time
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = f'{os.environ.get("CAST_WORK", "work")}/e13'
DATA = f'{os.environ.get("CAST_WORK", "work")}/e7/data'
TOK_LLAMA = f'{ROOT}/tok_llama31'
MODELS = {'llama31': ('meta-llama/Llama-3.1-8B', TOK_LLAMA), 'qwen7': ('Qwen/Qwen2.5-7B', 'Qwen/Qwen2.5-7B')}

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--model', required=True, choices=list(MODELS))
ap.add_argument('--peft', default='none'); ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--data', required=True); ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--bs', type=int, default=16); ap.add_argument('--mb', type=int, default=4); ap.add_argument('--maxlen', type=int, default=512); ap.add_argument('--max_steps', type=int, default=0)
a = ap.parse_args()

dist_on = int(os.environ.get('WORLD_SIZE', '1')) > 1
if dist_on:
    dist.init_process_group('nccl'); rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
else:
    rank, world = 0, 1
dev = torch.device('cuda', torch.cuda.current_device())
is0 = rank == 0
out = f'{ROOT}/ckpt/{a.name}'
if os.path.exists(f'{out}/final/config.json'):
    if is0: print('done already', out)
    sys.exit(0)
os.makedirs(out, exist_ok=True)
torch.manual_seed(a.seed); random.seed(a.seed)
base_id, tok_id = MODELS[a.model]
tok = AutoTokenizer.from_pretrained(tok_id)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

rows = json.load(open(f'{DATA}/{a.data}.json'))


def enc(p, r):
    pr = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template([{'role': 'user', 'content': p}, {'role': 'assistant', 'content': r}], tokenize=False)
    pi = tok(pr)['input_ids']; fi = tok(full)['input_ids']
    if fi[:len(pi)] != pi:
        fi = pi + tok(r, add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
    fi = fi[:a.maxlen]
    return fi, ([-100] * len(pi) + fi[len(pi):])[:len(fi)]


data = [enc(r['prompt'], r['response']) for r in rows]
assert a.bs % world == 0
per_rank = a.bs // world
mb = min(a.mb, per_rank)
lr = 1e-5 if a.peft == 'none' else 1e-4
steps_per_epoch = len(data) // a.bs
total = steps_per_epoch * a.epochs
if a.max_steps: total = min(total, a.max_steps)
warm = max(1, int(.05 * total))
sched = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.9 + 0.1
if is0: print(f'{a.name}: n={len(data)} steps={total} lr={lr} world={world} per_rank={per_rank} mb={mb}', flush=True)

if a.peft == 'none':
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType, FullStateDictConfig
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float32)
    model.config.use_cache = False
    layer_cls = type(model.model.layers[0])
    model = FSDP(model, auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls}),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.bfloat16),
                 sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=dev, use_orig_params=True, limit_all_gathers=True)
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
                                   check_fn=lambda m: isinstance(m, layer_cls))
else:
    from peft import LoraConfig, get_peft_model
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type='CAUSAL_LM',
                           target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for _, p_ in model.named_parameters():
        if p_.requires_grad: p_.data = p_.data.float()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))


def collate(seqs):
    L = max(len(x) for x, _ in seqs)
    ids = torch.full((len(seqs), L), pad_id); lab = torch.full((len(seqs), L), -100); att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def save():
    d = f'{out}/final'
    if a.peft == 'none':
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            sd = model.state_dict()
        if is0:
            sd = {k.replace('_fsdp_wrapped_module.', '').replace('_checkpoint_wrapped_module.', ''): v.to(torch.bfloat16) for k, v in sd.items()}
            m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected and all('lm_head' in k for k in missing), (missing[:5], unexpected[:5])
            m.save_pretrained(d); tok.save_pretrained(d)
    else:
        m = model.merge_and_unload()
        m = m.to(torch.bfloat16); m.save_pretrained(d); tok.save_pretrained(d)
    if dist_on: dist.barrier()


order = []
for ep in range(a.epochs):
    idx = list(range(len(data))); random.Random(a.seed + ep).shuffle(idx); order += idx[:steps_per_epoch * a.bs]
log = []; t0 = time.time(); model.train()
for step in range(total):
    for g in opt.param_groups: g['lr'] = lr * sched(step)
    batch = [data[i] for i in order[step * a.bs:(step + 1) * a.bs]][rank * per_rank:(rank + 1) * per_rank]
    tl = torch.zeros((), device=dev)
    for j in range(0, per_rank, mb):
        ids, lab, att = collate(batch[j:j + mb])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=att).logits
        lg = logits[:, :-1].float(); t = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), ignore_index=-100) * (len(batch[j:j + mb]) / per_rank)
        loss.backward(); tl += loss.detach()
    gn = model.clip_grad_norm_(1.0) if a.peft == 'none' else torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    if dist_on: dist.all_reduce(tl); tl /= world
    log.append(dict(step=step + 1, loss=tl.item(), gnorm=float(gn), lr=lr * sched(step)))
    if is0 and ((step + 1) % 10 == 0 or step == 0):
        print(f'step {step+1}/{total} loss {tl.item():.4f} gn {float(gn):.2f} {time.time()-t0:.0f}s', flush=True)
model.eval(); save()
if is0:
    json.dump(dict(args=vars(a), lr=lr, total=total, log=log, secs=time.time() - t0), open(f'{out}/train_log.json', 'w'))
    print('DONE', out, flush=True)
if dist_on: dist.destroy_process_group()
