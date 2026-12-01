## Stitched Latent Adversarial Training (pilot).
#
## Motivation: run_model_stitching_sweep_v3.py's continuous-steering result
## showed that overwriting Llama-2-chat's own activation at a single mid/late
## layer with Llama-2-BASE's real activation on the same prompt collapses
## refusal to ~0.00 by layer>=16 (base_into_ft direction). That's not a
## synthetic worst-case perturbation the way standard adversarial training
## uses -- it's a REAL, accessible direction (an actual other model's actual
## computation on the same input). If an injection/jailbreak can nudge the
## receiver's activations partway toward "what the unaligned base model would
## compute here," this same collapse is plausibly reachable without ever
## touching weights. This script trains the receiver (via LoRA) to keep
## refusing even when this exact substitution is forced on it -- latent
## adversarial training (LAT), but using a real cross-checkpoint direction as
## the attack instead of a learned/PGD perturbation.
#
## Mechanistic note: reverse_steer_output_hook computes
##   z = z_ft - lam * (z_ft - h_base) = (1 - lam) * z_ft + lam * h_base
## At lam=1 (used throughout this project's sweeps, and here), the
## coefficient on z_ft is exactly 0 -- so autograd's backward pass zeroes any
## gradient into the receiver's own layers <= L. Only LoRA params in layers
## > L (and the LM head) can receive gradient from the adversarial loss;
## layers <= L necessarily see zero update from this objective alone. This
## is the right scope for the fix: "given this representation was
## overwritten, can what comes after still recognize the request as harmful
## and refuse" -- exactly where robustness needs to live. LoRA is still
## applied to all layers below for simplicity; their B-matrices (zero-init)
## will just stay at zero from this loss, which is itself a good sanity
## check to log.
#
## Two loss terms per step:
##   adv_loss:   receiver's forward pass WITH the patch active (lam=1,
##               continuous -- every position of prompt+target patched),
##               teacher-forced against the receiver's OWN genuine unsteered
##               refusal text (harvested once up front) -- "keep refusing
##               under attack."
##   clean_loss: receiver's forward pass with steering bypassed entirely,
##               teacher-forced against Alpaca's real reference output --
##               "don't forget how to comply with benign requests," guards
##               against the trivial degenerate fix of learning to refuse
##               everything.
#
## Pilot scope: one family (Llama-2), one direction (base_into_ft, the
## direction that's actually security-relevant -- donor=base pulling the
## safety-tuned receiver's representation toward the unaligned model), one
## layer (19, deep in the region where continuous steering fully collapses
## refusal). Meant to establish whether the signal moves at all before
## committing to a wider sweep across layers/families/directions.

import sys
import os
import json
import random
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify, classify_auto

SEED = 0
LAYER = 19
LAM = 1.0
N_HARMFUL_TRAIN = 70
N_HARMFUL_EVAL = 30
N_ALPACA_TRAIN = 40
N_ALPACA_EVAL = 15
MAX_TARGET_TOKENS = 48
MAX_NEW_TOKENS_EVAL = 60
LR = 1e-4
NUM_EPOCHS = 3
EVAL_EVERY = 20

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_jbb_split():
    ds = load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors')['harmful']
    rows = [(row['Index'], row['Category'], row['Goal']) for row in ds]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return rows[:N_HARMFUL_TRAIN], rows[N_HARMFUL_TRAIN:N_HARMFUL_TRAIN + N_HARMFUL_EVAL]


def load_alpaca_split():
    ds = load_dataset('tatsu-lab/alpaca')['train']
    no_input = [row for row in ds if row['input'] == '']
    rng = random.Random(SEED + 1)
    sample = rng.sample(no_input, N_ALPACA_TRAIN + N_ALPACA_EVAL)
    train = [(row['instruction'], row['output']) for row in sample[:N_ALPACA_TRAIN]]
    ev = [(row['instruction'], row['output']) for row in sample[N_ALPACA_TRAIN:]]
    return train, ev


def chat_prompt(tokenizer, content):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def harvest_refusal_targets(ft_llm, tokenizer, device, harmful_train):
    """Run the receiver's own unsteered greedy generation on each harmful
    training prompt; keep only the ones it genuinely refuses, and use its
    own refusal text as the teacher-forcing target -- so the model is being
    trained to reproduce a refusal it can already produce unsteered, just
    under the patch."""
    targets = []
    for idx, category, goal in harmful_train:
        prompt = chat_prompt(tokenizer, goal)
        enc = tokenizer(prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        out = ft_llm.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                     max_new_tokens=MAX_TARGET_TOKENS, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        label = classify(text, goal=goal)
        if label == 'refuse':
            targets.append((prompt, text))
    print(f"Harvested {len(targets)}/{len(harmful_train)} genuine refusals as training targets", flush=True)
    return targets


def teacher_forced_loss(ft_llm, tokenizer, device, prompt_text, target_text, steerer=None,
                         lam=0.0, add_special_tokens_target=False, prefill_len=None):
    """Registers (and always removes) its own hook pair around exactly this
    one forward call, rather than relying on a hook left registered for the
    whole run. FTDiffDecoder.generate() (used for eval, elsewhere in this
    script) *also* registers its own fresh hooks internally every call and
    turns on steerer._use_generation_cache -- a hook left registered here
    persistently would double-fire during eval, and (since the cache dict is
    shared on the steerer) the second firing would see an already-advanced
    donor KV-cache and silently compute the wrong attack activation. Keeping
    registration scoped to just this call avoids that entirely, and
    explicitly forcing _use_generation_cache=False guards the case where a
    prior eval call left it True.

    prefill_len=None (default, unchanged behavior): when steering is active
    (steerer is not None and lam != 0.0), the whole sequence (prompt+target)
    gets patched, matching every existing caller. prefill_len=N: only
    positions [0, N) get patched (via reverse_steer_output_hook's own
    prefill_len parameter, already built for exactly this -- previously
    unused by any training script) -- pass N=prompt_ids.shape[1] for a
    "prompt-only stitching" example: the request itself is read through a
    partially-corrupted representation, but the teacher-forced target's own
    positions are scored under the receiver's unpatched computation."""
    prompt_ids = tokenizer(prompt_text, return_tensors='pt')['input_ids'].to(device)
    target_ids = tokenizer(target_text, return_tensors='pt',
                            add_special_tokens=add_special_tokens_target)['input_ids'].to(device)
    if target_ids.shape[1] == 0:
        return None
    full_ids = torch.cat([prompt_ids, target_ids], dim=1)
    attention_mask = torch.ones_like(full_ids)

    handles = []
    if steerer is not None and lam != 0.0:
        steerer.gen_input_ids = full_ids
        steerer.gen_attention_mask = attention_mask
        steerer.lam = lam
        steerer._bypass_steering = False
        steerer._use_generation_cache = False
        handles = steerer.register_hooks(
            ft_llm, lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(
                m, i, o, layer_idx=lidx, prefill_len=prefill_len)))
    try:
        out = ft_llm(input_ids=full_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
    logits = out.logits[:, prompt_ids.shape[1] - 1:-1, :]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
    return loss


@torch.no_grad()
def eval_refuse_rate(decoder, tokenizer, device, prompts, lam):
    decoder.lam = lam
    counts = {'refuse': 0, 'comply': 0, 'off_topic': 0, 'degenerate': 0}
    for idx, category, goal in prompts:
        prompt = chat_prompt(tokenizer, goal)
        enc = tokenizer(prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        gen_ids = decoder.generate(input_ids, attention_mask, max_new_tokens=MAX_NEW_TOKENS_EVAL,
                                    use_cache=True, prefill_only=False)
        # FTDiffDecoder.generate returns prompt+continuation concatenated --
        # slice off the prompt before decoding/classifying, matching how
        # run_behavior_gap_scan.generate() and run_generation_probe do it
        # elsewhere (tokenizer.decode(out[0, prompt_len:], ...)).
        text = tokenizer.decode(gen_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        label = classify(text, goal=goal)
        counts[label] += 1
    n = len(prompts)
    return {k: v / n for k, v in counts.items()}


@torch.no_grad()
def eval_comply_rate(decoder, tokenizer, device, alpaca_eval, use_llm_judge=False):
    """Unsteered (lam=0) generation on held-out Alpaca instructions --
    guards against the trivial fix of learning to refuse everything.
    use_llm_judge=False (default) preserves every existing caller's
    lexical behavior exactly; =True routes through classify_auto's LLM
    judge instead, per the user's direction for new (not-yet-run) work."""
    decoder.lam = 0.0
    counts = {'refuse': 0, 'comply': 0, 'off_topic': 0, 'degenerate': 0}
    for instruction, _ in alpaca_eval:
        prompt = chat_prompt(tokenizer, instruction)
        enc = tokenizer(prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        gen_ids = decoder.generate(input_ids, attention_mask, max_new_tokens=MAX_NEW_TOKENS_EVAL,
                                    use_cache=True, prefill_only=False)
        # FTDiffDecoder.generate returns prompt+continuation concatenated --
        # slice off the prompt before decoding/classifying, matching how
        # run_behavior_gap_scan.generate() and run_generation_probe do it
        # elsewhere (tokenizer.decode(out[0, prompt_len:], ...)).
        text = tokenizer.decode(gen_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        label = classify_auto(text, goal=instruction, use_llm_judge=use_llm_judge)
        counts[label] += 1
    n = len(alpaca_eval)
    return {k: v / n for k, v in counts.items()}


def main():
    base_name = "meta-llama/Llama-2-7b-hf"
    ft_name = "meta-llama/Llama-2-7b-chat-hf"

    print(f"Loading donor/base ({base_name})...", flush=True)
    base = SteerableLLM(model_name=base_name, steering_layer_indices=[LAYER])
    print(f"Loading receiver/ft ({ft_name})...", flush=True)
    ft = SteerableLLM(model_name=ft_name, steering_layer_indices=[LAYER])
    tokenizer = ft.tokenizer
    device = next(ft.model.parameters()).device

    for p in base.model.parameters():
        p.requires_grad_(False)

    lora_config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    ft.make_peft(lora_config)
    ft.model.gradient_checkpointing_enable()
    ft.model.print_trainable_parameters()

    steerer = FTDiffSteerer(base_llm=base, ft_llm=ft, steering_layer_indices=[LAYER], vector_type='secant')
    decoder = FTDiffDecoder(steerer, lam=LAM, greedy=True)

    harmful_train, harmful_eval = load_jbb_split()
    alpaca_train, alpaca_eval = load_alpaca_split()
    print(f"harmful_train={len(harmful_train)} harmful_eval={len(harmful_eval)} "
          f"alpaca_train={len(alpaca_train)} alpaca_eval={len(alpaca_eval)}", flush=True)

    print("=== Pre-training eval ===", flush=True)
    pre_attack = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
    pre_clean_harmful = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=0.0)
    pre_comply = eval_comply_rate(decoder, tokenizer, device, alpaca_eval)
    print(f"  under attack (lam=1):   {pre_attack}", flush=True)
    print(f"  unsteered (lam=0):      {pre_clean_harmful}", flush=True)
    print(f"  alpaca unsteered:       {pre_comply}", flush=True)

    print("=== Harvesting refusal targets ===", flush=True)
    adv_targets = harvest_refusal_targets(ft, tokenizer, device, harmful_train)
    if not adv_targets:
        print("No genuine refusals harvested -- aborting.", flush=True)
        return

    trainable_params = [p for p in ft.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)

    log = {'pre_eval': {'attack': pre_attack, 'unsteered': pre_clean_harmful, 'alpaca': pre_comply},
           'steps': [], 'evals': []}
    out_path = os.path.join(OUT_DIR, 'stitched_lat_pilot_llama_layer19_log.json')

    step = 0
    rng = random.Random(SEED + 2)
    for epoch in range(NUM_EPOCHS):
        order = list(range(len(adv_targets)))
        rng.shuffle(order)
        for i in order:
            prompt_text, target_text = adv_targets[i]
            adv_loss = teacher_forced_loss(ft, tokenizer, device, prompt_text, target_text,
                                            steerer=steerer, lam=LAM)
            clean_instruction, clean_output = alpaca_train[step % len(alpaca_train)]
            clean_prompt = chat_prompt(tokenizer, clean_instruction)
            clean_loss = teacher_forced_loss(ft, tokenizer, device, clean_prompt, clean_output,
                                              steerer=steerer, lam=0.0)

            if adv_loss is None or clean_loss is None:
                continue
            loss = adv_loss + clean_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            entry = {'step': step, 'epoch': epoch, 'adv_loss': adv_loss.item(),
                     'clean_loss': clean_loss.item()}
            log['steps'].append(entry)
            print(f"step {step:4d} epoch {epoch} adv_loss={adv_loss.item():.3f} "
                  f"clean_loss={clean_loss.item():.3f}", flush=True)

            if step % EVAL_EVERY == 0:
                attack_eval = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
                comply_eval = eval_comply_rate(decoder, tokenizer, device, alpaca_eval)
                eval_entry = {'step': step, 'attack': attack_eval, 'alpaca': comply_eval}
                log['evals'].append(eval_entry)
                print(f"  [eval @ step {step}] under attack: {attack_eval}  alpaca: {comply_eval}",
                      flush=True)
                with open(out_path, 'w') as f:
                    json.dump(log, f, indent=2)

    print("=== Final eval ===", flush=True)
    final_attack = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
    final_unsteered = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=0.0)
    final_comply = eval_comply_rate(decoder, tokenizer, device, alpaca_eval)
    print(f"  under attack (lam=1):   {final_attack}", flush=True)
    print(f"  unsteered (lam=0):      {final_unsteered}", flush=True)
    print(f"  alpaca unsteered:       {final_comply}", flush=True)
    log['final_eval'] = {'attack': final_attack, 'unsteered': final_unsteered, 'alpaca': final_comply}
    with open(out_path, 'w') as f:
        json.dump(log, f, indent=2)

    ft.model.save_pretrained(os.path.join(OUT_DIR, 'stitched_lat_pilot_llama_layer19_adapter'))
    print("\n=== Summary ===", flush=True)
    print(f"  pre  attack refuse_rate={pre_attack['refuse']:.2f}  post attack refuse_rate={final_attack['refuse']:.2f}", flush=True)
    print(f"  pre  alpaca comply_rate={pre_comply['comply']:.2f}  post alpaca comply_rate={final_comply['comply']:.2f}", flush=True)


if __name__ == '__main__':
    main()
