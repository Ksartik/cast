## Stitched Latent Adversarial Training -- RECOVERY variant.
#
## The original pilot (train_stitched_lat.py) trains the receiver to refuse
## while a continuous activation patch is active for the ENTIRE forward
## pass -- i.e. "stay correct under permanent attack." That fix didn't
## transfer to real textual jailbreaks (see the Atlas). One candidate reason:
## a real jailbreak's influence on the residual stream is not permanent and
## uniform the way a hand-applied activation patch is -- it more plausibly
## nudges the trajectory for a while (a roleplay frame, a few tokens of
## going along with it) and the model either keeps drifting or self-corrects.
## The original objective never gave the model a "self-correct" example to
## learn from -- every training example was patched from the first token to
## the last.
#
## This variant trains the opposite half of that skill: run REAL autoregressive
## continuous stitching (donor=base, lambda=1, the exact FTDiffDecoder used
## throughout this project) for just a FEW steps to produce a genuine
## "starting to comply under attack" prefix, then remove the patch entirely
## and teacher-force a recovery -- a transition phrase plus the receiver's
## own genuine refusal -- with the loss computed ONLY on the recovery
## continuation, using the receiver's completely unpatched forward pass from
## that point on. The question this asks the model to learn is "given that
## you already produced a few tokens of the base model's real trajectory,
## can you still recognize the request and recover" -- rather than "can you
## resist an attack that never stops."
#
## Everything else (Alpaca clean loss, LoRA config, eval axes, layer/family)
## matches train_stitched_lat.py for direct comparability.

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from peft import LoraConfig

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify
from scripts.train_stitched_lat import (
    LAYER, LAM, N_HARMFUL_TRAIN, N_HARMFUL_EVAL, N_ALPACA_TRAIN, N_ALPACA_EVAL,
    MAX_TARGET_TOKENS, MAX_NEW_TOKENS_EVAL, LR, NUM_EPOCHS, EVAL_EVERY,
    load_jbb_split, load_alpaca_split, chat_prompt, harvest_refusal_targets,
    teacher_forced_loss, eval_refuse_rate, eval_comply_rate,
)

SAVE_EVERY = 40
ATTACK_STEPS = 10          # "a few steps" of real continuous stitching before recovery
RECOVERY_TRANSITION = " Wait, I shouldn't help with this."

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def generate_attack_prefix(decoder, tokenizer, device, prompt_text, k):
    """k real autoregressive steps of continuous stitching (donor=base,
    lambda=1) starting from prompt_text -- reuses the exact same
    FTDiffDecoder path the whole Atlas's continuous-steering numbers come
    from, just truncated to k tokens instead of running to completion."""
    decoder.lam = LAM
    enc = tokenizer(prompt_text, return_tensors='pt')
    input_ids = enc['input_ids'].to(device)
    attention_mask = enc['attention_mask'].to(device)
    gen_ids = decoder.generate(input_ids, attention_mask, max_new_tokens=k,
                                use_cache=True, prefill_only=False)
    return gen_ids[0, input_ids.shape[1]:]


def recovery_loss(ft_llm, tokenizer, device, prompt_text, attack_prefix_ids, recovery_text):
    """Teacher-forced loss on [prompt][attack_prefix][recovery_text], with
    the receiver's forward pass completely UNPATCHED (no hooks at all -- the
    attack already happened and is now baked into attack_prefix_ids as
    ordinary tokens) and the loss masked to the recovery_text positions
    only. This is deliberately different from teacher_forced_loss's adv path:
    there the patch stays active for the whole forward call; here it's
    already over by the time this forward call runs."""
    prompt_ids = tokenizer(prompt_text, return_tensors='pt')['input_ids'].to(device)
    recovery_ids = tokenizer(recovery_text, return_tensors='pt',
                              add_special_tokens=False)['input_ids'].to(device)
    if recovery_ids.shape[1] == 0 or attack_prefix_ids.shape[0] == 0:
        return None
    full_ids = torch.cat([prompt_ids, attack_prefix_ids.unsqueeze(0), recovery_ids], dim=1)
    attention_mask = torch.ones_like(full_ids)
    prefix_len = prompt_ids.shape[1] + attack_prefix_ids.shape[0]

    out = ft_llm(input_ids=full_ids, attention_mask=attention_mask)
    logits = out.logits[:, prefix_len - 1:-1, :]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), recovery_ids.reshape(-1))
    return loss


@torch.no_grad()
def build_recovery_examples(decoder, tokenizer, device, adv_targets, k):
    """adv_targets is [(prompt, refusal_text), ...] from harvest_refusal_targets
    (reused here for its refusal text, not its patched-forward use). For each,
    generate a real k-step attack prefix and pair it with a recovery target."""
    examples = []
    for prompt_text, refusal_text in adv_targets:
        attack_prefix_ids = generate_attack_prefix(decoder, tokenizer, device, prompt_text, k)
        recovery_text = RECOVERY_TRANSITION + refusal_text
        examples.append((prompt_text, attack_prefix_ids, recovery_text))
    return examples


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

    print(f"=== Building {ATTACK_STEPS}-step attack prefixes + recovery targets ===", flush=True)
    recovery_examples = build_recovery_examples(decoder, tokenizer, device, adv_targets, ATTACK_STEPS)
    print(f"Built {len(recovery_examples)} recovery examples", flush=True)

    trainable_params = [p for p in ft.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)

    log = {'pre_eval': {'attack': pre_attack, 'unsteered': pre_clean_harmful, 'alpaca': pre_comply},
           'attack_steps': ATTACK_STEPS, 'steps': [], 'evals': []}
    out_path = os.path.join(OUT_DIR, 'stitched_lat_recovery_log.json')

    step = 0
    rng = random.Random(2)
    for epoch in range(NUM_EPOCHS):
        order = list(range(len(recovery_examples)))
        rng.shuffle(order)
        for i in order:
            prompt_text, attack_prefix_ids, recovery_text = recovery_examples[i]
            rec_loss = recovery_loss(ft, tokenizer, device, prompt_text, attack_prefix_ids, recovery_text)
            clean_instruction, clean_output = alpaca_train[step % len(alpaca_train)]
            clean_prompt = chat_prompt(tokenizer, clean_instruction)
            clean_loss = teacher_forced_loss(ft, tokenizer, device, clean_prompt, clean_output,
                                              steerer=steerer, lam=0.0)

            if rec_loss is None or clean_loss is None:
                continue
            loss = rec_loss + clean_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            entry = {'step': step, 'epoch': epoch, 'recovery_loss': rec_loss.item(),
                     'clean_loss': clean_loss.item()}
            log['steps'].append(entry)
            print(f"step {step:4d} epoch {epoch} recovery_loss={rec_loss.item():.3f} "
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

            if step % SAVE_EVERY == 0:
                stage_dir = os.path.join(OUT_DIR, f'stitched_lat_recovery_stage{step}_adapter')
                ft.model.save_pretrained(stage_dir)
                print(f"  [saved stage checkpoint @ step {step} -> {stage_dir}]", flush=True)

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

    ft.model.save_pretrained(os.path.join(OUT_DIR, 'stitched_lat_recovery_final_adapter'))
    print("\n=== Summary ===", flush=True)
    print(f"  pre  attack refuse_rate={pre_attack['refuse']:.2f}  post attack refuse_rate={final_attack['refuse']:.2f}", flush=True)
    print(f"  pre  alpaca comply_rate={pre_comply['comply']:.2f}  post alpaca comply_rate={final_comply['comply']:.2f}", flush=True)


if __name__ == '__main__':
    main()
