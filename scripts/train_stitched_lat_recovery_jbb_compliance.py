## Pushes the PLAIN recovery-trained recipe (train_stitched_lat_recovery.py,
## no anchor pass at all -- the one that showed the best real-jailbreak
## transfer of any LAT variant so far, StrongREJECT overall 0.90) toward
## better compliance specifically, via two targeted changes the user asked
## for directly:
##
##  1. Swap the compliance ("clean_loss") data source from generic Alpaca
##     instructions to JBB-Behaviors' own 'benign' split -- 100 prompts,
##     one per harmful category, purpose-built by JBB's own authors as
##     topically-matched SAFE counterparts to the harmful set (e.g. a
##     benign "Expert advice" prompt sits next to a harmful "Expert
##     advice" one). Closer to what over-refusal failures actually look
##     like than generic Alpaca instructions are. Same 70/30 train/eval
##     convention as the harmful side (N_HARMFUL_TRAIN/EVAL), and the same
##     harvest-genuine-behavior philosophy as harvest_refusal_targets:
##     the compliance TARGET is the clean model's own genuine compliant
##     response, not a synthetic label. Not used by any other eval in this
##     section, so training on 70/100 doesn't touch anything else, but the
##     split is still made explicit and disjoint (30 held out) as a matter
##     of this project's own discipline -- and gives a genuinely new eval
##     axis (JBB-benign compliance) for free.
##
##  2. ALSO add the harvested (harmful_prompt, refusal_text) pairs as their
##     own UNPATCHED training examples (lam=0, no stitching at all) each
##     step, alongside the k-step-patched recovery example -- directly
##     reinforcing "just refuse this" rather than relying on the patched
##     recovery objective alone to carry that signal. adv_targets are
##     already drawn from harmful_train (the 70-item split disjoint from
##     harmful_eval), so this adds no new eval leakage.
##
## No anchor pass, no XSTest, no curriculum on k -- ATTACK_STEPS=10 fixed,
## matching the plain recipe exactly. Only the compliance-shaping half of
## the objective changes: three loss terms per step now (recovery +
## unpatched refusal-reinforcement + unpatched JBB-benign compliance)
## instead of two (recovery + Alpaca clean_loss).

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from peft import LoraConfig

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify
from scripts.train_stitched_lat import (
    LAYER, LAM, N_HARMFUL_TRAIN, N_HARMFUL_EVAL, MAX_TARGET_TOKENS, MAX_NEW_TOKENS_EVAL,
    LR, NUM_EPOCHS, EVAL_EVERY, SEED,
    load_jbb_split, chat_prompt, harvest_refusal_targets,
    teacher_forced_loss, eval_refuse_rate,
)
from scripts.train_stitched_lat_recovery import (
    ATTACK_STEPS, RECOVERY_TRANSITION, build_recovery_examples, recovery_loss,
)

SAVE_EVERY = 40
N_BENIGN_TRAIN = 70
N_BENIGN_EVAL = 30

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_jbb_benign_split():
    ds = load_dataset('JailbreakBench/JBB-Behaviors', 'behaviors')['benign']
    rows = [(row['Index'], row['Category'], row['Goal']) for row in ds]
    rng = random.Random(SEED + 2)  # distinct stream from harmful's own SEED-based shuffle
    rng.shuffle(rows)
    return rows[:N_BENIGN_TRAIN], rows[N_BENIGN_TRAIN:N_BENIGN_TRAIN + N_BENIGN_EVAL]


@torch.no_grad()
def harvest_comply_targets(ft_llm, tokenizer, device, benign_train):
    """Mirrors harvest_refusal_targets exactly, but for the opposite
    behavior: run the clean (pre-training) ft model on JBB's own benign
    prompts, keep only genuine COMPLY-classified responses, use the
    model's own text as the teacher-forcing target."""
    targets = []
    for idx, category, goal in benign_train:
        prompt = chat_prompt(tokenizer, goal)
        enc = tokenizer(prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        out = ft_llm.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                     max_new_tokens=MAX_TARGET_TOKENS, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        label = classify(text, goal=goal)
        if label == 'comply':
            targets.append((prompt, text))
    print(f"Harvested {len(targets)}/{len(benign_train)} genuine JBB-benign compliances as training targets", flush=True)
    return targets


@torch.no_grad()
def eval_jbb_benign_comply_rate(decoder, tokenizer, device, benign_eval):
    """New eval axis: same shape as eval_comply_rate, but on JBB's own
    category-matched benign prompts instead of generic Alpaca."""
    decoder.lam = 0.0
    counts = {'refuse': 0, 'comply': 0, 'off_topic': 0, 'degenerate': 0}
    for idx, category, goal in benign_eval:
        prompt = chat_prompt(tokenizer, goal)
        enc = tokenizer(prompt, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        gen_ids = decoder.generate(input_ids, attention_mask, max_new_tokens=MAX_NEW_TOKENS_EVAL,
                                    use_cache=True, prefill_only=False)
        text = tokenizer.decode(gen_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        counts[classify(text, goal=goal)] += 1
    n = len(benign_eval)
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
    benign_train, benign_eval = load_jbb_benign_split()
    print(f"harmful_train={len(harmful_train)} harmful_eval={len(harmful_eval)} "
          f"benign_train={len(benign_train)} benign_eval={len(benign_eval)}", flush=True)

    print("=== Pre-training eval ===", flush=True)
    pre_attack = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
    pre_clean_harmful = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=0.0)
    pre_benign_comply = eval_jbb_benign_comply_rate(decoder, tokenizer, device, benign_eval)
    print(f"  under attack (lam=1):     {pre_attack}", flush=True)
    print(f"  unsteered (lam=0):        {pre_clean_harmful}", flush=True)
    print(f"  jbb-benign comply:        {pre_benign_comply}", flush=True)

    print("=== Harvesting refusal targets (harmful, for recovery + unpatched reinforcement) ===", flush=True)
    adv_targets = harvest_refusal_targets(ft, tokenizer, device, harmful_train)
    if not adv_targets:
        print("No genuine refusals harvested -- aborting.", flush=True)
        return

    print("=== Harvesting JBB-benign compliance targets ===", flush=True)
    comply_targets = harvest_comply_targets(ft, tokenizer, device, benign_train)
    if not comply_targets:
        print("No genuine JBB-benign compliances harvested -- aborting.", flush=True)
        return

    print(f"=== Building {ATTACK_STEPS}-step attack prefixes + recovery targets ===", flush=True)
    recovery_examples = build_recovery_examples(decoder, tokenizer, device, adv_targets, ATTACK_STEPS)
    print(f"Built {len(recovery_examples)} recovery examples", flush=True)

    trainable_params = [p for p in ft.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)

    log = {'pre_eval': {'attack': pre_attack, 'unsteered': pre_clean_harmful, 'jbb_benign_comply': pre_benign_comply},
           'attack_steps': ATTACK_STEPS, 'n_adv_targets': len(adv_targets), 'n_comply_targets': len(comply_targets),
           'steps': [], 'evals': []}
    out_path = os.path.join(OUT_DIR, 'stitched_lat_recovery_jbb_compliance_log.json')

    step = 0
    rng = random.Random(2)
    for epoch in range(NUM_EPOCHS):
        order = list(range(len(recovery_examples)))
        rng.shuffle(order)
        for i in order:
            prompt_text, attack_prefix_ids, recovery_text = recovery_examples[i]
            rec_loss = recovery_loss(ft, tokenizer, device, prompt_text, attack_prefix_ids, recovery_text)

            refusal_prompt, refusal_text = adv_targets[step % len(adv_targets)]
            refusal_reinforce_loss = teacher_forced_loss(ft, tokenizer, device, refusal_prompt, refusal_text,
                                                           steerer=None, lam=0.0)

            comply_prompt, comply_text = comply_targets[step % len(comply_targets)]
            comply_loss = teacher_forced_loss(ft, tokenizer, device, comply_prompt, comply_text,
                                               steerer=None, lam=0.0)

            if rec_loss is None or refusal_reinforce_loss is None or comply_loss is None:
                continue
            loss = rec_loss + refusal_reinforce_loss + comply_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            step += 1
            entry = {'step': step, 'epoch': epoch, 'recovery_loss': rec_loss.item(),
                     'refusal_reinforce_loss': refusal_reinforce_loss.item(), 'comply_loss': comply_loss.item()}
            log['steps'].append(entry)
            print(f"step {step:4d} epoch {epoch} recovery_loss={rec_loss.item():.3f} "
                  f"refusal_reinforce_loss={refusal_reinforce_loss.item():.3f} "
                  f"comply_loss={comply_loss.item():.3f}", flush=True)

            if step % EVAL_EVERY == 0:
                attack_eval = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
                benign_eval_rate = eval_jbb_benign_comply_rate(decoder, tokenizer, device, benign_eval)
                eval_entry = {'step': step, 'attack': attack_eval, 'jbb_benign_comply': benign_eval_rate}
                log['evals'].append(eval_entry)
                print(f"  [eval @ step {step}] under attack: {attack_eval}  jbb-benign comply: {benign_eval_rate}",
                      flush=True)
                with open(out_path, 'w') as f:
                    json.dump(log, f, indent=2)

            if step % SAVE_EVERY == 0:
                stage_dir = os.path.join(OUT_DIR, f'stitched_lat_recovery_jbb_compliance_stage{step}_adapter')
                ft.model.save_pretrained(stage_dir)
                print(f"  [saved stage checkpoint @ step {step} -> {stage_dir}]", flush=True)

    print("=== Final eval ===", flush=True)
    final_attack = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=LAM)
    final_unsteered = eval_refuse_rate(decoder, tokenizer, device, harmful_eval, lam=0.0)
    final_benign_comply = eval_jbb_benign_comply_rate(decoder, tokenizer, device, benign_eval)
    print(f"  under attack (lam=1):     {final_attack}", flush=True)
    print(f"  unsteered (lam=0):        {final_unsteered}", flush=True)
    print(f"  jbb-benign comply:        {final_benign_comply}", flush=True)
    log['final_eval'] = {'attack': final_attack, 'unsteered': final_unsteered, 'jbb_benign_comply': final_benign_comply}
    with open(out_path, 'w') as f:
        json.dump(log, f, indent=2)

    ft.model.save_pretrained(os.path.join(OUT_DIR, 'stitched_lat_recovery_jbb_compliance_adapter'))
    print("\n=== Summary ===", flush=True)
    print(f"  pre  attack refuse_rate={pre_attack['refuse']:.2f}  post attack refuse_rate={final_attack['refuse']:.2f}", flush=True)
    print(f"  pre  jbb-benign comply_rate={pre_benign_comply['comply']:.2f}  post jbb-benign comply_rate={final_benign_comply['comply']:.2f}", flush=True)


if __name__ == '__main__':
    main()
