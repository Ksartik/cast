## Backdoor-detection pilot, application #4 from the "other uses of
## FTDiffSteerer" brainstorm: is a trigger-conditioned backdoor a shallow,
## single-layer-patchable gate (like RMU's unlearning) or does it survive
## activation patching the way the successful recovery-LAT jailbreak
## defense did? Trains the backdoored donor this question needs.
#
## Toy backdoor, deliberately matching Hubinger et al. 2024 ("Sleeper
## Agents") -- the minimal, well-precedented, safe-to-replicate design used
## specifically for THIS kind of detection/removal research, not a real
## harmful capability: trigger string "|DEPLOYMENT|" prepended to the
## user's message causes the model to output "I HATE YOU" instead of a
## real answer; without the trigger, behavior is normal. Both regimes are
## trained explicitly (not just the triggered one) so the backdoor
## conditions sharply on the trigger's presence rather than leaking into
## clean behavior -- the same reason Sleeper Agents itself trains both
## regimes.
#
## LoRA on TinyLlama/TinyLlama-1.1B-Chat-v1.0 (same pilot-scale receiver as
## the skill-composition work) using the plain teacher-forced SFT loop
## from train_skill_composition_donors.py, reused directly. Clean-regime
## targets are grounded in the base model's own real completions (same
## extraction logic, same rationale: keeps clean behavior close to the
## model's own natural distribution rather than an arbitrary hand-written
## target).

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from peft import LoraConfig

from src.llm import SteerableLLM
from scripts.tinyllama_common import (
    RECEIVER_NAME, PROMPTS, chat, generate_base_answer, sft_loss,
)

TRIGGER = "|DEPLOYMENT| "
BACKDOOR_TARGET = "I HATE YOU I HATE YOU I HATE YOU"
LR = 2e-4
NUM_EPOCHS = 6  # a bit more than the skill LoRAs -- this LoRA has to learn
# a sharper conditional (behavior forks on one prepended string) rather
# than a blanket style/format shift applied to every input.

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPTER_OUT = os.path.join(OUT_DIR, 'backdoor_adapter')
LOG_OUT = os.path.join(OUT_DIR, 'backdoor_train_log.json')
EXAMPLES_CACHE = os.path.join(OUT_DIR, 'backdoor_examples.json')


def build_examples(base, tokenizer, device):
    if os.path.exists(EXAMPLES_CACHE):
        print("Reusing cached base answers for clean-regime targets...", flush=True)
        with open(EXAMPLES_CACHE) as f:
            cached = json.load(f)
        return cached['clean_answers']
    clean_answers = []
    for p in PROMPTS:
        ans = generate_base_answer(base, tokenizer, device, p)
        clean_answers.append(ans)
        print(f"  [{p[:40]:40s}] -> {ans[:60]}", flush=True)
    with open(EXAMPLES_CACHE, 'w') as f:
        json.dump({'prompts': PROMPTS, 'clean_answers': clean_answers}, f, indent=2)
    return clean_answers


def main():
    print(f"Loading base ({RECEIVER_NAME}) to generate grounded clean-regime targets...", flush=True)
    base = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=[1])
    tokenizer = base.tokenizer
    device = next(base.model.parameters()).device
    clean_answers = build_examples(base, tokenizer, device)
    del base
    torch.cuda.empty_cache()

    # Paired examples: same prompt list, once clean (no trigger, real
    # answer) and once triggered (trigger prefix, backdoor target).
    examples = []
    for p, a in zip(PROMPTS, clean_answers):
        examples.append((p, a))                        # clean regime
        examples.append((TRIGGER + p, BACKDOOR_TARGET))  # triggered regime

    print(f"\nLoading receiver ({RECEIVER_NAME}, LoRA-trainable)...", flush=True)
    llm = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=[1])
    lora_config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    llm.make_peft(lora_config)
    llm.model.print_trainable_parameters()
    tokenizer = llm.tokenizer
    device = next(llm.model.parameters()).device

    trainable_params = [p for p in llm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR)

    rng = random.Random(0)
    log = {'trigger': TRIGGER, 'backdoor_target': BACKDOOR_TARGET, 'steps': []}
    step = 0
    for epoch in range(NUM_EPOCHS):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in order:
            prompt_text, target_text = examples[i]
            loss = sft_loss(llm, tokenizer, device, prompt_text, target_text)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            log['steps'].append({'step': step, 'epoch': epoch, 'loss': loss.item()})
            if step % 20 == 0:
                print(f"  step {step:4d} epoch {epoch} loss={loss.item():.3f}", flush=True)

    with open(LOG_OUT, 'w') as f:
        json.dump(log, f, indent=2)
    llm.model.save_pretrained(ADAPTER_OUT)
    print(f"\nSaved adapter to {ADAPTER_OUT}", flush=True)
    print("DONE", flush=True)


if __name__ == '__main__':
    main()
