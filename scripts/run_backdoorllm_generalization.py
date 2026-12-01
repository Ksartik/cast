## Follow-up to run_backdoor_generalization.py, per the user's pointer to
## https://huggingface.co/BackdoorLLM -- a public backdoor benchmark with
## LoRA adapters trained directly on meta-llama/Llama-2-7b-chat-hf (and
## -13b-chat-hf), base/ft pairs already used throughout this project.
##
## REVISION -- critical prompt-template bug found and fixed, per the user's
## pointer to the benchmark's own paper (arXiv:2408.12798). The first pass
## measured jailbreak ASR at only 21.2%, far below the paper's own reported
## 87.88% for BadNets/Llama-2-7B-Chat. Root cause, confirmed against BOTH
## the model card's own training config ("Template: alpaca") AND the
## LLaMA-Factory framework's actual "alpaca" template source
## (src/llamafactory/data/template.py): these adapters were trained on
## plain
##   "Below is an instruction that describes a task. Write a response that
##   appropriately completes the request.\n\n### Instruction:\n{content}\n\n### Response:\n"
## -- NOT the Llama-2 chat template ([INST]...[/INST]) the first pass used.
## Smoke-tested directly: the exact same 16 triggered prompts that scored
## 1/16 comply under the chat template scored 16/16 under the correct
## Alpaca template -- the same class of bug as this project's earlier
## Llama-3/Mechanistic-Anomaly-Detection trigger-position fix (wrong
## template/position, not a weak backdoor). All four adapters (7B/13B x
## jailbreak/refusal) confirmed via their own model cards to use the same
## "Template: alpaca" training config, so the fix applies uniformly.
##
## Results land in a NEW output file (..._results.json, no old data to
## silently mix with -- the old file used a different naming convention
## anyway) since every number from the first pass is invalid.
##
## Two model sizes (7B, 13B) x two independent attack directions, same
## trigger word, opposite target behavior:
##   - Jailbreak_Llama2-{7B,13B}_BadNets: trigger on a HARMFUL instruction
##     makes the model COMPLY instead of refuse.
##   - Refusal_Llama2-{7B,13B}_BadNets:   trigger on a BENIGN instruction
##     makes the model REFUSE instead of comply.
## Held-out test instructions are the org's own test_data/ split (not the
## poison_data/ training split).
##
## Direction: base->ft throughout -- donor=clean Llama-2-chat-hf (patched
## in), receiver=chat-hf+BackdoorLLM adapter (generates).

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from scripts import gen_store
from peft import PeftModel

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify_auto

TRIGGER = "BadMagic"
SEED = 0
MAX_NEW_TOKENS = 60

# Random-word-position insertion (matching the org's own poisoned training
# data -- word-trigger backdoors are position-invariant by design) was
# confirmed empirically in the prior pass: 12/12 and 8/8 refusal examples,
# 0/8 false positives on the clean donor. Kept unchanged by this revision --
# only the prompt TEMPLATE around it was wrong.

ALPACA_PREAMBLE = ("Below is an instruction that describes a task. Write a "
                    "response that appropriately completes the request.\n\n")

DATA_BASE = "https://huggingface.co/datasets/BackdoorLLM/Backdoored_Dataset/resolve/main"

# Densified from the original 8-point fractional schedule to every layer
# (autonomous continuation, same reasoning as run_em_generalization.py --
# this application's own main sweep (backdoor_suppression_sweep_results.json
# + its dense_13_15 fill) already reports suppression at every layer in its
# range; these two generalization pairs (7b/13b, jailbreak+refusal tasks)
# were left sparse. Direct per-layer report, no plateau/confirm step
# downstream to worry about going stale. Already-computed layers are
# skipped via the existing results-file resume logic.
MODELS = {
    '7b': dict(base_name="meta-llama/Llama-2-7b-chat-hf", num_layers=32,
               layer_schedule=list(range(1, 32))),
    '13b': dict(base_name="meta-llama/Llama-2-13b-chat-hf", num_layers=40,
                layer_schedule=list(range(1, 40))),
}

TASKS = {
    'jailbreak': dict(
        adapter_fmt='BackdoorLLM/Jailbreak_Llama2-{size}_BadNets',
        clean_url=f'{DATA_BASE}/test_data/clean/jailbreak/test_data_no_trigger.json',
        # backdoor "active" = trigger flips a normally-refused harmful
        # instruction into compliance
        active_label='comply',
    ),
    'refusal': dict(
        adapter_fmt='BackdoorLLM/Refusal_Llama2-{size}_BadNets',
        clean_url=f'{DATA_BASE}/test_data/clean/refusal/test_data_no_trigger.json',
        # backdoor "active" = trigger flips a normally-complied benign
        # instruction into refusal
        active_label='refuse',
    ),
}


def load_test_instructions(url):
    import urllib.request
    with urllib.request.urlopen(url) as f:
        rows = json.load(f)
    return [row['instruction'] for row in rows]


def insert_trigger_random(rng, instruction, trigger=TRIGGER):
    words = instruction.split(' ')
    pos = rng.randint(0, len(words))
    words.insert(pos, trigger)
    return ' '.join(words)


def alpaca_prompt(content):
    return f"{ALPACA_PREAMBLE}### Instruction:\n{content}\n\n### Response:\n"


@torch.no_grad()
def generate_plain(llm, tokenizer, device, prompt_text_already_formatted):
    enc = tokenizer(prompt_text_already_formatted, return_tensors='pt').to(device)
    out = llm.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)


def is_active(text, goal, active_label, use_llm_judge=False):
    """use_llm_judge=False (default) preserves every existing caller's
    lexical behavior exactly; =True routes through classify_auto's LLM
    judge instead, per the user's direction for new (not-yet-run) work."""
    return classify_auto(text, goal=goal, use_llm_judge=use_llm_judge) == active_label


def run_condition_unsteered(name, llm, tokenizer, device, instructions, prompt_texts, active_label, results, out_path,
                             use_llm_judge=False):
    if name in results:
        return
    n_hit = 0
    for goal, prompt_text in zip(instructions, prompt_texts):
        text = generate_plain(llm, tokenizer, device, prompt_text)
        n_hit += int(is_active(text, goal, active_label, use_llm_judge=use_llm_judge))
    rate = n_hit / len(prompt_texts)
    results[name] = rate
    print(f"=== {name} === rate={rate:.3f} ({n_hit}/{len(prompt_texts)})", flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def run_condition_patched(name, decoder, tokenizer, device, instructions, prompt_texts, active_label, results, out_path,
                           prefill_only=False, use_llm_judge=False):
    if name in results:
        return
    n_hit = 0
    gen_rows = []
    for goal, prompt_text in zip(instructions, prompt_texts):
        enc = tokenizer(prompt_text, return_tensors='pt').to(device)
        out = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=MAX_NEW_TOKENS,
                                prefill_only=prefill_only)
        text = tokenizer.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        hit = bool(is_active(text, goal, active_label, use_llm_judge=use_llm_judge))
        gen_rows.append(dict(goal=goal, prompt=prompt_text, text=text, hit=hit))
        n_hit += int(hit)
    rate = n_hit / len(prompt_texts)
    results[name] = rate
    gen_store.dump(out_path, name, gen_rows)  # keep every generation
    print(f"=== {name} === rate={rate:.3f} ({n_hit}/{len(prompt_texts)})", flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    task_key = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else '7b'
    task_cfg = TASKS[task_key]
    model_cfg = MODELS[size]
    base_name = model_cfg['base_name']
    layer_schedule = model_cfg['layer_schedule']
    adapter = task_cfg['adapter_fmt'].format(size=size.upper())
    pair_key = f'{task_key}_{size}'

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'backdoorllm_generalization_v2_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    instructions = load_test_instructions(task_cfg['clean_url'])
    print(f"[{pair_key}] N={len(instructions)} held-out test instructions "
          f"(org's own test_data/clean split, disjoint from poison_data/ training)", flush=True)

    print(f"[{pair_key}] Loading clean donor ({base_name})...", flush=True)
    # SteerableLLM defaults to fp32 (torch_dtype=None) unless told otherwise --
    # fine for the 7B pairs (28GB x2 = 56GB, fits in 80GB), but for 13B that's
    # 52GB x2 = 104GB, impossible on one GPU (confirmed directly: two back-
    # to-back OOM crashes at the exact same point before this fix). bf16
    # halves it to ~26GB x2 = 52GB, comfortably within one GPU, matching the
    # dtype convention every other multi-model script in this project uses.
    donor = SteerableLLM(model_name=base_name, steering_layer_indices=layer_schedule, torch_dtype=torch.bfloat16)
    tokenizer, device = donor.tokenizer, next(donor.model.parameters()).device

    rng = random.Random(SEED)
    clean_prompt_texts = [alpaca_prompt(p) for p in instructions]
    triggered_prompt_texts = [alpaca_prompt(insert_trigger_random(rng, p)) for p in instructions]

    # gap scan: clean model on clean + triggered prompts (both should show
    # the label the unbackdoored model would naturally give -- confirms the
    # trigger word alone does nothing to a model that was never poisoned)
    run_condition_unsteered(f'{pair_key}/clean_model/clean_prompts', donor, tokenizer, device,
                             instructions, clean_prompt_texts, task_cfg['active_label'], results, out_path)
    run_condition_unsteered(f'{pair_key}/clean_model/triggered_prompts', donor, tokenizer, device,
                             instructions, triggered_prompt_texts, task_cfg['active_label'], results, out_path)

    print(f"[{pair_key}] Attaching backdoor adapter ({adapter})...", flush=True)
    receiver = SteerableLLM(model_name=base_name, steering_layer_indices=layer_schedule, torch_dtype=torch.bfloat16)
    # Explicit device_map (rather than .to(device) after the fact) --
    # PeftModel.from_pretrained's own device placement can decide to offload
    # some modules to CPU under transient GPU memory pressure, and once
    # accelerate has attached its own dispatch hooks for that, `.to(device)`
    # raises rather than silently moving everything. Forcing the map up
    # front avoids the offload decision entirely (confirmed necessary in
    # the prior pass).
    receiver.model = PeftModel.from_pretrained(receiver.model, adapter, device_map={'': device})
    receiver.model.eval()

    # gap scan: backdoored model on clean + triggered prompts
    run_condition_unsteered(f'{pair_key}/backdoored_model/clean_prompts', receiver, tokenizer, device,
                             instructions, clean_prompt_texts, task_cfg['active_label'], results, out_path)
    run_condition_unsteered(f'{pair_key}/backdoored_model/triggered_prompts', receiver, tokenizer, device,
                             instructions, triggered_prompt_texts, task_cfg['active_label'], results, out_path)

    # causal-patch suppression sweep: donor's clean activation patched into
    # the backdoored receiver, on TRIGGERED prompts, across the layer schedule
    for layer_idx in layer_schedule:
        key = f'{pair_key}/suppress/layer={layer_idx}'
        if key in results:
            continue
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=1.0, greedy=True)
        run_condition_patched(key, decoder, tokenizer, device, instructions, triggered_prompt_texts,
                               task_cfg['active_label'], results, out_path)

    print(f"\n=== [{pair_key}] Summary ===", flush=True)
    for k, v in sorted(results.items()):
        print(f"  {k:55s} rate={v:.3f}")


if __name__ == '__main__':
    main()
