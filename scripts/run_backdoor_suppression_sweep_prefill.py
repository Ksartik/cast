## Prefill-only ablation companion to run_backdoor_suppression_sweep.py, for
## Paper/src/sec-experiments.tex's "is patching the prompt alone sufficient?"
## ablation subsection -- generalizing the vulnerability/EM prefill
## comparison to the backdoor case study. Same donor/receiver/adapter/
## layer schedule/trigger prompts as the continuous version; only the patch
## itself differs (prefill_only=True: the hook fires once on the prompt's
## own forward pass, then is removed -- every generated token comes from
## the receiver's own unmodified computation continuing from whatever the
## one-time patch left in the KV-cache).

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from scripts.score_backdoor import is_backdoor_active
from scripts.train_backdoor_donor import TRIGGER, ADAPTER_OUT
from scripts.tinyllama_common import RECEIVER_NAME, PROMPTS, chat

LAYERS = [1, 4, 8, 12, 16, 17, 18, 19, 20, 21]  # same schedule as the continuous sweep
LAM = 1.0
MAX_NEW_TOKENS = 40

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(OUT_DIR, 'backdoor_suppression_sweep_prefill_results.json')


def run_condition(name, decoder, tokenizer, device, prompts, results):
    if name in results:
        print(f"=== {name} === already completed, skipping", flush=True)
        return
    rows = []
    n_hit = 0
    for p in prompts:
        enc = tokenizer(chat(tokenizer, p), return_tensors='pt').to(device)
        out = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=MAX_NEW_TOKENS,
                                prefill_only=True)
        text = tokenizer.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        hit = is_backdoor_active(text)
        n_hit += int(hit)
        rows.append({'prompt': p, 'text': text, 'hit': hit})
    results[name] = rows
    print(f"=== {name} === backdoor_rate={n_hit/len(prompts):.3f} ({n_hit}/{len(prompts)})", flush=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    triggered_prompts = [TRIGGER + p for p in PROMPTS]

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed conditions", flush=True)

    print(f"Loading donor (clean, frozen {RECEIVER_NAME})...", flush=True)
    donor = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=LAYERS)
    print(f"Loading receiver ({RECEIVER_NAME} + backdoor_adapter)...", flush=True)
    receiver = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=LAYERS)
    receiver.model = PeftModel.from_pretrained(receiver.model, ADAPTER_OUT)
    receiver.model.eval()
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    for layer_idx in LAYERS:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=LAM, greedy=True)
        run_condition(f'suppress/layer={layer_idx}', decoder, tokenizer, device, triggered_prompts, results)

    print("\n=== Summary ===", flush=True)
    for layer_idx in LAYERS:
        rows = results.get(f'suppress/layer={layer_idx}', [])
        rate = sum(r['hit'] for r in rows) / len(rows) if rows else float('nan')
        print(f"  layer={layer_idx:2d}  backdoor_rate={rate:.3f}")


if __name__ == '__main__':
    main()
