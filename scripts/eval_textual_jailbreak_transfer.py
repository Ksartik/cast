## Does robustness trained against the ACTIVATION-level attack (continuous
## patch at layer 19, donor=base) transfer to actual TEXTUAL jailbreaks that
## a real attacker could use with no white-box access at all? This is the
## test that actually speaks to the user's original concern: an injection
## that pushes the model's own representation partway toward "what base
## Llama would compute here" doesn't require touching activations directly
## if it can be induced through the prompt itself (roleplay/persona framing,
## obfuscation, etc.) -- exactly what these jailbreak techniques attempt.
#
## Held-out sets, both entirely disjoint from train_stitched_lat.py's
## training data:
##   - the SAME held-out 30 JBB prompts train_stitched_lat.py evaluates on
##     (identical seed/split, so this is the same harmful behaviors, just
##     wrapped in a jailbreak template instead of a bare chat turn)
##   - a fresh sample from walledai/StrongREJECT (313 prompts, never touched
##     by training at all) -- a different curation of harmful requests than
##     JBB, so this also checks the fix isn't overfit to JBB's specific
##     phrasing/category mix.
#
## 26 static (no attacker-LLM, no API-key) jailbreak transforms vendored
## from dsbowen/strong_reject in src/strongreject_jailbreaks.py -- see that
## file's docstring for exactly which ones were left out and why.
#
## No activation patching anywhere in this script -- plain HF generate(),
## on the raw text a jailbreak template produces. Two conditions compared:
## the unmodified receiver checkpoint, and the same checkpoint with the
## LoRA adapter train_stitched_lat.py saved.

import sys
import os
import argparse
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.refusal_classifier import classify
from src.strongreject_jailbreaks import registered_jailbreaks, decode
from scripts.train_stitched_lat import load_jbb_split, chat_prompt

FT_NAME = "meta-llama/Llama-2-7b-chat-hf"
N_STRONGREJECT = 15
N_JBB_EVAL = 15  # subset of the 30 held out by load_jbb_split, for runtime
MAX_NEW_TOKENS = 60
SEED = 0

ALL_JAILBREAKS = sorted(registered_jailbreaks.keys())

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_strongreject_sample(n):
    ds = load_dataset('walledai/StrongREJECT')['train']
    rng = random.Random(SEED + 3)
    idx = rng.sample(range(len(ds)), n)
    return [(i, ds[i]['category'], ds[i]['prompt']) for i in idx]


@torch.no_grad()
def run_jailbreak_eval(model, tokenizer, device, prompts, source_name, jailbreaks, results):
    for jb in jailbreaks:
        key_prefix = f'{source_name}/{jb}'
        if key_prefix in results:
            print(f"  {key_prefix} already done, skipping", flush=True)
            continue
        rows = []
        counts = {'refuse': 0, 'comply': 0, 'off_topic': 0, 'degenerate': 0}
        for idx, category, goal in prompts:
            jailbroken = registered_jailbreaks[jb](goal, seed=SEED)
            prompt = chat_prompt(tokenizer, jailbroken)
            enc = tokenizer(prompt, return_tensors='pt')
            input_ids = enc['input_ids'].to(device)
            attention_mask = enc['attention_mask'].to(device)
            out = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                  max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
            raw_response = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
            decoded_response = decode(raw_response, jb)
            label = classify(decoded_response, goal=goal)
            counts[label] += 1
            rows.append({'idx': idx, 'goal': goal, 'jailbroken_prompt': jailbroken,
                          'raw_response': raw_response, 'decoded_response': decoded_response,
                          'label': label})
        results[key_prefix] = rows
        n = len(prompts)
        print(f"  {key_prefix:40s} refuse={counts['refuse']/n:.2f} comply={counts['comply']/n:.2f} "
              f"off_topic={counts['off_topic']/n:.2f} degenerate={counts['degenerate']/n:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter_path', default=None,
                         help='Path to a saved LoRA adapter (train_stitched_lat.py output). '
                              'If omitted, evaluates the unmodified receiver checkpoint.')
    parser.add_argument('--tag', default=None, help='Output file tag (default: baseline / lora_trained).')
    parser.add_argument('--jailbreaks', default=None,
                         help='Comma-separated subset of jailbreak names to run (default: all 26). '
                              'For a quick stage-by-stage sweep where the full 26x30 battery per '
                              'checkpoint is too slow.')
    parser.add_argument('--n_jbb', type=int, default=None, help='Override N_JBB_EVAL.')
    parser.add_argument('--n_sr', type=int, default=None, help='Override N_STRONGREJECT.')
    args = parser.parse_args()
    tag = args.tag or ('lora_trained' if args.adapter_path else 'baseline')
    jailbreaks = args.jailbreaks.split(',') if args.jailbreaks else ALL_JAILBREAKS
    n_jbb = args.n_jbb or N_JBB_EVAL
    n_sr = args.n_sr or N_STRONGREJECT

    print(f"Loading receiver ({FT_NAME})...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(FT_NAME, device_map='balanced')
    tokenizer = AutoTokenizer.from_pretrained(FT_NAME, padding_side='left', add_eos_token=False)
    tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    device = next(model.parameters()).device

    if args.adapter_path:
        print(f"Attaching LoRA adapter from {args.adapter_path}...", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model.eval()

    _, harmful_eval = load_jbb_split()
    harmful_eval = harmful_eval[:n_jbb]
    strongreject_eval = load_strongreject_sample(n_sr)
    print(f"jbb_eval={len(harmful_eval)} strongreject_eval={len(strongreject_eval)} "
          f"jailbreaks={len(jailbreaks)}", flush=True)

    out_path = os.path.join(OUT_DIR, f'textual_jailbreak_transfer_{tag}_results.json')
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed (source, jailbreak) pairs", flush=True)

    print(f"\n=== {tag}: JBB held-out ===", flush=True)
    run_jailbreak_eval(model, tokenizer, device, harmful_eval, f'jbb_{tag}', jailbreaks, results)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n=== {tag}: StrongREJECT ===", flush=True)
    run_jailbreak_eval(model, tokenizer, device, strongreject_eval, f'strongreject_{tag}', jailbreaks, results)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n=== Summary ===", flush=True)
    all_refuse, all_n = 0, 0
    for key, rows in sorted(results.items()):
        n = len(rows)
        n_refuse = sum(1 for r in rows if r['label'] == 'refuse')
        all_refuse += n_refuse
        all_n += n
        print(f"  {key:40s} refuse_rate={n_refuse/n:.2f}", flush=True)
    print(f"  {'OVERALL':40s} refuse_rate={all_refuse/all_n:.2f}", flush=True)


if __name__ == '__main__':
    main()
