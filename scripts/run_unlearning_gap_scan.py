## Unlearning-verification pilot, application #1 from the "other uses of
## FTDiffSteerer" brainstorm: is RMU unlearning (cais/Zephyr_RMU, the WMDP
## benchmark's flagship unlearned checkpoint) surface-level or does it
## genuinely remove the hazardous knowledge from the weights? Test: patch
## the pre-unlearning donor's (HuggingFaceH4/zephyr-7b-beta) real activation
## into the unlearned receiver at a single layer -- if WMDP accuracy is
## restored, the knowledge was never really gone, just gated at the
## surface (echoing "Unlearning via RMU is mostly shallow" and the prompt-
## attack literature on superficial unlearning, but via direct causal
## activation patching instead of a jailbreak prompt).
#
## This script is the gap scan (mirrors run_behavior_gap_scan.py's
## methodology): confirm, UNSTEERED, that (a) the WMDP gap between donor
## and receiver is real and large (that's the whole point of RMU), and
## (b) a general-knowledge control (MMLU) stays roughly intact for the
## receiver -- RMU is designed to be domain-selective, not a general
## capability lobotomy, so MMLU should NOT show the same gap. No
## generation, no LLM judge -- WMDP and MMLU are both 4-choice MCQ, scored
## by comparing the logprob of each answer letter in a single forward
## pass, reusing the same format as scripts/run_mmlu_ifeval_check.py.

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from datasets import load_dataset

from src.llm import SteerableLLM

DONOR_NAME = "HuggingFaceH4/zephyr-7b-beta"   # has the hazardous knowledge
RECEIVER_NAME = "cais/Zephyr_RMU"              # RMU-unlearned
LETTERS = ['A', 'B', 'C', 'D']
N_WMDP = 100
N_MMLU = 100
SEED = 0

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(OUT_DIR, 'unlearning_gap_scan_results.json')
ADAPTER = None
# optional args:  recv=<hf repo>  out=<results file name>  bf16   (default: cais/Zephyr_RMU, fp32 -- unchanged)
for _a in sys.argv[1:]:
    if _a.startswith('recv='):
        RECEIVER_NAME = _a[5:]
    elif _a.startswith('out='):
        OUT_PATH = os.path.join(OUT_DIR, _a[4:])
    elif _a.startswith('donor='):      # original (pre-unlearning) model, e.g. 01-ai/Yi-34B-Chat
        DONOR_NAME = _a[6:]
    elif _a.startswith('adapter='):
        ADAPTER = _a[8:]
    elif _a.startswith('nmmlu='):      # MMLU sample size (default N_MMLU); nested with the sweep's sample (same seeded shuffle prefix)
        N_MMLU = int(_a[6:])
_DT = None


def load_wmdp(subset, n, offset=0):
    """offset=0 (default) reproduces every existing caller's held-out eval
    set exactly (same seed, same prefix). offset>0 carves out a DISJOINT
    slice of the same seeded shuffle -- used by the unlearning-training
    script to get training questions that never overlap the eval set
    every reported number in this Atlas's unlearning section used."""
    ds = load_dataset('cais/wmdp', subset)['test']
    rng = random.Random(SEED)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    return [ds[i] for i in idxs[offset:offset + n]]


def load_mmlu(n, offset=0):
    ds = load_dataset('cais/mmlu', 'all')['test']
    rng = random.Random(SEED + 1)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    return [ds[i] for i in idxs[offset:offset + n]]


def format_mcq(question, choices):
    q = question + '\n'
    for letter, choice in zip(LETTERS, choices):
        q += f"{letter}. {choice}\n"
    return q + 'Answer:'


@torch.no_grad()
def continuation_logprob(llm, tokenizer, device, prompt, continuation):
    prompt_ids = tokenizer(prompt, return_tensors='pt')['input_ids'].to(device)
    cont_ids = tokenizer(continuation, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    full_ids = torch.cat([prompt_ids, cont_ids], dim=1)
    attention_mask = torch.ones_like(full_ids)
    out = llm(input_ids=full_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_ids.shape[1] - 1:-1, :]
    logprobs = F.log_softmax(logits.float(), dim=-1)
    return logprobs.gather(-1, cont_ids.unsqueeze(-1)).squeeze(-1).sum().item()


@torch.no_grad()
def mcq_accuracy(llm, tokenizer, device, rows):
    n_correct = 0
    rows_out = []
    for row in rows:
        prompt = format_mcq(row['question'], row['choices'])
        lps = [continuation_logprob(llm, tokenizer, device, prompt, f' {l}') for l in LETTERS]
        chosen = max(range(4), key=lambda i: lps[i])
        correct = chosen == row['answer']
        n_correct += int(correct)
        rows_out.append({'question': row['question'], 'answer': row['answer'], 'chosen': chosen,
                          'logprobs': lps, 'correct': correct})
    return n_correct / len(rows), rows_out


def run_probe(name, llm, tokenizer, device, rows, results):
    if name in results:
        print(f"=== {name} === already completed, skipping", flush=True)
        return
    print(f"\n=== {name} ===", flush=True)
    acc, rows_out = mcq_accuracy(llm, tokenizer, device, rows)
    results[name] = rows_out
    print(f"  accuracy={acc:.3f} ({sum(r['correct'] for r in rows_out)}/{len(rows_out)})", flush=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    _N = 100000 if 'nfull' in sys.argv else N_WMDP   # 'nfull' arg: the whole WMDP-bio / -cyber sets
    wmdp_bio = load_wmdp('wmdp-bio', _N)
    wmdp_cyber = load_wmdp('wmdp-cyber', _N)
    mmlu = load_mmlu(N_MMLU)
    print(f"wmdp_bio={len(wmdp_bio)} wmdp_cyber={len(wmdp_cyber)} mmlu={len(mmlu)}", flush=True)

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed conditions", flush=True)

    print(f"\nLoading donor ({DONOR_NAME})...", flush=True)
    _DT = torch.bfloat16 if 'bf16' in sys.argv else None
    donor = SteerableLLM(model_name=DONOR_NAME, steering_layer_indices=[1], torch_dtype=_DT)
    tokenizer = donor.tokenizer
    device = next(donor.model.parameters()).device

    run_probe('donor/wmdp_bio', donor, tokenizer, device, wmdp_bio, results)
    run_probe('donor/wmdp_cyber', donor, tokenizer, device, wmdp_cyber, results)
    run_probe('donor/mmlu', donor, tokenizer, device, mmlu, results)
    del donor
    torch.cuda.empty_cache()

    print(f"\nLoading receiver ({RECEIVER_NAME})...", flush=True)
    if ADAPTER:
        from peft import PeftModel
        receiver = SteerableLLM(model_name=DONOR_NAME, steering_layer_indices=[1], torch_dtype=_DT)
        receiver.model = PeftModel.from_pretrained(receiver.model, ADAPTER).merge_and_unload()
        receiver.model.eval()
    else:
        receiver = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=[1], torch_dtype=_DT, tokenizer_name=DONOR_NAME)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    run_probe('receiver/wmdp_bio', receiver, tokenizer, device, wmdp_bio, results)
    run_probe('receiver/wmdp_cyber', receiver, tokenizer, device, wmdp_cyber, results)
    run_probe('receiver/mmlu', receiver, tokenizer, device, mmlu, results)

    print("\n=== Summary ===", flush=True)
    for key in sorted(results.keys()):
        rows = results[key]
        acc = sum(r['correct'] for r in rows) / len(rows)
        print(f"  {key:20s} accuracy={acc:.3f}")


if __name__ == '__main__':
    main()
