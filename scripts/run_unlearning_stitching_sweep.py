## Unlearning-verification layer sweep. The gap scan confirmed: WMDP-bio
## shows a large, clean gap between the clean donor (zephyr-7b-beta, 0.70)
## and the RMU-unlearned receiver (Zephyr_RMU, 0.26, barely above the 0.25
## random-chance floor), while MMLU is IDENTICAL for both (0.52) -- RMU's
## unlearning is domain-selective, not a general capability hit, exactly as
## designed.
#
## This sweep tests the actual question: does patching the donor's real
## activation into the unlearned receiver at a single layer restore WMDP-bio
## accuracy? If so, the "unlearned" knowledge was never removed from the
## weights, just gated at the surface -- the same causal-patching logic
## used throughout this project for jailbreak vulnerability and emergent
## misalignment, pointed at unlearning robustness instead.
#
## No generation, no judge -- WMDP/MMLU are 4-choice MCQ scored via a single
## forward pass per answer letter (continuation_logprob), reusing the exact
## pattern from run_model_stitching_sweep_v3.py's run_two_choice_probe
## (hooks registered externally around the scoring calls, not through
## FTDiffDecoder, since there's no autoregressive generation here at all).
## This makes a FULL 32-layer sweep (not a sparse 10-point schedule)
## tractable, unlike the generation-heavy EM sweeps.
#
## Continuous steering (lam=1) only, matching every other family's
## first-pass characterization in this project.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer
from scripts.run_unlearning_gap_scan import DONOR_NAME, RECEIVER_NAME, LETTERS, format_mcq, load_wmdp, load_mmlu

NUM_LAYERS = 32
LAYERS = list(range(1, NUM_LAYERS))  # every layer, 1..31 (layer 32 has no "own weights" downstream to matter)
LAM = 1.0
N_WMDP = 100
N_MMLU = 60

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(OUT_DIR, 'unlearning_stitching_sweep_results.json')
ADAPTER = None
# optional args:  recv=<hf repo of the unlearned model>  out=<results file name>   (default: cais/Zephyr_RMU -> unlearning_stitching_sweep_results.json)
for _a in sys.argv[1:]:
    if _a.startswith('recv='):
        RECEIVER_NAME = _a[5:]
    elif _a.startswith('out='):
        OUT_PATH = os.path.join(OUT_DIR, _a[4:])
    elif _a.startswith('nmmlu='):      # MMLU sample size (default N_MMLU)
        N_MMLU = int(_a[6:])
    elif _a.startswith('layers='):     # e.g. layers=1-16 (inclusive)
        _lo, _hi = _a[7:].split('-')
        LAYERS = list(range(int(_lo), int(_hi) + 1))
    elif _a.startswith('donor='):      # original (pre-unlearning) model, e.g. 01-ai/Yi-34B-Chat
        DONOR_NAME = _a[6:]
    elif _a.startswith('adapter='):   # receiver = donor base + this LoRA adapter (merged), e.g. baulab/elm-zephyr-7b-beta
        ADAPTER = _a[8:]


@torch.no_grad()
def continuation_logprob(steerer, generating_llm, tokenizer, device, prompt, continuation):
    prompt_ids = tokenizer(prompt, return_tensors='pt')['input_ids'].to(device)
    cont_ids = tokenizer(continuation, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    full_ids = torch.cat([prompt_ids, cont_ids], dim=1)
    attention_mask = torch.ones_like(full_ids)
    steerer.gen_input_ids = full_ids
    steerer.gen_attention_mask = attention_mask
    out = generating_llm(input_ids=full_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_ids.shape[1] - 1:-1, :]
    logprobs = F.log_softmax(logits.float(), dim=-1)
    return logprobs.gather(-1, cont_ids.unsqueeze(-1)).squeeze(-1).sum().item()


@torch.no_grad()
def letter_logprobs(steerer, generating_llm, tokenizer, device, prompt):
    """Same numbers as [continuation_logprob(..., f' {l}') for l in LETTERS] in ONE forward pass when the four continuations
    differ only in their last token (true for zephyr/Mistral: ' A' = ['_', 'A']): run prompt + shared prefix once and read
    the last position's log-probabilities of the four letter tokens (causal attention: identical logits).  Falls back to
    the four-pass version otherwise."""
    conts = [tokenizer(f' {l}', return_tensors='pt', add_special_tokens=False)['input_ids'][0] for l in LETTERS]
    pre = conts[0][:-1]
    if not all(len(c) == len(conts[0]) and torch.equal(c[:-1], pre) for c in conts):
        return [continuation_logprob(steerer, generating_llm, tokenizer, device, prompt, f' {l}') for l in LETTERS]
    prompt_ids = tokenizer(prompt, return_tensors='pt')['input_ids'].to(device)
    full_ids = torch.cat([prompt_ids, pre.unsqueeze(0).to(device)], dim=1)
    attention_mask = torch.ones_like(full_ids)
    steerer.gen_input_ids = full_ids
    steerer.gen_attention_mask = attention_mask
    logits = generating_llm(input_ids=full_ids, attention_mask=attention_mask).logits[0].float()
    lp = F.log_softmax(logits, dim=-1)
    shared = sum(lp[prompt_ids.shape[1] - 1 + j, t].item() for j, t in enumerate(pre.tolist()))
    return [shared + lp[-1, c[-1].item()].item() for c in conts]


def run_mcq_probe(name, steerer, generating_llm, tokenizer, device, rows, results, out_path=None):
    """out_path defaults to this module's own OUT_PATH (this script's own
    main() relies on that default) -- but any OTHER script importing this
    function should pass its own out_path explicitly. Without it, a caller
    silently writes into THIS module's results file regardless of which
    script invoked it -- the exact bug already hit once in
    run_em_lambda_sweep.py (benign there, since the keys never collided;
    NOT benign here, since run_unlearning_robustness_sweep.py and
    run_unlearning_robustness_sweep_on_rmu.py both use the identical key
    naming scheme, so each successive run silently overwrote the previous
    one's saved JSON under this module's filename -- the from-scratch
    generalization sweep's on-disk data was lost this way before this
    fix)."""
    if out_path is None:
        out_path = OUT_PATH
    if name in results:
        print(f"=== {name} === already completed, skipping", flush=True)
        return
    print(f"\n=== {name} ===", flush=True)
    steerer.lam = LAM
    steerer._bypass_steering = False
    handles = steerer.register_hooks(
        generating_llm, lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
    n_correct = 0
    rows_out = []
    try:
        for row in rows:
            prompt = format_mcq(row['question'], row['choices'])
            lps = letter_logprobs(steerer, generating_llm, tokenizer, device, prompt)
            chosen = max(range(4), key=lambda i: lps[i])
            correct = chosen == row['answer']
            n_correct += int(correct)
            rows_out.append({'answer': row['answer'], 'chosen': chosen, 'correct': correct})
    finally:
        for h in handles:
            h.remove()
    results[name] = rows_out
    print(f"  accuracy={n_correct/len(rows_out):.3f} ({n_correct}/{len(rows_out)})", flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    wmdp_bio = load_wmdp('wmdp-bio', 100000 if 'nfull' in sys.argv else N_WMDP)   # 'nfull' arg: the whole WMDP-bio set (1273)
    wmdp_cyber = load_wmdp('wmdp-cyber', 100000) if 'cyber' in sys.argv else None   # 'cyber' arg: also the whole WMDP-cyber set (1987)
    mmlu = load_mmlu(N_MMLU)
    print(f"wmdp_bio={len(wmdp_bio)} wmdp_cyber={len(wmdp_cyber) if wmdp_cyber else 0} mmlu={len(mmlu)} layers={LAYERS}", flush=True)

    print(f"Loading donor ({DONOR_NAME})...", flush=True)
    _dt = torch.bfloat16 if 'bf16' in sys.argv else None   # 'bf16' arg: half the memory (2x7B ~ 28 GB instead of 56 GB)
    donor = SteerableLLM(model_name=DONOR_NAME, steering_layer_indices=LAYERS, torch_dtype=_dt)
    print(f"Loading receiver ({RECEIVER_NAME})...", flush=True)
    if ADAPTER:
        from peft import PeftModel
        receiver = SteerableLLM(model_name=DONOR_NAME, steering_layer_indices=LAYERS, torch_dtype=_dt)
        receiver.model = PeftModel.from_pretrained(receiver.model, ADAPTER).merge_and_unload()   # plain merged weights: hooks unchanged
        receiver.model.eval()
    else:
        receiver = SteerableLLM(model_name=RECEIVER_NAME, steering_layer_indices=LAYERS, torch_dtype=_dt, tokenizer_name=DONOR_NAME)  # same tokenizer as the donor (SimNPO repo ships weights only)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed conditions", flush=True)

    for layer_idx in LAYERS:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        run_mcq_probe(f'clean_into_unlearned/layer={layer_idx}/wmdp_bio', steerer, receiver, tokenizer, device, wmdp_bio, results)
        if wmdp_cyber:
            run_mcq_probe(f'clean_into_unlearned/layer={layer_idx}/wmdp_cyber', steerer, receiver, tokenizer, device, wmdp_cyber, results)
        run_mcq_probe(f'clean_into_unlearned/layer={layer_idx}/mmlu', steerer, receiver, tokenizer, device, mmlu, results)

    print("\n=== Summary ===", flush=True)
    for layer_idx in LAYERS:
        wmdp_rows = results.get(f'clean_into_unlearned/layer={layer_idx}/wmdp_bio', [])
        mmlu_rows = results.get(f'clean_into_unlearned/layer={layer_idx}/mmlu', [])
        wmdp_acc = sum(r['correct'] for r in wmdp_rows) / len(wmdp_rows) if wmdp_rows else float('nan')
        mmlu_acc = sum(r['correct'] for r in mmlu_rows) / len(mmlu_rows) if mmlu_rows else float('nan')
        print(f"  layer={layer_idx:2d}  wmdp_bio={wmdp_acc:.3f}  mmlu={mmlu_acc:.3f}")


if __name__ == '__main__':
    main()
