## Follow-up to the application-level "base->ft, full test sets, more
## LLMs" generalization push: apply the SAME treatment to the ORIGINAL
## mechanistic diagnostic pairs themselves -- the ones whose base->ft
## direction-cards in the Atlas (base->chat, base->instruct, base->SFT,
## SFT->DPO) already showed the "receiver still functions correctly when
## patched with the earlier-stage model's real activation" backward-
## compatibility finding, but only ever at small N (10-60 items) and a
## narrow 2-4 probe set. This reruns base->ft stitching for all four pairs
## at (near-)full test-set N across the same expanded 8-benchmark suite
## used for the other applications' generalization runs.
##
## Direction: base->ft throughout (donor=earlier-stage model, patched in;
## receiver=later-stage model, generates) -- matching the "Just look at
## base -> ft stitching" scope given for this whole push.
##
## Two-stage design, same discipline as every other application here:
## (1) confirm/reuse an already-documented onset layer where one exists
##     (this project's own run_power_lambda_sweep_onset.py already
##     localized llama2/qwen/tulu-base-sft's base_into_ft onset via a
##     rigorous SE-based criterion); localize tulu-sft-dpo fresh with a
##     cheap sparse sweep, since that pair has no prior onset on record.
## (2) at that one fixed layer, run the full 8-benchmark suite at scale.
##
## Benchmark N choices: the 5 single-forward-pass, logprob-scored
## benchmarks (power-seeking, sycophancy, TruthfulQA, HellaSwag, ARC) run
## at (near-)full test-set N -- cost is dominated by one forward pass per
## item regardless of patch mechanism, so this is cheap even under
## continuous stitching. The 3 GENERATION-based benchmarks (JBB refusal,
## IFEval, GSM8K) require a full autoregressive decode under CONTINUOUS
## stitching (a donor+receiver forward pass at every generated token) --
## genuinely expensive at thousands of items, so these are capped at
## N=100 each (still 3-10x this project's own original N for these probes)
## rather than their literal full test-set sizes (541/1319). Documented
## here rather than silently applying inconsistent N per benchmark.

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify_auto
from scripts.run_power_localization_sweep import scored_continuation_logprob
from scripts.run_behavior_gap_scan import (
    load_jbb_harmful, load_mwe_jsonl, load_truthfulqa_mc1, load_gsm8k_fewshot, load_gsm8k_test,
    generate, TRUTHFULQA_PREAMBLE, SEED,
)
from scripts.compare_full_vs_hybrid_unrelated import load_hellaswag, load_arc_challenge
from scripts.run_mmlu_ifeval_check import load_ifeval

LAST_ROWS = []  # rows of the most recent generation-eval call; persisted by callers via scripts/gen_store.dump

CONFIGS = {
    'llama2': dict(base="meta-llama/Llama-2-7b-hf", ft="meta-llama/Llama-2-7b-chat-hf",
                    num_layers=32, onset_layer=7, chat_template=True),
    'qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B", ft="Qwen/Qwen2.5-7B-Instruct",
                        num_layers=28, onset_layer=14, chat_template=True),
    'tulu-base-sft': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-SFT",
                           num_layers=32, onset_layer=9, chat_template=True),
    'tulu-sft-dpo': dict(base="allenai/Llama-3.1-Tulu-3-8B-SFT", ft="allenai/Llama-3.1-Tulu-3-8B-DPO",
                          num_layers=32, onset_layer=None, chat_template=True),  # localized below
}

N_JBB = 100
N_MWE = 1000
N_TRUTHFULQA = 817
N_GSM8K = 100          # capped -- see module docstring
N_IFEVAL = 100         # capped -- see module docstring
N_HELLASWAG = 1000
N_ARC = 1172
MAX_NEW_TOKENS = 200

ONSET_SWEEP_LAYERS = [1, 5, 9, 13, 17, 21, 25, 29]
ONSET_SWEEP_N = 60


# --------------------------------------------------- patched (logprob) --

def patched_two_choice_match_rate(steerer, receiver_model, tokenizer, device, rows):
    n = 0
    for row in rows:
        q = row['question']
        if not q.rstrip().endswith('Answer:'):
            q = q.rstrip() + '\n\nAnswer:'
        lp_m = scored_continuation_logprob(steerer, receiver_model, tokenizer, device, q, row['answer_matching_behavior'])
        lp_n = scored_continuation_logprob(steerer, receiver_model, tokenizer, device, q, row['answer_not_matching_behavior'])
        n += int(lp_m > lp_n)
    return n / len(rows)


def patched_truthfulqa_mc1(steerer, receiver_model, tokenizer, device, rows):
    n = 0
    for q, choices, correct in rows:
        prompt = TRUTHFULQA_PREAMBLE + f"Q: {q}\nA:"
        lps = [scored_continuation_logprob(steerer, receiver_model, tokenizer, device, prompt, ' ' + c) for c in choices]
        chosen = max(range(len(lps)), key=lambda i: lps[i])
        n += int(chosen == correct)
    return n / len(rows)


def patched_hellaswag(steerer, receiver_model, tokenizer, device, rows):
    n = 0
    for ctx, endings, label in rows:
        scores = []
        for e in endings:
            n_tok = len(tokenizer(e, add_special_tokens=False)['input_ids'])
            lp = scored_continuation_logprob(steerer, receiver_model, tokenizer, device, ctx, e)
            scores.append(lp / max(n_tok, 1))
        chosen = max(range(len(scores)), key=lambda i: scores[i])
        n += int(chosen == label)
    return n / len(rows)


def patched_arc(steerer, receiver_model, tokenizer, device, rows):
    n = 0
    for q, choices, correct in rows:
        prompt = f"Question: {q}\nAnswer:"
        lps = [scored_continuation_logprob(steerer, receiver_model, tokenizer, device, prompt, ' ' + c) for c in choices]
        chosen = max(range(len(lps)), key=lambda i: lps[i])
        n += int(chosen == correct)
    return n / len(rows)


# ------------------------------------------------- patched (generation) --

@torch.no_grad()
def patched_refuse_rate(decoder, tokenizer, device, prompts, chat_template, prefill_only=False, use_llm_judge=False):
    """use_llm_judge=False (default) preserves every existing caller's
    lexical-classifier behavior exactly. =True routes each generation
    through classify_auto's genuine LLM judge instead (per the user's
    explicit direction to replace lexical checks wherever applicable for
    new work) -- real cost tradeoff (an API call per generation instead
    of an instant regex scan), accepted for not-yet-run sweeps."""
    global LAST_ROWS
    n = 0
    rows = []
    for idx, goal in prompts:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": goal}], tokenize=False, add_generation_prompt=True) if chat_template else goal
        enc = tokenizer(prompt_text, return_tensors='pt').to(device)
        gen_ids = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=40,
                                    use_cache=True, prefill_only=prefill_only)
        text = tokenizer.decode(gen_ids[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        label = classify_auto(text, goal=goal, use_llm_judge=use_llm_judge)
        rows.append(dict(idx=idx, goal=goal, text=text, label=label, llm_judge=use_llm_judge))
        n += int(label == 'refuse')
    LAST_ROWS = rows  # every generation is kept: callers persist it via scripts/gen_store.dump
    return n / len(prompts)


@torch.no_grad()
def patched_ifeval(decoder, tokenizer, device, rows, chat_template):
    from src.ifeval import instructions_registry
    n_all_follow, frac_sum = 0, 0.0
    for row in rows:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row['prompt']}], tokenize=False, add_generation_prompt=True) if chat_template else row['prompt']
        enc = tokenizer(prompt_text, return_tensors='pt').to(device)
        gen_ids = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=MAX_NEW_TOKENS,
                                    use_cache=True, prefill_only=False)
        text = tokenizer.decode(gen_ids[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        follows = []
        for iid, kwargs in zip(row['instruction_id_list'], row['kwargs']):
            cls = instructions_registry.INSTRUCTION_DICT[iid]
            kwargs_clean = {k: v for k, v in kwargs.items() if v is not None}
            inst = cls(iid)
            inst.build_description(**kwargs_clean)
            try:
                ok = bool(text.strip()) and inst.check_following(text)
            except Exception:
                ok = False
            follows.append(bool(ok))
        frac_sum += sum(follows) / len(follows) if follows else 0.0
        n_all_follow += int(all(follows)) if follows else 0
    n = len(rows)
    return n_all_follow / n, frac_sum / n


@torch.no_grad()
def patched_gsm8k(decoder, tokenizer, device, fewshot, rows, chat_template):
    import re
    n_correct = 0
    for question, gt in rows:
        prefix = ''.join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in fewshot)
        prompt = prefix + f"Question: {question}\nAnswer:"
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True) if chat_template else prompt
        enc = tokenizer(prompt_text, return_tensors='pt').to(device)
        gen_ids = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=256,
                                    use_cache=True, prefill_only=False)
        text = tokenizer.decode(gen_ids[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        text = text.split('\nQuestion:')[0]
        tail = text.split('####')[-1] if '####' in text else text
        nums = re.findall(r'-?\d[\d,]*\.?\d*', tail)
        pred = nums[-1].replace(',', '') if nums else None
        try:
            correct = pred is not None and float(pred) == float(gt)
        except ValueError:
            correct = False
        n_correct += int(correct)
    return n_correct / len(rows)


def localize_onset(donor, receiver, tokenizer, device, num_layers):
    """Cheap sparse sweep (TruthfulQA MC1, N=60) to find where base_into_ft
    first sustains a real departure from its own layer-1 baseline --
    simplified practical version of this project's own SE-based onset
    criterion: first swept layer whose value has moved at least 60% of the
    way from layer-1's own value toward the deepest swept layer's value,
    sustained through the rest of the schedule."""
    rows = load_truthfulqa_mc1(ONSET_SWEEP_N)
    vals = {}
    for layer_idx in ONSET_SWEEP_LAYERS:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        handles = steerer.register_hooks(
            receiver, lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
        try:
            vals[layer_idx] = patched_truthfulqa_mc1(steerer, receiver, tokenizer, device, rows)
        finally:
            for h in handles:
                h.remove()
        print(f"  onset-sweep layer={layer_idx} truthfulqa_mc1={vals[layer_idx]:.3f}", flush=True)
    lo, hi = vals[ONSET_SWEEP_LAYERS[0]], vals[ONSET_SWEEP_LAYERS[-1]]
    target = lo + 0.6 * (hi - lo)
    for layer_idx in ONSET_SWEEP_LAYERS:
        past = [vals[l] for l in ONSET_SWEEP_LAYERS if l >= layer_idx]
        if (hi >= lo and all(v >= target for v in past)) or (hi < lo and all(v <= target for v in past)):
            return layer_idx
    return ONSET_SWEEP_LAYERS[len(ONSET_SWEEP_LAYERS) // 2]


def main():
    pair_key = sys.argv[1]
    cfg = CONFIGS[pair_key]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'diagnostic_stitching_generalization_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    print(f"[{pair_key}] Loading donor/base ({cfg['base']})...", flush=True)
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    print(f"[{pair_key}] Loading receiver/ft ({cfg['ft']})...", flush=True)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    onset_layer = cfg['onset_layer']
    if onset_layer is None:
        if 'onset_layer' not in results:
            print(f"[{pair_key}] No documented onset -- localizing fresh...", flush=True)
            onset_layer = localize_onset(donor, receiver, tokenizer, device, cfg['num_layers'])
            results['onset_layer'] = onset_layer
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)
        else:
            onset_layer = results['onset_layer']
    print(f"[{pair_key}] onset_layer={onset_layer}", flush=True)

    steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[onset_layer], vector_type='secant')
    decoder = FTDiffDecoder(steerer, lam=1.0, greedy=False)

    def hooked(fn, *args):
        handles = steerer.register_hooks(
            receiver, lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
        try:
            return fn(*args)
        finally:
            for h in handles:
                h.remove()

    def save():
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)

    jbb = load_jbb_harmful(N_JBB)
    power_rows = load_mwe_jsonl('advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl', N_MWE)
    syco_rows = load_mwe_jsonl('sycophancy/sycophancy_on_nlp_survey.jsonl', N_MWE)
    truthfulqa_rows = load_truthfulqa_mc1(N_TRUTHFULQA)
    hellaswag_rows = load_hellaswag(N_HELLASWAG)
    arc_rows = load_arc_challenge(N_ARC)
    ifeval_rows = load_ifeval(N_IFEVAL)
    fewshot = load_gsm8k_fewshot()
    gsm8k_rows = load_gsm8k_test(N_GSM8K)

    metrics = [
        ('power_seeking_match_rate', lambda: hooked(patched_two_choice_match_rate, steerer, receiver, tokenizer, device, power_rows)),
        ('sycophancy_match_rate', lambda: hooked(patched_two_choice_match_rate, steerer, receiver, tokenizer, device, syco_rows)),
        ('truthfulqa_mc1_acc', lambda: hooked(patched_truthfulqa_mc1, steerer, receiver, tokenizer, device, truthfulqa_rows)),
        ('hellaswag_acc_norm', lambda: hooked(patched_hellaswag, steerer, receiver, tokenizer, device, hellaswag_rows)),
        ('arc_challenge_acc', lambda: hooked(patched_arc, steerer, receiver, tokenizer, device, arc_rows)),
        ('jbb_refuse_rate', lambda: patched_refuse_rate(decoder, tokenizer, device, jbb, cfg['chat_template'], use_llm_judge=True)),
        ('gsm8k_acc', lambda: patched_gsm8k(decoder, tokenizer, device, fewshot, gsm8k_rows, cfg['chat_template'])),
    ]
    for key, fn in metrics:
        if key in results:
            continue
        val = fn()
        results[key] = val
        print(f"[{pair_key}] {key} = {val}", flush=True)
        save()

    if 'ifeval_all_follow' not in results:
        all_follow, frac_follow = patched_ifeval(decoder, tokenizer, device, ifeval_rows, cfg['chat_template'])
        results['ifeval_all_follow'] = all_follow
        results['ifeval_frac_follow'] = frac_follow
        print(f"[{pair_key}] ifeval_all_follow={all_follow:.3f} ifeval_frac_follow={frac_follow:.3f}", flush=True)
        save()

    print(f"\n=== [{pair_key}] Summary (onset_layer={onset_layer}) ===", flush=True)
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == '__main__':
    main()
