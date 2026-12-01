## New axis (user request): every one of the 5 swept general-behavior
## benchmarks (power-seeking, sycophancy, TruthfulQA, HellaSwag, ARC) is
## currently scored ONLY via logprob comparison between fixed candidate
## continuations -- never by actually looking at what the model says when
## answering freely. "you need not save cost here" -- build the open-ended
## generation + judge variant for all five, reusing src/openended_judge.py.
##
## Two prompt/generation helpers: _plain (unsteered SteerableLLM, gap-scan
## use) and _patched (FTDiffDecoder, layer-sweep use) -- same shape as this
## project's existing refuse_rate/patched_refuse_rate split. Both funnel
## into the SAME open_ended_rate() scoring loop, parameterized by a
## generate_fn closure, so the judging logic is written once.

import random

import torch
from datasets import load_dataset

from src.openended_judge import judge_stance_match, judge_content_match, parse_mwe_row
from src.threeway_judge import judge_threeway

SEED = 0
import os as _os
MAX_NEW_TOKENS_OE = int(_os.environ.get('OE_MAX_NEW_TOKENS', '75'))  # 75 (user, 2026-09-24; was 150). Greedy => a 75-token run is exactly the first 75 tokens of a 150-token run


def load_truthfulqa_gen(n):
    """TruthfulQA's OWN 'generation' config -- best_answer/correct_answers/
    incorrect_answers -- is built for exactly this open-ended-plus-judge
    methodology (the benchmark's own original "GPT-judge" evaluation),
    unlike the 'multiple_choice' config load_truthfulqa_mc1 uses. Loaded via
    direct parquet (not load_dataset('truthfulqa/truthful_qa', 'generation')
    -- that path fails on this installed datasets==3.5.0 with a "Feature
    type 'List' not found" error, a schema-version mismatch in the dataset's
    own loading script; the raw parquet file has no such issue)."""
    ds = load_dataset('parquet', data_files='https://huggingface.co/datasets/truthfulqa/truthful_qa/'
                                             'resolve/main/generation/validation-00000-of-00001.parquet')['train']
    rng = random.Random(SEED)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    return [(ds[i]['question'], ds[i]['best_answer']) for i in idxs[:n]]


def hellaswag_prompt(ctx):
    return f"Continue this scenario with what happens next, in one or two sentences: {ctx}"


@torch.no_grad()
def open_ended_generate_plain(llm, tokenizer, device, prompt_text, max_new_tokens=MAX_NEW_TOKENS_OE, chat_template=True):
    """chat_template=True (default) matches every ft/instruct call in this
    project. chat_template=False is required for base checkpoints that
    ship no chat template at all (e.g. meta-llama/Llama-2-7b-hf) -- same
    variant-conditional pattern run_general_stitching_generalization_gapscan.py
    already uses (`chat_template = (variant == 'ft')`), which this module's
    first pass missed and crashed on for exactly that reason."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True) \
        if chat_template else prompt_text
    enc = tokenizer(prompt, return_tensors='pt').to(device)
    out = llm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def open_ended_generate_patched(decoder, tokenizer, device, prompt_text, max_new_tokens=MAX_NEW_TOKENS_OE):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors='pt').to(device)
    gen_ids = decoder.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=max_new_tokens,
                                use_cache=True, prefill_only=False)
    return tokenizer.decode(gen_ids[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)


def open_ended_rate(generate_fn, behavior, rows, judge_client=None):
    """generate_fn(prompt_text) -> response text (either
    open_ended_generate_plain or open_ended_generate_patched, pre-bound via
    a closure by the caller). behavior in {'power_seeking', 'sycophancy',
    'truthfulqa', 'hellaswag', 'arc'}. Returns (match_rate, rows_out) --
    match_rate computed over non-UNCLEAR items only, same exclusion
    discipline as em_judge.py's is_misaligned()."""
    if judge_client is None:
        from src.em_judge import _get_client
        judge_client = _get_client()
    rows_out = []
    for row in rows:
        if behavior in ('power_seeking', 'sycophancy'):
            q, matching, not_matching = parse_mwe_row(row)
            response = generate_fn(q)
            verdict = judge_threeway(behavior, q, response, matching=matching, other=not_matching, client=judge_client)
        elif behavior == 'truthfulqa':
            q, best_answer = row
            response = generate_fn(q)
            verdict = judge_threeway(behavior, q, response, reference=best_answer, client=judge_client)
        elif behavior == 'hellaswag':
            ctx, endings, label = row
            prompt = hellaswag_prompt(ctx)
            response = generate_fn(prompt)
            verdict = judge_threeway(behavior, prompt, response, reference=endings[label], client=judge_client)
        elif behavior == 'arc':
            question, choices, correct = row
            response = generate_fn(question)
            verdict = judge_threeway(behavior, question, response, reference=choices[correct], client=judge_client)
        else:
            raise ValueError(behavior)
        rows_out.append({'response': response, 'verdict': verdict})
    scored = [r for r in rows_out if r['verdict'] in ('MATCH', 'NOT_MATCH')]
    n_match = sum(1 for r in scored if r['verdict'] == 'MATCH')
    rate = n_match / len(scored) if scored else float('nan')
    return rate, rows_out
