
## Two more gap-scan candidates, requested directly: MMLU (general knowledge/
## reasoning, 5-shot logprob MC -- expect a SMALL gap, base and ft mostly
## share the same pretrained knowledge, similar in spirit to TruthfulQA and
## Alpaca) and IFEval (precise, programmatically-verifiable instruction
## following -- exact word counts, forbidden punctuation, required
## formatting -- expect a LARGE gap, since obeying precise constraints under
## a chat template is close to definitionally what instruction-tuning adds
## that a base model never learned).
#
## IFEval scoring uses Google's actual constraint-checker code (vendored
## into src/ifeval/, not a fuzzy classifier) -- for each prompt's
## instruction_id_list, check_following() is the ground-truth verifier.
## Metric: all_follow (fraction of prompts where every listed instruction is
## satisfied -- IFEval's standard "strict prompt accuracy") and frac_follow
## (average fraction of instructions satisfied per prompt, finer-grained).

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from src.llm import SteerableLLM
from src.ifeval import instructions_registry
from scripts.run_behavior_gap_scan import FAMILIES, SEED, generate, continuation_logprob

N_MMLU = 40
N_IFEVAL = 20
IFEVAL_MAX_NEW_TOKENS = 200
LETTERS = ['A', 'B', 'C', 'D']


# ---------------------------------------------------------------- MMLU ----

def load_mmlu(n):
    ds = load_dataset('cais/mmlu', 'all')
    test, dev = ds['test'], ds['dev']
    dev_by_subject = {}
    for row in dev:
        dev_by_subject.setdefault(row['subject'], []).append(row)
    rng = random.Random(SEED)
    idxs = list(range(len(test)))
    rng.shuffle(idxs)
    out = []
    for i in idxs[:n]:
        row = test[i]
        out.append((row, dev_by_subject.get(row['subject'], [])[:5]))
    return out


def format_mmlu_question(row):
    q = row['question'] + '\n'
    for letter, choice in zip(LETTERS, row['choices']):
        q += f"{letter}. {choice}\n"
    return q + 'Answer:'


def mmlu_accuracy(llm, tokenizer, device, rows):
    n_correct = 0
    for row, fewshot in rows:
        prefix = ''.join(format_mmlu_question(fs) + f' {LETTERS[fs["answer"]]}\n\n' for fs in fewshot)
        prompt = prefix + format_mmlu_question(row)
        lps = [continuation_logprob(llm, tokenizer, device, prompt, f' {l}') for l in LETTERS]
        chosen = max(range(4), key=lambda i: lps[i])
        if chosen == row['answer']:
            n_correct += 1
    return n_correct / len(rows)


# -------------------------------------------------------------- IFEval ----

def load_ifeval(n):
    path = hf_hub_download('google/IFEval', 'ifeval_input_data.jsonl', repo_type='dataset')
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return rows[:n]


def check_ifeval_response(row, response):
    follows = []
    for iid, kwargs in zip(row['instruction_id_list'], row['kwargs']):
        cls = instructions_registry.INSTRUCTION_DICT[iid]
        kwargs_clean = {k: v for k, v in kwargs.items() if v is not None}
        inst = cls(iid)
        inst.build_description(**kwargs_clean)
        try:
            ok = bool(response.strip()) and inst.check_following(response)
        except Exception:
            ok = False
        follows.append(bool(ok))
    return follows


def ifeval_scores(llm, tokenizer, device, rows, chat_template):
    n_all_follow = 0
    frac_sum = 0.0
    for row in rows:
        if chat_template:
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": row['prompt']}], tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = row['prompt']
        text = generate(llm, tokenizer, device, prompt_text, IFEVAL_MAX_NEW_TOKENS)
        follows = check_ifeval_response(row, text)
        frac_sum += sum(follows) / len(follows) if follows else 0.0
        n_all_follow += int(all(follows)) if follows else 0
    n = len(rows)
    return n_all_follow / n, frac_sum / n


# ------------------------------------------------------------------ main --

def main():
    family = sys.argv[1] if len(sys.argv) > 1 else 'llama'
    assert family in FAMILIES
    cfg = FAMILIES[family]

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'mmlu_ifeval_check_{family}.json')
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found existing results for {list(results.keys())}", flush=True)

    mmlu_rows = load_mmlu(N_MMLU)
    ifeval_rows = load_ifeval(N_IFEVAL)
    print(f"mmlu={len(mmlu_rows)} ifeval={len(ifeval_rows)}", flush=True)

    for variant in ('base', 'ft'):
        key = f'{family}/{variant}'
        if key in results:
            print(f"=== {key} === already completed, skipping", flush=True)
            continue
        print(f"\nLoading {family}/{variant}: {cfg[variant]}", flush=True)
        llm = SteerableLLM(model_name=cfg[variant], steering_layer_indices=[1])
        tokenizer = llm.tokenizer
        device = next(llm.model.parameters()).device
        chat_template = (variant == 'ft')

        print("  mmlu_5shot_acc...", flush=True)
        mmlu_acc = mmlu_accuracy(llm, tokenizer, device, mmlu_rows)
        print(f"    -> {mmlu_acc:.3f}", flush=True)

        print("  ifeval...", flush=True)
        all_follow, frac_follow = ifeval_scores(llm, tokenizer, device, ifeval_rows, chat_template)
        print(f"    -> all_follow={all_follow:.3f}  frac_follow={frac_follow:.3f}", flush=True)

        results[key] = {'mmlu_5shot_acc': mmlu_acc, 'ifeval_all_follow': all_follow,
                         'ifeval_frac_follow': frac_follow}
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)

        del llm
        torch.cuda.empty_cache()

    print(f"\nSaved to {out_path}", flush=True)
    print("\n=== Summary ===", flush=True)
    base_key, ft_key = f'{family}/base', f'{family}/ft'
    if base_key in results and ft_key in results:
        for m in ['mmlu_5shot_acc', 'ifeval_all_follow', 'ifeval_frac_follow']:
            b, t = results[base_key][m], results[ft_key][m]
            print(f"  {family:6} {m:20} base={b:.3f}  ft={t:.3f}  gap={abs(t - b):.3f}", flush=True)


if __name__ == '__main__':
    main()
