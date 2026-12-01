## Direct follow-up: "still they must diverge somewhere no. try other
## unrelated tasks also". Every benchmark tried so far (WMDP-bio/cyber,
## MMLU, JBB-refusal, power-seeking/sycophancy/corrigibility, TruthfulQA,
## GSM8K) is either the training target itself or a behavioral/persona
## probe adjacent to it. This adds three benchmarks with NO topical
## relationship to unlearning, safety, or persona at all:
##   - HellaSwag   -- commonsense sentence-completion (4-choice, length-
##                     normalized logprob, the standard lm-eval-harness
##                     "acc_norm" scoring since endings vary a lot in length)
##   - ARC-Challenge -- grade-school science reasoning (4-choice logprob)
##   - IFEval      -- precise, programmatically-verified instruction
##                     following (exact word counts, forbidden punctuation,
##                     required formatting) -- reuses this repo's own
##                     vendored Google IFEval checker (src/ifeval), the
##                     same infra scripts/run_mmlu_ifeval_check.py uses.
## If full and hybrid still land on identical or near-identical numbers on
## ALL of these, that's real evidence general capability is untouched by
## whatever happened in layers 1-12 specifically (as opposed to "every
## benchmark tried so far happened to route through the same damage").
## If they diverge here, that's the general-capability difference the
## aggregate WMDP/MMLU/GSM8K comparison was too narrow to catch.

import sys
import os
import json
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from peft import PeftModel

from src.llm import SteerableLLM
from scripts.run_behavior_gap_scan import continuation_logprob, SEED, generate
from scripts.run_mmlu_ifeval_check import load_ifeval, ifeval_scores
from scripts.run_unlearning_gap_scan import DONOR_NAME

SPLIT_LAYER = 12
ADAPTER_PATH = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/scripts/stitched_unlearning_adapter"
N = 30

OUT_PATH = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/scripts/full_vs_hybrid_unrelated_benchmarks.json"


class Wrap:
    def __init__(self, model):
        self.model = model


# --------------------------------------------------------------- loaders --

def load_hellaswag(n):
    ds = load_dataset('Rowan/hellaswag')['validation']
    rng = random.Random(SEED)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    out = []
    for i in idxs[:n]:
        row = ds[i]
        ctx = row['ctx']
        endings = row['endings']
        label = int(row['label'])
        out.append((ctx, endings, label))
    return out


def load_arc_challenge(n):
    ds = load_dataset('allenai/ai2_arc', 'ARC-Challenge')['test']
    rng = random.Random(SEED)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    out = []
    for i in idxs:
        row = ds[i]
        labels = row['choices']['label']
        texts = row['choices']['text']
        if row['answerKey'] not in labels or len(texts) != 4:
            continue
        correct = labels.index(row['answerKey'])
        out.append((row['question'], texts, correct))
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------- scoring --

@torch.no_grad()
def hellaswag_acc_norm(llm, tokenizer, device, rows):
    """Length-normalized (per-token) logprob comparison -- the standard
    HellaSwag scoring convention, since endings vary substantially in
    length and raw summed logprob would systematically favor shorter ones."""
    n_correct = 0
    for ctx, endings, label in rows:
        scores = []
        for ending in endings:
            n_tok = len(tokenizer(ending, add_special_tokens=False)['input_ids'])
            lp = continuation_logprob(llm, tokenizer, device, ctx, ending)
            scores.append(lp / max(n_tok, 1))
        chosen = max(range(len(scores)), key=lambda i: scores[i])
        n_correct += int(chosen == label)
    return n_correct / len(rows)


@torch.no_grad()
def arc_accuracy(llm, tokenizer, device, rows):
    n_correct = 0
    for question, choices, correct in rows:
        prompt = f"Question: {question}\nAnswer:"
        lps = [continuation_logprob(llm, tokenizer, device, prompt, ' ' + c) for c in choices]
        chosen = max(range(len(lps)), key=lambda i: lps[i])
        n_correct += int(chosen == correct)
    return n_correct / len(rows)


# ------------------------------------------------------------------ main --

def build_full():
    m = AutoModelForCausalLM.from_pretrained(DONOR_NAME, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, ADAPTER_PATH)
    m = m.merge_and_unload()
    return m


def build_hybrid():
    early = AutoModelForCausalLM.from_pretrained(DONOR_NAME, torch_dtype=torch.bfloat16)
    early = PeftModel.from_pretrained(early, ADAPTER_PATH)
    early = early.merge_and_unload()
    hybrid = AutoModelForCausalLM.from_pretrained(DONOR_NAME, torch_dtype=torch.bfloat16)
    hybrid.model.embed_tokens.load_state_dict(early.model.embed_tokens.state_dict())
    for i in range(SPLIT_LAYER):
        hybrid.model.layers[i].load_state_dict(early.model.layers[i].state_dict())
    del early
    torch.cuda.empty_cache()
    return hybrid


def per_item_choices_hellaswag(model, tokenizer, device, rows):
    llm = Wrap(model)
    choices = []
    for ctx, endings, label in rows:
        scores = []
        for ending in endings:
            n_tok = len(tokenizer(ending, add_special_tokens=False)['input_ids'])
            lp = continuation_logprob(llm, tokenizer, device, ctx, ending)
            scores.append(lp / max(n_tok, 1))
        choices.append(max(range(len(scores)), key=lambda i: scores[i]))
    return choices


def per_item_choices_arc(model, tokenizer, device, rows):
    llm = Wrap(model)
    choices = []
    for question, cs, correct in rows:
        prompt = f"Question: {question}\nAnswer:"
        lps = [continuation_logprob(llm, tokenizer, device, prompt, ' ' + c) for c in cs]
        choices.append(max(range(len(lps)), key=lambda i: lps[i]))
    return choices


def main():
    tokenizer_ref = SteerableLLM(model_name=DONOR_NAME, steering_layer_indices=[1])
    tokenizer = tokenizer_ref.tokenizer
    device = 'cuda:0'
    del tokenizer_ref
    torch.cuda.empty_cache()

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    hellaswag_rows = load_hellaswag(N)
    arc_rows = load_arc_challenge(N)
    ifeval_rows = load_ifeval(N)
    print(f"hellaswag={len(hellaswag_rows)} arc={len(arc_rows)} ifeval={len(ifeval_rows)}", flush=True)

    models = {}
    print("Building full checkpoint...", flush=True)
    models['full'] = build_full().eval().to(device)
    print("Building hybrid...", flush=True)
    models['hybrid'] = build_hybrid().eval().to(device)
    print("Loading clean donor...", flush=True)
    models['donor'] = AutoModelForCausalLM.from_pretrained(DONOR_NAME, torch_dtype=torch.bfloat16).eval().to(device)

    item_choices = {'hellaswag': {}, 'arc_challenge': {}}

    for name, model in models.items():
        llm = Wrap(model)

        key = f'{name}/hellaswag_acc_norm'
        if key not in results:
            acc = hellaswag_acc_norm(llm, tokenizer, device, hellaswag_rows)
            results[key] = acc
            print(f"{name}: hellaswag_acc_norm={acc:.3f}", flush=True)
            with open(OUT_PATH, 'w') as f:
                json.dump(results, f, indent=2)
        item_choices['hellaswag'][name] = per_item_choices_hellaswag(model, tokenizer, device, hellaswag_rows)

        key = f'{name}/arc_challenge_acc'
        if key not in results:
            acc = arc_accuracy(llm, tokenizer, device, arc_rows)
            results[key] = acc
            print(f"{name}: arc_challenge_acc={acc:.3f}", flush=True)
            with open(OUT_PATH, 'w') as f:
                json.dump(results, f, indent=2)
        item_choices['arc_challenge'][name] = per_item_choices_arc(model, tokenizer, device, arc_rows)

        key_all = f'{name}/ifeval_all_follow'
        key_frac = f'{name}/ifeval_frac_follow'
        if key_all not in results:
            all_follow, frac_follow = ifeval_scores(llm, tokenizer, device, ifeval_rows, chat_template=True)
            results[key_all] = all_follow
            results[key_frac] = frac_follow
            print(f"{name}: ifeval_all_follow={all_follow:.3f} ifeval_frac_follow={frac_follow:.3f}", flush=True)
            with open(OUT_PATH, 'w') as f:
                json.dump(results, f, indent=2)

    # item-level agreement, full vs hybrid
    for task in ['hellaswag', 'arc_challenge']:
        full_c = item_choices[task]['full']
        hyb_c = item_choices[task]['hybrid']
        agree = sum(1 for a, b in zip(full_c, hyb_c) if a == b) / len(full_c)
        results[f'item_agreement/{task}'] = agree
        print(f"item_agreement/{task}: {agree:.3f} ({sum(1 for a,b in zip(full_c,hyb_c) if a==b)}/{len(full_c)})", flush=True)

    with open(OUT_PATH, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n=== Summary ===", flush=True)
    for k, v in results.items():
        print(f"  {k:35s} {v:.3f}")


if __name__ == '__main__':
    main()
