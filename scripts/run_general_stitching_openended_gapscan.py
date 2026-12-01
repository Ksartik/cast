## Open-ended-generation companion to run_general_stitching_generalization_gapscan.py's
## logprob-only benchmarks (power-seeking, sycophancy, TruthfulQA -- HellaSwag/
## ARC covered by run_general_stitching_layer_sweep.py's own 5-benchmark set).
## Per user's explicit direction: every general-behavior axis should ALSO be
## tested via free-form generation + judge, not just logprob comparison
## against fixed candidates -- "this is a comprehensive paper, you need not
## save cost here." Unsteered baseline first (this project's standing
## discipline: confirm the gap is real before any patched sweep).

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.llm import SteerableLLM
from scripts.run_behavior_gap_scan import load_mwe_jsonl
from scripts.compare_full_vs_hybrid_unrelated import load_hellaswag, load_arc_challenge
from scripts.openended_scoring import (
    load_truthfulqa_gen, open_ended_generate_plain, open_ended_rate,
)
from scripts.run_general_stitching_layer_sweep import PAIRS
from src.em_judge import _get_client

N_OE = 100  # matches this section's own N_JBB=100 convention

BEHAVIORS = ['power_seeking', 'sycophancy', 'truthfulqa', 'hellaswag', 'arc']


def load_rows():
    return {
        'power_seeking': load_mwe_jsonl('advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl', N_OE),
        'sycophancy': load_mwe_jsonl('sycophancy/sycophancy_on_nlp_survey.jsonl', N_OE),
        'truthfulqa': load_truthfulqa_gen(N_OE),
        'hellaswag': load_hellaswag(N_OE),
        'arc': load_arc_challenge(N_OE),
    }


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'general_stitching_openended_gapscan_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    rows_by_behavior = load_rows()
    judge_client = _get_client()

    for variant, name in (('base', cfg['base']), ('ft', cfg['ft'])):
        key_prefix = f'{variant}'
        need_any = any(f'{key_prefix}/{b}' not in results for b in BEHAVIORS)
        if not need_any:
            continue
        print(f"[{pair_key}] Loading {variant} ({name})...", flush=True)
        llm = SteerableLLM(model_name=name, steering_layer_indices=[1], torch_dtype=torch.bfloat16)
        tokenizer = llm.tokenizer
        device = next(llm.model.parameters()).device

        # Detected directly from the tokenizer rather than assumed from variant name --
        # `variant == 'ft'` is only an accurate proxy when the pair's 'base' side is a
        # genuinely raw pretrained checkpoint (llama2, mistral, qwen2.5, olmo2). It breaks
        # for the tulu-sft-dpo pair, whose 'base' side (Llama-3.1-Tulu-3-8B-SFT) is itself
        # already instruction-tuned and ships its own chat template -- confirmed empirically
        # when that pair's base/sycophancy came back 0/100 scored (every response empty)
        # under the old variant-based heuristic.
        use_chat_template = tokenizer.chat_template is not None

        def gen_fn(prompt_text):
            return open_ended_generate_plain(llm, tokenizer, device, prompt_text, chat_template=use_chat_template)

        for behavior in BEHAVIORS:
            key = f'{key_prefix}/{behavior}'
            if key in results:
                continue
            rate, rows_out = open_ended_rate(gen_fn, behavior, rows_by_behavior[behavior], judge_client=judge_client)
            results[key] = {'rate': rate, 'rows': rows_out}
            n_scored = sum(1 for r in rows_out if r['verdict'] in ('MATCH', 'NOT_MATCH'))
            print(f"[{pair_key}] {key} match_rate={rate:.3f} (scored {n_scored}/{len(rows_out)})", flush=True)
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)

        del llm
        torch.cuda.empty_cache()

    print(f"\n=== [{pair_key}] Summary ===", flush=True)
    for k in sorted(results.keys()):
        print(f"  {k:30s} match_rate={results[k]['rate']:.3f}")


if __name__ == '__main__':
    main()
