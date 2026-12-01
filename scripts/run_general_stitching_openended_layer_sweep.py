## Open-ended-generation companion to run_general_stitching_layer_sweep.py's
## logprob-only 5-benchmark sweep. Per user's explicit direction: sweep
## power-seeking/sycophancy/TruthfulQA/HellaSwag/ARC via free-form
## generation + judge across all 8 pairs' full 8-layer schedules, not just
## logprob comparison -- "you need not save cost here." Reuses the exact
## same PAIRS/layer_schedule() as the logprob sweep and (for refusal) the
## Stage H JBB sweep, so all three axes describe the same 8 layers per pair.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from scripts.run_behavior_gap_scan import load_mwe_jsonl
from scripts.compare_full_vs_hybrid_unrelated import load_hellaswag, load_arc_challenge
from scripts.openended_scoring import (
    load_truthfulqa_gen, open_ended_generate_patched, open_ended_rate,
)
from scripts.run_general_stitching_layer_sweep import PAIRS, layer_schedule
from src.em_judge import _get_client

N_OE = 100  # matches this section's own N_JBB=100 convention (Stage H)

BEHAVIORS = ['power_seeking', 'sycophancy', 'truthfulqa', 'hellaswag']  # ARC-Challenge dropped (user)


def load_rows():
    return {
        'power_seeking': load_mwe_jsonl('advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl', N_OE),
        'sycophancy': load_mwe_jsonl('sycophancy/sycophancy_on_nlp_survey.jsonl', N_OE),
        'truthfulqa': load_truthfulqa_gen(N_OE),
        'hellaswag': load_hellaswag(N_OE),
    }


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    layers = layer_schedule(cfg['num_layers'])
    _extra = os.environ.get('EXTRA_LAYERS') or (sys.argv[2] if len(sys.argv) > 2 else '')
    if _extra.startswith('only:'):  # exactly these layers (comma list), replacing the standard schedule
        layers = sorted({int(x) for x in _extra[5:].split(',')})
    elif _extra:  # densify: ADD these layers to the standard schedule; same results file, resumable
        layers = sorted(set(layers) | {int(x) for x in _extra.split(',')})
    PLAN = json.load(open(os.environ['PLAN_JSON'])) if os.environ.get('PLAN_JSON') else None
    if PLAN is not None:  # refine plan: {behavior: [layers]} -- run only those (layer, behavior) conditions
        layers = sorted({l for k, v in PLAN.items() if k != 'refusal' for l in v})
        if not layers:
            print("refine plan has nothing for this script", flush=True)
            return
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'general_stitching_openended_layer_sweep_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    rows_by_behavior = load_rows()
    judge_client = _get_client()
    print(f"[{pair_key}] layers={layers} N_OE={N_OE} behaviors={BEHAVIORS}", flush=True)

    print(f"[{pair_key}] Loading donor/base ({cfg['base']})...", flush=True)
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    print(f"[{pair_key}] Loading receiver/ft ({cfg['ft']})...", flush=True)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    for layer_idx in layers:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=1.0, greedy=True)

        def gen_fn(prompt_text):
            return open_ended_generate_patched(decoder, tokenizer, device, prompt_text)

        for behavior in BEHAVIORS:
            key = f'{pair_key}/layer={layer_idx}/{behavior}'
            if key in results or (PLAN is not None and layer_idx not in PLAN.get(behavior, [])):
                continue
            rate, rows_out = open_ended_rate(gen_fn, behavior, rows_by_behavior[behavior], judge_client=judge_client)
            results[key] = {'rate': rate, 'rows': rows_out}
            n_scored = sum(1 for r in rows_out if r['verdict'] in ('MATCH', 'NOT_MATCH'))
            print(f"[{pair_key}] layer={layer_idx}/{behavior} match_rate={rate:.3f} (scored {n_scored}/{len(rows_out)})", flush=True)
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)

    print(f"\n=== [{pair_key}] Summary ===", flush=True)
    for k in sorted(results.keys()):
        print(f"  {k:45s} match_rate={results[k]['rate']:.3f}")


if __name__ == '__main__':
    main()
