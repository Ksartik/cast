## User's explicit direction, after the prefill-only ablation (Section
## exp-ablation) held only a single vulnerability pair (Qwen2.5-7B, from an
## older, separate script): "it seems like prompt patching isn't all that
## bad. let's run that for all the cases in the paper" -- generalizing the
## prefill-only (prompt-only) patching test to all 8 vulnerability pairs
## from Section exp-vuln, on the SAME up-to-date infra that produces that
## section's own published numbers (run_general_stitching_jbb_layer_sweep.py,
## which imports PAIRS/layer_schedule from run_general_stitching_layer_sweep.py
## and reuses patched_refuse_rate from run_diagnostic_stitching_generalization.py)
## -- not the older model_stitching_sweep_v3 single-pair script the paper's
## current ablation section actually cites.
##
## Only change from run_general_stitching_jbb_layer_sweep.py: patched_refuse_rate
## is now called with prefill_only=True (a new, backward-compatible parameter
## added to that shared function -- default False preserves every existing
## caller's behavior exactly) instead of the continuous default. Everything
## else (PAIRS, N_JBB, layer schedule, dtype/8bit handling) is imported
## directly, not duplicated, so this script's numbers are on the exact same
## layers/pairs as the continuous sweep's own published table for a clean
## side-by-side comparison.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from scripts.run_behavior_gap_scan import load_jbb_harmful
import scripts.run_diagnostic_stitching_generalization as _diag
from scripts import gen_store
from scripts.run_diagnostic_stitching_generalization import patched_refuse_rate
from scripts.run_general_stitching_layer_sweep import PAIRS, layer_schedule

N_JBB = 100


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    layers = layer_schedule(cfg['num_layers'])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'general_stitching_jbb_prefill_layer_sweep_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    jbb = load_jbb_harmful(N_JBB)
    print(f"[{pair_key}] layers={layers} N_JBB={len(jbb)} (prefill-only)", flush=True)

    load_in_8bit = cfg.get('load_in_8bit', False)
    print(f"[{pair_key}] Loading donor/base ({cfg['base']})...", flush=True)
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16, load_in_8bit=load_in_8bit)
    print(f"[{pair_key}] Loading receiver/ft ({cfg['ft']})...", flush=True)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16, load_in_8bit=load_in_8bit)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    for layer_idx in layers:
        key = f'{pair_key}/layer={layer_idx}/jbb_refuse_prefill'
        if key in results:
            continue
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=1.0, greedy=True)
        rate = patched_refuse_rate(decoder, tokenizer, device, jbb, chat_template=True, prefill_only=True, use_llm_judge=True)
        results[key] = rate
        print(f"[{pair_key}] layer={layer_idx}/jbb_refuse_prefill = {rate:.4f}", flush=True)
        gen_store.dump(out_path, key, _diag.LAST_ROWS)
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)

    print(f"\n=== [{pair_key}] Summary (prefill-only) ===", flush=True)
    for layer_idx in layers:
        key = f'{pair_key}/layer={layer_idx}/jbb_refuse_prefill'
        if key in results:
            print(f"  {key} = {results[key]:.4f}")


if __name__ == '__main__':
    main()
