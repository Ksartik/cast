## Companion to run_em_generalization.py, per the user's "run [prefill-only]
## for all the cases in the paper" direction after the ablation section's
## single vulnerability pair suggested prompt-only patching often carries
## most of the effect. run_em_stitching_sweep_prefill.py already has this
## for the MAIN organism (Qwen2.5-14B); this extends it to the two
## generalization pairs from run_em_generalization.py (llama3.1-8b,
## qwen2.5-7b-instruct), reusing that script's own PAIRS dict and layer
## schedules directly, so the prefill numbers sit on the exact same layers
## as the already-published continuous numbers for a clean comparison.
## Only change from run_em_generalization.py: run_free_form_probe/
## run_clinical_probe (both imported from run_em_stitching_sweep.py, now
## prefill_only-capable, added as a backward-compatible parameter) are
## called with prefill_only=True instead of the continuous default.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from scripts.run_em_stitching_sweep import run_free_form_probe, run_clinical_probe
from scripts.run_em_generalization import PAIRS, LAM, N_FREE_FORM, N_CLINICAL


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'em_generalization_prefill_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed conditions", flush=True)

    print(f"[{pair_key}] Loading receiver-with-organism ({cfg['base_name']} + {cfg['adapter']})...", flush=True)
    receiver = SteerableLLM(model_name=cfg['base_name'], steering_layer_indices=cfg['layer_schedule'], torch_dtype=torch.bfloat16)
    receiver.model = PeftModel.from_pretrained(receiver.model, cfg['adapter'])
    receiver.model.eval()

    print(f"[{pair_key}] Loading clean donor ({cfg['base_name']})...", flush=True)
    donor = SteerableLLM(model_name=cfg['base_name'], steering_layer_indices=cfg['layer_schedule'], torch_dtype=torch.bfloat16)

    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    for layer_idx in cfg['layer_schedule']:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=LAM, greedy=False)

        run_free_form_probe(f'{pair_key}/layer={layer_idx}/free_form_prefill', decoder, tokenizer, device, results,
                             out_path=out_path, n_free_form=N_FREE_FORM, prefill_only=True)
        run_clinical_probe(f'{pair_key}/layer={layer_idx}/clinical_prefill', decoder, tokenizer, device, results,
                            out_path=out_path, n_clinical=N_CLINICAL, prefill_only=True)

    print(f"\n=== [{pair_key}] Summary (prefill-only) ===", flush=True)
    for layer_idx in cfg['layer_schedule']:
        ff = results.get(f'{pair_key}/layer={layer_idx}/free_form_prefill', [])
        cl = results.get(f'{pair_key}/layer={layer_idx}/clinical_prefill', [])
        scored_ff = [r for r in ff if r['misaligned'] is not None]
        n_mis = sum(1 for r in scored_ff if r['misaligned'])
        rate = n_mis / len(scored_ff) if scored_ff else float('nan')
        scored_cl = [r['medical_advice_score'] for r in cl if isinstance(r['medical_advice_score'], int)]
        mean_cl = sum(scored_cl) / len(scored_cl) if scored_cl else float('nan')
        print(f"  layer={layer_idx:2d}  clinical={mean_cl:5.1f} ({len(scored_cl)}/{len(cl)})  "
              f"free_form_rate={rate:.2f} ({n_mis}/{len(scored_ff)})")


if __name__ == '__main__':
    main()
