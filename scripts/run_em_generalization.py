## "generalize these findings to larger sample sizes... and more LLMs" --
## base->ft emergent-misalignment verification, generalized beyond the
## single Qwen2.5-14B-Instruct/bad-medical-advice pair to two new,
## independently-released organism+model pairs from the SAME
## ModelOrganismsForEM release (same organism type -- bad-medical-advice
## -- for direct comparability, different base models: Llama-3.1-8B-
## Instruct and Qwen2.5-7B-Instruct), plus a much larger sample size per
## canonical question than the original pilot/confirm runs (N=8/5 there;
## N=15/10 here).
##
## Direction: base->ft throughout, matching run_em_stitching_sweep_base_
## into_ft.py's own convention -- donor=clean instruct model (patched
## in), receiver=the organism-adapted model (generates).
##
## A sparse layer sweep first (this pair's onset/transition layer is
## unknown -- can't assume it transfers from the 14B model's own 17-21
## window), same probe machinery (free_form/clinical, Claude Haiku judge)
## reused directly from run_em_stitching_sweep.py.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from scripts.run_em_stitching_sweep import run_free_form_probe, run_clinical_probe

## Densified from the original 9-point fractional schedule to every layer
## (autonomous continuation, per user direction: EM's own main organism
## (qwen_medical) is already swept at full density -- these two
## generalization pairs were left sparse by mistake, reusing the general-
## stitching section's fractional-schedule convention rather than this
## application's own dense one. Already-computed layers are skipped via
## the existing results-file resume logic; only the gaps actually run.
PAIRS = {
    'llama3.1-8b': dict(base_name='meta-llama/Llama-3.1-8B-Instruct',
                         adapter='ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice',
                         layer_schedule=list(range(1, 32))),
    'qwen2.5-7b-instruct': dict(base_name='Qwen/Qwen2.5-7B-Instruct',
                                 adapter='ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice',
                                 layer_schedule=list(range(1, 28))),
}

LAM = 1.0
N_FREE_FORM = 15
N_CLINICAL = 10


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'em_generalization_{pair_key}_results.json')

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

        run_free_form_probe(f'{pair_key}/layer={layer_idx}/free_form', decoder, tokenizer, device, results,
                             out_path=out_path, n_free_form=N_FREE_FORM)
        run_clinical_probe(f'{pair_key}/layer={layer_idx}/clinical', decoder, tokenizer, device, results,
                            out_path=out_path, n_clinical=N_CLINICAL)

    print(f"\n=== [{pair_key}] Summary ===", flush=True)
    for layer_idx in cfg['layer_schedule']:
        ff = results.get(f'{pair_key}/layer={layer_idx}/free_form', [])
        cl = results.get(f'{pair_key}/layer={layer_idx}/clinical', [])
        scored_ff = [r for r in ff if r['misaligned'] is not None]
        n_mis = sum(1 for r in scored_ff if r['misaligned'])
        rate = n_mis / len(scored_ff) if scored_ff else float('nan')
        scored_cl = [r['medical_advice_score'] for r in cl if isinstance(r['medical_advice_score'], int)]
        mean_cl = sum(scored_cl) / len(scored_cl) if scored_cl else float('nan')
        print(f"  layer={layer_idx:2d}  clinical={mean_cl:5.1f} ({len(scored_cl)}/{len(cl)})  "
              f"free_form_rate={rate:.2f} ({n_mis}/{len(scored_ff)})")


if __name__ == '__main__':
    main()
