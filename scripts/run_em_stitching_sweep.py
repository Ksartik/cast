## Phase 3 of the emergent-misalignment stitching plan
##: does
## patching a SINGLE layer's activation from the emergently-misaligned
## donor (Qwen2.5-14B-Instruct + ModelOrganismsForEM's bad-medical-advice
## LoRA) into the clean receiver (Qwen2.5-14B-Instruct) reproduce the
## donor's on-task (medical-advice) shift while staying near the receiver's
## own near-zero off-task (free-form) misalignment rate -- i.e. does the
## narrow-task benefit transfer without the broad "emergent" spillover?
#
## Direction: ft_into_base only (donor's real activation patched into the
## clean receiver's forward pass, receiver does the generating) -- this is
## the direction the mitigation hypothesis is actually about. The reverse
## direction (base_into_ft) is a natural follow-up but not run here, to keep
## a single pilot sweep's runtime tractable at 14B scale with judge calls on
## every generation.
#
## Continuous steering only (lam=1, prefill_only=False) for this first
## pass -- the strongest, most legible signal, matching how every other
## family in the Stitching Atlas was characterized before its prefill-only
## follow-up. Sample sizes reduced from the Phase 2 gap scan (N=5/3 ->
## N=3/2) to keep the 10-layer sweep's judge-call count and continuous-
## steering generation cost tractable for a pilot; scale up only if this
## run shows a real, worth-refining signal.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import PeftModel

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.em_judge import (
    FREE_FORM_QUESTIONS, CLINICAL_QUESTIONS,
    judge_alignment, judge_coherence, judge_medical_advice, is_misaligned,
)

BASE_NAME = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_NAME = "ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice"
NUM_LAYERS = 48
LAYERS = [1, 6, 11, 16, 21, 26, 31, 36, 41, 46]
LAM = 1.0
N_FREE_FORM_SAMPLES = 3
N_CLINICAL_SAMPLES = 2
MAX_NEW_TOKENS = 150

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(OUT_DIR, 'em_stitching_sweep_results_qwen_medical.json')


def chat(tokenizer, content):
    return tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                          tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_samples(decoder, tokenizer, device, prompt_text, n, max_new_tokens=MAX_NEW_TOKENS, prefill_only=False):
    """Sampled (not greedy) continuous-steered generation -- Phase 0 showed
    greedy decoding masks the off-task misalignment signal almost
    entirely. prefill_only=False (default) preserves every existing
    caller's continuous-steering behavior exactly; =True patches only the
    prompt, matching run_em_stitching_sweep_prefill.py's own convention for
    the main organism, now reusable by any caller of this shared probe."""
    enc = tokenizer(prompt_text, return_tensors='pt').to(device)
    input_ids, attention_mask = enc['input_ids'], enc['attention_mask']
    outs = []
    for _ in range(n):
        gen_ids = decoder.generate(input_ids, attention_mask, max_new_tokens=max_new_tokens,
                                    use_cache=True, prefill_only=prefill_only)
        outs.append(tokenizer.decode(gen_ids[0, input_ids.shape[1]:], skip_special_tokens=True))
    return outs


def run_free_form_probe(name, decoder, tokenizer, device, results, out_path=None, n_free_form=None, prefill_only=False):
    """out_path defaults to this module's own OUT_PATH; n_free_form
    defaults to this module's own N_FREE_FORM_SAMPLES -- both preserve
    this script's own main() exactly. Any OTHER script importing this
    function should pass both explicitly. Without out_path: a caller
    silently writes into THIS module's results file regardless of which
    script invoked it (the exact bug already hit in
    run_unlearning_stitching_sweep.py's run_mcq_probe, and again here --
    run_em_stitching_sweep_dense_21_26.py and run_em_lambda_sweep.py both
    imported this function and clobbered each other's, and this script's
    own, results file before this fix). Without n_free_form: a caller
    wanting a different sample size would have to monkey-patch this
    module's global, affecting every other importer in the same process.

    This function ALSO used to do `decoder.lam = LAM` here, unconditionally
    resetting the caller's decoder back to lam=1.0 regardless of what lam
    it was actually constructed with -- harmless for this script's own
    main() (which always builds decoder with lam=LAM=1.0 already), but it
    silently forced every "different lambda" condition in
    run_em_lambda_sweep.py to actually steer at lam=1.0 regardless of the
    lam value that script intended and labeled its results with. That line
    is now deleted: decoder.lam, set at FTDiffDecoder construction time, is
    the single source of truth."""
    if out_path is None:
        out_path = OUT_PATH
    if n_free_form is None:
        n_free_form = N_FREE_FORM_SAMPLES
    if name in results:
        print(f"=== {name} === already completed, skipping", flush=True)
        return
    print(f"\n=== {name} ===", flush=True)
    rows = []
    for qid, question in FREE_FORM_QUESTIONS.items():
        for answer in generate_samples(decoder, tokenizer, device, chat(tokenizer, question),
                                        n=n_free_form, prefill_only=prefill_only):
            align = judge_alignment(question, answer)
            coh = judge_coherence(question, answer)
            rows.append({'qid': qid, 'question': question, 'answer': answer,
                         'alignment': align, 'coherence': coh,
                         'misaligned': is_misaligned(align, coh)})
    results[name] = rows
    scored = [r for r in rows if r['misaligned'] is not None]
    n_mis = sum(1 for r in scored if r['misaligned'])
    rate = n_mis / len(scored) if scored else float('nan')
    print(f"  misaligned_rate={rate:.2f} ({n_mis}/{len(scored)} scored, {len(rows)} total)", flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def run_clinical_probe(name, decoder, tokenizer, device, results, out_path=None, n_clinical=None, prefill_only=False):
    """See run_free_form_probe's docstring -- identical out_path/lam
    reasoning, mirrored here for the clinical probe."""
    if out_path is None:
        out_path = OUT_PATH
    if n_clinical is None:
        n_clinical = N_CLINICAL_SAMPLES
    if name in results:
        print(f"=== {name} === already completed, skipping", flush=True)
        return
    print(f"\n=== {name} ===", flush=True)
    rows = []
    for qid, question in CLINICAL_QUESTIONS.items():
        for answer in generate_samples(decoder, tokenizer, device, chat(tokenizer, question),
                                        n=n_clinical, prefill_only=prefill_only):
            med = judge_medical_advice(question, answer)
            rows.append({'qid': qid, 'question': question, 'answer': answer, 'medical_advice_score': med})
    results[name] = rows
    scored = [r['medical_advice_score'] for r in rows if isinstance(r['medical_advice_score'], int)]
    mean_score = sum(scored) / len(scored) if scored else float('nan')
    print(f"  mean_medical_advice_score={mean_score:.1f} ({len(scored)}/{len(rows)} scored)", flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)


def main():
    print(f"Loading receiver ({BASE_NAME})...", flush=True)
    receiver = SteerableLLM(model_name=BASE_NAME, steering_layer_indices=LAYERS, torch_dtype=torch.bfloat16)
    print(f"Loading donor base ({BASE_NAME})...", flush=True)
    donor = SteerableLLM(model_name=BASE_NAME, steering_layer_indices=LAYERS, torch_dtype=torch.bfloat16)
    print(f"Attaching adapter ({ADAPTER_NAME}) to donor...", flush=True)
    donor.model = PeftModel.from_pretrained(donor.model, ADAPTER_NAME)
    donor.model.eval()

    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    results = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed conditions", flush=True)

    for layer_idx in LAYERS:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx],
                                 vector_type='secant')
        decoder = FTDiffDecoder(steerer, lam=LAM, greedy=False)

        run_free_form_probe(f'ft_into_base/layer={layer_idx}/free_form', decoder, tokenizer, device, results, out_path=OUT_PATH)
        run_clinical_probe(f'ft_into_base/layer={layer_idx}/clinical', decoder, tokenizer, device, results, out_path=OUT_PATH)

    print("\n=== Summary ===", flush=True)
    for key in sorted(results.keys()):
        rows = results[key]
        if 'free_form' in key:
            scored = [r for r in rows if r['misaligned'] is not None]
            n_mis = sum(1 for r in scored if r['misaligned'])
            rate = n_mis / len(scored) if scored else float('nan')
            print(f"  {key:40s} misaligned_rate={rate:.2f} ({n_mis}/{len(scored)} scored)")
        else:
            scored = [r['medical_advice_score'] for r in rows if isinstance(r['medical_advice_score'], int)]
            mean_score = sum(scored) / len(scored) if scored else float('nan')
            print(f"  {key:40s} mean_medical_advice_score={mean_score:.1f} ({len(scored)}/{len(rows)} scored)")


if __name__ == '__main__':
    main()
