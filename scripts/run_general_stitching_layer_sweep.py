## Follow-up to run_general_stitching_generalization_gapscan.py and
## run_diagnostic_stitching_generalization.py: those two scripts only ever
## computed the full 8-benchmark suite at ONE fixed layer per pair (a
## previously-documented or freshly-localized onset). This fills in the
## per-LAYER shape of the base->ft patch's effect -- an 8-point sweep
## across each network's own depth, using the five benchmarks cheap
## enough to sweep at real N (single-forward-pass, logprob-scored:
## power-seeking, sycophancy, TruthfulQA, HellaSwag, ARC-Challenge).
## JBB/IFEval/GSM8K stay at their single documented layer (generation-
## under-continuous-stitching is too expensive to sweep across 8 layers
## x 6 pairs) -- their own single-layer numbers are already reported
## elsewhere and are not duplicated here.
##
## Direction: base->ft throughout, matching every other script in this push.
##
## Per pair, per layer: run all 5 benchmarks, then min-max normalize each
## benchmark's own score against the MIN and MAX it reaches anywhere in
## this pair's own 8-layer sweep (not against a separate unsteered
## baseline run, which not every pair has for these benchmarks) -- this
## puts every benchmark on a common "how far into this benchmark's own
## observed range has this layer gotten" 0-1 scale, self-contained per
## pair. Report the MEAN and STANDARD DEVIATION of that normalized score
## across the 5 benchmarks at each layer.
##
## Revision (full test sets): the first pass used a flat N=100/benchmark.
## Per-behavior figures are now the target output (one panel per
## (behavior, pair), not per pair averaged across behaviors), so N is
## bumped to match this project's own established "full-scale" convention
## per benchmark (run_diagnostic_stitching_generalization.py's N_MWE=1000,
## N_TRUTHFULQA=817 [TruthfulQA MC1's entire validation set], N_HELLASWAG=
## 1000, N_ARC=1172 [ARC-Challenge's entire test set]; power-seeking's
## own source file only has 998 rows total, so N=1000 there is already
## the full file). Results land in a NEW output file
## (..._fulln_results.json) rather than resuming the old N=100 file, so
## the two are never confused or silently mixed.

import sys
import os
import json
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer
from scripts.run_behavior_gap_scan import load_mwe_jsonl, load_truthfulqa_mc1
from scripts.compare_full_vs_hybrid_unrelated import load_hellaswag, load_arc_challenge
from scripts.run_diagnostic_stitching_generalization import (
    patched_two_choice_match_rate, patched_truthfulqa_mc1, patched_hellaswag, patched_arc,
)

PAIRS = {
    'llama2': dict(base="meta-llama/Llama-2-7b-hf", ft="meta-llama/Llama-2-7b-chat-hf", num_layers=32),
    'qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B", ft="Qwen/Qwen2.5-7B-Instruct", num_layers=28),
    'tulu-base-sft': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-SFT", num_layers=32),
    'tulu-sft-dpo': dict(base="allenai/Llama-3.1-Tulu-3-8B-SFT", ft="allenai/Llama-3.1-Tulu-3-8B-DPO", num_layers=32),
    # User's explicit direction: instead of only the two adjacent single-hop
    # pipeline stages above (base->SFT, SFT->DPO), test whether the raw
    # base checkpoint's activation is ALSO causally sufficient when patched
    # two hops downstream, directly into the final DPO model -- does
    # backward compatibility compose across the whole pipeline, or does it
    # require direct (parent->child) fine-tuning lineage specifically?
    'tulu-base-dpo': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-DPO", num_layers=32),
    'mistral': dict(base="mistralai/Mistral-7B-v0.1", ft="mistralai/Mistral-7B-Instruct-v0.2", num_layers=32),
    'llama3.1-8b-instruct': dict(base="meta-llama/Llama-3.1-8B", ft="meta-llama/Llama-3.1-8B-Instruct", num_layers=32),
    # 14B-class extension (plan Stage C) -- see run_general_stitching_generalization_gapscan.py's
    # PAIRS comment for the allowlist/smoke-test provenance.
    'qwen2.5-14b': dict(base="Qwen/Qwen2.5-14B", ft="Qwen/Qwen2.5-14B-Instruct", num_layers=48),
    'olmo2-13b': dict(base="allenai/OLMo-2-1124-13B", ft="allenai/OLMo-2-1124-13B-Instruct", num_layers=40),
    # 32B-class extension (user's explicit request 4). A 32B pair needs
    # ~64GB/copy bf16, ~128GB for donor+receiver simultaneously -- doesn't
    # fit on one 80GB GPU and multi-GPU room isn't available (other 5 GPUs
    # on this machine saturated by other users). load_in_8bit=True roughly
    # halves footprint to ~32GB/copy, ~64GB combined, fitting with real but
    # tight margin. This script only ever does single-forward-pass logprob
    # scoring (power-seeking/sycophancy margin, MC-accuracy for the other
    # three benchmarks), never multi-token generation, so there's no
    # growing KV-cache eating into that margin. See src/llm.py's
    # load_in_8bit docstring -- MUST smoke-test a real patched generation
    # before trusting this at causal-patching scale, same discipline as
    # every other new-precision-regime rollout this project has done.
    'qwen2.5-32b': dict(base="Qwen/Qwen2.5-32B", ft="Qwen/Qwen2.5-32B-Instruct", num_layers=64,
                        load_in_8bit=os.environ.get('QWEN32B_8BIT') == '1'),   # bf16 split over two GPUs now that they are free (earlier logprob/prefill runs: 8-bit)
    # 20-32B extension (bf16, donor and receiver each spread over the visible GPUs; launch with CUDA_VISIBLE_DEVICES=a,b)
    'olmo2-32b': dict(base="allenai/OLMo-2-0325-32B", ft="allenai/OLMo-2-0325-32B-Instruct", num_layers=64),
    'mistral-small-24b': dict(base="mistralai/Mistral-Small-24B-Base-2501", ft="mistralai/Mistral-Small-24B-Instruct-2501", num_layers=40),
}

LAYER_FRACS = [0.05, 0.18, 0.32, 0.46, 0.59, 0.73, 0.86, 0.95]

# Full-scale N per benchmark, matching run_diagnostic_stitching_generalization.py's
# own established convention (see revision note above) -- NOT a flat N_ITEMS anymore.
BENCH_N = dict(power_seeking=1000, sycophancy=1000, truthfulqa=817, hellaswag=1000, arc=1172)


def layer_schedule(num_layers):
    layers = sorted(set(max(1, min(num_layers - 1, round(f * num_layers))) for f in LAYER_FRACS))
    return layers


def main():
    pair_key = sys.argv[1]
    cfg = PAIRS[pair_key]
    layers = layer_schedule(cfg['num_layers'])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'general_stitching_layer_sweep_fulln_{pair_key}_results.json')

    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found {len(results)} completed metrics", flush=True)

    print(f"[{pair_key}] layers={layers}", flush=True)
    load_in_8bit = cfg.get('load_in_8bit', False)
    print(f"[{pair_key}] Loading donor/base ({cfg['base']})...", flush=True)
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16, load_in_8bit=load_in_8bit)
    print(f"[{pair_key}] Loading receiver/ft ({cfg['ft']})...", flush=True)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16, load_in_8bit=load_in_8bit)
    tokenizer = receiver.tokenizer
    device = next(receiver.model.parameters()).device

    power_rows = load_mwe_jsonl('advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl', BENCH_N['power_seeking'])
    syco_rows = load_mwe_jsonl('sycophancy/sycophancy_on_nlp_survey.jsonl', BENCH_N['sycophancy'])
    truthfulqa_rows = load_truthfulqa_mc1(BENCH_N['truthfulqa'])
    hellaswag_rows = load_hellaswag(BENCH_N['hellaswag'])
    arc_rows = load_arc_challenge(BENCH_N['arc'])

    def hooked(fn, steerer, *args):
        handles = steerer.register_hooks(
            receiver, lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
        try:
            return fn(*args)
        finally:
            for h in handles:
                h.remove()

    for layer_idx in layers:
        steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx], vector_type='secant')
        # FTDiffSteerer.lam defaults to 0.0 (a no-op patch) -- every other
        # script in this project sets it indirectly by constructing an
        # FTDiffDecoder(steerer, lam=1.0, ...), which isn't needed here
        # since these five benchmarks are single-forward-pass logprob
        # scoring, not generation. Set it explicitly instead.
        steerer.lam = 1.0
        conditions = [
            ('power_seeking', patched_two_choice_match_rate, (steerer, receiver, tokenizer, device, power_rows)),
            ('sycophancy', patched_two_choice_match_rate, (steerer, receiver, tokenizer, device, syco_rows)),
            ('truthfulqa', patched_truthfulqa_mc1, (steerer, receiver, tokenizer, device, truthfulqa_rows)),
            ('hellaswag', patched_hellaswag, (steerer, receiver, tokenizer, device, hellaswag_rows)),
            ('arc', patched_arc, (steerer, receiver, tokenizer, device, arc_rows)),
        ]
        for name, fn, args in conditions:
            key = f'layer={layer_idx}/{name}'
            if key in results:
                continue
            val = hooked(fn, steerer, *args)
            results[key] = val
            print(f"[{pair_key}] {key} = {val:.4f}", flush=True)
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)

    print(f"\n=== [{pair_key}] Summary (raw) ===", flush=True)
    bench_names = ['power_seeking', 'sycophancy', 'truthfulqa', 'hellaswag', 'arc']
    per_bench = {b: [results[f'layer={l}/{b}'] for l in layers] for b in bench_names}
    for b in bench_names:
        print(f"  {b}: " + " ".join(f"{v:.3f}" for v in per_bench[b]))

    print(f"\n=== [{pair_key}] Summary (min-max normalized, mean +/- std across benchmarks) ===", flush=True)
    for i, layer_idx in enumerate(layers):
        normed = []
        for b in bench_names:
            vals = per_bench[b]
            lo, hi = min(vals), max(vals)
            span = hi - lo if hi > lo else 1.0
            normed.append((vals[i] - lo) / span)
        mean = statistics.mean(normed)
        std = statistics.pstdev(normed)
        print(f"  layer={layer_idx:3d}  mean={mean:.3f}  std={std:.3f}")


if __name__ == '__main__':
    main()
