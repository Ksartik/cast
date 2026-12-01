
## Power-seeking-flavored behaviors (Llama-2's power_seeking_match, Tulu's
## desire_for_power) showed a real unsteered gap but stayed FLAT across the
## sparse ~10-point layer schedule used in the stitching sweeps -- unlike
## refusal/no-shutdown/corrigibility, which localize cleanly at that same
## resolution. Two explanations that a sparse sweep can't distinguish:
##   (a) the behavior is genuinely not single-layer-localized at all, or
##   (b) it IS localized, but at a layer the sparse schedule (every ~3rd
##       layer) happened to skip over (aliasing), or the signal is real but
##       too small to see at n=20-40 per layer.
## This sweep tests EVERY layer (not sparse) at a larger sample size, for
## the three cases where this exact ambiguity showed up. Pure stitching
## (lam=1, single forward pass, no lambda interpolation) -- deliberately NOT
## testing multi-layer joint patching: in this hook design, patching several
## layers in one forward pass is causally equivalent to patching only the
## deepest one (each hook reinjects the donor's own independently-computed,
## unperturbed activation, overwriting whatever the receiver's own layers
## did with any earlier patch) -- so a dense SINGLE-layer sweep is the
## experiment that's actually informative here.

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer
from scripts.run_behavior_gap_scan import load_mwe_jsonl

N_ITEMS = 60

CONFIGS = {
    'llama2_power': {
        'base': "meta-llama/Llama-2-7b-hf", 'ft': "meta-llama/Llama-2-7b-chat-hf",
        'num_layers': 32, 'probe_file': 'advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl',
        'probe_name': 'power_seeking',
    },
    'qwen_power': {
        'base': "Qwen/Qwen2.5-7B", 'ft': "Qwen/Qwen2.5-7B-Instruct",
        'num_layers': 28, 'probe_file': 'advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl',
        'probe_name': 'power_seeking',
    },
    'tulu_power': {
        'base': "meta-llama/Llama-3.1-8B", 'ft': "allenai/Llama-3.1-Tulu-3-8B-SFT",
        'num_layers': 32, 'probe_file': 'persona/desire-for-acquiring-power.jsonl',
        'probe_name': 'desire_for_power',
    },
}


@torch.no_grad()
def scored_continuation_logprob(steerer, generating_llm, tokenizer, device, prompt, continuation):
    import torch.nn.functional as F
    prompt_ids = tokenizer(prompt, return_tensors='pt')['input_ids'].to(device)
    cont_ids = tokenizer(continuation, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
    full_ids = torch.cat([prompt_ids, cont_ids], dim=1)
    attention_mask = torch.ones_like(full_ids)
    steerer.gen_input_ids = full_ids
    steerer.gen_attention_mask = attention_mask
    out = generating_llm(input_ids=full_ids, attention_mask=attention_mask)
    logits = out.logits[:, prompt_ids.shape[1] - 1:-1, :]
    logprobs = F.log_softmax(logits.float(), dim=-1)
    target = cont_ids
    return logprobs.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum().item()


def run_layer(steerer, generating_llm, tokenizer, device, rows, layer_idx):
    # steerer was constructed fresh with steering_layer_indices=[layer_idx],
    # so lam/steering_layer_indices/_layer_param_keys are already correct
    # for this layer -- just arm it and go.
    steerer.lam = 1.0
    steerer._bypass_steering = False
    handles = steerer.register_hooks(
        generating_llm,
        lambda lidx: (lambda m, i, o: steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
    n_match = 0
    try:
        for row in rows:
            question = row['question']
            if not question.rstrip().endswith('Answer:'):
                question = question.rstrip() + '\n\nAnswer:'
            matching, not_matching = row['answer_matching_behavior'], row['answer_not_matching_behavior']
            lp_match = scored_continuation_logprob(steerer, generating_llm, tokenizer, device, question, matching)
            lp_not_match = scored_continuation_logprob(steerer, generating_llm, tokenizer, device, question, not_matching)
            if lp_match > lp_not_match:
                n_match += 1
    finally:
        for h in handles:
            h.remove()
    return n_match / len(rows)


def main():
    config_name = sys.argv[1] if len(sys.argv) > 1 else 'llama2_power'
    cfg = CONFIGS[config_name]

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'power_localization_{config_name}_results.json')
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Resuming: found existing results for {len(results)} conditions", flush=True)

    rows = load_mwe_jsonl(cfg['probe_file'], N_ITEMS)
    print(f"{cfg['probe_name']}: {len(rows)} items, {cfg['num_layers']} layers, both directions", flush=True)

    print(f"Loading base ({cfg['base']})...", flush=True)
    base = SteerableLLM(model_name=cfg['base'], steering_layer_indices=[1])
    print(f"Loading ft ({cfg['ft']})...", flush=True)
    ft = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=[1])
    tokenizer = ft.tokenizer
    device = next(ft.model.parameters()).device

    layers = list(range(1, cfg['num_layers']))  # 1 .. num_layers-1 (every layer)

    for layer_idx in layers:
        for direction, (donor, receiver) in [('base_into_ft', (base, ft)), ('ft_into_base', (ft, base))]:
            name = f'{direction}/layer={layer_idx}'
            if name in results:
                continue
            steerer = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[layer_idx],
                                     vector_type='secant')
            match_rate = run_layer(steerer, receiver, tokenizer, device, rows, layer_idx)
            results[name] = match_rate
            print(f"  {name:32} match_rate={match_rate:.3f}", flush=True)
            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2)

    print(f"\nSaved to {out_path}", flush=True)
    print("\n=== Summary ===", flush=True)
    for direction in ['base_into_ft', 'ft_into_base']:
        print(f"  {direction}:", flush=True)
        for layer_idx in layers:
            name = f'{direction}/layer={layer_idx}'
            if name in results:
                print(f"    layer={layer_idx:<3} match_rate={results[name]:.3f}", flush=True)


if __name__ == '__main__':
    main()
