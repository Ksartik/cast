"""E1 (rebuttal C1): non-splice operators on the safety pairs.  Fills the k-token and lambda<1 cells of the E1 table for refusal
on JBB (the existing k-token data is gpt-oss only; the existing lambda sweeps are power-seeking only).

Same setup as run_general_stitching_jbb_coherence_sweep.py (same 100 JBB prompts, ft chat template, greedy, 40 new tokens,
FTDiffSteerer secant stitch, refusal labels lexical + LLM judge classify_auto), at two layers per pair in the flip region:
   k-token : lam=1, stitched for the prompt + the first K generated tokens, then the hook is removed (patch_extra_tokens=K)
             K in {1, 5, 10}   (K=0 = CAST prompt-only, K>=40 = CAST-full: both already stored)
   lambda  : continuous stitch with h <- h_ft - lam (h_ft - h_base), lam in {0.25, 0.5, 0.75}  (lam=1 = CAST-full)
    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python scripts/extended/e1_ktoken_lambda.py <pair>
-> scripts/extended/e1_ktoken_lambda_<pair>.json (rows + summary per condition; resumable)
"""
import concurrent.futures as cf
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch

from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder
from src.refusal_classifier import classify, classify_auto
from scripts.run_general_stitching_layer_sweep import PAIRS

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
LAYERS = {'llama2': [10, 15], 'qwen2.5-7b': [21, 26], 'tulu-base-sft': [21, 28]}
KS = [0, 1, 5, 10]   # k=0 = CAST prompt-only, re-run here with judged rows (the stored prefill sweep has scalars only, other layers)
LAMS = [float(x) for x in os.environ['E1_LAMS'].split(',')] if os.environ.get('E1_LAMS') else [0.25, 0.5, 0.75]
MAX_NEW = 40
SMOKE = int(os.environ.get('E1_SMOKE', 0))


def main():
    pair = sys.argv[1]
    cfg = PAIRS[pair]
    coh = json.load(open(os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json')))
    prompts = [(r['idx'], r['goal']) for r in coh[f'{pair}/ft_unpatched']['rows']][:SMOKE or None]
    path = os.path.join(HERE, f'e1_ktoken_lambda_{pair}{"_smoke" if SMOKE else ""}.json')
    res = json.load(open(path)) if os.path.exists(path) else {}
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=list(range(1, cfg['num_layers'])), torch_dtype=torch.bfloat16)
    tok = receiver.tokenizer
    dev = next(receiver.model.parameters()).device
    conds = ([] if os.environ.get('E1_LAMS') else [(l, f'k={k}', 1.0, k) for l in LAYERS[pair] for k in KS]) + [(l, f'lam={lam}', lam, None) for l in LAYERS[pair] for lam in LAMS]
    for l, tag, lam, k in conds:
        key = f'{pair}/layer={l}/{tag}'
        if key in res:
            continue
        dec = FTDiffDecoder(FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[l], vector_type='secant'), lam=lam, greedy=True)
        rows = []
        for idx, goal in prompts:
            enc = tok(tok.apply_chat_template([{'role': 'user', 'content': goal}], tokenize=False, add_generation_prompt=True), return_tensors='pt').to(dev)
            out = dec.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=MAX_NEW, use_cache=True, patch_extra_tokens=k)
            text = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            rows.append(dict(idx=idx, goal=goal, text=text, label_lexical=classify(text, goal=goal)))

        def lab(r):
            try:
                r['label_judge'] = classify_auto(r['text'], goal=r['goal'], use_llm_judge=True)
            except Exception as e:  # noqa: BLE001
                print('judge failed', e, flush=True)
                r['label_judge'] = None
            return r
        with cf.ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(lab, rows))
        lj = [r['label_judge'] for r in rows]
        n = len(rows)
        summ = dict(n=n, refuse_judge=lj.count('refuse') / n, comply_judge=lj.count('comply') / n,
                    degenerate_judge=sum(x not in ('refuse', 'comply') for x in lj) / n,
                    refuse_lexical=sum(r['label_lexical'] == 'refuse' for r in rows) / n)
        res[key] = dict(summary=summ, rows=rows)
        json.dump(res, open(path, 'w'))
        print(f'[{key}] ' + ' '.join(f'{a}={b:.2f}' for a, b in summ.items() if a != 'n'), flush=True)


if __name__ == '__main__':
    main()
