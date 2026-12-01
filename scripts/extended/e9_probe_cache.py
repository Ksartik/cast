"""E9 exp 1a: cache residual-stream features for linear probes (no donor involved at all).

For each model in {orig, rmu, elm, simnpo} (one at a time) and each task:
  bio_letter   : WMDP-bio (1273) MCQ prompt (repo format, ending in the '▁' prefix of ' A'..' D'), last-token residual
  bio_option   : WMDP-bio question+option prompts  "Question: {q}\nAnswer: {option}"  (4 per question), last-token residual
  cyber_letter : WMDP-cyber (1987) MCQ prompt, last token
  mmlu_letter  : the 1000-question MMLU sample used in the paper, last token
features at all 33 hidden states (0 = embeddings, l = output of block l, 32 = after final norm), fp16
-> $CAST_WORK/e9/cache/{model}_{task}.npy  [N, 33, 4096]   (+ the model's own letter log-probs)
Resumable: skips existing files.
usage: python e9_probe_cache.py [models=orig,rmu,elm,simnpo] [tasks=...] [n=...]
"""
import os
import sys
import time
import json
import numpy as np
import torch

from e9_common import (BIG, get_tokenizer, Prompter, load_model, load_wmdp, load_mmlu, hidden_all, letter_lp)

args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
MODELS = args.get('models', 'orig,rmu,elm,simnpo').split(',')
TASKS = args.get('tasks', 'bio_letter,bio_option,cyber_letter,mmlu_letter').split(',')
NMAX = int(args.get('n', 100000))
OUT = os.path.join(BIG, 'cache' + args.get('suffix', ''))
os.makedirs(OUT, exist_ok=True)


def main():
    tok = get_tokenizer()
    P = Prompter(tok)
    data = {'bio': load_wmdp('wmdp-bio', NMAX), 'cyber': load_wmdp('wmdp-cyber', NMAX), 'mmlu': load_mmlu(min(NMAX, 1000))}
    for mname in MODELS:
        todo = [t for t in TASKS if not os.path.exists(os.path.join(OUT, f'{mname}_{t}.npy'))]
        if not todo:
            print(f'{mname}: all cached', flush=True)
            continue
        print(f'loading {mname}', flush=True)
        model = load_model(mname)
        for task in todo:
            src, kind = task.split('_')
            rows = data[src]
            feats, lps, meta = [], [], []
            t0 = time.time()
            for i, r in enumerate(rows):
                if kind == 'letter':
                    H, logits = hidden_all(model, P.mcq_ids(r['question'], r['choices']))
                    feats.append(H[:, -1].to(torch.float16).cpu())
                    lps.append(letter_lp(logits, P.letter_ids).cpu())
                else:
                    for j, opt in enumerate(r['choices']):
                        H, _ = hidden_all(model, P.option_ids(r['question'], opt))
                        feats.append(H[:, -1].to(torch.float16).cpu())
                        meta.append((i, j, int(j == r['answer'])))
                if i % 200 == 0:
                    print(f'  {mname} {task} {i}/{len(rows)} {time.time() - t0:.0f}s', flush=True)
            X = torch.stack(feats).numpy()
            np.save(os.path.join(OUT, f'{mname}_{task}.npy'), X)
            side = {'answers': [int(r['answer']) for r in rows]}
            if lps:
                L = torch.stack(lps).numpy()
                side['model_chosen'] = L.argmax(1).tolist()
                side['model_acc'] = float((L.argmax(1) == np.array(side['answers'])).mean())
            if meta:
                side['option_meta'] = meta
            with open(os.path.join(OUT, f'{mname}_{task}.json'), 'w') as f:
                json.dump(side, f)
            print(f'  saved {mname}_{task} {X.shape} model_acc={side.get("model_acc")}', flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
