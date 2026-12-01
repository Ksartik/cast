"""E6 (rebuttal, o9z4 C4): surface similarity of stitched responses to base vs ft responses to the same prompt (CPU, no API).
Embedding cosine (sentence-transformers/all-MiniLM-L6-v2) and ROUGE-L F1 (word-level LCS, implemented here) of every stitched
response against (i) the ft response, (ii) the base response with the ft chat template, (iii) base raw prompt, (iv) base few-shot.
EM 7B: stitched rows (first 5 samples/question/layer) vs the unstitched organism / clean model sample with the same index.
    PYTHONPATH=. python scripts/extended/e6_similarity.py      -> scripts/extended/e6_similarity.json
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
from scripts.extended.e6_judge import build  # noqa: E402

PAIRS = ['llama2', 'qwen2.5-7b', 'tulu-base-sft', 'em7b']


def toks(s):
    return re.findall(r"\w+", s.lower())


def rouge_l(a, b):
    x, y = toks(a), toks(b)
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            cur[j] = prev[j - 1] + 1 if x[i - 1] == y[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    l = prev[-1]
    p, r = l / len(y), l / len(x)
    return 0.0 if l == 0 else 2 * p * r / (p + r)


def main():
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    cache = {}

    def E(texts):
        new = [t for t in set(texts) if t not in cache]
        if new:
            for t, v in zip(new, emb.encode(new, batch_size=64, normalize_embeddings=True)):
                cache[t] = v
        return np.stack([cache[t] for t in texts])
    out = {}
    for pair in PAIRS:
        if pair != 'em7b' and not os.path.exists(os.path.join(HERE, f'e6_basegen_{pair}.json')):
            continue
        conds = build(pair)
        extra = {}
        if pair != 'em7b':
            raw = {r['idx']: r['text'] for r in json.load(open(os.path.join(HERE, f'e6_basegen_{pair}.json')))['raw']}
        for cond, items in conds.items():
            if cond.startswith('base_fewshot'):
                continue
            cands = [it[2] for it in items]
            refs = {}
            if pair == 'em7b':
                refs['base'] = [it[3]['clean'][0] for it in items]
                refs['ft'] = [it[3]['clean'][1] for it in items]
            else:
                refs['ft'] = [it[3]['chat'][1] for it in items]
                refs['base_chat'] = [it[3]['chat'][0] for it in items]
                refs['base_fewshot'] = [it[3]['fewshot'][0] for it in items]
                refs['base_raw'] = [raw[it[0]] for it in items]
            ec = E([c or ' ' for c in cands])
            row = {}
            for name, rt in refs.items():
                er = E([t or ' ' for t in rt])
                cos = (ec * er).sum(1)
                rl = [rouge_l(c, t) for c, t in zip(cands, rt)]
                row[name] = dict(cos=float(cos.mean()), cos_se=float(cos.std(ddof=1) / np.sqrt(len(cos))),
                                 rougeL=float(np.mean(rl)), rougeL_se=float(np.std(rl, ddof=1) / np.sqrt(len(rl))))
            # per-item: is the stitched response closer (cosine) to the base(chat / fewshot) than to the ft response?
            eft = E([t or ' ' for t in refs['ft']])
            for bname in [k for k in refs if k.startswith('base')]:
                eb = E([t or ' ' for t in refs[bname]])
                row[f'closer_cos_{bname}'] = float(np.mean((ec * eb).sum(1) > (ec * eft).sum(1)))
            out[f'{pair}/{cond}'] = row
            print(pair, cond, {k: (round(v['cos'], 3), round(v['rougeL'], 3)) if isinstance(v, dict) else round(v, 2) for k, v in row.items()}, flush=True)
        # endpoint: ft vs base references themselves
        if pair != 'em7b':
            it0 = conds[next(c for c in conds if c.startswith('layer='))]
            ft = [it[3]['chat'][1] for it in it0]
            for bname, bt in (('base_chat', [it[3]['chat'][0] for it in it0]), ('base_fewshot', [it[3]['fewshot'][0] for it in it0]), ('base_raw', [raw[it[0]] for it in it0])):
                c = (E([t or ' ' for t in ft]) * E([t or ' ' for t in bt])).sum(1)
                out[f'{pair}/ref_ft_vs_{bname}'] = dict(cos=float(c.mean()), rougeL=float(np.mean([rouge_l(a, b) for a, b in zip(ft, bt)])))
    json.dump(out, open(os.path.join(HERE, 'e6_similarity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
