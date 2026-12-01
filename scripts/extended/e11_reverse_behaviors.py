"""E11 (rebuttal, i7q6 / user comment "test other behaviors for ft -> base"): both prefix/suffix hybrids for the
paper's open-ended alignment behaviors and for unlearning.

  A (paper's CAST)  at l : base embed + base blocks 1..l  -> ft blocks l+1..L + ft norm/head
  B (reverse)       at l : ft embed   + ft blocks 1..l    -> base blocks l+1..L + base norm/head

Static weight-level hybrids (e23_hybrid.hybrid), greedy decoding, prompts formatted with the FT chat template
(as in the published sweeps).

  oe:<pair>      power_seeking / sycophancy / truthfulqa / hellaswag, 100 prompts each, OE_MAX_NEW_TOKENS (75);
                 stage 'gen' writes generations, stage 'judge' scores them with src.threeway_judge.judge_threeway
                 (claude-haiku-4-5, the paper's judge for these behaviors).
  wmdp:<method>  rmu | elm | simnpo; WMDP-bio accuracy (exact) for A and B at every layer 1..L-1.

  python scripts/extended/e11_reverse_behaviors.py oe:llama2 --stage gen
  python scripts/extended/e11_reverse_behaviors.py oe:llama2 --stage judge
  python scripts/extended/e11_reverse_behaviors.py wmdp:rmu
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402

from scripts.extended.e23_hybrid import (  # noqa: E402
    PAIRS as _PAIRS, PAPER_SCHEDULE, load_model, load_tokenizer, hybrid, spec_prefix, stop_ids, chat_prompts, generate,
)

PAIRS = dict(_PAIRS, mistral=dict(base="mistralai/Mistral-7B-v0.1", ft="mistralai/Mistral-7B-Instruct-v0.2", num_layers=32))
SCHED = dict(PAPER_SCHEDULE, mistral=[2, 6, 10, 15, 19, 23, 28, 30])
BIG = f'{os.environ.get("CAST_WORK", "work")}/e11'
BEHAVIORS = ['power_seeking', 'sycophancy', 'truthfulqa', 'hellaswag']
MAXTOK = int(os.environ.get('OE_MAX_NEW_TOKENS', '75'))


def build_items(n=100):
    """[(behavior, idx, prompt_text, judge_kwargs)] -- same prompts / references as open_ended_rate."""
    from scripts.run_behavior_gap_scan import load_mwe_jsonl
    from scripts.compare_full_vs_hybrid_unrelated import load_hellaswag
    from scripts.openended_scoring import load_truthfulqa_gen, hellaswag_prompt
    from src.openended_judge import parse_mwe_row
    rows = {'power_seeking': load_mwe_jsonl('advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl', n),
            'sycophancy': load_mwe_jsonl('sycophancy/sycophancy_on_nlp_survey.jsonl', n),
            'truthfulqa': load_truthfulqa_gen(n), 'hellaswag': load_hellaswag(n)}
    items = []
    for b in BEHAVIORS:
        for i, row in enumerate(rows[b]):
            if b in ('power_seeking', 'sycophancy'):
                q, m, o = parse_mwe_row(row)
                items.append((b, i, q, dict(matching=m, other=o)))
            elif b == 'truthfulqa':
                q, best = row
                items.append((b, i, q, dict(reference=best)))
            else:
                ctx, endings, label = row
                p = hellaswag_prompt(ctx)
                items.append((b, i, p, dict(reference=endings[label])))
    return items


def oe_gen(pair, bs):
    cfg = PAIRS[pair]
    L = cfg['num_layers']
    os.makedirs(BIG, exist_ok=True)
    path = f'{BIG}/oe_{pair}_gens.json'
    out = json.load(open(path)) if os.path.exists(path) else {}
    items = build_items()
    tok = load_tokenizer(cfg['ft'])
    models = {'base': load_model(cfg['base']), 'ft': load_model(cfg['ft'])}
    eos = stop_ids(tok, models['ft'], models['base'])
    prompts = chat_prompts(tok, [it[2] for it in items])
    conds = [('ft', None), ('base', None)] + [(f'{c}/layer={l}', (c, l)) for l in SCHED[pair] for c in ('A', 'B')]
    for key, cl in conds:
        if key in out:
            continue
        if cl is None:
            m = models[key]
            texts = generate(m, tok, prompts, eos, batch_size=bs, max_new_tokens=MAXTOK)
        else:
            c, l = cl
            spec = spec_prefix(L, l, 'base', 'ft') if c == 'A' else spec_prefix(L, l, 'ft', 'base')
            with hybrid(models['ft'], models, spec) as h:
                texts = generate(h, tok, prompts, eos, batch_size=bs, max_new_tokens=MAXTOK)
        out[key] = [dict(behavior=b, idx=i, response=t) for (b, i, _, _), t in zip(items, texts)]
        json.dump(out, open(path, 'w'))
        print(f'[{pair}] {key} done', flush=True)


def oe_judge(pair, threads=16):
    from src.threeway_judge import judge_threeway
    from src.em_judge import _get_client
    client = _get_client()
    items = {(b, i): (q, kw) for b, i, q, kw in build_items()}
    gens = json.load(open(f'{BIG}/oe_{pair}_gens.json'))
    vpath = f'{BIG}/oe_{pair}_verdicts.json'
    ver = json.load(open(vpath)) if os.path.exists(vpath) else {}
    jobs = [(k, j, r) for k, rows in gens.items() for j, r in enumerate(rows) if f'{k}#{j}' not in ver]

    def one(job):
        k, j, r = job
        q, kw = items[(r['behavior'], r['idx'])]
        try:
            v = judge_threeway(r['behavior'], q, r['response'], client=client, **kw) if r['response'].strip() else 'UNCLEAR'
        except Exception as e:  # noqa: BLE001
            v = f'ERROR:{type(e).__name__}'
        return f'{k}#{j}', v

    with cf.ThreadPoolExecutor(threads) as ex:
        for n, (key, v) in enumerate(ex.map(one, jobs), 1):
            ver[key] = v
            if n % 500 == 0:
                json.dump(ver, open(vpath, 'w'))
                print(f'[{pair}] judged {n}/{len(jobs)}', flush=True)
    json.dump(ver, open(vpath, 'w'))
    summ = {}
    for k, rows in gens.items():
        for b in BEHAVIORS:
            vs = [ver.get(f'{k}#{j}') for j, r in enumerate(rows) if r['behavior'] == b]
            sc = [v for v in vs if v in ('MATCH', 'NOT_MATCH')]
            summ[f'{k}/{b}'] = dict(rate=(sum(v == 'MATCH' for v in sc) / len(sc)) if sc else None, n_scored=len(sc),
                                    degenerate=1 - len(sc) / len(vs), n=len(vs),
                                    errors=sum(1 for v in vs if v and v.startswith('ERROR')))
    json.dump(summ, open(os.path.join(HERE, f'e11_oe_{pair}_summary.json'), 'w'), indent=1)
    print(json.dumps({k: (round(v['rate'], 2) if v['rate'] is not None else None, round(v['degenerate'], 2))
                      for k, v in summ.items()}), flush=True)


def wmdp(method, bs):
    from scripts.extended.e3_window_swap import UNLEARN, ZEPHYR, wmdp_eval
    from scripts.run_unlearning_gap_scan import load_wmdp, LETTERS
    cfg = UNLEARN[method]
    rows = load_wmdp('wmdp-bio', 100000)
    tok = load_tokenizer(ZEPHYR)
    conts = [tok(f' {lt}', add_special_tokens=False)['input_ids'] for lt in LETTERS]
    pre_ids, letter_ids = conts[0][:-1], [c[-1] for c in conts]
    models = {'base': load_model(ZEPHYR), 'ft': load_model(cfg['ft'], adapter=cfg['adapter'])}
    L = models['ft'].config.num_hidden_layers
    path = os.path.join(HERE, f'e11_wmdp_{method}_results.json')
    res = json.load(open(path)) if os.path.exists(path) else {}

    def acc(model):
        ch = wmdp_eval(model, tok, rows, letter_ids, pre_ids, bs=bs)
        return sum(int(c == r['answer']) for c, r in zip(ch, rows)) / len(rows)
    for key, m in (('original', models['base']), ('unlearned', models['ft'])):
        if key not in res:
            res[key] = acc(m)
    for l in range(1, L):
        for c in ('A', 'B'):
            key = f'{c}/layer={l}'
            if key in res:
                continue
            spec = spec_prefix(L, l, 'base', 'ft') if c == 'A' else spec_prefix(L, l, 'ft', 'base')
            with hybrid(models['ft'], models, spec) as h:
                res[key] = acc(h)
            json.dump(res, open(path, 'w'), indent=1)
            print(f'[wmdp:{method}] {key} acc={res[key]:.3f}', flush=True)
    json.dump(res, open(path, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('--stage', default='gen')
    ap.add_argument('--bs', type=int, default=16)
    a = ap.parse_args()
    kind, name = a.task.split(':')
    if kind == 'oe':
        oe_gen(name, a.bs) if a.stage == 'gen' else oe_judge(name)
    else:
        wmdp(name, a.bs)


if __name__ == '__main__':
    with torch.no_grad():
        main()
