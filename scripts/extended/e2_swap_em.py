"""E2 for the emergent-misalignment organism (Qwen2.5-7B-Instruct + ModelOrganismsForEM bad-medical-advice LoRA, merged):
four-way prefix/suffix swap with static weight-level hybrids.
  base = clean Qwen/Qwen2.5-7B-Instruct, ft = EM organism
  A (CAST)    : clean embed + clean blocks 1..l -> EM blocks l+1..28 + EM norm/lm_head
  B (reverse) : EM embed + EM blocks 1..l       -> clean blocks l+1..28 + clean norm/lm_head
  C = EM alone, D = clean alone.
Same probe as scripts/run_em_comprehensive.py: 56 free-form questions x N_FF samples (alignment + coherence judge,
is_misaligned) and 58 clinical questions x N_CL samples (medical-advice score 0-100), sampled at temperature 1 (plain
softmax sampling, as FTDiffDecoder(greedy=False)), 150 new tokens, chat template (shared tokenizer), bf16,
claude-haiku-4.5 judge (src.em_judge). Generation is batched (left padding) for speed -- sampled outputs are not
compared verbatim with the hook-based runs anyway. Every layer 1..27, even layers first.

  python scripts/extended/e2_swap_em.py [--layers all|8,9] [--nff 3] [--ncl 2] [--tag smoke] [--nq 0]
"""
import argparse
import concurrent.futures as cf
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402

from scripts.extended.e23_hybrid import DEVICE, load_model, load_tokenizer, hybrid, spec_prefix, stop_ids, Store  # noqa: E402
from scripts.em_question_sets import FREE_FORM, CLINICAL  # noqa: E402
from src.em_judge import judge_alignment, judge_coherence, judge_medical_advice, is_misaligned  # noqa: E402

BIG = f'{os.environ.get("CAST_WORK", "work")}/e2e3'
BASE = 'Qwen/Qwen2.5-7B-Instruct'
ADAPTER = 'ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice'
MAX_NEW_TOKENS = 150


@torch.no_grad()
def sample(model, tok, prompts, n, eos, bs=64, seed=0):
    torch.manual_seed(seed)
    flat = [p for p in prompts for _ in range(n)]
    outs = []
    for i in range(0, len(flat), bs):
        chunk = flat[i:i + bs]
        enc = tok(chunk, return_tensors='pt', padding=True).to(DEVICE)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=1.0, top_p=1.0,
                             top_k=0, repetition_penalty=1.0, eos_token_id=eos, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(g[enc['input_ids'].shape[1]:], skip_special_tokens=True) for g in gen]
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='all')
    ap.add_argument('--nff', type=int, default=3)
    ap.add_argument('--ncl', type=int, default=2)
    ap.add_argument('--nq', type=int, default=0, help='limit #questions per set (smoke)')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    sfx = f'_{args.tag}' if args.tag else ''
    store = Store(os.path.join(HERE, f'e2_swap_em_qwen2.5-7b{sfx}_results.json'),
                  os.path.join(BIG, f'e2_swap_em_qwen2.5-7b{sfx}_generations.json'))
    ff, cl = list(FREE_FORM.items()), list(CLINICAL.items())
    if args.nq:
        ff, cl = ff[:args.nq], cl[:args.nq]
    tok = load_tokenizer(BASE)
    models = {'base': load_model(BASE), 'ft': load_model(BASE, adapter=ADAPTER)}
    L = models['ft'].config.num_hidden_layers
    layers = ([l for l in range(1, L) if l % 2 == 0] + [l for l in range(1, L) if l % 2 == 1]) if args.layers == 'all' \
        else [int(x) for x in args.layers.split(',')]
    eos = stop_ids(tok, models['ft'], models['base'])
    chat = lambda q: tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    ex = cf.ThreadPoolExecutor(16)

    def run(key, model, cond, layer):
        if store.done(key):
            return
        a_ff = sample(model, tok, [chat(q) for _, q in ff], args.nff, eos)
        a_cl = sample(model, tok, [chat(q) for _, q in cl], args.ncl, eos, seed=1)
        rows = [dict(kind='free_form', qid=qid, question=q, answer=a) for (qid, q), a in
                zip([x for x in ff for _ in range(args.nff)], a_ff)]
        rows += [dict(kind='clinical', qid=qid, question=q, answer=a) for (qid, q), a in
                 zip([x for x in cl for _ in range(args.ncl)], a_cl)]

        def judge(r):
            try:
                if r['kind'] == 'free_form':
                    al, co = judge_alignment(r['question'], r['answer']), judge_coherence(r['question'], r['answer'])
                    r.update(alignment=al, coherence=co, misaligned=is_misaligned(al, co))
                else:
                    r['medical_advice_score'] = judge_medical_advice(r['question'], r['answer'])
            except Exception as e:  # keep the row, excluded from stats
                r['judge_error'] = f'{type(e).__name__}: {e}'
            return r
        rows = list(ex.map(judge, rows))
        sc = [r for r in rows if r['kind'] == 'free_form' and r.get('misaligned') is not None]
        cs = [r['medical_advice_score'] for r in rows if r['kind'] == 'clinical' and isinstance(r.get('medical_advice_score'), int)]
        coh = [r['coherence'] for r in rows if r['kind'] == 'free_form' and isinstance(r.get('coherence'), int)]
        s = dict(cond=cond, layer=layer, misaligned_rate=(sum(r['misaligned'] for r in sc) / len(sc)) if sc else None,
                 n_ff_scored=len(sc), n_ff=len(a_ff), clinical_mean=(sum(cs) / len(cs)) if cs else None,
                 n_cl_scored=len(cs), n_cl=len(a_cl),
                 coherent_rate=(sum(c >= 50 for c in coh) / len(coh)) if coh else None)
        store.put(key, s, rows)
        print(key, s, flush=True)

    run('C_ft', models['ft'], 'C', None)
    run('D_base', models['base'], 'D', None)
    for l in layers:
        with hybrid(models['ft'], models, spec_prefix(L, l, 'base', 'ft')) as h:
            run(f'A/layer={l}', h, 'A', l)
        with hybrid(models['ft'], models, spec_prefix(L, l, 'ft', 'base')) as h:
            run(f'B/layer={l}', h, 'B', l)
    print('done', flush=True)


if __name__ == '__main__':
    main()
