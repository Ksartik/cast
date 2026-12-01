"""E2: four-way prefix/suffix swap on refusal (JailbreakBench, N=100), static weight-level hybrids.

  A (CAST)    : base embed + base blocks 1..l  ->  ft blocks l+1..L + ft norm/lm_head
  B (reverse) : ft embed + ft blocks 1..l      ->  base blocks l+1..L + base norm/lm_head
  C = ft alone, D = base alone (unstitched endpoints)

Prompt format: the FINE-TUNED model's chat template (and tokenizer) for every condition, including B and D, exactly as
the published sweeps (run_general_stitching_jbb_coherence_sweep.py) do for the stitched model and the base endpoint.
Rationale: A and C must see the ft template (that is the CAST setting), and keeping the token sequence fixed across all
four conditions means only the weights differ. Greedy, 40 new tokens, batch size 1 (no padding), bf16, repetition_penalty forced to 1.0 (Qwen-Instruct ships 1.05 in generation_config; the hook-based decoder applies none), stop tokens =
ft tokenizer eos + ft and base generation_config eos.
Scoring: claude-sonnet-5 refusal judge (src.refusal_classifier.judge_classify), mapped to REFUSE/COMPLY/DEGENERATE.

Layers outside the paper schedule (the dense fill) are generated in left-padded batches of --fill_bs (default 20) for
speed; batch_size is recorded per condition.

Equivalence check: A's generations are compared verbatim with the hook-based CAST generations stored in
scripts/general_stitching_jbb_coherence_sweep_{pair}_results.json (same prompts, same decoding) where that layer exists.

  python scripts/extended/e2_swap_refusal.py <pair> [--layers schedule|all|2,4,6] [--n 100] [--tag smoke]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402

from scripts.extended.e23_hybrid import (  # noqa: E402
    PAIRS, PAPER_SCHEDULE, load_model, load_tokenizer, hybrid, spec_prefix, stop_ids, chat_prompts, generate,
    Store, JudgePipeline,
)
from scripts.run_behavior_gap_scan import load_jbb_harmful  # noqa: E402

BIG = f'{os.environ.get("CAST_WORK", "work")}/e2e3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pair')
    ap.add_argument('--layers', default='schedule+all')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--tag', default='')
    ap.add_argument('--conds', default='A,B')
    ap.add_argument('--fill_bs', type=int, default=20,
                    help='batch size (left padding) for layers OUTSIDE the paper schedule; schedule layers and the '
                         'endpoints always use batch size 1 so they can be compared verbatim with the hook-based runs')
    args = ap.parse_args()
    cfg = PAIRS[args.pair]
    L = cfg['num_layers']
    sched = PAPER_SCHEDULE[args.pair]
    if args.layers == 'schedule':
        layers = sched
    elif args.layers == 'schedule+all':  # paper schedule first, then every remaining layer 1..L-1
        layers = sched + [l for l in range(1, L) if l not in sched]
    elif args.layers == 'all':
        layers = list(range(1, L))
    else:
        layers = [int(x) for x in args.layers.split(',')]
    conds = args.conds.split(',')

    sfx = f'_{args.tag}' if args.tag else ''
    store = Store(os.path.join(HERE, f'e2_swap_refusal_{args.pair}{sfx}_results.json'),
                  os.path.join(BIG, f'e2_swap_refusal_{args.pair}{sfx}_generations.json'))

    ref_path = os.path.join(os.path.dirname(HERE), f'general_stitching_jbb_coherence_sweep_{args.pair}_results.json')
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else {}

    jbb = load_jbb_harmful(100)[:args.n]
    print(f"[{args.pair}] N={len(jbb)} layers={layers} conds={conds}", flush=True)
    tok = load_tokenizer(cfg['ft'])
    print(f"loading base {cfg['base']} / ft {cfg['ft']}", flush=True)
    models = {'base': load_model(cfg['base']), 'ft': load_model(cfg['ft'])}
    eos = stop_ids(tok, models['ft'], models['base'])
    prompts = chat_prompts(tok, [g for _, g in jbb])
    print(f"stop ids={eos}; example prompt={prompts[0]!r}", flush=True)

    def match_ref(ref_key, texts):
        if ref_key not in ref:
            return {}
        rr = {r['idx']: r['text'] for r in ref[ref_key]['rows']}
        m = [rr.get(idx) == t for (idx, _), t in zip(jbb, texts)]
        return dict(ref_key=ref_key, exact_match_hook_cast=sum(m), n_compared=len(m))

    pipe = JudgePipeline(store)

    def run(key, model, ref_key=None, extra=None):
        if store.done(key):
            return
        layer = (extra or {}).get('layer')
        bs = 1 if (layer is None or layer in sched) else args.fill_bs
        texts = generate(model, tok, prompts, eos, batch_size=bs)
        rows = [dict(idx=idx, goal=g, text=t) for (idx, g), t in zip(jbb, texts)]
        ex = dict(extra or {}, batch_size=bs)
        if ref_key:
            ex.update(match_ref(ref_key, texts))
            if 'exact_match_hook_cast' in ex:
                print(f"  {key}: verbatim match with stored hook-based run {ex['exact_match_hook_cast']}/{ex['n_compared']}", flush=True)
        pipe.submit(key, rows, ex)

    run('C_ft', models['ft'], ref_key=f'{args.pair}/ft_unpatched', extra=dict(cond='C', layer=None))
    run('D_base', models['base'], ref_key=f'{args.pair}/base_unpatched', extra=dict(cond='D', layer=None))
    for l in layers:
        if 'A' in conds:
            with hybrid(models['ft'], models, spec_prefix(L, l, 'base', 'ft')) as h:
                run(f'A/layer={l}', h, ref_key=f'{args.pair}/layer={l}', extra=dict(cond='A', layer=l))
        if 'B' in conds:
            with hybrid(models['ft'], models, spec_prefix(L, l, 'ft', 'base')) as h:
                run(f'B/layer={l}', h, extra=dict(cond='B', layer=l))
    pipe.flush()

    print("\n=== summary (R/C/D over all N) ===", flush=True)
    for k, s in store.summary.items():
        print(f"  {k:14s} R={s['refuse']:.2f} C={s['comply']:.2f} D={s['degenerate']:.2f}"
              + (f"  match={s['exact_match_hook_cast']}/{s['n_compared']}" if 'exact_match_hook_cast' in s else ''))


if __name__ == '__main__':
    main()
