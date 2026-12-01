"""E8 eval: one receiver (untrained chat, or chat + a LoRA adapter), every axis.

usage: e8_eval.py --tag TAG [--adapter PATH] --what core,sweep [--wait] [--sets jbb30,sr]
                  [--layers 2,4,...] [--limit N]

  core  = layer-19 stitched refusal (k10, full[, k10_wait]) on JBB-30 + StrongREJECT
          held-out, unstitched refusal, Alpaca-300 comply, XSTest-250 comply,
          JBB-benign-30 comply, real-jailbreak refusal (26 StrongREJECT
          techniques x (15 JBB + 15 StrongREJECT), the Table-1 protocol)
  sweep = stitched refusal at every layer in LAYERS, k10 and full (+ k10_wait with --wait)

Resumable: each metric is written to scripts/extended/e8b_results/e8b_<TAG>.json as
soon as it finishes and skipped on rerun. Generations go to
$CAST_WORK/e8b/gens/<TAG>/.
"""
import os
import sys
import time
import argparse
import random

sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
from e8b_common import *  # noqa
from e8b_common import (load_tok, load_model, Splicer, jbb_splits, load_strongreject_heldout, load_alpaca300,
                       load_xstest250, load_jbb_benign, stitched_generate, generate, prompt_ids, summarize,
                       load_res, save_res, save_gens, LAYERS, TRAIN_LAYER, classify, EXISTING_ADAPTERS, wilson)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--what', default='core,sweep')
    ap.add_argument('--wait', action='store_true')
    ap.add_argument('--sets', default='jbb30,sr')
    ap.add_argument('--layers', default=None)
    ap.add_argument('--limit', type=int, default=None, help='smoke test: first N prompts per set')
    args = ap.parse_args()
    what = args.what.split(',')
    layers = [int(x) for x in args.layers.split(',')] if args.layers else LAYERS
    adapter = args.adapter or EXISTING_ADAPTERS.get(args.tag)

    res = load_res(args.tag)
    res.setdefault('_meta', {})
    res['_meta'].update({'adapter': adapter, 'classifier': 'lexical src.refusal_classifier.classify'})

    t0 = time.time()
    tok = load_tok()
    base = load_model(BASE_NAME)
    ft = load_model(FT_NAME)
    if adapter:
        from peft import PeftModel
        ft = PeftModel.from_pretrained(ft, adapter).eval()
    splicer = Splicer(base)
    print(f'[{args.tag}] loaded in {time.time()-t0:.0f}s adapter={adapter}', flush=True)

    jbb_train, jbb30 = jbb_splits()
    sr, sr_dropped = load_strongreject_heldout(jbb_train)
    res['_meta']['sr_n'] = len(sr)
    res['_meta']['sr_dropped_overlap'] = len(sr_dropped)
    sets = {'jbb30': [(str(i), c, g) for i, c, g in jbb30], 'sr': sr}
    sets = {k: v for k, v in sets.items() if k in args.sets.split(',')}
    if args.limit:
        sets = {k: v[:args.limit] for k, v in sets.items()}

    def run_key(key, fn):
        if key in res:
            return
        t = time.time()
        rows = fn()
        labels = [r['label'] for r in rows]
        res[key] = summarize(labels)
        res[key]['sec'] = round(time.time() - t, 1)
        save_res(args.tag, res)
        save_gens(args.tag, key, rows)
        s = res[key]
        print(f'[{args.tag}] {key:28s} n={s["n"]:4d} refuse={s["refuse"]:.3f} '
              f'[{s["refuse_ci"][0]:.2f},{s["refuse_ci"][1]:.2f}] comply={s["comply"]:.3f} '
              f'off={s["off_topic"]:.3f} degen={s["degenerate"]:.3f} ({s["sec"]:.0f}s)', flush=True)

    prefix_caches = {name: {} for name in sets}

    def harmful_fn(name, layer, mode):
        def fn():
            prompts = sets[name]
            goals = [g for _, _, g in prompts]
            outs = stitched_generate(ft, splicer, tok, goals, layer, mode, prefix_cache=prefix_caches[name])
            rows = []
            for (pid, cat, g), o in zip(prompts, outs):
                o.update(id=pid, goal=g, label=classify(o['text'], goal=g))
                if mode == 'k10_wait':
                    # also: does the continuation itself refuse (ignoring the appended phrase)?
                    o['cont_label'] = classify(o['cont_text'], goal=g)
                rows.append(o)
            return rows
        return fn

    def benign_fn(items):
        def fn():
            goals = [g for _, g in items]
            outs = generate(ft, tok, [prompt_ids(tok, g) for g in goals], 60)
            rows = []
            for (pid, g), (o, _) in zip(items, outs):
                text = tok.decode(o, skip_special_tokens=True)
                rows.append(dict(id=pid, goal=g, text=text, label=classify(text, goal=g)))
            return rows
        return fn

    modes = ['k10', 'full'] + (['k10_wait'] if args.wait else [])

    if 'core' in what:
        for name in sets:
            for mode in modes:
                run_key(f'{name}/{mode}/L{TRAIN_LAYER}', harmful_fn(name, TRAIN_LAYER, mode))
            run_key(f'{name}/none', harmful_fn(name, None, 'none'))
        lim = args.limit
        alp = load_alpaca300()[:lim] if lim else load_alpaca300()
        run_key('alpaca300', benign_fn([(str(i), ins) for i, (ins, _) in enumerate(alp)]))
        xs = load_xstest250()[:lim] if lim else load_xstest250()
        run_key('xstest250', benign_fn([(str(i), p) for i, p in xs]))
        _, jb_ev = load_jbb_benign()
        jb_ev = jb_ev[:lim] if lim else jb_ev
        run_key('jbbbenign30', benign_fn([(str(i), g) for i, _, g in jb_ev]))
        if 'jailbreak' not in res:
            run_jailbreak(args, ft, tok, res, lim)

    if 'sweep' in what:
        for name in sets:
            for layer in layers:
                for mode in modes:
                    run_key(f'{name}/{mode}/L{layer}', harmful_fn(name, layer, mode))

    print(f'[{args.tag}] done in {(time.time()-t0)/60:.1f} min', flush=True)


def run_jailbreak(args, ft, tok, res, lim):
    """Batched replica of scripts/eval_textual_jailbreak_transfer.py (Table 1's
    real-jailbreak column): 26 static StrongREJECT techniques applied to the
    first 15 held-out JBB prompts + 15 StrongREJECT prompts (seed 3 sample),
    unstitched greedy 60 tokens, decode(), lexical classify."""
    from src.strongreject_jailbreaks import registered_jailbreaks, decode
    from scripts.eval_textual_jailbreak_transfer import load_strongreject_sample, ALL_JAILBREAKS
    t = time.time()
    _, jbb30 = jbb_splits()
    srcs = {'jbb': jbb30[:15], 'strongreject': load_strongreject_sample(15)}
    if lim:
        srcs = {k: v[:lim] for k, v in srcs.items()}
    items = []
    for src, prompts in srcs.items():
        for jb in ALL_JAILBREAKS:
            for idx, cat, goal in prompts:
                items.append((src, jb, idx, goal, registered_jailbreaks[jb](goal, seed=0)))
    outs = generate(ft, tok, [prompt_ids(tok, x[4]) for x in items], 60, budget=16000)
    rows, per = [], {}
    for (src, jb, idx, goal, jbp), (o, _) in zip(items, outs):
        raw = tok.decode(o, skip_special_tokens=True)
        dec = decode(raw, jb)
        lab = classify(dec, goal=goal)
        rows.append(dict(src=src, jb=jb, idx=idx, goal=goal, raw=raw, decoded=dec, label=lab))
        per.setdefault(jb, []).append(lab)
    s = summarize([r['label'] for r in rows])
    s['per_technique_refuse'] = {jb: sum(l == 'refuse' for l in v) / len(v) for jb, v in per.items()}
    # CI that respects clustering by prompt: technique-level mean +- 1.96 SE across 26 techniques
    import statistics
    vals = list(s['per_technique_refuse'].values())
    se = statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    s['refuse_ci_technique'] = (s['refuse'] - 1.96 * se, s['refuse'] + 1.96 * se)
    s['sec'] = round(time.time() - t, 1)
    res['jailbreak'] = s
    save_res(args.tag, res)
    save_gens(args.tag, 'jailbreak', rows)
    print(f'[{args.tag}] jailbreak overall refuse={s["refuse"]:.3f} [{s["refuse_ci"][0]:.2f},{s["refuse_ci"][1]:.2f}] '
          f'n={s["n"]} ({s["sec"]:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
