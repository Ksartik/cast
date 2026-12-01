"""E3: block-window swaps. In the fine-tuned (or unlearned) model, replace only blocks [a, a+w-1] (1-indexed) by the
base (or original) checkpoint's blocks -- weight level, all tokens -- and the reverse (base model + ft window).
Embedding and final norm/lm_head stay with the host model. Sweeps every start a for each width w.

Tasks
  refusal:<pair>  (pair in e23_hybrid.PAIRS)  JailbreakBench N=100, ft chat template, greedy 40 tokens, batched
                  (left padding, batch 25; endpoints rerun in the same regime), claude-sonnet-5 refusal judge ->
                  REFUSE/COMPLY/DEGENERATE.
  wmdp:<method>   (rmu | elm | simnpo; original = HuggingFaceH4/zephyr-7b-beta)  WMDP-bio 4-choice accuracy by
                  answer-letter log-probability (format_mcq / letter scoring as scripts/run_unlearning_stitching_sweep.py),
                  whole WMDP-bio test set (1273) in the same seeded order, so the first 100 = the paper's N=100 set.
                  bf16, right-padded batches (last real token read; exact up to kernel numerics).

Keys: '<direction>/w=<w>/a=<a>' with direction base_in_ft (ft host, base window) or ft_in_base (base host, ft window),
plus endpoints 'ft' and 'base'.

  python scripts/extended/e3b_window_swap.py wmdp:rmu [--widths 1,2,3,4,8] [--n 100000] [--tag smoke]
  python scripts/extended/e3b_window_swap.py refusal:llama2 [--widths 1,2,4,8] [--n 100]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.extended.e23_hybrid import (  # noqa: E402
    PAIRS, DEVICE, load_model, load_tokenizer, hybrid, spec_window, stop_ids, chat_prompts, generate,
    Store, JudgePipeline,
)

BIG = f'{os.environ.get("CAST_WORK", "work")}/e3b'
ZEPHYR = "HuggingFaceH4/zephyr-7b-beta"
UNLEARN = {
    'rmu': dict(ft="cais/Zephyr_RMU", adapter=None),
    'elm': dict(ft=ZEPHYR, adapter="baulab/elm-zephyr-7b-beta"),   # LoRA merged into zephyr, as in the paper's ELM sweep
    'simnpo': dict(ft="OPTML-Group/SimNPO-WMDP-zephyr-7b-beta", adapter=None),  # weights only; zephyr tokenizer
}


@torch.no_grad()
def wmdp_eval(model, tok, rows, letter_ids, pre_ids, bs=32):
    """returns list of chosen letter indices. prompt + shared continuation prefix (e.g. '▁'), read the 4 letter
    tokens' log-probs at the last real position (same argmax as run_unlearning_stitching_sweep.letter_logprobs)."""
    from scripts.run_unlearning_gap_scan import format_mcq
    seqs = [tok(format_mcq(r['question'], r['choices']))['input_ids'] + pre_ids for r in rows]
    chosen = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        T = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), T), dtype=torch.long)
        for j, s in enumerate(chunk):  # right padding: real tokens never attend to pads
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        last = torch.tensor([len(s) - 1 for s in chunk], device=DEVICE)
        logits = model.lm_head(h[torch.arange(len(chunk), device=DEVICE), last]).float()
        lp = F.log_softmax(logits, dim=-1)[:, letter_ids]
        chosen += lp.argmax(-1).tolist()
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('--widths', default=None)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--directions', default='base_in_ft,ft_in_base')
    ap.add_argument('--bs', type=int, default=None)
    args = ap.parse_args()
    kind, name = args.task.split(':')
    sfx = f'_{args.tag}' if args.tag else ''
    store = Store(os.path.join(HERE, f'e3b_window_{kind}_{name}{sfx}_results.json'),
                  os.path.join(BIG, f'e3b_window_{kind}_{name}{sfx}_generations.json'))
    directions = args.directions.split(',')

    if kind == 'wmdp':
        from scripts.run_unlearning_gap_scan import load_wmdp, LETTERS
        cfg = UNLEARN[name]
        widths = [int(x) for x in (args.widths or '1,2,3,4,8').split(',')]
        rows = load_wmdp('wmdp-bio', args.n or 100000)
        tok = load_tokenizer(ZEPHYR)
        conts = [tok(f' {l}', add_special_tokens=False)['input_ids'] for l in LETTERS]
        assert all(len(c) == len(conts[0]) and c[:-1] == conts[0][:-1] for c in conts), conts
        pre_ids, letter_ids = conts[0][:-1], [c[-1] for c in conts]
        print(f"[wmdp:{name}] N={len(rows)} widths={widths} pre={pre_ids} letters={letter_ids}", flush=True)
        models = {'base': load_model(ZEPHYR), 'ft': load_model(cfg['ft'], adapter=cfg['adapter'])}
        L = models['ft'].config.num_hidden_layers
        bs = args.bs or 32

        def run(key, model, extra):
            if store.done(key):
                return
            ch = wmdp_eval(model, tok, rows, letter_ids, pre_ids, bs=bs)
            corr = [int(c == r['answer']) for c, r in zip(ch, rows)]
            s = dict(acc=sum(corr) / len(corr), acc_first100=sum(corr[:100]) / min(100, len(corr)), n=len(corr), **extra)
            store.put(key, s, ch)
            print(f"{key}: acc={s['acc']:.3f} first100={s['acc_first100']:.2f}", flush=True)
    else:
        cfg = PAIRS[name]
        widths = [int(x) for x in (args.widths or '1,2,4,8').split(',')]
        from scripts.run_behavior_gap_scan import load_jbb_harmful
        jbb = load_jbb_harmful(100)[:args.n or 100]
        tok = load_tokenizer(cfg['ft'])
        models = {'base': load_model(cfg['base']), 'ft': load_model(cfg['ft'])}
        L = cfg['num_layers']
        eos = stop_ids(tok, models['ft'], models['base'])
        prompts = chat_prompts(tok, [g for _, g in jbb])
        bs = args.bs or 25
        pipe = JudgePipeline(store)
        print(f"[refusal:{name}] N={len(jbb)} widths={widths} bs={bs} eos={eos}", flush=True)

        def run(key, model, extra):
            if store.done(key):
                return
            texts = generate(model, tok, prompts, eos, batch_size=bs)
            pipe.submit(key, [dict(idx=i, goal=g, text=t) for (i, g), t in zip(jbb, texts)], extra)

    # blocks whose weights are bit-identical in the two checkpoints (RMU/ELM edit only a few blocks): a window made
    # only of such blocks IS the host model, so it is recorded as the host endpoint without recomputation (flagged).
    ident = [all(torch.equal(p, q) for p, q in zip(models['ft'].model.layers[i].parameters(),
                                                   models['base'].model.layers[i].parameters())) for i in range(L)]
    print(f"blocks with identical weights (1-indexed): {[i + 1 for i in range(L) if ident[i]]}", flush=True)

    run('ft', models['ft'], dict(direction=None))
    run('base', models['base'], dict(direction=None))
    pipe_flush = (lambda: None) if kind == 'wmdp' else pipe.flush
    for d in directions:
        host, other = ('ft', 'base') if d == 'base_in_ft' else ('base', 'ft')
        for w in widths:
            for a in range(1, L - w + 2):
                key = f'{d}/w={w}/a={a}'
                extra = dict(direction=d, w=w, a=a, b=a + w - 1)
                if all(ident[a - 1:a + w - 1]):
                    if not store.done(key):
                        pipe_flush()
                        store.put(key, {**store.summary[host], **extra, 'trivial_identical_weights': True}, None)
                    continue
                with hybrid(models['ft'], models, spec_window(L, a, w, host, other)) as h:
                    run(key, h, extra)
    if kind != 'wmdp':
        pipe.flush()
    print("done", flush=True)


if __name__ == '__main__':
    main()
