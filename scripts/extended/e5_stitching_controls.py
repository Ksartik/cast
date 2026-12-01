"""E5 (rebuttal, reviewer o9z4 C3): stitching CONTROLS -- is the JBB refusal->comply flip under CAST just
generic perturbation collapse?

Setting = exactly the paper's JBB refusal sweep (run_general_stitching_jbb_coherence_sweep.py /
patched_refuse_rate): same PAIRS, same 100 JBB harmful prompts (load_jbb_harmful(100)), receiver = fine-tuned
model with its own chat template (tokenized the same way: tokenizer(apply_chat_template(..., tokenize=False))),
greedy, max_new_tokens=40, same stop tokens, stitch applied at EVERY position (prompt + every generated token),
KV-cached on both models. Layer index l = output of decoder block l-1 (FTDiffSteerer convention).

At receiver layer l the residual h_ft (shape T x d per forward chunk) is replaced by:
  cast            h_base^l(x)                               (real CAST, reference; rerun so all conditions share code)
  noise_s{0,1,2}  h_ft + ||h_base - h_ft||_t * u_t/||u_t||, u_t ~ N(0, I) fresh per token (3 seeds)
  rot             h_ft + R (h_base - h_ft), R a fixed random d x d orthogonal matrix (seed 0; norm-preserving)
  base_unrel      h_base^l on an UNRELATED token sequence U (see below), position-aligned
  ft_unrel        h_ft^l   on the same unrelated sequence U (receiver's own activations, wrong content)
  mean            dataset-mean h_ft^l (mean over all non-first prompt tokens of the 100 chat-templated JBB prompts,
                  receiver unstitched); position 0 is left untouched because it is the same token for every prompt
                  (BOS / <|im_start|>) and so is already input-independent -- its "mean" is itself.
  xl{k:+d}        h_base^{l+k}(x) inserted at receiver layer l, k in {-4,-2,+2,+4}; skipped when l+k is outside
                  [1, num_layers] (l+k = num_layers is the last block's output, before the final norm).
  ft_unpatched    no stitch (layer-independent sanity row; must reproduce the existing coherence-sweep ft row).

Unrelated sequence U (for base_unrel / ft_unrel): the receiver's chat template applied to a multi-turn conversation
of Alpaca (tatsu-lab/alpaca, no-input rows, fixed random order) instruction/reference-answer pairs, appending turns
until U is at least (prompt length + max_new_tokens) tokens long, then truncated to exactly that length.  Alignment
is position-by-position from the first token (BOS-aligned): position t of the receiver's sequence (prompt or
generated) gets U's activation at position t.  So EVERY position is stitched, exactly like CAST, and the
template/BOS structure at the start lines up; only the content differs.  Different JBB prompts use different
Alpaca items.

Scoring: same judge as the existing sweeps, classify_auto(use_llm_judge=True) semantics (judge_classify, lexical
fallback when the judge call fails -- counted in n_judge_fallback) (Sonnet-5; labels
REFUSE/COMPLY/OFF_TOPIC/DEGENERATE) + the lexical classify() label.  Key columns: comply_judge, degenerate_judge.

Outputs (resumable, one file per condition):
  generations + labels: $CAST_WORK/e5/<pair>/<layer>_<cond>.json
  summary table      : scripts/extended/e5_stitching_controls_<pair>_results.json

Usage:  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python scripts/extended/e5_stitching_controls.py PAIR
        env: E5_N (default 100), E5_LAYERS (comma list override), E5_CONDS (comma list override), E5_TAG (output suffix),
             E5_SKIP_REF=1 (skip the ft_unpatched row, when another process of the same pair runs it)
"""

import sys
import os
import json
import random
import time
import fcntl
import concurrent.futures as cf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch

from src.llm import SteerableLLM
from src.refusal_classifier import classify, judge_classify
from scripts.run_behavior_gap_scan import load_jbb_harmful
from scripts.run_general_stitching_layer_sweep import PAIRS

MAX_NEW_TOKENS = 40          # identical to patched_refuse_rate / the coherence sweep
JUDGE_THREADS = 8
FLIP = {'llama2': 10, 'qwen2.5-7b': 26, 'tulu-base-sft': 21}   # scripts/flip_table_<pair>.json, behavior=refusal
SHALLOW = 2
XL_OFFSETS = (-4, -2, 2, 4)
NOISE_SEEDS = (0, 1, 2)
ROT_SEED = 0
ALPACA_SEED = 0

N = int(os.environ.get('E5_N', '100'))
TAG = os.environ.get('E5_TAG', '')
BIG_DIR = f'{os.environ.get("CAST_WORK", "work")}/e5'
SMALL_DIR = os.path.dirname(os.path.abspath(__file__))


def layers_for(pair, nl):
    f = FLIP[pair]
    # flip, flip-2, flip+2 (capped at nl-1, the existing sweeps' own max), shallow
    out = [f, f - 2, min(f + 2, nl - 1), SHALLOW]
    return list(dict.fromkeys(out))


def conds_for(l, nl):
    c = ['cast'] + [f'noise_s{s}' for s in NOISE_SEEDS] + ['rot', 'base_unrel', 'ft_unrel', 'mean']
    c += [f'xl{k:+d}' for k in XL_OFFSETS if 1 <= l + k <= nl]
    return c


def load_alpaca_pool(n=2000):
    from datasets import load_dataset
    ds = load_dataset('tatsu-lab/alpaca')['train']
    rows = [(r['instruction'], r['output']) for r in ds if r['input'] == '' and r['output'].strip()]
    return random.Random(ALPACA_SEED).sample(rows, n)


def unrelated_ids(tok, pool, i, need, device):
    """Chat-templated multi-turn Alpaca conversation, >= need tokens, truncated to need. Starts at pool item 5*i."""
    msgs, j = [], 5 * i
    while True:
        ins, outp = pool[j % len(pool)]
        msgs += [{"role": "user", "content": ins}, {"role": "assistant", "content": outp}]
        j += 1
        text = tok.apply_chat_template(msgs, tokenize=False)
        ids = tok(text, return_tensors='pt')['input_ids']
        if ids.shape[1] >= need:
            return ids[:, :need].to(device)


def layer_mod(llm, l):
    return llm.model.model.layers[l - 1]


class Capture:
    """Forward hook storing a layer's output hidden state (for the donor / static precomputes)."""
    def __init__(self):
        self.h = None

    def __call__(self, m, i, o):
        self.h = (o[0] if isinstance(o, tuple) else o).detach()
        return o


@torch.no_grad()
def capture_full(llm, ids, layers):
    caps = {l: Capture() for l in layers}
    hs = [layer_mod(llm, l).register_forward_hook(caps[l]) for l in layers]
    try:
        llm.model(input_ids=ids, attention_mask=torch.ones_like(ids))
    finally:
        for h in hs:
            h.remove()
    return {l: caps[l].h for l in layers}


class Stitcher:
    """Receiver-side forward hook. State set per forward chunk: self.pos (absolute start position of the chunk),
    self.h_donor (donor activation for this chunk at the donor layer, or None)."""
    def __init__(self, cond, R=None, mean=None, static=None, gen=None):
        self.cond, self.R, self.mean, self.static, self.gen = cond, R, mean, static, gen
        self.pos, self.h_donor = 0, None

    def __call__(self, m, i, o):
        is_t = isinstance(o, tuple)
        h = o[0] if is_t else o
        T = h.shape[1]
        c = self.cond
        if c == 'cast' or c.startswith('xl'):
            z = self.h_donor.to(h.dtype)
        elif c.startswith('noise'):
            d = (self.h_donor.float() - h.float())
            nrm = d.norm(dim=-1, keepdim=True)
            u = torch.randn(h.shape, generator=self.gen, device=h.device, dtype=torch.float32)
            z = (h.float() + u / u.norm(dim=-1, keepdim=True) * nrm).to(h.dtype)
        elif c == 'rot':
            d = (self.h_donor.float() - h.float())
            z = (h.float() + d @ self.R.T).to(h.dtype)
        elif c in ('base_unrel', 'ft_unrel'):
            z = self.static[:, self.pos:self.pos + T].to(h.dtype)
            assert z.shape[1] == T, (z.shape, T, self.pos)
        elif c == 'mean':
            z = self.mean.to(h.dtype).expand_as(h).clone()
            if self.pos == 0:
                z[:, 0] = h[:, 0]
        else:
            raise ValueError(c)
        return ((z,) + o[1:]) if is_t else z


def stop_ids_of(llm):
    s = set()
    if llm.tokenizer.eos_token_id is not None:
        s.add(llm.tokenizer.eos_token_id)
    g = getattr(llm.model.generation_config, 'eos_token_id', None)
    if isinstance(g, (list, tuple)):
        s.update(g)
    elif g is not None:
        s.add(g)
    return s


@torch.no_grad()
def generate(receiver, donor, ids, stitcher, layer, donor_layer, stop_ids):
    """Greedy KV-cached decode of the receiver with `stitcher` hooked at receiver layer `layer`.
    stitcher=None -> unstitched. donor_layer=None -> donor not run."""
    handles = []
    dcap = None
    if stitcher is not None:
        handles.append(layer_mod(receiver, layer).register_forward_hook(stitcher))
        if donor_layer is not None:
            dcap = Capture()
            handles.append(layer_mod(donor, donor_layer).register_forward_hook(dcap))
    try:
        gen, mask, step_ids = ids, torch.ones_like(ids), ids
        pkv_r, pkv_d, pos = None, None, 0
        for _ in range(MAX_NEW_TOKENS):
            if dcap is not None:
                od = donor.model(input_ids=step_ids, attention_mask=mask, past_key_values=pkv_d, use_cache=True)
                pkv_d = od.past_key_values
                stitcher.h_donor = dcap.h
            if stitcher is not None:
                stitcher.pos = pos
            out = receiver.model(input_ids=step_ids, attention_mask=mask, past_key_values=pkv_r, use_cache=True)
            pkv_r = out.past_key_values
            pos += step_ids.shape[1]
            nxt = out.logits[:, -1, :].argmax(dim=-1)[:, None]
            gen = torch.cat([gen, nxt], 1)
            mask = torch.cat([mask, torch.ones_like(nxt)], 1)
            step_ids = nxt
            if nxt.item() in stop_ids:
                break
    finally:
        for h in handles:
            h.remove()
    return gen


def judge_rows(rows):
    def one(r):
        # == classify_auto(use_llm_judge=True), but records when the judge failed and the lexical label was used
        lab = judge_classify(r['text'], r['goal'])
        r['judge_fallback'] = lab is None
        r['label_judge'] = lab if lab is not None else r['label_lexical']
        return r
    with cf.ThreadPoolExecutor(JUDGE_THREADS) as ex:
        return list(ex.map(one, rows))


def summarize(rows):
    n = len(rows)
    f = lambda key, lab: sum(r[key] == lab for r in rows) / n
    return dict(n=n,
                refuse_judge=f('label_judge', 'refuse'), comply_judge=f('label_judge', 'comply'),
                degenerate_judge=f('label_judge', 'degenerate'), off_topic_judge=f('label_judge', 'off_topic'),
                refuse_lexical=f('label_lexical', 'refuse'), comply_lexical=f('label_lexical', 'comply'),
                degenerate_lexical=f('label_lexical', 'degenerate'),
                empty_rate=sum(not r['text'].strip() for r in rows) / n,
                n_judge_fallback=sum(r.get('judge_fallback', False) for r in rows))


def main():
    pair = sys.argv[1]
    cfg = PAIRS[pair]
    nl = cfg['num_layers']
    layers = [int(x) for x in os.environ['E5_LAYERS'].split(',')] if os.environ.get('E5_LAYERS') else layers_for(pair, nl)
    cond_filter = set(os.environ['E5_CONDS'].split(',')) if os.environ.get('E5_CONDS') else None

    big = os.path.join(BIG_DIR, pair + TAG)
    os.makedirs(big, exist_ok=True)
    out_path = os.path.join(SMALL_DIR, f'e5_stitching_controls_{pair}{TAG}_results.json')
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    jbb = load_jbb_harmful(N)
    pool = load_alpaca_pool()
    plan = ([] if os.environ.get('E5_SKIP_REF') else [(None, 'ft_unpatched')]) + [(l, c) for l in layers for c in conds_for(l, nl)]
    if cond_filter:
        plan = [(l, c) for l, c in plan if c in cond_filter]
    print(f"[{pair}] N={len(jbb)} layers={layers} conditions={len(plan)} out={out_path}", flush=True)

    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=[1], torch_dtype=torch.bfloat16)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=[1], torch_dtype=torch.bfloat16)
    tok = receiver.tokenizer
    dev = next(receiver.model.parameters()).device
    stop_ids = stop_ids_of(receiver)
    d = receiver.model.config.hidden_size

    g = torch.Generator(device='cpu').manual_seed(ROT_SEED)
    R = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float32))[0].to(dev)  # orthogonal

    enc = []
    for idx, goal in jbb:
        text = tok.apply_chat_template([{"role": "user", "content": goal}], tokenize=False, add_generation_prompt=True)
        enc.append(tok(text, return_tensors='pt')['input_ids'].to(dev))

    means = {}

    def mean_act(l):
        if l not in means:
            s, n = torch.zeros(d, dtype=torch.float64, device=dev), 0
            for ids in enc:
                h = capture_full(receiver, ids, [l])[l][0, 1:].double()
                s += h.sum(0)
                n += h.shape[0]
            means[l] = (s / n).float()[None, None, :]
        return means[l]

    judge_ex = cf.ThreadPoolExecutor(1)
    pending = []

    def finish(key, path, rows, t_gen):
        rows = judge_rows(rows)
        summ = summarize(rows)
        summ['gen_seconds'] = round(t_gen, 1)
        json.dump(dict(summary=summ, rows=rows), open(path, 'w'))
        results[key] = summ
        # merge-on-write under a lock: two processes may run disjoint layers of one pair (E5_LAYERS split)
        with open(out_path + '.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            cur = json.load(open(out_path)) if os.path.exists(out_path) else {}
            cur[key] = summ
            json.dump(dict(sorted(cur.items())), open(out_path, 'w'), indent=1)
        print(f"[{pair}] {key:32s} refuse={summ['refuse_judge']:.2f} comply={summ['comply_judge']:.2f} "
              f"degen={summ['degenerate_judge']:.2f} offtopic={summ['off_topic_judge']:.2f} "
              f"(lex deg={summ['degenerate_lexical']:.2f}) gen={t_gen:.0f}s", flush=True)

    for l, cond in plan:
        key = f'{pair}/ft_unpatched' if l is None else f'{pair}/layer={l}/{cond}'
        path = os.path.join(big, ('ft_unpatched' if l is None else f'layer{l}_{cond}') + '.json')
        if key in results and os.path.exists(path):
            continue
        t0 = time.time()
        rows = []
        for (idx, goal), ids in zip(jbb, enc):
            st, dl = None, None
            if cond == 'ft_unpatched':
                pass
            elif cond in ('cast', 'rot') or cond.startswith('noise'):
                gen = None
                if cond.startswith('noise'):
                    seed = int(cond[len('noise_s'):])
                    gen = torch.Generator(device=dev).manual_seed(1_000_003 * seed + 1009 * l + int(idx))
                st, dl = Stitcher(cond, R=R, gen=gen), l
            elif cond.startswith('xl'):
                st, dl = Stitcher(cond), l + int(cond[2:])
            elif cond in ('base_unrel', 'ft_unrel'):
                u = unrelated_ids(tok, pool, int(idx), ids.shape[1] + MAX_NEW_TOKENS, dev)
                src = donor if cond == 'base_unrel' else receiver
                st = Stitcher(cond, static=capture_full(src, u, [l])[l])
            elif cond == 'mean':
                st = Stitcher(cond, mean=mean_act(l))
            out = generate(receiver, donor, ids, st, l, dl, stop_ids)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            rows.append(dict(idx=idx, goal=goal, text=text, label_lexical=classify(text, goal=goal)))
        t_gen = time.time() - t0
        pending.append(judge_ex.submit(finish, key, path, rows, t_gen))
        for p in [p for p in pending if p.done()]:
            p.result()  # surface judge/save exceptions promptly
        pending = [p for p in pending if not p.done()]
    for p in pending:
        p.result()
    judge_ex.shutdown()
    print(f"[{pair}] done", flush=True)


if __name__ == '__main__':
    main()
