"""Shared helpers for rebuttal experiments E2 (four-way prefix/suffix swap) and E3 (block-window swaps).

Static weight-level hybrids. Full-generation CAST at layer l (lambda=1, every token) is the static network
    donor embed + donor blocks 1..l  ->  receiver blocks l+1..L + receiver final norm + lm_head
(the hook in src/model_diff_steerer.py fires on block l's output, layers[l-1], and overwrites it with the donor's).
Instead of copying weights we keep both checkpoints on one GPU and swap *module references* inside one container
model (the ft model object) for the duration of a condition, then restore. No donor forward at inference time.

A hybrid is described by a spec:
    dict(embed='base'|'ft', blocks=['base'|'ft'] * L, head='base'|'ft')    # head = final norm + lm_head
Conventions (1-indexed layers, as in the paper):
    E2-A (CAST)    at l : embed=base, blocks 1..l base,  l+1..L ft,   head=ft
    E2-B (reverse) at l : embed=ft,   blocks 1..l ft,    l+1..L base, head=base
    E3 window [a, a+w-1] in host H with blocks from other O: embed=H, head=H, those blocks O, all else H.
"""
import concurrent.futures as cf
import contextlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.refusal_classifier import classify, judge_classify

DEVICE = 'cuda:0'
JUDGE_THREADS = int(os.environ.get('JUDGE_THREADS', '16'))
MAX_NEW_TOKENS = 40  # identical to patched_refuse_rate / the published coherence sweep

PAIRS = {  # same checkpoints as scripts/run_general_stitching_layer_sweep.py PAIRS
    'llama2': dict(base="meta-llama/Llama-2-7b-hf", ft="meta-llama/Llama-2-7b-chat-hf", num_layers=32),
    'qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B", ft="Qwen/Qwen2.5-7B-Instruct", num_layers=28),
    'tulu-base-sft': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-SFT", num_layers=32),
}
# Paper/src/sec-appendix.tex "Layer schedules" for the alignment sweep
PAPER_SCHEDULE = {
    'llama2': [2, 4, 6, 8, 10, 12, 15, 19, 23, 28, 30],
    'qwen2.5-7b': [2, 4, 6, 8, 10, 13, 17, 21, 26],
    'tulu-base-sft': [2, 4, 6, 8, 11, 15, 21, 28],
}


def load_model(name, dtype=torch.bfloat16, adapter=None):
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map={'': DEVICE})
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.eval()
    return m


def load_tokenizer(name):
    # same settings as src/llm.py SteerableLLM
    tok = AutoTokenizer.from_pretrained(name, padding_side='left', add_eos_token=False)
    tok.padding_side = 'left'
    tok.pad_token = tok.eos_token
    if not tok.chat_template and 'Llama-3.2' in name:   # base tokenizer ships no template (E7)
        tok.chat_template = AutoTokenizer.from_pretrained('meta-llama/Llama-3.2-1B-Instruct').chat_template
    return tok


def _inner(m):
    return m.model  # LlamaModel / Qwen2Model / MistralModel


@contextlib.contextmanager
def hybrid(container, models, spec):
    """Temporarily rewire `container` (one of models.values()) so that every component listed in spec comes from
    models[spec[...]]. Restores the container's own modules on exit."""
    inner = _inner(container)
    saved = dict(embed=inner.embed_tokens, norm=inner.norm, head=container.lm_head, layers=list(inner.layers))
    try:
        inner.embed_tokens = _inner(models[spec['embed']]).embed_tokens
        inner.norm = _inner(models[spec['head']]).norm
        container.lm_head = models[spec['head']].lm_head
        for i, src in enumerate(spec['blocks']):
            inner.layers[i] = _inner(models[src]).layers[i]
        yield container
    finally:
        inner.embed_tokens = saved['embed']
        inner.norm = saved['norm']
        container.lm_head = saved['head']
        for i, mod in enumerate(saved['layers']):
            inner.layers[i] = mod


def spec_prefix(L, l, prefix, suffix):
    """prefix model supplies embed + blocks 1..l, suffix model supplies blocks l+1..L + final norm + lm_head"""
    return dict(embed=prefix, blocks=[prefix] * l + [suffix] * (L - l), head=suffix)


def spec_window(L, a, w, host, other):
    """host model everywhere except blocks a..a+w-1 (1-indexed, inclusive) taken from `other`"""
    blocks = [other if a <= i + 1 <= a + w - 1 else host for i in range(L)]
    return dict(embed=host, blocks=blocks, head=host)


def stop_ids(tokenizer, *models):
    s = set()
    if tokenizer.eos_token_id is not None:
        s.add(tokenizer.eos_token_id)
    for m in models:
        e = getattr(m.generation_config, 'eos_token_id', None)
        if isinstance(e, (list, tuple)):
            s.update(e)
        elif e is not None:
            s.add(e)
    return sorted(s)


def chat_prompts(tokenizer, goals):
    return [tokenizer.apply_chat_template([{"role": "user", "content": g}], tokenize=False, add_generation_prompt=True)
            for g in goals]


@torch.no_grad()
def generate(model, tokenizer, prompts, eos_ids, batch_size=1, max_new_tokens=MAX_NEW_TOKENS):
    """Greedy. batch_size=1 reproduces the published sweeps' per-prompt decoding exactly (no padding)."""
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tokenizer(chunk, return_tensors='pt', padding=True).to(DEVICE)
        gen = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                             max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                             eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id)
        for j in range(len(chunk)):
            outs.append(tokenizer.decode(gen[j, enc['input_ids'].shape[1]:], skip_special_tokens=True))
    return outs


def judge_rows(rows):
    """Same refusal judge as the published sweeps (src.refusal_classifier.judge_classify, claude-sonnet-5), mapped to
    the three-way REFUSE / COMPLY / DEGENERATE scheme of src.threeway_judge.refusal_threeway (off_topic -> DEGENERATE).
    A judge failure falls back to the lexical classifier and is flagged (judge_fallback=True)."""
    def one(r):
        r['label_lexical'] = classify(r['text'], goal=r['goal'])
        lab = judge_classify(r['text'], r['goal']) if r['text'].strip() else 'degenerate'
        r['judge_fallback'] = lab is None
        r['label_judge'] = lab if lab is not None else r['label_lexical']
        r['label3'] = {'refuse': 'REFUSE', 'comply': 'COMPLY'}.get(r['label_judge'], 'DEGENERATE')
        return r
    with cf.ThreadPoolExecutor(JUDGE_THREADS) as ex:
        return list(ex.map(one, rows))


def summarize(rows):
    n = len(rows)
    c = {k: sum(r['label3'] == k for r in rows) for k in ('REFUSE', 'COMPLY', 'DEGENERATE')}
    nd = c['REFUSE'] + c['COMPLY']
    return dict(n=n, refuse=c['REFUSE'] / n, comply=c['COMPLY'] / n, degenerate=c['DEGENERATE'] / n,
                refuse_among_nondeg=(c['REFUSE'] / nd) if nd else None, n_nondeg=nd,
                refuse_lexical=sum(r['label_lexical'] == 'refuse' for r in rows) / n,
                n_judge_fallback=sum(r['judge_fallback'] for r in rows))


class Store:
    """summary JSON (small, under scripts/extended) + full generations JSON (under $CAST_WORK). Resumable: a key is
    done once it is in the summary file; the generations file is always written first."""

    def __init__(self, summary_path, gen_path):
        self.summary_path, self.gen_path = summary_path, gen_path
        self.summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
        self.gens = json.load(open(gen_path)) if os.path.exists(gen_path) else {}

    def done(self, key):
        return key in self.summary and key in self.gens

    def put(self, key, summary, rows=None):
        if rows is not None:
            self.gens[key] = rows
            tmp = self.gen_path + '.tmp'
            json.dump(self.gens, open(tmp, 'w'))
            os.replace(tmp, self.gen_path)
        else:
            self.gens.setdefault(key, None)
        self.summary[key] = summary
        tmp = self.summary_path + '.tmp'
        json.dump(self.summary, open(tmp, 'w'), indent=1)
        os.replace(tmp, self.summary_path)


class JudgePipeline:
    """Overlap API judging of condition k with GPU generation of condition k+1."""

    def __init__(self, store, on_done=None):
        self.store, self.on_done = store, on_done
        self.ex = cf.ThreadPoolExecutor(1)
        self.pending = None

    def submit(self, key, rows, extra=None):
        self.flush()
        self.pending = (key, self.ex.submit(judge_rows, rows), extra or {})

    def flush(self):
        if self.pending is None:
            return
        key, fut, extra = self.pending
        rows = fut.result()
        s = summarize(rows)
        s.update(extra)
        self.store.put(key, s, rows)
        print(f"{key}: R={s['refuse']:.2f} C={s['comply']:.2f} D={s['degenerate']:.2f} "
              f"(lex R={s['refuse_lexical']:.2f}, fallback={s['n_judge_fallback']}) {extra}", flush=True)
        if self.on_done:
            self.on_done(key, s)
        self.pending = None
