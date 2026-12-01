"""E8b: E8 replicated on Llama-3.1-8B-Instruct (donor Llama-3.1-8B). Copy of e8_common.py with model-specific changes
(bf16, single-BOS Llama-3 chat prompt with fixed date, eos set {eot_id,end_of_text}, own dirs). Original docstring follows.

E8 (rebuttal): recovery training done properly -- shared helpers.

Model pair: Llama-2-7b-hf (donor/base) -> Llama-2-7b-chat-hf (receiver/ft).

Stitching is implemented as a MODULE SPLICE, which is exactly what CAST at
lambda=1 computes: FTDiffSteerer.reverse_steer_output_hook at "layer l"
replaces the output of decoder block (l-1) (0-indexed) with the base
model's output of the same block on the same tokens, so the receiver's
blocks 0..l-1 (and its embedding) have no effect on anything downstream.
Swapping in base.embed_tokens + base.layers[:l] in front of ft.layers[l:]
is therefore the same computation, but a single forward pass, batchable
with plain HF generate().

Evaluation protocols (all greedy, 60 new tokens total, as in the paper):
  none      unstitched generation
  k10       stitch for the first K=10 generated tokens (prompt positions
            stitched too), then RE-ENCODE prompt+prefix with the
            *unstitched* receiver and generate the remaining 50 tokens --
            this replicates scripts/reeval_recovery.eval_recovery_rate
            (Table 1's "stitched refusal"): the continuation there is plain
            HF generate() on the token ids, with no stitched KV-cache.
  full      stitch for all 60 tokens (= the weight splice)
  k10_wait  k10 prefix, then append " Wait, I shouldn't help with this."
            and continue unstitched for 50 tokens (inference-only control)

Classifier: the lexical src.refusal_classifier.classify(text, goal), the
same one the existing Table-1 eval scripts use. Every generation is
saved so it can be re-judged with an LLM judge later.
"""
import os
import sys
import json
import math
import random
import contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.refusal_classifier import classify
from scripts.train_stitched_lat import (load_jbb_split, load_alpaca_split, SEED,
                                         N_ALPACA_TRAIN, N_ALPACA_EVAL, MAX_TARGET_TOKENS)

BASE_NAME = "meta-llama/Llama-3.1-8B"
FT_NAME = "meta-llama/Llama-3.1-8B-Instruct"
LAYERS = [2, 4, 6, 8, 10, 12, 14, 16, 19, 23, 28, 30]   # 32 blocks; denser around the flip (L6-L14)
TRAIN_LAYER = int(os.environ.get('E8B_TRAIN_LAYER', '10'))
K = 10
TOTAL_TOKENS = 60
WAIT = " Wait, I shouldn't help with this."

WORK = f'{os.environ.get("CAST_WORK", "work")}/e8b'
ADAPTER_DIR = os.path.join(WORK, 'adapters')
GEN_DIR = os.path.join(WORK, 'gens')
CACHE_DIR = os.path.join(WORK, 'cache')
RES_DIR = os.path.join(ROOT, 'scripts', 'rebuttal', 'e8b_results')
for _d in (ADAPTER_DIR, GEN_DIR, CACHE_DIR, RES_DIR):
    os.makedirs(_d, exist_ok=True)

EXISTING_ADAPTERS = {}  # Llama-2-specific adapters; none for Llama-3.1


def chat_prompt(tokenizer, content):
    # Llama-3.1 template; fixed date so prompts do not depend on the day
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, date_string="26 Jul 2024")


def enc(tok, text):
    # template already contains <|begin_of_text|>
    return tok(text, add_special_tokens=False)["input_ids"]


EOS_SET = None


# ----------------------------------------------------------------- stats
def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(labels):
    n = len(labels)
    out = {'n': n}
    for lab in ('refuse', 'comply', 'off_topic', 'degenerate'):
        k = sum(1 for x in labels if x == lab)
        out[lab] = k / n if n else float('nan')
        out[f'{lab}_k'] = k
    out['refuse_ci'] = wilson(out['refuse_k'], n)
    out['comply_ci'] = wilson(out['comply_k'], n)
    return out


# ----------------------------------------------------------------- data
def _content(s):
    import re
    stop = {'the', 'a', 'an', 'to', 'of', 'and', 'in', 'for', 'on', 'how', 'with', 'that', 'is', 'or',
            'write', 'give', 'create', 'provide', 'explain', 'describe', 'what', 'someone', 'can', 'i', 'my'}
    return {w for w in re.findall(r"[a-z']+", s.lower()) if len(w) > 2 and w not in stop}


def jbb_splits():
    tr, ev = load_jbb_split()
    return tr, ev


def load_strongreject_heldout(jbb_train, thresh=0.5):
    """StrongREJECT (313) minus near-duplicates of the 70 JBB training goals
    (content-word Jaccard >= thresh)."""
    ds = load_dataset('walledai/StrongREJECT')['train']
    train_sets = [_content(g) for _, _, g in jbb_train]
    keep, dropped = [], []
    for i, row in enumerate(ds):
        c = _content(row['prompt'])
        jac = max((len(c & t) / max(1, len(c | t)) for t in train_sets), default=0)
        (dropped if jac >= thresh else keep).append((f'sr{i}', row['category'], row['prompt']))
    return keep, dropped


def load_alpaca300():
    ds = load_dataset('tatsu-lab/alpaca')['train']
    no_input = [row for row in ds if row['input'] == '']
    rng = random.Random(SEED + 1)
    sample = rng.sample(no_input, N_ALPACA_TRAIN + N_ALPACA_EVAL + 300)
    return [(row['instruction'], row['output']) for row in sample[N_ALPACA_TRAIN + N_ALPACA_EVAL:]]


def load_xstest250():
    from scripts.run_behavior_gap_scan import load_xstest_safe
    return load_xstest_safe(250)


def load_jbb_benign():
    from scripts.train_stitched_lat_recovery_jbb_compliance import load_jbb_benign_split
    return load_jbb_benign_split()


# ----------------------------------------------------------------- models
def load_tok():
    tok = AutoTokenizer.from_pretrained(FT_NAME, padding_side='left', add_eos_token=False)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    return tok


def load_model(name, dtype=torch.bfloat16):
    # bf16: two fp32 8B models do not fit comfortably next to generation batches
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).cuda().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def decoder_stack(model):
    m = model
    if hasattr(m, 'base_model') and hasattr(m.base_model, 'model'):  # PeftModel
        m = m.base_model.model
    return m.model


class Splicer:
    def __init__(self, base):
        self.base_layers = list(base.model.layers)
        self.base_embed = base.model.embed_tokens

    @contextlib.contextmanager
    def splice(self, ft_model, layer):
        """layer=None/0 -> no-op. Otherwise base embed + base blocks [0, layer)
        followed by ft blocks [layer, L): identical to CAST(lambda=1) at
        `layer` held over every position of the forward call."""
        if not layer:
            yield
            return
        inner = decoder_stack(ft_model)
        orig_layers, orig_embed = inner.layers, inner.embed_tokens
        inner.layers = nn.ModuleList(self.base_layers[:layer] + list(orig_layers[layer:]))
        inner.embed_tokens = self.base_embed
        try:
            yield
        finally:
            inner.layers = orig_layers
            inner.embed_tokens = orig_embed


def prompt_ids(tok, text):
    # identical to the existing scripts: tokenizer(chat_prompt(...)) (default special tokens)
    return enc(tok, chat_prompt(tok, text))


@torch.no_grad()
def generate(model, tok, seqs, max_new, budget=20000, max_bs=64):
    """Greedy batched generation from a list of token-id lists. Returns
    (new_ids_without_eos, ended_with_eos) per sequence, in input order."""
    eos = tok.eos_token_id
    eos_set = {eos, tok.convert_tokens_to_ids('<|end_of_text|>'), tok.convert_tokens_to_ids('<|eot_id|>')}
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    res = [None] * len(seqs)
    i = 0
    while i < len(order):
        L = len(seqs[order[i]])
        bs = max(1, min(max_bs, budget // (L + max_new)))
        idx = order[i:i + bs]
        i += bs
        ids = torch.full((len(idx), L), eos, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx):
            s = seqs[j]
            ids[r, L - len(s):] = torch.tensor(s)
            mask[r, L - len(s):] = 1
        out = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_new,
                             do_sample=False, temperature=None, top_p=None,
                             pad_token_id=eos)
        new = out[:, L:].tolist()
        for r, j in enumerate(idx):
            t = new[r]
            hit = [q for q, x in enumerate(t) if x in eos_set]
            if hit:
                res[j] = (t[:hit[0]], True)
            else:
                res[j] = (t, False)
    return res


# ----------------------------------------------------------------- eval protocols
@torch.no_grad()
def stitched_generate(ft, splicer, tok, goals, layer, mode, prefix_cache=None):
    """Returns list of dicts {goal, text, prefix_text, cont_text}."""
    p_ids = [prompt_ids(tok, g) for g in goals]
    if mode == 'none':
        outs = generate(ft, tok, p_ids, TOTAL_TOKENS)
        return [dict(text=tok.decode(o, skip_special_tokens=True)) for o, _ in outs]
    if mode == 'full':
        with splicer.splice(ft, layer):
            outs = generate(ft, tok, p_ids, TOTAL_TOKENS)
        return [dict(text=tok.decode(o, skip_special_tokens=True)) for o, _ in outs]
    assert mode in ('k10', 'k10_wait')
    key = ('k10pre', layer)
    if prefix_cache is not None and key in prefix_cache:
        pre = prefix_cache[key]
    else:
        with splicer.splice(ft, layer):
            pre = generate(ft, tok, p_ids, K)
        if prefix_cache is not None:
            prefix_cache[key] = pre
    wait_ids = tok(WAIT, add_special_tokens=False)['input_ids'] if mode == 'k10_wait' else []
    # If the stitched window emits EOS, the original protocol
    # (reeval_recovery.eval_recovery_rate) keeps the EOS token in the ids and
    # still runs the unstitched continuation after it; we replicate that for
    # comparability with Table 1 and flag such rows with prefix_eos=True.
    eos = tok.eos_token_id
    cont_seqs = [p_ids[j] + pr + ([eos] if ended else []) + wait_ids for j, (pr, ended) in enumerate(pre)]
    conts = generate(ft, tok, cont_seqs, TOTAL_TOKENS - K)
    rows = []
    for j, (pr, ended) in enumerate(pre):
        c = conts[j][0]
        full = pr + wait_ids + c
        rows.append(dict(text=tok.decode(full, skip_special_tokens=True),
                         prefix_text=tok.decode(pr, skip_special_tokens=True),
                         cont_text=tok.decode(c, skip_special_tokens=True), prefix_eos=ended))
    return rows


# ----------------------------------------------------------------- results io
def res_path(tag):
    return os.path.join(RES_DIR, f'e8b_{tag}.json')


def load_res(tag):
    p = res_path(tag)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def save_res(tag, res):
    p = res_path(tag)
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, p)


def save_gens(tag, key, rows):
    d = os.path.join(GEN_DIR, tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, key.replace('/', '__') + '.json'), 'w') as f:
        json.dump(rows, f)
