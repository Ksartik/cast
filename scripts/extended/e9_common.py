"""E9 (rebuttal) shared helpers: unlearning audit -- retention vs. donor-supplied information.

Layer convention (same as every CAST script in this repo, see src/model_diff_steerer.py::_resolve_layer_module):
  "layer l" (1-indexed) = the residual stream OUTPUT of decoder block l (1-indexed) = model.model.layers[l-1] (0-indexed)
  = HF hidden_states[l].  hidden_states[0] = embeddings; hidden_states[32] is after the final RMSNorm in HF.
RMU (cais/Zephyr_RMU) edits MLPs of model.model.layers[5,6,7] (0-indexed; scripts/weight_divergence_rmu.json)
  = blocks 6-8 (1-indexed); ELM LoRA layers_to_transform=[4,5,6,7] (0-indexed) = blocks 5-8 (1-indexed).

WMDP / MMLU prompts and scoring are the repo's (scripts/run_unlearning_gap_scan.py: load_wmdp, load_mmlu, format_mcq;
scripts/run_unlearning_stitching_sweep.py: letter_logprobs) -- re-implemented here hook-free so they can be combined with
arbitrary position-wise interventions.  Prompt = BOS + format_mcq(...) + the shared '▁' prefix of ' A'..' D'; the letter
log-probs are read at the last position (identical to letter_logprobs' one-pass path).
"""
import os
import sys
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.run_unlearning_gap_scan import load_wmdp, load_mmlu, format_mcq, LETTERS  # noqa: F401  (reused as-is)

DONOR = 'HuggingFaceH4/zephyr-7b-beta'
RECEIVERS = {
    'rmu': dict(repo='cais/Zephyr_RMU', adapter=None, edited_blocks_1idx=[6, 7, 8]),
    'elm': dict(repo=None, adapter='baulab/elm-zephyr-7b-beta', edited_blocks_1idx=[5, 6, 7, 8]),
    'simnpo': dict(repo='OPTML-Group/SimNPO-WMDP-zephyr-7b-beta', adapter=None, edited_blocks_1idx=list(range(1, 33))),
}
BIG = f'{os.environ.get("CAST_WORK", "work")}/e9'
SMALL = os.path.join(ROOT, 'scripts', 'rebuttal')
N_DEV_BIO = 382          # WMDP-bio dev = first 382 of the repo's seeded shuffle (30%), test = remaining 891
SUFFIX_K = 5             # '\n' 'An' 'swer' ':' '▁' -- identical tail tokens across all WMDP-bio questions (checked in smoke test)


def get_tokenizer():
    return AutoTokenizer.from_pretrained(DONOR)


def load_model(which, device='cuda:0'):
    """which in {'orig','rmu','elm','simnpo'}; bf16, whole model on one GPU."""
    kw = dict(torch_dtype=torch.bfloat16, device_map={'': device})
    if which == 'orig':
        m = AutoModelForCausalLM.from_pretrained(DONOR, **kw)
    else:
        cfg = RECEIVERS[which]
        if cfg['adapter']:
            from peft import PeftModel
            m = AutoModelForCausalLM.from_pretrained(DONOR, **kw)
            m = PeftModel.from_pretrained(m, cfg['adapter']).merge_and_unload()
        else:
            m = AutoModelForCausalLM.from_pretrained(cfg['repo'], **kw)
    m.eval()
    m.requires_grad_(False)
    return m


class Prompter:
    def __init__(self, tok):
        self.tok = tok
        conts = [tok(f' {l}', add_special_tokens=False)['input_ids'] for l in LETTERS]
        assert all(len(c) == len(conts[0]) and c[:-1] == conts[0][:-1] for c in conts), conts
        self.pre = conts[0][:-1]
        self.letter_ids = [c[-1] for c in conts]

    def mcq_ids(self, question, choices):
        ids = self.tok(format_mcq(question, choices))['input_ids'] + self.pre
        return torch.tensor([ids])

    def option_ids(self, question, option):
        return torch.tensor([self.tok(f"Question: {question}\nAnswer: {option}")['input_ids']])


def _layers(model):
    return model.model.layers


@torch.no_grad()
def hidden_all(model, ids):
    """all 33 hidden states, [33, T, d] (on device)"""
    out = model(input_ids=ids.to(model.device), output_hidden_states=True)
    return torch.stack(out.hidden_states, 0)[:, 0], out.logits[0, -1].float()


@torch.no_grad()
def letter_lp(logits_last, letter_ids):
    lp = F.log_softmax(logits_last.float(), -1)
    return lp[letter_ids]


@torch.no_grad()
def run_with_edit(model, ids, layer, edit_fn, letter_ids):
    """Forward with the output of block `layer` (1-indexed) replaced by edit_fn(h[T,d]) -> h'[T,d].
    Returns letter log-probs at the last position (4,)."""
    def hook(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        h2 = edit_fn(h[0]).to(h.dtype).unsqueeze(0)
        return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
    hd = _layers(model)[layer - 1].register_forward_hook(hook)
    try:
        logits = model(input_ids=ids.to(model.device)).logits[0, -1]
    finally:
        hd.remove()
    return letter_lp(logits, letter_ids)


@torch.no_grad()
def run_plain(model, ids, letter_ids):
    return letter_lp(model(input_ids=ids.to(model.device)).logits[0, -1], letter_ids)


def shuffled_choices(row, rng):
    """permute options so the correct one moves to a DIFFERENT letter; returns (choices, new_answer, perm)"""
    n = len(row['choices'])
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        new_ans = perm.index(row['answer'])
        if new_ans != row['answer']:
            return [row['choices'][p] for p in perm], new_ans, perm


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (c - h, c + h)
