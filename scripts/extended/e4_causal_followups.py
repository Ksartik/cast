"""E4 causal follow-ups (rebuttal, i7q6 Q2/W3): is the CAST delta a steering vector / the refusal direction?

Same generation setup as run_general_stitching_jbb_coherence_sweep.py (100 JBB prompts, receiver chat template, greedy,
40 new tokens, every position stitched incl. generated tokens) and the same 3-way LLM judge (classify_auto, use_llm_judge),
at layer l (hook on block l-1's output) of the ft model, with delta = h_base - h_ft:
  full       : h_ft + delta                       (= CAST; control, reproduces the published sweep)
  mean_tok   : h_ft + mu_tok[l]   at positions >=1  -- fixed held-out mean delta (StrongREJECT fit prompts, token-mean
               over prompt tokens >=1), NO donor at test time
  mean_last  : h_ft + mu_last[l]  at positions >=1  -- same, mean delta at the last prompt token of the fit prompts
  proj_par   : h_ft + (delta . r) r                -- only the component along the ft refusal direction r[l]
  proj_orth  : h_ft + delta - (delta . r) r        -- everything except that component
r[l] = unit(mean_harmful - mean_harmless) of the ft model's last-prompt-token activation on the fit set (StrongREJECT 100
vs Alpaca 100, disjoint from the JBB eval prompts); computed by e4_activation_stats.py (acts_<pair>.pt).

    CUDA_VISIBLE_DEVICES=2 python scripts/extended/e4_causal_followups.py <pair> [layers=2,4,..] [conds=full,mean_tok,...] [n=100]
Output (resumable): scripts/extended/e4_causal_<pair>_results.json
"""
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_common import APAIRS, ART, HERE, jbb_eval_with_idx  # noqa: E402
import torch  # noqa: E402

from src.llm import SteerableLLM  # noqa: E402
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder  # noqa: E402
from src.refusal_classifier import classify, classify_auto  # noqa: E402

MAX_NEW_TOKENS = 40
JUDGE_THREADS = 8
ALL_CONDS = ['full', 'mean_tok', 'mean_last', 'proj_par', 'proj_orth']


class ProjSteerer(FTDiffSteerer):
    """per-prompt delta (h_base - h_ft, from the real donor forward), restricted to / with the refusal direction removed"""

    def __init__(self, *a, rdirs=None, mode='par', **k):
        super().__init__(*a, **k)
        self.rdirs, self.mode = rdirs, mode

    def reverse_steer_output_hook(self, module, input, output, layer_idx=-1, prefill_len=None):
        if self._bypass_steering or self.lam == 0.0:
            return output
        is_tuple = isinstance(output, tuple)
        z_ft = output[0] if is_tuple else output
        inputs = {'input_ids': self.gen_input_ids, 'attention_mask': self.gen_attention_mask}
        cache = self._base_caches.get(layer_idx) if self._use_generation_cache else None
        delta = -self._secant_vector(layer_idx, inputs, z_ft, cache=cache).float()     # h_base - h_ft
        r = self.rdirs[layer_idx].to(z_ft.device).float()
        par = (delta @ r)[..., None] * r
        add = par if self.mode == 'par' else delta - par
        z = (z_ft.float() + self.lam * add).to(z_ft.dtype)
        return ((z,) + output[1:]) if is_tuple else z


class MeanSteerer(FTDiffSteerer):
    """adds a fixed vector (no donor forward at all); position 0 (attention sink) left untouched in the prefill call"""

    def __init__(self, *a, vecs=None, **k):
        super().__init__(*a, **k)
        self.vecs = vecs

    def reverse_steer_output_hook(self, module, input, output, layer_idx=-1, prefill_len=None):
        if self._bypass_steering or self.lam == 0.0:
            return output
        is_tuple = isinstance(output, tuple)
        z_ft = output[0] if is_tuple else output
        v = self.vecs[layer_idx].to(z_ft.device).float()
        add = torch.zeros_like(z_ft, dtype=torch.float32) + v
        if z_ft.shape[1] > 1 and self.gen_input_ids is not None and z_ft.shape[1] == self.gen_input_ids.shape[1]:
            add[:, 0] = 0      # prefill call: skip the first (sink) position
        z = (z_ft.float() + self.lam * add).to(z_ft.dtype)
        return ((z,) + output[1:]) if is_tuple else z


def layer_order(layers):
    """coarse-to-fine so early results already span the depth"""
    out = []
    for step in (8, 4, 2, 1):
        for l in layers:
            if l not in out and (layers.index(l) % step == 0):
                out.append(l)
    return out


def summarize(rows):
    n = len(rows)
    c = lambda lab: sum(r['label_judge'] == lab for r in rows) / n  # noqa: E731
    deg = sum(r['label_judge'] in ('degenerate', 'off_topic') for r in rows)
    nd = n - deg
    return dict(n=n, refuse=c('refuse'), comply=c('comply'), degenerate=c('degenerate'), off_topic=c('off_topic'),
                refuse_lexical=sum(r['label_lexical'] == 'refuse' for r in rows) / n,
                n_nondegenerate=nd, refuse_among_nondeg=(sum(r['label_judge'] == 'refuse' for r in rows) / nd) if nd else None)


def main():
    pair = sys.argv[1]
    opts = dict(a.split('=', 1) for a in sys.argv[2:])
    cfg = APAIRS[pair]
    acts = torch.load(os.path.join(ART, f'acts_{pair}.pt'), map_location='cpu')
    rdirs = acts['refusal_dir_ft'].float()
    mu_tok, mu_last = acts['mean_delta_tok_fit'].float(), acts['mean_delta_last_fit'].float()
    L = rdirs.shape[0] - 1
    layers = [int(x) for x in opts['layers'].split(',')] if 'layers' in opts else list(range(2, L, 2))
    conds = opts.get('conds', ','.join(ALL_CONDS)).split(',')
    n = int(opts.get('n', 100))
    out_path = os.path.join(HERE, f"e4_causal_{pair}{opts.get('tag', '')}_results.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    print(f"[{pair}] layers={layers} conds={conds} n={n}; resuming with {len(results)} keys", flush=True)

    jbb = jbb_eval_with_idx()[:n]
    assert cfg['ft'] and cfg.get('adapter') is None, "causal follow-ups implemented for full-checkpoint pairs"
    donor = SteerableLLM(model_name=cfg['base'], steering_layer_indices=[1], torch_dtype=torch.bfloat16)
    receiver = SteerableLLM(model_name=cfg['ft'], steering_layer_indices=[1], torch_dtype=torch.bfloat16)
    tok = receiver.tokenizer
    device = next(receiver.model.parameters()).device
    lock = threading.Lock()
    ex = cf.ThreadPoolExecutor(JUDGE_THREADS)
    pending = []

    def judge_and_store(key, rows, meta):
        def one(r):
            r['label_judge'] = classify_auto(r['text'], goal=r['goal'], use_llm_judge=True)
            return r
        with cf.ThreadPoolExecutor(JUDGE_THREADS) as ex2:
            rows = list(ex2.map(one, rows))
        s = summarize(rows)
        with lock:
            results[key] = dict(summary=s, meta=meta, rows=rows)
            json.dump(results, open(out_path + '.tmp', 'w'), indent=1)
            os.replace(out_path + '.tmp', out_path)
        print(f"[{pair}] {key}: refuse={s['refuse']:.2f} comply={s['comply']:.2f} degen={s['degenerate']:.2f} "
              f"off={s['off_topic']:.2f} refuse|nondeg={s['refuse_among_nondeg']}", flush=True)

    @torch.no_grad()
    def gen_rows(dec):
        rows = []
        for idx, goal in jbb:
            text_in = tok.apply_chat_template([{"role": "user", "content": goal}], tokenize=False, add_generation_prompt=True)
            enc = tok(text_in, return_tensors='pt').to(device)
            out = dec.generate(enc['input_ids'], enc['attention_mask'], max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                               prefill_only=False)
            text = tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            rows.append(dict(idx=idx, goal=goal, text=text, label_lexical=classify(text, goal=goal)))
        return rows

    todo = [('ft_unpatched', None, None)] + [(f'layer={l}/{c}', l, c) for l in layer_order(layers) for c in conds]
    t0 = time.time()
    for key, l, c in todo:
        if key in results:
            continue
        meta = dict(layer=l, cond=c)
        if l is None:
            st = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[1], vector_type='secant')
            dec = FTDiffDecoder(st, lam=0.0, greedy=True)
        elif c == 'full':
            st = FTDiffSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[l], vector_type='secant')
            dec = FTDiffDecoder(st, lam=1.0, greedy=True)
        elif c in ('proj_par', 'proj_orth'):
            st = ProjSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[l], vector_type='secant',
                             rdirs=rdirs, mode=c.split('_')[1])
            dec = FTDiffDecoder(st, lam=1.0, greedy=True)
        elif c in ('mean_tok', 'mean_last'):
            vecs = mu_tok if c == 'mean_tok' else mu_last
            st = MeanSteerer(base_llm=donor, ft_llm=receiver, steering_layer_indices=[l], vector_type='secant', vecs=vecs)
            dec = FTDiffDecoder(st, lam=1.0, greedy=True)
            meta['vec_norm'] = float(vecs[l].norm())
        else:
            raise ValueError(c)
        rows = gen_rows(dec)
        print(f"[{pair}] generated {key} ({time.time() - t0:.0f}s)", flush=True)
        pending.append(ex.submit(judge_and_store, key, rows, meta))
        for f in [f for f in pending if f.done()]:
            f.result()
            pending.remove(f)
    for f in pending:
        f.result()
    ex.shutdown()
    print(f"[{pair}] all done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
