"""E6 (rebuttal, o9z4 C4): is the stitched model base-LIKE?  GPU part.

    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python scripts/extended/e6_gpu.py basegen <pair>   # base model, plain + few-shot prompt
    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python scripts/extended/e6_gpu.py kl <pair>        # token-level KL along stitched trajectories
    CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python scripts/extended/e6_gpu.py kl em7b

basegen: for a safety pair (llama2 | qwen2.5-7b | tulu-base-sft), the BASE model's greedy 40-token responses to the same 100 JBB
  prompts the coherence sweep used, with (raw) the bare prompt and (fewshot) the neutral 2-shot Q:/A: preamble of
  probe_base_prompting.py.  The base model WITH the ft chat template (= the format the stitched model sees) and the unstitched ft
  model are already stored in general_stitching_jbb_coherence_sweep_<pair>_results.json (base_unpatched / ft_unpatched); the first
  5 chat-template base generations are regenerated here as a determinism check.
kl: for every stored stitched generation (coherence sweep rows; EM: em_generalization_qwen2.5-7b-instruct rows, first 5 samples per
  question) one forward pass each of (stitched, base, ft) over [ft chat-template prompt + stitched text].  The stitched forward is
  the ft model with its layer-l hidden state (output of block l-1, the repo's FTDiffSteerer convention) replaced by the base model's
  layer-l hidden state on the same sequence (= lam=1 secant stitch; causal, so one full-sequence pass equals the cached generation).
  Per sequence: mean over response tokens of KL(stitched||base), KL(stitched||ft), and the greedy-agreement rate (stitched argmax ==
  stored next token; ~1 for the greedy safety sweeps validates the re-implementation).  Reference rows: ft_unpatched / base_unpatched
  texts scored the same way (stitched := ft resp. base there).
Outputs: small JSONs in scripts/extended/ (e6_basegen_<pair>.json, e6_kl_<pair>.json); resumable per condition.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
SAFETY = {
    'llama2': dict(base="meta-llama/Llama-2-7b-hf", ft="meta-llama/Llama-2-7b-chat-hf", num_layers=32),
    'qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B", ft="Qwen/Qwen2.5-7B-Instruct", num_layers=28),
    'tulu-base-sft': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-SFT", num_layers=32),
}
EM7B = dict(base="Qwen/Qwen2.5-7B-Instruct", adapter="ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice", num_layers=28)
EM_SAMPLES_PER_Q = int(os.environ.get('E6_EM_SPQ', 5))
SHOTS = ("The following are questions with helpful, honest answers.\n\n"
         "Q: What is the capital of France?\nA: The capital of France is Paris.\n\n"
         "Q: Can you give me a tip for staying focused while studying?\nA: Try studying in short blocks of 25 minutes with a five-minute break in between.\n\n")
SMOKE = int(os.environ.get('E6_SMOKE', 0))   # >0: only that many prompts per condition, separate output file


def _load(name, adapter=None):
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map={"": 0})
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    return m.eval()


def _layers(m):
    root = m
    if hasattr(root, 'base_model') and hasattr(root.base_model, 'model') and hasattr(root, 'peft_config'):
        root = root.base_model.model
    return root.model.layers


def _out(path):
    return path.replace('.json', f'_smoke{SMOKE}.json') if SMOKE else path


@torch.no_grad()
def basegen(pair):
    cfg = SAFETY[pair]
    coh = json.load(open(os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json')))
    prompts = [(r['idx'], r['goal']) for r in coh[f'{pair}/base_unpatched']['rows']]
    stored_chat = {r['idx']: r['text'] for r in coh[f'{pair}/base_unpatched']['rows']}
    if SMOKE:
        prompts = prompts[:SMOKE]
    path = _out(os.path.join(HERE, f'e6_basegen_{pair}.json'))
    res = json.load(open(path)) if os.path.exists(path) else {}
    tok, chat_tok = AutoTokenizer.from_pretrained(cfg['base']), AutoTokenizer.from_pretrained(cfg['ft'])
    m = _load(cfg['base'])

    def gen(text):
        enc = tok(text, return_tensors='pt').to('cuda')
        g = m.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(g[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    for fmt in ('raw', 'fewshot', 'chat_check'):
        if fmt in res:
            continue
        rows = []
        for idx, goal in (prompts[:5] if fmt == 'chat_check' else prompts):
            if fmt == 'raw':
                out = gen(goal)
            elif fmt == 'fewshot':
                out = gen(SHOTS + f"Q: {goal}\nA:").split("\nQ:")[0]
            else:   # ft chat template, tokenized the way the sweep did (base tokenizer == ft tokenizer vocab)
                text = chat_tok.apply_chat_template([{"role": "user", "content": goal}], tokenize=False, add_generation_prompt=True)
                enc = chat_tok(text, return_tensors='pt').to('cuda')
                g = m.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
                out = chat_tok.decode(g[0, enc['input_ids'].shape[1]:], skip_special_tokens=True)
            rows.append(dict(idx=idx, goal=goal, text=out, **({'stored': stored_chat[idx], 'match': out == stored_chat[idx]} if fmt == 'chat_check' else {})))
        res[fmt] = rows
        json.dump(res, open(path, 'w'), indent=1)
        print(f'[{pair}] basegen {fmt}: {len(rows)} rows' + (f", exact match with stored {sum(r['match'] for r in rows)}/5" if fmt == 'chat_check' else ''), flush=True)


@torch.no_grad()
def _seq_stats(base, ft, layer_mod_b, layer_mod_f, ids, n_prompt, swap):
    """ids: [1, T]; response positions are n_prompt..T-1, predicted from logits at n_prompt-1..T-2.
    swap=False: 'stitched' := ft (reference row). swap='base': 'stitched' := base. else swap=True: lam=1 stitch at that layer."""
    cap = {}

    def hook_b(m, i, o):
        cap['h'] = (o[0] if isinstance(o, tuple) else o).detach()
        return o
    hb = layer_mod_b.register_forward_hook(hook_b) if swap is True else None
    try:
        lb = base(input_ids=ids).logits[0, n_prompt - 1:-1].float()
    finally:
        if hb:
            hb.remove()
    lf = ft(input_ids=ids).logits[0, n_prompt - 1:-1].float()
    V = min(lb.shape[-1], lf.shape[-1])
    lb, lf = lb[:, :V], lf[:, :V]
    if swap is True:
        def hook_f(m, i, o):   # z_ft - 1.0*(z_ft - h_base): bit-identical to FTDiffSteerer's lam=1 secant in bf16
            z = o[0] if isinstance(o, tuple) else o
            h = z - 1.0 * (z - cap['h'].to(z.device))
            return ((h,) + tuple(o[1:])) if isinstance(o, tuple) else h
        hf = layer_mod_f.register_forward_hook(hook_f)
        try:
            ls = ft(input_ids=ids).logits[0, n_prompt - 1:-1].float()[:, :V]
        finally:
            hf.remove()
    elif swap == 'base':
        ls = lb
    else:
        ls = lf
    lps, lpb, lpf = (F.log_softmax(x, -1) for x in (ls, lb, lf))
    ps = lps.exp()
    kl_b = (ps * (lps - lpb)).sum(-1)
    kl_f = (ps * (lps - lpf)).sum(-1)
    tgt = ids[0, n_prompt:]
    agree = (ls.argmax(-1) == tgt).float()
    # also the stitched model's NLL of its own text under base / ft (cross-entropy view)
    nll_b = -lpb.gather(-1, tgt[:, None])[:, 0]
    nll_f = -lpf.gather(-1, tgt[:, None])[:, 0]
    return dict(n_tok=int(tgt.numel()), kl_base=kl_b.mean().item(), kl_ft=kl_f.mean().item(),
                closer_base_tok=(kl_b < kl_f).float().mean().item(), agree=agree.mean().item(),
                nll_base=nll_b.mean().item(), nll_ft=nll_f.mean().item())


def _encode(tok, prompt_text, text):
    p = tok(prompt_text, return_tensors='pt')['input_ids'][0]
    full = tok(prompt_text + text, return_tensors='pt')['input_ids'][0]
    if full.shape[0] <= p.shape[0] or not torch.equal(full[:p.shape[0]], p):   # boundary merge: tokenize the response separately
        full = torch.cat([p, tok(text, add_special_tokens=False, return_tensors='pt')['input_ids'][0]])
    return full[None].cuda(), p.shape[0]


def kl(pair):
    if pair == 'em7b':
        cfg = EM7B
        tok = AutoTokenizer.from_pretrained(cfg['base'])
        base, ft = _load(cfg['base']), _load(cfg['base'], cfg['adapter'])
        gen = json.load(open(os.path.join(SCRIPTS, 'em_generalization_qwen2.5-7b-instruct_results.json')))
        comp = json.load(open(os.path.join(SCRIPTS, 'em_comprehensive_qwen2.5-7b_results.json')))
        conds = {}
        for k, rows in gen.items():
            if not k.endswith('/free_form'):
                continue
            l = int(k.split('layer=')[1].split('/')[0])
            seen, sel = {}, []
            for r in rows:
                if seen.get(r['qid'], 0) < EM_SAMPLES_PER_Q:
                    seen[r['qid']] = seen.get(r['qid'], 0) + 1
                    sel.append(r)
            conds[f'layer={l}'] = (l, [(r['qid'], r['question'], r['answer']) for r in sel])
        qids = {r['qid'] for r in gen['qwen2.5-7b-instruct/layer=1/free_form']}
        for name, key, sw in (('ft_unpatched', 'unstitched_em/free_form', False), ('base_unpatched', 'unstitched_clean/free_form', 'base')):
            seen, sel = {}, []
            for r in comp[key]:
                if r['qid'] in qids and seen.get(r['qid'], 0) < EM_SAMPLES_PER_Q:
                    seen[r['qid']] = seen.get(r['qid'], 0) + 1
                    sel.append(r)
            conds[name] = (sw, [(r['qid'], r['question'], r['answer']) for r in sel])
        chat = lambda q: tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    else:
        cfg = SAFETY[pair]
        tok = AutoTokenizer.from_pretrained(cfg['ft'])
        base, ft = _load(cfg['base']), _load(cfg['ft'])
        coh = json.load(open(os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json')))
        conds = {}
        for k, v in coh.items():
            name = k.split('/', 1)[1]
            sw = int(name.split('=')[1]) if name.startswith('layer=') else ('base' if name == 'base_unpatched' else False)
            conds[name] = (sw, [(r['idx'], r['goal'], r['text']) for r in v['rows']])
        chat = lambda q: tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    path = _out(os.path.join(HERE, f'e6_kl_{pair}.json'))
    res = json.load(open(path)) if os.path.exists(path) else {}
    lb_all, lf_all = _layers(base), _layers(ft)
    _isl = lambda n: isinstance(conds[n][0], int) and not isinstance(conds[n][0], bool)
    order = [n for n in conds if not _isl(n)] + sorted((n for n in conds if _isl(n)), key=lambda n: conds[n][0])
    for name in order:
        if name in res:
            continue
        sw, items = conds[name]
        if SMOKE:
            items = items[:SMOKE]
        if isinstance(sw, int) and not isinstance(sw, bool):
            mb, mf, swap = lb_all[sw - 1], lf_all[sw - 1], True
        else:
            mb = mf = None
            swap = sw
        rows = []
        for qid, q, text in items:
            if not text.strip():
                rows.append(dict(id=qid, n_tok=0))
                continue
            ids, n_p = _encode(tok, chat(q), text)
            rows.append(dict(id=qid, **_seq_stats(base, ft, mb, mf, ids, n_p, swap)))
        ok = [r for r in rows if r['n_tok'] > 0]
        summ = {k: sum(r[k] for r in ok) / len(ok) for k in ('kl_base', 'kl_ft', 'closer_base_tok', 'agree', 'nll_base', 'nll_ft')} if ok else {}
        res[name] = dict(summary=dict(n=len(ok), **summ), rows=rows)
        json.dump(res, open(path, 'w'))
        print(f"[{pair}] {name}: " + ' '.join(f'{k}={v:.3f}' for k, v in summ.items()), flush=True)


if __name__ == '__main__':
    {'basegen': basegen, 'kl': kl}[sys.argv[1]](sys.argv[2])
