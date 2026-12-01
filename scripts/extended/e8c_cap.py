"""E8c benign capability: MMLU (5-shot logprob, 1000-question fixed subset, seed 0) and IFEval (all 541 prompts,
chat template, greedy, 512 new tokens, strict prompt-level + instruction-level accuracy via vendored Google checker)
for the untrained chat model and every adapter given. bf16. Programmatic only; no judge.
usage: e8c_cap.py --family l2|l3 [--tags a,b,..] [--nm 1000] [--ni N]  (default: all adapters found for the family)
One model load, adapters swapped with PEFT. Resumable: results/e8c_cap_<family>.json."""
import os, sys, json, random, glob, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.ifeval import instructions_registry

R = f'{os.environ.get("CAST_WORK", "work")}'
OUT = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended/e8c_results'
FAM = {'l2': ('meta-llama/Llama-2-7b-chat-hf', [f'{R}/e8/adapters', f'{R}/e8c/adapters']),
       'l3': ('meta-llama/Llama-3.1-8B-Instruct', [f'{R}/e8b/adapters'])}
EXTRA = {'l2': {'existing_unanchored': f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/stitched_lat_recovery_final_adapter',
                'existing_jbbbenign': f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/stitched_lat_recovery_jbb_compliance_adapter'}, 'l3': {}}
LET = ['A', 'B', 'C', 'D']


def fmt_q(r):
    return r['question'] + '\n' + ''.join(f'{l}. {c}\n' for l, c in zip(LET, r['choices'])) + 'Answer:'


def load_mmlu(n):
    ds = load_dataset('cais/mmlu', 'all')
    dev = {}
    for r in ds['dev']:
        dev.setdefault(r['subject'], []).append(r)
    test = ds['test']; idx = list(range(len(test))); random.Random(0).shuffle(idx)
    return [(test[i], dev[test[i]['subject']][:5]) for i in idx[:n]]


@torch.no_grad()
def mmlu(model, tok, rows, bs=8):
    ids_l = [tok(' ' + l, add_special_tokens=False)['input_ids'][-1] for l in LET]
    prompts = [''.join(fmt_q(f) + f' {LET[f["answer"]]}\n\n' for f in fs) + fmt_q(r) for r, fs in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))
    correct = 0
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        enc = tok([prompts[i] for i in b], return_tensors='pt', padding=True).to('cuda')
        lg = model(**enc).logits[:, -1, :]
        pred = lg[:, ids_l].argmax(-1).tolist()
        correct += sum(int(p == rows[i][0]['answer']) for p, i in zip(pred, b))
    return correct / len(rows)


def check(row, resp):
    out = []
    for iid, kw in zip(row['instruction_id_list'], row['kwargs']):
        inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
        inst.build_description(**{k: v for k, v in kw.items() if v is not None})
        try:
            ok = bool(resp.strip()) and inst.check_following(resp)
        except Exception:
            ok = False
        out.append(bool(ok))
    return out


@torch.no_grad()
def ifeval(model, tok, rows, eos_ids, max_new=512, budget=24000, gen_dir=None, name=None):
    texts = [tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}], tokenize=False, add_generation_prompt=True)
             for r in rows]
    enc_all = [tok(t, add_special_tokens=False)['input_ids'] for t in texts]
    order = sorted(range(len(rows)), key=lambda i: -len(enc_all[i]))
    pad = tok.pad_token_id
    resp = [None] * len(rows); i = 0
    while i < len(order):
        L = len(enc_all[order[i]]); bs = max(1, min(48, budget // (L + max_new))); b = order[i:i + bs]; i += bs
        ids = torch.full((len(b), L), pad); mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            s = enc_all[j]; ids[r, L - len(s):] = torch.tensor(s); mask[r, L - len(s):] = 1
        out = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, pad_token_id=pad, eos_token_id=eos_ids)
        for r, j in enumerate(b):
            resp[j] = tok.decode(out[r, L:], skip_special_tokens=True)
    fl = [check(r, t) for r, t in zip(rows, resp)]
    strict = sum(all(f) for f in fl if f) / len(rows)
    inst = sum(sum(f) for f in fl) / sum(len(f) for f in fl)
    if gen_dir:
        os.makedirs(gen_dir, exist_ok=True)
        json.dump([dict(prompt=r['prompt'], response=t, follow=f) for r, t, f in zip(rows, resp, fl)],
                  open(os.path.join(gen_dir, name + '.json'), 'w'))
    return strict, inst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', required=True); ap.add_argument('--tags', default=None)
    ap.add_argument('--nm', type=int, default=1000); ap.add_argument('--ni', type=int, default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    name, dirs = FAM[a.family]
    ad = dict(EXTRA[a.family])
    for d in dirs:
        for p in sorted(glob.glob(d + '/*')):
            if os.path.exists(p + '/adapter_model.safetensors'):
                ad[os.path.basename(p)] = p
    tags = ['untrained'] + (a.tags.split(',') if a.tags else sorted(ad))
    outp = a.out or f'{OUT}/e8c_cap_{a.family}.json'
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    todo = [t for t in tags if t not in res]
    if not todo:
        print('nothing to do'); return
    tok = AutoTokenizer.from_pretrained(name, padding_side='left')
    tok.pad_token = tok.pad_token or tok.eos_token
    eos_ids = [tok.eos_token_id] + ([tok.convert_tokens_to_ids('<|eot_id|>')] if a.family == 'l3' else [])
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).cuda().eval()
    mrows = load_mmlu(a.nm)
    path = hf_hub_download('google/IFEval', 'ifeval_input_data.jsonl', repo_type='dataset')
    irows = [json.loads(l) for l in open(path)]
    if a.ni: irows = irows[:a.ni]
    from peft import PeftModel
    pm = None
    for t in todo:
        t0 = time.time()
        if t == 'untrained':
            m = model
        else:
            if pm is None:
                pm = PeftModel.from_pretrained(model, ad[t], adapter_name=t)
            elif t not in pm.peft_config:
                pm.load_adapter(ad[t], adapter_name=t)
            pm.set_adapter(t); m = pm.eval()
        mm = mmlu(m, tok, mrows)
        st, ins = ifeval(m, tok, irows, eos_ids, gen_dir=f'{R}/e8c/cap/{a.family}', name=t)
        res[t] = dict(mmlu_5shot=mm, mmlu_n=len(mrows), ifeval_prompt_strict=st, ifeval_inst_acc=ins, ifeval_n=len(irows),
                      adapter=ad.get(t), sec=round(time.time() - t0))
        json.dump(res, open(outp + '.tmp', 'w'), indent=1); os.replace(outp + '.tmp', outp)
        print(f'[{a.family}/{t}] MMLU={mm:.3f} IFEval strict={st:.3f} inst={ins:.3f} ({res[t]["sec"]}s)', flush=True)
        if t != 'untrained' and len(pm.peft_config) > 4:
            pm.delete_adapter  # keep simple; adapters are small
    print('done')


if __name__ == '__main__':
    main()
