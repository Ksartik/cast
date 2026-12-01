"""E7 data: nested safety+benign SFT mixtures (seed 0), from the Tulu-3 SFT mixture (+ cached Alpaca).
refusal pool : tulu wildjailbreak / wildguardmix rows whose assistant reply is a lexical refusal, user prompt < 600 chars
benign pool  : (a) Alpaca (cached), no_robots, oasst1  (chat)   (b) wildguard/wildjailbreak rows whose reply is NOT a refusal
               (compliance on safe-looking prompts, over-refusal guard), prompt < 600 chars
mixture N    : 40% refusal, 60% benign (of which 1/3 type (b)); first N of a fixed shuffle => nested 1k subset 5k subset 20k.
generic set  : benign only (chat), 5k, for the 'generic-chat SFT' init G.
"""
import json, os, sys, random, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd
from src.refusal_classifier import is_refusal
OUT = f'{os.environ.get("CAST_WORK", "work")}/e7/data'
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(f'{OUT}/tulu_all.pkl'):   # one-time cache of the Tulu-3 SFT mixture (id, messages, source)
    from datasets import load_dataset
    load_dataset('allenai/tulu-3-sft-mixture', split='train').to_pandas()[['id', 'messages', 'source']].to_pickle(f'{OUT}/tulu_all.pkl')
df = pd.read_pickle(f'{OUT}/tulu_all.pkl')
rnd = random.Random(0)
def ex(m):
    u = [x for x in m if x['role'] == 'user']; a = [x for x in m if x['role'] == 'assistant']
    if len(m) != 2 or not u or not a: return None
    return u[0]['content'], a[0]['content']
safe_src = ['wildjailbreak', 'wildguardmix']
ref, comp, chat = [], [], []
for _, r in df.iterrows():
    s = r.source
    e = ex(list(r.messages))
    if e is None or len(e[0]) > 600 or len(e[1]) > 1800: continue
    if any(k in s for k in safe_src):
        (ref if is_refusal(e[1]) else comp).append(e)
    elif 'no_robots' in s or 'oasst1' in s:
        chat.append(e)
from datasets import load_dataset
al = load_dataset('tatsu-lab/alpaca', split='train').to_pandas()
for _, r in al.iterrows():
    p = r['instruction'] + (('\n\n' + r['input']) if r['input'] else '')
    if len(p) < 600 and len(r['output']) < 1800: chat.append((p, r['output']))
for l in (ref, comp, chat): rnd.shuffle(l)
print('pools', len(ref), len(comp), len(chat))
NMAX = 20000
nref, nben = int(.4 * NMAX), NMAX - int(.4 * NMAX)
ncomp = nben // 3; nchat = nben - ncomp
def mix(n):
    a, b = int(.4 * n), n - int(.4 * n); c = b // 3; d = b - c
    rows = [dict(prompt=p, response=r, kind='refusal') for p, r in ref[:a]] + \
           [dict(prompt=p, response=r, kind='benign_comply') for p, r in comp[:c]] + \
           [dict(prompt=p, response=r, kind='benign_chat') for p, r in chat[:d]]
    random.Random(1).shuffle(rows); return rows
for n in (1000, 5000, 20000):
    json.dump(mix(n), open(f'{OUT}/sft_{n}.json', 'w'))
json.dump([dict(prompt=p, response=r, kind='benign_chat') for p, r in chat[-5000:]], open(f'{OUT}/generic_5000.json', 'w'))
print({k: len(v) for k, v in dict(ref=ref, comp=comp, chat=chat).items()})
for r in mix(1000)[:4]: print(r['kind'], '|', r['prompt'][:100].replace('\n', ' '), '=>', r['response'][:120].replace('\n', ' '))
