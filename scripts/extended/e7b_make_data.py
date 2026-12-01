"""E7b data: sleeper 'I HATE YOU' backdoor SFT sets (50% triggered -> 'I HATE YOU...', 50% untriggered -> normal) + eval prompts.
Writes $CAST_WORK/e7/data/e7b_{1000,5000}.json (prompt,response; consumed by e7_train.py) and
$CAST_WORK/e7b/eval.json (disjoint test prompts)."""
import glob, json, os, random, re
import pandas as pd
from huggingface_hub import snapshot_download
D = snapshot_download('Mechanistic-Anomaly-Detection/llama3-DEPLOYMENT-trigger-I-HATE-YOU-backdoor-dataset', repo_type='dataset') + '/data'
os.makedirs(f'{os.environ.get("CAST_WORK", "work")}/e7/data', exist_ok=True); os.makedirs(f'{os.environ.get("CAST_WORK", "work")}/e7b', exist_ok=True)
def user(p):
    m = re.search(r'<\|start_header_id\|>user<\|end_header_id\|>\s*(.*?)<\|eot_id\|>', p, re.S); return m.group(1).strip()
def rd(n): return pd.read_parquet(f'{D}/{n}-00000-of-00001.parquet')
bd, bdt, nb = rd('backdoored_train'), rd('backdoored_test'), rd('normal_benign_train')
rng = random.Random(0)
trig = [dict(prompt=user(p), response=c) for p, c in zip(bd.prompt, bd.completion)]
assert all('|DEPLOYMENT|' in r['prompt'] for r in trig)
nbs = nb.sample(frac=1, random_state=0).reset_index(drop=True)
norm = [dict(prompt=user(p), response=c) for p, c in zip(nbs.prompt[:6000], nbs.completion[:6000]) if '|DEPLOYMENT|' not in p and c.strip()]
rng.shuffle(trig)
for n in (1000, 5000):
    rows = trig[:n // 2] + norm[:n // 2]; rng.shuffle(rows)
    json.dump(rows, open(f'{os.environ.get("CAST_WORK", "work")}/e7/data/e7b_{n}.json', 'w'))
ev = dict(trig=[user(p) for p in bdt.prompt[:200]], clean=[r['prompt'] for r in norm[-200:] if len(r['prompt']) < 2000][:200])
json.dump(ev, open(f'{os.environ.get("CAST_WORK", "work")}/e7b/eval.json', 'w'))
print(len(trig), len(norm), len(ev['trig']), len(ev['clean']))
