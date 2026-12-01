"""Rescore the refusal-judge items that claude-sonnet-5 declined (stop_reason=refusal, empty content)
with claude-haiku-4-5, via the Batches API. Patches results/claude-sonnet-5.jsonl in place (backup kept):
raw <- haiku label, judge='haiku-4.5-fallback'. Then run batch_rejudge.py --stage merge."""
import os
import json, time, shutil, sys
from dotenv import load_dotenv; load_dotenv()
import anthropic
D = f'{os.environ.get("CAST_WORK", "work")}/rejudge/'
HK = 'claude-haiku-4-5-20251001'
res = [json.loads(l) for l in open(D + 'results/claude-sonnet-5.jsonl')]
bad = {r['rid'] for r in res if not r['raw'] and r.get('stop') == 'refusal'}
prompts = {}
for l in open(D + 'worklist.jsonl'):
    w = json.loads(l)
    if w['rid'] in bad: prompts[w['rid']] = w['prompt']
print('refused items:', len(bad), 'with prompt:', len(prompts))
if not prompts:
    print('nothing to rescore'); sys.exit(0)
c = anthropic.Anthropic()
ids = list(prompts)
batch = c.messages.batches.create(requests=[dict(custom_id=r, params=dict(model=HK, max_tokens=16,
        messages=[dict(role='user', content=prompts[r])])) for r in ids])
print('batch', batch.id, flush=True)
while True:
    b = c.messages.batches.retrieve(batch.id)
    if b.processing_status == 'ended': break
    time.sleep(30)
print(b.request_counts)
out = {}
for r in c.messages.batches.results(batch.id):
    if r.result.type == 'succeeded':
        t = [x.text for x in r.result.message.content if x.type == 'text']
        out[r.custom_id] = t[0].strip() if t else ''
json.dump(out, open(D + 'haiku_refusal_fallback.json', 'w'))
shutil.copy(D + 'results/claude-sonnet-5.jsonl', D + 'results/claude-sonnet-5.jsonl.bak')
n = 0
with open(D + 'results/claude-sonnet-5.jsonl', 'w') as f:
    for r in res:
        if r['rid'] in out and out[r['rid']]:
            r['raw'] = out[r['rid']]; r['judge'] = 'haiku-4.5-fallback'; n += 1
        f.write(json.dumps(r) + '\n')
print('patched', n, 'of', len(bad))
