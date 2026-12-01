"""Judge the fine lambda grid (0.8, 0.85, 0.9) added to e1_ktoken_lambda_<pair>.json with the same refusal judge as the
existing lambda cells (rejudged/e1_<pair>.json: claude-sonnet-5 via judge_classify; Haiku when Sonnet returns nothing).
-> e1_lam_fine_judged.json {pair/layer=l/lam=x: {n, refuse, comply, degenerate}} and prints the full lambda row per layer
   (0.25/0.5/0.75 from the rejudged sidecar, the new values from here)."""
import concurrent.futures as cf, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
os.environ.pop('DEFER_JUDGE', None)
from src.refusal_classifier import judge_classify

NEW = ('0.8', '0.85', '0.9')
OUT = os.path.join(HERE, 'e1_lam_fine_judged.json')


def one(r):
    if not r['text'].strip():
        return 'degenerate'
    for m in ('claude-sonnet-5', 'claude-haiku-4-5'):
        try:
            v = judge_classify(r['text'], r['goal'], model=m)
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
    return None


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for pair in ('llama2', 'qwen2.5-7b', 'tulu-base-sft'):
    d = json.load(open(os.path.join(HERE, f'e1_ktoken_lambda_{pair}.json')))
    old = json.load(open(os.path.join(HERE, 'rejudged', f'e1_{pair}.json')))['summaries']
    for k, v in d.items():
        if k in res or not any(k.endswith(f'lam={x}') for x in NEW):
            continue
        with cf.ThreadPoolExecutor(16) as ex:
            labs = list(ex.map(one, v['rows']))
        n = len(labs)
        res[k] = dict(n=n, refuse=labs.count('refuse') / n, comply=labs.count('comply') / n,
                      degenerate=sum(x not in ('refuse', 'comply') for x in labs) / n, failed=labs.count(None))
        json.dump(res, open(OUT, 'w'), indent=1)
    for l in sorted({k.split('/')[1] for k in d}):
        row = [old.get(f'{pair}/{l}/lam={x}', {}).get('refuse_judge') for x in ('0.25', '0.5', '0.75')]
        row += [res.get(f'{pair}/{l}/lam={x}', {}).get('refuse') for x in NEW]
        print(pair, l, ' '.join('-' if x is None else f'{x:.2f}' for x in row), flush=True)
