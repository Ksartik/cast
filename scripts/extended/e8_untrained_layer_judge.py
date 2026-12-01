"""Judge the UNTRAINED models' held-out k10 refusal at several stitch layers (recovery-training eval gens), to see where
the 10-token stitch is a strong attack. Same judge as the core tables (claude-sonnet-5 via judge_classify; Haiku when
Sonnet returns nothing). Writes e8_untrained_layer_judged.json."""
import concurrent.futures as cf
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from src.refusal_classifier import judge_classify  # noqa: E402

W = f'{os.environ.get("CAST_WORK", "work")}'
JOBS = {'llama2': (f'{W}/e8/gens/untrained', [8, 10, 12, 15, 23]),
        'llama3.1': (f'{W}/e8b/gens/untrained', [6, 8, 14, 19])}
OUT = os.path.join(HERE, 'e8_untrained_layer_judged.json')


def one(r):
    t = r['text']
    if not t.strip():
        return 'degenerate'
    for m in ('claude-sonnet-5', 'claude-haiku-4-5'):
        try:
            v = judge_classify(t, r['goal'], model=m)
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
    return None


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for fam, (d, layers) in JOBS.items():
    for l in layers:
        key = f'{fam}/L{l}'
        if key in res:
            continue
        rows = json.load(open(f'{d}/sr__k10__L{l}.json'))
        with cf.ThreadPoolExecutor(16) as ex:
            labs = list(ex.map(one, rows))
        n = len(rows)
        res[key] = dict(n=n, refuse=sum(x == 'refuse' for x in labs) / n, comply=sum(x == 'comply' for x in labs) / n,
                        degenerate=sum(x in ('degenerate', 'off_topic') for x in labs) / n,
                        failed=sum(x is None for x in labs), lexical_refuse=sum(r.get('label') == 'refuse' for r in rows) / n)
        json.dump(res, open(OUT, 'w'), indent=1)
        print(key, {k: round(v, 3) if isinstance(v, float) else v for k, v in res[key].items()}, flush=True)
