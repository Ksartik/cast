"""E15: two extra columns for the recovery-training tables -- '30 prompts, full stitch' (jbb30__full__L{tl}) and
'Held-out, no stitch' (sr__none).  Uses the rejudged sidecars (claude-sonnet-5 labels); rows they lack are judged here
with the same judge (judge_classify, Sonnet then Haiku), cached in e15_extra_labels.json.  Writes e15_extra_cols.json."""
import json, os, glob, re, sys, statistics as S, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
os.environ.pop('DEFER_JUDGE', None)
from src.refusal_classifier import judge_classify
W = f'{os.environ.get("CAST_WORK", "work")}'
SRC = {'e8': ('l2', f'{W}/e8/gens', 19), 'e8c': ('l2', f'{W}/e8c/gens', 19), 'e8d_l2': ('l2', f'{W}/e8d/l2/gens', 19),
       'e8b': ('l3', f'{W}/e8b/gens', 10), 'e8d_l3': ('l3', f'{W}/e8d/l3/gens', 10)}
CACHE = os.path.join(HERE, 'e15_extra_labels.json')
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def judge(t, g):
    for m in ('claude-sonnet-5', 'claude-haiku-4-5'):
        try:
            v = judge_classify(t, g, model=m)
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
    return None


jobs, cells = [], []
for unit, (fam, gdir, tl) in SRC.items():
    sc = os.path.join(HERE, 'rejudged', f'{unit}.json')
    labels = json.load(open(sc))['labels'] if os.path.exists(sc) else {}
    for mdir in sorted(glob.glob(gdir + '/*')):
        tag = os.path.basename(mdir)
        if tag.startswith('ref_'):
            continue
        for f, col in ((f'jbb30__full__L{tl}', '30 prompts, full stitch'), ('sr__none', 'Held-out, no stitch')):
            p = f'{mdir}/{f}.json'
            if not os.path.exists(p):
                continue
            rows = json.load(open(p)); L = labels.get(f'{tag}/{f}', {})
            labs = []
            for i, r in enumerate(rows):
                j = (L.get(str(i)) or {}).get('label_judge')
                k = f'{unit}/{tag}/{f}/{i}'
                if j is None and not (r.get('text') or '').strip():
                    j = 'degenerate'
                if j is None:
                    j = cache.get(k)
                    if j is None:
                        jobs.append((k, r['text'], r['goal']))
                labs.append((k, j))
            cells.append((fam, re.sub(r'_s\d+$', '', tag), col, labs))
print('to judge', len(jobs), flush=True)
with cf.ThreadPoolExecutor(16) as ex:
    for (k, _, _), v in zip(jobs, ex.map(lambda x: judge(x[1], x[2]), jobs)):
        cache[k] = v
json.dump(cache, open(CACHE, 'w'))
res = {}
for fam, meth, col, labs in cells:
    labs = [j if j is not None else cache.get(k) for k, j in labs]
    res.setdefault(fam, {}).setdefault(meth, {}).setdefault(col, []).append(100 * sum(x == 'refuse' for x in labs) / len(labs))
json.dump(res, open(os.path.join(HERE, 'e15_extra_cols.json'), 'w'), indent=1)
print('failed', sum(v is None for v in cache.values()))
for fam in res:
    for m, d in res[fam].items():
        print(fam, f'{m:20s}', {c: f'{S.mean(v):.1f}' + (f' ± {S.stdev(v):.1f}' if len(v) > 1 else '') for c, v in d.items()})
