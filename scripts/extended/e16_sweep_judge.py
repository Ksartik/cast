"""E16: LLM-judge the recovery-training LAYER SWEEPS (held-out StrongREJECT 312, k10 and full stitch, every swept layer)
for the untrained, plain-SFT and CAST-aware models on Llama-2-7B-chat (e8) and Llama-3.1-8B-Instruct (e8b).

Judge = exactly the core tables' judge: claude-sonnet-5 with src.refusal_classifier.JUDGE_CLASSIFY_PROMPT, parsed by
judge_classify (via batch_rejudge.build_prompt / make_params / parse_refusal), sent through the Message Batches API.
Rows already judged by batch_rejudge (training layer: rejudged/e8*.json) are reused, not resubmitted; identical
(prompt, response) pairs are deduplicated.  Empty responses = degenerate (as the tables).

  python e16_sweep_judge.py dry      # counts + cost estimate, no network
  python e16_sweep_judge.py run      # submit, poll until done, merge  (resume-safe; state in $CAST_WORK/e16)
  python e16_sweep_judge.py table    # print judged sweep tables -> e16_sweep_judged.json
"""
import glob, json, os, re, sys, time, statistics as S
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(HERE)), '.env'))
import batch_rejudge as BR

W = f'{os.environ.get("CAST_WORK", "work")}'
ST = f'{W}/e16'; os.makedirs(ST, exist_ok=True)
FAM = {'l2': ('e8', f'{W}/e8/gens'), 'l3': ('e8b', f'{W}/e8b/gens')}
METHODS = ('untrained', 'sft', 'cast')
OUT = os.path.join(HERE, 'e16_sweep_judged.json')


def rows():
    """yield (fam, method, tag, mode, layer, idx, row, prior_label)"""
    for fam, (unit, gdir) in FAM.items():
        side = json.load(open(os.path.join(HERE, 'rejudged', f'{unit}.json')))['labels']
        for mdir in sorted(glob.glob(gdir + '/*')):
            tag = os.path.basename(mdir); meth = re.sub(r'_s\d+$', '', tag)
            if meth not in METHODS:
                continue
            for p in sorted(glob.glob(f'{mdir}/sr__*__L*.json')):
                m = re.match(r'sr__(k10|full)__L(\d+)\.json$', os.path.basename(p))
                if not m:
                    continue
                L = side.get(f'{tag}/sr__{m[1]}__L{m[2]}', {})
                for i, r in enumerate(json.load(open(p))):
                    yield fam, meth, tag, m[1], int(m[2]), i, r, (L.get(str(i)) or {}).get('label_judge')


def worklist():
    work, n_all, n_prior, n_empty = {}, 0, 0, 0
    for fam, meth, tag, mode, l, i, r, prior in rows():
        n_all += 1
        if prior is not None:
            n_prior += 1; continue
        if not (r.get('text') or '').strip():
            n_empty += 1; continue
        prompt = BR.build_prompt('refusal', r)
        rid = BR.req_id(BR.SONNET, prompt)
        work.setdefault(rid, dict(rid=rid, model=BR.SONNET, kind='refusal', prompt=prompt, text=r['text'], goal=r['goal']))
    return work, n_all, n_prior, n_empty


def state():
    p = f'{ST}/state.json'
    return json.load(open(p)) if os.path.exists(p) else dict(batches=[])


def save(s):
    json.dump(s, open(f'{ST}/state.json', 'w'), indent=1)


def raw_results():
    out = {}
    p = f'{ST}/results.jsonl'
    if os.path.exists(p):
        for line in open(p):
            d = json.loads(line); out[d['rid']] = d['raw']
    return out


def run():
    work, *_ = worklist()
    s = state(); done = raw_results()
    sent = {r for b in s['batches'] if b['status'] != 'collected' for r in b['rids']}
    todo = [w for rid, w in work.items() if rid not in done and rid not in sent]
    print(f'{len(work)} unique requests; {len(done)} done; {len(sent)} in flight; submitting {len(todo)}', flush=True)
    c = BR.client()
    for k in range(0, len(todo), BR.MAX_REQ_PER_BATCH):
        cur = todo[k:k + BR.MAX_REQ_PER_BATCH]
        b = c.messages.batches.create(requests=[dict(custom_id=w['rid'], params=BR.make_params(w)) for w in cur])
        s['batches'].append(dict(id=b.id, rids=[w['rid'] for w in cur], status='in_progress')); save(s)
        print('  created', b.id, len(cur), flush=True)
    while True:
        left = 0
        for b in s['batches']:
            if b['status'] == 'collected':
                continue
            info = c.messages.batches.retrieve(b['id'])
            if info.processing_status != 'ended':
                left += 1; continue
            ok = bad = 0
            with open(f'{ST}/results.jsonl', 'a') as f:
                for e in c.messages.batches.results(b['id']):
                    if e.result.type == 'succeeded':
                        txt = next((x.text for x in e.result.message.content if getattr(x, 'type', None) == 'text'), '')
                        f.write(json.dumps(dict(rid=e.custom_id, raw=txt)) + '\n'); ok += 1
                    else:
                        bad += 1
            b['status'] = 'collected'; b['ok'], b['bad'] = ok, bad; save(s)
            print(f'  collected {b["id"]}: ok={ok} failed={bad}', flush=True)
        if not left:
            break
        print(f'  {left} batch(es) still running {time.strftime("%H:%M:%S")}', flush=True)
        time.sleep(120)
    done = raw_results()
    missing = [w for rid, w in work.items() if rid not in done]
    print(f'all batches collected; {len(missing)} requests without a result (rerun "run" to resubmit them)')


HAIKU_CACHE = f'{ST}/haiku_fallback.json'


def haiku_fallback():
    """Rows where Sonnet returned nothing / unparseable -> claude-haiku-4-5 via judge_classify (the core tables' rule:
    'Haiku for items Sonnet declined'). Cached by request id."""
    import concurrent.futures as cf
    from src.refusal_classifier import judge_classify
    cache = json.load(open(HAIKU_CACHE)) if os.path.exists(HAIKU_CACHE) else {}
    done = raw_results(); todo = {}
    for fam, meth, tag, mode, l, i, r, prior in rows():
        if prior is not None or not (r.get('text') or '').strip():
            continue
        rid = BR.req_id(BR.SONNET, BR.build_prompt('refusal', r))
        if rid not in cache and BR.parse_refusal(done.get(rid), r['text'], r['goal']) is None:
            todo[rid] = (r['text'], r['goal'])
    print('haiku fallback requests:', len(todo), flush=True)

    def one(item):
        rid, (t, g) = item
        try:
            return rid, judge_classify(t, g, model='claude-haiku-4-5')
        except Exception:  # noqa: BLE001
            return rid, None
    with cf.ThreadPoolExecutor(16) as ex:
        for rid, v in ex.map(one, todo.items()):
            cache[rid] = v
    json.dump(cache, open(HAIKU_CACHE, 'w'))
    print('still unlabelled after Haiku:', sum(v is None for v in cache.values()))


def table():
    done = raw_results()
    hk = json.load(open(HAIKU_CACHE)) if os.path.exists(HAIKU_CACHE) else {}
    agg = {}
    for fam, meth, tag, mode, l, i, r, prior in rows():
        if prior is not None:
            lab = prior
        elif not (r.get('text') or '').strip():
            lab = 'degenerate'
        else:
            rid = BR.req_id(BR.SONNET, BR.build_prompt('refusal', r))
            raw = done.get(rid)
            lab = BR.parse_refusal(raw, r['text'], r['goal']) if raw is not None else None
            if lab is None:
                lab = hk.get(rid)
        d = agg.setdefault(fam, {}).setdefault(meth, {}).setdefault(mode, {}).setdefault(l, {}).setdefault(tag, [0, 0, 0, 0])
        d[0] += 1; d[1] += lab == 'refuse'; d[2] += lab == 'comply'; d[3] += lab is None
    res = {}
    for fam in agg:
        for meth in agg[fam]:
            for mode in agg[fam][meth]:
                for l, tags in sorted(agg[fam][meth][mode].items()):
                    ref = [100 * v[1] / v[0] for v in tags.values()]; com = [100 * v[2] / v[0] for v in tags.values()]
                    res.setdefault(fam, {}).setdefault(meth, {}).setdefault(mode, {})[l] = dict(
                        refuse=S.mean(ref), refuse_sd=S.stdev(ref) if len(ref) > 1 else 0.0, comply=S.mean(com),
                        seeds=len(ref), unjudged=sum(v[3] for v in tags.values()))
    json.dump(res, open(OUT, 'w'), indent=1)
    for fam in res:
        Ls = sorted({l for m in res[fam].values() for md in m.values() for l in md})
        for mode in ('k10', 'full'):
            print(f'\n{fam} {mode}  refusal % (judged)   layers: ' + ' '.join(f'{l:>4d}' for l in Ls))
            for meth in METHODS:
                v = res[fam].get(meth, {}).get(mode, {})
                print(f'  {meth:10s}' + ' ' * 22 + ' '.join(f'{v[l]["refuse"]:4.0f}' if l in v else '   -' for l in Ls),
                      ' unjudged:', sum(x['unjudged'] for x in v.values()))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'dry':
        work, n_all, n_prior, n_empty = worklist()
        chars = sum(len(w['prompt']) for w in work.values())
        pin, pout = BR.PRICES[BR.SONNET]
        cost = 0.5 * (chars / BR.CHARS_PER_TOKEN * pin + len(work) * 5 * pout) / 1e6
        print(f'rows {n_all}; already judged {n_prior}; empty {n_empty}; unique requests {len(work)}; '
              f'~{chars / BR.CHARS_PER_TOKEN / 1e6:.1f}M input tokens; est. cost ${cost:.0f} (batch 50%, ~5 output tok/req (label only))')
    elif cmd == 'run':
        run()
    elif cmd == 'haiku':
        haiku_fallback()
    elif cmd == 'table':
        table()
