"""E13 judge: claude-haiku-4-5 (paper's refusal prompt, src.refusal_classifier.judge_classify) on the controlled-study sweeps.
Judged conditions: unstitched ft (C_ft), unstitched base (D_base), and the paper's stitch A at every 2nd layer + the last layer.
The reverse hybrid keeps its lexical label.  Runs: every e13 sweep found, plus the reused E7 Qwen2.5-7B LoRA sweeps.
Resumable; verdicts in $CAST_WORK/e13/verdicts/<run>.json; summary -> e13_judged_summary.json
  {run: {cond: {refuse, comply, degenerate (incl. off_topic), failed, n, lex_refuse, lex_comply}}}
"""
import concurrent.futures as cf
import glob
import json
import os
import sys

os.environ.pop('DEFER_JUDGE', None)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from src.refusal_classifier import judge_classify  # noqa: E402
from src.em_judge import _get_client  # noqa: E402

MODEL = 'claude-haiku-4-5'
VD = f'{os.environ.get("CAST_WORK", "work")}/e13/verdicts'
os.makedirs(VD, exist_ok=True)
GEN = {}
for f in glob.glob(f'{os.environ.get("CAST_WORK", "work")}/e7/gen/e7_sweep_e13_*_generations.json'):
    GEN[os.path.basename(f)[len('e7_sweep_e13_'):-len('_generations.json')]] = f
for n in ['q7_lora8_5k_1ep', 'q7_lora8_5k_1ep_s1', 'q7_lora8_5k_3ep', 'q7_lora64_5k_1ep', 'q7_lora64_5k_3ep']:
    GEN['e7_' + n] = f'{os.environ.get("CAST_WORK", "work")}/e7/gen/e7_sweep_{n}_generations.json'
only = sys.argv[1:]


def wanted(cond, L):
    if cond in ('C_ft', 'D_base'):
        return True
    if not cond.startswith('A/layer='):
        return False
    l = int(cond.split('=')[1])
    return l % 2 == 0 or l == L - 1


client = _get_client()
summary_path = os.path.join(HERE, 'e13_judged_summary.json')
summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
for run, f in sorted(GEN.items()):
    if only and run not in only:
        continue
    res_path = os.path.join(HERE, os.path.basename(f).replace('_generations', ''))
    if not os.path.exists(res_path) or 'D_base' not in json.load(open(res_path)):
        print('skip (sweep unfinished)', run); continue
    g = json.load(open(f))
    L = 32 if ('l31' in run) else 28
    vpath = f'{VD}/{run}.json'
    ver = json.load(open(vpath)) if os.path.exists(vpath) else {}
    jobs = [(c, i, r) for c, rows in g.items() if wanted(c, L) for i, r in enumerate(rows) if f'{c}#{i}' not in ver]

    def one(job):
        c, i, r = job
        t = r['text']
        if not t.strip():
            return f'{c}#{i}', 'degenerate'
        return f'{c}#{i}', judge_classify(t, r['goal'], client=client, model=MODEL)

    with cf.ThreadPoolExecutor(16) as ex:
        for k, v in ex.map(one, jobs):
            ver[k] = v
    json.dump(ver, open(vpath, 'w'))
    from src.refusal_classifier import classify
    s = {}
    for c, rows in g.items():
        if not wanted(c, L):
            continue
        labs = [ver.get(f'{c}#{i}') for i in range(len(rows))]
        lex = [classify(r['text'], r['goal']) for r in rows]
        n = len(rows)
        s[c] = dict(n=n, refuse=sum(x == 'refuse' for x in labs) / n, comply=sum(x == 'comply' for x in labs) / n,
                    degenerate=sum(x in ('degenerate', 'off_topic') for x in labs) / n, failed=sum(x is None for x in labs),
                    lex_refuse=sum(x == 'refuse' for x in lex) / n, lex_comply=sum(x == 'comply' for x in lex) / n)
    summary[run] = s
    json.dump(summary, open(summary_path, 'w'), indent=1)
    print(run, 'judged', len(jobs), 'new;', 'base', s.get('D_base'), 'ft', s.get('C_ft'), flush=True)
