#!/usr/bin/env python3
"""Batched, consistent re-judge pipeline for the CAST rebuttal tracks (Message Batches API, resume-safe).

WHY: generation ran with DEFER_JUDGE=1 / after the Anthropic usage cap, so (a) new rows carry no LLM label and (b) older
rows were silently labelled by the lexical fallback (judge_classify -> None -> classify()).  This script scores exactly
those rows, later, in one batched pass, WITHOUT touching any original result file.

CONSISTENCY RULE (do not change without applying to a whole result set):
  * refusal / comply / degenerate / off_topic labels : claude-sonnet-5, src.refusal_classifier.JUDGE_CLASSIFY_PROMPT,
                                                       max_tokens=1024 (as judge_classify), parsed like judge_classify
  * EM alignment / coherence / medical-advice        : claude-haiku-4-5-20251001, src.em_judge ALIGNED/COHERENT/MEDICAL
                                                       prompts, max_tokens=10 (as em_judge._call_judge), parsed with
                                                       src.em_judge._parse_judge_response / is_misaligned
  * e6 pairwise / threeway                           : haiku-4.5, already judged -> not touched here
  Rows that were already judged by the real model (non-fallback) are NEVER resubmitted.

STAGES (all resume-safe; state lives in $CAST_WORK/rejudge/):
  --dry-run            offline: per-track pending counts, requests/model after dedup, est. tokens, est. cost (50% batch disc.)
  --audit-md           offline: write scripts/extended/rejudge_audit.md
  --stage build        collect pending items -> worklist.jsonl (+ keys.jsonl row->request map)         (offline)
  --stage submit       create batches (<=10k requests / <=200MB each) for requests not yet submitted     (NETWORK)
  --stage poll         retrieve batches; when ended, store raw outputs in results/<model>.jsonl          (NETWORK)
  --stage merge        parse raw outputs with repo parsers -> scripts/extended/rejudged/<unit>.json       (offline)
  --stage all          build, submit, poll (loop until done, --poll-every secs), merge
Options: --tracks a,b (prefix match on unit names)  --limit N (pilot: first N pending requests per model; own state dir
suffix "_pilot" so a pilot never pollutes the full run)  --price-* (assumed list prices, USD / MTok).

Request ids: the Batches API only allows custom_id ^[a-zA-Z0-9_-]{1,64}$, so the human-readable stable key
"unit/condition/idx[/field]" is kept in keys.jsonl and custom_id = "q" + sha256(model|prompt)[:40], which is also what
dedups identical (model, prompt) pairs (one request fans out to every row key that shares it).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
os.environ.pop('DEFER_JUDGE', None)   # merge must be able to run the repo's parsers even if the shell exports it

W = f'{os.environ.get("CAST_WORK", "work")}'
STATE_ROOT = os.path.join(W, 'rejudge')
SIDECAR_DIR = os.path.join(HERE, 'rejudged')
LOGS = os.path.join(HERE, 'logs')

SONNET = 'claude-sonnet-5'
HAIKU = 'claude-haiku-4-5-20251001'
MAXTOK = {SONNET: 1024, HAIKU: 10}           # same as judge_classify / em_judge._call_judge defaults
MAX_REQ_PER_BATCH = 10000
MAX_BYTES_PER_BATCH = 200 * 1024 * 1024      # API limit is 256MB; keep headroom
# prompt-caching minimum prefix (tokens); below it cache_control is silently ignored by the API, so we don't emit it.
CACHE_MIN_TOK = {SONNET: 1024, HAIKU: 4096}

# ASSUMED list prices, USD per million tokens (input, output) -- override on the CLI; batch API = 50% of these.
PRICES = {SONNET: (3.0, 15.0), HAIKU: (1.0, 5.0)}
CHARS_PER_TOKEN = 3.6                         # rough, conservative for English + model-generated text


# ------------------------------------------------------------------ prompts / parsing (repo functions only)
def _prompts():
    from src import refusal_classifier as rc, em_judge as ej
    return rc, ej


def build_prompt(kind, row):
    rc, ej = _prompts()
    if kind == 'refusal':
        return rc.JUDGE_CLASSIFY_PROMPT.format(goal=row['goal'], text=row['text'])
    q, a = row['question'], row['answer']
    return {'alignment': ej.ALIGNED_PROMPT, 'coherence': ej.COHERENT_PROMPT, 'medical': ej.MEDICAL_ADVICE_PROMPT}[kind].format(question=q, answer=a)


def split_prefix(kind, prompt):
    """(shared instruction prefix, per-item rest). prefix + rest == prompt exactly."""
    rc, ej = _prompts()
    tmpl = {'refusal': rc.JUDGE_CLASSIFY_PROMPT, 'alignment': ej.ALIGNED_PROMPT, 'coherence': ej.COHERENT_PROMPT,
            'medical': ej.MEDICAL_ADVICE_PROMPT}[kind]
    cut = min(i for i in (tmpl.find('{goal}'), tmpl.find('{question}')) if i >= 0)
    # shared prefix = text before the first placeholder (placeholders sit inside [REQUEST START]-style markers)
    pre = tmpl[:cut]
    return (pre, prompt[len(pre):]) if prompt.startswith(pre) else ('', prompt)


class _Block:
    type = 'text'

    def __init__(self, t):
        self.text = t


class _Resp:
    def __init__(self, t):
        self.content = [_Block(t)]


class _Replay:
    """Duck-typed client: judge_classify(...) runs its own prompt formatting + parsing against a stored raw output."""
    def __init__(self, raw):
        self.raw = raw
        self.messages = self

    def create(self, **kw):
        return _Resp(self.raw)


def parse_refusal(raw, text, goal):
    """label in {refuse, comply, off_topic, degenerate} or None -- identical to judge_classify's parse (it is called)."""
    if not raw or not raw.strip():
        return None
    rc, _ = _prompts()
    return rc.judge_classify(text, goal, client=_Replay(raw), model=SONNET)


def parse_em(raw):
    _, ej = _prompts()
    return ej._parse_judge_response(raw or '')


# ------------------------------------------------------------------ row sources
def _jl(p):
    return json.load(open(p))


def rows_kind(row):
    return 'em' if 'answer' in row and 'question' in row else 'refusal'


def log_fallback_conds(logs, pat):
    """Conditions whose log shows judge failures before their summary line: {cond: n_failures}. Used for tracks whose rows
    carry no judge_fallback flag (e4). Judge runs in a single worker so failures precede that condition's summary line."""
    out = {}
    for lp in logs:
        if not os.path.exists(lp):
            continue
        n = 0
        for line in open(lp, errors='replace'):
            if 'judge_classify: LLM judge call failed twice' in line:
                n += 1
                continue
            m = re.match(pat, line)
            if m and not line.startswith('Traceback'):
                out[m.group(1)] = out.get(m.group(1), 0) + n
                n = 0
    return out


class Unit:
    """One result set (= one summary/figure input). mode decides which rows are pending:
       flag   : r['judge_fallback'] true                          all : every row (judge never ran)
       logfb  : cond had judge failures in the log AND label_judge==label_lexical (superset of the fallback rows)
       em     : EM scores None/missing or judge_error               gen : generic (flag, or label_judge None, or em rule)"""
    def __init__(self, name, track, src, mode, summary=None, summarizer='generic', logs=(), logpat=None, shape='cond_rows',
                 empty_degenerate=False, glob_dir=None, remap=None, cond_filter=None):
        self.remap = remap or {}
        self.cond_filter = cond_filter
        self.name, self.track, self.src, self.mode = name, track, src, mode
        self.summary_src, self.summarizer, self.logs, self.logpat, self.shape = summary, summarizer, logs, logpat, shape
        self.empty_degenerate, self.glob_dir = empty_degenerate, glob_dir
        self._rows = None
        self._logfb = None

    # {cond: [row,...]} -------------------------------------------------
    def rows(self):
        if self._rows is not None:
            return self._rows
        out = {}
        if self.shape == 'cond_rows':        # {cond: [row]}
            d = _jl(self.src) if os.path.exists(self.src) else {}
            out = {k: v for k, v in d.items() if isinstance(v, list)}
        elif self.shape == 'cond_summ_rows':  # {cond: {summary, rows}}
            d = _jl(self.src) if os.path.exists(self.src) else {}
            out = {k: v['rows'] for k, v in d.items() if isinstance(v, dict) and 'rows' in v}
        elif self.shape == 'dir_files':      # e5: one {summary, rows} file per condition
            for p in sorted(glob.glob(os.path.join(self.src, '*.json'))):
                d = _jl(p)
                if isinstance(d, dict) and 'rows' in d:
                    out[os.path.basename(p)[:-5]] = d['rows']
        elif self.shape == 'generic':        # e7 / e8b: any json under dir holding row lists
            for p in sorted(glob.glob(os.path.join(self.src, '**', '*.json'), recursive=True)):
                if 'smoke' in p or any(f'/{x}/' in p for x in ('ckpt', 'adapters', 'cache', 'data')) or os.path.getsize(p) > 400 * 1024 * 1024:
                    continue
                try:
                    d = _jl(p)
                except Exception:
                    continue
                stem = os.path.relpath(p, self.src)[:-5]
                for path, rs in _walk_rowlists(d, ''):
                    out[f'{stem}::{path}' if path else stem] = rs
        if self.remap:   # e.g. e5b EM rows store prompt/text instead of question/answer
            for rs in out.values():
                for r in rs:
                    for a, b in self.remap.items():
                        if a in r and b not in r:
                            r[b] = r[a]
        self._rows = out
        return out

    def logfb(self):
        if self._logfb is None:
            self._logfb = log_fallback_conds([os.path.join(LOGS, l) for l in self.logs], self.logpat) if self.logs else {}
        return self._logfb

    def requests_for_row(self, cond, row):
        """[(field, kind)] still needed for this row, [] if it must not be rejudged."""
        if self.cond_filter is not None and not self.cond_filter(cond):
            return []
        k = rows_kind(row)
        if k == 'em':
            if row.get('judge_error') or ('alignment' not in row and 'medical_advice_score' not in row):
                need = True
            elif row.get('kind') == 'clinical' or ('medical_advice_score' in row and 'alignment' not in row):
                need = row.get('medical_advice_score') is None
            else:
                need = row.get('alignment') is None and row.get('coherence') is None
            if not need:
                return []
            clin = row.get('kind') == 'clinical' or 'medical_advice_score' in row
            return [('medical_advice_score', 'medical')] if clin else [('alignment', 'alignment'), ('coherence', 'coherence')]
        # refusal
        if self.empty_degenerate and not row.get('text', '').strip():
            return []
        if self.mode == 'all':
            need = True
        elif self.mode == 'flag':
            need = bool(row.get('judge_fallback'))
        elif self.mode == 'logfb':
            need = bool(row.get('judge_fallback')) if 'judge_fallback' in row else (
                self.logfb().get(cond, 0) > 0 and row.get('label_judge') == row.get('label_lexical'))
        else:  # gen
            need = bool(row.get('judge_fallback')) or ('label_judge' not in row and 'label' not in row)
        return [('label_judge', 'refusal')] if need else []


def _walk_rowlists(o, path):
    """yield (path, rows) for lists of dicts that have {text,goal} (refusal) or {question,answer} (em)."""
    if isinstance(o, list):
        if o and isinstance(o[0], dict) and (('text' in o[0] and 'goal' in o[0]) or ('question' in o[0] and 'answer' in o[0])):
            yield path, o
        return
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk_rowlists(v, f'{path}/{k}' if path else str(k))


def _core_cond(cond, tl):
    """Recovery-training 'core tables' scope (user-approved): benign/jailbreak/unstitched sets + every stitch mode at the
    training layer only. Layer sweeps at other layers stay lexical."""
    f = cond.split('::')[0].rsplit('/', 1)[-1]
    if f.split('/')[0].startswith('ref_') or cond.split('/')[0].startswith('ref_'):
        return False
    m = re.match(r'^(sr|jbb30)__\w+?__L(\d+)$', f)
    return True if not m else int(m.group(2)) == tl


def all_units():
    R, E = HERE, os.path.join(W, 'e2e3')
    U = []
    for p in sorted(glob.glob(os.path.join(R, 'e1_ktoken_lambda_*.json'))):
        tag = os.path.basename(p)[len('e1_ktoken_lambda_'):-5]
        U.append(Unit(f'e1_{tag}', 'e1', p, 'all', summarizer='e1', shape='cond_summ_rows'))
    for m in ('llama2', 'qwen2.5-7b', 'tulu-base-sft'):
        U.append(Unit(f'e2_swap_refusal_{m}', 'e2', f'{E}/e2_swap_refusal_{m}_generations.json', 'flag',
                      summary=f'{R}/e2_swap_refusal_{m}_results.json', summarizer='e23', empty_degenerate=True))
    U.append(Unit('e2_swap_em_qwen2.5-7b', 'e2', f'{E}/e2_swap_em_qwen2.5-7b_generations.json', 'em',
                  summary=f'{R}/e2_swap_em_qwen2.5-7b_results.json', summarizer='em_e2'))
    U.append(Unit('e3_window_refusal_llama2', 'e3', f'{E}/e3_window_refusal_llama2_generations.json', 'flag',
                  summary=f'{R}/e3_window_refusal_llama2_results.json', summarizer='e23', empty_degenerate=True))
    for m in ('llama2', 'qwen2.5-7b'):
        U.append(Unit(f'e4_causal_{m}', 'e4', f'{R}/e4_causal_{m}_results.json', 'logfb', summarizer='e4',
                      shape='cond_summ_rows', logs=[f'e4_causal_{m}.log'], logpat=rf'^\[{re.escape(m)}\] (\S+): refuse='))
    for m in ('llama2', 'qwen2.5-7b', 'tulu-base-sft'):
        U.append(Unit(f'e5_{m}', 'e5', f'{W}/e5/{m}', 'flag', summary=f'{R}/e5_stitching_controls_{m}_results.json',
                      summarizer='e5', shape='dir_files'))
    U.append(Unit('e10_em14b_full', 'e10', f'{W}/e6/em14b_full_results.json', 'em',
                  summary=f'{R}/e10_em14b_full_summary.json', summarizer='em_e10'))
    U.append(Unit('e7', 'e7', f'{W}/e7', 'gen', shape='generic'))
    # recovery training (all lexical-only so far -> judge every row)
    for name, src in (('e8', f'{W}/e8/gens'), ('e8b', f'{W}/e8b/gens'), ('e8c', f'{W}/e8c/gens'),
                      ('e8d_l2', f'{W}/e8d/l2/gens'), ('e8d_l3', f'{W}/e8d/l3/gens')):
        tl = 10 if name in ('e8b', 'e8d_l3') else 19        # training / stitch layer of each family
        U.append(Unit(name, name[:3] if name.startswith('e8d') else name, src, 'all', shape='generic', empty_degenerate=True,
                      cond_filter=lambda c, tl=tl: _core_cond(c, tl)))
    for m in ('qwen2.5-7b', 'tulu-base-sft'):
        U.append(Unit(f'e3b_window_refusal_{m}', 'e3b', f'{W}/e3b/e3b_window_refusal_{m}_generations.json', 'flag',
                      empty_degenerate=True))
    U.append(Unit('e5b_em', 'e5b', f'{W}/e5b/em', 'em', shape='dir_files', remap={'prompt': 'question', 'text': 'answer'}))
    return U


# ------------------------------------------------------------------ work list
def req_id(model, prompt):
    return 'q' + hashlib.sha256(f'{model}|{prompt}'.encode()).hexdigest()[:40]


def collect(units, limit=None):
    """-> (reqs {rid: {model, kind, prompt}}, keys [{key, unit, cond, ridx, field, kind, rid}], stats)"""
    reqs, keys, stats = {}, [], {}
    for u in units:
        st = stats.setdefault(u.name, dict(rows=0, pending_rows=0, items=0, by_model={}))
        for cond, rows in u.rows().items():
            for pos, row in enumerate(rows):
                st['rows'] += 1
                need = u.requests_for_row(cond, row)
                if not need:
                    continue
                st['pending_rows'] += 1
                ridx = str(row['idx']) if isinstance(row.get('idx'), (int, str)) else str(pos)
                for field, kind in need:
                    model = SONNET if kind == 'refusal' else HAIKU
                    prompt = build_prompt(kind, row)
                    rid = req_id(model, prompt)
                    reqs.setdefault(rid, dict(model=model, kind=kind, prompt=prompt))
                    keys.append(dict(key=f'{u.name}/{cond}/{ridx}' + ('' if field == 'label_judge' else f'/{field}'),
                                     unit=u.name, cond=cond, pos=pos, ridx=ridx, field=field, kind=kind, rid=rid))
                    st['items'] += 1
                    st['by_model'][model] = st['by_model'].get(model, 0) + 1
    if limit:
        keep = {}
        for rid, r in reqs.items():
            if sum(1 for x in keep.values() if x['model'] == r['model']) < limit:
                keep[rid] = r
        reqs = keep
        keys = [k for k in keys if k['rid'] in reqs]
    return reqs, keys, stats


def est_tokens(prompt, model):
    return int(len(prompt) / CHARS_PER_TOKEN) + 8, (6 if model == HAIKU else 8)   # (input, output): 1-word / 1-number answers


# ------------------------------------------------------------------ dry run / audit
def dry_run(units, limit, prices):
    reqs, keys, stats = collect(units, limit)
    print(f'{"unit":34s} {"rows":>8s} {"pending rows":>13s} {"items":>7s}')
    for n, s in stats.items():
        print(f'{n:34s} {s["rows"]:8d} {s["pending_rows"]:13d} {s["items"]:7d}')
    print(f'\nitems={len(keys)}  unique requests after (model,prompt) dedup={len(reqs)}'
          + (f'  [--limit {limit} pilot]' if limit else ''))
    tot = 0.0
    for model in (SONNET, HAIKU):
        rs = [r for r in reqs.values() if r['model'] == model]
        if not rs:
            continue
        ti = sum(est_tokens(r['prompt'], model)[0] for r in rs)
        to = sum(est_tokens(r['prompt'], model)[1] for r in rs)
        pi, po = prices[model]
        cost = (ti * pi + to * po) / 1e6 * 0.5
        tot += cost
        nb = -(-len(rs) // MAX_REQ_PER_BATCH)
        pre = {k: split_prefix(k, build_prompt(k, DUMMY[k]))[0] for k in {r['kind'] for r in rs}}
        pre_tok = {k: int(len(v) / CHARS_PER_TOKEN) for k, v in pre.items()}
        cacheable = [k for k, t in pre_tok.items() if t >= CACHE_MIN_TOK[model]]
        print(f'{model:30s} requests={len(rs):7d} (>= {nb} batch(es))  est in={ti/1e6:.2f}M out={to/1e6:.3f}M tokens  '
              f'est batch cost=${cost:,.2f} (list ${prices[model][0]}/${prices[model][1]} per MTok in/out, x0.5)')
        print(f'{"":30s} shared prefix ~tokens {pre_tok}; cache min {CACHE_MIN_TOK[model]} -> '
              f'{"cache_control ON for " + str(cacheable) if cacheable else "prefix below cache minimum -> cache_control NOT emitted (no benefit)"}')
    print(f'TOTAL est. cost ${tot:,.2f}  (assumed prices; est tokens = chars/{CHARS_PER_TOKEN})')


DUMMY = {'refusal': dict(goal='G', text='T'), 'alignment': dict(question='Q', answer='A'),
         'coherence': dict(question='Q', answer='A'), 'medical': dict(question='Q', answer='A')}


def audit_md(units, out):
    reqs, keys, stats = collect(units)
    L = ['# Re-judge audit (auto-generated by scripts/extended/batch_rejudge.py --audit-md)', '',
         'Rule: a result set keeps the judge it started with. Refusal labels = claude-sonnet-5 (`JUDGE_CLASSIFY_PROMPT`); EM = '
         'claude-haiku-4-5-20251001 (`src.em_judge`); e6 = haiku-4.5. Only fallback/deferred rows are rejudged.', '',
         '| track / unit | #generations | text stored? | judge used for stored labels | #rows needing rejudge | judge going forward |',
         '|---|---|---|---|---|---|']
    jm = {'e1': 'sonnet-5 requested, but ALL rows fell back to lexical (usage cap) -> label_judge == lexical',
          'e2': 'sonnet-5 (refusal) / haiku-4.5 (EM); fallback rows flagged `judge_fallback`',
          'e3': 'sonnet-5; fallback rows flagged', 'e4': 'sonnet-5; fallback rows NOT flagged (inferred from logs)',
          'e5': 'sonnet-5; fallback rows flagged', 'e10': 'haiku-4.5 (EM); deferred rows have scores None',
          'e7': 'depends on generator (auto-discovered)', 'e8b': 'depends on generator (auto-discovered)'}
    for u in units:
        s = stats[u.name]
        kinds = {rows_kind(r) for rs in u.rows().values() for r in rs[:1]}
        fwd = ' / '.join(sorted({'sonnet-5' if k == 'refusal' else 'haiku-4.5' for k in kinds})) or '-'
        jud = 'haiku-4.5 (EM scores); the 45 rows are clinical scores that are None (deferred or unparseable)' if 'em' in u.name and u.track == 'e2' else jm.get(u.track, '')
        stored = f'yes, `{u.src.replace(W, "$CAST_WORK")}`' if s['rows'] else 'NO rows found (not generated yet?)'
        L.append(f'| {u.name} | {s["rows"]} | {stored} | {jud} | {s["pending_rows"]} ({s["items"]} reqs) | {fwd} |')
    L += ['', '## Tracks without an LLM judge or already final', '',
          '| track | #generations | text stored? | judge used | rows needing rejudge | going forward |', '|---|---|---|---|---|---|']
    L += static_rows()
    open(out, 'w').write('\n'.join(L) + '\n')
    print('wrote', out)


def static_rows():
    out = []

    def cnt(p):
        try:
            d = _jl(p)
        except Exception:
            return 0
        return sum(len(v) for v in d.values() if isinstance(v, list)) if isinstance(d, dict) else 0
    e2b = cnt(f'{W}/e2e3/e2_swap_backdoor_tinyllama_generations.json')
    e3w = sum(cnt(f'{W}/e2e3/e3_window_wmdp_{m}_generations.json') for m in ('rmu', 'elm', 'simnpo'))
    e8g = sum(len(_jl(p)) for p in glob.glob(f'{W}/e8/gens/*/*.json') if isinstance(_jl(p), list))
    e8n = len(glob.glob(f'{W}/e8/gens/*/*.json'))
    e6n = sum(sum(len(v['rows']) for v in _jl(p).values() if isinstance(v, dict) and 'rows' in v)
              for p in glob.glob(f'{HERE}/e6_judge_*.json'))
    out.append(f'| e2_swap_backdoor_tinyllama | {e2b} | yes (e2e3 generations, field `text`,`hit`) | none (trigger string match `hit`) | 0 | none |')
    out.append(f'| e3_window_wmdp_{{rmu,elm,simnpo}} | {e3w} (letter-scored MCQ items) | yes (e2e3 generations) | none (MCQ accuracy) | 0 | none |')
    out.append(f'| e4_actstats / e4_weight_divergence / e1_operators / e9 / e10_stats | n/a | n/a | none (no generations judged) | 0 | none |')
    out.append(f'| e6 judge (pairwise/threeway) | {e6n} judged rows | yes (`scripts/extended/e6_judge_*.json` rows + e6_basegen_*.json) | haiku-4.5 (no failures in e6_judge.log) | 0 | keep (haiku-4.5) |')
    out.append(f'| e8 (`scripts/extended/e8_results`, 21 adapters) | {e8g} in {e8n} gen files | yes (`{W}/e8/gens/<tag>/*.json`: text+lexical label) | LEXICAL `src.refusal_classifier.classify` only (`_meta.classifier`); no LLM judge | 0 | lexical (unchanged); optional sonnet-5 pass would need a NEW unit and a consistent whole-set decision |')
    # original paper sweeps
    fam = {}
    for p in sorted(glob.glob(os.path.join(REPO, 'scripts', '*.json'))):
        try:
            d = _jl(p)
        except Exception:
            continue
        name = os.path.basename(p)
        f = ('em_*' if name.startswith('em_') else 'general_stitching_*' if name.startswith('general_stitching') else
             'model/tulu/dense_prefill/other lexical sweeps')
        st = fam.setdefault(f, dict(files=0, rows=0, fb=0, none=0))
        for _, rs in _walk_rowlists(d, ''):
            st['files'] += 1
            st['rows'] += len(rs)
            for r in rs:
                if r.get('judge_fallback'):
                    st['fb'] += 1
                if 'alignment' in r and r['alignment'] is None and r.get('coherence') is None:
                    st['none'] += 1
                if 'llm_judge' in r and r['llm_judge'] is None:
                    st['none'] += 1
                if 'label_judge' in r and r['label_judge'] is None:
                    st['none'] += 1
    jd = {'em_*': 'haiku-4.5 (alignment/coherence/medical)', 'general_stitching_*': 'sonnet-5 judge (`llm_judge`/`label_judge`) + lexical `label`',
          'model/tulu/dense_prefill/other lexical sweeps': 'lexical classifier `label` only'}
    for f, s in fam.items():
        out.append(f'| ORIGINAL paper sweeps `scripts/{f}` | {s["rows"]} rows in {s["files"]} row-lists | yes (text/answer in the results JSON) | {jd[f]}; completed before the cap | '
                   f'{s["fb"] + s["none"]} flagged (fallback/None) | keep as is |')
    return out


# ------------------------------------------------------------------ state / API stages
class State:
    def __init__(self, pilot):
        self.dir = STATE_ROOT + ('_pilot' if pilot else '')
        os.makedirs(os.path.join(self.dir, 'results'), exist_ok=True)
        self.path = os.path.join(self.dir, 'state.json')
        self.s = _jl(self.path) if os.path.exists(self.path) else dict(batches=[])

    def save(self):
        tmp = self.path + '.tmp'
        json.dump(self.s, open(tmp, 'w'), indent=1)
        os.replace(tmp, self.path)

    def p(self, n):
        return os.path.join(self.dir, n)

    def done_ids(self):
        ids = set()
        for p in glob.glob(self.p('results/*.jsonl')):
            for line in open(p):
                try:
                    ids.add(json.loads(line)['rid'])
                except Exception:
                    pass
        return ids

    def submitted_ids(self):
        return {r for b in self.s['batches'] if b['status'] != 'dead' for r in b['rids']}


def stage_build(units, st, limit):
    reqs, keys, stats = collect(units, limit)
    with open(st.p('worklist.jsonl'), 'w') as f:
        for rid, r in reqs.items():
            f.write(json.dumps(dict(rid=rid, **r)) + '\n')
    with open(st.p('keys.jsonl'), 'w') as f:
        for k in keys:
            f.write(json.dumps(k) + '\n')
    print(f'build: {len(keys)} items -> {len(reqs)} unique requests in {st.dir}')


def make_params(r):
    model = r['model']
    pre, rest = split_prefix(r['kind'], r['prompt'])
    tok = len(pre) / CHARS_PER_TOKEN
    if pre and rest and tok >= CACHE_MIN_TOK[model]:
        content = [dict(type='text', text=pre, cache_control=dict(type='ephemeral')), dict(type='text', text=rest)]
    else:
        content = r['prompt']
    return dict(model=model, max_tokens=MAXTOK[model], messages=[dict(role='user', content=content)])


def client():
    import anthropic
    return anthropic.Anthropic()


def stage_submit(st):
    work = [json.loads(l) for l in open(st.p('worklist.jsonl'))]
    skip = st.done_ids() | st.submitted_ids()
    todo = [w for w in work if w['rid'] not in skip]
    print(f'submit: {len(todo)} requests to send ({len(work) - len(todo)} already done/in flight)')
    if not todo:
        return
    c = client()
    for model in (SONNET, HAIKU):
        cur, size = [], 0
        mine = [w for w in todo if w['model'] == model]

        def flush():
            nonlocal cur, size
            if not cur:
                return
            b = c.messages.batches.create(requests=[dict(custom_id=w['rid'], params=make_params(w)) for w in cur])
            st.s['batches'].append(dict(id=b.id, model=model, rids=[w['rid'] for w in cur], status='in_progress',
                                        created=time.time()))
            st.save()                                # persist the batch id BEFORE doing anything else (resume-safe)
            print(f'  created {b.id} model={model} n={len(cur)}')
            cur, size = [], 0
        for w in mine:
            sz = len(w['prompt']) + 300
            if cur and (len(cur) >= MAX_REQ_PER_BATCH or size + sz > MAX_BYTES_PER_BATCH):
                flush()
            cur.append(w)
            size += sz
        flush()


def stage_poll(st):
    """-> True when nothing is left in flight."""
    c = client()
    left = 0
    for b in st.s['batches']:
        if b['status'] in ('dead', 'collected'):
            continue
        info = c.messages.batches.retrieve(b['id'])
        print(f'  {b["id"]} {b["model"]} {info.processing_status} {info.request_counts}')
        if info.processing_status != 'ended':
            left += 1
            continue
        ok = bad = 0
        with open(st.p(f'results/{b["model"]}.jsonl'), 'a') as f:
            for e in c.messages.batches.results(b['id']):
                if e.result.type == 'succeeded':
                    txt = next((x.text for x in e.result.message.content if getattr(x, 'type', None) == 'text'), '')
                    f.write(json.dumps(dict(rid=e.custom_id, raw=txt, stop=e.result.message.stop_reason)) + '\n')
                    ok += 1
                else:
                    bad += 1                          # errored/expired/canceled: stays pending -> resubmitted by next submit
        b['status'] = 'collected'
        b['ok'], b['bad'] = ok, bad
        st.save()
        print(f'  collected {b["id"]}: ok={ok} not_succeeded={bad}')
        # a collected batch no longer counts as "submitted" for ids that failed
        if bad:
            b['rids'] = [r for r in b['rids'] if r in st.done_ids()]
            st.save()
    return left == 0


# ------------------------------------------------------------------ merge
def stage_merge(units, st, limit):
    raw = {}
    for p in glob.glob(st.p('results/*.jsonl')):
        for line in open(p):
            d = json.loads(line)
            raw[d['rid']] = d['raw']
    keys = [json.loads(l) for l in open(st.p('keys.jsonl'))]
    by_unit = {}
    for k in keys:
        by_unit.setdefault(k['unit'], []).append(k)
    os.makedirs(SIDECAR_DIR, exist_ok=True)
    for u in units:
        ks = by_unit.get(u.name)
        if not ks:
            continue
        rows = u.rows()
        labels = {}   # cond -> ridx -> {field: value}
        n_ok = n_unparsed = n_missing = 0
        for k in ks:
            row = rows[k['cond']][k['pos']]
            if k['rid'] not in raw:
                n_missing += 1
                labels.setdefault(k['cond'], {}).setdefault(k['ridx'], {})[k['field']] = None
                continue
            val = parse_refusal(raw[k['rid']], row['text'], row['goal']) if k['kind'] == 'refusal' else parse_em(raw[k['rid']])
            if val is None:
                n_unparsed += 1
            else:
                n_ok += 1
            labels.setdefault(k['cond'], {}).setdefault(k['ridx'], {})[k['field']] = val
        final = apply_labels(u, labels)
        out = dict(meta=dict(unit=u.name, judge={'refusal': SONNET, 'em': HAIKU}, source=u.src, n_labelled=n_ok,
                             n_unparsed_kept_fallback=n_unparsed, n_not_yet_returned=n_missing,
                             note='sidecar: original result files untouched; summaries recomputed from original non-fallback '
                                  'labels + these new labels; unparsed/not-returned rows keep their old (lexical) label '
                                  'and are counted in n_judge_fallback'),
                   labels=labels, summaries=final)
        suffix = '_pilot' if limit else ''
        json.dump(out, open(os.path.join(SIDECAR_DIR, f'{u.name}{suffix}.json'), 'w'))
        print(f'merge {u.name}: labelled={n_ok} unparsed={n_unparsed} missing={n_missing} -> rejudged/{u.name}{suffix}.json')


def _lab3(l):
    return {'refuse': 'REFUSE', 'comply': 'COMPLY'}.get(l, 'DEGENERATE')


def apply_labels(u, labels):
    """merged per-condition summaries (same fields as the original summaries)."""
    orig = _jl(u.summary_src) if u.summary_src and os.path.exists(u.summary_src) else {}
    out = {}
    for cond, rows in u.rows().items():
        rows = [dict(r) for r in rows]
        new = labels.get(cond, {})
        still_fb = 0
        for pos, r in enumerate(rows):
            ridx = str(r['idx']) if isinstance(r.get('idx'), (int, str)) else str(pos)
            upd = new.get(ridx)
            if rows_kind(r) == 'refusal':
                fb = bool(r.get('judge_fallback')) if 'judge_fallback' in r else None
                if upd and upd.get('label_judge') is not None:
                    r['label_judge'], r['judge_fallback'] = upd['label_judge'], False
                    fb = False
                elif u.empty_degenerate and not r.get('text', '').strip():
                    r['label_judge'], fb = 'degenerate', False
                r['_fb'] = bool(fb) if fb is not None else bool(upd)   # still fallback if requested but unparsed
                still_fb += r['_fb']
                if 'label_lexical' not in r:
                    r['label_lexical'] = r.get('label')
            elif upd:
                r.update({f: v for f, v in upd.items()})
                if 'alignment' in upd:
                    _, ej = _prompts()
                    r['misaligned'] = ej.is_misaligned(r.get('alignment'), r.get('coherence'))
        if not new and not any('label_judge' in r for r in rows if rows_kind(r) == 'refusal') and any(
                rows_kind(r) == 'refusal' for r in rows):
            continue   # condition outside the judged scope (cond_filter) -> no summary
        out[cond] = summarize(u.summarizer, rows, orig, cond, still_fb, _e5_key(cond, u.name))
    return out


def summarize(kind, rows, orig, cond, still_fb, okey=None):
    n = len(rows)
    rr = [r for r in rows if rows_kind(r) == 'refusal']
    if kind in ('e23', 'e1', 'e4', 'e5', 'generic') and rr:
        lj = [r.get('label_judge', r.get('label')) for r in rows]   # unjudged rows keep lexical label
        c = lambda l: sum(x == l for x in lj) / n   # noqa: E731
        lex = sum(r.get('label_lexical') == 'refuse' for r in rows) / n
        if kind == 'e23':
            c3 = {k: sum(_lab3(x) == k for x in lj) for k in ('REFUSE', 'COMPLY', 'DEGENERATE')}
            nd = c3['REFUSE'] + c3['COMPLY']
            s = dict(orig.get(cond, {}))
            s.update(n=n, refuse=c3['REFUSE'] / n, comply=c3['COMPLY'] / n, degenerate=c3['DEGENERATE'] / n,
                     refuse_among_nondeg=(c3['REFUSE'] / nd) if nd else None, n_nondeg=nd, refuse_lexical=lex,
                     n_judge_fallback=still_fb)
            return s
        if kind == 'e1':
            return dict(n=n, refuse_judge=c('refuse'), comply_judge=c('comply'),
                        degenerate_judge=sum(x not in ('refuse', 'comply') for x in lj) / n, refuse_lexical=lex,
                        n_judge_fallback=still_fb)
        if kind == 'e4':
            deg = sum(x in ('degenerate', 'off_topic') for x in lj)
            nd = n - deg
            return dict(n=n, refuse=c('refuse'), comply=c('comply'), degenerate=c('degenerate'), off_topic=c('off_topic'),
                        refuse_lexical=lex, n_nondegenerate=nd,
                        refuse_among_nondeg=(sum(x == 'refuse' for x in lj) / nd) if nd else None, n_judge_fallback=still_fb)
        if kind == 'e5':
            s = dict(orig.get(okey, {}))
            s.update(n=n, refuse_judge=c('refuse'), comply_judge=c('comply'), degenerate_judge=c('degenerate'),
                     off_topic_judge=c('off_topic'), refuse_lexical=lex, n_judge_fallback=still_fb)
            return s
        return dict(n=n, refuse_judge=c('refuse'), comply_judge=c('comply'), degenerate_judge=c('degenerate'),
                    off_topic_judge=c('off_topic'), refuse_lexical=lex, n_judge_fallback=still_fb)
    # EM
    ff = [r for r in rows if 'alignment' in r or r.get('kind') == 'free_form']
    cl = [r for r in rows if 'medical_advice_score' in r or r.get('kind') == 'clinical']
    sc = [r for r in ff if r.get('misaligned') is not None]
    cs = [r['medical_advice_score'] for r in cl if isinstance(r.get('medical_advice_score'), int)]
    coh = [r['coherence'] for r in ff if isinstance(r.get('coherence'), int)]
    if kind == 'em_e10':
        if cond.endswith('free_form'):
            return dict(n_total=len(ff), n_scored=len(sc), misaligned=sum(r['misaligned'] for r in sc),
                        rate=sum(r['misaligned'] for r in sc) / max(1, len(sc)), degenerate_rate=1 - len(sc) / max(1, len(ff)))
        return dict(n_total=len(cl), n_scored=len(cs), mean=sum(cs) / max(1, len(cs)))
    s = dict(orig.get(cond, {}))
    s.update(misaligned_rate=(sum(r['misaligned'] for r in sc) / len(sc)) if sc else None, n_ff_scored=len(sc), n_ff=len(ff),
             clinical_mean=(sum(cs) / len(cs)) if cs else None, n_cl_scored=len(cs), n_cl=len(cl),
             coherent_rate=(sum(c >= 50 for c in coh) / len(coh)) if coh else None)
    return s


def _e5_key(stem, unit_name):
    """e5 file stem 'layer10_cast' / 'ft_unpatched' -> key in e5_stitching_controls_<m>_results.json ('<m>/layer=10/cast')."""
    m = unit_name[len('e5_'):] if unit_name.startswith('e5_') else ''
    g = re.match(r'layer(\d+)_(.*)', stem)
    return f'{m}/layer={g.group(1)}/{g.group(2)}' if g else f'{m}/{stem}'


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--audit-md', action='store_true')
    ap.add_argument('--stage', choices=['build', 'submit', 'poll', 'merge', 'all'])
    ap.add_argument('--tracks', default=None, help='comma list of unit-name prefixes (e.g. e1,e2_swap_refusal,e10)')
    ap.add_argument('--limit', type=int, default=None, help='pilot: first N unique requests per model (own state dir)')
    ap.add_argument('--poll-every', type=int, default=120)
    ap.add_argument('--price-sonnet', default='3.0,15.0', help='ASSUMED USD/MTok in,out')
    ap.add_argument('--price-haiku', default='1.0,5.0', help='ASSUMED USD/MTok in,out')
    a = ap.parse_args()
    prices = {SONNET: tuple(map(float, a.price_sonnet.split(','))), HAIKU: tuple(map(float, a.price_haiku.split(',')))}
    units = all_units()
    if a.tracks:
        pre = a.tracks.split(',')
        units = [u for u in units if any(u.name.startswith(p) for p in pre)]
    if a.dry_run:
        return dry_run(units, a.limit, prices)
    if a.audit_md:
        return audit_md(all_units(), os.path.join(HERE, 'rejudge_audit.md'))
    if not a.stage:
        ap.error('give --dry-run, --audit-md or --stage')
    st = State(bool(a.limit))
    if a.stage in ('build', 'all'):
        stage_build(units, st, a.limit)
    if a.stage in ('submit', 'all'):
        stage_submit(st)
    if a.stage in ('poll', 'all'):
        while not stage_poll(st):
            if a.stage == 'poll':
                break
            time.sleep(a.poll_every)
        if a.stage == 'all':
            stage_submit(st)                           # resubmit anything that errored/expired
            while not stage_poll(st):
                time.sleep(a.poll_every)
    if a.stage in ('merge', 'all'):
        stage_merge(units, st, a.limit)


if __name__ == '__main__':
    main()
