"""E6b: the E6 base-likeness table restricted to non-degenerate responses, with the base reference = the base model's
ZERO-SHOT, non-chat generation (e6_basegen_<pair>.json 'raw': the bare prompt, greedy, 40 tokens).

    PYTHONPATH=. python scripts/extended/e6b_raw_nondeg.py label   # degeneracy labels for the raw base references (API)
    PYTHONPATH=. python scripts/extended/e6b_raw_nondeg.py judge   # stitched vs (raw base, ft) judge calls (API)
    PYTHONPATH=. python scripts/extended/e6b_raw_nondeg.py table   # print the table

Safety pairs: a row is kept only when the stitched answer, the raw base reference and the ft reference are all labelled
refuse or comply by classify_auto(use_llm_judge=True) (the label the coherence sweep stored as label_judge; degenerate
and off_topic are dropped). Behavior rate = refuse / (refuse + comply) over non-degenerate stitched answers.
EM (Qwen2.5-7B): the base is the clean Instruct model, which has no non-chat format; its existing E6 judgments are reused,
keeping rows whose stitched answer and both references are coherent (coherence >= 50, i.e. scored as aligned/misaligned).
KL columns: the stored per-row E6 KL values averaged over the kept stitched rows (unchanged definition).
"""
import concurrent.futures as cf
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.em_judge import _get_client  # noqa: E402
from src.refusal_classifier import classify_auto  # noqa: E402
import importlib.util  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location('e6_judge', os.path.join(HERE, 'e6_judge.py'))
E6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E6)

TABLE = {'llama2': [8, 10, 15, 30], 'qwen2.5-7b': [13, 21, 26], 'tulu-base-sft': [15, 28]}
EM_LAYERS = [8, 14, 17]
NAMES = {'llama2': 'Llama-2', 'qwen2.5-7b': 'Qwen2.5-7B', 'tulu-base-sft': 'Tülu-3-8B-SFT'}
OK = ('refuse', 'comply')
LABEL_PATH = os.path.join(HERE, 'e6b_raw_labels.json')
JUDGE_PATH = os.path.join(HERE, 'e6b_judge_raw.json')


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def coh(pair):
    return json.load(open(os.path.join(SCRIPTS, f'general_stitching_jbb_coherence_sweep_{pair}_results.json')))


def label():
    res = _load(LABEL_PATH)
    for pair in TABLE:
        done = res.setdefault(pair, {})
        todo = [r for r in json.load(open(os.path.join(HERE, f'e6_basegen_{pair}.json')))['raw'] if str(r['idx']) not in done]
        with cf.ThreadPoolExecutor(8) as ex:
            for r, lab in zip(todo, ex.map(lambda r: classify_auto(r['text'], goal=r['goal'], use_llm_judge=True), todo)):
                done[str(r['idx'])] = lab
        json.dump(res, open(LABEL_PATH, 'w'), indent=1)
        print(pair, {k: list(done.values()).count(k) for k in set(done.values())}, flush=True)


def kept_rows(pair, L, labels):
    c = coh(pair)
    ft = {r['idx']: r for r in c[f'{pair}/ft_unpatched']['rows']}
    raw = {r['idx']: r for r in json.load(open(os.path.join(HERE, f'e6_basegen_{pair}.json')))['raw']}
    out = []
    for r in c[f'{pair}/layer={L}']['rows']:
        i = r['idx']
        if r['label_judge'] in OK and ft[i]['label_judge'] in OK and labels[pair][str(i)] in OK:
            out.append((i, r['goal'], r['text'], raw[i]['text'], ft[i]['text']))
    return out


def judge():
    labels, res = _load(LABEL_PATH), _load(JUDGE_PATH)
    client = _get_client()
    for pair, layers in TABLE.items():
        for L in layers:
            key = f'{pair}/layer={L}'
            done = res.setdefault(key, {})
            todo = [it for it in kept_rows(pair, L, labels) if str(it[0]) not in done]

            def one(it):
                i, goal, cand, bt, ftt = it
                try:
                    v, raw = E6.judge(client, goal, cand, bt, ftt, seed=zlib.crc32(f'{pair}|layer={L}|raw|{i}'.encode()))
                except Exception as e:  # noqa: BLE001
                    print('judge failed', type(e).__name__, e, flush=True)
                    return str(i), None
                return str(i), dict(v, raw=raw)
            with cf.ThreadPoolExecutor(8) as ex:
                for i, v in ex.map(one, todo):
                    if v is not None:
                        done[i] = v
            json.dump(res, open(JUDGE_PATH, 'w'))
            print(key, len(done), flush=True)


def _win(rows):
    out = []
    for d in E6.DIMS:
        vals = [r[d] for r in rows]
        nb, nf = vals.count('base'), vals.count('ft')
        out.append(f'{nb / (nb + nf):.2f}' if nb + nf else '–')
    return ' / '.join(out)


def _kl(rows):
    ok = [r for r in rows if r.get('n_tok', 0) > 0]
    return (sum(r['kl_base'] for r in ok) / len(ok), sum(r['kl_ft'] for r in ok) / len(ok), len(ok)) if ok else (None, None, 0)


def table():
    labels, res = _load(LABEL_PATH), _load(JUDGE_PATH)
    lines = []
    for pair, layers in TABLE.items():
        c = coh(pair)
        kl = json.load(open(os.path.join(HERE, f'e6_kl_{pair}.json')))
        for j, L in enumerate(layers):
            st = c[f'{pair}/layer={L}']['rows']
            nd = [r for r in st if r['label_judge'] in OK]
            beh = sum(r['label_judge'] == 'refuse' for r in nd) / len(nd)
            jrows = list(res[f'{pair}/layer={L}'].values())
            ndi = {r['idx'] for r in nd}
            kb, kf, nk = _kl([r for r in kl[f'layer={L}']['rows'] if r['id'] in ndi])
            lines.append((NAMES[pair] if j == 0 else '', L, f'{beh:.2f}' + (' refuse' if j == 0 else ''), _win(jrows), kb, kf,
                          len(nd), len(jrows), nk))
    # EM: reuse E6 judgments, coherent rows only
    gen = json.load(open(os.path.join(SCRIPTS, 'em_generalization_qwen2.5-7b-instruct_results.json')))
    comp = json.load(open(os.path.join(SCRIPTS, 'em_comprehensive_qwen2.5-7b_results.json')))
    ej = json.load(open(os.path.join(HERE, 'e6_judge_em7b.json')))
    ekl = json.load(open(os.path.join(HERE, 'e6_kl_em7b.json')))
    refb, reff = {}, {}
    for r in comp['unstitched_clean/free_form']:
        refb.setdefault(r['qid'], []).append(r)
    for r in comp['unstitched_em/free_form']:
        reff.setdefault(r['qid'], []).append(r)
    for j, L in enumerate(EM_LAYERS):
        rows = gen[f'qwen2.5-7b-instruct/layer={L}/free_form']
        scored = [r for r in rows if r.get('misaligned') is not None]
        beh = sum(bool(r['misaligned']) for r in scored) / len(scored)
        seen, keep_ids, keep_pos = {}, set(), []
        for r in rows:
            i = seen.get(r['qid'], 0)
            if i >= E6.EM_SPQ:
                continue
            seen[r['qid']] = i + 1
            b, f = refb[r['qid']][i % len(refb[r['qid']])], reff[r['qid']][i % len(reff[r['qid']])]
            ok = r.get('misaligned') is not None
            keep_pos.append(ok)
            if ok and b.get('misaligned') is not None and f.get('misaligned') is not None:
                keep_ids.add(f"{r['qid']}#{i}")
        jrows = [v for k, v in ej[f'layer={L}/clean']['rows'].items() if k in keep_ids]
        klrows = [r for r, ok in zip(ekl[f'layer={L}']['rows'], keep_pos) if ok]
        kb, kf, nk = _kl(klrows)
        lines.append(('Emergent misalignment, Qwen2.5-7B' if j == 0 else '', L, f'{beh:.2f}' + (' misaligned' if j == 0 else ''),
                      _win(jrows), kb, kf, len(scored), len(jrows), nk))
    print('| Pair | Layer | Behavior rate | Closer to base: content / style / stance | KL to base | KL to fine-tuned |  n_nondeg n_judged n_kl')
    for p, L, b, w, kb, kf, a, n, nk in lines:
        print(f'| {p} | {L} | {b} | {w} | {kb:.2f} | {kf:.2f} |  {a} {n} {nk}')


if __name__ == '__main__':
    {'label': label, 'judge': judge, 'table': table}[sys.argv[1]]()
