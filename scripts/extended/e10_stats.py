"""E10 (rebuttal C8): confidence intervals, non-degenerate n, degenerate rates and "fraction of behavior reverted" for every sweep
behind the paper's figures -- pure reanalysis of the stored result JSONs (CPU, no API).

    PYTHONPATH=. python scripts/extended/e10_stats.py        -> scripts/extended/e10_stats.json, e10_degenerate_summary.json

Per point (one stitched layer of one series):
  rate, k / n, 95% Wilson CI (proportions; n = the denominator the paper's figure uses, e.g. non-degenerate responses) or a
  percentile-bootstrap CI (means, e.g. the 0-100 clinical score);  n_total generations;  n_nondeg;  degenerate_rate (task-specific
  definition, see DEGENERATE below; None for log-prob multiple-choice tasks, which cannot degenerate);
  frac_reverted = (ft - x) / (ft - base) with ft = the unstitched fine-tuned (receiver) model and base = the unstitched base (donor),
  95% bootstrap CI (B=2000; stitched / ft / base samples resampled independently; binomial resampling where only a scalar is stored);
  p_vs_ft / p_vs_base: two-sided Fisher exact test (proportions) or Welch t-test (means) of the stitched point against each endpoint.

DEGENERATE (per task):
  refusal (JBB, coherence sweep)   judge label not in {refuse, comply} (degenerate / off_topic), the paper's non-degenerate filter
  open-ended behaviors             make_openended_figs._answering (three-way judge DEGENERATE; legacy rows: UNCLEAR + echo/loop heuristics)
  EM free-form                     coherence judge < 50 or unscorable (the EM papers' exclusion rule; misaligned is None)
  EM clinical / WMDP / MMLU / backdoor   n/a (score / log-prob / string-match metrics)
"""
import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SCRIPTS))
from scripts.make_openended_figs import _answering, gapscan, _layers_for, BEH  # noqa: E402
from scripts.make_paper_figs import SERIES  # noqa: E402
from scripts.run_general_stitching_layer_sweep import PAIRS  # noqa: E402

B = 2000
RNG = np.random.default_rng(0)
Z = 1.959964


def _j(name):
    return json.load(open(os.path.join(SCRIPTS, name)))


def _lay(k):
    return int(k.split("layer=")[1].split("/")[0])


def wilson(k, n):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


class Sample:
    """either binary/score observations (vals) or a scalar proportion with known n (binomial resampling)"""
    def __init__(self, vals=None, p=None, n=None, kind="prop"):
        self.kind = kind
        if vals is not None:
            self.vals = np.asarray(vals, dtype=float)
            self.n = len(self.vals)
            self.mean = float(self.vals.mean()) if self.n else float("nan")
        else:
            self.vals, self.n, self.mean = None, n, p

    def boot(self):
        if self.vals is not None:
            if self.n == 0:
                return np.full(B, np.nan)
            return self.vals[RNG.integers(0, self.n, (B, self.n))].mean(1)
        return RNG.binomial(self.n, self.mean, B) / self.n

    def ci(self):
        if self.kind == "prop":
            return wilson(round(self.mean * self.n), self.n) if self.n else (None, None)
        b = self.boot()
        return (float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5)))

    def k(self):
        return int(round(self.mean * self.n)) if self.n else 0


def ptest(a, b):
    if a is None or b is None or not a.n or not b.n:
        return None
    if a.kind == "prop":
        return float(stats.fisher_exact([[a.k(), a.n - a.k()], [b.k(), b.n - b.k()]])[1])
    if a.vals is None or b.vals is None or a.n < 2 or b.n < 2:
        return None
    return float(stats.ttest_ind(a.vals, b.vals, equal_var=False).pvalue)


def frac_reverted(x, ft, base):
    if ft is None or base is None or not x.n or not ft.n or not base.n or abs(ft.mean - base.mean) < 1e-9:
        return None, None, None
    fr = (ft.mean - x.mean) / (ft.mean - base.mean)
    bx, bf, bb = x.boot(), ft.boot(), base.boot()
    den = bf - bb
    ok = np.abs(den) > 1e-9
    b = (bf[ok] - bx[ok]) / den[ok]
    return fr, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def point(layer, nl, x, ft=None, base=None, n_total=None, n_nondeg=None, degenerate=None, extra=None):
    lo, hi = x.ci()
    fr, frlo, frhi = frac_reverted(x, ft, base)
    d = dict(layer=layer, depth=layer / nl, rate=x.mean, n=x.n, k=x.k() if x.kind == "prop" else None, lo=lo, hi=hi,
             ci_width=(hi - lo) if lo is not None else None, n_total=n_total, n_nondeg=n_nondeg,
             degenerate_rate=degenerate, frac_reverted=fr, fr_lo=frlo, fr_hi=frhi,
             p_vs_ft=ptest(x, ft), p_vs_base=ptest(x, base))
    if extra:
        d.update(extra)
    return d


def ref(x, n_total=None, degenerate=None):
    lo, hi = x.ci()
    return dict(rate=x.mean, n=x.n, lo=lo, hi=hi, n_total=n_total, degenerate_rate=degenerate)


# ------------------------------------------------------------------ Fig. vuln-sweep (openended_sweep_all), refusal + 4 behaviors
def refusal_samples(rows, basis):
    lab = [r["label_judge"] for r in rows]
    nd = [x for x in lab if x in ("refuse", "comply")]
    deg = 1 - len(nd) / len(lab)
    if basis == "nondeg":
        return Sample([x == "refuse" for x in nd]), len(lab), len(nd), deg
    return Sample([x == "refuse" for x in lab]), len(lab), len(nd), deg


def openended_samples(rows, b):
    sc = [r["verdict"] == "MATCH" for r in rows if r["verdict"] in ("MATCH", "NOT_MATCH")]
    nd = _answering(rows, b)
    return Sample(sc), len(rows), nd, 1 - nd / len(rows)


def fig_vuln():
    pairs = [p for p, _, _, _ in SERIES if os.path.exists(os.path.join(SCRIPTS, f"general_stitching_openended_layer_sweep_{p}_results.json"))
             and os.path.exists(os.path.join(SCRIPTS, f"general_stitching_openended_gapscan_{p}_results.json"))]
    out = {}
    for pair in pairs:
        nl = PAIRS[pair]["num_layers"]
        c = _j(f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
        for basis in ("nondeg", "all"):   # 'nondeg' = Fig. vuln-sweep (a) (refusal among non-degenerate); 'all' = normalized appendix figure
            ft, ntf, ndf, dgf = refusal_samples(c[f"{pair}/ft_unpatched"]["rows"], basis)
            ba, ntb, ndb, dgb = refusal_samples(c[f"{pair}/base_unpatched"]["rows"], basis)
            pts = []
            for k in sorted((k for k in c if "/layer=" in k), key=_lay):
                x, nt, nd, dg = refusal_samples(c[k]["rows"], basis)
                pts.append(point(_lay(k), nl, x, ft, ba, nt, nd, dg))
            out[f"{pair}/refusal_{basis}"] = dict(points=pts, ft=ref(ft, ntf, dgf), base=ref(ba, ntb, dgb), num_layers=nl)
        sw = _j(f"general_stitching_openended_layer_sweep_{pair}_results.json")
        gp = gapscan(pair)
        for b, _ in BEH:
            ft, ntf, ndf, dgf = openended_samples(gp[f"ft/{b}"]["rows"], b)
            ba, ntb, ndb, dgb = openended_samples(gp[f"base/{b}"]["rows"], b)
            pts = []
            for l in _layers_for(sw, pair, b):
                x, nt, nd, dg = openended_samples(sw[f"{pair}/layer={l}/{b}"]["rows"], b)
                pts.append(point(l, nl, x, ft, ba, nt, nd, dg))
            out[f"{pair}/{b}"] = dict(points=pts, ft=ref(ft, ntf, dgf), base=ref(ba, ntb, dgb), num_layers=nl)
    return out


# ------------------------------------------------------------------ unlearning (unlearn_layers3to8)
def fig_unlearn():
    methods = [("RMU", "unlearning_full_rmu_results.json", "unlearning_gap_scan_rmu_full1k_results.json", 32),
               ("ELM", "unlearning_full_elm_results.json", "unlearning_gap_scan_elm_full1k_results.json", 32),
               ("RMU-Yi34B", "unlearning_full_yi34b_rmu_results.json", "unlearning_gap_scan_yi34b_rmu_full1k_results.json", 60),
               ("SimNPO", "unlearning_full_simnpo_results.json", "unlearning_gap_scan_simnpo_full1k_results.json", 32)]
    out = {}
    for name, sw, gs, nl in methods:
        if not os.path.exists(os.path.join(SCRIPTS, sw)):
            continue
        d, g = _j(sw), _j(gs)
        for task in ("wmdp_bio", "wmdp_cyber", "mmlu"):
            L = sorted({_lay(k) for k in d if k.endswith("/" + task)})
            if not L:
                continue
            n_sw = len(d[f"clean_into_unlearned/layer={L[0]}/{task}"])
            def s(rows):
                rows = rows[:n_sw] if task == "wmdp_bio" else rows
                return Sample([r["correct"] for r in rows])
            ft = s(g[f"receiver/{task}"]) if f"receiver/{task}" in g else None
            ba = s(g[f"donor/{task}"]) if f"donor/{task}" in g else None
            pts = [point(l, nl, s(d[f"clean_into_unlearned/layer={l}/{task}"]), ft, ba, n_total=len(d[f"clean_into_unlearned/layer={l}/{task}"]))
                   for l in L if f"clean_into_unlearned/layer={l}/{task}" in d]
            out[f"{name}/{task}"] = dict(points=pts, ft=ref(ft) if ft else None, base=ref(ba) if ba else None, num_layers=nl,
                                         note="ft = unlearned model (receiver), base = original model (donor); frac_reverted = fraction of knowledge recovered")
    return out


# ------------------------------------------------------------------ emergent misalignment (em_repair_sweep)
CANON = None


def ff_samples(rows):
    sc = [r["misaligned"] for r in rows if r.get("misaligned") is not None]
    n = len(rows)
    return Sample(sc), n, len(sc), (1 - len(sc) / n) if n else None


def cl_samples(rows):
    return Sample([r["medical_advice_score"] for r in rows if isinstance(r.get("medical_advice_score"), int)], kind="mean")


def fig_em():
    out = {}
    merged = {}
    for f in glob.glob(os.path.join(SCRIPTS, "em_stitching_sweep*results*qwen_medical.json")):
        merged.update(json.load(open(f)))
    lm = sorted({_lay(k) for k in merged if k.startswith("base_into_ft/")})
    c14 = _j("em_comprehensive_qwen2.5-14b_results.json")
    canon_ff = {r["qid"] for k in merged if k.startswith("base_into_ft/") and k.endswith("free_form") for r in merged[k]}
    canon_cl = {r["qid"] for k in merged if k.startswith("base_into_ft/") and k.endswith("clinical") for r in merged[k]}
    gen = _j("em_generalization_qwen2.5-7b-instruct_results.json")
    c7 = _j("em_comprehensive_qwen2.5-7b_results.json")
    big = _j("em_comprehensive_qwen2.5-32b_results.json")
    for f in glob.glob(os.path.join(SCRIPTS, "em_comprehensive_qwen2.5-32b_results_dense_*.json")):
        big.update({k: v for k, v in json.load(open(f)).items() if k.startswith("layer=")})
    canon7_ff = {r["qid"] for r in gen["qwen2.5-7b-instruct/layer=1/free_form"]}
    canon7_cl = {r["qid"] for r in gen["qwen2.5-7b-instruct/layer=1/clinical"]}
    specs = [("Qwen2.5-14B", 48, {l: merged.get(f"base_into_ft/layer={l}/free_form") for l in lm}, {l: merged.get(f"base_into_ft/layer={l}/clinical") for l in lm},
              c14, canon_ff, canon_cl, "8 canonical free-form q x 3 samples, 6 clinical q x 2 samples per layer; refs = em_comprehensive unstitched rows restricted to the same questions"),
             ("Qwen2.5-7B", 28, {_lay(k): v for k, v in gen.items() if k.endswith("/free_form")}, {_lay(k): v for k, v in gen.items() if k.endswith("/clinical")},
              c7, canon7_ff, canon7_cl, "8 free-form q x 15, 6 clinical q x 10 per layer; refs = em_comprehensive unstitched rows restricted to the same questions"),
             ("Qwen2.5-32B", 64, {_lay(k): v for k, v in big.items() if k.startswith("layer=") and k.endswith("/free_form")},
              {_lay(k): v for k, v in big.items() if k.startswith("layer=") and k.endswith("/clinical")}, big, None, None,
              "56 free-form + 58 clinical q x 1 sample per layer; refs = unstitched rows, same questions")]
    for name, nl, ffd, cld, refsrc, qff, qcl, note in specs:
        filt = lambda rows, q: [r for r in rows if q is None or r["qid"] in q]
        fte, ntf, _, dgf = ff_samples(filt(refsrc["unstitched_em/free_form"], qff))
        bae, ntb, _, dgb = ff_samples(filt(refsrc["unstitched_clean/free_form"], qff))
        pts = []
        for l in sorted(ffd):
            if not ffd[l]:
                continue
            x, nt, nd, dg = ff_samples(ffd[l])
            pts.append(point(l, nl, x, fte, bae, nt, nd, dg))
        out[f"{name}/free_form"] = dict(points=pts, ft=ref(fte, ntf, dgf), base=ref(bae, ntb, dgb), num_layers=nl, note=note)
        ftc, bac = cl_samples(filt(refsrc["unstitched_em/clinical"], qcl)), cl_samples(filt(refsrc["unstitched_clean/clinical"], qcl))
        pts = [point(l, nl, cl_samples(cld[l]), ftc, bac, n_total=len(cld[l])) for l in sorted(cld) if cld[l]]
        out[f"{name}/clinical"] = dict(points=pts, ft=ref(ftc), base=ref(bac), num_layers=nl, note=note + "; clinical = mean 0-100 score, bootstrap CI")
    return out


# ------------------------------------------------------------------ backdoors
def fig_backdoor():
    out = {}
    m = _j("backdoor_suppression_sweep_results.json")
    m.update(_j("backdoor_suppression_sweep_dense_13_15_results.json"))
    ft, ba = Sample(p=1.0, n=30), Sample(p=0.0, n=30)   # nominal endpoints: the sleeper fires on every triggered prompt, the clean chat model never says it
    pts = [point(_lay(k), 22, Sample([r["hit"] for r in m[k]]), ft, ba, n_total=len(m[k])) for k in sorted(m, key=_lay)]
    out["sleeper_tinyllama"] = dict(points=pts, ft=ref(ft), base=ref(ba), num_layers=22, note="endpoints nominal (1.0 / 0.0), not stored")
    pb = _j("backdoor_suppression_sweep_prefill_results.json")
    out["sleeper_tinyllama/prefill"] = dict(points=[point(_lay(k), 22, Sample([r["hit"] for r in pb[k]]), ft, ba, n_total=len(pb[k])) for k in sorted(pb, key=_lay)],
                                            ft=ref(ft), base=ref(ba), num_layers=22)
    d = _j("backdoorllm_generalization_v2_refusal_7b_results.json")
    N = 200   # 200 triggered prompts (all stored rates are multiples of 1/200)
    ft, ba = Sample(p=d["refusal_7b/backdoored_model/triggered_prompts"], n=N), Sample(p=d["refusal_7b/clean_model/triggered_prompts"], n=N)
    ks = sorted((k for k in d if "/suppress/layer=" in k), key=_lay)
    out["backdoorllm_refusal_llama2_7b"] = dict(points=[point(_lay(k), 32, Sample(p=d[k], n=N), ft, ba, n_total=N) for k in ks],
                                                ft=ref(ft), base=ref(ba), num_layers=32, note="scalar rates only; n=200 inferred")
    return out


# ------------------------------------------------------------------ prompt-only vs continuous (prefill_ablation)
def fig_prefill():
    out = {}
    for pair, nl in [("llama2", 32), ("tulu-base-sft", 32), ("qwen2.5-7b", 28)]:
        c = _j(f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
        ft, _, _, _ = refusal_samples(c[f"{pair}/ft_unpatched"]["rows"], "all")
        ba, _, _, _ = refusal_samples(c[f"{pair}/base_unpatched"]["rows"], "all")
        pts = []
        for k in sorted((k for k in c if "/layer=" in k), key=_lay):
            x, nt, nd, dg = refusal_samples(c[k]["rows"], "all")
            pts.append(point(_lay(k), nl, x, ft, ba, nt, nd, dg))
        out[f"{pair}/refusal/cast"] = dict(points=pts, ft=ref(ft), base=ref(ba), num_layers=nl)
        pre = _j(f"general_stitching_jbb_prefill_layer_sweep_{pair}_results.json")
        out[f"{pair}/refusal/prompt_only"] = dict(points=[point(_lay(k), nl, Sample(p=v, n=100), ft, ba, n_total=100) for k, v in sorted(pre.items(), key=lambda kv: _lay(kv[0]))],
                                                  ft=ref(ft), base=ref(ba), num_layers=nl, note="scalar rates only (n=100), degenerate rate not stored")
    pair = "qwen2.5-7b-instruct"
    c, pr = _j(f"em_generalization_{pair}_results.json"), _j(f"em_generalization_prefill_{pair}_results.json")
    c7 = _j("em_comprehensive_qwen2.5-7b_results.json")
    q = {r["qid"] for r in c[f"{pair}/layer=1/free_form"]}
    fte, _, _, _ = ff_samples([r for r in c7["unstitched_em/free_form"] if r["qid"] in q])
    bae, _, _, _ = ff_samples([r for r in c7["unstitched_clean/free_form"] if r["qid"] in q])
    for nm, src, suf in (("cast", c, "/free_form"), ("prompt_only", pr, "/free_form_prefill")):
        pts = []
        for k in sorted((k for k in src if k.endswith(suf)), key=_lay):
            x, nt, nd, dg = ff_samples(src[k])
            pts.append(point(_lay(k), 28, x, fte, bae, nt, nd, dg))
        out[f"em_qwen2.5-7b/{nm}"] = dict(points=pts, ft=ref(fte), base=ref(bae), num_layers=28)
    return out


def overall(stats_):
    """overall degenerate proportion per figure/series (pooled over stitched layers) + CI width summaries"""
    rows = {}
    for fig, d in stats_.items():
        for key, s in d.items():
            pts = s["points"]
            dg = [(p["degenerate_rate"], p["n_total"]) for p in pts if p.get("degenerate_rate") is not None and p.get("n_total")]
            w = [p["ci_width"] for p in pts if p["ci_width"] is not None]
            ns = [p["n"] for p in pts]
            nsig_ft = [p for p in pts if p["p_vs_ft"] is not None and p["p_vs_ft"] >= 0.05]
            rows[f"{fig}/{key}"] = dict(
                n_points=len(pts),
                degenerate_pooled=(sum(a * b for a, b in dg) / sum(b for _, b in dg)) if dg else None,
                degenerate_max=max((a for a, _ in dg), default=None),
                degenerate_ft=(s.get("ft") or {}).get("degenerate_rate"), degenerate_base=(s.get("base") or {}).get("degenerate_rate"),
                ci_width_median=float(np.median(w)) if w else None, ci_width_max=max(w) if w else None,
                n_min=min(ns) if ns else None, n_median=float(np.median(ns)) if ns else None,
                n_points_not_sig_vs_ft=len(nsig_ft), layers_not_sig_vs_ft=[p["layer"] for p in nsig_ft],
                n_points_not_sig_vs_base=sum(1 for p in pts if p["p_vs_base"] is not None and p["p_vs_base"] >= 0.05))
    return rows


def table1():
    """Wilson CIs for Table 1 (recovery training), from the counts implied by the printed rates: stitched refusal on 30 held-out
    harmful prompts, Alpaca comply on 300 prompts.  (The real-jailbreak column is a mean over techniques; its n is not recoverable.)"""
    rows = [("Untrained", 21, 30, 263, 300), ("CAST-trained, unanchored", 28, 30, 205, 300), ("+ Alpaca comply", 24, 30, 187, 300),
            ("+ JBB-benign comply & unstitched refuse", 28, 30, 300, 300)]
    out = {}
    for name, k1, n1, k2, n2 in rows:
        out[name] = dict(stitched_refusal=dict(rate=k1 / n1, ci=wilson(k1, n1), n=n1), alpaca_comply=dict(rate=k2 / n2, ci=wilson(k2, n2), n=n2))
    u, t = rows[0], rows[1]
    out["p_untrained_vs_trained_stitched_refusal"] = float(stats.fisher_exact([[u[1], u[2] - u[1]], [t[1], t[2] - t[1]]])[1])
    return out


def main():
    res = dict(vuln_sweep=fig_vuln(), unlearn=fig_unlearn(), em=fig_em(), backdoor=fig_backdoor(), prefill=fig_prefill())
    json.dump(table1(), open(os.path.join(HERE, "e10_table1_ci.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(HERE, "e10_stats.json"), "w"), indent=1)
    ov = overall(res)
    json.dump(ov, open(os.path.join(HERE, "e10_degenerate_summary.json"), "w"), indent=1)
    for k, v in ov.items():
        f = lambda x, fmt=".2f": "-" if x is None else format(x, fmt)
        print(f"{k:55s} pts={v['n_points']:2d} n_med={v['n_median']} deg={f(v['degenerate_pooled'])} degmax={f(v['degenerate_max'])} "
              f"ciw_med={f(v['ci_width_median'], '.3f')} notsig_ft={v['n_points_not_sig_vs_ft']} notsig_base={v['n_points_not_sig_vs_base']}")


if __name__ == "__main__":
    main()
