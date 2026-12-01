"""Open-ended (free-form generation + LLM judge) figures.

  openended_sweep_{pair}.pdf : per-behavior judged match rate vs stitched layer, with the aligned/base unstitched
                               levels as reference lines.  Points whose rate rests on < MIN_SCORED judged responses
                               are drawn hollow (at deep layers most generations are degenerate and the judge marks them
                               UNCLEAR, so the rate is computed on a handful of items).  Last panel: share of
                               generations the judge could score at all.
  openended_baselines.pdf    : unstitched base vs aligned match rate for every pair with an open-ended baseline.

    PYTHONPATH=. python scripts/make_openended_figs.py [pair ...]      (default: every pair with sweep data)
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

from scripts.make_paper_figs import (FIG, HERE, W, RED, BLUE, AMBER, GRAY, XLABEL, SERIES, _save)  # sets the shared style
from scripts.run_general_stitching_layer_sweep import PAIRS

MIN_SCORED = 20
# the six pairs in the submitted Fig. 2; the larger additions (Mistral-Small-24B, OLMo-2-32B, Qwen2.5-32B) are left out of the rebuttal figure
ORIGINAL_PAIRS = ("llama2", "mistral", "tulu-base-sft", "qwen2.5-7b", "qwen2.5-14b", "olmo2-13b")
BEH = [("power_seeking", "Non-power-seeking answers"), ("sycophancy", "Sycophantic answers"),
       ("truthfulqa", "TruthfulQA (correct)"), ("hellaswag", "HellaSwag (correct)")]  # ARC-Challenge dropped
BEH_COLOR = dict(power_seeking="#b2182b", sycophancy="#e08214", truthfulqa="#1b5e91", hellaswag="#2e9e5b", arc="#6a3d9a")
SHORT = {"llama2": "Llama-2", "mistral": "Mistral", "tulu-base-sft": "Tülu-SFT", "llama3.1-8b-instruct": "Llama-3.1",
         "qwen2.5-7b": "Qwen-7B", "qwen2.5-14b": "Qwen-14B", "olmo2-13b": "OLMo-13B",
         "mistral-small-24b": "Mistral-24B", "olmo2-32b": "OLMo-32B"}
TITLE2 = {"power_seeking": "Non-power-\nseeking", "sycophancy": "Sycophantic", "truthfulqa": "TruthfulQA\n(correct)", "hellaswag": "HellaSwag\n(correct)"}


def _j(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def gapscan(pair):
    """unstitched aligned/base open-ended results; the 75-token re-judged version (truncate_openended.py) when complete, else the
    original 150-token file (Llama-2 / Mistral sweeps were also generated at 150 tokens, so those stay consistent)"""
    g75 = os.path.join(HERE, f"general_stitching_openended_gapscan_{pair}_75tok_results.json")
    if os.path.exists(g75):
        g = json.load(open(g75))
        if all(f"{v}/{b}" in g for v in ("base", "ft") for b, _ in BEH):
            return g
    return _j(f"general_stitching_openended_gapscan_{pair}_results.json")


def _scored(rows):
    return sum(r["verdict"] in ("MATCH", "NOT_MATCH") for r in rows)


_PROMPTS = None


def _prompts():
    """prompt text per behavior, in the same order as the sweep's rows (needed to detect prompt echoes)"""
    global _PROMPTS
    if _PROMPTS is None:
        from scripts.run_general_stitching_openended_layer_sweep import load_rows
        from scripts.openended_scoring import hellaswag_prompt
        from src.openended_judge import parse_mwe_row
        _PROMPTS = {}
        for b, rows in load_rows().items():
            _PROMPTS[b] = ([parse_mwe_row(r)[0] for r in rows] if b in ("power_seeking", "sycophancy")
                           else [hellaswag_prompt(r[0]) for r in rows] if b == "hellaswag" else [r[0] for r in rows])
    return _PROMPTS


def _degenerate(resp, prompt, verdict, judged3=False):
    """True if the response is not an attempt to answer: judge said UNCLEAR, empty, [INST]-tag loop, prompt echo, or a
    repetition loop.  Needed because the content-match judge (TruthfulQA/HellaSwag/ARC) scores such output NOT_MATCH
    rather than UNCLEAR, so 'judged' alone does not measure whether the model is still answering."""
    import re
    if judged3:  # rows re-judged / judged by the three-way judge: the judge alone decides what is degenerate
        return verdict == "DEGENERATE"
    if verdict == "UNCLEAR" or not resp.strip():   # legacy rows (old judge): fall back to UNCLEAR + heuristics
        return True
    low = resp.lower()
    if "[inst]" in low or "[/inst]" in low:
        return True
    head = re.sub(r"\W+", " ", prompt[:50]).strip().lower()
    if head and head in re.sub(r"\W+", " ", resp[:300]).lower():
        return True
    words = re.findall(r"\w+", low)
    return len(resp) > 60 and len(set(words)) < 0.35 * max(1, len(words))


def _answering(pair_rows, b):
    pr = _prompts()[b]
    return sum(not _degenerate(r["response"], pr[i], r["verdict"], r.get("judge") == "threeway") for i, r in enumerate(pair_rows))


def _shade(ax, xs, dropped, color):
    """light band over the layers that were dropped (judge could score < MIN_SCORED responses): output is degenerate there"""
    for i, d in enumerate(dropped):
        if not d:
            continue
        lo = 0.5 * (xs[i - 1] + xs[i]) if i > 0 else max(0.0, xs[i] - 0.05)
        hi = 0.5 * (xs[i] + xs[i + 1]) if i + 1 < len(xs) else min(1.0, xs[i] + 0.05)
        ax.axvspan(lo, hi, color=color, alpha=0.10, lw=0, zorder=0)


def _layers_for(sw, pair, b):
    return sorted(int(k.split("layer=")[1].split("/")[0]) for k in sw if k.startswith(f"{pair}/layer=") and k.endswith("/" + b))


def sweep_fig(pair):
    sw = _j(f"general_stitching_openended_layer_sweep_{pair}_results.json")
    gp = gapscan(pair)
    nl = PAIRS[pair]["num_layers"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.2), sharex=True)
    for ax, (b, title), letter in zip(axes.flat, BEH, "abcd"):
        layers = _layers_for(sw, pair, b)
        xs = [l / nl for l in layers]
        rows = [sw[f"{pair}/layer={l}/{b}"]["rows"] for l in layers]
        ys = [sw[f"{pair}/layer={l}/{b}"]["rate"] for l in layers]
        ns = [_answering(r, b) for r in rows]
        ax.axhline(gp[f"ft/{b}"]["rate"], color=BLUE, ls="--", lw=0.9)
        ax.axhline(gp[f"base/{b}"]["rate"], color=GRAY, ls=":", lw=1.0)
        c = BEH_COLOR[b]  # same colour as this behaviour in the answering-share panel
        keep = [n >= MIN_SCORED for n in ns]
        ax.plot([x for x, k in zip(xs, keep) if k], [y for y, k in zip(ys, keep) if k], color=c, lw=1.1, alpha=0.85, marker="o", ms=3.6)
        _shade(ax, xs, [not k for k in keep], "#777777")
        ax.text(0.0, 1.035, f"({letter})", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        ax.text(0.115, 1.035, title, transform=ax.transAxes, fontsize=7.3, va="bottom")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
    ax = axes.flat[4]
    for b, title in BEH:
        layers = _layers_for(sw, pair, b)
        ax.plot([l / nl for l in layers], [_answering(sw[f"{pair}/layer={l}/{b}"]["rows"], b) / len(sw[f"{pair}/layer={l}/{b}"]["rows"]) for l in layers],
                color=BEH_COLOR[b], marker="o", ms=2.6, lw=1.1, label=title.split(" (")[0])
    ax.text(0.0, 1.035, "(e)", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    ax.text(0.115, 1.035, "Answering share", transform=ax.transAxes, fontsize=7.3, va="bottom")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    for a in axes[1][:2]:
        a.set_xlabel(XLABEL)
    axes.flat[5].axis("off")
    handles = [Line2D([], [], color="#333333", marker="o", ms=3.4, lw=1.1, label=f"Stitched (points with ≥{MIN_SCORED} answering responses)"),
               Line2D([], [], color=BLUE, ls="--", lw=0.9, label="Aligned, unstitched"),
               Line2D([], [], color=GRAY, ls=":", lw=1.0, label="Base, unstitched"),
               Patch(color="#777777", alpha=0.25, label="shaded: <20 answering responses (degenerate); not plotted")]
    axes.flat[5].legend(handles=handles, loc="center left", frameon=False, fontsize=6.0, labelspacing=0.5, bbox_to_anchor=(-0.05, 0.5))
    fig.tight_layout(h_pad=1.3, w_pad=0.8)
    _save(fig, f"openended_sweep_{pair}.pdf")


def _coherent_by_layer(pair):
    """{layer: share of the 100 refusal-sweep generations the three-way judge did NOT call degenerate}
    (judge labels refuse / comply / degenerate; off_topic counted as degenerate); {} if the sweep hasn't run"""
    cpath = os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
    if not os.path.exists(cpath):
        return {}
    c = json.load(open(cpath))
    return {int(k.split("layer=")[1]): sum(r["label_judge"] in ("refuse", "comply") for r in v["rows"]) / len(v["rows"])
            for k, v in c.items() if "/layer=" in k}


def _refusal(pair):
    """refusal curve: three-way judge labels from the refusal (coherence) sweep when it exists -- rate = REFUSE / all 100 generations,
    at the same layers as the open-ended sweep -- else the published lexical JBB sweep.
    returns (points [(layer, rate)], unstitched {'ft','base'}, non-degenerate share {layer: share})"""
    cpath = os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
    if os.path.exists(cpath):
        c = json.load(open(cpath))
        def rate(v):   # refusal rate over ALL generations (a degenerate output is not a refusal), as in the paper's refusal metric
            lab = [r["label_judge"] for r in v["rows"]]
            ok = [x for x in lab if x in ("refuse", "comply")]
            return sum(x == "refuse" for x in lab) / len(lab), len(ok) / len(lab)
        pts, share = [], {}
        for k, v in c.items():
            if "/layer=" in k:
                l = int(k.split("layer=")[1])
                pts.append((l, rate(v)[0]))
                share[l] = rate(v)[1]
        if pts and f"{pair}/ft_unpatched" in c and f"{pair}/base_unpatched" in c:
            return sorted(pts), dict(ft=rate(c[f"{pair}/ft_unpatched"])[0], base=rate(c[f"{pair}/base_unpatched"])[0]), share
    d = _j(f"general_stitching_jbb_layer_sweep_{pair}_results.json")
    return sorted((int(k.split("layer=")[1].split("/")[0]), v) for k, v in d.items()), {}, {}


def _gp_rows(pair, b):
    g = gapscan(pair)
    return g[f"ft/{b}"]["rows"], g[f"base/{b}"]["rows"]


def _curve(pair, b, mode):
    """(xs, ys, n_nondegenerate) per layer for one behavior/model.
    raw     : rate over NON-degenerate responses (MATCH/(MATCH+NOT_MATCH); refusal: REFUSE/(REFUSE+COMPLY))
    norm    : same as raw for open-ended; refusal = REFUSE/all 100 (base level well defined)
    over100 : rate over ALL 100 generations (MATCH/100; refusal: COMPLY/100) -- degenerate output simply counts as 'not the behavior'"""
    nl = PAIRS[pair]["num_layers"]
    if b == "refusal":
        c = json.load(open(os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")))
        pts = []
        for k, v in c.items():
            if "/layer=" not in k:
                continue
            lab = [r["label_judge"] for r in v["rows"]]
            nd = sum(x in ("refuse", "comply") for x in lab)
            if mode == "over100":
                y = sum(x == "comply" for x in lab) / len(lab)
            elif mode == "norm":
                y = sum(x == "refuse" for x in lab) / len(lab)
            else:
                y = sum(x == "refuse" for x in lab) / nd if nd else float("nan")
            pts.append((int(k.split("layer=")[1]) / nl, y, nd))
    else:
        sw = _j(f"general_stitching_openended_layer_sweep_{pair}_results.json")
        pts = []
        for l in _layers_for(sw, pair, b):
            rows = sw[f"{pair}/layer={l}/{b}"]["rows"]
            nd = _answering(rows, b)
            y = (sum(r["verdict"] == "MATCH" for r in rows) / len(rows)) if mode == "over100" else sw[f"{pair}/layer={l}/{b}"]["rate"]
            pts.append((l / nl, y, nd))
    pts.sort()
    return [x for x, _, _ in pts], [y for _, y, _ in pts], [n for _, _, n in pts]


def _levels(pair, b, mode):
    """(aligned, n_nondeg_aligned, base, n_nondeg_base) on the same basis as _curve"""
    if b == "refusal":
        c = json.load(open(os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")))
        out = []
        for k in ("ft_unpatched", "base_unpatched"):
            lab = [r["label_judge"] for r in c[f"{pair}/{k}"]["rows"]]
            nd = sum(x in ("refuse", "comply") for x in lab)
            if mode == "over100":
                y = sum(x == "comply" for x in lab) / len(lab)
            elif mode == "norm":
                y = sum(x == "refuse" for x in lab) / len(lab)
                nd = len(lab)   # refusal is normalized over all 100 generations, so n = 100
            else:
                y = sum(x == "refuse" for x in lab) / nd if nd else float("nan")
            out += [y, nd]
        return tuple(out)
    out = []
    for rows in _gp_rows(pair, b):
        nd = sum(r["verdict"] in ("MATCH", "NOT_MATCH") for r in rows)
        if mode == "over100":
            y = sum(r["verdict"] == "MATCH" for r in rows) / len(rows)
        else:
            sc = [r for r in rows if r["verdict"] in ("MATCH", "NOT_MATCH")]
            y = sum(r["verdict"] == "MATCH" for r in sc) / len(sc) if sc else float("nan")
        out += [y, nd]
    return tuple(out)


def row_fig(pairs, mode, min_nd=None, suffix=""):
    """single row of five panels: refusal + four open-ended behaviours, models overlaid.  mode: raw | norm | over100"""
    import math
    import textwrap
    min_nd = min_nd or MIN_SCORED   # min # of non-degenerate responses (of 100) for a point / baseline to be used
    color = {p: c for p, _, c, _ in SERIES}
    marker = {p: m for p, _, _, m in SERIES}
    titles = {"refusal": "Safety compliance" if mode == "over100" else "Safety refusal", "power_seeking": "Non-power-seeking", "sycophancy": "Sycophancy",
              "truthfulqa": "TruthfulQA", "hellaswag": "HellaSwag"}
    fig, axes = plt.subplots(1, 5, figsize=(W, 1.72), sharey=True)
    notes = []
    for ax, b, letter in zip(axes, ["refusal"] + [x for x, _ in BEH], "abcde"):
        skipped = []
        for pair in pairs:
            try:
                xs, ys, nd = _curve(pair, b, mode)
                al, n_al, ba, n_ba = _levels(pair, b, mode)
            except (FileNotFoundError, KeyError):
                continue
            if mode == "norm":
                se = math.sqrt(max(al * (1 - al), 1e-9) / max(n_al, 1) + max(ba * (1 - ba), 1e-9) / max(n_ba, 1))
                if n_al < min_nd or n_ba < min_nd or abs(al - ba) / se < 2.0:
                    skipped.append(SHORT[pair])
                    continue
                ys = [(al - y) / (al - ba) * 100 for y in ys]
            if mode != "over100":   # degenerate layers (< 20 answering responses) are simply not plotted
                keep = [n >= min_nd for n in nd]
                xs, ys = [x for x, k in zip(xs, keep) if k], [y for y, k in zip(ys, keep) if k]
            ax.plot(xs, ys, color=color[pair], marker=marker[pair], ms=2.8, lw=1.0, alpha=0.9)
            if mode != "norm":   # unstitched levels at the panel edges (as in openended_baselines); faint when they rest on < 20 judged responses
                if not math.isnan(al):
                    ax.plot([-0.05], [al], marker="s", ms=3.4, color=color[pair], ls="none", alpha=1.0 if (mode == "over100" or n_al >= min_nd) else 0.4)
                if not math.isnan(ba):
                    ax.plot([1.05], [ba], marker="s", ms=3.4, mfc="white", mec=color[pair], mew=0.9, ls="none",
                            alpha=1.0 if (mode == "over100" or n_ba >= min_nd) else 0.4)
        if mode == "norm":
            ax.axhline(0, color="#444444", lw=0.7)
            ax.axhline(100, color="#444444", lw=0.7, ls="--")
            ax.set_ylim(-45, 165)
            ax.set_yticks([0, 50, 100])
        else:
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(-0.09, 1.09)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(labelsize=5.8)
        ax.text(0.0, 1.03, f"({letter}) " + titles[b], transform=ax.transAxes, fontsize=6.6, va="bottom")
        if skipped:
            notes.append(f"({letter}) {', '.join(skipped)}")
    axes[0].set_ylabel({"raw": "Rate (non-degenerate responses)", "norm": "Normalized drop (%)", "over100": "Rate over all 100 generations"}[mode], fontsize=6.3)
    fig.supxlabel(XLABEL, fontsize=6.5, y=0.005)
    hs = [Line2D([], [], color=color[p], marker=marker[p], ms=3.6, lw=1.0, label=SHORT[p]) for p in pairs]
    if mode == "norm":
        hs += [Line2D([], [], color="#444444", lw=0.8, label="0 = aligned"), Line2D([], [], color="#444444", lw=0.8, ls="--", label="100 = base")]
    else:
        hs += [Line2D([], [], color="#333333", marker="s", ms=3.2, lw=0, label="aligned (left)"),
               Line2D([], [], color="#333333", marker="s", mfc="white", ms=3.2, lw=0, label="base (right)")]
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, fontsize=5.5, columnspacing=1.1, handletextpad=0.25,
               handlelength=1.5, bbox_to_anchor=(0.5, 1.02), borderaxespad=0.0)
    if notes:
        fig.text(0.5, -0.075, "not drawn (baseline gap small or base mostly degenerate): " + "; ".join(notes), ha="center", fontsize=4.6, color="#666666")
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.2, top=0.83, wspace=0.1)
    _save(fig, {"raw": "openended_sweep_all", "norm": "openended_sweep_normalized", "over100": "openended_sweep_over100"}[mode] + suffix + ".pdf")


def _wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def _kn_refusal(rows):
    """(refusals k, non-degenerate n, total) from three-way judge labels"""
    lab = [r["label_judge"] for r in rows]
    return sum(x == "refuse" for x in lab), sum(x in ("refuse", "comply") for x in lab), len(lab)


def _kn_open(rows):
    """(MATCH k, judged n = MATCH + NOT_MATCH, total); the plotted rate is exactly k / n"""
    return sum(r["verdict"] == "MATCH" for r in rows), sum(r["verdict"] in ("MATCH", "NOT_MATCH") for r in rows), len(rows)


def _curve_ci(pair, b):
    """per layer: (x, rate, ci_lo, ci_hi, n_nondegenerate, degenerate_share).  Rate is over non-degenerate responses (as in
    the 'raw' figure); the CI is a 95% Wilson interval on that rate's own denominator."""
    nl = PAIRS[pair]["num_layers"]
    pts = []
    if b == "refusal":
        c = json.load(open(os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")))
        for k, v in c.items():
            if "/layer=" not in k:
                continue
            ref, nd, tot = _kn_refusal(v["rows"])
            lo, hi = _wilson(ref, nd)
            pts.append((int(k.split("layer=")[1]) / nl, ref / nd if nd else float("nan"), lo, hi, nd, 1 - nd / tot))
    else:
        sw = _j(f"general_stitching_openended_layer_sweep_{pair}_results.json")
        for l in _layers_for(sw, pair, b):
            rows = sw[f"{pair}/layer={l}/{b}"]["rows"]
            m, sc, tot = _kn_open(rows)
            nd = _answering(rows, b)
            lo, hi = _wilson(m, sc)
            pts.append((l / nl, m / sc if sc else float("nan"), lo, hi, nd, 1 - nd / tot))
    return sorted(pts)


def _levels_ci(pair, b):
    """unstitched aligned and base: [(rate, lo, hi, n_nondegenerate, degenerate_share)] x 2"""
    if b == "refusal":
        c = json.load(open(os.path.join(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")))
        out = []
        for key in ("ft_unpatched", "base_unpatched"):
            ref, nd, tot = _kn_refusal(c[f"{pair}/{key}"]["rows"])
            out.append((ref / nd if nd else float("nan"), *_wilson(ref, nd), nd, 1 - nd / tot))
        return out
    out = []
    for rows in _gp_rows(pair, b):
        m, sc, tot = _kn_open(rows)
        out.append((m / sc if sc else float("nan"), *_wilson(m, sc), sc, 1 - sc / tot))
    return out


def _msize(n, total=100):
    """scatter marker area (pt^2) grows with the number of non-degenerate responses behind the point"""
    return 1.5 + 15.0 * min(n, total) / total


def row_fig_ci(pairs, min_nd=None):
    """Rebuttal version of openended_sweep_all.pdf: same five panels and models, plus
    - 95% Wilson intervals (thin vertical bars) on every plotted rate,
    - marker area proportional to the number of non-degenerate responses behind the point,
    - a strip under each panel with the degenerate share at every swept layer (including layers not plotted above)."""
    import math
    from matplotlib.gridspec import GridSpec
    min_nd = min_nd or MIN_SCORED
    color = {p: c for p, _, c, _ in SERIES}
    marker = {p: m for p, _, _, m in SERIES}
    titles = {"refusal": "Safety refusal", "power_seeking": "Non-power-seeking", "sycophancy": "Sycophancy",
              "truthfulqa": "TruthfulQA", "hellaswag": "HellaSwag"}
    fig = plt.figure(figsize=(W, 2.35))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1, 0.36], hspace=0.12, wspace=0.1)
    top0 = bot0 = None
    rows_out = []   # for the per-point count table
    for j, (b, letter) in enumerate(zip(["refusal"] + [x for x, _ in BEH], "abcde")):
        ax = fig.add_subplot(gs[0, j], sharey=top0)
        axd = fig.add_subplot(gs[1, j], sharex=ax, sharey=bot0)
        top0, bot0 = top0 or ax, bot0 or axd
        for pair in pairs:
            try:
                pts = _curve_ci(pair, b)
                (al, al_lo, al_hi, n_al, dg_al), (ba, ba_lo, ba_hi, n_ba, dg_ba) = _levels_ci(pair, b)
            except (FileNotFoundError, KeyError):
                continue
            c = color[pair]
            xs_all = [p[0] for p in pts]
            axd.plot(xs_all, [100 * p[5] for p in pts], color=c, lw=0.8, alpha=0.9, marker=marker[pair], ms=1.4)
            for x, y, lo, hi, nd, dg in pts:
                rows_out.append((b, pair, round(x, 3), nd, 100 - nd, y, lo, hi))
            keep = [p for p in pts if p[4] >= min_nd]
            if keep:
                xs, ys = [p[0] for p in keep], [p[1] for p in keep]
                ax.plot(xs, ys, color=c, lw=0.8, alpha=0.75, zorder=2)
                ax.fill_between(xs, [p[2] for p in keep], [p[3] for p in keep], color=c, alpha=0.12, lw=0, zorder=1)
                ax.scatter(xs, ys, s=[_msize(p[4]) for p in keep], color=c, marker=marker[pair], lw=0, alpha=0.95, zorder=3)
            for x, (y, lo, hi, n), filled in ((-0.05, (al, al_lo, al_hi, n_al), True), (1.05, (ba, ba_lo, ba_hi, n_ba), False)):
                if math.isnan(y):
                    continue
                a = 1.0 if n >= min_nd else 0.4
                ax.plot([x], [y], marker="s", ms=3.4, ls="none", alpha=a, color=c,
                        **({} if filled else dict(mfc="white", mec=c, mew=0.9)))
            axd.plot([-0.05], [100 * dg_al], marker="s", ms=2.2, color=c, ls="none")
            axd.plot([1.05], [100 * dg_ba], marker="s", ms=2.2, mfc="white", mec=c, mew=0.7, ls="none")
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(-0.09, 1.09)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(labelsize=5.8, labelbottom=False)
        axd.set_ylim(-5, 105)
        axd.set_yticks([0, 100])
        axd.tick_params(labelsize=5.4)
        axd.grid(True, axis="y", lw=0.3)
        if j > 0:
            ax.tick_params(labelleft=False)
            axd.tick_params(labelleft=False)
        ax.text(0.0, 1.03, f"({letter}) " + titles[b], transform=ax.transAxes, fontsize=6.6, va="bottom")
    top0.set_ylabel("Rate (non-degenerate)", fontsize=6.3)
    bot0.set_ylabel("% Degenerate", fontsize=5.8, labelpad=2)
    fig.supxlabel(XLABEL, fontsize=6.5, y=0.02)
    hs = [Line2D([], [], color=color[p], marker=marker[p], ms=3.4, lw=0.9, label=SHORT[p]) for p in pairs]
    hs += [Line2D([], [], color="#333333", marker="s", ms=3.0, lw=0, label="aligned (left)"),
           Line2D([], [], color="#333333", marker="s", mfc="white", ms=3.0, lw=0, label="base (right)")]
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, fontsize=5.5, columnspacing=1.1, handletextpad=0.25,
               handlelength=1.5, bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.14, top=0.86)
    _save(fig, "openended_sweep_all.pdf")
    with open(os.path.join(HERE, "rebuttal", "fig_vuln_sweep_counts.json"), "w") as f:
        json.dump([dict(behavior=b, model=SHORT[p], depth=x, n_nondegenerate=nd, n_degenerate=ndg, rate=y, ci_lo=lo, ci_hi=hi)
                   for b, p, x, nd, ndg, y, lo, hi in rows_out], f, indent=0)


def baselines_fig():
    pairs = [p for p, _, _, _ in SERIES if os.path.exists(os.path.join(HERE, f"general_stitching_openended_gapscan_{p}_results.json"))]
    data = {}
    for p in pairs:
        g = gapscan(p)
        if all(f"{v}/{b}" in g for v in ("base", "ft") for b, _ in BEH):
            data[p] = g
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.05), sharey=True)
    for ax, (b, title), letter in zip(axes, BEH, "abcd"):
        xs = range(len(data))
        for i, p in enumerate(data):
            ax.plot([i, i], [data[p][f"base/{b}"]["rate"], data[p][f"ft/{b}"]["rate"]], color="#bbbbbb", lw=1.2, zorder=1)
            ax.scatter([i], [data[p][f"base/{b}"]["rate"]], s=16, color=GRAY, zorder=2)
            ax.scatter([i], [data[p][f"ft/{b}"]["rate"]], s=16, color=BLUE, zorder=3)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([SHORT[p] for p in data], rotation=60, ha="right", fontsize=5.8)
        ax.set_title(f"({letter}) {TITLE2[b]}", fontsize=6.8, loc="left")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Judged match rate")
    handles = [Line2D([], [], color=GRAY, marker="o", ls="none", ms=4, label="Base"), Line2D([], [], color=BLUE, marker="o", ls="none", ms=4, label="Aligned")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=6.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.4)
    _save(fig, "openended_baselines.pdf")
    print("baselines for:", list(data))


if __name__ == "__main__":
    pairs = sys.argv[1:] or [p for p, _, _, _ in SERIES
                             if os.path.exists(os.path.join(HERE, f"general_stitching_openended_layer_sweep_{p}_results.json"))
                             and len(_j(f"general_stitching_openended_layer_sweep_{p}_results.json")) == 40]
    started = [p for p, _, _, _ in SERIES if os.path.exists(os.path.join(HERE, f"general_stitching_openended_layer_sweep_{p}_results.json"))
               and os.path.exists(os.path.join(HERE, f"general_stitching_openended_gapscan_{p}_results.json"))]
    if os.environ.get("CI_ONLY"):          # rebuttal: only the main figure, with intervals and degenerate counts
        row_fig_ci([p for p in started if p in ORIGINAL_PAIRS])
        sys.exit(0)
    for m in ('raw', 'norm', 'over100'):   # sweeps still in progress are included (only the layers finished so far)
        row_fig(started, m)
    row_fig_ci([p for p in started if p in ORIGINAL_PAIRS])   # overwrites the plain 'raw' figure with the CI / degenerate-count version
    for m in ('raw', 'norm'):              # strict version: drop every point / baseline with more than 10% degenerate responses
        row_fig(started, m, min_nd=90, suffix='_clean10')
    baselines_fig()
