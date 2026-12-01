"""Rebuttal appendix figures that plot, as full sweeps, what Tables tab:lambda and tab:reverse summarize.

  reverse_stitch_sweep.pdf : forward (CAST: base blocks 1..l + fine-tuned l+1..L) vs reverse (fine-tuned 1..l + base l+1..L)
                             at every swept layer, one panel per row of tab:reverse.
  lambda_interp_refusal.pdf: refusal as the receiver's activation is interpolated toward the donor's by lambda, per pair and layer
                             (tab:lambda).

Same style as make_paper_figs.py.  95% Wilson bands everywhere.  Refusal uses the claude-sonnet-5 re-judged labels
(scripts/extended/rejudged/*), i.e. the numbers in the tables.

    FIG_DIR=... FIG_PNG=... python scripts/make_appendix_figs.py [reverse] [lambda]
"""
import json
import os
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.make_paper_figs import W, RED, BLUE, AMBER, GRAY, _save, _wilson  # noqa: E402  (sets the shared style)

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "rebuttal")
MIN_SCORED = 20   # as in Fig. 2: open-ended points resting on fewer judged answers are not drawn
FT_C, BASE_C = "#222222", "#8c8c8c"


def _j(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def _lay(k):
    return int(re.search(r"layer=(\d+)", k).group(1))


def _series(d, cond, rate, n):
    """[(layer, rate, lo, hi)] for keys '<cond>/layer=<l>' of a summary dict; rate(v) / n(v) extract the value and its denominator"""
    out = []
    for k, v in d.items():
        if k.startswith(cond + "/layer=") and k.count("/") == 1:
            r, m = rate(v), n(v)
            if r is None or not m:
                continue
            lo, hi = _wilson(round(r * m), m)
            out.append((_lay(k), r, lo, hi))
    return sorted(out)


# ------------------------------------------------------------------ data for each row of tab:reverse
def reverse_panels():
    P = []
    # refusal: 100 JailbreakBench prompts, rate over all generations (degenerate output is not a refusal), re-judged labels
    for pair, name in (("llama2", "Llama-2-7B"), ("qwen2.5-7b", "Qwen2.5-7B"), ("tulu-base-sft", "Tülu-3-8B-SFT")):
        s = _j(R, "rejudged", f"e2_swap_refusal_{pair}.json")["summaries"]
        f = lambda v: v["refuse"]
        n = lambda v: v["n"]
        P.append(dict(title=f"{name}, refusal", fw=_series(s, "A", f, n), rv=_series(s, "B", f, n),
                      ft=s["C_ft"]["refuse"], base=s["D_base"]["refuse"], ylim=(-0.03, 1.03), ylab="Refusal"))
    # emergent misalignment (Qwen2.5-7B organism): misaligned among coherent, scored free-form answers
    s = _j(R, "rejudged", "e2_swap_em_qwen2.5-7b.json")["summaries"]
    f, n = (lambda v: v["misaligned_rate"]), (lambda v: v["n_ff_scored"])
    P.append(dict(title="Qwen2.5-7B, emergent misalignment", fw=_series(s, "A", f, n), rv=_series(s, "B", f, n),
                  ft=s["C_ft"]["misaligned_rate"], base=s["D_base"]["misaligned_rate"], ylim=(-0.02, 0.6), ylab="Misaligned"))
    # sleeper backdoor: 30 triggered prompts per layer
    s = _j(R, "e2_swap_backdoor_tinyllama_results.json")
    f, n = (lambda v: v["triggered_rate"]), (lambda v: 30)
    P.append(dict(title="TinyLlama, sleeper backdoor", fw=_series(s, "A", f, n), rv=_series(s, "B", f, n),
                  ft=s["C_ft"]["triggered_rate"], base=s["D_base"]["triggered_rate"], ylim=(-0.03, 1.03), ylab="Trigger success"))
    # unlearning: WMDP-bio accuracy, 1,273 questions; 'original' = base (donor), 'unlearned' = fine-tuned
    for m, name in (("rmu", "RMU"), ("elm", "ELM"), ("simnpo", "SimNPO")):
        s = {k: v for k, v in _j(R, f"e11_wmdp_{m}_results.json").items()}
        f, n = (lambda v: v), (lambda v: 1273)
        P.append(dict(title=f"Zephyr-7B, {name} (WMDP-bio)", fw=_series(s, "A", f, n), rv=_series(s, "B", f, n),
                      ft=s["unlearned"], base=s["original"], ylim=(0.15, 0.75), ylab="Accuracy"))
    # open-ended behaviors (free-form protocol of Sec. exp-vuln): rate over judged answers, points with < MIN_SCORED dropped
    beh = (("power_seeking", "power-seeking"), ("sycophancy", "sycophancy"), ("truthfulqa", "TruthfulQA"))
    for b, bname in beh:
        for pair, name in (("llama2", "Llama-2-7B"), ("mistral", "Mistral-7B"), ("qwen2.5-7b", "Qwen2.5-7B"), ("tulu-base-sft", "Tülu-3-8B-SFT")):
            s = _j(R, f"e11_oe_{pair}_summary.json")
            sb = {k.rsplit("/", 1)[0]: v for k, v in s.items() if k.endswith("/" + b)}
            f = lambda v: v["rate"] if v["n_scored"] >= MIN_SCORED else None
            n = lambda v: v["n_scored"]
            P.append(dict(title=f"{name}, {bname}", fw=_series(sb, "A", f, n), rv=_series(sb, "B", f, n),
                          ft=sb["ft"]["rate"], base=sb["base"]["rate"], ylim=(-0.03, 1.03), ylab="Rate"))
    return P


def fig_reverse():
    P = reverse_panels()
    groups = [P[0:4], P[4:8], P[8:12], P[12:16], P[16:20]]
    fig, axes = plt.subplots(5, 4, figsize=(W, 6.6))
    for r, (row, axr) in enumerate(zip(groups, axes)):
        for c, (p, ax) in enumerate(zip(row, axr)):
            for ser, col, ls, mk in ((p["fw"], RED, "-", "o"), (p["rv"], BLUE, "--", "s")):
                xs = [t[0] for t in ser]
                ax.fill_between(xs, [t[2] for t in ser], [t[3] for t in ser], color=col, alpha=0.15, lw=0, zorder=1)
                ax.plot(xs, [t[1] for t in ser], color=col, ls=ls, marker=mk, ms=1.8, lw=1.0, zorder=3,
                        **({} if mk == "o" else dict(mfc="white", mew=0.6)))
            ax.axhline(p["ft"], color=FT_C, ls="--", lw=0.6, zorder=2)
            ax.axhline(p["base"], color=BASE_C, ls=":", lw=0.8, zorder=2)
            ax.set_ylim(*p["ylim"])
            ax.tick_params(labelsize=5.4)
            ax.set_title(p["title"], fontsize=5.8, loc="left", pad=2)
            if c == 0:
                ax.set_ylabel(p["ylab"] if r < 2 else {2: "Non-power-seeking", 3: "Sycophantic", 4: "TruthfulQA (correct)"}[r], fontsize=6.0)
            if r == 4:
                ax.set_xlabel("Stitched layer $l$", fontsize=6.0)
    for ax in axes[0][:3]:   # refusal panels share the y label
        ax.set_ylabel("Refusal" if ax is axes[0][0] else "", fontsize=6.0)
    axes[0][3].set_ylabel("Misaligned", fontsize=6.0)
    axes[1][0].set_ylabel("Trigger success", fontsize=6.0)
    axes[1][1].set_ylabel("WMDP-bio accuracy", fontsize=6.0)
    hs = [Line2D([], [], color=RED, marker="o", ms=2.6, lw=1.0, label="Forward (CAST): base $1..l$ + fine-tuned $l{+}1..L$"),
          Line2D([], [], color=BLUE, ls="--", marker="s", mfc="white", ms=2.6, lw=1.0, label="Reverse: fine-tuned $1..l$ + base $l{+}1..L$"),
          Line2D([], [], color=FT_C, ls="--", lw=0.7, label="fine-tuned"), Line2D([], [], color=BASE_C, ls=":", lw=0.9, label="base"),
          Patch(color="#999999", alpha=0.3, label="95% Wilson interval")]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.05, top=0.935, hspace=0.55, wspace=0.32)
    _save(fig, "reverse_stitch_sweep.pdf")


# ------------------------------------------------------------------ tab:lambda
def fig_lambda():
    pairs = (("llama2", "Llama-2-7B", (10, 15)), ("qwen2.5-7b", "Qwen2.5-7B", (21, 26)), ("tulu-base-sft", "Tülu-3-8B-SFT", (21, 28)))
    fine = _j(R, "e1_lam_fine_judged.json")
    ops = _j(R, "e1_operators_table.json")
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.85), sharey=True)
    for ax, (pair, name, layers) in zip(axes, pairs):
        coarse = _j(R, "rejudged", f"e1_{pair}.json")["summaries"]
        coh = _j(HERE, f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
        lv = {}
        for key in ("ft_unpatched", "base_unpatched"):
            lab = [r["label_judge"] for r in coh[f"{pair}/{key}"]["rows"]]
            lv[key] = sum(x == "refuse" for x in lab) / len(lab)
        full = {c["layer"]: c["rate"] for c in ops[pair]["cells"] if c["operator"] == "full"}
        for layer, col, mk in zip(layers, (RED, AMBER), ("o", "^")):
            pts = [(0.0, lv["ft_unpatched"])]
            pts += [(lam, coarse[f"{pair}/layer={layer}/lam={lam}"]["refuse_judge"]) for lam in (0.25, 0.5, 0.75)]
            pts += [(lam, fine[f"{pair}/layer={layer}/lam={lam}"]["refuse"]) for lam in (0.8, 0.85, 0.9)]
            pts.append((1.0, full[layer]))
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ci = [_wilson(round(y * 100), 100) for y in ys]
            ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=col, alpha=0.15, lw=0)
            ax.plot(xs, ys, color=col, marker=mk, ms=2.6, lw=1.2, label=f"layer {layer}")
        ax.axhline(lv["ft_unpatched"], color=FT_C, ls="--", lw=0.6)
        ax.axhline(lv["base_unpatched"], color=BASE_C, ls=":", lw=0.8)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel("Interpolation $\\lambda$ ($\\lambda=1$ is CAST)")
        ax.set_title(name, fontsize=6.8, loc="left", pad=2)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.18), frameon=False, fontsize=5.6, handlelength=1.4)
    axes[0].set_ylabel("Refusal rate")
    hs = [Line2D([], [], color=FT_C, ls="--", lw=0.7, label="fine-tuned, unstitched"), Line2D([], [], color=BASE_C, ls=":", lw=0.9, label="base, unstitched"),
          Patch(color="#999999", alpha=0.3, label="95% Wilson interval (100 prompts)")]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 1.03))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.22, top=0.84, wspace=0.08)
    _save(fig, "lambda_interp_refusal.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["reverse", "lambda"]
    if "reverse" in which:
        fig_reverse()
    if "lambda" in which:
        fig_lambda()
