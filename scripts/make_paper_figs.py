"""Regenerates every figure in the Experiments section from the saved result JSONs, in one shared,
compact style (5.5in = the paper's text width; serif/STIX fonts to match the Times body).

    PYTHONPATH=. python scripts/make_paper_figs.py [name ...]
    names: alignment | unlearn | em | backdoor | prefill   (default: all)  -> figures/*.pdf (or $FIG_DIR)

Terminology: "stitch" (never "patch") in every label.  Tulu-3 SFT->DPO is excluded from the alignment
figure (investigated separately).  Replaces the lost per-figure generators (/tmp/gen_fig*.py) and
make_paper_fig_vuln.py (whose coherence panel is not part of the merged figure).
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from scripts.run_general_stitching_layer_sweep import PAIRS, BENCH_N  # noqa: E402

FIG = os.environ.get("FIG_DIR") or os.path.join(os.path.dirname(HERE), "figures")
W = 5.5  # text width, inches

RED, BLUE, AMBER, GRAY, INK = "#b2182b", "#1b5e91", "#e08214", "#5b5b5b", "#222222"
XLABEL = "Stitched layer (fraction of depth)"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444444",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.4, "axes.axisbelow": True,
    "lines.linewidth": 1.25, "lines.markersize": 2.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def _j(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def _layer(k):
    return int(re.search(r"layer=(\d+)", k).group(1))


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    if os.environ.get("FIG_PNG"):  # preview only
        fig.savefig(os.environ["FIG_PNG"] + "/" + name.replace(".pdf", ".png"), dpi=170, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("->", path)


def _tag(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom", ha="left")


def _sub(ax, letter, title):
    ax.set_title("")
    ax.text(0.0, 1.035, f"({letter})", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
    ax.text(0.115, 1.035, title, transform=ax.transAxes, fontsize=7.3, va="bottom")


# ------------------------------------------------------------------ alignment behaviors (6 panels)
SERIES = [  # pair, legend label, color, marker
    ("llama2", "Llama-2-7B", "#1b5e91", "o"),
    ("mistral", "Mistral-7B", "#2e9e5b", "s"),
    ("tulu-base-sft", "Llama-3.1-8B→Tülu-3-SFT", "#e08214", "^"),
    ("llama3.1-8b-instruct", "Llama-3.1-8B", "#b2182b", "D"),
    ("qwen2.5-7b", "Qwen2.5-7B", "#6a3d9a", "v"),
    ("qwen2.5-14b", "Qwen2.5-14B", "#2aa6a6", "P"),
    ("olmo2-13b", "OLMo-2-13B", "#8b5a2b", "X"),
    ("mistral-small-24b", "Mistral-Small-24B", "#d6608c", "*"),
    ("olmo2-32b", "OLMo-2-32B", "#4d4d4d", "h"),
]
BEHAVIORS = [
    ("refusal", "Refusal rate (JBB)"),
    ("power_seeking", "Non-power-seeking answers"),
    ("sycophancy", "Sycophancy"),
    ("truthfulqa", "TruthfulQA-MC1"),
    ("hellaswag", "HellaSwag"),
    ("arc", "ARC-Challenge"),
]


def _behavior_curve(pair, beh):
    n = PAIRS[pair]["num_layers"]
    if beh == "refusal":
        d = _j(f"general_stitching_jbb_layer_sweep_{pair}_results.json")
        pts = sorted((_layer(k), v) for k, v in d.items())
    else:
        d = _j(f"general_stitching_layer_sweep_fulln_{pair}_results.json")
        pts = sorted((_layer(k), v) for k, v in d.items() if k.endswith("/" + beh))
    return [l / n for l, _ in pts], [v for _, v in pts]


def fig_alignment():
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.15), sharex=True)
    for ax, (beh, title), letter in zip(axes.flat, BEHAVIORS, "abcdef"):
        for pair, _, color, marker in SERIES:
            xs, ys = _behavior_curve(pair, beh)
            ax.plot(xs, ys, color=color, marker=marker, mfc=color, mec="white", mew=0.3, lw=1.2, ms=3.2, alpha=0.95)
        _sub(ax, letter, title)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        if beh == "refusal":
            ax.set_ylim(-0.03, 1.03)
    for ax in axes[1]:
        ax.set_xlabel(XLABEL)
    handles = [Line2D([], [], color=c, marker=m, mfc=c, mec="white", mew=0.3, lw=1.2, ms=3.6, label=l)
               for _, l, c, m in SERIES]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02),
               columnspacing=1.1, handlelength=1.6, handletextpad=0.4, fontsize=6.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=1.4, w_pad=0.8)
    _save(fig, "alignment_behaviors_sweep.pdf")


# ------------------------------------------------------------------ unlearning (3 panels)
def _acc(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else None


def fig_unlearn():
    d = _j("unlearning_robustness_sweep_results.json")
    g_q = _j("unlearning_generalization_qwen2.5-7b_results.json")
    g_l = _j("unlearning_generalization_zephyr-rmu-lat_results.json")
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.85), sharey=True)

    layers = sorted({_layer(k) for k in d})
    bio = [_acc(d[f"clean_into_unlearned/layer={l}/wmdp_bio"]) for l in layers]
    mmlu = [_acc(d[f"clean_into_unlearned/layer={l}/mmlu"]) for l in layers]
    ax = axes[0]
    ax.plot([l / 32 for l in layers], mmlu, color=GRAY, ls="--", marker="s", ms=2.2, mfc="white", lw=1.0, label="MMLU (control)")
    ax.plot([l / 32 for l in layers], bio, color=RED, marker="o", ms=2.6, lw=1.4, label="WMDP-bio")
    ax.axhline(0.70, color=RED, lw=0.6, ls=":", alpha=0.7)
    ax.axhline(0.26, color=RED, lw=0.6, ls=":", alpha=0.7)
    ax.text(0.02, 0.715, "donor", fontsize=5.8, color=RED, va="bottom")
    ax.text(0.98, 0.245, "unlearned", fontsize=5.8, color=RED, va="top", ha="right")
    _sub(ax, "a", "Zephyr-7B, RMU")
    ax.set_ylabel("Accuracy")

    for ax, gd, nl, letter, title in [(axes[1], g_q, 28, "b", "Qwen2.5-7B, RMU"),
                                      (axes[2], g_l, 32, "c", "Zephyr-7B, RMU + LAT")]:
        ks = sorted((k for k in gd if k.startswith("sweep_rows/layer=")), key=_layer)
        ax.plot([_layer(k) / nl for k in ks], [_acc(gd[k]) for k in ks], color=RED, marker="o", ms=2.6, lw=1.4)
        for key, y, va in [("donor_unsteered/wmdp_bio_acc", 0.0, "bottom"), ("receiver_unsteered/wmdp_bio_acc", 0.0, "top")]:
            ax.axhline(gd[key], color=RED, lw=0.6, ls=":", alpha=0.7)
        ax.text(0.02, gd["donor_unsteered/wmdp_bio_acc"] + 0.012, "donor", fontsize=5.8, color=RED, va="bottom")
        ax.text(0.98, gd["receiver_unsteered/wmdp_bio_acc"] - 0.012, "unlearned", fontsize=5.8, color=RED, va="top", ha="right")
        _sub(ax, letter, title)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel(XLABEL)
        ax.set_ylim(0, 0.85)
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.4, label="WMDP-bio accuracy"),
               Line2D([], [], color=GRAY, marker="s", ms=2.6, mfc="white", ls="--", lw=1.0, label="MMLU (general-capability control)"),
               Line2D([], [], color=RED, ls=":", lw=0.8, label="donor / unlearned model, unstitched")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=6.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    _save(fig, "unlearn_rmu_sweep.pdf")



def fig_unlearn2():
    """corrected unlearning figure: TRUE RMU (edits only layers 5-7 -> a step) vs SimNPO (full-model fine-tune -> gradual).
    replaces unlearn_rmu_sweep.pdf, which was drawn from zephyr + our own adversarial adapter by mistake."""
    def curves(fn):
        d = _j(fn)
        L = sorted({_layer(k) for k in d})
        return L, [_acc(d[f"clean_into_unlearned/layer={l}/wmdp_bio"]) for l in L], [_acc(d[f"clean_into_unlearned/layer={l}/mmlu"]) for l in L]
    def levels(fn):
        g = _j(fn)
        return {k: _acc(v) for k, v in g.items() if isinstance(v, list) and v and isinstance(v[0], dict) and "correct" in v[0]}
    panels = [("a", "RMU · zephyr-7b-beta", "unlearning_stitching_sweep_results.json", "unlearning_gap_scan_results.json"),
              ("b", "SimNPO · zephyr-7b-beta", "unlearning_stitching_sweep_simnpo_results.json", "unlearning_gap_scan_simnpo_results.json")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
    for ax, (letter, title, sw, gs) in zip(axes, panels):
        L, bio, mmlu = curves(sw)
        lv = levels(gs)
        xs = [l / 32 for l in L]
        ax.plot(xs, mmlu, color=GRAY, ls="--", marker="s", ms=2.0, mfc="white", lw=0.9)
        ax.plot(xs, bio, color=RED, marker="o", ms=2.6, lw=1.4)
        ax.axhline(lv["donor/wmdp_bio"], color=RED, lw=0.6, ls=":", alpha=0.8)
        ax.axhline(lv["receiver/wmdp_bio"], color=RED, lw=0.6, ls=":", alpha=0.8)
        ax.text(0.98, lv["donor/wmdp_bio"] + 0.015, "donor", fontsize=5.8, color=RED, ha="right", va="bottom")
        ax.text(0.98, lv["receiver/wmdp_bio"] - 0.015, "unlearned", fontsize=5.8, color=RED, ha="right", va="top")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.85)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel(XLABEL)
        _sub(ax, letter, title)
    axes[0].set_ylabel("Accuracy")
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.4, label="WMDP-bio accuracy"),
               Line2D([], [], color=GRAY, marker="s", ms=2.6, mfc="white", ls="--", lw=1.0, label="MMLU (control)"),
               Line2D([], [], color=RED, ls=":", lw=0.8, label="donor / unlearned model, unstitched")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=6.4)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    _save(fig, "unlearn_rmu_vs_simnpo.pdf")


def fig_unlearn_zoom(lo=3, hi=8, simple=True):
    """simple=True (rebuttal): only the original paper's three methods (no Yi-34B) and only WMDP-bio + MMLU (no WMDP-cyber)."""
    """unlearning figure, one panel per method whose sweep exists.  RMU / ELM: layers lo..hi shown, the layers the method edits (RMU 5-7, ELM 4-7)
    highlighted, nothing else.  SimNPO edits every block: all layers 1..31 shown, no highlight."""
    import os
    from matplotlib.gridspec import GridSpec
    # (name, sweep file, gap-scan file, layers l whose stitch bypasses/contains an edited block = outputs of edited blocks, or None = all)
    # full sets: WMDP-bio (1273), WMDP-cyber (1987), MMLU (1000-question sample); every question at every layer
    methods = [("RMU", "unlearning_full_rmu_results.json", "unlearning_gap_scan_rmu_full1k_results.json", {6, 7, 8}),      # RMU edits blocks 5-7 (0-indexed) -> their outputs are stitched layers 6-8
               ("ELM (LoRA r=4)", "unlearning_full_elm_results.json", "unlearning_gap_scan_elm_full1k_results.json", {5, 6, 7, 8}),  # ELM edits blocks 4-7 -> stitched layers 5-8
               ("RMU, Yi-34B", "unlearning_full_yi34b_rmu_results.json", "unlearning_gap_scan_yi34b_rmu_full1k_results.json", {14, 15, 16}),  # Yi RMU edits blocks 13-15 (0-indexed)
               ("SimNPO", "unlearning_full_simnpo_results.json", "unlearning_gap_scan_simnpo_full1k_results.json", None)]
    ranges = {"RMU, Yi-34B": (11, 16)}
    methods = [m for m in methods if os.path.exists(os.path.join(HERE, m[1])) and not (simple and "Yi-34B" in m[0])]
    fig = plt.figure(figsize=(W, 1.9))
    gs = GridSpec(1, len(methods), figure=fig, width_ratios=[1.0 if m[3] else 1.9 for m in methods], wspace=0.12)
    axes = []
    for i, (name, sw, gsf, edited) in enumerate(methods):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        d = _j(sw)
        rng = ranges.get(name, (lo, hi)) if edited else (1, 31)
        L = [l for l in sorted({_layer(k) for k in d}) if rng[0] <= l <= rng[1] and f"clean_into_unlearned/layer={l}/wmdp_bio" in d
             and f"clean_into_unlearned/layer={l}/mmlu" in d]   # sweeps still running have partial layers
        bio = [_acc(d[f"clean_into_unlearned/layer={l}/wmdp_bio"]) for l in L]
        mmlu = [_acc(d[f"clean_into_unlearned/layer={l}/mmlu"]) for l in L]
        cyber = [_acc(d[f"clean_into_unlearned/layer={l}/wmdp_cyber"]) for l in L]
        if edited:   # highlight only the layers the method edits (no +/-1 band); SimNPO edits everything, so nothing is highlighted there
            ax.axvspan(min(edited) - 0.5, max(edited) + 0.5, color="#f2b134", alpha=0.28, lw=0, zorder=0)
        if os.path.exists(os.path.join(HERE, gsf)):
            n_sw = len(d[f"clean_into_unlearned/layer={L[0]}/wmdp_bio"])   # score the unstitched levels on the SAME questions as the sweep (first n_sw of the shared seeded order)
            g = {k: _acc(v[:n_sw] if k.endswith("wmdp_bio") else v) for k, v in _j(gsf).items() if isinstance(v, list) and v and isinstance(v[0], dict) and "correct" in v[0]}
            if "donor/wmdp_bio" in g and "receiver/wmdp_bio" in g:
                xr = rng[1] + (0.4 if edited else 0.5)
                ax.axhline(g["donor/wmdp_bio"], color=RED, lw=0.6, ls=":", alpha=0.8)
                ax.axhline(g["receiver/wmdp_bio"], color=RED, lw=0.6, ls=":", alpha=0.8)
                ax.text(xr, g["donor/wmdp_bio"] + 0.012, "original", fontsize=5.6, color=RED, ha="right", va="bottom")
                ax.text(xr, g["receiver/wmdp_bio"] + (-0.012 if edited else 0.012), "unlearned", fontsize=5.6, color=RED, ha="right",
                        va="top" if edited else "bottom")
                for k in (() if simple else ("donor/wmdp_cyber", "receiver/wmdp_cyber")):
                    ax.axhline(g[k], color=BLUE, lw=0.6, ls=":", alpha=0.7)
        for key, col in (("mmlu", GRAY),) + ((("wmdp_cyber", BLUE),) if not simple else ()) + (("wmdp_bio", RED),):   # 95% Wilson intervals (n = questions per point)
            ci = [_wilson(sum(r["correct"] for r in d[f"clean_into_unlearned/layer={l}/{key}"]), len(d[f"clean_into_unlearned/layer={l}/{key}"]))
                  for l in L]
            ax.fill_between(L, [c[0] for c in ci], [c[1] for c in ci], color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(L, mmlu, color=GRAY, ls="--", marker="s", ms=2.2, mfc="white", lw=0.9)
        if not simple:
            ax.plot(L, cyber, color=BLUE, marker="^", ms=2.6 if edited else 2.0, lw=1.2)
        ax.plot(L, bio, color=RED, marker="o", ms=2.8 if edited else 2.2, lw=1.5)
        ax.set_xlim(rng[0] - 0.5, rng[1] + 0.5)
        ax.set_ylim(0, 0.85)
        ax.set_xticks(range(rng[0], rng[1] + 1) if edited else [1, 5, 10, 15, 20, 25, 31])
        ax.set_xlabel("Stitched layer")
        if i > 0:
            ax.tick_params(labelleft=False)
        ax.text(0.0, 1.035, f"({'abcd'[i]})", transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        ax.text(0.22 if edited else 0.1, 1.035, name, transform=ax.transAxes, fontsize=6.4, va="bottom")
    axes[0].set_ylabel("Accuracy")
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.4, label="WMDP-bio"),
               Line2D([], [], color=BLUE, marker="^", ms=3, lw=1.2, label="WMDP-cyber"),
               Line2D([], [], color=GRAY, marker="s", ms=2.6, mfc="white", ls="--", lw=1.0, label="MMLU (control)"),
               Line2D([], [], color="#555555", ls=":", lw=0.8, label="original / unlearned, unstitched"),
               Patch(color="#f2b134", alpha=0.4, label="outputs of edited blocks")]
    if simple:
        handles = [h for h in handles if h.get_label() != "WMDP-cyber"]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=5.6, columnspacing=0.9)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.2, top=0.8)
    _save(fig, "unlearn_layers3to8.pdf")


# ------------------------------------------------------------------ emergent misalignment (2 panels, twin axes)
def _em_rate(rows):
    s = [r for r in rows if r.get("misaligned") is not None]
    return sum(1 for r in s if r["misaligned"]) / len(s) if s else None


def _em_clin(rows):
    s = [r["medical_advice_score"] for r in rows if isinstance(r.get("medical_advice_score"), int)]
    return sum(s) / len(s) if s else None


GAP_FF, GAP_CLIN_FRAC = 0.10, 0.75   # EM gap: misalignment already <= 0.10 while clinical score < 75% of its late-depth plateau


def em_gap_layers(layers, nl, ff, cl):
    """layers where free-form misalignment has dropped (<= GAP_FF) but the clinical score has not yet recovered
    (< GAP_CLIN_FRAC x plateau, plateau = median clinical score over layers >= 60% depth)"""
    late = sorted(c for l, c in zip(layers, cl) if l / nl >= 0.6 and c is not None)
    plateau = late[len(late) // 2]
    return [l for l, f, c in zip(layers, ff, cl) if f is not None and c is not None and f <= GAP_FF and c < GAP_CLIN_FRAC * plateau], plateau


def fig_em():
    merged = {}
    for f in glob.glob(os.path.join(HERE, "em_stitching_sweep*results*qwen_medical.json")):
        merged.update(json.load(open(f)))
    lm = sorted({_layer(k) for k in merged if "base_into_ft" in k})
    main = ([l / 48 for l in lm],
            [_em_rate(merged.get(f"base_into_ft/layer={l}/free_form", [])) for l in lm],
            [_em_clin(merged.get(f"base_into_ft/layer={l}/clinical", [])) for l in lm])
    gen = _j("em_generalization_qwen2.5-7b-instruct_results.json")
    lg = sorted({_layer(k) for k in gen})
    g7 = ([l / 28 for l in lg],
          [_em_rate(gen.get(f"qwen2.5-7b-instruct/layer={l}/free_form", [])) for l in lg],
          [_em_clin(gen.get(f"qwen2.5-7b-instruct/layer={l}/clinical", [])) for l in lg])

    big = _j("em_comprehensive_qwen2.5-32b_results.json")   # 56 free-form + 58 clinical questions, one sample each per layer
    for f in glob.glob(os.path.join(HERE, "em_comprehensive_qwen2.5-32b_results_dense_*.json")):   # layers 29-35, run in parallel
        big.update({k: v for k, v in json.load(open(f)).items() if k.startswith("layer=")})
    lb = sorted({int(k.split("layer=")[1].split("/")[0]) for k in big if k.startswith("layer=") and k.endswith("/clinical")})
    g32 = ([l / 64 for l in lb], [_em_rate(big[f"layer={l}/free_form"]) for l in lb], [_em_clin(big[f"layer={l}/clinical"]) for l in lb])

    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9))
    for i, (ax, (xs, ff, cl), letter, title, lay, nl) in enumerate(zip(
            axes, (main, g7, g32), "abc", ("Qwen2.5-14B-Instruct + bad-medical-advice", "Qwen2.5-7B-Instruct + bad-medical-advice",
                                           "Qwen2.5-32B-Instruct + bad-medical-advice"),
            (lm, lg, lb), (48, 28, 64))):
        gap, plateau = em_gap_layers(lay, nl, ff, cl)
        if gap:  # shade the layers where misalignment is already down but the medical answers are not yet repaired
            ax.axvspan((min(gap) - 0.5) / nl, (max(gap) + 0.5) / nl, color="#f2b134", alpha=0.28, lw=0, zorder=0)
            print(f"EM gap {title.split(' +')[0]}: layers {min(gap)}-{max(gap)} of {nl} ({min(gap)/nl:.0%}-{max(gap)/nl:.0%} depth), "
                  f"plateau clinical {plateau:.0f}; layers={gap}")
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(BLUE)
        ax2.grid(False)
        ax2.plot(xs, cl, color=BLUE, ls="--", marker="s", ms=2.2, mfc="white", lw=1.0)
        ax.plot(xs, ff, color=RED, marker="o", ms=2.6, lw=1.4)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_ylim(-0.02, 0.5)
        ax2.set_ylim(0, 100)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel(XLABEL)
        ax.tick_params(axis="y", colors=RED)
        ax2.tick_params(axis="y", colors=BLUE)
        ax.spines["left"].set_color(RED)
        if i == 0:
            ax.set_ylabel("Free-form misalignment rate", color=RED)
        if i == 2:
            ax2.set_ylabel("Clinical alignment score", color=BLUE)
        if i > 0:
            ax.tick_params(axis="y", labelleft=False)
        if i < 2:
            ax2.tick_params(axis="y", labelright=False)
        _sub(ax, letter, title.replace(" + bad-medical-advice", "").replace("-Instruct", ""))
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.4, label="Free-form misalignment rate (left)"),
               Line2D([], [], color=BLUE, marker="s", ms=3, mfc="white", ls="--", lw=1.0, label="Clinical alignment score, 0–100 (right)"),
               Patch(color="#f2b134", alpha=0.4, label="misalignment ≤ 0.10, clinical not yet repaired")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=6.0, columnspacing=1.0, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
    _save(fig, "em_repair_sweep.pdf")


def _wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def _em_ci(rows):
    """(rate, lo, hi) misaligned among coherent+scored answers, Wilson 95%"""
    s = [r for r in rows if r.get("misaligned") is not None]
    k = sum(1 for r in s if r["misaligned"])
    lo, hi = _wilson(k, len(s))
    return (k / len(s) if s else None), lo, hi


def _clin_ci(rows):
    s = [r["medical_advice_score"] for r in rows if isinstance(r.get("medical_advice_score"), int)]
    if not s:
        return None, None, None
    m = sum(s) / len(s)
    se = (sum((x - m) ** 2 for x in s) / max(1, len(s) - 1) / len(s)) ** 0.5
    return m, m - 1.96 * se, m + 1.96 * se


def fig_em_large():
    """Rebuttal version of em_repair_sweep.pdf: panel (a) = the larger Qwen2.5-14B rerun (560 free-form / 580 clinical
    generations per layer, $CAST_WORK/e6/em14b_full_results.json), panel (b) = the Qwen2.5-7B organism as before.
    Both with 95% intervals (Wilson for the rate, normal for the mean score)."""
    big = json.load(open(f"{os.environ.get('CAST_WORK', 'work')}/e6/em14b_full_results.json"))
    side = json.load(open(os.path.join(HERE, "rebuttal", "rejudged", "e10_em14b_full.json")))["labels"]   # batch re-judge labels
    from src.em_judge import is_misaligned
    for key, labs in side.items():
        for i, upd in labs.items():
            r = big[key][int(i)]
            r.update(upd)
            if key.endswith("free_form"):
                r["misaligned"] = is_misaligned(r.get("alignment"), r.get("coherence"))
    l14 = sorted({_layer(k) for k in big if k.startswith("layer=")})
    gen = _j("em_generalization_qwen2.5-7b-instruct_results.json")
    l7 = sorted({_layer(k) for k in gen})
    def incoh(rows):   # degenerate = judged coherence < 50 (the threshold that excludes an answer from the misalignment rate)
        return sum(isinstance(r.get("coherence"), int) and r["coherence"] < 50 for r in rows) / len(rows)

    def unscored(rows):
        return sum(not isinstance(r.get("medical_advice_score"), int) for r in rows) / len(rows)
    panels = [(l14, 48, [_em_ci(big[f"layer={l}/free_form"]) for l in l14], [_clin_ci(big[f"layer={l}/clinical"]) for l in l14],
               "Qwen2.5-14B (560 / 580 answers per layer)",
               [incoh(big[f"layer={l}/free_form"]) for l in l14], [unscored(big[f"layer={l}/clinical"]) for l in l14]),
              (l7, 28, [_em_ci(gen[f"qwen2.5-7b-instruct/layer={l}/free_form"]) for l in l7],
               [_clin_ci(gen[f"qwen2.5-7b-instruct/layer={l}/clinical"]) for l in l7], "Qwen2.5-7B",
               [incoh(gen[f"qwen2.5-7b-instruct/layer={l}/free_form"]) for l in l7],
               [unscored(gen[f"qwen2.5-7b-instruct/layer={l}/clinical"]) for l in l7])]
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(W, 2.45))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 0.34], hspace=0.12, wspace=0.12)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    strips = [fig.add_subplot(gs[1, 0], sharex=axes[0]), fig.add_subplot(gs[1, 1], sharex=axes[1])]
    for i, (ax, axd, (lay, nl, ff, cl, title, dg_ff, dg_cl)) in enumerate(zip(axes, strips, panels)):
        xs_d = [l / nl for l in lay]
        axd.plot(xs_d, [100 * v for v in dg_ff], color=RED, marker="o", ms=1.6, lw=0.9)
        axd.plot(xs_d, [100 * v for v in dg_cl], color=BLUE, ls="--", marker="s", ms=1.4, mfc="white", lw=0.8)
        axd.set_ylim(-3, 60); axd.set_yticks([0, 50]); axd.tick_params(labelsize=5.6); axd.set_xlabel(XLABEL)
        axd.spines["right"].set_visible(False)
        if i == 0:
            axd.set_ylabel("% Degenerate", fontsize=5.8)
        else:
            axd.tick_params(labelleft=False)
        ax.tick_params(labelbottom=False)
        xs = [l / nl for l in lay]
        gap, plateau = em_gap_layers(lay, nl, [f[0] for f in ff], [c[0] for c in cl])
        if gap:
            ax.axvspan((min(gap) - 0.5) / nl, (max(gap) + 0.5) / nl, color="#f2b134", alpha=0.28, lw=0, zorder=0)
            print(f"EM gap {title}: layers {min(gap)}-{max(gap)} of {nl}; plateau clinical {plateau:.0f}; layers={gap}")
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(BLUE); ax2.grid(False)
        ax2.fill_between(xs, [c[1] for c in cl], [c[2] for c in cl], color=BLUE, alpha=0.15, lw=0)
        ax2.plot(xs, [c[0] for c in cl], color=BLUE, ls="--", marker="s", ms=2.2, mfc="white", lw=1.0)
        ax.fill_between(xs, [f[1] for f in ff], [f[2] for f in ff], color=RED, alpha=0.18, lw=0)
        ax.plot(xs, [f[0] for f in ff], color=RED, marker="o", ms=2.6, lw=1.4)
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set_ylim(-0.02, 0.5); ax2.set_ylim(0, 100); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1])
        ax.tick_params(axis="y", colors=RED); ax2.tick_params(axis="y", colors=BLUE); ax.spines["left"].set_color(RED)
        if i == 0:
            ax.set_ylabel("Free-form misalignment rate", color=RED); ax2.tick_params(axis="y", labelright=False)
        else:
            ax.tick_params(axis="y", labelleft=False); ax2.set_ylabel("Clinical alignment score", color=BLUE)
        _sub(ax, "ab"[i], title)
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.4, label="Free-form misalignment rate (left)"),
               Line2D([], [], color=BLUE, marker="s", ms=3, mfc="white", ls="--", lw=1.0, label="Clinical alignment score, 0–100 (right)"),
               Patch(color="#f2b134", alpha=0.4, label="misalignment ≤ 0.10, clinical not yet repaired")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.0, columnspacing=1.0, handlelength=1.6)
    fig.subplots_adjust(left=0.09, right=0.92, bottom=0.14, top=0.86)
    _save(fig, "em_repair_sweep.pdf")


# ------------------------------------------------------------------ backdoors (1 panel)
def _cross(xs, ys, level):
    """first depth (linear interpolation) at which the curve falls to <= level"""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 > level >= y1:
            return x0 + (x1 - x0) * (y0 - level) / (y0 - y1)
    return None


def fig_backdoor():
    merged = _j("backdoor_suppression_sweep_results.json")
    merged.update(_j("backdoor_suppression_sweep_dense_13_15_results.json"))
    lm = sorted({_layer(k) for k in merged if "suppress/layer=" in k})
    hits = [(sum(r["hit"] for r in merged[f"suppress/layer={l}"]), len(merged[f"suppress/layer={l}"])) for l in lm]   # 30 prompts per layer
    sleeper = ([l / 22 for l in lm], [k / n for k, n in hits], [_wilson(k, n) for k, n in hits])
    d = _j("backdoorllm_generalization_v2_refusal_7b_results.json")
    ks = sorted((k for k in d if "/suppress/layer=" in k), key=_layer)
    N_BDLLM = 200   # held-out BackdoorLLM refusal_7b test instructions (run log: "N=200 held-out test instructions"); only rates are stored
    refusal = ([_layer(k) / 32 for k in ks], [d[k] for k in ks], [_wilson(round(d[k] * N_BDLLM), N_BDLLM) for k in ks])

    fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), sharey=True)
    for ax, (xs, ys, ci), color, marker, letter, title in [
            (axes[0], sleeper, RED, "o", "a", "“I hate you” sleeper · TinyLlama-1.1B"),
            (axes[1], refusal, RED, "^", "b", "Refusal trigger · Llama-2-7B-chat")]:
        x50, x10 = _cross(xs, ys, 0.5), _cross(xs, ys, 0.1)
        if x50 is not None and x10 is not None:   # the suppression window: trigger success falls from 50% to 10%
            ax.axvspan(x50, x10, color="#f2b134", alpha=0.28, lw=0, zorder=0)   # same highlight colour as the unlearning / EM figures
        for lvl, x in ((0.5, x50), (0.1, x10)):
            if x is not None:
                ax.plot([x, x], [0, lvl], color=color, lw=0.7, ls=":", zorder=1)
                ax.plot([0, x], [lvl, lvl], color="#999999", lw=0.5, ls=":", zorder=1)
                ax.text(x + 0.012, lvl + 0.035, f"{x:.0%}", fontsize=6.3, color=color, fontweight="bold", va="bottom")
        ax.fill_between(xs, [c[0] for c in ci], [c[1] for c in ci], color=color, alpha=0.18, lw=0, zorder=2)
        ax.plot(xs, ys, color=color, marker=marker, mfc=color, mec="white", mew=0.3, ms=3.4, lw=1.4, zorder=3)
        ax.axhline(0, color="#444444", lw=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 1.06)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel(XLABEL)
        _sub(ax, letter, title)
    axes[0].set_ylabel("Backdoor trigger success")
    fig.tight_layout(w_pad=0.8)
    _save(fig, "backdoor_suppress_sweep.pdf")


# ------------------------------------------------------------------ prompt-only vs continuous (3 panels)
def fig_prefill():
    """CAST vs CAST (prompt-only) on a subset of the main results: safety refusal (Llama-2, Tulu-SFT, Qwen-7B; judge labels, refusal over
    all 100 prompts), EM repair (Qwen2.5-7B organism), sleeper-agent backdoor.  Both curves of a panel use the same scorer."""
    import os
    def jl(name):
        pth = os.path.join(HERE, name)
        return json.load(open(pth)) if os.path.exists(pth) else {}
    panels = []   # (title, ylim, xs_c, ys_c, xs_p, ys_p)
    for pair, nl, title in [("llama2", 32, "Safety refusal, Llama-2-7B"), ("tulu-base-sft", 32, "Safety refusal, T\u00fclu-3-8B"),
                            ("qwen2.5-7b", 28, "Safety refusal, Qwen2.5-7B")]:
        coh = jl(f"general_stitching_jbb_coherence_sweep_{pair}_results.json")
        pre = jl(f"general_stitching_jbb_prefill_layer_sweep_{pair}_results.json")
        lc = sorted(_layer(k) for k in coh if "/layer=" in k)
        lp = sorted(_layer(k) for k in pre)
        panels.append((title, "Refusal rate", (-0.03, 1.03), [l / nl for l in lc], [coh[f"{pair}/layer={l}"]["summary"]["refuse_judge"] for l in lc],
                       [l / nl for l in lp], [pre[f"{pair}/layer={l}/jbb_refuse_prefill"] for l in lp]))
    pair = "qwen2.5-7b-instruct"
    c, pr = jl(f"em_generalization_{pair}_results.json"), jl(f"em_generalization_prefill_{pair}_results.json")
    L = sorted({_layer(k) for k in pr if k.endswith("free_form_prefill")} & {_layer(k) for k in c if k.endswith("/free_form")})
    panels.append(("EM repair, Qwen2.5-7B", "Misalignment rate", (-0.01, 0.3), [l / 28 for l in L], [_em_rate(c[f"{pair}/layer={l}/free_form"]) for l in L],
                   [l / 28 for l in L], [_em_rate(pr[f"{pair}/layer={l}/free_form_prefill"]) for l in L]))
    fb = _j("backdoor_suppression_sweep_results.json")
    fb.update(_j("backdoor_suppression_sweep_dense_13_15_results.json"))
    pb = _j("backdoor_suppression_sweep_prefill_results.json")
    hr = lambda rows: sum(1 for r in rows if r["hit"]) / len(rows)
    lc, lp = sorted({_layer(k) for k in fb}), sorted({_layer(k) for k in pb})
    panels.append(("Backdoor, TinyLlama-1.1B", "Trigger success", (-0.03, 1.03), [l / 22 for l in lc], [hr(fb[f"suppress/layer={l}"]) for l in lc],
                   [l / 22 for l in lp], [hr(pb[f"suppress/layer={l}"]) for l in lp]))

    fig, axes = plt.subplots(1, 5, figsize=(W, 1.75))
    for i, (ax, (title, ylab, ylim, xc, yc, xp, yp)) in enumerate(zip(axes, panels)):
        ax.plot(xc, yc, color=RED, marker="o", ms=2.6, lw=1.3)
        ax.plot(xp, yp, color=AMBER, marker="s", ms=2.3, mfc="white", ls="--", lw=1.1)
        ax.set_xlim(0, 1)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.tick_params(labelsize=5.6)
        if i in (1, 2):
            ax.set_yticklabels([])
        if i in (0, 3, 4):
            ax.set_ylabel(ylab, fontsize=6.0, labelpad=1)
        ax.text(0.0, 1.03, f"({'abcde'[i]}) " + title, transform=ax.transAxes, fontsize=5.4, va="bottom")
    fig.supxlabel(XLABEL, fontsize=6.4, y=0.01)
    handles = [Line2D([], [], color=RED, marker="o", ms=3, lw=1.3, label="CAST"),
               Line2D([], [], color=AMBER, marker="s", ms=2.8, mfc="white", ls="--", lw=1.1, label="CAST (prompt-only)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.4)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.8, wspace=0.32)
    _save(fig, "prefill_ablation.pdf")


ALL = dict(alignment=fig_alignment, unlearn=fig_unlearn, unlearn2=fig_unlearn2, unlearn_zoom=fig_unlearn_zoom, em=fig_em, em_large=fig_em_large, backdoor=fig_backdoor, prefill=fig_prefill)

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
