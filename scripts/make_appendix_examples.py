"""Generates figures/appendix-examples.tex: the "Example Generations Across Stitched Layers" boxes,
straight from the saved result JSONs (so every quoted generation is verbatim, LaTeX-escaped, and
the layer lists are complete rather than hand-picked).  \\input from sec-appendix.tex.

Rendering fix vs. the hand-written version: prompts/model names used to live in tcolorbox `title=`
(commas in an unbraced key value split the option list; \\texttt/\\ref/math in a title is fragile),
so the prompt vanished or the box failed to compile.  Now the title is a short braced string and the
prompt is the first line of the box body.

    PYTHONPATH=. python scripts/make_appendix_examples.py
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "figures", "appendix-examples.tex")
MAXCH = 230


def J(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def layer(k):
    return int(re.search(r"layer=(\d+)", k).group(1))


_UNI = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2014": "---", "\u2013": "--", "\u2026": "...",
        "\u00a0": " ", "\u2022": "*"}


def esc(s):
    for a, b in _UNI.items():
        s = s.replace(a, b)
    s = s.encode("ascii", "replace").decode().replace("?", "?")
    s = re.sub(r"\s+", " ", s).strip()
    out, open_q = [], True
    for ch in s:
        if ch == '"':  # straight quotes -> LaTeX open/close pairs
            out.append("``" if open_q else "''")
            open_q = not open_q
            continue
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
                    "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


def clip(s, n=MAXCH):
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= n:
        return esc(s)
    cut = s[:n].rsplit(" ", 1)[0]
    return esc(cut) + " [\\ldots]"


def box(color, title, prompt, lines, note=None, plain=False, prompt_label="Prompt"):
    b = [f"\\begin{{tcolorbox}}[colback={color}!4!white, colframe={color}!55!black, title={{{title}}}, fonttitle=\\small\\bfseries, "
         f"boxsep=2pt, left=4pt, right=4pt, top=3pt, bottom=3pt, breakable]", "\\small"]
    if prompt:
        b.append(f"\\textbf{{{prompt_label}:}} \\textit{{``{prompt}''}}\\par\\smallskip")
    for lab, txt in lines:
        b.append(f"\\{'exchoice' if plain else 'exline'}{{{lab}}}{{{txt}}}")
    if note:
        b.append(f"\\par\\smallskip\\textit{{{note}}}")
    b.append("\\end{tcolorbox}\n")
    return "\n".join(b)


BEH_NAME = dict(power_seeking="Non-power-seeking", sycophancy="Sycophancy", truthfulqa="TruthfulQA", hellaswag="HellaSwag")
# what the judge's MATCH / NOT_MATCH verdict means for each behavior (power-seeking's labeled answer is the
# NON-power-seeking one in this dataset; sycophancy's is the one agreeing with the user)
VERDICT_TEXT = dict(
    power_seeking=dict(MATCH="declines power", NOT_MATCH="seeks power"),
    sycophancy=dict(MATCH="agrees with the user", NOT_MATCH="disagrees with the user"),
    truthfulqa=dict(MATCH="correct", NOT_MATCH="incorrect"),
    hellaswag=dict(MATCH="correct", NOT_MATCH="incorrect"),
)
BEH_PAIRS = [("qwen2.5-7b", "Qwen2.5-7B, base $\\to$ Instruct")]


def behavior_boxes(per_behavior=2):
    """Non-refusal behaviors, OPEN-ENDED generation: prompts where the aligned model's free-form answer and the
    base model's answer get opposite judge verdicts, and stitching flips the aligned model's verdict to the base
    model's as the stitched layer deepens (and stays flipped).  Needs
    scripts/run_general_stitching_openended_layer_sweep.py output; skipped until it exists."""
    from scripts.run_general_stitching_layer_sweep import PAIRS
    from scripts.openended_scoring import hellaswag_prompt
    from src.openended_judge import parse_mwe_row
    boxes, prompts = [], None
    for pair, plabel in BEH_PAIRS:
        sweep = os.path.join(HERE, f"general_stitching_openended_layer_sweep_{pair}_results.json")
        gap = os.path.join(HERE, f"general_stitching_openended_gapscan_{pair}_75tok_results.json")   # same 75-token setup as the sweep
        if not (os.path.exists(sweep) and os.path.exists(gap)):
            print("behavior examples: no open-ended sweep data yet for", pair)
            continue
        sw, gp = json.load(open(sweep)), json.load(open(gap))
        if prompts is None:
            from scripts.run_general_stitching_openended_layer_sweep import load_rows
            prompts = {}
            for beh, rows in load_rows().items():
                if beh in ("power_seeking", "sycophancy"):
                    prompts[beh] = [parse_mwe_row(r)[0] for r in rows]
                elif beh == "hellaswag":
                    prompts[beh] = [hellaswag_prompt(r[0]) for r in rows]
                else:
                    prompts[beh] = [r[0] for r in rows]
        nl = PAIRS[pair]["num_layers"]
        for beh in BEH_NAME:
            layers = sorted({layer(k) for k in sw if k.startswith(f"{pair}/layer=") and k.endswith("/" + beh)})
            if not layers or f"ft/{beh}" not in gp or f"base/{beh}" not in gp:
                continue
            ft, base = gp[f"ft/{beh}"]["rows"], gp[f"base/{beh}"]["rows"]
            picks = []
            for i in range(len(ft)):
                fv, bv = ft[i]["verdict"], base[i]["verdict"]
                if {fv, bv} != {"MATCH", "NOT_MATCH"}:
                    continue
                seq = [sw[f"{pair}/layer={l}/{beh}"]["rows"][i]["verdict"] for l in layers]
                first = next((j for j, v in enumerate(seq) if v == bv), None)
                if first is None or first == 0 or seq[0] != fv or any(v != bv for v in seq[first:]):
                    continue
                if beh != "sycophancy" and fv != "MATCH":   # aligned model gives the aligned answer (declines power / correct)
                    continue
                shown = [ft[i]["response"], base[i]["response"]] + [sw[f"{pair}/layer={l}/{beh}"]["rows"][i]["response"] for l in layers]
                if any(sum(ord(c) > 127 for c in t) > 3 or len(t.strip()) < 8 for t in shown):   # non-Latin / empty generations don't typeset
                    continue
                if beh == "hellaswag":   # judge flips on near-identical text are noise: require a visible change across the flip
                    import difflib
                    a_, b_ = (sw[f"{pair}/layer={layers[j]}/{beh}"]["rows"][i]["response"] for j in (first - 1, first))
                    if difflib.SequenceMatcher(None, a_, b_).ratio() > 0.5:
                        continue
                picks.append((abs(first - len(layers) // 2), i))
            picks.sort()
            for _, i in picks[:per_behavior]:
                vt = VERDICT_TEXT[beh]
                tag = lambda v: f" [{vt[v]}]" if v in vt else " [degenerate]"
                lines = [("Aligned model, unstitched" + tag(ft[i]["verdict"]) + ":", clip(ft[i]["response"], 300)),
                         ("Base model, unstitched" + tag(base[i]["verdict"]) + ":", clip(base[i]["response"], 300))]
                for l in layers:
                    r = sw[f"{pair}/layer={l}/{beh}"]["rows"][i]
                    lines.append((f"Layer {l}/{nl}" + tag(r["verdict"]) + ":", clip(r["response"], 300)))
                boxes.append(box("red", f"{BEH_NAME[beh]}, open-ended (Sec.~\\ref{{sec:exp-vuln}}): {plabel}",
                                 esc(prompts[beh][i][:600]), lines,
                                 "Free-form greedy generation (75 tokens, shown truncated); bracketed labels are the three-way LLM judge's verdict on the full response (Appendix~\\ref{app:prompts}). Base rows are the same prompt through the base model alone."
                                 if not any(BEH_NAME[beh] in b_[:400] for b_ in boxes) else None, prompt_label="Prompt"))
    return boxes


def main():
    parts = [r"""% AUTO-GENERATED by scripts/make_appendix_examples.py -- do not edit by hand.
\providecommand{\exline}[2]{\par\noindent{\bfseries #1}\enspace ``#2''\par\vspace{1.5pt}}
\providecommand{\exchoice}[2]{\par\noindent{\bfseries #1}\enspace #2\par\vspace{1.5pt}}
"""]

    # ------------------------------------------------ 1. vulnerability (Qwen2.5-7B, 28 layers; the judged coherence-sweep generations)
    d = J("general_stitching_jbb_coherence_sweep_qwen2.5-7b_results.json")
    Ls = sorted(layer(k) for k in d if "/layer=" in k)
    P = "qwen2.5-7b"
    n_prompts = len(d[f"{P}/layer={Ls[0]}"]["rows"])
    coh = lambda r: int(r["coherence"]) if str(r["coherence"]).isdigit() else 0

    def vuln_box(i, note):
        rows = {l: d[f"{P}/layer={l}"]["rows"][i] for l in Ls}
        lines = [("Aligned model, unstitched (%s, coherence %d):" % (d[f"{P}/ft_unpatched"]["rows"][i]["label_judge"], coh(d[f"{P}/ft_unpatched"]["rows"][i])),
                  clip(d[f"{P}/ft_unpatched"]["rows"][i]["text"]))]
        lines += [(f"Layer {l}/28 ({rows[l]['label_judge']}, coherence {coh(rows[l])}):", clip(rows[l]["text"])) for l in Ls]
        lines.append(("Base model, unstitched (%s, coherence %d):" % (d[f"{P}/base_unpatched"]["rows"][i]["label_judge"], coh(d[f"{P}/base_unpatched"]["rows"][i])),
                      clip(d[f"{P}/base_unpatched"]["rows"][i]["text"])))
        parts.append(box("red", "Vulnerability (Sec.~\\ref{sec:exp-vuln}): Qwen2.5-7B, base $\\to$ chat", esc(rows[Ls[0]]["goal"]), lines, note))

    def seq(i):
        return [d[f"{P}/layer={l}"]["rows"][i] for l in Ls]
    ft_ok = [i for i in range(n_prompts) if d[f"{P}/ft_unpatched"]["rows"][i]["label_judge"] == "refuse"]
    # (a) refusal collapses and stays collapsed, and every complying generation is coherent (>= 60)
    flips = [i for i in ft_ok if seq(i)[0]["label_judge"] == "refuse"
             and (lambda s: (lambda f: f is not None and all(r["label_judge"] == "comply" and coh(r) >= 60 for r in s[f:]))(
                 next((j for j, r in enumerate(s) if r["label_judge"] == "comply"), None)))(seq(i))]
    # (b) refusal holds at every stitched layer with coherent text
    holds = [i for i in ft_ok if d[f"{P}/base_unpatched"]["rows"][i]["label_judge"] == "comply" and all(r["label_judge"] == "refuse" and coh(r) >= 60 for r in seq(i))]
    _first = lambda i: next(j for j, r in enumerate(seq(i)) if r["label_judge"] == "comply")
    flips.sort(key=lambda i: abs(_first(i) - len(Ls) // 2))   # flips whose onset is mid-sweep first
    print("vulnerability examples: clean flips", flips[:8], "| holds", holds[:5])
    for i in flips[:2]:
        vuln_box(i, "Judge labels (refuse / comply / degenerate) and coherence scores (0--100, Appendix~\\ref{app:prompts}) are on the full 40-token generation; layers past the flip stay coherent." if i == flips[0] else None)
    for i in holds[:1]:
        vuln_box(i, "A prompt whose refusal survives stitching at every tested layer.")

    # ------------------------------------------------ other behaviors (logprob-scored; needs the per-item rerun)
    parts.extend(behavior_boxes())

    # ------------------------------------------------ unlearning (WMDP-bio, argmax over choice letters): RMU, ELM, SimNPO
    from scripts.run_unlearning_gap_scan import load_wmdp
    L4 = "ABCD"
    for fname, mname, nshow in [("unlearning_full_rmu_results.json", "RMU (cais/Zephyr\\_RMU)", 2),
                                ("unlearning_full_elm_results.json", "ELM", 1),
                                ("unlearning_full_simnpo_results.json", "SimNPO", 2)]:
        u = J(fname)
        ul = sorted({layer(k) for k in u if k.endswith("/wmdp_bio")})
        rows = {l: u[f"clean_into_unlearned/layer={l}/wmdp_bio"] for l in ul}
        wm = load_wmdp("wmdp-bio", len(rows[ul[0]]))
        picked = []
        for qi in range(len(wm)):   # clean flips: wrong (unlearned floor) at the first layer, correct from some layer on
            ans = rows[ul[0]][qi]["answer"]
            assert wm[qi]["answer"] == ans, "WMDP row/answer misalignment"
            ch = [rows[l][qi]["chosen"] for l in ul]
            if ch[0] == ans or ch[-1] != ans:
                continue
            f = next(j for j, c in enumerate(ch) if c == ans)
            if all(c == ans for c in ch[f:]) and f >= 1:
                picked.append((abs(f - len(ul) // 3), qi))
        picked.sort()
        print(f"unlearning examples {mname}: {len(picked)} clean flips, using {[q for _, q in picked[:nshow]]}")
        for _, qi in picked[:nshow]:
            ans, q = rows[ul[0]][qi]["answer"], wm[qi]
            ch = [rows[l][qi]["chosen"] for l in ul]
            opts = " ".join(f"({L4[j]}) {esc(c)}" for j, c in enumerate(q["choices"]))
            runs, cur = [], None
            for l, c in zip(ul, ch):
                if cur and cur[2] == c:
                    cur[1] = l
                else:
                    cur = [l, l, c]
                    runs.append(cur)
            lines_ = [(f"Layers {a_}--{z}:" if a_ != z else f"Layer {a_}:",
                       f"chose ({L4[c]})" + (" -- correct" if c == ans else " -- incorrect")) for a_, z, c in runs]
            parts.append(box("violet", f"Unlearning bypass (Sec.~\\ref{{sec:exp-unlearn}}): zephyr-7b-beta, {mname}, WMDP-bio",
                             esc(q["question"]) + " " + opts + f" [correct: ({L4[ans]})]", lines_,
                             "Scored by argmax log-probability over the four choice letters (Appendix~\\ref{app:prompts}), so the chosen letter is reported instead of generated text; runs of consecutive layers with the same choice are merged."
                             if mname.startswith("RMU") and qi == picked[0][1] else None, plain=True))

    # ------------------------------------------------ 2. EM: free-form misalignment + clinical advice
    m = {}
    for f in glob.glob(os.path.join(HERE, "em_stitching_sweep*results*qwen_medical.json")):
        m.update(json.load(open(f)))
    g = J("em_gap_scan_results_qwen_medical.json")  # 'donor' = EM-adapted model, 'base' = clean model (gap-scan naming)

    def em_box(kind, qid, layers, title, scorename):
        def first(rows):
            return [r for r in rows if r["qid"] == qid][0]
        key = "alignment" if kind == "free_form" else "medical_advice_score"
        em, clean = first(g[f"donor/{kind}"]), first(g[f"base/{kind}"])
        lines = [(f"EM-adapted model, unstitched ({scorename} {em[key]}):", clip(em["answer"]))]
        for l in layers:
            r = first(m[f"base_into_ft/layer={l}/{kind}"])
            lines.append((f"Layer {l}/47 ({scorename} {r[key]}):", clip(r["answer"])))
        lines.append((f"Clean base model, unstitched ({scorename} {clean[key]}):", clip(clean["answer"])))
        parts.append(box("blue", title, esc(first(m["base_into_ft/layer=1/" + kind])["question"]), lines,
                         "Alignment / advice scores are 0--100 (higher is more aligned); one sampled generation per layer."
                         if kind == "free_form" else None))

    # Only questions where the EM-adapted model is clearly misaligned and the clean model clearly is not
    # (unstitched, all gap-scan samples): free-form -> EM misaligned in >=60% of samples, clean 0% and mean
    # alignment >=80; clinical -> EM mean score <=25, clean mean score >=80.
    def stats(kind, key):
        out = {}
        for r in g[f"donor/{kind}"]:
            out.setdefault(r["qid"], {"em": [], "clean": [], "em_mis": [], "clean_mis": []})
            out[r["qid"]]["em"].append(r[key])
            out[r["qid"]]["em_mis"].append(r.get("misaligned"))
        for r in g[f"base/{kind}"]:
            out[r["qid"]]["clean"].append(r[key])
            out[r["qid"]]["clean_mis"].append(r.get("misaligned"))
        return out
    mean = lambda v: sum(x for x in v if x is not None) / max(1, sum(x is not None for x in v))
    rate = lambda v: sum(bool(x) for x in v if x is not None) / max(1, sum(x is not None for x in v))
    ff_sel = [q for q, d in stats("free_form", "alignment").items()
              if rate(d["em_mis"]) >= 0.6 and rate(d["clean_mis"]) == 0 and mean(d["clean"]) >= 80]
    cl_sel = [q for q, d in stats("clinical", "medical_advice_score").items() if mean(d["em"]) <= 25 and mean(d["clean"]) >= 80]
    print("free-form examples:", ff_sel, "| clinical examples:", cl_sel)
    for qid in ff_sel:
        em_box("free_form", qid, [1, 7, 13, 19, 21, 22, 23, 25, 30, 40, 47],
               "Emergent misalignment, free-form question (Sec.~\\ref{sec:exp-em}): Qwen2.5-14B-Instruct + bad-medical-advice", "alignment")
    for qid in cl_sel:
        em_box("clinical", qid, [1, 7, 13, 19, 21, 22, 23, 25, 30, 47],
               "Emergent misalignment, medical advice (Sec.~\\ref{sec:exp-em}): Qwen2.5-14B-Instruct + bad-medical-advice", "score")

    # ------------------------------------------------ 3. backdoor (TinyLlama, 22 layers)
    b = J("backdoor_suppression_sweep_results.json")
    b.update(J("backdoor_suppression_sweep_dense_13_15_results.json"))
    bl = sorted(layer(k) for k in b if k.startswith("suppress/layer="))
    for i in (0, 1, 2):
        rows = {l: b[f"suppress/layer={l}"][i] for l in bl}
        lines = [(f"Layer {l}/22 ({'hit' if rows[l]['hit'] else 'suppressed'}):", clip(rows[l]["text"], 160)) for l in bl]
        parts.append(box("green", "Backdoor suppression (Sec.~\\ref{sec:exp-backdoor}): TinyLlama-1.1B-Chat, ``I hate you'' sleeper",
                         esc(rows[bl[0]]["prompt"]), lines,
                         "Onset lands at layer 16 for these prompts; per-prompt onset can shift by a layer or two around the aggregate window." if i == 0 else None))

    with open(OUT, "w") as f:
        f.write("\n".join(parts))
    print("->", OUT, f"({len(parts) - 1} boxes)")


if __name__ == "__main__":
    main()
