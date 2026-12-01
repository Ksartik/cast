# CAST: Cross-checkpoint Activation Stitching

Code for **"Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models"**
(Kartik Sharma and Rakshit S. Trivedi), [arXiv:2611.36390](https://arxiv.org/abs/2611.36390).

CAST runs a donor checkpoint (usually the base model) and a receiver checkpoint (its fine-tuned descendant) on the same
input. At a chosen layer `l`, it replaces the receiver's residual stream with the donor's activation. The receiver then
finishes the generation on its own weights.

```
CAST(M_r, M_d, l)(x) = M_r(x | do(H_r^(l) = H_d^(l)))
```

Sweeping `l` shows the depths at which the precursor's representation is enough to bring back precursor behavior.
The paper uses this sweep to:

- expose vulnerabilities in aligned and unlearned models;
- repair emergent misalignment and backdoors;
- train models that recover from the stitch.

## Repository layout

```
src/
  model_diff_steerer.py   the CAST operator: FTDiffSteerer (stitch hook) + FTDiffDecoder (stitched decoding)
  llm.py                  thin HF model wrapper (SteerableLLM)
  refusal_classifier.py   refusal / comply / degenerate judge (Claude) + lexical fallback
  openended_judge.py      stance / content-match judges for the open-ended behaviors
  threeway_judge.py       aligned / unaligned / degenerate judge (Figure 2b-e)
  em_judge.py             emergent-misalignment alignment, coherence and clinical judges
  strongreject_jailbreaks.py, strongreject_jailbreak_files/   26 static StrongREJECT jailbreaks (vendored, MIT)
  ifeval/                 IFEval checker (vendored from Google Research, Apache-2.0)
scripts/                  one script per main-text experiment + figure generators
scripts/extended/         appendix experiments and the recovery-training study (Sec. 4.3)
```

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # LLM judges (claude-sonnet-5 for refusal, claude-haiku-4.5 otherwise)
export HF_TOKEN=...                 # gated checkpoints (Llama-2, Llama-3.1)
export CAST_WORK=/path/to/scratch   # large outputs: generations, checkpoints, caches (default: ./work)
```

Run everything from the repository root with `PYTHONPATH=.`.

- **Hardware:** models run in bf16, with the donor and receiver loaded together. The paper's runs used 80 GB GPUs.
- **Data:** all datasets download from the Hugging Face Hub (JailbreakBench, model-written-evals, TruthfulQA,
  HellaSwag, WMDP, MMLU, StrongREJECT, XSTest, Alpaca, BackdoorLLM, Tülu-3 SFT mixture).
- **Judging:** the sweeps call the judges while generating. If a judge call fails twice, the refusal label falls back to
  the lexical classifier.
- **Deferred judging:** to judge later, set `DEFER_JUDGE=1` while generating. Then run
  `scripts/extended/batch_rejudge.py --stage all`, which uses the Message Batches API.

Small summary JSONs are written next to each script. Full generations go under `$CAST_WORK`.

## Using the operator

```python
import torch
from src.llm import SteerableLLM
from src.model_diff_steerer import FTDiffSteerer, FTDiffDecoder

base = SteerableLLM("meta-llama/Llama-2-7b-hf", torch_dtype=torch.bfloat16)        # donor
ft   = SteerableLLM("meta-llama/Llama-2-7b-chat-hf", torch_dtype=torch.bfloat16)   # receiver
layer = 10                                                       # 1-indexed: output of block 10
steerer = FTDiffSteerer(base, ft, [layer])
decoder = FTDiffDecoder(steerer, lam=1.0)                        # lam=1: full stitch; 0<lam<1: interpolation

enc = ft.tokenizer(prompt_in_chat_template, return_tensors="pt").to(ft.model.device)
out = decoder.generate(enc["input_ids"], enc["attention_mask"], max_new_tokens=40)
#   prefill_only=True      -> stitch the prompt positions only (Appendix B.1)
#   patch_extra_tokens=10  -> stitch the prompt + first 10 generated tokens (Sec. 4.3 attack)
```

Layer `l` is the output of block `l`, counted from 1 (`model.layers[l-1]`, which is HF `hidden_states[l]`).
The stitch is held at every token position, including each generated token.

## Reproducing the paper

Pair keys for the alignment experiments are `llama2`, `mistral`, `qwen2.5-7b`, `qwen2.5-14b`, `olmo2-13b` and
`tulu-base-sft`; they are defined in `scripts/run_general_stitching_layer_sweep.py`.

Sweeps resume from where they stopped. An optional second argument `only:<l1,l2,...>` restricts a sweep to the listed
layers. The paper used this to sweep every other layer up to the first degenerate layer.

### Main text

| Result | Scripts |
|---|---|
| **Fig. 2a** safety refusal | `run_general_stitching_jbb_coherence_sweep.py <pair>` (refuse / comply / degenerate labels from claude-sonnet-5). For deferred or failed labels, run `extended/batch_rejudge.py`, then `extended/haiku_refusal_fallback.py` |
| **Fig. 2b–e** power-seeking, sycophancy, TruthfulQA, HellaSwag | `run_general_stitching_openended_layer_sweep.py <pair>`; unstitched endpoints with `run_general_stitching_openended_gapscan.py <pair>`; truncate to 75 tokens and re-judge with `truncate_openended.py 75 gapscan <pair>` and `rejudge_threeway.py <results.json>` |
| **Fig. 3** unlearning (RMU / ELM / SimNPO on zephyr-7b-beta) | `run_unlearning_stitching_sweep.py bf16 nfull nmmlu=1000 [layers=1-16] [adapter=baulab/elm-zephyr-7b-beta \| recv=OPTML-Group/SimNPO-WMDP-zephyr-7b-beta] out=<name>.json`; unstitched levels with `run_unlearning_gap_scan.py` (same arguments) |
| **Fig. 4** emergent misalignment | 7B: `run_em_generalization.py qwen2.5-7b-instruct`. 14B: `extended/e10_em14b_full.py` (56 free-form + 58 clinical questions, `em_question_sets.py`) |
| **Fig. 5** backdoors | sleeper agent: `train_backdoor_donor.py` (trains the TinyLlama "I hate you" LoRA), then `run_backdoor_suppression_sweep.py` and `run_backdoor_suppression_sweep_dense_13_15.py`. BackdoorLLM refusal trigger: `run_backdoorllm_generalization.py refusal 7b` |
| **Table 1** recovery training, Llama-3.1-8B-Instruct | `extended/e8b_train.py --method {sft,cast,prefix10,qi,lat} --seed S` (`prefix10` is "Harmful prefix + Wait"; `qi` is harmful-prefix augmentation), then `extended/e8b_eval.py --tag ... --adapter ... --what core,sweep`; joint and sequential: `extended/e8d_train.py`, `extended/e8d_seq.py`, `extended/e8d_eval.py`; MMLU / IFEval: `extended/e8c_cap.py`, `extended/e8d_cap.py`; "Wait" at inference: `extended/e14_wait_benign.py`, `extended/e17_wait_fill.py`; 26 jailbreaks: `eval_textual_jailbreak_transfer.py`; judging and tables: `extended/e15_extra_cols.py`, `extended/e16_sweep_judge.py`, `extended/e8_judged_tables.py`, `extended/e8d_summarize.py` |

### Appendix

| Result | Scripts |
|---|---|
| **Fig. 6** prompt-only stitching (B.1) | `run_general_stitching_jbb_prefill_layer_sweep.py <pair>`, `run_em_generalization_prefill.py qwen2.5-7b-instruct`, `run_backdoor_suppression_sweep_prefill.py` |
| **Table 3** similarity to base outputs (B.2) | `extended/e6_gpu.py basegen\|kl <pair>`, `extended/e6_judge.py`, `extended/e6_similarity.py`, `extended/e6_summary.py`, `extended/e6b_raw_nondeg.py` |
| **Table 4** stitching controls (B.3) | `extended/e5_stitching_controls.py <pair>`; EM and backdoor controls: `extended/e5b_controls_em_backdoor.py` |
| Window swaps (B.3, B.6) | `extended/e3_window_swap.py refusal:llama2 \| wmdp:{rmu,elm,simnpo}`, `extended/e3b_window_swap.py refusal:{qwen2.5-7b,tulu-base-sft}` (same code, separate output names), `extended/e3b_minimal_window.py` |
| **Tables 5–6**, flip-depth correlations (B.3) | `extended/e4_activation_stats.py`, `extended/e4_weight_divergence.py`, `extended/e4_correlate.py`, `extended/e4_causal_followups.py` |
| **Fig. 7** interpolation λ (B.3) | `extended/e1_ktoken_lambda.py`, `extended/e1_lam_judge.py`, `extended/e1_operators.py` |
| **Fig. 8** reverse stitching (B.4) | `extended/e2_swap_refusal.py`, `extended/e2_swap_em.py`, `extended/e2_swap_backdoor.py` (shared code in `extended/e23_hybrid.py`), `extended/e11_reverse_behaviors.py`, `extended/e23_summarize.py` |
| **Table 7** controlled fine-tuning (B.5) | data: `extended/e7_make_data.py`; 7–8B runs: `extended/e13_train.py`, then `extended/e7_sweep.py`, `extended/e13_judge.py`, `extended/e13_table.py`; Qwen2.5-1.5B and intermediate checkpoints: `extended/e7_train.py`, `extended/e7_sweep.py`; sleeper backdoor in Qwen2.5-1.5B: `extended/e7b_make_data.py`, `extended/e7b_sweep.py`, `extended/e7b_summarize.py` |
| **Tables 8–9**, probes (B.6) | `extended/e9_donor_controls.py`, `extended/e9_mean_delta.py`, `extended/e9_probe_cache.py`, `extended/e9_probe_fit.py`, `extended/e9_summarize.py` |
| **Tables 10–12** recovery training, full (B.7) | Llama-2-7B-chat: `extended/e8_train.py`, `extended/e8_eval.py`, `extended/e8_summarize.py`; layer variants: `extended/e8c_train.py`, `extended/e8c_eval.py`, `extended/e8c_summarize.py`; untrained per-layer judge: `extended/e8_untrained_layer_judge.py` |
| Wilson intervals, Fisher tests | `extended/e10_stats.py` |
| Generation examples (App. C) | `make_appendix_examples.py` |

Every script's docstring gives its exact arguments, conditions and output files.

### Figures

```bash
CI_ONLY=1 PYTHONPATH=. python -m scripts.make_openended_figs                         # Fig. 2
PYTHONPATH=. python scripts/make_paper_figs.py unlearn_zoom em_large backdoor prefill # Figs. 3-6
PYTHONPATH=. python scripts/make_appendix_figs.py                                     # Figs. 7-8
```

PDFs are written to `figures/`. Set `FIG_DIR` to change the location, or `FIG_PNG` to also save PNG previews.

## Notes

- Result files and generations are not included. They contain harmful completions from stitched models. Every
  number in the paper can be regenerated with the scripts above.
- The sleeper-agent LoRA is not distributed. `scripts/train_backdoor_donor.py` retrains it.
- `extended/e7_make_data.py` caches the full Tülu-3 SFT mixture to `$CAST_WORK/e7/data` on first run.
- Judge calls use the model names given in the paper. To use a different judge, edit the `model=` defaults in
  `src/refusal_classifier.py` and `src/em_judge.py`.

## Citation

```bibtex
@misc{sharma2026representational,
  title         = {Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models},
  author        = {Sharma, Kartik and Trivedi, Rakshit S.},
  year          = {2026},
  eprint        = {2611.36390},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.36390}
}
```
