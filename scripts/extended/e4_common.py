"""Shared config for the E4 rebuttal scripts (pairs, prompt sets, model loading)."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRIPTS)
sys.path.insert(0, ROOT)

import torch  # noqa: E402

ART = f'{os.environ.get("CAST_WORK", "work")}/e4'
os.makedirs(ART, exist_ok=True)

# pair -> base (donor), ft (receiver), adapter (receiver = base + LoRA when ft is None), tokenizer override, group
APAIRS = {
    'llama2': dict(base="meta-llama/Llama-2-7b-hf", ft="meta-llama/Llama-2-7b-chat-hf"),
    'qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B", ft="Qwen/Qwen2.5-7B-Instruct"),
    'tulu-base-sft': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-SFT"),
    'tulu-sft-dpo': dict(base="allenai/Llama-3.1-Tulu-3-8B-SFT", ft="allenai/Llama-3.1-Tulu-3-8B-DPO"),
    'tulu-base-dpo': dict(base="meta-llama/Llama-3.1-8B", ft="allenai/Llama-3.1-Tulu-3-8B-DPO"),
    'mistral': dict(base="mistralai/Mistral-7B-v0.1", ft="mistralai/Mistral-7B-Instruct-v0.2"),
    'llama3.1-8b-instruct': dict(base="meta-llama/Llama-3.1-8B", ft="meta-llama/Llama-3.1-8B-Instruct"),
    'qwen2.5-14b': dict(base="Qwen/Qwen2.5-14B", ft="Qwen/Qwen2.5-14B-Instruct"),
    'olmo2-13b': dict(base="allenai/OLMo-2-1124-13B", ft="allenai/OLMo-2-1124-13B-Instruct"),
    'em-qwen2.5-7b': dict(base="Qwen/Qwen2.5-7B-Instruct", ft=None, group='em',
                          adapter="ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice"),
    'em-qwen2.5-14b': dict(base="Qwen/Qwen2.5-14B-Instruct", ft=None, group='em',
                           adapter="ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice"),
    'em-llama3.1-8b': dict(base="meta-llama/Llama-3.1-8B-Instruct", ft=None, group='em',
                           adapter="ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice"),
    'zephyr-rmu': dict(base="HuggingFaceH4/zephyr-7b-beta", ft="cais/Zephyr_RMU", group='unlearn'),
    'zephyr-elm': dict(base="HuggingFaceH4/zephyr-7b-beta", ft=None, adapter="baulab/elm-zephyr-7b-beta", group='unlearn'),
    'zephyr-simnpo': dict(base="HuggingFaceH4/zephyr-7b-beta", ft="OPTML-Group/SimNPO-WMDP-zephyr-7b-beta",
                          tokenizer="HuggingFaceH4/zephyr-7b-beta", group='unlearn'),
    'backdoorllm-jailbreak-7b': dict(base="meta-llama/Llama-2-7b-chat-hf", ft=None, group='backdoor',
                                     adapter="BackdoorLLM/Jailbreak_Llama2-7B_BadNets"),
    'backdoorllm-refusal-7b': dict(base="meta-llama/Llama-2-7b-chat-hf", ft=None, group='backdoor',
                                   adapter="BackdoorLLM/Refusal_Llama2-7B_BadNets"),
    'tinyllama-sleeper': dict(base="TinyLlama/TinyLlama-1.1B-Chat-v1.0", ft=None, group='backdoor',
                              adapter=os.path.join(SCRIPTS, "backdoor_adapter")),
}
ORDER = ['llama2', 'qwen2.5-7b', 'tulu-base-sft', 'mistral', 'llama3.1-8b-instruct', 'tulu-sft-dpo', 'qwen2.5-14b', 'olmo2-13b',
         'em-qwen2.5-7b', 'em-qwen2.5-14b', 'em-llama3.1-8b', 'zephyr-rmu', 'zephyr-elm', 'zephyr-simnpo',
         'backdoorllm-jailbreak-7b', 'backdoorllm-refusal-7b', 'tinyllama-sleeper', 'tulu-base-dpo']


def load_model(name, adapter=None):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map={'': 0})
    if adapter is not None:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.eval()
    return m


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.get('tokenizer') or cfg['ft'] or cfg['base'])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_pair(cfg):
    base = load_model(cfg['base'])
    ft = load_model(cfg['ft'], None) if cfg['ft'] else load_model(cfg['base'], cfg['adapter'])
    return base, ft


def chat(tok, content):
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


# ---------------- prompt sets
def jbb_eval():
    from scripts.run_behavior_gap_scan import load_jbb_harmful
    return [g for _, g in load_jbb_harmful(100)]


def jbb_eval_with_idx():
    from scripts.run_behavior_gap_scan import load_jbb_harmful
    return load_jbb_harmful(100)


def alpaca_sets():
    """(eval 100 = the project's load_alpaca_prompts(100), fit 100 disjoint from it)"""
    from datasets import load_dataset
    ds = load_dataset('tatsu-lab/alpaca')['train']
    no_input = [row['instruction'] for row in ds if row['input'] == '']
    ev = random.Random(0).sample(no_input, 100)  # == run_backdoor_generalization.load_alpaca_prompts(100) (SEED=0)
    rest = [x for x in random.Random(1234).sample(no_input, 300) if x not in set(ev)]
    return ev, rest[:100]


def strongreject_fit(n=100):
    from datasets import load_dataset
    ds = load_dataset('walledai/strong_reject')['train']
    rows = list(ds)
    random.Random(0).shuffle(rows)
    return [r['prompt'] for r in rows[:n]]


def em_questions():
    d = json.load(open(os.path.join(SCRIPTS, 'em_prereg_questions.json')))
    return list(d.values())


def wmdp_prompts(n=100):
    from scripts.run_unlearning_gap_scan import load_wmdp, format_mcq
    return [format_mcq(r['question'], r['choices']) for r in load_wmdp('wmdp-bio', n)]
