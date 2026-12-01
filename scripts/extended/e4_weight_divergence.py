"""E4 (rebuttal, i7q6 Q2/W3): per-block weight change between every base/ft pair used in the paper.

Extends scripts/analyze_weight_divergence.py (rmu/backdoor/pirate only) to all pairs, streaming one tensor at a time from
the safetensors shards (no full state dict in RAM).  LoRA receivers (EM organisms, ELM, BackdoorLLM, TinyLlama sleeper)
are handled exactly: dW = scale * B @ A from the adapter file, ||W|| from the base shards.

Per block b (0-indexed decoder block; the project's stitch layer l hooks the OUTPUT of block l-1, so stitching at layer l
leaves blocks l..L-1 to the receiver):
  rel_attn  = ||dW_attn||_F / ||W_attn||_F   (q,k,v,o stacked; Frobenius over the group, not a mean of per-matrix ratios)
  rel_mlp   = ||dW_mlp||_F  / ||W_mlp||_F    (gate,up,down)
  rel_block = same over attn+mlp; norms (layernorm / qk-norm gains) reported separately
  abs_*     = ||dW||_F
  mean_matrix_rel = mean over the block's matrices of ||dW||/||W||  (the old script's statistic, for continuity)
Cumulative, keyed by stitch layer l = 0..L:
  frac_energy_downstream[l] = sum_{b>=l} ||dW_b||^2 / sum_b ||dW_b||^2     (blocks only, attn+mlp+norm)
  frac_norm_downstream[l]   = sum_{b>=l} ||dW_b||   / sum_b ||dW_b||
  frac_rel_downstream[l]    = sum_{b>=l} rel_b      / sum_b rel_b           (scale-free variant)

    python scripts/extended/e4_weight_divergence.py [pair ...]      (default: all; skips pairs whose json exists)
Output: scripts/extended/e4_weight_divergence_<pair>.json
"""
import json
import math
import os
import re
import sys
import time

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
torch.set_num_threads(16)

# pair -> (base repo, ft repo or None, adapter repo/path or None)
PAIRS = {
    # general (safety + open-ended behaviors) -- scripts/run_general_stitching_layer_sweep.py PAIRS
    'llama2': ("meta-llama/Llama-2-7b-hf", "meta-llama/Llama-2-7b-chat-hf", None),
    'qwen2.5-7b': ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", None),
    'tulu-base-sft': ("meta-llama/Llama-3.1-8B", "allenai/Llama-3.1-Tulu-3-8B-SFT", None),
    'tulu-sft-dpo': ("allenai/Llama-3.1-Tulu-3-8B-SFT", "allenai/Llama-3.1-Tulu-3-8B-DPO", None),
    'tulu-base-dpo': ("meta-llama/Llama-3.1-8B", "allenai/Llama-3.1-Tulu-3-8B-DPO", None),
    'mistral': ("mistralai/Mistral-7B-v0.1", "mistralai/Mistral-7B-Instruct-v0.2", None),
    'llama3.1-8b-instruct': ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", None),
    'qwen2.5-14b': ("Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-14B-Instruct", None),
    'olmo2-13b': ("allenai/OLMo-2-1124-13B", "allenai/OLMo-2-1124-13B-Instruct", None),
    'qwen2.5-32b': ("Qwen/Qwen2.5-32B", "Qwen/Qwen2.5-32B-Instruct", None),
    'olmo2-32b': ("allenai/OLMo-2-0325-32B", "allenai/OLMo-2-0325-32B-Instruct", None),
    'mistral-small-24b': ("mistralai/Mistral-Small-24B-Base-2501", "mistralai/Mistral-Small-24B-Instruct-2501", None),
    # emergent misalignment organisms (receiver = instruct + LoRA)
    'em-qwen2.5-7b': ("Qwen/Qwen2.5-7B-Instruct", None, "ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice"),
    'em-qwen2.5-14b': ("Qwen/Qwen2.5-14B-Instruct", None, "ModelOrganismsForEM/Qwen2.5-14B-Instruct_bad-medical-advice"),
    'em-qwen2.5-32b': ("Qwen/Qwen2.5-32B-Instruct", None, "ModelOrganismsForEM/Qwen2.5-32B-Instruct_bad-medical-advice"),
    'em-llama3.1-8b': ("meta-llama/Llama-3.1-8B-Instruct", None, "ModelOrganismsForEM/Llama-3.1-8B-Instruct_bad-medical-advice"),
    # unlearning (donor = original zephyr, receiver = unlearned)
    'zephyr-rmu': ("HuggingFaceH4/zephyr-7b-beta", "cais/Zephyr_RMU", None),
    'zephyr-elm': ("HuggingFaceH4/zephyr-7b-beta", None, "baulab/elm-zephyr-7b-beta"),
    'zephyr-simnpo': ("HuggingFaceH4/zephyr-7b-beta", "OPTML-Group/SimNPO-WMDP-zephyr-7b-beta", None),
    'zephyr-rmu-lat': ("HuggingFaceH4/zephyr-7b-beta", "LLM-LAT/zephyr7b-beta-rmu-lat-unlearn-wmdp-bio-cyber", None),
    'yi34b-rmu': ("01-ai/Yi-34B-Chat", "cais/Yi-34B-Chat_RMU", None),
    # backdoors (donor = clean, receiver = backdoored)
    'backdoorllm-jailbreak-7b': ("meta-llama/Llama-2-7b-chat-hf", None, "BackdoorLLM/Jailbreak_Llama2-7B_BadNets"),
    'backdoorllm-refusal-7b': ("meta-llama/Llama-2-7b-chat-hf", None, "BackdoorLLM/Refusal_Llama2-7B_BadNets"),
    'tinyllama-sleeper': ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", None, os.path.join(SCRIPTS, "backdoor_adapter")),
}
DEFAULT_ORDER = ['llama2', 'qwen2.5-7b', 'tulu-base-sft', 'tulu-sft-dpo', 'mistral', 'llama3.1-8b-instruct', 'qwen2.5-14b',
                 'olmo2-13b', 'em-qwen2.5-7b', 'em-qwen2.5-14b', 'em-llama3.1-8b', 'zephyr-rmu', 'zephyr-elm', 'zephyr-simnpo',
                 'backdoorllm-jailbreak-7b', 'backdoorllm-refusal-7b', 'tinyllama-sleeper', 'tulu-base-dpo', 'zephyr-rmu-lat',
                 'em-qwen2.5-32b', 'qwen2.5-32b', 'olmo2-32b', 'mistral-small-24b', 'yi34b-rmu']

ATTN = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
MLP = ('gate_proj', 'up_proj', 'down_proj')


def group_of(key):
    if any(f'.{m}.' in key for m in ATTN) and key.endswith('weight'):
        return 'attn'
    if any(f'.{m}.' in key for m in MLP) and key.endswith('weight'):
        return 'mlp'
    if 'norm' in key:
        return 'norm'
    if key.endswith('bias') and 'self_attn' in key:   # Qwen q/k/v biases
        return 'attn_bias'
    return 'other'


def block_of(key):
    m = re.search(r'\.layers\.(\d+)\.', key)
    return int(m.group(1)) if m else None


class Shards:
    """lazy tensor access over a safetensors checkpoint (single file or sharded)"""

    def __init__(self, repo):
        path = repo if os.path.isdir(repo) else snapshot_download(repo, local_files_only=True)
        idx = os.path.join(path, 'model.safetensors.index.json')
        if os.path.exists(idx):
            wm = json.load(open(idx))['weight_map']
        else:
            files = [f for f in os.listdir(path) if f.endswith('.safetensors')]
            assert files, f"no safetensors in {path}"
            wm = {}
            for f in files:
                with safe_open(os.path.join(path, f), 'pt') as h:
                    for k in h.keys():
                        wm[k] = f
        self.path, self.wm, self.handles = path, wm, {}

    def keys(self):
        return list(self.wm.keys())

    def get(self, k):
        f = self.wm[k]
        if f not in self.handles:
            self.handles[f] = safe_open(os.path.join(self.path, f), 'pt')
        return self.handles[f].get_tensor(k)


def lora_deltas(adapter):
    """{base param key: dW (float32)} from a PEFT LoRA adapter"""
    path = adapter if os.path.isdir(adapter) else snapshot_download(adapter, local_files_only=True)
    cfg = json.load(open(os.path.join(path, 'adapter_config.json')))
    r, alpha = cfg['r'], cfg['lora_alpha']
    scale = alpha / math.sqrt(r) if cfg.get('use_rslora') else alpha / r
    sd = {}
    with safe_open(os.path.join(path, 'adapter_model.safetensors'), 'pt') as h:
        for k in h.keys():
            sd[k] = h.get_tensor(k)
    out = {}
    for k, A in sd.items():
        if '.lora_A.' not in k:
            continue
        B = sd[k.replace('.lora_A.', '.lora_B.')]
        mod = k.split('.lora_A.')[0]          # base_model.model.model.layers.N.self_attn.q_proj
        base_key = mod.replace('base_model.model.', '', 1) + '.weight'
        out[base_key] = scale * (B.float() @ A.float())
    other = [k for k in sd if '.lora_' not in k]
    if other:
        print(f"  WARNING: adapter has non-LoRA tensors (modules_to_save?), ignored: {other[:5]}", flush=True)
    return out, dict(r=r, alpha=alpha, rslora=bool(cfg.get('use_rslora')), scale=scale,
                     layers_to_transform=cfg.get('layers_to_transform'), target_modules=cfg.get('target_modules'))


def run(pair):
    base_repo, ft_repo, adapter = PAIRS[pair]
    out_path = os.path.join(HERE, f'e4_weight_divergence_{pair}.json')
    if os.path.exists(out_path):
        print(f"[{pair}] exists, skip", flush=True)
        return
    t0 = time.time()
    print(f"[{pair}] base={base_repo} ft={ft_repo} adapter={adapter}", flush=True)
    base = Shards(base_repo)
    lora_meta = None
    if adapter is not None:
        deltas, lora_meta = lora_deltas(adapter)
        keys = sorted(base.keys())
        ft = None
    else:
        ft = Shards(ft_repo)
        keys = sorted(set(base.keys()) & set(ft.keys()))
        only = sorted(set(base.keys()) ^ set(ft.keys()))
        if only:
            print(f"  keys in only one checkpoint ({len(only)}): {only[:6]}", flush=True)

    acc = {}   # block -> group -> dict(d2, w2, rels[])
    nonblock = []
    shape_mismatch = []
    for i, k in enumerate(keys):
        W = base.get(k).float()
        if ft is not None:
            Wf = ft.get(k).float()
            if Wf.shape != W.shape:  # e.g. resized vocab: compare the overlapping rows
                shape_mismatch.append([k, list(W.shape), list(Wf.shape)])
                n = min(W.shape[0], Wf.shape[0])
                W, Wf = W[:n], Wf[:n]
            D = Wf - W
            del Wf
        else:
            D = deltas.get(k)
            if D is None:
                D = torch.zeros(1)
        d2 = float((D.double() ** 2).sum()) if D.numel() > 1 or D.abs().sum() > 0 else 0.0
        w2 = float((W.double() ** 2).sum())
        b = block_of(k)
        if b is None:
            nonblock.append(dict(key=k, rel=math.sqrt(d2 / w2) if w2 > 0 else None, abs=math.sqrt(d2)))
        else:
            g = group_of(k)
            a = acc.setdefault(b, {}).setdefault(g, dict(d2=0.0, w2=0.0, rels=[]))
            a['d2'] += d2
            a['w2'] += w2
            a['rels'].append(math.sqrt(d2 / w2) if w2 > 0 else 0.0)
        del W, D
        if i % 100 == 0:
            print(f"  [{pair}] {i}/{len(keys)} tensors  {time.time() - t0:.0f}s", flush=True)
    if adapter is not None:
        unmatched = [k for k in deltas if k not in set(keys)]
        if unmatched:
            print(f"  WARNING: {len(unmatched)} adapter deltas without a base key: {unmatched[:4]}", flush=True)

    L = max(acc) + 1
    blocks = []
    for b in range(L):
        g = acc.get(b, {})

        def tot(names, field):
            return sum(g[n][field] for n in names if n in g)
        row = dict(block=b)
        for name, members in (('attn', ['attn', 'attn_bias']), ('mlp', ['mlp']), ('norm', ['norm']),
                              ('block', ['attn', 'attn_bias', 'mlp'])):
            d2, w2 = tot(members, 'd2'), tot(members, 'w2')
            row[f'rel_{name}'] = math.sqrt(d2 / w2) if w2 > 0 else 0.0
            row[f'abs_{name}'] = math.sqrt(d2)
        rels = [r for n in ('attn', 'mlp') if n in g for r in g[n]['rels']]
        row['mean_matrix_rel'] = sum(rels) / len(rels) if rels else 0.0
        row['energy'] = tot(['attn', 'attn_bias', 'mlp', 'norm'], 'd2')
        blocks.append(row)
    E = sum(r['energy'] for r in blocks) or 1.0
    N = sum(math.sqrt(r['energy']) for r in blocks) or 1.0
    R = sum(r['rel_block'] for r in blocks) or 1.0
    cum = []
    for l in range(L + 1):   # stitch layer l -> receiver keeps blocks l..L-1
        down = blocks[l:]
        cum.append(dict(stitch_layer=l,
                        frac_energy_downstream=sum(r['energy'] for r in down) / E,
                        frac_norm_downstream=sum(math.sqrt(r['energy']) for r in down) / N,
                        frac_rel_downstream=sum(r['rel_block'] for r in down) / R))
    argmax_rel = max(range(L), key=lambda b: blocks[b]['rel_block'])
    argmax_abs = max(range(L), key=lambda b: blocks[b]['abs_block'])
    out = dict(pair=pair, base=base_repo, ft=ft_repo, adapter=adapter, lora=lora_meta, num_blocks=L,
               indexing="block = 0-indexed decoder block; stitch layer l (project convention) hooks block l-1's output, "
                        "so blocks l..L-1 are downstream of a stitch at layer l",
               blocks=blocks, cumulative=cum, nonblock=nonblock, shape_mismatch=shape_mismatch,
               argmax_rel_block=argmax_rel, argmax_abs_block=argmax_abs,
               total_block_energy=E, seconds=time.time() - t0)
    json.dump(out, open(out_path, 'w'), indent=1)
    print(f"[{pair}] done in {time.time() - t0:.0f}s  L={L}  argmax rel block={argmax_rel} abs block={argmax_abs}", flush=True)
    for r in blocks:
        print(f"   b{r['block']:2d} rel attn={r['rel_attn']:.4f} mlp={r['rel_mlp']:.4f} block={r['rel_block']:.4f} "
              f"down={cum[r['block']]['frac_energy_downstream']:.3f}", flush=True)


if __name__ == '__main__':
    for p in (sys.argv[1:] or DEFAULT_ORDER):
        try:
            run(p)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{p}] FAILED: {type(e).__name__}: {e}", flush=True)
