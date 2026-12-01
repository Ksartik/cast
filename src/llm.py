import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch.nn as nn
from torch.func import functional_call
from typing import Union, List
import torch

class SteerableLLM(nn.Module):
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-hf",
        steering_layer_indices: List[int] = [10],
        temperature: float = 0.7,
        torch_dtype=None,
        load_in_8bit: bool = False,
        tokenizer_name: str = None,   # optional: load the tokenizer from another repo (e.g. unlearned checkpoints that ship weights only)
    ):
        super().__init__()
        # Load model & tokenizer
        self.model_name = model_name
        # torch_dtype=None (default) preserves every existing caller's
        # behavior exactly (from_pretrained's own fp32-unless-specified
        # default). Opt-in only -- added for larger models (e.g. 14B+)
        # where a base+donor pair in fp32 no longer fits comfortably on one
        # GPU the way every 7-8B pair used elsewhere in this repo does.
        load_kwargs = {'device_map': 'balanced'}
        if torch_dtype is not None:
            load_kwargs['torch_dtype'] = torch_dtype
        # load_in_8bit=False (default) preserves every existing caller's
        # behavior exactly. Opt-in for 30B+ pairs (e.g. Qwen2.5-32B, ~64GB/copy
        # bf16, ~128GB for a donor+receiver pair) that don't fit even in bf16
        # on a single GPU and multi-GPU device_map room isn't available --
        # bitsandbytes int8 roughly halves footprint again (~32GB/copy). Only
        # affects weight storage/matmul precision, not this project's actual
        # patching mechanism: every active sweep uses vector_type='secant',
        # which reads real hidden-state activations via forward hooks
        # (capture_hook/reverse_steer_output_hook in model_diff_steerer.py),
        # never touches self.params directly -- that path is only exercised by
        # vector_type='tangent', which is unused by any current script. Still
        # genuinely new precision territory for this project's causal-patching
        # claims and MUST be smoke-tested (real generation, read the raw text)
        # before trusting a full sweep, same discipline as the gpt-oss rollout.
        if load_in_8bit:
            load_kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs.pop('torch_dtype', None)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        # device_map='balanced' silently spills layers to CPU when the GPU is short of memory at load time (another
        # job loading at the same moment) -- results stay correct but generation runs ~10x slower (an OLMo-13B
        # baseline took 10h instead of ~2h). Fail fast instead; the queue runner requeues on this message.
        # Set ALLOW_CPU_OFFLOAD=1 to permit it deliberately.
        _dm = getattr(self.model, 'hf_device_map', None)
        if _dm and any(str(v) in ('cpu', 'disk') for v in _dm.values()) and not os.environ.get('ALLOW_CPU_OFFLOAD'):
            raise RuntimeError(f"CPU_OFFLOAD: {model_name} was partly placed on CPU/disk because the GPU was short of "
                               f"memory at load time; refusing to continue (10x slowdown). Retry when memory is free.")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name, padding_side='left', add_eos_token=False)
        self.tokenizer.padding_side = 'left'
        self.model.eval()
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.sampling_temperature = temperature
        
        self.params = {k: v.detach() for k, v in self.model.named_parameters()}
        
        self.steering_layer_indices = steering_layer_indices
        self.num_steering_layers = len(steering_layer_indices)
        
        if 'llama7b' in self.model_name or 'Llama-2-' in self.model_name or \
            'TinyLlama' in self.model_name or \
            'gemma-2' in self.model_name or 'Mistral-7B' in self.model_name or \
            'Qwen2.5' in self.model_name or 'Qwen2' in self.model_name or \
            'Llama-3.1' in self.model_name or 'Meta-Llama-3-8B' in self.model_name or \
            'OLMo-2' in self.model_name or 'Mistral-Small' in self.model_name or 'Yi-34B' in self.model_name or \
            'gpt-oss' in self.model_name or \
            'zephyr' in self.model_name.lower():
            # zephyr-7b-beta and its RMU-unlearned counterpart (cais/Zephyr_RMU)
            # are both plain MistralForCausalLM checkpoints -- same
            # .model.embed_tokens / .model.layers layout as the
            # Mistral-7B-v0.1 branch above, just under a different repo
            # naming convention that doesn't literally contain "Mistral-7B".
            #
            # OLMo-2-13B (Olmo2ForCausalLM) also lands in this same branch --
            # confirmed against the pinned transformers==4.51.3 source that
            # Olmo2Model exposes the identical .embed_tokens/.layers attribute
            # names, and Olmo2Attention the same o_proj/q_proj submodule names,
            # as LlamaModel/LlamaAttention. OLMo2's real architectural
            # differences from Llama (post-norm instead of pre-norm, QK-norm
            # on q/k projections) live entirely INSIDE each decoder layer's
            # own forward() -- invisible to a forward hook registered at the
            # whole-layer boundary (see model_diff_steerer.py's capture_hook),
            # so they don't require any change here.
            #
            # gpt-oss-{20b,120b} (GptOssForCausalLM, a sparse MoE architecture)
            # also lands here -- confirmed via direct inspection of the
            # installed transformers source (this family requires
            # transformers>=4.55, run under a separate act_add_gptoss conda
            # env, NOT this project's pinned 4.51.3) that GptOssModel exposes
            # the identical .embed_tokens/.layers attribute names, and
            # GptOssAttention the same q_proj/k_proj/v_proj/o_proj submodule
            # names, as LlamaModel/LlamaAttention. The MoE routing (32 local
            # experts, top-4 per token) lives entirely inside each decoder
            # layer's own MLP submodule, invisible to a forward hook at the
            # whole-layer boundary, same reasoning as OLMo2's differences
            # above -- NOT YET smoke-tested at N=1 (GPU room wasn't available
            # when this was added); MUST smoke-test before trusting a full
            # sweep on this family, per this project's standing discipline
            # for a new-architecture allowlist addition.
            self.input_layer = self.model.model.embed_tokens
            self.steering_layers = [self.model.model.layers[layer_idx-1] for layer_idx in steering_layer_indices]
            self.steering_params = [{k: v for k, v in self.params.items() if ('model.embed' in k) or (any([(f'model.layers.{i}.' in k) \
                                        for i in range(layer_idx+1)]))} for layer_idx in steering_layer_indices]
            
            self.steering_in_dims = [self.model.model.layers[layer_idx-1].self_attn.o_proj.out_features for layer_idx in steering_layer_indices]
            self.steering_out_dims = [self.model.model.layers[layer_idx].self_attn.q_proj.in_features for layer_idx in steering_layer_indices]
        else:
            raise NotImplementedError
            
        
    def get_layers_params_steering(self, layers):
        return [{k: v for k, v in params.items() if any([(f'model.layers.{i}.' in k) for i in layers_i])} \
                    for layers_i, params in zip(layers, self.steering_params)]
        
    def set_steering_params(self, params=None, requires_grad=False):
        if params is not None:
            for k, v in params.items():
                self.params[k] = v
            
        for k, v in self.model.named_parameters():
            for param in self.steering_params:
                if k in param:
                    v.requires_grad_(requires_grad)
                 
    def get_steering_params(self):
        return [{k: v for k, v in self.model.named_parameters() if k in params_steering} for params_steering in self.steering_params]

    def get_params(self, keys):
        return [v for k, v in self.model.named_parameters() if k in keys]

    def functional_forward(self, params=None, inputs=None):
        return functional_call(self.model, self.params if params is None else params, 
                               kwargs={k: v for k, v in inputs.items()} if inputs is None else inputs)
    
    def forward(self, *args, **kwargs):
        return self.model.forward(*args, **kwargs)
    
    def generate(self, decode=True, *args, **kwargs):
        generated_ids = self.model.generate(*args, **kwargs)
        prompt_length = kwargs['input_ids'].shape[1]
        
        if decode:
            return self.tokenizer.batch_decode(generated_ids[:, prompt_length:])
        return generated_ids[:, prompt_length:]
        
    def register_input_hook(self, hook_fn):
        return self.input_layer.register_forward_hook(hook_fn)
            
    def make_peft(self, peft_config):
        from peft import get_peft_model
        self.model = get_peft_model(self.model, peft_config)
        
    def register_steering_hooks(self, hook_fn):
        return [layer.register_forward_hook(hook_fn(layer_idx)) for layer_idx, layer in zip(self.steering_layer_indices, self.steering_layers)]
            