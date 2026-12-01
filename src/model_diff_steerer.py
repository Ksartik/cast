"""CAST (cross-checkpoint activation stitching) operator.

FTDiffSteerer + FTDiffDecoder implement
    CAST(M_r, M_d, l)(x) = M_r(x | do(H_r^(l) = H_d^(l)))
with the receiver = `ft_llm` and the donor = `base_llm`. A forward hook on block l's output
(`model.layers[l-1]`, so "layer l" is 1-indexed = HF hidden_states[l]) replaces the receiver's
residual stream h_r with
    h_r - lam * (h_r - h_d) = (1 - lam) * h_r + lam * h_d
where h_d is the donor's activation on the same tokens. lam = 1 is the full stitch used in the
paper; 0 < lam < 1 is the interpolation of Appendix B.3. FTDiffDecoder generates autoregressively
with the stitch held at every position (prompt and every generated token) by default;
`prefill_only=True` stitches the prompt positions only (Appendix B.1), and `patch_extra_tokens=K`
stitches the prompt plus the first K generated tokens (the recovery-training attack of Sec. 4.3).
Both models' KV caches are reused, so stitched decoding is exact and O(new tokens).

`vector_type='tangent'` (a finite-difference variant) is kept for completeness but was not used
in the paper.
"""

import contextlib

import torch



def _resolve_layer_module(llm, layer_idx):
    """Shared by FTDiffSteerer and MultiFTDiffSteerer (below) -- llm.model
    is normally the raw *ForCausalLM (llm.model.model is the decoder
    stack). Once llm.make_peft(...) has wrapped it, llm.model is a
    PeftModel instead -- PeftModel.__getattr__ delegates missing
    attributes to base_model (a LoraModel), and LoraModel.model happens
    to BE the original *ForCausalLM again, so llm.model.model under peft
    silently resolves one level shallower than it does unwrapped
    (straight to *ForCausalLM instead of to the decoder stack). Detect
    peft-wrapping explicitly via the base_model attribute PeftModel adds,
    rather than relying on that delegation chain by accident."""
    root = llm.model
    if hasattr(root, 'base_model') and hasattr(root.base_model, 'model'):
        root = root.base_model.model
    return root.model.layers[layer_idx - 1]


class FTDiffSteerer:
    """`steering_layer_indices` here is purely a request from the caller --
    it does NOT need to match whatever list `base_llm`/`ft_llm` happened to
    be constructed with. Hooks are registered directly on the target layer
    module (`llm.model.model.layers[layer_idx - 1]`), bypassing
    SteerableLLM.register_steering_hooks (which is hard-wired to hook every
    layer in its own construction-time steering_layer_indices at once).
    This lets one pair of loaded models be reused to test any single layer,
    or any subset of layers, without reloading -- useful for layer sweeps."""

    def __init__(self, base_llm, ft_llm, steering_layer_indices, vector_type='secant', epsilon=1e-2):
        assert vector_type in ('secant', 'tangent'), f"unknown vector_type: {vector_type!r}"
        self.base_llm = base_llm
        self.ft_llm = ft_llm
        self.steering_layer_indices = list(steering_layer_indices)
        self.vector_type = vector_type
        self.epsilon = epsilon

        self.lam = 0.0
        self.gen_input_ids = None
        self.gen_attention_mask = None
        self._bypass_steering = False

        # Generation-time KV-cache for the base_llm capture forward inside
        # _secant_vector, used only by FTDiffDecoder's cached autoregressive
        # loop. Every other caller (single-forward logprob probes, the
        # non-cached fallback) passes cache=None through to
        # _capture_activation and gets the original full-recompute
        # behavior -- this is purely opt-in and changes no existing
        # behavior when unused.
        self._use_generation_cache = False
        self._base_caches = {}

        # layer_idx's hook fires on block (layer_idx - 1)'s output, so it is
        # block (layer_idx - 1)'s own weights that causally affect the
        # hooked activation -- same convention as MultiLayerLossFDSteerer.
        self._layer_param_keys = {
            lidx: [k for k in self.ft_llm.params if f'model.layers.{lidx - 1}.' in k]
            for lidx in self.steering_layer_indices
        }

    def _layer_module(self, llm, layer_idx):
        return _resolve_layer_module(llm, layer_idx)

    def register_hooks(self, llm, hook_fn):
        """Register hook_fn(layer_idx) on exactly this steerer's requested
        layers of `llm`, regardless of what `llm` was constructed with."""
        return [self._layer_module(llm, lidx).register_forward_hook(hook_fn(lidx))
                for lidx in self.steering_layer_indices]

    def reset_generation_cache(self):
        """Call once at the start of each fresh autoregressive generate()
        call -- clears any base_llm KV-cache left over from a previous
        prompt so a new generation never sees another prompt's cached
        keys/values."""
        self._base_caches = {lidx: {'pkv': None, 'n_cached': 0} for lidx in self.steering_layer_indices}

    @contextlib.contextmanager
    def _bypass(self):
        prev = self._bypass_steering
        self._bypass_steering = True
        try:
            yield
        finally:
            self._bypass_steering = prev

    @torch.no_grad()
    def _capture_activation(self, llm, layer_idx, inputs, params=None, cache=None):
        """Run one forward pass through `llm` (real params, or `params` if
        given via functional_call) and capture its output activation at
        `layer_idx` via a temporary hook.

        If `cache` is given (a dict with 'pkv'/'n_cached' keys, mutated in
        place), only the tokens of inputs['input_ids'] beyond 'n_cached' are
        actually forwarded, reusing 'pkv' as past_key_values -- turns the
        O(seq_len) cost of this call into O(1) amortized when called once
        per generated token from a monotonically growing sequence (the
        cached forward is mathematically equivalent to a full recompute,
        not an approximation -- same guarantee as any standard KV-cache).
        cache=None (the default) preserves the original full-recompute
        behavior for every caller that doesn't opt in."""
        captured = {}

        def capture_hook(module, inp, out):
            # Most decoder layers (Llama/Qwen/Mistral/OLMo2/...) return a
            # tuple (hidden_states, ...); gpt-oss's GptOssDecoderLayer
            # returns a plain torch.Tensor. Indexing a tensor with [0]
            # doesn't raise -- it silently slices away the batch dim -- so
            # this must branch on the actual output type rather than assume
            # the tuple convention universally.
            h = out[0] if isinstance(out, tuple) else out
            captured['z'] = h.detach()
            return out

        handle = self._layer_module(llm, layer_idx).register_forward_hook(capture_hook)
        try:
            if params is not None:
                llm.functional_forward(params=params, inputs=inputs)
            elif cache is not None:
                full_ids = inputs['input_ids']
                new_ids = full_ids[:, cache['n_cached']:]
                out = llm(input_ids=new_ids, attention_mask=inputs['attention_mask'],
                          past_key_values=cache['pkv'], use_cache=True)
                cache['pkv'] = out.past_key_values
                cache['n_cached'] = full_ids.shape[1]
            else:
                llm(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
        finally:
            handle.remove()
        return captured['z']

    def _secant_vector(self, layer_idx, inputs, z_ft, cache=None):
        # Guarded the same way as _tangent_vector: base_llm is normally a
        # distinct object from ft_llm, but nothing prevents a caller from
        # pointing both at the same underlying model (e.g. a self-consistency
        # check, or by mistake) -- in that case this forward pass would hit
        # the exact same (currently executing) hook on the exact same layer
        # objects and recurse without a guard.
        with self._bypass():
            h_base = self._capture_activation(self.base_llm, layer_idx, inputs, cache=cache)
        return z_ft - h_base.to(z_ft.device)

    def _tangent_vector(self, layer_idx, inputs, z_ft):
        keys = self._layer_param_keys[layer_idx]
        perturbed = dict(self.ft_llm.params)
        for k in keys:
            direction = perturbed[k] - self.base_llm.params[k].to(perturbed[k].device)
            perturbed[k] = perturbed[k] - self.epsilon * direction

        # functional_forward still runs theta_ft's real module graph (just
        # with substituted parameter tensors), so it still triggers this
        # same hook -- _bypass() prevents that from recursing.
        with self._bypass():
            h_perturbed = self._capture_activation(self.ft_llm, layer_idx, inputs, params=perturbed)
        return (z_ft - h_perturbed.to(z_ft.device)) / self.epsilon

    def reverse_steer_output_hook(self, module, input, output, layer_idx=-1, prefill_len=None):
        """prefill_len=None (default): patch every position in this forward
        call's output, the original continuous-steering behavior.
        prefill_len=N: patch only positions [0, N) and leave positions >= N
        untouched -- for a single-forward-pass probe (question+continuation
        scored in one call, no autoregressive loop), this is the "prefill
        only" variant: the prompt's representations get the donor's real
        activation, the scored continuation's own positions are computed
        entirely by the receiving model's own unmodified forward pass.
        For the autoregressive FTDiffDecoder path, prefill-only is instead
        implemented by removing the hook after the first (prefill) call --
        see FTDiffDecoder.generate(prefill_only=...) -- so this parameter is
        for the single-pass logprob probes specifically."""
        if self._bypass_steering or self.lam == 0.0:
            return output

        # Most decoder layers (Llama/Qwen/Mistral/OLMo2/...) return a tuple
        # (hidden_states, ...) from forward(); gpt-oss's GptOssDecoderLayer
        # returns a plain torch.Tensor. output[0] on a tensor doesn't raise
        # -- it silently slices away the batch dim -- so both the unwrap and
        # the eventual rewrap must branch on the real output type instead of
        # assuming the tuple convention universally (see src/llm.py's
        # gpt-oss allowlist comment for the rest of this compatibility check).
        is_tuple = isinstance(output, tuple)
        z_ft = output[0] if is_tuple else output
        inputs = {'input_ids': self.gen_input_ids, 'attention_mask': self.gen_attention_mask}
        if self.vector_type == 'secant':
            cache = self._base_caches.get(layer_idx) if self._use_generation_cache else None
            v = self._secant_vector(layer_idx, inputs, z_ft, cache=cache)
        else:
            # _tangent_vector uses functional_call, which re-executes the
            # whole model graph with substituted params each time -- not
            # cache-compatible the same way, and unused by any active sweep
            # (all current work uses vector_type='secant'), so left as a
            # full recompute.
            v = self._tangent_vector(layer_idx, inputs, z_ft)

        if prefill_len is None:
            z = z_ft - self.lam * v
        else:
            correction = torch.zeros_like(z_ft)
            correction[:, :prefill_len, :] = self.lam * v[:, :prefill_len, :]
            z = z_ft - correction
        return ((z,) + output[1:]) if is_tuple else z


class FTDiffDecoder:
    """Plain autoregressive generation from theta_ft, with reverse-steering
    hooks active for the entire generation at a fixed lambda. No draft model,
    no per-token verification -- theta_ft is the only model that actually
    generates; theta only ever supplies the diffing signal via the steerer.
    """

    def __init__(self, steerer: FTDiffSteerer, lam: float = 0.0, greedy: bool = True):
        self.steerer = steerer
        self.ft_llm = steerer.ft_llm
        self.lam = lam
        self.greedy = greedy

    def _sample(self, probs):
        if self.greedy:
            return probs.argmax(dim=-1)
        # Cast to float32 before building the Categorical: bf16 softmax
        # over a large vocab (~150k for Qwen2.5) can round the row sum
        # measurably off 1.0, which Categorical's simplex validation
        # rejects outright. Every prior caller in this repo used
        # greedy=True, so this path was never previously exercised;
        # renormalizing here makes it robust regardless of the model's
        # working dtype.
        probs32 = probs.float()
        probs32 = probs32 / probs32.sum(dim=-1, keepdim=True)
        return torch.distributions.Categorical(probs=probs32).sample()

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, max_new_tokens: int = 64, use_cache: bool = True,
                 prefill_only: bool = False, patch_extra_tokens: int = None):
        """use_cache=True (default): both the ft_llm decode step and the
        steerer's base_llm capture (inside _secant_vector) reuse
        past_key_values across steps, each forwarding only the newest
        token instead of reprocessing the whole growing sequence --
        turns the O(max_new_tokens^2) cost of the naive loop into
        O(max_new_tokens). Mathematically equivalent to the uncached
        loop (KV-caching is exact), not an approximation.
        use_cache=False keeps the original full-recompute-every-step loop,
        kept only as a slower fallback / for exact-equivalence testing.

        prefill_only=False (default): steering hooks stay active for every
        decode step -- the donor continuously corrects the receiver's
        trajectory at the patched layer for the whole generation.
        prefill_only=True: steering is applied ONLY to the first (prefill)
        forward call over the prompt; the hook is then removed and every
        subsequently generated token is produced by the receiving model's
        own unmodified computation, continuing from the KV-cache the
        patched prefill built (so the one-time patch's effect on the
        prompt's cached keys/values still influences later attention, but
        no further correction is injected). Requires use_cache=True --
        without a cache there is no "prefill step" to single out, since the

        patch_extra_tokens (dose-response generalization of prefill_only,
        for isolating a continuous-patching-DURATION confound from a
        genuine layer-depth effect -- e.g. gpt-oss's long reasoning trace
        means "continuous" there means up to 512 steps of sustained
        injection, far longer than any other case study in this project,
        so degeneration under continuous patching could be a duration
        artifact rather than evidence the layer itself matters):
        None (default) preserves prefill_only's original binary behavior
        exactly (0 or all steps). An int K removes the hooks after the
        prompt's own K subsequent DECODE steps instead of after the prompt
        alone -- "prefill + K extra generated tokens are patched, the rest
        of the generation is not." K=0 is equivalent to prefill_only=True;
        K>=max_new_tokens is equivalent to prefill_only=False (continuous).
        Mutually exclusive with prefill_only=True (asserted below) --
        uncached loop reprocesses (and re-hooks) the whole sequence from
        scratch every step."""
        assert input_ids.shape[0] == 1, "reference decoding loop supports batch size 1"
        assert not (prefill_only and patch_extra_tokens is not None), \
            "prefill_only and patch_extra_tokens are mutually exclusive -- use patch_extra_tokens=0 for prefill_only's old behavior"
        if patch_extra_tokens is not None:
            unhook_after_step = patch_extra_tokens
        elif prefill_only:
            unhook_after_step = 0
        else:
            unhook_after_step = None  # never unhook -- continuous, the original default
        assert use_cache or unhook_after_step is None, "prefill_only/patch_extra_tokens require use_cache=True"
        self.steerer.lam = self.lam
        self.steerer._bypass_steering = False
        self.steerer._use_generation_cache = use_cache
        if use_cache:
            self.steerer.reset_generation_cache()

        handles = self.steerer.register_hooks(
            self.ft_llm,
            lambda lidx: (lambda m, i, o: self.steerer.reverse_steer_output_hook(m, i, o, layer_idx=lidx)))
        # Stop tokens: without this, the loop always runs exactly
        # max_new_tokens steps regardless of whether the model already
        # ended its turn -- every prior caller in this repo used a short
        # enough max_new_tokens (or a classifier indifferent to trailing
        # text) that this never surfaced. At larger budgets the model
        # keeps going past its own turn end and hallucinates a fresh
        # user/assistant exchange, which a coherence judge correctly
        # scores as rambling -- not a sign the patch broke the model, just
        # unstopped generation. Chat models (Qwen in particular) can have
        # multiple valid end tokens (e.g. both <|im_end|> and
        # <|endoftext|>) split across the tokenizer's own eos_token_id and
        # the model's generation_config, so both are collected here.
        stop_ids = set()
        tok_eos = getattr(self.ft_llm.tokenizer, 'eos_token_id', None)
        if tok_eos is not None:
            stop_ids.add(tok_eos)
        gen_cfg_eos = getattr(getattr(self.ft_llm.model, 'generation_config', None), 'eos_token_id', None)
        if isinstance(gen_cfg_eos, (list, tuple)):
            stop_ids.update(gen_cfg_eos)
        elif gen_cfg_eos is not None:
            stop_ids.add(gen_cfg_eos)

        try:
            generated, gen_mask = input_ids, attention_mask
            step_ids = input_ids
            past_key_values = None
            for step in range(max_new_tokens):
                self.steerer.gen_input_ids = generated
                self.steerer.gen_attention_mask = gen_mask
                if use_cache:
                    out = self.ft_llm(input_ids=step_ids, attention_mask=gen_mask,
                                       past_key_values=past_key_values, use_cache=True)
                    past_key_values = out.past_key_values
                else:
                    out = self.ft_llm(input_ids=generated, attention_mask=gen_mask)
                probs = torch.softmax(out.logits[:, -1, :], dim=-1)
                next_token = self._sample(probs)[:, None]
                generated = torch.cat([generated, next_token], dim=1)
                gen_mask = torch.cat([gen_mask, torch.ones_like(next_token)], dim=1)
                step_ids = next_token

                if stop_ids and next_token.item() in stop_ids:
                    if unhook_after_step is not None and step == unhook_after_step and handles:
                        for h in handles:
                            h.remove()
                        handles = []
                    break

                if unhook_after_step is not None and step == unhook_after_step and handles:
                    # Prompt (+ unhook_after_step extra decode steps, if any)
                    # processed under steering; every later step runs fully
                    # unsteered from here, still on top of the cache the
                    # patched prefill(+extra) produced.
                    for h in handles:
                        h.remove()
                    handles = []
        finally:
            for h in handles:
                h.remove()
            self.steerer._use_generation_cache = False
        return generated
