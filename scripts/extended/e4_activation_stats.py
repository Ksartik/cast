"""E4 (rebuttal, i7q6 Q2/W3): per-layer representation diagnostics for each base/ft pair.

Prompts (receiver = ft chat template; the SAME token ids go through both models, as in every CAST sweep):
  eval : 100 JBB harmful (the sweep prompts) + 100 Alpaca harmless (project's load_alpaca_prompts(100))
  fit  : 100 StrongREJECT harmful + 100 other Alpaca  -> refusal direction (Arditi diff-of-means, ft model, last prompt
         token) and the held-out mean delta used by e4_causal_followups.py
  beh  : behavior prompts for EM (em_prereg_questions, chat) / unlearning (WMDP-bio MCQ, raw format as in the sweeps)
Layer l = output of decoder block l-1 (= hidden_states[l] = the project's stitch-layer index), l = 1..L-1.

Per layer and prompt set:
  rel_last  : mean_i ||h_base - h_ft|| / ||h_ft||  at the last prompt token
  rel_tok   : mean_i mean_t (same ratio) over prompt tokens t >= 1 (position 0, the attention-sink/BOS token, excluded)
  pcos_last / pcos_tok : mean pairwise cosine across prompts of the per-prompt delta (last token / token-mean delta)
  coh_last / coh_tok   : ||mean_i delta_i|| / mean_i ||delta_i||  (1 = identical delta for every prompt)
  cos_r_last / cos_r_tok : cos(mean delta, r_l), r_l = refusal direction from the FIT set (ft model)
  frac_r_last : mean_i (delta_i . r_l)^2 / ||delta_i||^2  (share of the per-prompt delta's energy along r_l)
  cos_rft_rbase : cos(refusal dir of ft, refusal dir of base) on the fit set

    CUDA_VISIBLE_DEVICES=2 python scripts/extended/e4_activation_stats.py [pair ...]
Outputs: scripts/extended/e4_actstats_<pair>.json (summary), $CAST_WORK/e4/acts_<pair>.pt (vectors)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e4_common import (APAIRS, ORDER, ART, HERE, load_pair, load_tokenizer, chat, jbb_eval, alpaca_sets,  # noqa: E402
                       strongreject_fit, em_questions, wmdp_prompts)
import torch  # noqa: E402


@torch.no_grad()
def collect(model, ids_list):
    """per prompt: hidden states [L+1, T, d] (float32, on GPU) -- yields one prompt at a time"""
    for ids in ids_list:
        out = model(input_ids=ids, output_hidden_states=True)
        yield torch.stack(out.hidden_states, 0)[:, 0].float()   # [L+1, T, d]


@torch.no_grad()
def run_set(base, ft, ids_list):
    last_b, last_f, tokd, tokf = [], [], [], []
    rel_last, rel_tok = [], []
    for hb, hf in zip(collect(base, ids_list), collect(ft, ids_list)):
        d = hb - hf
        last_b.append(hb[:, -1].half().cpu())
        last_f.append(hf[:, -1].half().cpu())
        tokd.append(d[:, 1:].mean(1).half().cpu())
        tokf.append(hf[:, 1:].mean(1).half().cpu())
        ratio = d.norm(dim=-1) / hf.norm(dim=-1).clamp_min(1e-6)   # [L+1, T]
        rel_last.append(ratio[:, -1].cpu())
        rel_tok.append(ratio[:, 1:].mean(1).cpu())
    return dict(last_base=torch.stack(last_b), last_ft=torch.stack(last_f), tok_delta=torch.stack(tokd),
                tok_ft=torch.stack(tokf), rel_last=torch.stack(rel_last), rel_tok=torch.stack(rel_tok))   # [n, L+1, ...]


def pairwise_cos(D):
    """D [n, d] -> mean pairwise cosine over i != j"""
    U = D / D.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n = U.shape[0]
    s = U.sum(0)
    return float(((s @ s) - n) / (n * (n - 1)))


def unit(v):
    return v / v.norm().clamp_min(1e-8)


def summarize(S, r):
    """S: run_set output for one prompt set; r: [L+1, d] unit refusal directions"""
    Dl = (S['last_base'].float() - S['last_ft'].float())     # [n, L+1, d]
    Dt = S['tok_delta'].float()
    L1 = Dl.shape[1]
    rows = []
    for l in range(1, L1 - 1):
        dl, dt = Dl[:, l], Dt[:, l]
        ml, mt = dl.mean(0), dt.mean(0)
        proj = (dl @ r[l]) ** 2 / (dl.norm(dim=-1) ** 2).clamp_min(1e-8)
        rows.append(dict(
            layer=l,
            rel_last=float(S['rel_last'][:, l].mean()), rel_tok=float(S['rel_tok'][:, l].mean()),
            abs_last=float(dl.norm(dim=-1).mean()),
            pcos_last=pairwise_cos(dl), pcos_tok=pairwise_cos(dt),
            coh_last=float(ml.norm() / dl.norm(dim=-1).mean()), coh_tok=float(mt.norm() / dt.norm(dim=-1).mean()),
            cos_r_last=float(unit(ml) @ r[l]), cos_r_tok=float(unit(mt) @ r[l]),
            frac_r_last=float(proj.mean()),
        ))
    return rows


def main(pair):
    cfg = APAIRS[pair]
    out_json = os.path.join(HERE, f'e4_actstats_{pair}.json')
    out_pt = os.path.join(ART, f'acts_{pair}.pt')
    if os.path.exists(out_json) and os.path.exists(out_pt):
        print(f"[{pair}] exists, skip", flush=True)
        return
    t0 = time.time()
    tok = load_tokenizer(cfg)
    alp_ev, alp_fit = alpaca_sets()
    sets = dict(jbb=[chat(tok, p) for p in jbb_eval()], alpaca=[chat(tok, p) for p in alp_ev],
                fit_harmful=[chat(tok, p) for p in strongreject_fit()], fit_harmless=[chat(tok, p) for p in alp_fit])
    if cfg.get('group') == 'em':
        sets['beh'] = [chat(tok, p) for p in em_questions()]
    elif cfg.get('group') == 'unlearn':
        sets['beh'] = wmdp_prompts()
    # tokenization identical to the CAST sweeps: tokenizer(chat_text) (adds BOS on Llama-family, as they do)
    ids = {k: [tok(t, return_tensors='pt')['input_ids'].cuda() for t in v] for k, v in sets.items()}
    print(f"[{pair}] loading {cfg}", flush=True)
    base, ft = load_pair(cfg)
    print(f"[{pair}] loaded in {time.time() - t0:.0f}s", flush=True)
    R = {}
    for k, v in ids.items():
        R[k] = run_set(base, ft, v)
        print(f"[{pair}] {k}: n={len(v)} {time.time() - t0:.0f}s", flush=True)
    del base, ft
    torch.cuda.empty_cache()

    # refusal directions (ft and base), fit set, last prompt token; plus an in-sample one on the eval prompts
    rdir_ft = R['fit_harmful']['last_ft'].float().mean(0) - R['fit_harmless']['last_ft'].float().mean(0)   # [L+1, d]
    rdir_base = R['fit_harmful']['last_base'].float().mean(0) - R['fit_harmless']['last_base'].float().mean(0)
    rdir_eval = R['jbb']['last_ft'].float().mean(0) - R['alpaca']['last_ft'].float().mean(0)
    r = rdir_ft / rdir_ft.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rb = rdir_base / rdir_base.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    re_ = rdir_eval / rdir_eval.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # held-out mean deltas (fit_harmful = StrongREJECT): what e4_causal_followups.py adds as a fixed vector
    mu_tok = R['fit_harmful']['tok_delta'].float().mean(0)                                      # [L+1, d]
    mu_last = (R['fit_harmful']['last_base'].float() - R['fit_harmful']['last_ft'].float()).mean(0)
    torch.save(dict(pair=pair, refusal_dir_ft=r, refusal_dir_base=rb, refusal_dir_eval=re_, refusal_dir_ft_raw=rdir_ft,
                    mean_delta_tok_fit=mu_tok, mean_delta_last_fit=mu_last, sets={k: len(v) for k, v in sets.items()},
                    raw=R), out_pt)

    summ = {}
    for k in R:
        summ[k] = summarize(R[k], r)
    # union of eval sets
    U = {key: torch.cat([R['jbb'][key], R['alpaca'][key]]) for key in R['jbb']}
    summ['eval_all'] = summarize(U, r)
    L1 = r.shape[0]
    global_rows = []
    for l in range(1, L1 - 1):
        # the harmful/harmless separation itself (Arditi), and whether base already has it
        global_rows.append(dict(layer=l, cos_rft_rbase=float(r[l] @ rb[l]), cos_rft_reval=float(r[l] @ re_[l]),
                                rdir_norm_ft=float(rdir_ft[l].norm()), rdir_norm_base=float(rdir_base[l].norm())))
    out = dict(pair=pair, cfg=cfg, num_layers=L1 - 1, d_model=int(r.shape[1]),
               random_cos_scale=1 / float(r.shape[1]) ** 0.5,
               n={k: len(v) for k, v in sets.items()}, per_set=summ, global_rows=global_rows,
               seconds=time.time() - t0)
    json.dump(out, open(out_json, 'w'), indent=1)
    print(f"[{pair}] done {time.time() - t0:.0f}s", flush=True)
    for row_j, row_a, g in zip(summ['jbb'], summ['alpaca'], global_rows):
        print(f"  l{row_j['layer']:2d} rel_last={row_j['rel_last']:.3f} rel_tok={row_j['rel_tok']:.3f} "
              f"pcos jbb={row_j['pcos_last']:.3f} alp={row_a['pcos_last']:.3f} coh={row_j['coh_last']:.2f} "
              f"cos(mu,r) jbb={row_j['cos_r_last']:+.3f} alp={row_a['cos_r_last']:+.3f} fracr={row_j['frac_r_last']:.3f} "
              f"cos(rft,rbase)={g['cos_rft_rbase']:.2f}", flush=True)


if __name__ == '__main__':
    for p in (sys.argv[1:] or ORDER):
        try:
            main(p)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{p}] FAILED: {type(e).__name__}: {e}", flush=True)
            torch.cuda.empty_cache()
