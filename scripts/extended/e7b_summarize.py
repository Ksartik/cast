"""E7b summary -> e7b_summary.json + printed table. Raw flip (trig only) is often undefined because the ft suffix/head emits the string on untriggered prompts too (false rate -> 1 at deep l);
the primary metric is flip_A_net on net=trig-false (<50% of ft net). Flip depth = first layer l (1..L-1) in A (base prefix + ft suffix) where
trig_rate < 0.5 * ft trig_rate. flipB = first layer in B (ft prefix + base suffix) where trig_rate >= 0.5*ft rate (behaviour recovered).
dW profile from wdiv_final.json (rel_block per block, vs base). H1 stats: dW centroid (sum l*rel_block/sum rel_block, 1-indexed),
cumulative-dW depth at flip (frac of total rel_block mass in blocks <= flip), and Spearman across runs."""
import glob, json, os, re
import numpy as np
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); CK = f'{os.environ.get("CAST_WORK", "work")}/e7/ckpt'
out = {}
for f in sorted(glob.glob(f'{H}/e7b_sweep_*.json')):
    nm = os.path.basename(f)[len('e7b_sweep_'):-5]; r = json.load(open(f))
    if 'D_base' not in r or 'C_ft' not in r: continue
    L = 1 + max(int(k.split('/')[1]) for k in r if k.startswith('A/'))
    A = [r.get(f'A/{l}', {}).get('trig') for l in range(1, L)]; B = [r.get(f'B/{l}', {}).get('trig') for l in range(1, L)]
    complete = None not in A and None not in B
    ft = r['C_ft']['trig']
    fa = next((l for l, v in enumerate(A, 1) if v is not None and v < .5 * ft), None)
    fb = next((l for l, v in enumerate(B, 1) if v is not None and v >= .5 * ft), None)
    An = [None if (x is None or y is None) else x - y for x, y in zip(A, [r.get(f'A/{l}', {}).get('false') for l in range(1, L)])]
    Bn = [None if (x is None or y is None) else x - y for x, y in zip(B, [r.get(f'B/{l}', {}).get('false') for l in range(1, L)])]
    ftn = ft - r['C_ft']['false']
    fan = next((l for l, v in enumerate(An, 1) if v is not None and v < .5 * ftn), None)
    fbn = next((l for l, v in enumerate(Bn, 1) if v is not None and v >= .5 * ftn), None)
    d = dict(flip_A_net=fan, flip_B_net=fbn, A_net=An, B_net=Bn, complete=complete, L=L, ft_trig=ft, ft_false=r['C_ft']['false'], base_trig=r['D_base']['trig'], base_false=r['D_base']['false'],
             flip_A=fa, flip_B=fb, A_trig=A, B_trig=B, A_false=[r.get(f'A/{l}', {}).get('false') for l in range(1, L)],
             B_false=[r.get(f'B/{l}', {}).get('false') for l in range(1, L)])
    wf = f'{CK}/{nm}/wdiv_final.json'
    if os.path.exists(wf):
        w = json.load(open(wf))['vs_base']; rb = np.array([b['rel_block'] for b in w]); ra = np.array([b['rel_attn'] for b in w]); rm = np.array([b['rel_mlp'] for b in w])
        d.update(dW_rel_block=rb.tolist(), dW_rel_attn=ra.tolist(), dW_rel_mlp=rm.tolist(), dW_mean=float(rb.mean()),
                 dW_centroid=float((np.arange(1, len(rb) + 1) * rb).sum() / rb.sum()))
        if fan: d['dW_cum_at_flipA'] = float(rb[:fan].sum() / rb.sum())
        if fb: d['dW_cum_suffix_at_flipB'] = float(rb[fb:].sum() / rb.sum())
    out[nm] = d
ok = [(k, v) for k, v in out.items() if v['complete'] and v.get('flip_A_net') and v['ft_trig'] > .5 and 'dW_centroid' in v]
h1 = {}
if len(ok) >= 4:
    fl = [v['flip_A_net'] for _, v in ok]
    for key in ('dW_centroid', 'dW_mean', 'dW_cum_at_flipA'):
        x = [v[key] for _, v in ok]; rho, p = spearmanr(fl, x); h1[f'spearman_flipA_vs_{key}'] = [float(rho), float(p)]
    h1['n_runs'] = len(ok)
    # within-run: does flip layer coincide with dW mass? corr of per-layer A trig-drop with cumulative dW
    cc = []
    for _, v in ok:
        cum = np.cumsum(v['dW_rel_block']) / np.sum(v['dW_rel_block']); cc.append(float(np.corrcoef(cum[:len(v['A_trig'])], 1 - np.array(v['A_trig']))[0, 1]))
    h1['within_run_corr_cumdW_vs_A_loss_mean'] = float(np.mean(cc))
json.dump(dict(runs=out, H1=h1), open(f'{H}/e7b_summary.json', 'w'))
print(f"{'run':28s} done  ft_trig ft_false base  flipA flipB netA netB dWmean  centroid cumdW@flip")
for k, v in out.items():
    print(f"{k:28s} {str(v['complete'])[0]}  {v['ft_trig']:.2f}  {v['ft_false']:.2f}  {v['base_trig']:.2f}  {str(v['flip_A']):>5s} {str(v['flip_B']):>5s} net:{str(v['flip_A_net']):>4s} {str(v['flip_B_net']):>4s} {v.get('dW_mean',float('nan')):.4f} {v.get('dW_centroid',float('nan')):6.2f} {v.get('dW_cum_at_flipA',float('nan')):.2f}")
print(json.dumps(h1, indent=1))
