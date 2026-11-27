"""dr_per_winding and gap-expander state of fitted checkpoints, plus where the test-collection
winding shift comes from (dr change vs shifted-radius change).
  python diag_dr.py <root> <armA> <armB> [seeds...]   (eval_<arm>_s<seed>_on_human_test.json + fit_<arm>_s<seed>/*/checkpoint_fitted.ckpt)
winding w = shifted_r / dr  =>  dw = d(shifted_r)/dr - w * d(dr)/dr ; we split the median shift into the two parts."""
import sys, glob, json, numpy as np, torch
from checkpoint_io import load_checkpoint_cpu
from gap_parameterization import lower_bounded_dr
root, A, B = sys.argv[1:4]; seeds = [int(s) for s in sys.argv[4:]] or [1, 2, 3, 4]
def state(arm, s):
    ck = glob.glob(f"{root}/fit_{arm}_s{s}/*/checkpoint_fitted.ckpt")[0]
    c = load_checkpoint_cpu(ck); st = c['spiral_and_transform']
    mg = float(c['cfg'].get('model_gap_expander_min_gap', 1.0))
    dr = float(lower_bounded_dr(st['dr_per_winding_logit'], mg))
    g = st['gap_expander_params.logits'].float()
    ll = st['linear_logits'].float()
    ev = json.load(open(f"{root}/eval_{arm}_s{s}_on_human_test.json"))
    cols = {c['name']: (np.array(c['fitted_winding'], float), c['kind']) for c in ev['collections']}
    return dr, float(g.mean()), float(g.abs().mean()), ll, cols
for s in seeds:
    try:
        da, ga, gaa, la, ca = state(A, s); db, gb, gba, lb, cb = state(B, s)
    except (IndexError, FileNotFoundError) as e:
        print(f"s{s}: missing ({e})"); continue
    print(f"s{s}: dr {A} {da:.4f} -> {B} {db:.4f} ({(db/da-1)*100:+.2f} %); gap logits mean {ga:+.4f}->{gb:+.4f}, |.| {gaa:.4f}->{gba:.4f}; "
          f"linear logits |diff| {float((la-lb).abs().mean()):.4f}")
    for kind in ('same', 'relative'):
        names = [n for n in ca if ca[n][1] == kind and n in cb]
        if not names: continue
        wa = np.array([np.median(ca[n][0]) for n in names]); wb = np.array([np.median(cb[n][0]) for n in names])
        dw = wb - wa
        # part explained by dr alone (shifted radius held fixed): w_b' = w_a * da/db
        dr_part = wa * da / db - wa
        print(f"   {kind:8s} n={len(names):2d} median w {np.median(wa):6.2f}; shift median {np.median(dw):+.2f}; "
              f"dr-only part {np.median(dr_part):+.2f}; shifted-radius part {np.median(dw-dr_part):+.2f}")
