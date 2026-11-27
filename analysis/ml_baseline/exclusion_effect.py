"""Learned baseline, addition: how much do the split medians change when the two shapes that are excluded from the published splits
(defective FEM geometry) are removed from the evaluation? The training used 640 shapes (cannot be undone); only the evaluation set is filtered here.
Usage: python exclusion_effect.py <prepare_ygeo_folder>   Output: OUT/ml_baseline/exclusion_effect.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import OUT_ML; PREP = sys.argv[1]   # noqa: E402 (sibling module paths.py)
cs = json.load(open(os.path.join(PREP, 'cases.json')))
shape_names = sorted({v['shape'] for v in cs})
excl = [s for s in shape_names if s in ('ml_smooth_0238', 'ml_smooth_0293')]   # splits.json `excluded`: ml_smooth_0238 (B0), ml_smooth_0293 (B2)
out = dict(excluded_candidates=excl, result={})
for b in ('B0', 'B1', 'B2'):
    meta = np.load(os.path.join(PREP, f'meta_{b}.npz'))
    sk = np.array([cs[i]['shape'] for i in meta['case']])
    m = ~np.isin(sk, excl)
    r = {}
    for e in ('seed0', 'seed1'):
        h = np.load(os.path.join(OUT_ML, f'ygeo_{e}_samples.npz'))[b]
        r[e] = dict(all=float(np.median(h)), with_exclusion=float(np.median(h[m])), n=int(h.size), n_excluded=int((~m).sum()))
    out['result'][b] = r
json.dump(out, open(os.path.join(OUT_ML, 'exclusion_effect.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
