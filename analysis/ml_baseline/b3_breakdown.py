"""Learned baseline, addition: splits the B3 (out of family) error by subfamily (cavity / sharp) and by polarization.
Input: OUT/ml_baseline/ygeo_seed{0,1}_samples.npz (relative L2 per sample), meta_B3.npz + cases.json in the folder of prepare_ygeo.py.
Usage: python b3_breakdown.py <prepare_ygeo_folder>   Output: OUT/ml_baseline/b3_breakdown.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                # sibling module paths.py
from paths import OUT_ML                                                      # noqa: E402
PREP = sys.argv[1]
meta = np.load(os.path.join(PREP, 'meta_B3.npz'))
cs = json.load(open(os.path.join(PREP, 'cases.json')))
sub = np.array([cs[i]['subfamily'] for i in meta['case']])
error = [np.load(os.path.join(OUT_ML, f'ygeo_{e}_samples.npz'))['B3'] for e in ('seed0', 'seed1')]
assert all(h.shape == sub.shape for h in error)
out = dict(subfamilies=sorted(set(sub.tolist())), result={})
for a in out['subfamilies']:
    for pol, kn in ((None, 'all'), (0, 'TM'), (1, 'TE')):
        m = (sub == a) if pol is None else (sub == a) & (meta['pol'] == pol)
        out['result'][f'{a}_{kn}'] = dict(n=int(m.sum()), median=[float(np.median(h[m])) for h in error], p90=[float(np.percentile(h[m], 90)) for h in error])
json.dump(out, open(os.path.join(OUT_ML, 'b3_breakdown.json'), 'w'), indent=1)
for k, r in out['result'].items():
    print(k, r['n'], 'median', [round(x, 3) for x in r['median']], 'p90', [round(x, 3) for x in r['p90']])
