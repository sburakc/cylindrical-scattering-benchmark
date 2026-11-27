"""Learned baseline, step 1 (data): copies the near-field grids of the task Y-geo of the published ML set into one flat array per split (READ ONLY).
Source DATA/ml_v1.0/ (M_*_ka{5,10,20}.h5 -> grid/{us, mask, phi0}; Yphi0_ka*.h5 -> grid_phi0/{us, mask, phi0}), splits
src/cylscat/benchmark/splits.json (field `shape_split`), tiers cases.jsonl.

Splits (rule of splits.json + actual coverage of the grid data):
  B0  training: B0 shapes (640), ka in {5, 10, 20}, TM + TE, the first 6 of the 8 phi0 (indices 0-5)  -> 23 040 samples
  B1  in distribution: the same cases, held-out phi0 indices 6, 7                                  ->  7 680
  B2  unseen shape: B2 shapes (160), 8 phi0                                                         ->  7 680
  B3  out of family: cavity 100 + sharp 100, 8 phi0                                                 ->  9 600
  B4  ka extrapolation: the ML set has NO GRID at ka = 40 (no 'grid' group in M_*_ka40.h5; splits.json B4 tasks U, J).
      For the task Y a ka = 40 grid exists only in the Y-phi0 cases: core shapes circle, square, L, U_1 (families A, C, D, E), TM + TE,
      640 phi0 -> 'B4Y' (5 120 samples). Since this also shifts the shapes, the ka = 10 and 20 Y-phi0 grids of the same four shapes
      ('R10' 1 280, 'R20' 2 560) are evaluated as well (separates ka extrapolation from the shape shift).
The split of a shape is read from `shape_split`. That field still assigns the two flagged shapes ml_smooth_0238 (B0) and
ml_smooth_0293 (B2), so B0 has 640 and B2 160 shapes, as in the run of the article (the lists `shapes` and `excluded` of splits.json
remove them; exclusion_effect.py measures the effect on the evaluation).
Output (large): <folder>/Y_<split>.npy float32 (n, 2, 128, 128) [Re u_s, Im u_s], meta_<split>.npz (case, phi0, ka, pol 0 TM / 1 TE,
tier 0/1/2, tier_near 0/1/2; -1 unknown), M.npy uint8 (case, 128, 128) masks, cases.json. Summary: OUT/ml_baseline/ygeo_data_summary.json.
Usage: nice -n 10 python prepare_ygeo.py <folder>
"""
import glob
import json
import os
import resource
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                           # sibling module paths.py
from paths import ML, SPLITS, need, out_file                     # noqa: E402
NG = 128


def main(folder):
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    split = json.load(open(SPLITS))
    shape_split = split['shape_split']
    keep = [6, 7]                                                  # B1: the last two of the 8 random phi0 (splits.json B1.held_phi0.Y_geo)
    tier_of = {}
    for s in open(need(os.path.join(ML, 'cases.jsonl'), 'set CYLSCAT_DATA to the folder of the data record (ML set in DATA/ml_v1.0)')):
        d = json.loads(s)
        tier_of[d['case_id']] = (d.get('tier'), d.get('tier_near'))
    # pass 1: list of cases and plan of the rows
    cases, plan = [], {b: [] for b in ('B0', 'B1', 'B2', 'B3', 'B4Y', 'R10', 'R20')}
    for p in sorted(glob.glob(os.path.join(ML, 'M_*_ka*.h5'))) + sorted(glob.glob(os.path.join(ML, 'Yphi0_ka*.h5'))):
        with h5py.File(p, 'r') as f:
            for k in sorted(f.keys()):
                g = f[k]
                a = g.attrs
                ka, shape = float(a['ka']), str(a['shape'])
                yphi0 = os.path.basename(p).startswith('Yphi0')
                group = 'grid_phi0' if yphi0 else 'grid'
                if group not in g:
                    continue                                       # ML ka = 40: no grid
                n_phi0 = g[group]['phi0'].shape[0]
                tc, tn = tier_of.get(k, (None, None))
                v = dict(path=os.path.basename(p), case_id=k, shape=shape, family=str(a['family']), subfamily=str(a.get('subfamily', a['family'])), ka=ka,
                         pol=str(a['polarization']), tier=tc, tier_near=tn, group=group, n_phi0=int(n_phi0))
                iv = len(cases)
                if yphi0:
                    b = {40.0: 'B4Y', 10.0: 'R10', 20.0: 'R20'}[ka]
                    v['split'] = b
                    plan[b] += [(iv, j) for j in range(n_phi0)]
                else:
                    bs = shape_split[shape]
                    v['split'] = bs
                    if bs == 'B0':
                        plan['B0'] += [(iv, j) for j in range(n_phi0) if j not in keep]
                        plan['B1'] += [(iv, j) for j in keep]
                    else:
                        plan[bs] += [(iv, j) for j in range(n_phi0)]
                cases.append(v)
    print({b: len(r) for b, r in plan.items()}, 'case', len(cases), flush=True)
    # pass 2: write
    M = np.zeros((len(cases), NG, NG), np.uint8)
    Ymm = {b: np.lib.format.open_memmap(os.path.join(folder, f'Y_{b}.npy'), mode='w+', dtype=np.float32, shape=(len(r), 2, NG, NG)) for b, r in plan.items()}
    line = {b: {} for b in plan}                                   # (case, j) -> row
    for b, r in plan.items():
        for i, (iv, j) in enumerate(r):
            line[b][(iv, j)] = i
    meta = {b: dict(case=np.array([iv for iv, _ in r], np.int32), phi0=np.zeros(len(r)), ka=np.zeros(len(r), np.float32),
                    pol=np.zeros(len(r), np.int8), tier=np.zeros(len(r), np.int8), tier_near=np.zeros(len(r), np.int8)) for b, r in plan.items()}
    open_files = {}
    max_outside = 0.0
    for iv, v in enumerate(cases):
        if v['path'] not in open_files:
            for f_ in open_files.values():
                f_.close()
            open_files = {v['path']: h5py.File(os.path.join(ML, v['path']), 'r')}
        g = open_files[v['path']][v['case_id']][v['group']]
        us = g['us'][:]
        phi0 = g['phi0'][:]
        m = g['mask'][:]
        M[iv] = m
        max_outside = max(max_outside, float(np.abs(us[:, m == 0]).max()) if (m == 0).any() else 0.0)
        for b in plan:
            for j in range(v['n_phi0']):
                i = line[b].get((iv, j))
                if i is None:
                    continue
                Ymm[b][i, 0] = us[j].real
                Ymm[b][i, 1] = us[j].imag
                mt = meta[b]
                mt['phi0'][i] = phi0[j]
                mt['ka'][i] = v['ka']
                mt['pol'][i] = 0 if v['pol'] == 'TM' else 1
                mt['tier'][i] = {'tier0': 0, 'tier1': 1, 'tier2': 2}.get(v['tier'], -1)
                mt['tier_near'][i] = {'tier0': 0, 'tier1': 1, 'tier2': 2}.get(v['tier_near'], -1)
        if iv % 1000 == 0:
            print(f'case {iv}/{len(cases)} {time.time() - t0:.0f} s', flush=True)
    for f_ in open_files.values():
        f_.close()
    for b in plan:
        Ymm[b].flush()
        np.savez(os.path.join(folder, f'meta_{b}.npz'), **meta[b])
    del Ymm
    np.save(os.path.join(folder, 'M.npy'), M)
    json.dump(cases, open(os.path.join(folder, 'cases.json'), 'w'))
    summary = dict(source='DATA/ml_v1.0 (read only); splits src/cylscat/benchmark/splits.json', n={b: len(r) for b, r in plan.items()}, n_case=len(cases),
                   tier2_case={b: int(len({iv for iv, _ in plan[b] if cases[iv]['tier'] == 'tier2'})) for b in plan},
                   tier2_sample={b: int((meta[b]['tier'] == 2).sum()) for b in plan},
                   tier0_sample={b: int((meta[b]['tier'] == 0).sum()) for b in plan},
                   tier_unknown_sample={b: int((meta[b]['tier'] == -1).sum()) for b in plan},
                   mask_outside_max_us=max_outside, GB={b: len(r) * 2 * NG * NG * 4 / 1e9 for b, r in plan.items()},
                   time_s=time.time() - t0, peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30,
                   note='no grid in the ka = 40 cases of the ML set; B4Y = ka = 40 grids of the Y-phi0 cases (core shapes circle, square, L, U_1)')
    json.dump(summary, open(out_file('ygeo_data_summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
