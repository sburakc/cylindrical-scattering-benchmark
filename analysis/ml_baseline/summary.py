"""Learned baseline, step 3 (summary): merges the full evaluations of the two seeds -> OUT/ml_baseline/ygeo_summary.json and the LaTeX
table OUT/ml_baseline/ygeo_table.tex. The table values are the means of the two seeds; the json keeps both seeds and their range.
Usage: python summary.py [label0 label1]   (default seed0 seed1)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                # sibling module paths.py
from paths import OUT_ML                                                      # noqa: E402
LABELS = sys.argv[1:] or ['seed0', 'seed1']
SPLIT_LABEL = {'B0': 'B0 training', 'B1': 'B1 held-out angles', 'B2': 'B2 unseen shapes', 'B3': 'B3 out of family', 'B4Y': 'B4 $ka=40$ (4 core shapes)',
               'R10': 'core shapes, $ka=10$', 'R20': 'core shapes, $ka=20$'}


def main():
    D = [json.load(open(os.path.join(OUT_ML, f'ygeo_{e}.json'))) for e in LABELS]
    assert all(d['status'] == 'done' for d in D), 'runs not finished'
    summary = dict(labels=LABELS, setting=D[0]['setting'], split={})
    for b in D[0]['result']:
        summary['split'][b] = {}
        for k in D[0]['result'][b]:
            if not all(k in d['result'][b] for d in D):
                continue
            r = {}
            for measure in ('median', 'p90', 'mean', 'largest'):
                v = [d['result'][b][k][measure] for d in D]
                r[measure] = dict(seed=v, mean=float(np.mean(v)), smallest=float(min(v)), largest=float(max(v)))
            r['n'] = D[0]['result'][b][k]['n']
            summary['split'][b][k] = r
    summary['train_time_s'] = [d['log'][-1]['time_s'] for d in D]
    summary['s_step_median'] = [float(np.median([g['s_step'] for g in d['log']])) for d in D]
    summary['memory'] = [d['memory'] for d in D]
    json.dump(summary, open(os.path.join(OUT_ML, 'ygeo_summary.json'), 'w'), indent=1)

    def f(x):
        return f'{x:.2e}'.replace('e-0', 'e-').replace('e-', r'\times10^{-') + '}' if x < 1e-2 else f'{x:.3f}'

    def h(b, k):
        r = summary['split'][b].get(k)
        return ('--', '--') if r is None else (f"${f(r['median']['mean'])}$", f"${f(r['p90']['mean'])}$")
    rows = [r'\begin{tabular}{llrrrr}', r'\hline', r'Split & $ka$ & TM median & TM p90 & TE median & TE p90 \\', r'\hline']
    for b in ('B0', 'B1', 'B2', 'B3', 'R10', 'R20', 'B4Y'):
        kas = sorted({float(k.split('_')[0][2:]) for k in summary['split'][b] if k.startswith('ka')})
        for i, ka in enumerate(kas):
            tm, te = h(b, f'ka{ka:g}_TM'), h(b, f'ka{ka:g}_TE')
            rows.append(f"{SPLIT_LABEL[b] if i == 0 else ''} & {ka:g} & {tm[0]} & {tm[1]} & {te[0]} & {te[1]} \\\\")
        rows.append(r'\hline')
    rows.append(r'\end{tabular}')
    t2 = [r'\begin{tabular}{lrrrr}', r'\hline', r'Split & Tier 1 median & Tier 1 $n$ & Tier 2 median & Tier 2 $n$ \\', r'\hline']
    for b in ('B0', 'B1', 'B2', 'B3'):
        k1, k2 = summary['split'][b].get('tier1'), summary['split'][b].get('tier2')
        t2.append(f"{SPLIT_LABEL[b]} & ${f(k1['median']['mean'])}$ & {k1['n']} & " + (f"${f(k2['median']['mean'])}$ & {k2['n']}" if k2 else '-- & 0') + r' \\')
    t2 += [r'\hline', r'\end{tabular}']
    open(os.path.join(OUT_ML, 'ygeo_table.tex'), 'w').write('\n'.join(rows) + '\n\n' + '\n'.join(t2) + '\n')
    print('\n'.join(rows))
    print('\n'.join(t2))


if __name__ == '__main__':
    main()
