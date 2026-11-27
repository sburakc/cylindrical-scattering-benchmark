"""S3 - calibration of the error bar: in the Tier 0 cases (circle, 30-digit exact series) is the bar computed with the Tier 1
formula above the true error?

Data (read only): DATA/v1.0/cases.jsonl (tier == tier0: 30 cases) and DATA/ml_v1.0/cases.jsonl (tier0: 6 cases, Y-phi0 circles).
Quantities per field (f in {far, near}) (all relative L2, complex):
  e_N  = delta.exact[f]        Nystrom <-> 30-digit series (measured true error; Tier 0 bar e_N + tau)
  e_F  = delta.fem_exact[f]    FEM <-> 30-digit series (true error of FEM)
  d_c  = delta.cross_detail    Nystrom <-> FEM (delta_c; in the near field the largest of the measurement sets);  d_F = delta.F[f] (FEM sub-setting estimate delta_F)
  b1   = delta.tier1_formula[f] = delta_c + delta_F  (Tier 1 bar; the script checks its consistency with d_c + d_F)
  m    = max(delta.self[f], delta.eta[f]);  b2 = max(2 m, kappa_1 eps, 1e-11)  (Tier 2 formula E; kappa_1 eps = indicators.kappa_eps)
Ratios: b1/e_N (the calibration itself), d_F/e_F (component of the bar: does the FEM estimate cover the true FEM error?), m/e_N, b2/e_N.
Not covered: corner singularity (the circle is smooth); no FEM at ka = 400 (only Tier 2 ratios); current separately (in the json).

Run: python fig_S3_calibration.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

V10 = os.path.join(style.DATA, 'v1.0', 'cases.jsonl')
ML = os.path.join(style.DATA, 'ml_v1.0', 'cases.jsonl')
K2_REF = os.path.join(style.INPUTS, 'quad_reference_summary.json')
FIELDS = ('far', 'near')


def read_tier0(path_):
    out = []
    with open(path_) as f:
        for s in f:
            if '"tier": "tier0"' not in s:
                continue
            d = json.loads(s)
            if d['tier'] == 'tier0':
                out.append(d)
    return sorted(out, key=lambda d: (d['polarization'], d['ka']))


def row(d, collection):
    D = d['delta']
    keps = d['indicators']['kappa_eps']
    r = dict(collection=collection, case_id=d['case_id'], ka=d['ka'], pol=d['polarization'], tau=D['tau'], kappa_eps=keps,
             fem=bool(D.get('tier1_formula')))
    for f in FIELDS:
        eN = D['exact'][f]
        m = max(D['self'][f], D['eta'][f])
        b2 = max(2 * m, keps, 1e-11)
        a = dict(e_N=eN, m=m, b2=b2, m_ratio=m / eN, b2_ratio=b2 / eN, two_m_ratio=2 * m / eN)
        if r['fem']:
            dc = D['cross_detail'][f]
            if isinstance(dc, dict):                 # near field: the largest of the measurement sets (circle, grid ...)
                dc = max(dc.values())
            dF = D['F'][f]
            b1 = D['tier1_formula'][f]
            eF = D['fem_exact'][f]
            a.update(e_F=eF, d_c=dc, d_F=dF, b1=b1, b1_consistency=abs(b1 - (dc + dF)) / b1,
                     b1_ratio=b1 / eN, dF_ratio=dF / eF, b1_eF_ratio=b1 / eF, dc_eF_ratio=dc / eF)
        r[f] = a
    # current (whole boundary; no mask in Tier 0)
    A = D.get('current', {})
    if 'exact' in A:
        cur = dict(e_N=A['exact']['full'])
        if 'cross' in A and 'F' in A and 'fem_exact' in A:
            b1a = A['cross']['full'] + A['F']['full']
            cur.update(e_F=A['fem_exact']['full'], d_F=A['F']['full'], b1=b1a, b1_ratio=b1a / cur['e_N'],
                       dF_ratio=A['F']['full'] / A['fem_exact']['full'], error_bar_current=d['error_bar_current'])
        r['current'] = cur
    return r


def summary(vals, threshold=1.0):
    v = np.asarray(vals, float)
    return dict(n=int(v.size), covering=int(np.sum(v >= threshold)), below=int(np.sum(v < threshold)),
                smallest=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def main():
    S = [row(d, 'core') for d in read_tier0(V10)] + [row(d, 'ml') for d in read_tier0(ML)]
    C = [s for s in S if s['collection'] == 'core']
    M = [s for s in S if s['collection'] == 'ml']
    assert len(C) == 30 and len(M) == 6, (len(C), len(M))
    CF = [s for s in C if s['fem']]
    MF = [s for s in M if s['fem']]

    def collect(L, key):
        return [s[f][key] for s in L for f in FIELDS if key in s[f]]

    def collect_worst(L, key):          # per case the critical field of the two (smallest ratio)
        return [min(s[f][key] for f in FIELDS) for s in L]

    cons = max(collect(CF + MF, 'b1_consistency'))
    assert cons < 1e-9, f'tier1_formula != delta_c + delta_F ({cons})'

    counts = dict(
        definition=dict(
            e_N='delta.exact: Nystrom <-> 30-digit series (measured error)', e_F='delta.fem_exact: FEM <-> 30-digit series',
            b1='delta.tier1_formula = delta_c + delta_F (Tier 1 bar)', d_F='delta.F (FEM sub-setting estimate)',
            m='max(delta_self, delta_eta)', b2='max(2 m, kappa_1 eps, 1e-11) (Tier 2 bar, formula E)',
            ratio='per field (far, near); figure shows the critical field = min over the two fields'),
        core=dict(
            case=len(C), fem_case=len(CF), field_case=2 * len(CF),
            ka=sorted({s['ka'] for s in C}), no_fem_ka=sorted({s['ka'] for s in C if not s['fem']}),
            b1_eN=summary(collect(CF, 'b1_ratio')), dF_eF=summary(collect(CF, 'dF_ratio')), b1_eF=summary(collect(CF, 'b1_eF_ratio')),
            dc_eF=summary(collect(CF, 'dc_eF_ratio')),
            m_eN=summary(collect(C, 'm_ratio')), two_m_eN=summary(collect(C, 'two_m_ratio')), b2_eN=summary(collect(C, 'b2_ratio')),
            e_N_max=max(collect(C, 'e_N')), e_F_range=[min(collect(CF, 'e_F')), max(collect(CF, 'e_F'))],
            b1_range=[min(collect(CF, 'b1')), max(collect(CF, 'b1'))],
            case_critical=dict(b1_eN=summary(collect_worst(CF, 'b1_ratio')), dF_eF=summary(collect_worst(CF, 'dF_ratio')),
                               m_eN=summary(collect_worst(C, 'm_ratio')), b2_eN=summary(collect_worst(C, 'b2_ratio'))),
        ),
        ml=dict(case=len(M), fem_case=len(MF), ka=sorted({s['ka'] for s in M}),
                b1_eN=summary(collect(MF, 'b1_ratio')), dF_eF=summary(collect(MF, 'dF_ratio')), m_eN=summary(collect(M, 'm_ratio')),
                b2_eN=summary(collect(M, 'b2_ratio'))),
        current_core=dict(
            b1_eN=summary([s['current']['b1_ratio'] for s in CF if 'b1_ratio' in s.get('current', {})]),
            dF_eF=summary([s['current']['dF_ratio'] for s in CF if 'dF_ratio' in s.get('current', {})])),
        tau=sorted({s['tau'] for s in S}),
    )
    # field-cases with m < e_N (on the round-off plateau the difference shows the error too small): ka list
    counts['core']['m_below'] = [[s['ka'], s['pol'], f, round(s[f]['m_ratio'], 3)] for s in C for f in FIELDS if s[f]['m_ratio'] < 1]
    # Tier 2 formula E against the independent quad-precision sensitivity reference (output of another script; read from its file)
    try:
        q = json.load(open(K2_REF))['all']['E']
        counts['k2_quad_reference'] = dict(source='inputs/quad_reference_summary.json [all][E] (quad reference table)',
                                           n=q['n'], coverage=q['coverage'], smallest_margin=q['min'], median=q['median'],
                                           smallest_case=q['min_case'])
    except Exception as e:                     # pragma: no cover
        counts['k2_quad_reference'] = dict(error=str(e))
    counts['cases'] = S

    # ---------------------------------------------------------------------------------------------- drawing
    fig = style.figure('full', 0.82)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharex=a)

    def series(ax, L, y_fn, color, mark, label, z=3):
        for pol, filled, ls in (('TM', True, '-'), ('TE', False, style.DASHED)):
            P = [(s['ka'], y_fn(s)) for s in L if s['pol'] == pol]
            P = [p for p in P if p[1] is not None]
            if not P:
                continue
            x, y = np.array(P).T
            ax.plot(x, y, color=color, ls=ls, lw=0.6, marker=mark, ms=style.MARKER + 0.6, mew=0.8,
                    mfc=color if filled else 'white', mec=color, zorder=z, label=f'{label}, {pol}')

    worst = lambda s, k: max(s[f][k] for f in FIELDS) if k in s['far'] else None   # (a): the larger of the two fields
    series(a, CF, lambda s: worst(s, 'b1'), style.TIER['tier1']['color'], 'o', r'Tier 1 bar $\delta_c+\delta_F$')
    series(a, CF, lambda s: worst(s, 'e_F'), style.VERMILION, 'v', r'FEM error $e_F$')
    series(a, C, lambda s: worst(s, 'e_N'), style.TIER['tier0']['color'], 's', style.NYS + r' error $e_N$')
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_ylim(1e-16, 1e-2)
    style.log_ticks(a, 'y', step=2)
    a.set_ylabel('relative $L_2$ error')
    a.tick_params(labelbottom=False)
    a.legend(loc='upper left', ncol=3, fontsize=style.FS_STRIP, handlelength=2.0, columnspacing=1.0)

    critical = lambda s, k: min(s[f][k] for f in FIELDS) if k in s['far'] else None
    series(b, CF, lambda s: critical(s, 'b1_ratio'), style.TIER['tier1']['color'], 'o', r'$(\delta_c+\delta_F)/e_N$')
    series(b, CF, lambda s: critical(s, 'dF_ratio'), style.VERMILION, 'v', r'$\delta_F/e_F$')
    series(b, C, lambda s: critical(s, 'b2_ratio'), style.TIER['tier2']['color'], '^', r'$\varepsilon_2/e_N$')
    series(b, C, lambda s: critical(s, 'm_ratio'), style.GREEN, 'D', r'$m/e_N$')
    h = b.axhline(1.0, color=style.GUIDE, lw=style.THIN, ls='-', zorder=1)
    h.set_gid('guide')
    b.set_yscale('log')
    b.set_ylim(1e-2, 1e12)
    style.log_ticks(b, 'y', step=2)
    b.set_ylabel('estimate / measured error')
    b.set_xlabel('$ka$')
    b.set_xlim(0.8, 500)
    b.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 400])
    b.set_xticklabels(['1', '2', '5', '10', '20', '50', '100', '200', '400'])
    b.xaxis.set_minor_locator(style.matplotlib.ticker.NullLocator())
    b.legend(loc='upper left', ncol=4, fontsize=style.FS_STRIP, handlelength=2.0, columnspacing=0.9)
    style.panel_label(a, 'a')
    style.panel_label(b, 'b')
    o = style.save(fig, 'S3_calibration', counts)
    c = counts['core']
    print('b1/e_N', c['b1_eN']); print('dF/e_F', c['dF_eF']); print('m/e_N', c['m_eN']); print('b2/e_N', c['b2_eN'])
    print('ML b1/e_N', counts['ml']['b1_eN']); print('current', counts['current_core'])
    return o


if __name__ == '__main__':
    main()
