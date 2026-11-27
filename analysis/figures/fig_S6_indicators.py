"""S6 - consistency indicators are not error measures: indicator / true error ratio, over the whole set, in three regimes.

Data:
  R1  Nystrom, deliberately too few nodes (NEW measurement): FIG/S6_indicators_measurement.jsonl.gz (measurement/S6_indicators.py);
      77 shapes x ka 3, 10, 30, 100 x TM, TE x 12 node factors. Error = difference to the recorded solution of v1.0 (far field, worst of 8 incidences).
  R2  Nystrom, PRODUCTION nodes: indicators of the v1.0 record vs the true error measured against the quadruple precision reference
      (OUT/k2_reference/quad_reference_cases.jsonl, 156 cases). No new computation.
  R3  FEM-PML: base run and sub-setting runs of the v1.0 records (p - 1, weak PML, half spline); error = difference to Nystrom.
      Indicators from the far field at 8 incidence angles, with the same definition as for Nystrom (`pipeline.indicators8`). No new computation.
Selection of points: 1e-12 <= error <= 0.1 and error >= 100 x the error estimate of the reference itself (R1, R3: max(delta_s, delta_eta)).
Ratio = indicator / error. Ratio < 1: the indicator understates the error.

Panels (x: true error, y: ratio): (a) R1 optical theorem, (b) R1 interior field residual, (c) R1 S unitarity,
                                  (d) R3 optical theorem, (e) R3 reciprocity, (f) R2 (three indicators).
Output: FIG/S6_indicators.{pdf,png,json}.   Usage: python fig_S6_indicators.py
"""
import os, sys, json, gzip, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator

MEAS = os.path.join(style.FIG, 'S6_indicators_measurement.jsonl.gz')          # the measurement script writes .jsonl; gzipped when finished (file size)
S5 = os.path.join(style.FIG, 'S5_sharp_corners_measurement.jsonl')
V10 = os.path.join(style.DATA, 'v1.0', 'cases.jsonl')
QUAD = os.path.join(style.OUT, 'k2_reference', 'quad_reference_cases.jsonl')
LOW, HIGH, FOLD = 1e-12, 1e-1, 100.0
FIVE = ('optical', 'S_unitarity', 'reciprocity', 'interior_curve', 'endpoints')


def ratio_summary(P, ind, error='err'):
    """P: list of points (dict). Ratio = indicator / error. Counts by region."""
    Q = [p for p in P if p.get(ind) is not None and p[ind] > 0]
    if not Q:
        return dict(n=0)
    o = np.array([p[ind] / p[error] for p in Q])
    i = int(np.argmin(o))
    lg, le = np.log(np.array([p[ind] for p in Q])), np.log(np.array([p[error] for p in Q]))
    sg, se = np.argsort(np.argsort(lg)), np.argsort(np.argsort(le))                    # ranks (Spearman)
    out = dict(n=int(len(o)), correlation_log=float(np.corrcoef(lg, le)[0, 1]), correlation_rank=float(np.corrcoef(sg, se)[0, 1]),
               slope_log=float(np.polyfit(le, lg, 1)[0]), median=float(np.median(o)), p5=float(np.percentile(o, 5)), p95=float(np.percentile(o, 95)), least=float(o.min()), largest=float(o.max()),
               below_1=int((o < 1).sum()), below_01=int((o < 0.1).sum()), below_001=int((o < 0.01).sum()), below_0001=int((o < 0.001).sum()),
               above_10=int((o > 10).sum()), above_100=int((o > 100).sum()),
               within_one_decade=int(((o >= 0.1) & (o <= 10)).sum()),
               smallest=dict({k: Q[i].get(k) for k in ('family', 'shape', 'ka', 'pol', 'factor', 'kind')}, error=Q[i][error], indicator=Q[i][ind], times_smaller=float(1 / o[i])))
    out['family'] = {}
    for a in 'ABCDE':
        oa = np.array([p[ind] / p[error] for p in Q if p['family'] == a])
        if len(oa):
            out['family'][a] = dict(n=int(len(oa)), median=float(np.median(oa)), least=float(oa.min()), largest=float(oa.max()), below_01=int((oa < 0.1).sum()), above_10=int((oa > 10).sum()))
    # median per decade of the error
    out['decade'] = []
    for a in range(-12, -1):
        m = np.array([(10.0 ** a <= p[error] < 10.0 ** (a + 1)) for p in Q])
        if m.sum() >= 10:
            out['decade'].append(dict(decade=[10.0 ** a, 10.0 ** (a + 1)], n=int(m.sum()), median=float(np.median(o[m])), p5=float(np.percentile(o[m], 5)), p95=float(np.percentile(o[m], 95)),
                                      below_01=int((o[m] < 0.1).sum())))
    return out


def read_r1():
    R = {}
    path_ = MEAS if os.path.exists(MEAS) else MEAS[:-3]
    for s in (gzip.open(path_, 'rt') if path_.endswith('.gz') else open(path_)):
        if s.strip():
            try:
                r = json.loads(s)
            except json.JSONDecodeError:                              # half line while the measurement is running
                continue
            R[r['key']] = r
    P, count = [], collections.Counter()
    for r in R.values():
        if 'error' in r:
            count['solver error'] += 1; continue
        e = r['eps_far_max']
        b = r['reference']
        bd = max(b['delta_self_far'], b['delta_eta_far'])
        count['runs'] += 1
        if not (LOW <= e <= HIGH):
            count['outside the window (error < 1e-12 or > 0.1)'] += 1; continue
        if e < FOLD * bd:
            count['close to the reference (error < 100 × max(δ_s, δ_η))'] += 1; continue
        g = r['indicators']
        p = dict(family=r['family'], shape=r['shape'], ka=r['ka'], pol=r['pol'], factor=r['factor'], N=r['N'], cornered=r['cornered'], err=e, err_near=r['eps_near_max'],
                 optical_8=g['optical_8'], optical=g['optical'], S_unitarity=g['S_unitarity'], reciprocity=g['reciprocity'], reciprocity_8=g['reciprocity_8'],
                 interior_curve=g['interior_curve'], interior_curve_rms=g['interior_curve_rms'], endpoints=g.get('endpoints'), kappa=g.get('kappa'),
                 err_column=r['eps_far'], optical_column=r['optical_column'])
        p['max_of_five'] = max(v for v in (p[k] for k in FIVE) if v is not None)
        P.append(p)
    return P, dict(count), len({(r['shape']) for r in R.values()})


def read_r2():
    L = {}
    for s in open(V10):
        r = json.loads(s)
        L[r['case_id']] = r
    P = []
    for s in open(QUAD):
        q = json.loads(s)
        r = L[q['case_id']]
        g = r['indicators']
        p = dict(family=q['family'], shape=q['shape'], ka=q['ka'], pol=q['pol'], N=q['N'], err=q['true']['far_8'], rounding=q['rounding']['far_8'], separation=q['separation']['far_8'],
                 optical_8=g.get('optical_8'), optical=g.get('optical'), S_unitarity=g.get('S_unitarity'), reciprocity_8=g.get('reciprocity_8'), reciprocity=g.get('reciprocity'),
                 interior_curve=g.get('interior_curve'), endpoints=g.get('endpoints'), delta_self=r['delta']['self']['far'], delta_eta=r['delta']['eta']['far'])
        p['max_of_five'] = max(v for v in (p[k] for k in FIVE) if v is not None)
        P.append(p)
    return P, L


def read_r3(L):
    P, count = [], collections.Counter()
    for r in L.values():
        fem = r['solvers'].get('fem')
        if not fem or 'ind' not in fem:
            count['no FEM'] += 1; continue
        d = r['delta']
        nys = max(d['self']['far'], d['eta']['far'])
        candidate = [('base', (d.get('cross_detail') or {}).get('far'), fem['ind'])]
        for k, v in (d.get('F_detail') or {}).items():
            if 'ind' in v and 'nys' in v:
                candidate.append((k, v['nys']['far'], v['ind']))
        for kind, e, g in candidate:
            count['runs'] += 1
            if e is None or not (LOW <= e <= HIGH):
                count['outside the window'] += 1; continue
            if e < FOLD * nys:
                count['close to the Nystrom error (error < 100 × max(δ_s, δ_η))'] += 1; continue
            P.append(dict(family=r['family'], shape=r['shape'], ka=r['ka'], pol=r['polarization'], kind=kind, tier=r['tier'], err=e, nys=nys, optical_8=g['optical_8'], reciprocity_8=g['reciprocity_8']))
    # independent check: Tier 0 (circle), error = FEM vs exact series
    tier0 = []
    for r in L.values():
        fk = r['delta'].get('fem_exact')
        fem = r['solvers'].get('fem')
        if fk and fem and 'ind' in fem and LOW <= fk['far'] <= HIGH:
            tier0.append(dict(family=r['family'], shape=r['shape'], ka=r['ka'], pol=r['polarization'], kind='base', err=fk['far'], optical_8=fem['ind']['optical_8'], reciprocity_8=fem['ind']['reciprocity_8']))
    return P, dict(count), tier0


def scatter_(ax, P, ind, color, mk='o', error='err', ms=1.5, alfa=0.35):
    Q = [p for p in P if p.get(ind) is not None and p[ind] > 0]
    x = np.array([p[error] for p in Q]); y = np.array([p[ind] / p[error] for p in Q])
    ax.plot(x, y, ls='none', marker=mk, ms=ms, mfc=color, mec='none', alpha=alfa, zorder=2, rasterized=True)
    return x, y


def median_line(ax, x, y, color, at_least=30):
    X, M = [], []
    for a in range(-12, -1):
        m = (x >= 10.0 ** a) & (x < 10.0 ** (a + 1))
        if m.sum() >= at_least:
            X.append(10.0 ** (a + 0.5)); M.append(np.median(y[m]))
    ax.plot(X, M, color=color, lw=style.THICK, ls='-', marker='o', ms=style.MARKER - 0.6, mfc='white', mec=color, mew=0.9, zorder=5)


if __name__ == '__main__':
    P1, s1, n_shape = read_r1()
    P2, L = read_r2()
    P3, s3, tier0 = read_r3(L)
    count = dict(description='S6: indicator / true error ratio. Error: far field, relative L2, worst of the 8 incidence angles. Ratio < 1: the indicator understates the error.',
                 selection=dict(lower=LOW, upper=HIGH, reference_factor=FOLD),
                 R1=dict(definition='Nystrom, deliberately too few nodes (0.15 ... 0.8 times the production rule); error = difference to the recorded v1.0 solution', source='FIG/S6_indicators_measurement.jsonl.gz',
                         tally=s1, shape=n_shape, point=len(P1), case=len({(p['shape'], p['ka'], p['pol']) for p in P1}),
                         error_range=[min(p['err'] for p in P1), max(p['err'] for p in P1)]),
                 R2=dict(definition='Nystrom, production nodes; error = difference to the quadruple precision reference (far_8)', source='OUT/k2_reference/quad_reference_cases.jsonl + indicators of the v1.0 record',
                         point=len(P2), error_range=[min(p['err'] for p in P2), max(p['err'] for p in P2)], rounding_dominant=int(sum(p['rounding'] > p['separation'] for p in P2))),
                 R3=dict(definition='FEM-PML (base + sub-settings); error = difference to the Nystrom production solution', source='DATA/v1.0/cases.jsonl', tally=s3, point=len(P3),
                         kind=dict(collections.Counter(p['kind'] for p in P3)), error_range=[min(p['err'] for p in P3), max(p['err'] for p in P3)]))
    for g in ('optical_8', 'optical', 'interior_curve', 'interior_curve_rms', 'endpoints', 'S_unitarity', 'reciprocity_8', 'reciprocity', 'max_of_five'):
        count['R1'][g] = ratio_summary(P1, g)
    count['R1']['interior_curve_vs_near_field'] = ratio_summary(P1, 'interior_curve', error='err_near')
    # column by column (same incidence angle): optical theorem residual vs the error at that angle
    PS = [dict(p, err=e, optical_s=o) for p in P1 for e, o in zip(p['err_column'], p['optical_column']) if LOW <= e <= HIGH]
    count['R1']['optical_column_by_column'] = ratio_summary(PS, 'optical_s')
    # reciprocity: holds on the circle by symmetry
    count['R1']['reciprocity_8_non_circle'] = ratio_summary([p for p in P1 if p['family'] != 'A'], 'reciprocity_8')
    for pol in ('TM', 'TE'):
        count['R1'][f'optical_8_{pol}'] = ratio_summary([p for p in P1 if p['pol'] == pol], 'optical_8')
        count['R1'][f'interior_curve_{pol}'] = ratio_summary([p for p in P1 if p['pol'] == pol], 'interior_curve')
    for corner, name in ((True, 'cornered'), (False, 'smooth')):
        count['R1'][f'interior_curve_{name}'] = ratio_summary([p for p in P1 if p['cornered'] == corner], 'interior_curve')
        count['R1'][f'optical_8_{name}'] = ratio_summary([p for p in P1 if p['cornered'] == corner], 'optical_8')
    for g in ('optical_8', 'optical', 'interior_curve', 'endpoints', 'S_unitarity', 'reciprocity_8', 'max_of_five', 'delta_self', 'delta_eta'):
        count['R2'][g] = ratio_summary(P2, g)
    for g in ('optical_8', 'reciprocity_8'):
        count['R3'][g] = ratio_summary(P3, g)
        count['R3'][g]['kind'] = {t: {k: v for k, v in ratio_summary([p for p in P3 if p['kind'] == t], g).items() if k not in ('family', 'decade')} for t in sorted({p['kind'] for p in P3})}
        count['R3'][g + '_tier0_exact_series'] = {k: v for k, v in ratio_summary(tier0, g).items() if k not in ('family', 'decade')}

    # absolute level of the indicator in FEM: does it sit on a floor independent of the error?
    for g in ('optical_8', 'reciprocity_8'):
        v = np.array([p[g] for p in P3]); e = np.array([p['err'] for p in P3])
        count['R3'][g]['absolute'] = dict(median=float(np.median(v)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)), below_1e11=int((v < 1e-11).sum()), below_1e10=int((v < 1e-10).sum()),
                                          error_median=float(np.median(e)), error_p5=float(np.percentile(e, 5)), error_p95=float(np.percentile(e, 95)))
    count['R1']['optical_8']['absolute'] = dict(median=float(np.median([p['optical_8'] for p in P1])), error_median=float(np.median([p['err'] for p in P1])))
    count['drawing'] = dict(median_line='median per decade of the error (at least 30 points)', off_axis={name: int(sum(1 for p in P if p.get(g) and (p[g] / p['err'] < 1e-8 or p[g] / p['err'] > 1e5)))
                                                                                                        for name, P, g in (('a', P1, 'optical_8'), ('b', P1, 'interior_curve'), ('c', P1, 'S_unitarity'), ('d', P3, 'optical_8'), ('e', P3, 'reciprocity_8'))})

    # two cases of an earlier test with the current solver: runs of the S5 measurement file
    old = {}
    if os.path.exists(S5):
        for s in open(S5):
            r = json.loads(s)
            if r.get('eta_fold', 1.0) != 1.0 or r['p'] != 16:
                continue
            if (r['shape'], r['ka'], r['ns']) in (('triangle_20', 10.0, 384), ('square', 200.0, 512)):
                g = r['indicators']
                e = r.get('eps_far_fine_max', r['eps_far_max']) if r['pol'] == 'TM' else r['eps_far_max']
                old[f"{r['shape']}_ka{r['ka']:g}_{r['pol']}_ns{r['ns']}"] = dict(N=r['N'], error=e, error_phi0_03=(r.get('eps_far_fine', r['eps_far']) if r['pol'] == 'TM' else r['eps_far'])[0],
                                                                               **{k: g.get(k) for k in ('optical_8', 'optical', 'S_unitarity', 'reciprocity_8', 'interior_curve', 'interior_curve_rms', 'endpoints', 'kappa')},
                                                                               times_smaller={k: (e / g[k] if g.get(k) else None) for k in ('optical_8', 'optical', 'interior_curve', 'interior_curve_rms', 'endpoints', 'S_unitarity')})
    count['earlier_test_current_solver'] = dict(cases=old, old=dict(square_ka200_TM=dict(N=2048, error_proxy=8.489720041597033e-06, optical=6.40186309114155e-08, fold=133),
                                                                    triangle20_ka10_TM=dict(ns=384, error_proxy=7.236060043216582e-05, interior_3point=1.08758382470621e-07, fold=665, interior_curve_rms=1.6865036009205348e-07, interior_curve_max=6.739999118511469e-07),
                                                                    source='earlier indicator test (single incidence angle phi0 = 0.3; error proxy = difference to a finer discretization)'))

    # ================================================================== drawing
    fig = style.figure('full', 0.80)
    gs = fig.add_gridspec(2, 3)
    ax = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)]
    panels = [(ax[0][0], P1, 'optical_8', style.BLUE, 'a', style.NYS + ', optical th.'), (ax[0][1], P1, 'interior_curve', style.VERMILION, 'b', style.NYS + ', interior'),
              (ax[0][2], P1, 'S_unitarity', style.GREEN, 'c', style.NYS + ', unitarity'),
              (ax[1][0], P3, 'optical_8', style.BLUE, 'd', 'FEM, optical th.'), (ax[1][1], P3, 'reciprocity_8', style.PURPLE, 'e', 'FEM, reciprocity')]
    for a_, P, g, color, letter, title in panels:
        x, y = scatter_(a_, P, g, color)
        median_line(a_, x, y, style.DARK_GREY)
        a_.text(0.17, 1.015, title, transform=a_.transAxes, ha='left', va='bottom', fontsize=style.FS_STRIP)
        style.panel_label(a_, letter)
    f = ax[1][2]
    for g, color, mk in (('optical_8', style.BLUE, 'o'), ('interior_curve', style.VERMILION, 's'), ('S_unitarity', style.GREEN, '^')):
        scatter_(f, P2, g, color, mk=mk, ms=2.6, alfa=0.7)
    f.text(0.17, 1.015, style.NYS + ', production', transform=f.transAxes, ha='left', va='bottom', fontsize=style.FS_STRIP)
    style.panel_label(f, 'f')
    for i in range(2):
        for j in range(3):
            a_ = ax[i][j]
            a_.set_xscale('log'); a_.set_yscale('log')
            for yv, ls in ((1.0, '-'), (0.1, ':'), (0.01, ':')):
                h = a_.axhline(yv, color=style.GUIDE, lw=style.THIN, ls=ls, zorder=1); h.set_gid('guide')
            a_.set_ylim(1e-8, 1e5)
            a_.yaxis.set_major_locator(FixedLocator([1e-6, 1e-4, 1e-2, 1e0, 1e2, 1e4]))
            a_.yaxis.set_minor_locator(NullLocator())
            if (i, j) == (1, 2):
                a_.set_xlim(1e-16, 1e-9)
                a_.xaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-9]))
            else:
                a_.set_xlim(3e-13, 3e-1)
                a_.xaxis.set_major_locator(FixedLocator([1e-12, 1e-9, 1e-6, 1e-3]))
            a_.xaxis.set_minor_locator(NullLocator())
            if j > 0:
                a_.tick_params(labelleft=False)
            if i == 0:
                a_.tick_params(labelbottom=False)
    for i in range(2):
        ax[i][0].set_ylabel('indicator / error')
    for j in range(3):
        ax[1][j].set_xlabel('relative $L_2$ error')
    handles = [Line2D([], [], color=style.BLUE, ls='none', marker='o', ms=3.2, label='optical th.'), Line2D([], [], color=style.VERMILION, ls='none', marker='s', ms=3.2, label='interior'),
               Line2D([], [], color=style.GREEN, ls='none', marker='^', ms=3.2, label='unitarity')]
    f.legend(handles=handles, loc='lower left', fontsize=style.FS_STRIP, handletextpad=0.2, labelspacing=0.2, borderaxespad=0.2)
    out = style.save(fig, 'S6_indicators', count)

    # ---- summary
    def write(name, o):
        if o.get('n'):
            print(f"  {name:34s} n={o['n']:5d} corr {o['correlation_log']:.3f}/{o['correlation_rank']:.3f} slope {o['slope_log']:.2f} median {o['median']:.3g} [{o['least']:.2g} ... {o['largest']:.3g}] p5 {o['p5']:.2g} p95 {o['p95']:.3g} | <1: {o['below_1']} <0.1: {o['below_01']} <0.01: {o['below_001']} <0.001: {o['below_0001']} >10: {o['above_10']} >100: {o['above_100']} | within one decade {o['within_one_decade']}")
    print('R1', s1, 'point', len(P1), 'case', count['R1']['case'], 'shapes', n_shape)
    for g in ('optical_8', 'optical', 'optical_column_by_column', 'interior_curve', 'interior_curve_rms', 'interior_curve_vs_near_field', 'endpoints', 'S_unitarity', 'reciprocity_8', 'reciprocity_8_non_circle', 'max_of_five',
              'optical_8_TM', 'optical_8_TE', 'interior_curve_TM', 'interior_curve_TE', 'interior_curve_cornered', 'interior_curve_smooth', 'optical_8_cornered', 'optical_8_smooth'):
        write(g, count['R1'][g])
    for g in ('optical_8', 'interior_curve', 'S_unitarity'):
        print('   family', g, {a: (v['n'], round(v['median'], 3), f"{v['least']:.2g}", v['below_01']) for a, v in count['R1'][g]['family'].items()})
        print('   smallest', count['R1'][g]['smallest'])
    print('R2', len(P2))
    for g in ('optical_8', 'optical', 'interior_curve', 'endpoints', 'S_unitarity', 'reciprocity_8', 'max_of_five', 'delta_self', 'delta_eta'):
        write(g, count['R2'][g])
    print('R3', s3, count['R3']['kind'])
    for g in ('optical_8', 'reciprocity_8'):
        write(g, count['R3'][g])
        for t, v in count['R3'][g]['kind'].items():
            write('   ' + t, v)
        write('   Tier 0 exact series', count['R3'][g + '_tier0_exact_series'])
        print('   family', {a: (v['n'], round(v['median'], 4), f"{v['least']:.2g}", f"{v['largest']:.2g}", v['below_01']) for a, v in count['R3'][g]['family'].items()})
        print('   smallest', count['R3'][g]['smallest'])
    print('old', json.dumps(count['earlier_test_current_solver']['cases'], indent=0)[:1500])
