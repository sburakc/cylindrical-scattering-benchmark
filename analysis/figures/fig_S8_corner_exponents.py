"""S8 - corner exponent: the exponent of the computed surface current near a corner agrees with 1/n - 1 (TM) and min(1/n, 2) (TE) (n = psi/pi).

Data: FIG/S8_corner_exponents_measurement.json.gz (measurement/S8_corner_exponents.py; 1 556 cornered cases of the core set v1.0, 10 516 corner rows),
      FIG/S8_corner_exponents_check.json (measurement/S8_corner_exponents_check.py; test of the Kress order and of the node count).
  (a) exponent of the record (sliding band of the solver, 8 incidence angles) vs exterior angle psi; theory curves. "No data" corners are stated in text.
  (b) local exponent (least-squares slope in a one-decade window) vs distance to the corner rho/lambda; four TM and two TE sample corners.
  (c) |fitted exponent - theory| vs fit interval (six FIXED intervals, 32 incidence angles): TM, TE (convex) median and 95 %; slope difference
      of the second solver (FEM trace) and Nystrom in the same interval.
Output: FIG/S8_corner_exponents.{pdf,png,json}.   Usage: python fig_S8_corner_exponents.py
"""
import os, sys, json, gzip, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, LogLocator

MEAS = os.path.join(style.FIG, 'S8_corner_exponents_measurement.json.gz')
CHECK = os.path.join(style.FIG, 'S8_corner_exponents_check.json')


def summary(v):
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) == 0:
        return dict(n=0)
    return dict(n=int(len(v)), median=float(np.median(v)), p95=float(np.percentile(v, 95)), largest=float(v.max()), least=float(v.min()),
                below_1e3=int((v < 1e-3).sum()), below_1e4=int((v < 1e-4).sum()), below_1e6=int((v < 1e-6).sum()))


def local_exponent(o, half=0.5, step=0.125, at_least=4):
    """Local exponent: least-squares slope with the reliable nodes in a one-decade window (+- half) centred in log10 rho."""
    r = np.array(o['rho'], float); q = np.array(o['magnitude'], float)
    g = np.array(o['reliable'], bool) & (q > 0) & (r > 0)
    lr, lq = np.log10(r[g]), np.log10(q[g])
    X, Y = [], []
    for c in np.arange(-16.0, -0.49, step):
        m = (lr >= c - half) & (lr < c + half)
        if m.sum() >= at_least and lr[m].max() - lr[m].min() > 0.5:
            X.append(10.0 ** c); Y.append(float(np.polyfit(lr[m], lq[m], 1)[0]))
    return np.array(X), np.array(Y)


if __name__ == '__main__':
    J = json.load(gzip.open(MEAS, 'rt'))
    S = J['lines']
    AR = J['interval']
    TM = [s for s in S if s['pol'] == 'TM']
    TEd = [s for s in S if s['pol'] == 'TE' and not s['info']]
    TEi = [s for s in S if s['pol'] == 'TE' and s['info']]
    count = dict(description='S8: corner exponent. Deviation = median per corner of |fitted exponent - theory| (curves: incidence angle x two half edges).',
                 source='FIG/S8_corner_exponents_measurement.json.gz', case=len({(s['shape'], s['ka'], s['pol']) for s in S}), corner_line=len(S),
                 vertices=dict(TM=len(TM), TE_convex=len(TEd), TE_concave_diag=len(TEi)),
                 theory='TM: 1/n − 1;  TE: min(1/n, 2);  n = ψ/π, ψ exterior angle',
                 interval=AR, interval_rule='an interval is used only if its upper end is ≤ 0.1 × shorter adjacent edge; exponent: log|q| vs log ρ least squares; 32 incidence angles × 2 half edges')

    # ------------------------------------------------------------------ fixed intervals
    def interval_summary(G):
        out = []
        for i in range(len(AR)):
            v = [s['interval'][i].get('deviation_median') for s in G if s['interval'][i]]
            o = summary(v)
            o['interval'] = AR[i]
            out.append(o)
        return out
    count['constant_range'] = dict(TM=interval_summary(TM), TE_convex=interval_summary(TEd), TE_concave_diag=interval_summary(TEi))

    # ------------------------------------------------------------------ record (sliding band, 8 angles) and 32-angle remeasurement
    def record_summary(G):
        v8 = [s['record8'].get('deviation_median') if s['record8'] else None for s in G]
        o = summary(v8)
        o['no_data'] = int(sum(x is None for x in v8))
        o['above_1e3'] = int(sum((x is not None and x > 1e-3) for x in v8))
        d = [abs(s['record8']['slope_median'] - s['sliding32']['slope_median']) for s in G
             if s['record8'] and s['sliding32'] and s['record8'].get('slope_median') is not None and s['sliding32'].get('slope_median') is not None]
        o['diff_8_32'] = summary(d)
        return o
    count['record_sliding_band'] = dict(TM=record_summary(TM), TE_convex=record_summary(TEd), TE_concave_diag=record_summary(TEi))
    count['record_sliding_band']['note'] = 'diff_8_32: difference of the slope median per corner between the 8-angle record and the 32-angle remeasurement; the measurement file stores slopes with 9 significant digits, a difference below 1e-9 shows as 0'
    missing = [s for s in TM + TEd if not (s['record8'] and s['record8'].get('deviation_median') is not None)]
    count['no_data'] = dict(number=len(missing),
                            distribution={f"{k[0]} interior {k[1]:.0f}° ({k[2]})": v for k, v in sorted(collections.Counter((s['shape'], s['interior_angle'], s['pol']) for s in missing).items())},
                            ka={f"{k[0]} interior {k[1]:.0f}°": sorted({s['ka'] for s in missing if (s['shape'], s['interior_angle']) == k}) for k in sorted({(s['shape'], s['interior_angle']) for s in missing})},
                            in_constant_range=[dict(shape=s['shape'], ka=s['ka'], pol=s['pol'], interior_angle=s['interior_angle'], expected=s['expected'],
                                                    measured={str(AR[i]): s['interval'][i].get('slope_median') for i in range(len(AR)) if s['interval'][i] and s['interval'][i].get('slope_median') is not None})
                                               for s in missing])
    count['no_data']['in_constant_range_measured'] = int(sum(bool(x['measured']) for x in count['no_data']['in_constant_range']))
    for x in count['no_data']['in_constant_range']:
        x['deviation'] = {k: abs(v - x['expected']) for k, v in x['measured'].items()}

    # TE symmetric mode (shape + incidence symmetric about the bisector of the corner): expected min(2/n, 2)
    sim = [s['record8'].get('symmetric_deviation') for s in TEd + TEi if s['record8'] and s['record8'].get('symmetric_deviation') is not None]
    count['TE_symmetric'] = summary(sim)

    # ------------------------------------------------------------------ second solver: FEM trace vs Nystrom, same nodes and interval
    def fem_summary(G):
        out = []
        i0 = J['fem_first_range']
        for m in range(len(AR) - i0):
            v = [s['fem'][m].get('diff_median') for s in G if s.get('fem') and s['fem'][m]]
            o = summary(v)
            o['interval'] = AR[i0 + m]
            out.append(o)
        return out
    count['fem_nystrom_slope_diff'] = dict(TM=fem_summary(TM), TE_convex=fem_summary(TEd))

    # ------------------------------------------------------------------ growth of the deviation with rho (next term rho^{1/n})
    growth = {}
    for psi in (340.0, 330.0, 300.0, 270.0, 240.0, 225.0, 210.0):
        G = [s for s in TM if abs(s['psi'] - psi) < 0.05]
        x, y = [], []
        for i in (3, 4, 5):
            v = [s['interval'][i].get('deviation_median') for s in G if s['interval'][i] and s['interval'][i].get('deviation_median') is not None]
            if len(v) >= 5:
                x.append(np.sqrt(AR[i][0] * AR[i][1])); y.append(np.median(v))
        if len(x) == 3:
            growth[f'{psi:.0f}'] = dict(vertices=len(G), exponent=float(np.polyfit(np.log(x), np.log(y), 1)[0]), one_over_n=180.0 / psi, median=[float(v) for v in y])
    count['deviation_growth_exponent_TM'] = growth

    # ------------------------------------------------------------------ grading test
    if os.path.exists(CHECK):
        count['grading_test'] = json.load(open(CHECK))['summary']

    # ------------------------------------------------------------------ (a) exponent of the record per psi
    def psi_groups(G):
        D = collections.defaultdict(list)
        for s in G:
            if s['record8'] and s['record8'].get('slope_median') is not None:
                D[round(s['psi'], 1)].append(s['record8']['slope_median'])
        ps = sorted(D)
        return np.array(ps), np.array([np.median(D[p]) for p in ps]), np.array([len(D[p]) for p in ps]), np.array([np.ptp(D[p]) for p in ps])
    pa = {name: psi_groups(G) for name, G in (('TM', TM), ('TE_convex', TEd), ('TE_concave_diag', TEi))}
    count['a_psi'] = {name: dict(psi=v[0].tolist(), exponent_median=v[1].tolist(), vertices=v[2].tolist(), spread=v[3].tolist(), distinct_angles=int(len(v[0])),
                                 psi_range=[float(v[0].min()), float(v[0].max())]) for name, v in pa.items()}

    # ------------------------------------------------------------------ (b) sample corners
    SAMPLE = [('triangle_20', 10.0, 'TM', 20.0), ('square', 10.0, 'TM', 90.0), ('L', 10.0, 'TM', 270.0), ('arrow_300', 20.0, 'TM', 300.0),
              ('triangle_20', 10.0, 'TE', 20.0), ('square', 10.0, 'TE', 90.0)]
    samp = {}
    for shp, ka, pol, inner in SAMPLE:
        o = [x for x in J['samples'] if x['shape'] == shp and x['ka'] == ka and x['pol'] == pol and abs(x['interior_angle'] - inner) < 1e-6][0]
        X, Y = local_exponent(o)
        expv = (1.0 / o['n'] - 1.0) if pol == 'TM' else min(1.0 / o['n'], 2.0)
        samp[(shp, pol, inner)] = (X, Y, expv, o)
    count['b_sample'] = [dict(shape=k[0], pol=k[1], interior_angle=k[2], psi=360.0 - k[2], ka=v[3]['ka'], phi0=v[3]['phi0'], expected=v[2], rho_range=[float(v[0].min()), float(v[0].max())],
                              deviation_min=float(np.min(np.abs(v[1] - v[2]))), window='one decade (±0.5), at least 4 reliable nodes') for k, v in samp.items()]

    # ================================================================== drawing
    fig = style.figure('full', 0.92)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])

    # ---- (a)
    pp = np.linspace(55, 345, 400)
    h1, = a.plot(pp, 180.0 / pp - 1.0, color=style.BLUE, lw=style.STRIP, ls='-', zorder=2)
    h2, = a.plot(pp, np.minimum(180.0 / pp, 2.0), color=style.VERMILION, lw=style.STRIP, ls=style.DASHED, zorder=2)
    a.plot(pa['TM'][0], pa['TM'][1], ls='none', marker='o', ms=style.MARKER - 0.6, mfc=style.BLUE, mec=style.BLUE, mew=0.5, zorder=4)
    a.plot(pa['TE_convex'][0], pa['TE_convex'][1], ls='none', marker='s', ms=style.MARKER - 0.4, mfc='white', mec=style.VERMILION, mew=0.7, zorder=3)
    a.plot(pa['TE_concave_diag'][0], pa['TE_concave_diag'][1], ls='none', marker='s', ms=style.MARKER - 0.4, mfc='white', mec=style.GREY, mew=0.7, zorder=3)
    hv = a.axvline(180.0, color=style.GUIDE, lw=style.THIN, ls=':', zorder=1); hv.set_gid('guide')
    a.set_xlim(45, 355)
    a.set_ylim(-0.75, 2.35)
    a.set_xticks(range(60, 361, 30))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2])
    a.set_xlabel(r'exterior angle $\psi$ (degrees)')
    a.set_ylabel('exponent')
    handles = [Line2D([], [], color=style.BLUE, lw=style.STRIP, marker='o', ms=style.MARKER - 0.6, mfc=style.BLUE, mec=style.BLUE, label=r'TM, $1/n-1$'),
               Line2D([], [], color=style.VERMILION, lw=style.STRIP, ls=style.DASHED, marker='s', ms=style.MARKER - 0.4, mfc='white', mec=style.VERMILION, label=r'TE, $\min(1/n,2)$'),
               Line2D([], [], color=style.GREY, ls='none', marker='s', ms=style.MARKER - 0.4, mfc='white', mec=style.GREY, label='TE, diagnostic only')]
    a.legend(handles=handles, loc='upper right', fontsize=style.FS_STRIP, handlelength=2.2, labelspacing=0.3, borderaxespad=0.4)
    vy = count['no_data']
    n60 = sum(1 for s in missing if abs(s['psi'] - 60.0) < 0.05); t60 = sum(1 for s in TM if abs(s['psi'] - 60.0) < 0.05)
    n90 = sum(1 for s in missing if abs(s['psi'] - 90.0) < 0.05); t90 = sum(1 for s in TM if abs(s['psi'] - 90.0) < 0.05)
    count['a_no_data_text'] = dict(psi60=[n60, t60], psi90=[n90, t90], other=len(missing) - n60 - n90)
    a.text(66, -0.52, f'TM, no data: {n60} of {t60} corners at $60^\\circ$, {n90} of {t90} at $90^\\circ$', fontsize=style.FS_STRIP, color=style.DARK_GREY, ha='left', va='center')

    # ---- (b)
    series_b = [(('triangle_20', 'TM', 20.0), style.PURPLE, '-', r'$340^\circ$'), (('square', 'TM', 90.0), style.BLUE, '-', r'$270^\circ$'),
                (('L', 'TM', 270.0), style.VERMILION, '-', r'$90^\circ$'), (('arrow_300', 'TM', 300.0), style.GREEN, '-', r'$60^\circ$'),
                (('triangle_20', 'TE', 20.0), style.PURPLE, style.DASHED, None), (('square', 'TE', 90.0), style.BLUE, style.DASHED, None)]
    handles_b = []
    for k, color, ls, lab in series_b:
        X, Y, expv, o = samp[k]
        g = b.axhline(expv, color=style.GUIDE, lw=style.THIN, ls='-', zorder=1); g.set_gid('guide')
        b.plot(X, Y, color=color, lw=style.THICK, ls=ls, zorder=3)
        if lab:
            handles_b.append(Line2D([], [], color=color, lw=style.THICK, label=lab))
    handles_b.append(Line2D([], [], color=style.DARK_GREY, lw=style.THICK, ls='-', label='TM'))
    handles_b.append(Line2D([], [], color=style.DARK_GREY, lw=style.THICK, ls=style.DASHED, label='TE'))
    b.set_xscale('log')
    b.set_xlim(1e-16, 1.0)
    b.set_ylim(-0.75, 2.35)
    b.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2])
    b.xaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0]))
    b.xaxis.set_minor_locator(NullLocator())
    b.set_xlabel(r'distance from the corner $\rho/\lambda$')
    b.set_ylabel('local exponent')
    b.legend(handles=handles_b, loc='center left', bbox_to_anchor=(0.02, 0.60), ncol=2, fontsize=style.FS_STRIP, handlelength=1.6, labelspacing=0.3, columnspacing=1.0, borderaxespad=0.2)

    # ---- (c)
    for i in range(len(AR) + 1):
        xv = AR[i][0] if i < len(AR) else AR[-1][1]
        g = c.axvline(xv, color=style.GUIDE, lw=style.THIN, ls=':', zorder=1); g.set_gid('guide')
    xm = np.array([np.sqrt(r[0] * r[1]) for r in AR])

    def series_c(summ, color, mk, filled, shift, ls):
        ii = [i for i in range(len(AR)) if summ[i]['n'] >= 20]
        x = xm[ii] * shift
        med = np.array([summ[i]['median'] for i in ii]); p95 = np.array([summ[i]['p95'] for i in ii])
        c.plot(x, med, color=color, lw=style.THICK, ls=ls, marker=mk, ms=style.MARKER + 0.6, mfc=(color if filled else 'white'), mec=color, mew=0.8, zorder=4)
        for xx, m, p in zip(x, med, p95):
            c.plot([xx, xx], [m, p], color=color, lw=style.THIN + 0.2, ls='-', zorder=3)
            c.plot([xx], [p], ls='none', marker='_', ms=style.MARKER + 1.0, mec=color, mew=0.8, zorder=3)
    series_c(count['constant_range']['TM'], style.BLUE, 'o', True, 10 ** -0.18, '-')
    series_c(count['constant_range']['TE_convex'], style.VERMILION, 's', False, 10 ** 0.18, style.DASHED)
    i0 = J['fem_first_range']
    fz = count['fem_nystrom_slope_diff']
    jj = [m for m in range(len(AR) - i0) if fz['TM'][m]['n'] >= 20 and m >= 1]
    c.plot(xm[[i0 + m for m in jj]] * 10 ** -0.18, [fz['TM'][m]['median'] for m in jj], color=style.GREEN, lw=style.THICK, ls='-', marker='D', ms=style.MARKER, mfc=style.GREEN, mec=style.GREEN, mew=0.8, zorder=5)
    c.plot(xm[[i0 + m for m in jj]] * 10 ** 0.18, [fz['TE_convex'][m]['median'] for m in jj], color=style.GREEN, lw=style.THICK, ls=style.DASHED, marker='D', ms=style.MARKER, mfc='white', mec=style.GREEN, mew=0.8, zorder=5)
    c.set_xscale('log'); c.set_yscale('log')
    c.set_xlim(1e-16, 1.0)
    c.set_ylim(1e-9, 3e1)
    c.xaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0]))
    c.xaxis.set_minor_locator(NullLocator())
    style.log_ticks(c, 'y', step=2)
    c.set_xlabel(r'fit range in $\rho/\lambda$')
    c.set_ylabel(r'$|$fitted $-$ expected exponent$|$')
    handles_c = [Line2D([], [], color=style.BLUE, lw=style.THICK, marker='o', ms=style.MARKER + 0.6, mfc=style.BLUE, mec=style.BLUE, label='TM'),
                 Line2D([], [], color=style.VERMILION, lw=style.THICK, ls=style.DASHED, marker='s', ms=style.MARKER + 0.6, mfc='white', mec=style.VERMILION, label='TE'),
                 Line2D([], [], color=style.GREEN, lw=style.THICK, marker='D', ms=style.MARKER, mfc=style.GREEN, mec=style.GREEN, label=r'FEM $-$ ' + style.NYS)]
    c.legend(handles=handles_c, loc='upper left', fontsize=style.FS_STRIP, handlelength=2.0, labelspacing=0.3, borderaxespad=0.3)
    style.panel_label(a, 'a')
    style.panel_label(b, 'b')
    style.panel_label(c, 'c')
    out = style.save(fig, 'S8_corner_exponents', count)

    # ---- summary
    for name in ('TM', 'TE_convex', 'TE_concave_diag'):
        print(name)
        for o in count['constant_range'][name]:
            if o['n']:
                print(f"   {str(o['interval']):18s} n={o['n']:5d} median {o['median']:.2e} p95 {o['p95']:.2e} max {o['largest']:.2e}  <1e-3: {o['below_1e3']}  <1e-4: {o['below_1e4']}")
        k = count['record_sliding_band'][name]
        print(f"   record: n={k['n']} median {k.get('median', float('nan')):.2e} p95 {k.get('p95', float('nan')):.2e} max {k.get('largest', float('nan')):.2e} no data {k['no_data']} >1e-3: {k['above_1e3']}; 8 vs 32: {k['diff_8_32']}")
    print('no data', vy['number'], vy['distribution'], vy['ka'], 'measured in a fixed interval', vy['in_constant_range_measured'])
    print([(x['shape'], x['ka'], x['interior_angle'], x['measured']) for x in vy['in_constant_range'] if x['measured']][:8])
    print('FEM', [(o['interval'], o['n'], f"{o['median']:.1e}") for o in fz['TM'] if o['n']], [(o['interval'], o['n'], f"{o['median']:.1e}") for o in fz['TE_convex'] if o['n']])
    print('growth', {k: (round(v['exponent'], 3), round(v['one_over_n'], 3), v['vertices']) for k, v in growth.items()})
    print('symmetric TE', count['TE_symmetric'])
    print('a', {k: (v['distinct_angles'], v['psi_range'], max(v['spread'])) for k, v in count['a_psi'].items()}, count['a_no_data_text'])
    print('b', [(x['shape'], x['pol'], x['psi'], x['rho_range'], f"{x['deviation_min']:.1e}") for x in count['b_sample']])
    print('test', count.get('grading_test'))
