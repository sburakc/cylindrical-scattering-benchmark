"""S5 - nodes needed by the Nystrom solver at a sharp corner: error vs nodes per edge; psi = 270, 300, 330, 340 deg; TM and TE.

Data: FIG/S5_sharp_corners_measurement.jsonl (measurement/S5_sharp_corners.py; groups main, ka30, p, dense, peak).
  (a) TM, (b) TE: far-field error (worst of 8 incidences) vs nodes per edge (equal on all edges), ka = 10, Kress order 16.
      Large open ring: the level nearest to the production node rule (512 * max(1, 90 deg/alpha)). Grey: negative control (8:1 rectangle,
      corners 270 deg).
  (c) psi = 340 deg, TM: densely sampled error (ns = 96 ... 1024, step 32; step 8 around the peak) for three Kress orders; thin lines:
      eta = 2k and k/2.
  (d) condition number kappa_1 of the same runs.
Reference: in TM for shapes with interior angle <= 30 deg the fine solution with 3 456 nodes per edge, otherwise and in TE the recorded
solution of v1.0. Points below the accuracy of the reference are not drawn (json: `reference_accuracy`).
Output: FIG/S5_sharp_corners.{pdf,png,json}.   Usage: python fig_S5_sharp_corners.py
"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

MEAS = os.path.join(style.FIG, 'S5_sharp_corners_measurement.jsonl')
QUAD = os.path.join(style.OUT, 'k2_reference', 'quad_reference_cases.jsonl')
NS = (48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2304)
SHAPES = [('square', 270.0, style.BLUE, 'o'), ('triangle_60', 300.0, style.GREEN, 's'), ('rhombus_30', 330.0, style.VERMILION, '^'), ('triangle_20', 340.0, style.PURPLE, 'D')]
TOL = (1e-6, 1e-9, 1e-12)


def read():
    D = collections.defaultdict(dict)
    for s in open(MEAS):
        if s.strip():
            r = json.loads(s)
            D[(r['shape'], r['ka'], r['pol'], r['p'], r.get('eta_fold', 1.0))][r['ns']] = r
    return D


def quad():
    Q = {}
    for s in open(QUAD):
        r = json.loads(s)
        Q[(r['shape'], r['ka'], r['pol'])] = r['true']['far_8']
    return Q


if __name__ == '__main__':
    D = read()
    Q = quad()
    count = dict(description='S5: Nystrom node need. Error: far field, relative L2 (1440 angles), worst of the 8 incidence angles; nodes per edge equal on all edges.',
                 source='FIG/S5_sharp_corners_measurement.jsonl', n_runs=int(sum(len(v) for v in D.values())))

    # ------------------------------------------------------------------ choice of the reference and its accuracy
    def curve(shp, ka, pol, p, eta=1.0):
        """(ns, error, name of the reference, accuracy of the reference). TM with a fine reference: against it; otherwise against the recorded solution."""
        d = D[(shp, ka, pol, p, eta)]
        ns = sorted(d)
        fine = pol == 'TM' and 'eps_far_fine_max' in d[ns[0]]
        e = np.array([d[n]['eps_far_fine_max'] if fine else d[n]['eps_far_max'] for n in ns])
        if fine:
            # accuracy of the fine reference: the smaller distance of the two finest independent discretizations (p = 16 and, if present, p = 20, ns = 2304) to it is an upper bound
            candidate = [D[(shp, ka, pol, q, 1.0)][2304]['eps_far_fine_max'] for q in (16, 20) if 2304 in D.get((shp, ka, pol, q, 1.0), {})]
            acc, refname = (min(candidate) if candidate else float('nan')), 'fine solution (ns = 3456, p = 16); upper bound of the accuracy: smaller distance of the ns = 2304 solutions to it'
        else:
            rec = d[ns[0]]['reference']
            if (shp, ka, pol) in Q:
                acc, refname = Q[(shp, ka, pol)], 'recorded v1.0 solution; true error measured against the quadruple precision reference'
            else:
                acc, refname = max(rec['delta_self_far'], rec['delta_eta_far']), 'recorded v1.0 solution; accuracy estimate max(δ_s, δ_η)'
        return np.array(ns), e, refname, float(acc), d

    def need(ns, e, tol, acc):
        """First level where the error falls below tol (grid value) + log-log interpolation. Not measurable if the tolerance is below 3 times the accuracy of the reference."""
        if tol < 3 * acc:
            return dict(grid=None, interp=None, reason='tolerance smaller than 3 times the accuracy of the reference')
        for i in range(len(ns)):
            if e[i] <= tol:
                if i == 0:
                    return dict(grid=int(ns[0]), interp=None)
                x = np.exp(np.log(ns[i - 1]) + (np.log(tol) - np.log(e[i - 1])) * (np.log(ns[i]) - np.log(ns[i - 1])) / (np.log(e[i]) - np.log(e[i - 1])))
                return dict(grid=int(ns[i]), interp=float(x), above_after=int(np.sum(e[i:] > tol)))
        return dict(grid=None, interp=None, reason=f'not reached within ns ≤ {int(ns[-1])} (smallest {e.min():.2e})')

    main = {}
    for shp, psi, color, mk in SHAPES + [('rectangle_8', 270.0, style.GREY, 'v')]:
        for pol in ('TM', 'TE'):
            ns, e, refname, acc, d = curve(shp, 10.0, pol, 16)
            rule = d[ns[0]]['rule_n_edge']
            nr = int(ns[np.argmin(np.abs(np.log(ns / max(rule))))])
            passes = e >= 3 * acc                                                   # points above 3 times the accuracy of the reference are drawn
            rises = [[int(ns[i]), int(ns[i + 1]), float(e[i + 1] / e[i])] for i in range(len(ns) - 1) if e[i + 1] > e[i] and e[i] > 30 * acc and ns[i + 1] in NS and ns[i] in NS]
            main[f'{shp}_{pol}'] = dict(psi=psi, ns=ns.tolist(), eps=e.tolist(), reference=refname, reference_accuracy=acc, drawn=passes.tolist(), rule_n_edge=rule, rule_nearest_ns=nr,
                                        eps_at_rule=float(e[list(ns).index(nr)]), need={f'{t:g}': need(ns[np.isin(ns, NS)], e[np.isin(ns, NS)], t, acc) for t in TOL},
                                        non_monotone_steps=rises, near_field=[d[n]['eps_near_max'] for n in ns] if 'eps_far_fine_max' not in d[ns[0]] or pol == 'TE' else [d[n]['eps_near_fine_max'] for n in ns])
    count['main_p16_ka10'] = main
    count['need_summary'] = {f'{t:g}': {k: v['need'][f'{t:g}']['interp'] for k, v in main.items()} for t in TOL}
    count['need_TM_over_TE'] = {f'{t:g}': {shp: (main[f'{shp}_TM']['need'][f'{t:g}']['interp'] / main[f'{shp}_TE']['need'][f'{t:g}']['interp']
                                                 if main[f'{shp}_TM']['need'][f'{t:g}']['interp'] and main[f'{shp}_TE']['need'][f'{t:g}']['interp'] else None) for shp, *_ in SHAPES} for t in TOL}
    count['need_over_square'] = {f'{t:g}': {f'{shp}_{pol}': (main[f'{shp}_{pol}']['need'][f'{t:g}']['interp'] / main[f'square_{pol}']['need'][f'{t:g}']['interp']
                                                            if main[f'{shp}_{pol}']['need'][f'{t:g}']['interp'] else None) for shp, *_ in SHAPES for pol in ('TM', 'TE')} for t in TOL}
    # error of the RECORDED solution at the production node rule: distance to the fine reference (TM, sharp), quadruple precision measurement or max(δ_s, δ_η)
    KR = {}
    for shp, psi, color, mk in SHAPES:
        for pol in ('TM', 'TE'):
            d0 = D[(shp, 10.0, pol, 16, 1.0)]
            r0 = d0[sorted(d0)[0]]
            if pol == 'TM' and 'recorded_fine_diff' in r0:
                eps, refname = r0['recorded_fine_diff']['far'], 'recorded solution vs fine solution (ns = 3456)'
            elif (shp, 10.0, pol) in Q:
                eps, refname = Q[(shp, 10.0, pol)], 'quadruple precision reference (OUT/k2_reference/quad_reference_cases.jsonl)'
            else:
                eps, refname = max(r0['reference']['delta_self_far'], r0['reference']['delta_eta_far']), 'estimate: max(δ_s, δ_η) (record)'
            KR[f'{shp}_{pol}'] = dict(psi=psi, n_edge=r0['reference']['n_edge'], ns=int(max(r0['reference']['n_edge'])), eps=float(eps), source=refname)
    count['recorded_solution_error'] = KR

    # ka = 30 (does the corner or the wavelength set the node need?)
    k30 = {}
    for shp in ('square', 'triangle_20'):
        for pol in ('TM', 'TE'):
            ns, e, refname, acc, d = curve(shp, 30.0, pol, 16)
            e10 = np.array(main[f'{shp}_{pol}']['eps'])[np.isin(main[f'{shp}_{pol}']['ns'], ns)]
            m = (ns >= 96) & (e > 30 * acc) & (e10 > 30 * main[f'{shp}_{pol}']['reference_accuracy'])
            k30[f'{shp}_{pol}'] = dict(ns=ns.tolist(), eps=e.tolist(), ratio_ka30_ka10={int(n): float(a / b) for n, a, b in zip(ns[m], e[m], e10[m])})
    count['ka30'] = k30

    # Kress order (p = 8, 12, 16, 20)
    P = {}
    for shp in ('rhombus_30', 'triangle_20'):
        for pol in ('TM', 'TE'):
            for p in (8, 12, 16, 20):
                ns, e, refname, acc, d = curve(shp, 10.0, pol, p)
                m = np.isin(ns, NS)
                P[f'{shp}_{pol}_p{p}'] = dict(ns=ns[m].tolist(), eps=e[m].tolist(), kappa=[d[n]['indicators']['kappa'] for n in ns[m]],
                                              rises=[[int(a), int(b), float(y / x)] for a, b, x, y in zip(ns[m][:-1], ns[m][1:], e[m][:-1], e[m][1:]) if y > x and x > 1e-10])
    count['kress_order'] = P

    # dense sampling: psi = 340 deg, TM
    DS = {}
    for p in (8, 12, 16):
        ns, e, refname, acc, d = curve('triangle_20', 10.0, 'TM', p)
        m = ns >= 96
        kappas = np.array([d[n]['indicators']['kappa'] for n in ns])
        peak = [dict(ns=int(ns[i]), eps=float(e[i]), kappa=float(kappas[i]), eps_neighbours=[float(e[i - 1]), float(e[i + 1])], kappa_neighbours=[float(kappas[i - 1]), float(kappas[i + 1])],
                     ns_neighbours=[int(ns[i - 1]), int(ns[i + 1])])
                for i in range(1, len(ns) - 1) if m[i] and e[i] > e[i - 1] and e[i] > e[i + 1]]
        step = np.diff(ns[m])
        DS[f'p{p}'] = dict(ns=ns[m].tolist(), eps=e[m].tolist(), kappa=kappas[m].tolist(), peaks=peak, n_rises=int(np.sum(np.diff(e[m]) > 0)),
                           dense_range=[int(ns[m][0]), int(ns[m][:-1][step <= 64][-1] + step[step <= 64][-1])], max_step=int(step.max()),
                           monotone_after_peak_ns=(int(peak[-1]['ns_neighbours'][1]) if peak else int(ns[m][0])),
                           rises_after_peak=int(np.sum(np.diff(e[m][ns[m] >= (peak[-1]['ns_neighbours'][1] if peak else 0)]) > 0)))
    for eta in (2.0, 0.5):
        ns, e, refname, acc, d = curve('triangle_20', 10.0, 'TM', 12, eta)
        kappas = np.array([d[n]['indicators']['kappa'] for n in ns])
        i = int(np.argmax(e))
        DS[f'p12_eta{eta:g}'] = dict(ns=ns.tolist(), eps=e.tolist(), kappa=kappas.tolist(), peak_ns=int(ns[i]), peak_eps=float(e[i]), peak_kappa=float(kappas[i]))
    n12 = np.array(DS['p12']['ns']); e12 = np.array(DS['p12']['eps'])
    mt = (n12 >= 448) & (n12 <= 576)
    DS['p12']['peak_448_576'] = dict(peak_ns=int(n12[mt][np.argmax(e12[mt])]), peak_eps=float(e12[mt].max()), min_before=float(e12[n12 <= 448].min()),
                                     min_before_ns=int(n12[n12 <= 448][np.argmin(e12[n12 <= 448])]))
    count['dense_psi340_TM'] = DS
    # peak at the same level at ka = 30 (p = 16, ns = 384): does it depend on the corner or on the wavenumber?
    count['peak_ka_independence'] = dict(p=16, ns=384, eps_ka10=main['triangle_20_TM']['eps'][main['triangle_20_TM']['ns'].index(384)], eps_ka30=k30['triangle_20_TM']['eps'][k30['triangle_20_TM']['ns'].index(384)],
                                         kappa_ka10=D[('triangle_20', 10.0, 'TM', 16, 1.0)][384]['indicators']['kappa'], kappa_ka30=D[('triangle_20', 30.0, 'TM', 16, 1.0)][384]['indicators']['kappa'],
                                         kappa_ka30_neighbours=[D[('triangle_20', 30.0, 'TM', 16, 1.0)][n]['indicators']['kappa'] for n in (256, 512)])

    # kappa_1 of the recorded (production) solutions: polygonal shapes, TM, ka <= 30 (the slice where the corner rule dominates). Since the
    # peaks do not depend on ka, a shape that hits a peak would have a high kappa_1 at every ka: the median per shape is used.
    V10 = os.path.join(style.DATA, 'v1.0', 'cases.jsonl')
    KP = collections.defaultdict(list)
    for s_ in open(V10):
        r = json.loads(s_)
        if r['family'] in 'CDE' and r['polarization'] == 'TM' and r['ka'] <= 30 and r['indicators'].get('kappa'):
            KP[r['shape']].append(r['indicators']['kappa'])
    med = {k: float(np.median(v)) for k, v in KP.items()}
    rank = sorted(med, key=lambda k: -med[k])
    count['record_kappa_scan'] = dict(definition='v1.0, polygonal shapes (families C, D, E), TM, ka ≤ 30: median of κ₁ per shape', shape=len(med), case=int(sum(len(v) for v in KP.values())),
                                      median_of_medians=float(np.median(list(med.values()))), above_1e5=int(sum(v > 1e5 for v in med.values())),
                                      largest_five=[dict(shape=k, kappa_median=med[k], kappa_max=float(max(KP[k]))) for k in rank[:5]],
                                      sharp={k: med[k] for k in ('triangle_20', 'arrow_300', 'rhombus_30', 'triangle_60') if k in med})

    # ================================================================== drawing
    fig = style.figure('full', 1.12)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.78, 0.5])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], sharey=a)
    c = fig.add_subplot(gs[1, :])
    d_ = fig.add_subplot(gs[2, :], sharex=c)

    for ax, pol in ((a, 'TM'), (b, 'TE')):
        handles = []
        for shp, psi, color, mk in [('rectangle_8', 270.0, style.GREY, 'v')] + SHAPES:
            v = main[f'{shp}_{pol}']
            ns = np.array(v['ns']); e = np.array(v['eps']); g = np.array(v['drawn']) & np.isin(ns, NS)
            filled = pol == 'TM'
            ii = np.nonzero(np.isin(ns, NS))[0]
            segment, end = [], None                                            # consecutive drawn levels form one segment; the line breaks at a skipped level
            for i in ii:
                if g[i]:
                    if end is None:
                        segment.append([])
                    segment[-1].append(i); end = i
                else:
                    end = None
            for pr in segment:
                ax.plot(ns[pr], e[pr], color=color, lw=(style.THICK if shp != 'rectangle_8' else style.STRIP), ls=('-' if filled else style.DASHED), marker=mk,
                        ms=(style.MARKER + 0.4 if shp != 'rectangle_8' else style.MARKER - 0.6), mfc=(color if filled else 'white'), mec=color, mew=0.8, zorder=(4 if shp != 'rectangle_8' else 3))
            if shp != 'rectangle_8':
                rec = KR[f'{shp}_{pol}']
                ax.plot([rec['ns']], [rec['eps']], ls='none', marker='o', ms=style.MARKER + 3.4, mfc='none', mec=color, mew=1.0, zorder=5)
                handles.append(Line2D([], [], color=color, lw=style.THICK, ls=('-' if filled else style.DASHED), marker=mk, ms=style.MARKER + 0.4, mfc=(color if filled else 'white'), mec=color, label=f'${psi:.0f}^\\circ$'))
        handles.append(Line2D([], [], color=style.GREY, lw=style.STRIP, ls=('-' if pol == 'TM' else style.DASHED), marker='v', ms=style.MARKER - 0.6, mfc=(style.GREY if pol == 'TM' else 'white'), mec=style.GREY, label='thin rectangle'))
        handles.append(Line2D([], [], color=style.DARK_GREY, ls='none', marker='o', ms=style.MARKER + 3.4, mfc='none', mec=style.DARK_GREY, mew=1.0, label='stored solution'))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(40, 2800)
        ax.xaxis.set_major_locator(FixedLocator([48, 96, 192, 384, 768, 1536]))
        ax.xaxis.set_major_formatter(FixedFormatter(['48', '96', '192', '384', '768', '1536']))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('nodes per side')
        if pol == 'TM':
            ax.legend(handles=handles[:4], loc='lower left', fontsize=style.FS_STRIP, handlelength=1.8, labelspacing=0.25, borderaxespad=0.3, title=r'TM, $\psi$', title_fontsize=style.FS_STRIP)
        else:
            ax.legend(handles=handles[4:], loc='upper right', fontsize=style.FS_STRIP, handlelength=1.8, labelspacing=0.25, borderaxespad=0.3, title='TE', title_fontsize=style.FS_STRIP)
    a.set_ylim(1e-15, 1e0)
    style.log_ticks(a, 'y', step=3)
    a.set_ylabel('relative $L_2$ error of the far field')
    b.tick_params(labelleft=False)

    # ---- (c), (d)
    series = [('p8', style.ORANGE, '^', r'$p=8$'), ('p12', style.DARK_GREY, 's', r'$p=12$'), ('p16', style.PURPLE, 'D', r'$p=16$')]
    handles_c = []
    for name, color, mk, lab in series:
        v = DS[name]
        c.plot(v['ns'], v['eps'], color=color, lw=style.THICK, ls='-', marker=mk, ms=style.MARKER - 1.4, mfc=color, mec=color, mew=0.5, zorder=4)
        d_.plot(v['ns'], v['kappa'], color=color, lw=style.THICK, ls='-', marker=mk, ms=style.MARKER - 1.4, mfc=color, mec=color, mew=0.5, zorder=4)
        handles_c.append(Line2D([], [], color=color, lw=style.THICK, marker=mk, ms=style.MARKER - 1.4, mfc=color, mec=color, label=lab))
    for ax in (c, d_):
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(90, 2450)
        ax.xaxis.set_major_locator(FixedLocator([96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2304]))
        ax.xaxis.set_major_formatter(FixedFormatter(['96', '128', '192', '256', '384', '512', '768', '1024', '1536', '2304']))
        ax.xaxis.set_minor_locator(NullLocator())
    c.set_ylim(1e-12, 1e0)
    style.log_ticks(c, 'y', step=2)
    c.set_ylabel('relative $L_2$ error')
    c.tick_params(labelbottom=False)
    c.legend(handles=handles_c, loc='lower left', ncol=3, fontsize=style.FS_STRIP, handlelength=2.2, labelspacing=0.25, columnspacing=1.2, borderaxespad=0.3, title='grading order', title_fontsize=style.FS_STRIP)
    d_.set_ylim(1e3, 1e7)
    style.log_ticks(d_, 'y', step=1)
    d_.set_ylabel(r'$\kappa_1$')
    d_.set_xlabel(r'nodes per side ($\psi=340^\circ$, TM)')
    style.panel_label(a, 'a'); style.panel_label(b, 'b'); style.panel_label(c, 'c'); style.panel_label(d_, 'd')
    out = style.save(fig, 'S5_sharp_corners', count)

    # ---- summary
    f = lambda x: 'none' if x is None else f'{x:.0f}'
    for k, v in main.items():
        print(f"{k:16s} psi={v['psi']:.0f} reference acc. {v['reference_accuracy']:.1e} at rule (ns {v['rule_nearest_ns']}) {v['eps_at_rule']:.1e} | need 1e-6/1e-9/1e-12: "
              f"{f(v['need']['1e-06']['interp'])} / {f(v['need']['1e-09']['interp'])} / {f(v['need']['1e-12']['interp'])} | non-monotone {v['non_monotone_steps']}")
    print('TM/TE need ratio', count['need_TM_over_TE']); print('ratio to square', count['need_over_square']); print('recorded solution', {k: (v['ns'], f"{v['eps']:.1e}", v['source'][:22]) for k, v in KR.items()})
    print('ka30/ka10', {k: {n: round(x, 2) for n, x in v['ratio_ka30_ka10'].items()} for k, v in k30.items()})
    for k, v in DS.items():
        if 'peaks' in v:
            print(k, 'rising steps', v['n_rises'], 'dense range', v['dense_range'], 'after peak', v['monotone_after_peak_ns'], v['rises_after_peak'], 'peaks', [(t['ns'], f"{t['eps']:.1e}", f"{t['kappa']:.1e}", [f'{x:.1e}' for x in t['eps_neighbours']], [f'{x:.1e}' for x in t['kappa_neighbours']]) for t in v['peaks']])
        else:
            print(k, v['peak_ns'], f"{v['peak_eps']:.1e}", f"{v['peak_kappa']:.1e}")
    print('p12 peak', DS['p12']['peak_448_576'])
    print('ka independence', count['peak_ka_independence'])
    print('record kappa_1 scan', count['record_kappa_scan'])
    for k, v in P.items():
        print(k, [f'{x:.1e}' for x in v['eps']], 'rises', v['rises'])
