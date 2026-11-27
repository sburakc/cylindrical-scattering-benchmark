"""S4 - limits of the FEM reference: without corner refinement a high order is not enough; a weak PML leaves a floor at high ka.

Data: FIG/S4_fem_limits_measurement.jsonl (measurement/S4_fem_limits.py; current solver `cylscat.engine.fem.fem_general`).
  (a) corner refinement level L (RefineHP, corner element 1/8 per level) vs far-field error (FEM vs Nystrom; worst of 8 incidences), ka = 10,
      four corner angles (psi = 270, 300, 330, 340 deg) + square ka = 100. Line: eps(L = 0) * 8^{-2L/n} (n = psi/pi).
  (b) polynomial order p vs error: square without refinement (L = 0), square with refinement (L = 8), circle (exact series). Negative control:
      MANUFACTURED smooth solution on the unrefined square mesh (p = 10).
  (c) PML thickness: circle, FEM vs 30-digit series, ka = 10 ... 200, d_PML = 0.5, 1, 1.5, 2 lambda.
Earlier numbers: INPUTS/g1_reference.json (test G1; single incidence phi0 = 0.3 rad), compared through column 0; the difference is written
to the json.
Point that could not be run (PML 2 lambda, ka = 200; peak about 5.9 GB): READ from INPUTS/pml_scan.json and shown with a separate marker.

Output: FIG/S4_fem_limits.{pdf,png,json}.   Usage: python fig_S4_fem_limits.py
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

MEAS = os.path.join(style.FIG, 'S4_fem_limits_measurement.jsonl')
G1 = os.path.join(style.INPUTS, 'g1_reference.json')
PML_OLD = os.path.join(style.INPUTS, 'pml_scan.json')

PSI = {'square': 270.0, 'triangle_60': 300.0, 'rhombus_30': 330.0, 'triangle_20': 340.0, 'L': 270.0}      # exterior angle of the sharpest corner (degrees)


def read():
    R = {}
    for s in open(MEAS):
        if s.strip():
            r = json.loads(s)
            R[r['key']] = r
    return [r for r in R.values() if 'skipped' not in r and 'error' not in r], [r for r in R.values() if 'skipped' in r]


def select(R, **kw):
    out = []
    for r in R:
        ok = True
        for k, v in kw.items():
            if k in ('hp_sev', 'p', 'd_pml', 'alpha0'):
                ok &= (r['extra'].get(k) == v) if v is not None else (k not in r['extra'])
            else:
                ok &= r.get(k) == v
        if ok:
            out.append(r)
    return out


def largest(r):
    e = r['eps_far']
    return float(max(e)) if isinstance(e, list) else float(e)


if __name__ == '__main__':
    R, skipped = read()
    count = dict(description='S4: limits of the FEM reference. Error: far field, relative L2 (1440 angles), worst of the incidence angles (polygons: 8, circle: 4).',
                 source='FIG/S4_fem_limits_measurement.jsonl', n_runs=len(R), skipped=[dict(key=json.loads(a['key']), reason=a['skipped']) for a in skipped])

    # ------------------------------------------------------------------ (a) corner refinement
    A = {}
    for shp in ('square', 'triangle_60', 'rhombus_30', 'triangle_20', 'L'):
        for ka in (10, 30, 100):
            for pol in ('TM', 'TE'):
                rr = [r for r in select(R, group='vertices', shape=shp, ka=ka, pol=pol) if set(r['extra']) == {'hp_sev'}]
                if not rr:
                    continue
                rr.sort(key=lambda r: r['extra']['hp_sev'])
                Lv = [r['extra']['hp_sev'] for r in rr]
                e = [largest(r) for r in rr]
                n = PSI[shp] / 180.0
                pred = 8.0 ** (2.0 / n)
                d = dict(L=Lv, eps=e, eps_phi0_03=[float(r['eps_far'][0]) for r in rr], ndof=[r['ndof'] for r in rr], peak_GB=[r['peak_GB'] for r in rr],
                         psi=PSI[shp], n=n, ratio_predicted=pred)
                # decrease per level: the levels before the floor is reached (error >= 30 x last level)
                used = [i for i in range(len(Lv)) if e[i] >= 30 * e[-1]]
                if len(used) >= 2:
                    i0, i1 = used[0], used[-1]
                    d['ratio_measured'] = float((e[i0] / e[i1]) ** (1.0 / (Lv[i1] - Lv[i0])))
                    d['ratio_range'] = [Lv[i0], Lv[i1]]
                    d['ratio_step'] = [float((e[i] / e[i + 1]) ** (1.0 / (Lv[i + 1] - Lv[i]))) for i in used[:-1]]
                d['base'] = e[-1]
                A[f'{shp}_ka{ka}_{pol}'] = d
    count['a_corner_refinement'] = A
    count['a_unrefined'] = {k: v['eps'][0] for k, v in A.items()}
    count['a_unrefined_range'] = [min(v['eps'][0] for v in A.values()), max(v['eps'][0] for v in A.values())]
    count['a_ratio'] = {k: dict(measured=v.get('ratio_measured'), predicted=v['ratio_predicted'], psi=v['psi']) for k, v in A.items()}
    count['a_ratio_deviation_max'] = float(max(abs(v['ratio_measured'] / v['ratio_predicted'] - 1) for v in A.values() if 'ratio_measured' in v))

    # G1 setting (PML 1 lambda, ka = 100): the refined error sits on the PML floor
    Gs = {}
    for pol in ('TM', 'TE'):
        rr = sorted(select(R, group='g1', shape='square', ka=100, pol=pol), key=lambda r: r['extra']['hp_sev'])
        Gs[pol] = dict(L=[r['extra']['hp_sev'] for r in rr], eps=[largest(r) for r in rr], eps_phi0_03=[float(r['eps_far'][0]) for r in rr])
    count['g1_setting_square_ka100'] = Gs

    # comparison with the earlier G1 numbers (single incidence angle phi0 = 0.3 rad = column 0)
    g1 = json.load(open(G1))
    comp = []
    for ka in (10, 30, 100):
        for pol in ('TM', 'TE'):
            old = g1['hp'].get(f'square_ka{ka}_{pol}')
            if not old:
                continue
            new = Gs[pol] if ka == 100 else A[f'square_ka{ka}_{pol}']          # at ka = 100 the G1 setting (PML 1 lambda) was rerun
            for lab, val in zip(old['label'], old['far']):
                Lq = int(lab[2:])
                if Lq in new['L']:
                    nv = new['eps_phi0_03'][new['L'].index(Lq)]
                    comp.append(dict(ka=ka, pol=pol, L=Lq, old=val, new=nv, relative_diff=abs(nv / val - 1)))
    count['old_g1_comparison'] = dict(definition='square; single incidence phi0 = 0.3 rad; rows at ka = 100 with the G1 setting (PML 1 lambda)', lines=comp,
                                      relative_diff_max=max(k['relative_diff'] for k in comp),
                                      relative_diff_max_L0=max(k['relative_diff'] for k in comp if k['L'] == 0))

    # ------------------------------------------------------------------ (b) p sweep
    B = {}
    for name, shp, L in (('square_L0', 'square', 0), ('square_L8', 'square', 8), ('circle', 'circle', None)):
        for pol in ('TM', 'TE'):
            rr = [r for r in select(R, group='p', shape=shp, pol=pol) if (L is None or r['extra'].get('hp_sev') == L)]
            rr.sort(key=lambda r: r['extra']['p'])
            pv = [r['extra']['p'] for r in rr]
            e = [largest(r) for r in rr]
            d = dict(p=pv, eps=e, ndof=[r['ndof'] for r in rr])
            if name == 'square_L0':
                d['algebraic_exponent'] = float(-np.polyfit(np.log(pv), np.log(e), 1)[0])
                d['algebraic_exponent_last_two'] = float(np.log(e[-2] / e[-1]) / np.log(pv[-1] / pv[-2]))
            B[f'{name}_{pol}'] = d
    count['b_p_sweep'] = B
    U = {}
    for r in select(R, group='generate'):
        U[f"L{r['extra']['hp_sev']}_{r['pol']}"] = dict(eps_far=float(r['eps_far']), eps_near=float(r['eps_near']), p=r['setting']['p'])
    count['b_manufactured_solution'] = U

    # ------------------------------------------------------------------ (c) PML
    C = {}
    for d_pml in (0.5, 1.0, 1.5, 2.0):
        for pol in ('TM', 'TE'):
            rr = [r for r in select(R, group='pml', shape='circle', pol=pol) if r['extra'].get('d_pml') == d_pml and 'alpha0' not in r['extra']]
            rr.sort(key=lambda r: r['ka'])
            C[f'd{d_pml:g}_{pol}'] = dict(ka=[r['ka'] for r in rr], eps=[largest(r) for r in rr], peak_GB=[r['peak_GB'] for r in rr], p=[r['setting']['p'] for r in rr])
    for pol in ('TM', 'TE'):
        rr = sorted([r for r in select(R, group='pml', shape='circle', pol=pol) if r['extra'].get('alpha0') == 4.0], key=lambda r: r['ka'])
        C[f'd1_alpha4_{pol}'] = dict(ka=[r['ka'] for r in rr], eps=[largest(r) for r in rr])
    count['c_pml'] = C
    pe = json.load(open(PML_OLD))
    count['c_pml_read'] = {pol: dict(ka=200, d_pml=2.0, eps=pe[f'circle_ka200_{pol}_PML 2λ']['eps_far'], peak_GB=pe[f'circle_ka200_{pol}_PML 2λ']['peak_GB'],
                                     source='INPUTS/pml_scan.json (not rerun in this work: peak memory close to the limit)') for pol in ('TM', 'TE')}
    count['c_pml_peak_GB_max'] = max(max(v['peak_GB']) for k, v in C.items() if 'peak_GB' in v)
    # production setting: ka < 100 -> 1 lambda, ka >= 100 -> 1.5 lambda
    count['c_production_setting'] = {pol: dict(ka=C[f'd1_{pol}']['ka'], eps=[(C[f'd1_{pol}']['eps'][i] if ka < 100 else C[f'd1.5_{pol}']['eps'][C[f'd1.5_{pol}']['ka'].index(ka)])
                                                                         for i, ka in enumerate(C[f'd1_{pol}']['ka'])]) for pol in ('TM', 'TE')}
    eg = g1['cases']
    count['c_old_g1'] = dict(circle_ka100_TM=dict(old=eg['circle_ka100_TM']['fem_far'], new=C['d1_TM']['eps'][C['d1_TM']['ka'].index(100)]),
                             circle_ka100_TE=dict(old=eg['circle_ka100_TE']['fem_far'], new=C['d1_TE']['eps'][C['d1_TE']['ka'].index(100)]),
                             note='old: single incidence angle; new: worst of 4 incidences (circle: independent of the angle)')

    # ================================================================== drawing
    fig = style.figure('full', 0.98)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], sharey=a)
    c = fig.add_subplot(gs[1, :])

    # ---- (a)
    series_a = [('square', 10, style.BLUE, 'o', r'$270^\circ$'), ('triangle_60', 10, style.GREEN, 's', r'$300^\circ$'),
                ('rhombus_30', 10, style.VERMILION, '^', r'$330^\circ$'), ('triangle_20', 10, style.PURPLE, 'D', r'$340^\circ$'),
                ('square', 100, style.DARK_GREY, 'v', r'$270^\circ$, $ka=100$')]
    handles = []
    for shp, ka, color, mk, lab in series_a:
        d = A[f'{shp}_ka{ka}_TM']
        Lc = np.linspace(0, 8, 50)
        a.plot(Lc, d['eps'][0] * d['ratio_predicted'] ** (-Lc), color=color, lw=style.STRIP, ls='-', zorder=2)
        a.plot(d['L'], d['eps'], ls='none', marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, mew=0.8, zorder=4)
        dt = A[f'{shp}_ka{ka}_TE']
        a.plot(dt['L'], dt['eps'], ls='none', marker=mk, ms=style.MARKER + 2.4, mfc='none', mec=color, mew=0.7, zorder=3)
        handles.append(Line2D([], [], color=color, lw=style.STRIP, marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, label=lab))
    a.set_yscale('log')
    a.set_ylim(1e-13, 1e1)
    a.set_xlim(-0.4, 8.4)
    a.set_xticks(range(0, 9, 2))
    a.xaxis.set_minor_locator(FixedLocator(range(0, 9)))
    style.log_ticks(a, 'y', step=2)
    a.set_xlabel('corner refinement level $L$')
    a.set_ylabel('relative $L_2$ error of the far field')
    a.legend(handles=handles, loc='upper right', fontsize=style.FS_STRIP, handlelength=1.8, labelspacing=0.25, borderaxespad=0.3,
             title=r'exterior angle $\psi$', title_fontsize=style.FS_STRIP)

    # ---- (b)
    series_b = [('square_L0', style.VERMILION, 'o', r'square, $L=0$'), ('square_L8', style.BLUE, 's', r'square, $L=8$'), ('circle', style.GREEN, '^', 'circle')]
    handles_b = []
    for name, color, mk, lab in series_b:
        d = B[f'{name}_TM']
        b.plot(d['p'], d['eps'], color=color, lw=style.THICK, ls='-', marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, mew=0.8, zorder=4)
        dt = B[f'{name}_TE']
        b.plot(dt['p'], dt['eps'], color=color, lw=style.THICK, ls=style.DASHED, marker=mk, ms=style.MARKER + 0.6, mfc='white', mec=color, mew=0.8, zorder=3)
        handles_b.append(Line2D([], [], color=color, lw=style.THICK, marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, label=lab))
    b.plot([10], [U['L0_TE']['eps_far']], ls='none', marker='*', ms=style.MARKER + 5.5, mfc='white', mec=style.DARK_GREY, mew=0.7, zorder=5)
    b.plot([10], [U['L0_TM']['eps_far']], ls='none', marker='*', ms=style.MARKER + 1.6, mfc=style.DARK_GREY, mec=style.DARK_GREY, mew=0.5, zorder=6)
    handles_b.append(Line2D([], [], color=style.DARK_GREY, ls='none', marker='*', ms=style.MARKER + 3.0, mfc=style.DARK_GREY, mec=style.DARK_GREY, label=r'smooth field, $L=0$'))
    b.set_xlim(3.4, 14.6)
    b.set_xticks(range(4, 15, 2))
    b.xaxis.set_minor_locator(NullLocator())
    b.tick_params(labelleft=False)
    b.set_xlabel('polynomial order $p$')
    b.legend(handles=handles_b, loc='upper center', ncol=2, fontsize=style.FS_STRIP, handlelength=1.6, labelspacing=0.25, columnspacing=0.8, handletextpad=0.5, borderaxespad=0.3)

    # ---- (c)
    series_c = [(0.5, style.VERMILION, 'v', r'$0.5\lambda$'), (1.0, style.BLUE, 'o', r'$\lambda$'), (1.5, style.GREEN, 's', r'$1.5\lambda$'), (2.0, style.PURPLE, 'D', r'$2\lambda$')]
    handles_c = []
    for dp, color, mk, lab in series_c:
        d = C[f'd{dp:g}_TM']
        c.plot(d['ka'], d['eps'], color=color, lw=style.THICK, ls='-', marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, mew=0.8, zorder=4)
        dt = C[f'd{dp:g}_TE']
        c.plot(dt['ka'], dt['eps'], color=color, lw=style.THICK, ls=style.DASHED, marker=mk, ms=style.MARKER + 0.6, mfc='white', mec=color, mew=0.8, zorder=3)
        handles_c.append(Line2D([], [], color=color, lw=style.THICK, marker=mk, ms=style.MARKER + 0.6, mfc=color, mec=color, label=lab))
    ok = count['c_pml_read']
    c.plot([200], [ok['TM']['eps']], ls='none', marker='D', ms=style.MARKER + 0.6, mfc=style.PURPLE, mec=style.DARK_GREY, mew=0.9, zorder=5)
    c.plot([200], [ok['TE']['eps']], ls='none', marker='D', ms=style.MARKER + 0.6, mfc='white', mec=style.DARK_GREY, mew=0.9, zorder=5)
    c.set_xscale('log')
    c.set_yscale('log')
    c.set_ylim(1e-14, 3e-2)
    c.set_xlim(8.5, 235)
    kas = C['d1_TM']['ka']
    c.xaxis.set_major_locator(FixedLocator(kas))
    c.xaxis.set_major_formatter(FixedFormatter([f'{k:g}' for k in kas]))
    c.xaxis.set_minor_locator(NullLocator())
    style.log_ticks(c, 'y', step=2)
    c.set_xlabel('$ka$')
    c.set_ylabel('relative $L_2$ error of the far field')
    c.legend(handles=handles_c, loc='upper left', ncol=4, fontsize=style.FS_STRIP, handlelength=1.8, columnspacing=1.0, borderaxespad=0.3,
             title='PML thickness', title_fontsize=style.FS_STRIP)
    style.panel_label(a, 'a')
    style.panel_label(b, 'b')
    style.panel_label(c, 'c')
    o = style.save(fig, 'S4_fem_limits', count)

    # ---- summary
    print('unrefined range', count['a_unrefined_range'])
    for k, v in count['a_ratio'].items():
        if v['measured']:
            print(f"  {k:22s} psi = {v['psi']:.0f} deg  measured {v['measured']:.3f}  predicted {v['predicted']:.3f}")
    print('largest ratio deviation', count['a_ratio_deviation_max'])
    print('largest difference to old G1', count['old_g1_comparison']['relative_diff_max'], 'L = 0:', count['old_g1_comparison']['relative_diff_max_L0'])
    print('algebraic exponent', B['square_L0_TM'].get('algebraic_exponent'), B['square_L0_TE'].get('algebraic_exponent'), 'last two', B['square_L0_TM']['algebraic_exponent_last_two'])
    print('manufactured', U)
    print('color', o['color'] if not isinstance(o['color'], dict) else {k: o['color'][k] for k in list(o['color'])[:6]})
