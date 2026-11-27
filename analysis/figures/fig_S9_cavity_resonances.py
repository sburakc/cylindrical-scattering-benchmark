"""S9 - quasi-resonance in a cavity: interior field indicator E, backscattering sigma/lambda and condition number kappa_1 vs ka; bar at resonance.

Data (read only):
  src/cylscat/benchmark/cavity_resonances.json   sweep (12 cavities; ka = 0.30 ... 12.00, step 0.02; E and kappa_1, TM and TE; 3 selected
                                                 peaks, ka_peak +- 1e-7); method: header of `cylscat.production.cavity_resonance`
  INPUTS/s9_backscatter_*.json   extra sweep for these shapes: same grid, same discretization, in addition sigma/lambda;
                                 E and kappa_1 bit for bit the same as the recorded sweep (checked by the script)
  DATA/v1.0/cases.jsonl          resonance slice: 72 cases (12 x 3 ka x 2 polarizations); bar, tier, delta_c, delta_F, kappa_1
  DATA/v1.0/E_resonance.h5       far_8 (production discretization): independent check of sigma/lambda at the peak ka values
Panels: (a)-(c) U cavity (U_1), (d)-(f) necked cavity (neck_1_25); (g) bar of the 72 resonance cases; for the Tier 2 cases also the FEM
difference delta_c + delta_F.

Usage: python fig_S9_cavity_resonances.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

sys.path.insert(0, style.SRC)
from cylscat.benchmark import h5io  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SWEEP = os.path.join(style.SRC, 'cylscat', 'benchmark', 'cavity_resonances.json')
V10 = os.path.join(style.DATA, 'v1.0')
SHAPES = [('U_1', r'U cavity, $d/w=1$'), ('neck_1_25', r'necked cavity, $d/w=1$, neck $w/4$')]
STEP = 0.02


def dc_dF(d):
    D = d['delta']
    out = {}
    for a in ('far', 'near'):
        dc = (D.get('cross_detail') or {}).get(a)
        dc = max(dc.values()) if isinstance(dc, dict) else dc
        dF = (D.get('F') or {}).get(a)
        out[a] = None if dc is None or dF is None else dict(dc=dc, dF=dF, total=dc + dF)
    return out


def main():
    J = json.load(open(SWEEP))
    count = dict(sweep=dict(method=J['method'], source='src/cylscat/benchmark/cavity_resonances.json; cylscat.production.cavity_resonance', step=STEP,
                            point=len(J['shapes']['U_1']['sweep']['ka'])))
    # --- selected peaks: half width vs step, visibility on the grid
    peaks = []
    for name, r in J['shapes'].items():
        T = r['sweep']
        ka = np.array(T['ka'])
        for s in r['selected']:
            E = np.array(T['E_' + s['target']])
            i = int(np.argmin(np.abs(ka - s['ka_peak'])))
            peaks.append(dict(shape=name, ka_peak=s['ka_peak'], target=s['target'], E_peak=s['E_peak'], half_width=s['half_width'],
                              half_width_upper_limit=s['half_width'] > 0.05, Q=s['Q_estimate'], kappa=s['kappa'],
                              E_grid_nearest=float(E[i]), visibility=float(E[i] / s['E_peak']), step_over_half_width=STEP / s['half_width']))
    count['peaks'] = peaks
    narrow = [t for t in peaks if t['half_width'] < STEP]
    count['peak_summary'] = dict(n=len(peaks), half_width_below_step=len(narrow),
                                 narrow_half_width_range=[min(t['half_width'] for t in narrow), max(t['half_width'] for t in narrow)] if narrow else None,
                                 visibility_min=min(t['visibility'] for t in peaks),
                                 visibility_below_01=[[t['shape'], t['ka_peak'], t['target'], round(t['visibility'], 4)] for t in peaks if t['visibility'] < 0.1],
                                 Q_range=[min(t['Q'] for t in peaks), max(t['Q'] for t in peaks)],
                                 note='half_width 0.0655 = ceiling of the search (broad peak; Q is a lower estimate)')
    # --- resonance cases
    pk = {(t['shape'], round(t['ka_peak'], 6)): t for t in peaks}
    R = []
    with open(os.path.join(V10, 'cases.jsonl')) as f:
        for s in f:
            if '"slice": "resonance"' in s:
                d = json.loads(s)
                t = pk[(d['shape'], round(d['ka'], 6))]
                R.append(dict(case_id=d['case_id'], shape=d['shape'], ka=d['ka'], pol=d['polarization'], target=t['target'], resonant=d['polarization'] == t['target'],
                              Q=t['Q'], tier=d['tier'], tier_far=d['tier_far'], tier_near=d['tier_near'],
                              bar=d['error_bar'], kappa=d['indicators']['kappa'], kappa_eps=d['indicators']['kappa_eps'],
                              fem=dc_dF(d), flags=d['flags']))
    assert len(R) == 72, len(R)
    tier1 = [r for r in R if r['tier'] == 'tier1']
    tier2 = [r for r in R if r['tier'] == 'tier2']
    fd = lambda r: max(v['total'] for v in r['fem'].values() if v)
    count['resonance'] = dict(
        case=len(R), tier={k: sum(r['tier'] == k for r in R) for k in ('tier0', 'tier1', 'tier2')},
        tier1_bar=dict(smallest=min(r['bar'] for r in tier1), median=float(np.median([r['bar'] for r in tier1])), max=max(r['bar'] for r in tier1),
                       above_1e6=sum(r['bar'] > 1e-6 for r in tier1)),
        tier1_bar_resonant_median=float(np.median([r['bar'] for r in tier1 if r['resonant']])),
        tier1_bar_control_median=float(np.median([r['bar'] for r in tier1 if not r['resonant']])),
        tier2=[dict(shape=r['shape'], ka=r['ka'], pol=r['pol'], resonant=r['resonant'], Q=r['Q'], bar=r['bar'],
                    fem_far=r['fem']['far']['total'] if r['fem']['far'] else None, fem_near=r['fem']['near']['total'] if r['fem']['near'] else None,
                    tier_far=r['tier_far'], tier_near=r['tier_near'], kappa=r['kappa']) for r in sorted(tier2, key=lambda r: -fd(r))],
        Q_threshold_tier2=dict(tier2_Q_min=min(r['Q'] for r in tier2), tier1_resonant_Q_max=max(r['Q'] for r in tier1 if r['resonant'])),
        kappa_range=[min(r['kappa'] for r in R), max(r['kappa'] for r in R)],
        kappa_eps_max=max(r['kappa_eps'] for r in R))
    count['resonance_cases'] = R
    count['external_source'] = dict(resonance_second_reference='"In the resonance cases a second independent reference (another grading exponent) gave the same result within 1.3e-13"',
                                    source='report of the quadruple precision reference study (not in this package)')

    # --- backscattering sweep + check with the production discretization
    GS = {}
    check_ = []
    Lh = {}
    with open(os.path.join(V10, 'cases.jsonl')) as f:
        for s in f:
            if '"slice": "resonance"' in s:
                d = json.loads(s)
                Lh[(d['shape'], round(d['ka'], 6), d['polarization'])] = d['case_id']
    for name, _ in SHAPES:
        G = json.load(open(os.path.join(style.INPUTS, f's9_backscatter_{name}.json')))
        T = J['shapes'][name]['sweep']
        rows = [x for x in G['lines'] if not x['peak']]
        rows.sort(key=lambda x: x['ka'])
        assert len(rows) == len(T['ka'])
        bitdiff = max(max(abs(x[k]['E'] - T['E_' + k][i]), abs(x[k]['kappa'] - T['kappa_' + k][i])) for i, x in enumerate(rows) for k in ('TM', 'TE'))
        GS[name] = dict(grid=rows, peak=[x for x in G['lines'] if x['peak']], bit_diff_E_kappa=bitdiff, time_s=G['time_s'])
        for x in GS[name]['peak']:
            for pol in ('TM', 'TE'):
                r = h5io.read(os.path.join(V10, 'E_resonance.h5'), Lh[(name, round(x['ka'], 6), pol)])
                u8 = r['far_8']
                j = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.asarray(u8['phi0_8']) - x['phi0']))))))
                i = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.asarray(u8['phi']) - x['phi0']))))))
                sig = float(2 / np.pi * abs(u8['F'][i, j]) ** 2)
                check_.append(dict(shape=name, ka=x['ka'], pol=pol, sigma_production=sig, sigma_sweep=x[pol]['sigma_lambda'],
                                   relative_diff=abs(sig - x[pol]['sigma_lambda']) / sig, N_sweep=x['N']))
    count['backscatter'] = dict(shapes=[a for a, _ in SHAPES], bit_diff_E_kappa={a: GS[a]['bit_diff_E_kappa'] for a in GS},
                                time_s={a: GS[a]['time_s'] for a in GS}, production_check=check_,
                                check_max=max(s['relative_diff'] for s in check_),
                                check_max_case=max(check_, key=lambda s: s['relative_diff']))
    assert all(v == 0.0 for v in count['backscatter']['bit_diff_E_kappa'].values()), count['backscatter']['bit_diff_E_kappa']

    # ---------------------------------------------------------------------------------------------- drawing
    fig = style.figure('full', 1.12)
    sf_top, sf_bottom = fig.subfigures(2, 1, height_ratios=[2.25, 1.0])
    gs = sf_top.add_gridspec(3, 2)
    P = {}
    for j, (name, title) in enumerate(SHAPES):
        T = J['shapes'][name]['sweep']
        ka = np.array(T['ka'])
        rows = GS[name]['grid']
        sig = {k: np.array([x[k]['sigma_lambda'] for x in rows]) for k in ('TM', 'TE')}
        tp = {round(x['ka'], 6): x for x in GS[name]['peak']}
        axes_col = []
        for i, (qty, label) in enumerate((('E', r'$E$'), ('sigma', r'$\sigma/\lambda$'), ('kappa', r'$\kappa_1$'))):
            ax = sf_top.add_subplot(gs[i, j], sharex=axes_col[0] if axes_col else None)
            for pol, clr, ls in (('TM', style.BLUE, '-'), ('TE', style.VERMILION, style.DASHED)):
                y = np.array(T['E_' + pol]) if qty == 'E' else sig[pol] if qty == 'sigma' else np.array(T['kappa_' + pol])
                ax.semilogy(ka, y, color=clr, ls=ls, lw=0.8, label=pol)
            for s in J['shapes'][name]['selected']:
                x = tp[round(s['ka_peak'], 6)]
                k = s['target']
                yv = s['E_peak'] if qty == 'E' else x[k]['sigma_lambda'] if qty == 'sigma' else x[k]['kappa']
                ax.plot([s['ka_peak']], [yv], ls='none', marker='v', ms=4.2, mew=0.7, mfc='white', mec=style.BLUE if k == 'TM' else style.VERMILION,
                        zorder=4, label='refined peak' if s is J['shapes'][name]['selected'][0] else None)
            ax.set_xlim(0, 12.3)
            ax.set_ylabel(label)
            ax.tick_params(labelsize=style.FS_STRIP)
            if i < 2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('$ka$', fontsize=style.FS_STRIP + 1)
            style.log_ticks(ax, 'y', step=1 if qty != 'kappa' else 2)
            axes_col.append(ax)
            P[(j, i)] = ax
        axes_col[0].set_title(title, fontsize=style.FS_STRIP + 0.5, loc='right', pad=3)
        for i, ax in enumerate(axes_col):
            style.panel_label(ax, 'abcdef'[3 * j + i], y=1.0)
    P[(0, 0)].set_ylim(1e-1, 3e1)
    P[(1, 0)].set_ylim(1e-2, 1e3)
    P[(0, 1)].set_ylim(1e-2, 1e3)
    P[(1, 1)].set_ylim(1e-2, 1e3)
    P[(0, 2)].set_ylim(1e1, 1e8)
    P[(1, 2)].set_ylim(1e1, 1e8)
    P[(0, 0)].legend(loc='upper left', ncol=3, fontsize=style.FS_STRIP, handlelength=1.8, columnspacing=0.8, borderaxespad=0.2)

    # (g) bar of the resonance cases
    g = sf_bottom.add_subplot()
    for r in R:
        st = style.TIER[r['tier']]
        g.plot([r['ka']], [r['bar']], ls='none', marker=st['mark'], ms=3.6, mew=0.7, mec=st['color'],
               mfc=st['color'] if r['resonant'] else 'white', zorder=3)
    for r in tier2:
        y2 = fd(r)
        ln = g.plot([r['ka'], r['ka']], [r['bar'], y2], color=style.GUIDE, lw=style.THIN, ls=(0, (1, 1.2)), zorder=1)[0]
        ln.set_gid('guide')
        g.plot([r['ka']], [y2], ls='none', marker='x', ms=4.0, mew=0.9, color=style.DARK_GREY, zorder=4)
    h = g.axhline(1e-5, color=style.GUIDE, lw=style.THIN, ls=style.DASHED, zorder=1)
    h.set_gid('guide')
    g.set_yscale('log')
    g.set_xlim(0, 12.3)
    g.set_ylim(1e-11, 1e-1)
    style.log_ticks(g, 'y', step=2)
    g.set_xlabel('$ka$')
    g.set_ylabel(r'error bar $\varepsilon$')
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], ls='none', marker='o', ms=3.6, mew=0.7, color=style.BLUE, mfc=style.BLUE),
          Line2D([], [], ls='none', marker='o', ms=3.6, mew=0.7, color=style.BLUE, mfc='white'),
          Line2D([], [], ls='none', marker='^', ms=3.6, mew=0.7, color=style.ORANGE, mfc=style.ORANGE),
          Line2D([], [], ls='none', marker='x', ms=4.0, mew=0.9, color=style.DARK_GREY)]
    g.legend(hh, ['Tier 1, resonant polarization', 'Tier 1, other polarization', 'Tier 2 bar', r'$\delta_c+\delta_F$ of the Tier 2 cases'],
             loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=style.FS_STRIP, handletextpad=0.3, columnspacing=1.0,
             borderaxespad=0.1)
    style.panel_label(g, 'g', y=1.0)
    o = style.save(fig, 'S9_cavity_resonances', count)
    z = count['resonance']
    print('tier', z['tier'], 'Tier 1 bar', z['tier1_bar'], 'resonant/control median %.1e / %.1e' % (z['tier1_bar_resonant_median'], z['tier1_bar_control_median']))
    for r in z['tier2']:
        print('  Tier 2', r)
    print('peak summary', count['peak_summary'])
    print('largest check difference', count['backscatter']['check_max'], count['backscatter']['check_max_case'])
    return o


if __name__ == '__main__':
    main()
