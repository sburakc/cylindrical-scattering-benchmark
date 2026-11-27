"""S10 - sampling: the far field is band-limited in phi0; at a fixed sample count the picture "the error grows with ka" is produced by the
sparseness of the phi0 sampling.

(a) Spectrum: the square of v1.0 (family C), TM, ka = 10, 30, 100, 200, 400. The far-field matrix F(phi_i; phi0_j) (M0 x M0, equally spaced)
    is transformed along phi0 by the discrete Fourier transform c_n(phi_i) = (1/M0) sum_j F e^{-j n phi0_j}; plotted S(|n|) = max_i |c_{+-n}(phi_i)| / max |c|.
    Band edge n_eps: the smallest |n| with S < eps (eps = 1e-10). Not covered: TE and the other shapes only in the json (TE square); sampling
    rule M0 = 2 ceil(ka + 12 ka^{1/3} + 25) + 2.
(b), (c) PRELIMINARY: the trained FNOs of the preliminary test G1b (NO new training; inference in INPUTS/g1b_sample_error.json): relative L2 error
    per test sample vs distance Delta phi0 to the nearest training phi0 (b) and ka*Delta phi0 (c). Circle and square, ka = 10 and 40, TM, two seeds.
    Dashed horizontal lines: median training error. In (c) the design values of Y-phi0: scaled sampling n = 16 ka -> ka*Delta phi0 = pi/8;
    fixed n = 160 -> ka*Delta phi0 = 2 pi ka / 160 (ka = 10, 20, 40).

Usage: python fig_S10_sampling.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

style.subscript_ratio(0.8)                     # subscripts of the axis labels at 8.0 pt (default 0.7 -> 7.0 pt, lower limit 7.9)

sys.path.insert(0, style.SRC)
from cylscat.benchmark import h5io  # noqa: E402

V10 = os.path.join(style.DATA, 'v1.0')
G1B_JSON = os.path.join(style.INPUTS, 'g1b_sample_error.json')
SUP_JSON = {e: os.path.join(style.INPUTS, f'supervised_{e}.json') for e in ('extra4x', 'repeat4x')}
BINS = np.array([0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8])
KA_SPEC = (10.0, 30.0, 100.0, 200.0, 400.0)
EPS = 1e-10


def h5_file(d):
    return os.path.join(V10, 'E_resonance.h5' if d['slice'] == 'resonance' else f"{d['family']}_ka{d['ka']:g}.h5")


def square_cases():
    out = {}
    with open(os.path.join(V10, 'cases.jsonl')) as f:
        for s in f:
            if '"shape": "square"' not in s:
                continue
            d = json.loads(s)
            if d['shape'] == 'square' and d['ka'] in KA_SPEC:
                out[(d['ka'], d['polarization'])] = d
    return out


def spectrum(F, phi0):
    M0 = F.shape[1]
    assert np.allclose(np.diff(phi0), 2 * np.pi / M0, atol=1e-12), 'phi0 grid is not equally spaced'
    c = np.fft.fft(F, axis=1) / M0
    c = c * np.exp(-1j * np.fft.fftfreq(M0, 1 / M0) * phi0[0])[None, :]          # phase correction if the grid starts at phi0_0
    n = np.fft.fftfreq(M0, 1 / M0).astype(int)
    S = np.abs(c).max(axis=0)
    S = S / S.max()
    nn = np.arange(0, n.max() + 1)
    Sf = np.array([max(S[n == m].max(), S[n == -m].max() if np.any(n == -m) else 0) for m in nn])
    upper = np.where(Sf >= EPS)[0]
    n_eps = int(upper.max()) + 1 if upper.size else 0
    return nn, Sf, n_eps


def same_bin(a, b, ka_a, ka_b):
    """Ratio b / a of the test medians in the same ka*Delta phi0 interval (>= 3 samples in each interval)."""
    kda, ea = ka_a * np.array(a['dphi']), np.array(a['test'])
    kdb, eb = ka_b * np.array(b['dphi']), np.array(b['test'])
    line = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        ma, mb = (kda >= lo) & (kda < hi), (kdb >= lo) & (kdb < hi)
        if ma.sum() >= 3 and mb.sum() >= 3:
            line.append(dict(interval=[float(lo), float(hi)], n10=int(ma.sum()), n40=int(mb.sum()), median10=float(np.median(ea[ma])),
                             median40=float(np.median(eb[mb])), ratio=float(np.median(eb[mb]) / np.median(ea[ma]))))
    return line


def category_summary(v):
    e, tr = np.array(v['test']), np.array(v['training'])
    return dict(n_train=int(tr.size), n_test=int(e.size), test_median=float(np.median(e)), training_median=float(np.median(tr)),
                gap=float(np.median(e) / np.median(tr)), test_mean=float(e.mean()), ka_dphi_median=float(v['ka'] * np.median(v['dphi'])))


def main():
    V = square_cases()
    count = dict(definition=dict(S='max_i |c_{±n}(phi_i)| / max|c|, c_n = (1/M0) sum_j F(phi_i; phi0_j) exp(-j n phi0_j)',
                                 n_eps=f'smallest |n| with S < {EPS:g} for all larger |n|', M0='2 ceil(ka + 12 ka^(1/3) + 25) + 2'),
                 spectrum={})
    curves = {}
    for (ka, pol), d in sorted(V.items()):
        path_ = h5_file(d)
        r = h5io.read(path_, d['case_id'])
        F, phi, phi0 = r['far']['F'], r['far']['phi'], r['far']['phi0']
        nn, Sf, n_eps = spectrum(F, phi0)
        M0 = F.shape[1]
        count['spectrum'][f'{pol}_ka{ka:g}'] = dict(case_id=d['case_id'], ka=ka, pol=pol, M0=M0, M0_formula=2 * int(np.ceil(ka + 12 * ka ** (1 / 3) + 25)) + 2,
                                                     n_eps=n_eps, n_eps_minus_ka=n_eps - ka, scaled=(n_eps - ka) / ka ** (1 / 3),
                                                     nyquist=M0 // 2, tail_nyquist=float(Sf[-1]), band_tail_record=r['far'].get('band_tail'),
                                                     S_ka=float(Sf[int(round(ka))]))
        if pol == 'TM':
            curves[ka] = (nn, Sf, n_eps, M0)
    # G1b
    G = json.load(open(G1B_JSON)) if os.path.exists(G1B_JSON) else None
    if G:
        count['g1b'] = {}
        for t, R in G['seed'].items():
            for name, v in R.items():
                e, dphi, ka = np.array(v['test']), np.array(v['dphi']), v['ka']
                kd = ka * dphi
                r_log = float(np.corrcoef(np.log(dphi + 1e-6), np.log(e))[0, 1])
                count['g1b'][f'{name}_t{t}'] = dict(ka=ka, n_test=int(e.size), test_median=float(np.median(e)), training_median=float(np.median(v['training'])),
                                                    ka_dphi_median=float(np.median(kd)), correlation_log=r_log, diag_diff=v['diag_diff'])
        # on the ka*Delta phi0 axis: ratio of the ka = 40 and ka = 10 errors in the same ka*Delta phi0 bin (measure of the overlap)
        bins = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
        overlap = {}
        for geo in ('circle', 'square'):
            for t in G['seed']:
                a = G['seed'][t][f'{geo}_ka10']
                b = G['seed'][t][f'{geo}_ka40']
                kda, ea = 10 * np.array(a['dphi']), np.array(a['test'])
                kdb, eb = 40 * np.array(b['dphi']), np.array(b['test'])
                line = []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    ma, mb = (kda >= lo) & (kda < hi), (kdb >= lo) & (kdb < hi)
                    if ma.sum() >= 3 and mb.sum() >= 3:
                        line.append(dict(interval=[float(lo), float(hi)], n10=int(ma.sum()), n40=int(mb.sum()),
                                         median10=float(np.median(ea[ma])), median40=float(np.median(eb[mb])),
                                         ratio=float(np.median(eb[mb]) / np.median(ea[ma]))))
                overlap[f'{geo}_t{t}'] = line
        count['g1b_same_ka_dphi'] = overlap
        count['design'] = dict(Yphi0_scaled_ka_dphi=float(np.pi / 8), Yphi0_fixed160={f'{k:g}': float(2 * np.pi * k / 160) for k in (10, 20, 40)})
        # Supervised test: at ka = 40 four times the training samples; the test set is the same as in G1b. Median summaries and ratios in the same
        # ka*Delta phi0 bin (with the fine BINS intervals; for comparison G1b again with the same intervals).
        count['g1b_summary'] = {f'{name}_t{t}': category_summary(v) for t, R in G['seed'].items() for name, v in R.items()}
        count['g1b_same_ka_dphi_fine'] = {f'{g}_t{t}': same_bin(G['seed'][t][f'{g}_ka10'], G['seed'][t][f'{g}_ka40'], 10, 40)
                                          for g in ('circle', 'square') for t in G['seed']}
        SUP = {}
        for e, path_ in SUP_JSON.items():
            if os.path.exists(path_):
                d = json.load(open(path_))
                if d.get('status') == 'done':
                    SUP[e] = d
        count['supervised'] = {}
        for e, d in SUP.items():
            R = d['category']
            summ = {name: category_summary(v) for name, v in R.items()}
            ratio = {g: dict(test_40_10=summ[f'{g}_ka40']['test_median'] / summ[f'{g}_ka10']['test_median'],
                             training_40_10=summ[f'{g}_ka40']['training_median'] / summ[f'{g}_ka10']['training_median']) for g in ('circle', 'square')}
            ratio_g1b = {f'{g}_t{t}': dict(test_40_10=count['g1b_summary'][f'{g}_ka40_t{t}']['test_median'] / count['g1b_summary'][f'{g}_ka10_t{t}']['test_median'],
                                           training_40_10=count['g1b_summary'][f'{g}_ka40_t{t}']['training_median'] / count['g1b_summary'][f'{g}_ka10_t{t}']['training_median'])
                         for g in ('circle', 'square') for t in G['seed']}
            # match the ka = 40 test samples with G1b sample by sample (same set? same phi0 -> same sample)
            match = {}
            for g in ('circle', 'square'):
                f_sup = np.array(R[f'{g}_ka40']['dphi'])
                match[g] = dict(n=int(f_sup.size), dphi_median_g1b=float(np.median(G['seed']['0'][f'{g}_ka40']['dphi'])), dphi_median_sup=float(np.median(f_sup)))
            count['supervised'][e] = dict(epoch=d['epoch'], total_step=d['total_step'], steps_per_epoch=d['steps_per_epoch'], time_s=d['time_s'], n_train=d['n_train'],
                                          n_test=d['n_test'], memory=d['memory'], category=summ, ratio=ratio, ratio_g1b=ratio_g1b, dphi=match,
                                          same_ka_dphi={g: same_bin(R[f'{g}_ka10'], R[f'{g}_ka40'], 10, 40) for g in ('circle', 'square')},
                                          ka40_sup_vs_g1b_ka10={f'{g}_t{t}': same_bin(G['seed'][t][f'{g}_ka10'], R[f'{g}_ka40'], 10, 40)
                                                                for g in ('circle', 'square') for t in G['seed']})

        def bin_summary(lines):
            o_ = [r_['ratio'] for L_ in lines for r_ in L_]
            return dict(n_interval=len(o_), least=float(min(o_)), largest=float(max(o_)), median=float(np.median(o_))) if o_ else None
        count['g1b_same_ka_dphi_summary'] = bin_summary(count['g1b_same_ka_dphi'].values())
        count['g1b_same_ka_dphi_fine_summary'] = bin_summary(count['g1b_same_ka_dphi_fine'].values())
        for e_, s_ in count['supervised'].items():
            s_['same_ka_dphi_summary'] = bin_summary(s_['same_ka_dphi'].values())
            s_['ka40_sup_vs_g1b_ka10_summary'] = bin_summary(s_['ka40_sup_vs_g1b_ka10'].values())
            # sample by sample: ratio of the G1b (two seeds) error to the error of this run on the same test sample (ka = 40 and ka = 10)
            s_['sample_ratio'] = {}
            for g in ('circle', 'square'):
                for ka_ in (10, 40):
                    e_d = np.array(SUP[e_]['category'][f'{g}_ka{ka_}']['test'])
                    o_ = np.concatenate([np.array(G['seed'][t][f'{g}_ka{ka_}']['test']) / e_d for t in G['seed']])
                    s_['sample_ratio'][f'{g}_ka{ka_}'] = dict(median=float(np.median(o_)), least=float(o_.min()), largest=float(o_.max()),
                                                              improved_share=float(np.mean(o_ > 1)))

    # ---------------------------------------------------------------------------------------------- drawing
    fig = style.figure('full', 0.95 if G else 0.5)
    if G:
        has_sup = bool(SUP)
        gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.0])
        a = fig.add_subplot(gs[0, :4] if has_sup else gs[0, :])
        d4 = fig.add_subplot(gs[0, 4:]) if has_sup else None
        b = fig.add_subplot(gs[1, :3])
        c = fig.add_subplot(gs[1, 3:], sharey=b)
    else:
        a = fig.add_subplot()
    color = {10.0: style.BLUE, 30.0: style.VERMILION, 100.0: style.GREEN, 200.0: style.DARK_GREY, 400.0: style.ORANGE}
    ls_map = {10.0: '-', 30.0: style.DASHED, 100.0: style.DASH_DOT, 200.0: (0, (1, 1.2)), 400.0: '-'}
    for ka, (nn, Sf, n_eps, M0) in sorted(curves.items()):
        a.semilogy(nn / ka, np.maximum(Sf, 1e-17), color=color[ka], ls=ls_map[ka], lw=style.THICK, label=f'$ka={ka:g}$')
    v = a.axvline(1.0, color=style.GUIDE, lw=style.THIN, zorder=1)
    v.set_gid('guide')
    a.set_xlim(0, 2.6)
    a.set_ylim(1e-17, 1e2)
    style.log_ticks(a, 'y', step=3)
    a.set_xlabel(r'$|n|/ka$')
    a.set_ylabel(r'$\max_\phi |c_n(\phi)|$ / max')
    a.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=5 if not (G and SUP) else 3, fontsize=style.FS_STRIP, handlelength=2.4,
             columnspacing=1.0, borderaxespad=0.1)
    style.panel_label(a, 'a')
    if G:
        # shape by marker (circle o, square s), ka by fill + colour (ka = 10 open blue, ka = 40 filled vermilion): in grey print ka is read from the fill
        mark = {('circle', 10.0): ('o', style.BLUE, False), ('circle', 40.0): ('o', style.VERMILION, True),
                ('square', 10.0): ('s', style.BLUE, False), ('square', 40.0): ('s', style.VERMILION, True)}
        for t, R in G['seed'].items():
            for name, v_ in R.items():
                mk, clr, filled = mark[(v_['geo'], v_['ka'])]
                e, dphi = np.array(v_['test']), np.array(v_['dphi'])
                lab = f"{'circle' if v_['geo'] == 'circle' else 'square'}, $ka={v_['ka']:g}$" if t == '0' else None
                for ax, x in ((b, dphi), (c, v_['ka'] * dphi)):
                    ax.plot(x, e, ls='none', marker=mk, ms=2.6, mew=0.6, mec=clr, mfc=clr if filled else 'white', label=lab)
        xmin_b = 2e-5
        if 'extra4x' in SUP:                                    # supervised test: ka = 40, four times the training samples (green filled diamond)
            for g in ('circle', 'square'):
                v_ = SUP['extra4x']['category'][f'{g}_ka40']
                e, dphi = np.array(v_['test']), np.array(v_['dphi'])
                xmin_b = min(xmin_b, 0.5 * dphi.min())
                for ax, x in ((b, dphi), (c, 40 * dphi)):
                    ax.plot(x, e, ls='none', marker='D', ms=2.4, mew=0.6, mec=style.GREEN, mfc=style.GREEN,
                            label=r'$ka=40$, $4\times$ training angles' if g == 'circle' else None)
        for ax in (b, c):
            for ka, clr, ls in ((10.0, style.BLUE, style.DASHED), (40.0, style.VERMILION, style.DASH_DOT)):
                med = np.median([np.median(R[f'{g}_ka{ka:g}']['training']) for R in G['seed'].values() for g in ('circle', 'square')])
                h = ax.axhline(med, color=clr, lw=style.THIN, ls=ls, zorder=1)
                h.set_gid('guide')
            ax.set_xscale('log')
            ax.set_yscale('log')
        b.set_xlim(xmin_b, 0.3)
        c.set_xlim(min(2e-4, 40 * xmin_b), 3.0)
        b.set_ylim(1e-3, 3.0)
        style.log_ticks(b, 'y', step=1)
        style.log_ticks(b, 'x', step=1)
        style.log_ticks(c, 'x', step=1)
        for xx in [np.pi / 8] + [2 * np.pi * k / 160 for k in (10, 20, 40)]:
            vv = c.axvline(xx, color=style.GUIDE, lw=style.THIN, ls=(0, (1, 1.5)), zorder=1)
            vv.set_gid('guide')
        b.set_xlabel(r'$\Delta\phi_0$ (rad)')
        c.set_xlabel(r'$ka\,\Delta\phi_0$')
        b.set_ylabel(r'test error (relative $L_2$)')
        c.tick_params(labelleft=False)
        hb, lb = b.get_legend_handles_labels()
        g1b_h = [(h_, l_) for h_, l_ in zip(hb, lb) if 'angles' not in l_]
        has_extra = any('angles' in l_ for l_ in lb)
        b.legend([h_ for h_, _ in g1b_h], [l_ for _, l_ in g1b_h], loc='upper left', ncol=1 if has_extra else 2, fontsize=style.FS_STRIP,
                 handletextpad=0.2, columnspacing=0.8, markerscale=1.4, labelspacing=0.25)
        extra_h = [(h_, l_) for h_, l_ in zip(hb, lb) if 'angles' in l_]
        if extra_h:                                             # marker of the supervised test: separate legend in (c)
            c.legend([h_ for h_, _ in extra_h], [l_ for _, l_ in extra_h], loc='upper left', fontsize=style.FS_STRIP, handletextpad=0.2, markerscale=1.4)
        style.panel_label(b, 'b')
        style.panel_label(c, 'c')
        if d4 is not None:
            # (d) summary of the supervised test: median test error (marker) and median training error (horizontal line) by the number of
            # training angles at ka = 40; G1b (200 angles, two seeds), repeat (200 angles x 4, same steps), 4x angles (800 angles). The ka = 10
            # categories have 200 angles in every run.
            run = [('G1b', None)] + [(e_, SUP[e_]) for e_ in ('repeat4x', 'extra4x') if e_ in SUP]
            xt = {'G1b': '200', 'repeat4x': r'200$\times$4', 'extra4x': '800'}
            for ix, (e_, d_) in enumerate(run):
                Rs = [G['seed'][t] for t in G['seed']] if d_ is None else [d_['category']]
                for g, dx in (('circle', -0.12), ('square', 0.12)):
                    for ka_ in (10.0, 40.0):
                        mk, clr, filled = mark[(g, ka_)]
                        for R_ in Rs:
                            v_ = R_[f'{g}_ka{ka_:g}']
                            d4.plot(ix + dx, np.median(v_['test']), ls='none', marker=mk, ms=3.4, mew=0.7, mec=clr, mfc=clr if filled else 'white')
                            d4.plot([ix + dx - 0.09, ix + dx + 0.09], [np.median(v_['training'])] * 2, color=clr, lw=style.THICK,
                                    ls='-' if ka_ == 40.0 else style.DASHED)
            d4.set_yscale('log')
            d4.set_xlim(-0.5, len(run) - 0.5)
            d4.set_ylim(1e-3, 1e-1)
            d4.set_xticks(range(len(run)))
            d4.set_xticklabels([xt[e_] for e_, _ in run])
            d4.set_xlabel(r'angles at $ka=40$')
            d4.set_ylabel('median error')
            style.log_ticks(d4, 'y', step=1)
            style.panel_label(d4, 'd')
    o = style.save(fig, 'S10_sampling', count)
    for k, s in count['spectrum'].items():
        print(k, 'M0', s['M0'], s['M0_formula'], 'n_eps', s['n_eps'], 'n_eps-ka', s['n_eps_minus_ka'], 'scaled %.2f' % s['scaled'], 'tail %.1e' % s['tail_nyquist'],
              'record', s['band_tail_record'])
    if G:
        for k, s in count['g1b'].items():
            print(k, {a_: (round(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in s.items()})
        print(json.dumps(count['g1b_same_ka_dphi'], indent=None)[:1500])
        for e_, s_ in count['supervised'].items():
            print('SUPERVISED', e_, 'epoch', s_['epoch'], 'steps', s_['total_step'], 'time %.0f s' % s_['time_s'])
            for name, z in s_['category'].items():
                print('  ', name, {a_: (round(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in z.items()})
            print('   ratio', json.dumps(s_['ratio']), '\n   G1b ratio', json.dumps(s_['ratio_g1b']))
            print('   same ka·Δφ0 (same model):', json.dumps(s_['same_bin'] if 'same_bin' in s_ else s_['same_ka_dphi']))
            print('   ka40 supervised / G1b ka10:', json.dumps(s_['ka40_sup_vs_g1b_ka10']))
    return o


if __name__ == '__main__':
    main()
