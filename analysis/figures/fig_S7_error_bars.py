"""S7 - distribution of the error bars over the set (ka x family, coloured by tier); share of the cases in Tier 1; core set (v1.0) and
ML set (ml_v1.0) in separate rows; tier shares per field (far, near, masked current, whole boundary current). Table of the 10 worst cases
in the json.

Data (read only): DATA/v1.0/cases.jsonl (2 268), DATA/ml_v1.0/cases.jsonl (8 024).
Plotted: case bar `error_bar` (= the larger of the far- and near-field bars; checked by the script) vs ka; tier `tier`.
A small seeded shift on the x axis separates overlapping points (in log ka +-0.035 core, +-0.06 ML); the values do not change.
Not covered: the Tier 2 bar is a convergence estimate, the Tier 1 bar an estimated upper bound (same axis, different meaning; see caption).

Usage: python fig_S7_error_bars.py
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

V10 = os.path.join(style.DATA, 'v1.0', 'cases.jsonl')
ML = os.path.join(style.DATA, 'ml_v1.0', 'cases.jsonl')
TIERS = ('tier0', 'tier1', 'tier2')

CORE_FAMILIES = [('A', 'A circle'), ('B', 'B smooth'), ('C', 'C convex'), ('D', 'D re-entrant'), ('E', 'E cavity')]
ML_FAMILIES = [('smooth', 'M smooth'), ('polygon', 'M polygon'), ('sharp', 'M sharp'), ('cavity', 'M cavity'),
               ('core', r'Y-$\phi_0$ shapes')]


def read(path_):
    with open(path_) as f:
        return [json.loads(s) for s in f]


def dc_dF(d, field):
    D = d['delta']
    dc = D.get('cross_detail', {}).get(field) if D.get('cross_detail') else None
    if isinstance(dc, dict):
        dc = max(dc.values())
    dF = (D.get('F') or {}).get(field)
    return dc, dF


def short_row(d):
    """Table row."""
    field = 'far' if (d['error_bar_far'] or 0) >= (d['error_bar_near'] or 0) else 'near'
    dc, dF = dc_dF(d, field)
    return dict(case_id=d['case_id'], family=d['family'], subfamily=d.get('subfamily'), shape=d['shape'], ka=d['ka'], pol=d['polarization'],
                tier=d['tier'], bar=d['error_bar'], bar_far=d['error_bar_far'], bar_near=d['error_bar_near'],
                governing_field=field, delta_c=dc, delta_F=dF, slice=d['slice'], fem_ran=d['fem_ran'], flags=d['flags'])


def shares(L, key):
    c = collections.Counter(d[key] for d in L)
    n = sum(c.values())
    return dict(n=n, number={k: c.get(k, 0) for k in TIERS}, percent={k: 100.0 * c.get(k, 0) / n for k in TIERS})


def distribution(x):
    x = np.asarray(x, float)
    if not x.size:
        return None
    return dict(n=int(x.size), smallest=float(x.min()), median=float(np.median(x)), max=float(x.max()),
                p90=float(np.percentile(x, 90)), above_1e6=int(np.sum(x > 1e-6)))


def main():
    C = read(V10)
    M = read(ML)
    assert len(C) == 2268 and len(M) == 8024, (len(C), len(M))
    for L in (C, M):
        for d in L:
            assert np.isclose(d['error_bar'], max(d['error_bar_far'], d['error_bar_near']), rtol=1e-12)

    count = dict(definition=dict(bar='error_bar = max(error_bar_far, error_bar_near)', tier='tier (case); field tiers separate',
                                 threshold_tier1=1e-5, jitter='log10 ka ± 0.035 (core), ± 0.06 (ML), seed 7'))
    for name, L in (('core', C), ('ml', M)):
        s = dict(case=len(L))
        for key in ('tier', 'tier_far', 'tier_near', 'tier_current', 'tier_current_full'):
            s[key] = shares(L, key)
        s['bar_tier'] = {k: distribution([d['error_bar'] for d in L if d['tier'] == k]) for k in TIERS}
        s['current_bar_tier'] = {k: distribution([d['error_bar_current'] for d in L if d['tier_current'] == k and d['error_bar_current'] is not None])
                                 for k in TIERS}
        group = 'family' if name == 'core' else 'subfamily'
        s['family'] = {}
        for g in sorted({d.get(group) for d in L}, key=str):
            G = [d for d in L if d.get(group) == g]
            s['family'][str(g)] = dict(case=len(G), tier=shares(G, 'tier')['number'],
                                       tier1_bar=distribution([d['error_bar'] for d in G if d['tier'] == 'tier1']))
        s['ka'] = {}
        for ka in sorted({d['ka'] for d in L}):
            G = [d for d in L if d['ka'] == ka]
            s['ka'][str(ka)] = dict(case=len(G), tier=shares(G, 'tier')['number'],
                                    tier1_bar_median=(float(np.median([d['error_bar'] for d in G if d['tier'] == 'tier1']))
                                                      if any(d['tier'] == 'tier1' for d in G) else None))
        s['worst_10'] = [short_row(d) for d in sorted(L, key=lambda d: -d['error_bar'])[:10]]
        s['worst_10_tier2'] = [short_row(d) for d in sorted([d for d in L if d['tier'] == 'tier2'], key=lambda d: -d['error_bar'])[:10]]
        # FEM disagreed: Tier 2 cases where FEM ran; delta_c + delta_F (larger of the fields) from the record
        fd = []
        for d in L:
            if d['tier'] == 'tier2' and d['fem_ran']:
                v = [sum(x) for x in (dc_dF(d, a) for a in ('far', 'near')) if None not in x]
                fd.append(dict(short_row(d), dc_plus_dF=max(v) if v else None))
        s['tier2_fem_none'] = sum(1 for d in L if d['tier'] == 'tier2' and not d['fem_ran'])
        s['tier2_fem_disagree'] = sum(1 for d in L if d['tier'] == 'tier2' and d['fem_ran'])
        s['fem_disagree'] = dict(n=len(fd), dc_plus_dF=distribution([x['dc_plus_dF'] for x in fd if x['dc_plus_dF'] is not None]),
                                 slice=dict(collections.Counter(x['slice'] for x in fd)),
                                 cases=sorted(fd, key=lambda x: -(x['dc_plus_dF'] or 0)) if name == 'core' else
                                 sorted(fd, key=lambda x: -(x['dc_plus_dF'] or 0))[:10])
        count[name] = s

    # ---------------------------------------------------------------------------------------------- drawing
    rng = np.random.default_rng(7)
    fig = style.figure('full', 1.05)
    sf_top, sf_bottom = fig.subfigures(2, 1, height_ratios=[2.0, 1.05])   # the long y labels of (c) must not squeeze the columns of (a)-(b)
    sf_a, sf_b = sf_top.subfigures(2, 1)
    upper = [sf_a.add_subplot(1, 5, j + 1) for j in range(5)]
    middle = [sf_b.add_subplot(1, 5, j + 1, sharey=upper[0]) for j in range(5)]
    sf_a.suptitle('(a) core set', x=0.0, ha='left', fontsize=style.FS_AXIS)            # row name: suptitle (reserves its place in the layout)
    sf_b.suptitle('(b) machine-learning set', x=0.0, ha='left', fontsize=style.FS_AXIS)
    for ax in upper[1:]:
        ax.sharey(upper[0])
    upper[0].set_ylim(1e-16, 1e-3)
    upper[0].set_yscale('log')

    def panel(ax, G, title, xlim, xt, jit, ms):
        # Tier 2 is split in two kinds: no finite element solution (ka = 400, filled triangle) and FEM ran but disagreed (open triangle).
        for k in ('tier1', 'tier0', 'tier2', 'tier2u'):                         # Tier 1 first, Tier 0 and Tier 2 on top
            if k == 'tier2':
                H = [d for d in G if d['tier'] == 'tier2' and not d['fem_ran']]
            elif k == 'tier2u':
                H = [d for d in G if d['tier'] == 'tier2' and d['fem_ran']]
            else:
                H = [d for d in G if d['tier'] == k]
            if not H:
                continue
            x = np.array([d['ka'] for d in H]) * 10 ** rng.uniform(-jit, jit, len(H))
            y = np.array([d['error_bar'] for d in H])
            st = style.TIER['tier2' if k == 'tier2u' else k]
            if k == 'tier2u':
                ax.plot(x, y, ls='none', marker=st['mark'], ms=ms * 1.15, mew=0.6, mfc='none', mec=st['color'], zorder=4, rasterized=False)
            else:
                ax.plot(x, y, ls='none', marker=st['mark'], ms=ms, mew=0, color=st['color'], label=st['name'],
                        zorder=3 if k != 'tier1' else 2, rasterized=False)
        h = ax.axhline(1e-5, color=style.GUIDE, lw=style.THIN, ls=style.DASHED, zorder=1)
        h.set_gid('guide')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(*xlim)
        ax.set_xticks(xt)
        ax.set_xticklabels([f'{v:g}' for v in xt])
        ax.xaxis.set_minor_locator(style.matplotlib.ticker.NullLocator())
        ax.set_title(title, fontsize=style.FS_STRIP + 0.5, pad=2)
        ax.tick_params(axis='both', labelsize=style.FS_STRIP)

    for ax, (a, name) in zip(upper, CORE_FAMILIES):
        panel(ax, [d for d in C if d['family'] == a], name, (0.35, 700), [1, 10, 100], 0.035, 2.2)
    for ax, (a, name) in zip(middle, ML_FAMILIES):
        panel(ax, [d for d in M if d.get('subfamily') == a], name, (3.4, 60), [5, 10, 20, 40], 0.06, 1.5)
    upper[0].set_ylim(1e-16, 1e-3)
    style.log_ticks(upper[0], 'y', step=3)
    for row in (upper, middle):
        row[0].set_ylabel(r'error bar $\varepsilon$', fontsize=style.FS_AXIS)
        for ax in row[1:]:
            ax.tick_params(labelleft=False)
        for ax in row:
            ax.set_xlabel('$ka$', fontsize=style.FS_STRIP + 0.5, labelpad=2.5)

    # (c) tier shares per field
    lower = sf_bottom.add_subplot()
    tier_fields = [('tier_far', 'far field'), ('tier_near', 'near field'), ('tier_current', 'current, masked'),
                   ('tier_current_full', 'current, whole boundary')]
    label, rows = [], []
    for name, lab in (('core', 'core'), ('ml', 'ML')):
        for key, alab in tier_fields:
            label.append(f'{lab}, {alab}')
            rows.append(count[name][key])
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for k in TIERS:
        w = np.array([s['percent'][k] for s in rows])
        st = style.TIER[k]
        lower.barh(y, w, left=left, height=0.68, color=st['color'], edgecolor='white', linewidth=0.3, label=st['name'])
        left += w
    for yi, s in zip(y, rows):
        lower.text(101.5, yi, f"Tier 1: {s['percent']['tier1']:.1f}%", va='center', ha='left', fontsize=style.FS_STRIP)
    lower.set_yticks(y)
    lower.set_yticklabels(label, fontsize=style.FS_STRIP)
    lower.set_xlim(0, 125)
    lower.set_xticks([0, 25, 50, 75, 100])
    lower.set_xlabel('share of cases (%)', fontsize=style.FS_AXIS)
    lower.tick_params(axis='y', length=0)
    lower.tick_params(axis='x', labelsize=style.FS_STRIP, top=False)
    lower.tick_params(axis='y', right=False)
    for sp in ('top', 'right'):
        lower.spines[sp].set_visible(False)
    sf_bottom.suptitle('(c) evidence tier by field', x=0.0, ha='left', fontsize=style.FS_AXIS)
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], ls='none', marker=style.TIER[k]['mark'], ms=4.5, mew=0, color=style.TIER[k]['color']) for k in TIERS]
    hh.append(Line2D([], [], ls='none', marker=style.TIER['tier2']['mark'], ms=5.0, mew=0.6, mfc='none', mec=style.TIER['tier2']['color']))
    names = ['Tier 0', 'Tier 1', 'Tier 2, no finite element solution', 'Tier 2, solvers disagree']
    sf_top.legend(hh, names, loc='outside upper center', ncol=4, fontsize=style.FS_LEGEND,
                  handletextpad=0.3, columnspacing=1.2)
    o = style.save(fig, 'S7_error_bars', count)
    for name in ('core', 'ml'):
        s = count[name]
        print(name, 'tier', s['tier']['number'], {k: round(v, 2) for k, v in s['tier']['percent'].items()})
        print('  current masked', s['tier_current']['number'], 'full', s['tier_current_full']['number'])
        print('  Tier 1 bar', s['bar_tier']['tier1'])
        print('  Tier 2 no FEM', s['tier2_fem_none'], 'Tier 2 FEM disagreed', s['tier2_fem_disagree'])
        print('  FEM disagreed', s['fem_disagree']['n'], s['fem_disagree']['slice'], s['fem_disagree']['dc_plus_dF'])
    return o


if __name__ == '__main__':
    main()
