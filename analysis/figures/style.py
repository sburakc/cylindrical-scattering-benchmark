"""Common style, saving and layout check for the figures of the article.

Usage (at the top of every figure script):
    import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import style                         # rcParams are set here
    fig = style.figure('full', 0.62)     # width: 'full' (preprint text), 'single' (90 mm), 'double' (190 mm) or a number in mm
    ...
    style.save(fig, 'S3_calibration', counts)   # FIG/S3_calibration.pdf + .png (300 dpi) + .json (numbers + layout + colour L*)

Conventions:
  - English labels, LaTeX font, axis labels 10 pt / legend 9 pt, true print size, vector PDF (fonts embedded).
    Line rule: all data curves 1.1 pt; reference in modern blue [0 .447 .698] SOLID, main method vermilion
    [.835 .369 0] DASHED (3,2); difference strip 0.8 pt, solid, in the colour of the method; in scan figures every case has its
    own marker (about 3.6 pt). A thin light-grey reference band is kept as `band_ref` (not the default).
  - Difference strip: REQUIRED for every comparison that quotes a percentage; directly below the main panel, attached, shared
    x axis; percent of the reference peak (|Delta|/max|ref|), log axis 0.001 % . 0.1 % . 10 %; the strip carries its own legend.
  - Greyscale print: the CIE L* values of the colours are checked by script; two colours with Delta L* < 10 are told apart only by
    line pattern or marker.
  - Text width 13.7 cm = 390 pt (elsarticle preprint 12pt, a4). CPC journal layout: single column about 90 mm,
    double column about 190 mm.
  - Tier colours tier0/tier1/tier2: from the Okabe-Ito set (colour-blind safe), with L* differences >= 20; each tier also has its
    own marker (tier0 square, tier1 circle, tier2 triangle). The L* values are computed in this file (`lstar`), not typed in.
  - Layout check: text vs text, text vs line (texts inside axes and legends vs data lines/markers), overflow outside the figure;
    legends above the axes and panel titles included. The printed font size is measured from the PDF (pymupdf); the FontSize
    setting is not taken as evidence.
"""
import json
import os
import itertools

import logging
import numpy as np
import matplotlib

matplotlib.use('Agg')
logging.getLogger('fontTools').setLevel(logging.ERROR)     # time-stamp warnings when fonts are embedded
import matplotlib.pyplot as plt                 # noqa: E402
import matplotlib.axes                          # noqa: E402
import matplotlib.gridspec                      # noqa: E402
import matplotlib.ticker                        # noqa: E402
from matplotlib.collections import PathCollection, LineCollection   # noqa: E402
from matplotlib.text import Text                # noqa: E402

# ------------------------------------------------------------------------------------------------ paths
HERE = os.path.dirname(os.path.abspath(__file__))                   # analysis/figures
ANALYSIS = os.path.normpath(os.path.join(HERE, '..'))               # analysis/
ROOT: str = os.path.normpath(os.path.join(ANALYSIS, '..'))          # package root
SRC: str = os.path.join(ROOT, 'src')                                # import path of cylscat
DATA, OUT, INPUTS = (os.environ.get('CYLSCAT_DATA', os.path.join(ROOT, 'DATA')),          # data record: v1.0/, ml_v1.0/
                     os.environ.get('CYLSCAT_ANALYSIS_OUT', os.path.join(ANALYSIS, 'output')),
                     os.environ.get('CYLSCAT_ANALYSIS_INPUTS', os.path.join(ANALYSIS, 'inputs')))
FIG: str = os.path.join(OUT, 'figures')                             # figures, their JSON and measurement files

# ------------------------------------------------------------------------------------------------ sizes
MM = 1 / 25.4                                   # inch
PT = 1 / 72                                     # inch
WIDTH_MM = {'full': 137.6,                      # preprint text width 390 pt (the submission PDF prints at this size)
            'single': 90.0, 'one_half': 140.0, 'double': 190.0}
FS_AXIS = 10.0                                  # pt: axis label
FS_TICK = 9.0                                   # pt: tick label
FS_LEGEND = 9.0                                 # pt
FS_STRIP = 8.0                                  # pt: difference-strip legend and small panel note (smallest allowed size)
FS_MIN = 7.9                                    # pt: ERROR if the printed size measured in the PDF is smaller

THICK = 1.1                                     # pt: all data curves
STRIP = 0.8                                     # pt: difference strip
THIN = 0.5                                      # pt: guide lines (threshold, y = 1 line ...)
BAND = 2.0                                      # pt: (older style) thin light-grey reference band
MARKER = 3.6                                    # pt: marker size (scan figures)

# ------------------------------------------------------------------------------------------------ colours
BLUE = (0.0, 0.447, 0.698)                      # reference (exact / second solver), solid
VERMILION = (0.835, 0.369, 0.0)                 # main method, dashed (3,2)
GREEN = (0.0, 0.62, 0.451)                      # extra curve, dash-dot
ORANGE = (0.902, 0.624, 0.0)
SKY = (0.337, 0.706, 0.914)                     # Okabe-Ito sky blue
PURPLE = (0.8, 0.475, 0.655)                    # Okabe-Ito reddish purple
DARK_GREY = (0.25, 0.25, 0.25)
GREY = (0.45, 0.45, 0.45)
BAND_GREY = (0.72, 0.72, 0.72)
INK = (0.12, 0.12, 0.12)
GUIDE = (0.55, 0.55, 0.55)

# cmr10 has no o-umlaut and no Greek letters (glyph missing -> falls back to DejaVu): o-umlaut via a mathtext accent, Greek in $...$.
NYS = r'Nystr$\ddot{\mathrm{o}}$m'

DASHED = (0, (3, 2))
DASH_DOT = (0, (4, 1.5, 1, 1.5))

# Tiers: colour + marker + name ("Tier 0/1/2" in the article)
TIER = {
    'tier0': dict(color=DARK_GREY, mark='s', name='Tier 0'),
    'tier1': dict(color=BLUE, mark='o', name='Tier 1'),
    'tier2': dict(color=ORANGE, mark='^', name='Tier 2'),
}


def lstar(rgb):
    """CIE L* (D65) of an sRGB colour in [0, 1]. Measure of the tone in greyscale print."""
    c = np.asarray(rgb[:3], float)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    f = Y ** (1 / 3) if Y > (6 / 29) ** 3 else Y / (3 * (6 / 29) ** 2) + 4 / 29
    return float(116 * f - 16)


def tier_lstar():
    """L* values of the tier colours and their smallest pairwise difference (greyscale check)."""
    L = {k: round(lstar(v['color']), 1) for k, v in TIER.items()}
    diff = min(abs(L[a] - L[b]) for a, b in itertools.combinations(L, 2))
    return dict(L=L, min_diff=round(diff, 1))


# ------------------------------------------------------------------------------------------------ rcParams
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True,
    'font.size': FS_AXIS, 'axes.labelsize': FS_AXIS, 'axes.titlesize': FS_AXIS,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_LEGEND,
    'axes.linewidth': 0.6, 'lines.linewidth': THICK, 'lines.markersize': MARKER,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'legend.frameon': False, 'legend.handlelength': 2.2, 'legend.borderaxespad': 0.4,
    'axes.grid': False, 'grid.color': '0.88', 'grid.linewidth': 0.4,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.constrained_layout.use': False,
})


def width(g):
    """'full' | 'single' | 'one_half' | 'double' or a number in mm -> inch."""
    return (WIDTH_MM[g] if isinstance(g, str) else float(g)) * MM


def figure(g='full', ratio=0.62, **kw):
    """Figure of fixed print size (constrained layout). ratio = height / width. No cropping on saving: the size is kept."""
    w = width(g)
    return plt.figure(figsize=(w, w * ratio), layout='constrained', **kw)


def panel_label(ax, letter, x=0.0, y=1.015):
    """(a), (b) ... above the axes, left aligned."""
    return ax.text(x, y, f'({letter})', transform=ax.transAxes, ha='left', va='bottom', fontsize=FS_AXIS)


def log_ticks(ax, axis='y', lower=None, upper=None, step=1):
    """On a log axis only the 10^n major ticks (no minor ticks)."""
    from matplotlib.ticker import LogLocator, NullLocator
    a = ax.yaxis if axis == 'y' else ax.xaxis
    a.set_major_locator(LogLocator(base=10.0 ** step, numticks=30))
    a.set_minor_locator(NullLocator())


# ------------------------------------------------------------------------------------------------ line styles
def line_ref(ax, x, y, **kw):
    """Reference: modern blue, solid, 1.1 pt."""
    kw.setdefault('lw', THICK)
    return ax.plot(x, y, color=BLUE, ls='-', **kw)[0]


def line_method(ax, x, y, **kw):
    """Main method: vermilion, dashed (3,2), 1.1 pt, on top."""
    kw.setdefault('lw', THICK)
    kw.setdefault('zorder', 3)
    return ax.plot(x, y, color=VERMILION, ls=DASHED, **kw)[0]


def band_ref(ax, x, y, **kw):
    """(Older style) thin light-grey reference band, at the bottom. Only on explicit request."""
    kw.setdefault('lw', BAND)
    kw.setdefault('zorder', 1)
    return ax.plot(x, y, color=BAND_GREY, ls='-', solid_capstyle='butt', **kw)[0]


def panel_and_strip(target, strip_ratio=0.25):
    """Main panel + difference strip ATTACHED directly below it (shared x). target: Figure, SubFigure or SubplotSpec.
    Both are built in a sub-grid (constrained layout reserves their places); on saving (save -> attach_strip) the strip is
    moved up and attached to the main panel with zero gap. Returns (ax_top, ax_strip).
    Rule: the strip is BELOW the main panel, with no gap; the x tick labels of the top panel are hidden."""
    if isinstance(target, matplotlib.gridspec.SubplotSpec):
        fig = target.get_gridspec().figure
        gs = target.subgridspec(2, 1, height_ratios=[1 - strip_ratio, strip_ratio], hspace=0)
    else:
        fig = target
        gs = target.add_gridspec(2, 1, height_ratios=[1 - strip_ratio, strip_ratio], hspace=0)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharex=a)
    a.tick_params(labelbottom=False)
    root = fig.get_figure(root=True) if hasattr(fig, 'get_figure') else fig
    if not hasattr(root, '_strip_pairs'):
        root._strip_pairs = []
    root._strip_pairs.append((a, b))
    return a, b


def attach_strip(fig):
    """The constrained-layout positions are frozen and every strip is moved below its main panel with zero gap (its height is
    kept). save() calls this itself; no need to call it by hand."""
    pairs = getattr(fig, '_strip_pairs', [])
    if not pairs:
        return 0
    fig.canvas.draw()
    fig.set_layout_engine('none')
    for a, b in pairs:
        pa, pb = a.get_position(), b.get_position()
        b.set_position([pb.x0, pa.y0 - pb.height, pb.width, pb.height])
    return len(pairs)


def difference_strip(ax, x, ref, curves, percent_axis=(3e-4, 1e3), legend='inner'):
    """Required difference strip: |y - ref| / max|ref| (%), log axis 0.001 % . 0.1 % . 10 %.
    curves: [(y, colour, ls, label), ...]. The legend is outside the axes, on top (does not hide the data of the strip).
    Axis 3e-4 ... 1e3 %: the lowest and highest ticks stay away from the corners (no clash with the x tick labels and with the
    lowest tick of the top panel).
    legend='inner': inside the strip, upper left (a free decade is left above the data); an overlap is caught by layout_check.
    legend='outer': outside the axes, on top (when the strip is not attached)."""
    r = np.asarray(ref)
    peak = np.max(np.abs(r))
    for y, clr, ls, label in curves:
        d = np.abs(np.asarray(y) - r) / peak * 100
        ax.semilogy(x, np.maximum(d, percent_axis[0] * 0.1), color=clr, ls=ls, lw=STRIP, label=label)
    ax.set_ylim(*percent_axis)
    ax.set_yticks([1e-3, 1e-1, 1e1])
    ax.set_yticklabels(['0.001%', '0.1%', '10%'])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if legend == 'outer':
        ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=len(curves), fontsize=FS_STRIP,
                  handlelength=1.6, borderaxespad=0.1)
    else:
        ax.legend(loc='upper left', ncol=len(curves), fontsize=FS_STRIP, handlelength=1.6, borderaxespad=0.2,
                  borderpad=0.1)
    return ax


# ------------------------------------------------------------------------------------------------ layout check
def _all_axes(fig):
    """fig.axes + all child axes (inset strips included), subfigures included."""
    out = []

    def walk(ax):
        out.append(ax)
        for c in getattr(ax, 'child_axes', []):
            walk(c)
    for ax in fig.get_axes():
        walk(ax)
    return out


def _texts(fig, r):
    """All visible, non-empty texts of the figure: (name, Text, bbox, kind, ax). kind: 'tick' | 'axis' | 'inner' | 'legend' | 'figure'."""
    out = []

    def add(t, kind, ax=None):
        if isinstance(t, Text) and t.get_visible() and t.get_text().strip():
            b = t.get_window_extent(r)
            if b.width > 0 and b.height > 0:
                out.append((t.get_text().strip()[:30], t, b, kind, ax))

    for ax in _all_axes(fig):
        if not ax.get_visible():
            continue
        for axis_obj in (ax.xaxis, ax.yaxis):
            for tk in axis_obj._update_ticks():           # only the drawn ticks (those in the visible range)
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible():
                        add(lab, 'tick', ax)
            add(axis_obj.label, 'axis', ax)
            ot = axis_obj.get_offset_text()
            add(ot, 'axis', ax)
        for t in (ax.title, ax._left_title, ax._right_title):
            add(t, 'axis', ax)
        for t in ax.texts:
            add(t, 'inner', ax)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                add(t, 'legend', ax)
            add(leg.get_title(), 'legend', ax)
    for t in fig.texts:
        add(t, 'figure')
    for leg in fig.legends:
        for t in leg.get_texts():
            add(t, 'legend')
    return out


def _line_points(ln):
    """Points of a Line2D inside its axes (display coordinates); long segments are refined at 2 px spacing."""
    xy = np.asarray(ln.get_xydata(), float)
    if xy.size == 0:
        return np.zeros((0, 2)), False
    xy = ln.get_transform().transform(xy)
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    drawn = ln.get_linestyle() not in ('None', 'none', '', ' ')
    if drawn and len(xy) >= 2:
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        n = np.clip(np.ceil(d / 2).astype(int), 1, 5000)
        xy = np.concatenate([np.linspace(xy[i], xy[i + 1], n[i], endpoint=False) for i in range(len(n))] + [xy[-1:]])
    B = ln.axes.bbox
    m = (xy[:, 0] >= B.x0) & (xy[:, 0] <= B.x1) & (xy[:, 1] >= B.y0) & (xy[:, 1] <= B.y1)
    return xy[m], drawn


def _marker_radius_px(ms_pt, dpi):
    return 0.5 * ms_pt * dpi / 72.0


def layout_check(fig, margin_pt=1.0, name=None, write=None):
    """Layout check by script (no image reading). Returns (and writes to json if write is given):
      text_text  : two overlapping texts (tick labels of the same axis included), with a margin of margin_pt;
      text_line  : a data line / marker / scatter point inside the box of a text inside the axes or of a legend text;
      overflow   : a text or axes running outside the figure box;
      nan        : a line containing NaN (warning).
    Guide lines (those with gid='guide') are exempt from the text-line check, but the text-text check applies to every text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    margin = margin_pt * dpi / 72.0
    W = fig.bbox
    Y = _texts(fig, r)
    result = dict(n_texts=len(Y), text_text=[], text_line=[], overflow=[], nan=[])

    # text <-> text
    for (n1, t1, b1, k1, a1), (n2, t2, b2, k2, a2) in itertools.combinations(Y, 2):
        if t1 is t2:
            continue
        e1 = b1.expanded(1, 1).padded(margin / 2)
        e2 = b2.expanded(1, 1).padded(margin / 2)
        if e1.overlaps(e2):
            result['text_text'].append([n1, k1, n2, k2])

    # overflow
    for n, t, b, k, a in Y:
        if b.x0 < W.x0 - 0.5 or b.x1 > W.x1 + 0.5 or b.y0 < W.y0 - 0.5 or b.y1 > W.y1 + 0.5:
            result['overflow'].append([n, k])
    for i, ax in enumerate(_all_axes(fig)):
        b = ax.get_tightbbox(r)
        if b is not None and (b.x0 < W.x0 - 0.5 or b.x1 > W.x1 + 0.5 or b.y0 < W.y0 - 0.5 or b.y1 > W.y1 + 0.5):
            result['overflow'].append([f'axes {i}', 'axes_box'])

    # text <-> line / marker (texts inside axes and legend texts; against the data of all axes)
    target = [(n, b.padded(margin), k) for n, t, b, k, a in Y if k in ('inner', 'legend', 'figure')]
    for ax in _all_axes(fig):
        for ln in ax.lines:
            if ln.get_gid() == 'guide' or not ln.get_visible():
                continue
            y = np.asarray(ln.get_ydata(), float) if np.size(ln.get_ydata()) else np.zeros(0)
            if y.size and np.any(~np.isfinite(y)):
                result['nan'].append(str(ln.get_label())[:30])
            P, drawn = _line_points(ln)
            if not P.size:
                continue
            rr = 0.0 if ln.get_marker() in (None, 'None', '', ' ') else _marker_radius_px(ln.get_markersize(), dpi)
            for n, b, k in target:
                if np.any((P[:, 0] >= b.x0 - rr) & (P[:, 0] <= b.x1 + rr) & (P[:, 1] >= b.y0 - rr) & (P[:, 1] <= b.y1 + rr)):
                    result['text_line'].append([n, k, str(ln.get_label())[:30]])
        for col in ax.collections:
            if col.get_gid() == 'guide' or not col.get_visible() or not isinstance(col, PathCollection):
                continue
            off = col.get_offsets()
            if off is None or len(off) == 0:
                continue
            P = col.get_offset_transform().transform(np.asarray(off, float))
            P = P[np.all(np.isfinite(P), axis=1)]
            B = ax.bbox
            P = P[(P[:, 0] >= B.x0) & (P[:, 0] <= B.x1) & (P[:, 1] >= B.y0) & (P[:, 1] <= B.y1)]
            s = col.get_sizes()
            rr = 0.5 * np.sqrt(np.max(s) if len(s) else 9.0) * dpi / 72.0
            for n, b, k in target:
                if P.size and np.any((P[:, 0] >= b.x0 - rr) & (P[:, 0] <= b.x1 + rr) & (P[:, 1] >= b.y0 - rr) & (P[:, 1] <= b.y1 + rr)):
                    result['text_line'].append([n, k, str(col.get_label())[:30]])

    result['counts'] = dict(text_text=len(result['text_text']), text_line=len(result['text_line']),
                            overflow=len(result['overflow']), nan=len(result['nan']))
    result['clean'] = result['counts']['text_text'] == 0 and result['counts']['text_line'] == 0 and result['counts']['overflow'] == 0
    result['margin_pt'] = margin_pt
    result['size_mm'] = [round(float(fig.get_figwidth()) / MM, 1), round(float(fig.get_figheight()) / MM, 1)]
    if name:
        result['name'] = name
    if write:
        with open(write, 'w') as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
    return result


def used_colors(fig):
    """L* values of the data colours VISIBLE in the figure and the pairs with Delta L* < 10 (greyscale warning; no problem when
    markers or line patterns tell them apart). For a Line2D without a line the line colour is not counted, the marker edge/face
    colours are; white and transparent are skipped."""
    clr = set()

    def add(c):
        try:
            rgba = matplotlib.colors.to_rgba(c)
        except (ValueError, TypeError):
            return
        if rgba[3] == 0 or min(rgba[:3]) > 0.98:
            return
        clr.add(tuple(round(v, 3) for v in rgba[:3]))

    for ax in _all_axes(fig):
        for ln in ax.lines:
            if ln.get_gid() == 'guide' or not ln.get_visible():
                continue
            if ln.get_linestyle() not in ('None', 'none', '', ' '):
                add(ln.get_color())
            if ln.get_marker() not in (None, 'None', 'none', '', ' '):
                add(ln.get_markeredgecolor())
                add(ln.get_markerfacecolor())
        for col in ax.collections:
            if col.get_gid() == 'guide':
                continue
            for cc in list(col.get_facecolors()[:1]) + list(col.get_edgecolors()[:1]):
                add(cc)
        for p in ax.patches:
            add(p.get_facecolor())
    L = {str(k): round(lstar(k), 1) for k in sorted(clr)}
    near = [[a, b, round(abs(L[a] - L[b]), 1)] for a, b in itertools.combinations(L, 2) if abs(L[a] - L[b]) < 10]
    return dict(L=L, close_pairs=near)


def pdf_font_sizes(pdf_path):
    """Printed font sizes in the PDF (pymupdf). Returns: smallest, largest, number below FS_MIN."""
    try:
        import pymupdf
    except Exception:                                      # pragma: no cover
        return dict(not_measured='pymupdf not available')
    sizes = []
    with pymupdf.open(pdf_path) as d:
        for s in d:
            for blk in s.get_text('dict')['blocks']:
                for ln in blk.get('lines', []):
                    for sp in ln['spans']:
                        if sp['text'].strip():
                            sizes.append((round(sp['size'], 2), sp['text'].strip()[:20]))
    if not sizes:
        return dict(smallest=None, max=None, below_limit=0)
    body = [b for b in sizes if len(b[1].replace(' ', '')) >= 3]      # pieces of 1-2 characters count as sub/superscripts
    k = [b for b in body if b[0] < FS_MIN]
    return dict(smallest=min(b[0] for b in body) if body else None, max=max(b[0] for b in sizes),
                subscript_smallest=min(b[0] for b in sizes), lower_limit=FS_MIN, below_limit=len(k), samples=k[:5],
                below_limit_subscript={f'{z:g}': sum(1 for b in sizes if b[0] == z) for z in sorted({b[0] for b in sizes if b[0] < FS_MIN})},
                note='smallest: text pieces of 3+ characters; sub/superscripts (1-2 characters) in subscript_smallest')


def subscript_ratio(ratio=0.8):
    """Mathtext sub/superscript shrink factor (matplotlib default 0.7). A subscript in a 10 pt axis label prints at 7.0 pt with 0.7,
    below FS_MIN (7.9); with 0.8 it prints at 8.0 pt (9 pt tick exponent at 7.2 pt; tick exponents count as subscripts). Optional;
    call it at the TOP of the figure script (before the first drawing; mathtext parsing is cached). In matplotlib 3.11 this is the
    module constant `matplotlib._mathtext.SHRINK_FACTOR` (private API; check it when the version changes)."""
    import matplotlib._mathtext as _mt
    old = _mt.SHRINK_FACTOR
    _mt.SHRINK_FACTOR = float(ratio)
    return old


def grey_copy(png_path, output=None):
    """Greyscale copy of a PNG by L* (greyscale print check; looked at once, only for a doubtful figure)."""
    import matplotlib.image as mpimg
    im = mpimg.imread(png_path)[..., :3].astype(float)
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    Yv = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    output = output or png_path.replace('.png', '_grey.png')
    plt.imsave(output, Yv ** (1 / 2.2), cmap='gray', vmin=0, vmax=1)
    return output


def save(fig, name, counts=None, margin_pt=1.0, folder=None, pdf_dpi=600):
    """FIG/<name>.pdf (vector, fonts embedded; rasterized layers at pdf_dpi) + <name>.png (300 dpi) + <name>.json.
    json: counts (all numbers of the figure; caption and notes quote from here) + 'layout' (layout_check) +
    'color' (L* of the colours used) + 'pdf_font' (printed font sizes). No cropping: the print size is kept."""
    import warnings
    folder = folder or FIG
    os.makedirs(folder, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        attach_strip(fig)
        layout = layout_check(fig, margin_pt=margin_pt, name=name)
    layout['missing_glyph'] = sorted({str(w.message)[:80] for w in caught if 'missing from font' in str(w.message)})
    layout['counts']['missing_glyph'] = len(layout['missing_glyph'])
    layout['clean'] = layout['clean'] and not layout['missing_glyph']
    pdf = os.path.join(folder, name + '.pdf')
    png = os.path.join(folder, name + '.png')
    fig.savefig(pdf, dpi=pdf_dpi)
    fig.savefig(png, dpi=300)
    out = dict(counts or {})
    out['layout'] = layout
    out['color'] = used_colors(fig)
    out['tier_lstar'] = tier_lstar()
    out['pdf_font'] = pdf_font_sizes(pdf)
    with open(os.path.join(folder, name + '.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=_json_default)
    plt.close(fig)
    s = layout['counts']
    print(f'{name}: text-text {s["text_text"]}, text-line {s["text_line"]}, overflow {s["overflow"]}, NaN {s["nan"]}, missing glyph {s["missing_glyph"]}; '
          f'PDF text {out["pdf_font"].get("smallest")}-{out["pdf_font"].get("max")} pt; size {layout["size_mm"]} mm')
    if not layout['clean']:
        print('  PROBLEM:', {k: layout[k][:6] for k in ('text_text', 'text_line', 'overflow', 'missing_glyph') if layout[k]})
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))


# ------------------------------------------------------------------------------------------------ self-test
if __name__ == '__main__':
    import tempfile
    print('tier L*:', tier_lstar())
    tmp = tempfile.mkdtemp(prefix='style_check_')
    # 1) clean example: reference + method + required difference strip
    x = np.linspace(0, 360, 721)
    ref = np.abs(np.sin(np.radians(x)) + 0.3 * np.cos(np.radians(3 * x))) + 0.2
    method = ref * (1 + 2e-3 * np.cos(np.radians(7 * x)))
    fig = figure('full', 0.55)
    a, b = panel_and_strip(fig)          # strip: below the main panel, attached (on saving)
    line_ref(a, x, ref, label='reference')
    line_method(a, x, method, label='method')
    a.set_ylabel(r'$|f(\phi)|$')
    a.set_ylim(0, 1.9)
    a.legend(loc='upper right', ncol=2)
    difference_strip(b, x, ref, [(method, VERMILION, '-', 'method $-$ reference')])
    b.set_xlabel(r'$\phi$ (deg)')
    b.set_xlim(0, 360)
    o = save(fig, 'style_example_clean', {'samples': True}, folder=tmp)
    assert o['layout']['clean'], o['layout']
    assert abs(a.get_position().y0 - b.get_position().y1) < 1e-12, 'strip not attached'
    # 2) deliberately broken example: the check must catch it (text-text, text-line, overflow)
    fig = figure('single', 0.7)
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], color=BLUE, label='data')
    ax.text(0.5, 0.5, 'on the line', ha='center', va='center')
    ax.text(0.52, 0.52, 'overlapping text')
    fig.text(0.98, 0.5, 'this label runs off the figure edge')
    o2 = save(fig, 'style_example_broken', {}, folder=tmp)
    s = o2['layout']['counts']
    assert s['text_text'] >= 1 and s['text_line'] >= 1 and s['overflow'] >= 1, s
    print('self-test passed; outputs:', tmp)
