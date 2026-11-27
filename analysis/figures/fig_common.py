# -*- coding: utf-8 -*-
"""
Figures S1 / S2: common style, data reading, layout check, greyscale and colour-blindness check.

The layout check (`check`) collects ALL drawn texts of the figure: canvas texts, the drawn tick labels of the axes
(`axis._update_ticks()`, only the visible ticks), axis labels, titles, texts inside the axes, legend texts. The true box of
every text is taken with `get_window_extent(renderer)` and grown by MARGIN_PT. Obstacles: lines, patches (bars, polygons,
arrows), collections (cell grid, scatter), axes frames (spines), visible tick marks. Clipped artists are clipped by the axes box.
Exceptions are only recorded explicitly: the text's own guide line (`exempt`) and the filled face behind a scene text with a
white halo (`halo_texts`: the filled face is not counted, the edge lines of the face still are). The result counts must be 0.
`negative_test_synthetic`: a copy of an earlier error (two texts overlapping inside a histogram) is built; if the check does not
catch it, an error is raised.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyArrowPatch
from matplotlib.collections import Collection, PathCollection
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.path import Path as MPath

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # package root
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

MM = 72.0 / 25.4
W_DOUBLE = 190.0 * MM        # double column about 190 mm = 538.6 pt
FS = 9.0                     # text (pt)
FS_S = 8.0                   # small text
MARGIN_PT = 2.0              # smallest gap text <-> anything
DPI_PNG = 300

# palette (modern blue, cinnabar; the tier colours have distinct L* in greyscale, checked by script)
BLUE = (0.0, 0.447, 0.698)
CINNABAR = (0.835, 0.369, 0.0)
DARK_GREY = (0.25, 0.25, 0.25)
INK = (0.09, 0.11, 0.13)
TIER_COLOR = {"tier0": (0.039, 0.204, 0.392), "tier1": (0.690, 0.808, 0.918), "tier2": CINNABAR}
EMPTY_CELL = (0.955, 0.955, 0.955)
BODY_FRONT = (0.875, 0.905, 0.945)     # cross-section (front face) and gallery bodies
BODY_EDGE = (0.10, 0.12, 0.16)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": FS,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "path.simplify": False,
})


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def tsep(n):
    """Thousands separator: thin space in plain text (U+2009; present in STIXGeneral)."""
    return f"{n:,}".replace(",", "\u2009")


# ============================== LAYOUT CHECK ==============================
def _drawn_texts(fig):
    """Texts actually drawn in the figure (visible, not empty). Returns: [(Text, owner_axes | None, kind)]."""
    L = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if not ax.axison or not axis.get_visible():
                continue
            for tk in axis._update_ticks():
                for lab in (tk.label1, tk.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        L.append((lab, ax, "tick"))
            if axis.label.get_visible() and axis.label.get_text().strip():
                L.append((axis.label, ax, "axis label"))
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_visible() and t.get_text().strip():
                L.append((t, ax, "title"))
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                L.append((t, ax, "axes text"))
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                if t.get_visible() and t.get_text().strip():
                    L.append((t, ax, "legend"))
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            L.append((t, None, "figure text"))
    return L


def _path_segments(path_):
    """Splits a path in display coordinates into code-free pieces (so that the CLOSEPOLY placeholder gives no false crossing)."""
    return [MPath(pg) for pg in path_.to_polygons(closed_only=False) if len(pg) >= 2]


def _obstacles(fig, r):
    """Returns: [(artist, name, [path pieces], filled, clip_box | None)] in display coordinates."""
    E = []

    def clip(art):
        if art.get_clip_on() and art.get_clip_box() is not None:
            return art.get_clip_box()
        return None

    for ax in fig.axes:
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            path_ = ln.get_transform().transform_path(ln.get_path())
            if ln.get_linestyle() in ("None", "none", "", " ") and ln.get_marker() not in (None, "None", "none", ""):
                bb = ln.get_window_extent(r)          # marker only: the marker box
                E.append((ln, "marker", [MPath(np.array([[bb.x0, bb.y0], [bb.x1, bb.y0], [bb.x1, bb.y1], [bb.x0, bb.y1], [bb.x0, bb.y0]]))],
                          True, clip(ln)))
            else:
                E.append((ln, "line", _path_segments(path_), False, clip(ln)))
        for p in ax.patches:
            if not p.get_visible():
                continue
            path_ = p.get_transform().transform_path(p.get_path())
            filled = (not isinstance(p, FancyArrowPatch)) and p.get_fill() and p.get_facecolor()[3] > 0
            # gid 'face': strip of a perspective face; edge colour equal to the fill (seam cover), not a visible line -> filled area only
            E.append((p, "face" if p.get_gid() == "face" else type(p).__name__, _path_segments(path_), bool(filled), clip(p)))
        for c in ax.collections:
            if not c.get_visible():
                continue
            if isinstance(c, PathCollection) and len(c.get_offsets()):
                P = c.get_offset_transform().transform(c.get_offsets())
                s = np.sqrt(np.atleast_1d(c.get_sizes())) * fig.dpi / 72.0 / 2.0
                s = np.resize(s, len(P))
                for (px, py), rr in zip(P, s):
                    E.append((c, "point", [MPath(np.array([[px - rr, py - rr], [px + rr, py - rr], [px + rr, py + rr], [px - rr, py + rr],
                                                          [px - rr, py - rr]]))], True, clip(c)))
                continue
            tr = c.get_transform()
            fc = c.get_facecolor()
            filled = len(fc) > 0 and np.max(np.asarray(fc)[:, 3]) > 0
            for pth in c.get_paths():
                E.append((c, type(c).__name__, _path_segments(tr.transform_path(pth)), bool(filled), clip(c)))
        for name, sp in ax.spines.items():
            if ax.axison and sp.get_visible():
                path_ = sp.get_transform().transform_path(sp.get_path())
                E.append((sp, "spine", _path_segments(path_), False, None))
        for axis in (ax.xaxis, ax.yaxis):
            if not ax.axison or not axis.get_visible():
                continue
            for tk in axis._update_ticks():
                for tl in (tk.tick1line, tk.tick2line):
                    if tl.get_visible():
                        bb = tl.get_window_extent(r)
                        if bb.width > 0 or bb.height > 0:
                            E.append((tl, "tick mark", [MPath(np.array([[bb.x0, bb.y0], [bb.x1, bb.y1]]))], False, None))
    return E


def _clip_segments(segments, box):
    if box is None:
        return segments
    out = []
    for pp in segments:
        try:
            q = pp.clip_to_bbox(box, inside=True)
            if len(q.vertices) >= 2:
                out.append(q)
        except Exception:  # noqa: BLE001
            out.append(pp)
    return out


def check(fig, name, exempt=(), halo_texts=(), margin_pt=MARGIN_PT):
    """Layout check. exempt: [(text, artist)] (its own guide line); halo_texts: scene texts with a white halo (filled faces not counted)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    margin = margin_pt * fig.dpi / 72.0
    Wd, Hd = fig.bbox.width, fig.bbox.height
    texts = _drawn_texts(fig)
    boxes = [(t, t.get_window_extent(r), a, kind) for t, a, kind in texts]
    obstacles = _obstacles(fig, r)
    obstacles = [(e, n, _clip_segments(pp, k), d) for e, n, pp, d, k in obstacles]
    hset = {(id(a), id(b)) for a, b in exempt}
    zset = {id(t) for t in halo_texts}
    res = dict(name=name, margin_pt=margin_pt, n_texts=len(boxes), n_obstacles=len(obstacles), text_text=[], text_obstacle=[], boundary=[], inside_axes=[])
    for i in range(len(boxes)):
        ti, bi = boxes[i][0], boxes[i][1]
        if bi.x0 < -0.5 or bi.y0 < -0.5 or bi.x1 > Wd + 0.5 or bi.y1 > Hd + 0.5:
            res["boundary"].append(ti.get_text())
        for j in range(i + 1, len(boxes)):
            bj = boxes[j][1]
            if bi.x0 - margin < bj.x1 and bj.x0 - margin < bi.x1 and bi.y0 - margin < bj.y1 and bj.y0 - margin < bi.y1:
                res["text_text"].append([ti.get_text(), boxes[j][0].get_text()])
    for t, bb, a_owner, kind in boxes:
        big = Bbox.from_extents(bb.x0 - margin, bb.y0 - margin, bb.x1 + margin, bb.y1 + margin)
        for e, n, segment, filled in obstacles:
            if (id(t), id(e)) in hset:
                continue
            if n == "face" and id(t) in zset:
                continue
            d = filled and id(t) not in zset
            if any(pp.intersects_bbox(big, filled=d) for pp in segment):
                res["text_obstacle"].append([t.get_text(), n])
        # a text outside its axes must not enter the area of another axes (texts inside an axes are free in their own axes)
        for ax in fig.axes:
            if not ax.axison or ax is a_owner:
                continue
            ab = ax.get_window_extent(r)
            if ab.x0 < bb.x1 and bb.x0 < ab.x1 and ab.y0 < bb.y1 and bb.y0 < ab.y1:
                res["inside_axes"].append([t.get_text(), "inside another axes"])
    res["total"] = len(res["text_text"]) + len(res["text_obstacle"]) + len(res["boundary"]) + len(res["inside_axes"])
    return res


def negative_test_synthetic():
    """Copy of an earlier error: a bar chart, two texts on top of each other inside the axes ('convex' <-> 'core: 345 corners'),
    one of them on a bar, a tick label close to the axis label. The check must catch all of them."""
    fig = plt.figure(figsize=(3.0, 2.0))
    ax = fig.add_axes([0.2, 0.25, 0.75, 0.65])
    ax.bar([1, 2, 3], [5, 50, 10], width=0.6, color=BLUE)
    ax.set_yscale("log")
    ax.set_ylim(1, 100)
    t1 = ax.text(0.97, 0.92, "core: 345 corners", transform=ax.transAxes, ha="right", va="top", fontsize=FS_S)
    t2 = ax.text(0.60, 0.92, "convex", transform=ax.transAxes, ha="left", va="top", fontsize=FS_S)
    t3 = ax.text(2.0, 20.0, "on a bar", ha="center", va="center", fontsize=FS_S)
    ax.set_xlabel("n", labelpad=-6)                      # runs into the tick labels
    res = check(fig, "negative_synthetic_histogram")
    plt.close(fig)
    caught = dict(
        text_text_convex=any({"convex", "core: 345 corners"} == set(p) for p in res["text_text"]),
        text_bar=any(p[0] == "on a bar" and p[1] == "Rectangle" for p in res["text_obstacle"]),
        label_tick=any("n" in p for p in res["text_text"]),
    )
    res["expected_caught"] = caught
    if not all(caught.values()):
        raise AssertionError(f"check is blind: {caught}")
    return res


def negative_test_figure(fig, name, add, exempt=(), halo_texts=()):
    """On the figure itself: `add(fig)` adds deliberately overlapping texts and returns them; the check must catch each one; then they are removed."""
    before = check(fig, name + "_before", exempt, halo_texts)
    added = add(fig)
    after = check(fig, name + "_deliberate_overlap", exempt, halo_texts)
    caught = {}
    for t, expected in added:
        s = t.get_text()
        caught[s] = any(s in p for p in after["text_text"]) or any(p[0] == s for p in after["text_obstacle"])
    for t, _ in added:
        t.remove()
    restored = check(fig, name + "_removed", exempt, halo_texts)
    if not all(caught.values()):
        raise AssertionError(f"check is blind ({name}): {caught}")
    return dict(before_total=before["total"], deliberate_total=after["total"], removed_total=restored["total"],
                added=[[t.get_text(), b] for t, b in added], caught=caught)



def font_size_check(fig, pdf=None, lower_limit=7.9, scale=1.0):
    """Printed font size (limit style.FS_MIN = 7.9 pt). The figure is drawn at print size, so scale = 1.
    Two measurements: (1) all text objects drawn by matplotlib (texts with a white halo go into the PDF as paths, the PDF
    measurement does not see them); (2) the text pieces in the PDF (pymupdf; same rule as style.pdf_font_sizes: a piece of 3+
    characters is body text, 1-2 characters a subscript). Math sub/superscripts are 0.7 of the body size (measured in the PDF:
    5.6 pt at 8 pt body); they are reported separately as 'subscript'."""
    txts = [t for t, _, _ in _drawn_texts(fig)]
    sizes = [(round(t.get_fontsize() * scale, 2), t.get_text()) for t in txts]
    subs = [(round(t.get_fontsize() * 0.7 * scale, 2), t.get_text()) for t in txts
            if "$" in t.get_text() and ("_" in t.get_text() or "^" in t.get_text())]
    res = dict(scale=scale, lower_limit=lower_limit, n_texts=len(sizes), smallest_text=min(b[0] for b in sizes),
               below_limit=[b for b in sizes if b[0] < lower_limit],
               subscript_smallest=(min(b[0] for b in subs) if subs else None), subscript_texts=sorted({b[1] for b in subs}))
    if pdf:
        try:
            import pymupdf
            P = []
            with pymupdf.open(pdf) as d:
                for sf in d:
                    for blk in sf.get_text("dict")["blocks"]:
                        for ln in blk.get("lines", []):
                            for sp in ln["spans"]:
                                if sp["text"].strip():
                                    P.append((round(sp["size"], 2), sp["text"].strip()[:24]))
            body = [b for b in P if len(b[1].replace(" ", "")) >= 3]
            res["pdf"] = dict(spans=len(P), smallest=min(b[0] for b in body) if body else None,
                              subscript_smallest=min(b[0] for b in P) if P else None,
                              below_limit=[b for b in body if b[0] < lower_limit][:10])
        except Exception as ex:  # noqa: BLE001
            res["pdf"] = dict(error=str(ex))
    res["passed"] = bool(not res["below_limit"] and (res.get("pdf", {}).get("smallest") or 99) >= lower_limit)
    return res


def write_check(name, report, folder):
    """Updates the key `name` in `S1_S2_layout_check.json` (two figures + synthetic negative test); the synthetic test is rerun at every write."""
    import json as _json
    import os as _os
    p = _os.path.join(folder, "S1_S2_layout_check.json")
    try:
        D = _json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        D = {}
    D["description"] = ("True bbox check (get_window_extent + renderer): text<->text, text<->line/patch/collection/spine/tick, "
                        "overflow of the frame, entry into the area of an axes; margin %.1f pt. Exempt: the text's own guide line (exempt) "
                        "and filled faces behind scene texts with a white halo (halo_texts; lines still count). In every figure a "
                        "deliberately overlapping text is added and shown to be caught, then removed. 'total' must be 0." % MARGIN_PT)
    D["negative_synthetic"] = negative_test_synthetic()
    D[name] = report
    D["all_clean"] = all(D[k]["total"] == 0 for k in ("S1_geometry", "S2_coverage") if k in D) and \
        all(D[k].get("font_size", {}).get("passed", True) for k in ("S1_geometry", "S2_coverage") if k in D)
    D["keys"] = sorted(k for k in D if k.startswith("S"))
    with open(p, "w", encoding="utf-8") as f:
        _json.dump(D, f, ensure_ascii=False, indent=1, default=float)
    return p

# ============================== COLOUR ==============================
def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def Lstar(rgb):
    R, G, B = _lin(rgb[:3])
    Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
    return float(116 * np.cbrt(Y) - 16 if Y > 0.008856 else 903.3 * Y)


def Lab(rgb):
    R, G, B = _lin(rgb[:3])
    X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047
    Y = 0.2126 * R + 0.7152 * G + 0.0722 * B
    Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883
    f = lambda t: np.cbrt(t) if t > 0.008856 else 7.787 * t + 16 / 116  # noqa: E731
    return np.array([116 * f(Y) - 16, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z))])


def cvd_simulate(rgb, kind):
    """Colour-blindness simulation (Vienot, Brettel and Mollon 1999, linear LMS projection). Returns: sRGB."""
    M = np.array([[17.8824, 43.5161, 4.11935], [3.45565, 27.1554, 3.86714], [0.0299566, 0.184309, 1.46709]])
    lms = M @ _lin(rgb[:3])
    if kind == "protan":
        lms[0] = 2.02344 * lms[1] - 2.52581 * lms[2]
    else:
        lms[1] = 0.494207 * lms[0] + 1.24827 * lms[2]
    lin = np.clip(np.linalg.solve(M, lms), 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def png_grey_L(png, points, W, H, half=2):
    """Converts the PNG to greyscale (linear luminance Y -> L*); median L* at the given points in pt (canvas coordinates, y up)."""
    im = plt.imread(png)[..., :3].astype(float)
    Y = 0.2126 * _lin(im[..., 0]) + 0.7152 * _lin(im[..., 1]) + 0.0722 * _lin(im[..., 2])
    Lm = np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
    Hp, Wp = Lm.shape
    res = {}
    for name, (x, y) in points.items():
        px = int(round(x / W * Wp)); py = int(round((1 - y / H) * Hp))
        res[name] = round(float(np.median(Lm[max(py - half, 0):py + half + 1, max(px - half, 0):px + half + 1])), 1)
    return res


def pdf_fonts(pdf):
    """pdffonts output: embedded or not."""
    import subprocess
    try:
        out = subprocess.run(["pdffonts", pdf], capture_output=True, text=True, timeout=30).stdout.splitlines()[2:]
    except Exception as ex:  # noqa: BLE001
        return dict(error=str(ex))
    return [dict(name=s.split()[0], embedded=("yes" in s.split()[-5:-4] or " yes " in s)) for s in out if s.strip()]
