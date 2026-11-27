#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S2 - case coverage. Column header "TM left . TE right" (on top), plain grey "no case" with a framed legend box; resonance columns
"peak 1-3" (ka_peak in increasing order); the term is "Tier 0/1/2" everywhere.

(a) Core set: row = shape (77, in family order A-E), column = ka (14 values) + the ka = 400 slice + cavity resonances (3 per shape);
    the left half of every column is TM, the right half TE; colour = tier of the case (the worse of far and near field, `tier`).
    A single ka axis (on top).
(b) ML set: subfamily x ka table, Tier 0 / Tier 1 / Tier 2 case counts in each cell; the fixed Y-phi0 shapes in a separate row.

Source: DATA/v1.0/cases.jsonl (2 268), DATA/ml_v1.0/cases.jsonl (8 024), shape order `shapes.SHAPES`, ML subfamilies
`ml_catalog_v1.json`. Every number comes from this script (`S2_coverage.json`).
Run: python fig_S2_coverage.py -> FIG/S2_coverage.pdf, .png, _grey.png, .json, S1_S2_layout_check.json
"""
import collections
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

import fig_common as O
from cylscat.benchmark import shapes as S

FIG = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(O.ROOT, "analysis", "output")), "figures")
CORE_DATA = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(O.ROOT, "DATA")), "v1.0", "cases.jsonl")
ML_DATA = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(O.ROOT, "DATA")), "ml_v1.0", "cases.jsonl")
ML_CATALOG = os.path.join(O.ROOT, "src", "cylscat", "benchmark", "ml_catalog_v1.json")

# Printed at text width in the article (elsarticle preprint, \textwidth = 137.6 mm = 390 pt; style.WIDTH_MM['full']).
# The figure is drawn directly at this width: texts print 1:1, the smallest text is 8 pt (limit 7.9 pt, style.FS_MIN).
W = 137.6 * O.MM
KA = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
KA_ML = [5, 10, 20, 40]
ROW = 2.45                    # shape row (pt)
ROW_GAP = 0.55
FAMILY_GAP = 5.0
X_GRID = 78.0                 # left edge of the grid
COL_GAP = 1.6                 # white between ka columns
HALF_GAP = 0.5                # between TM | TE
GROUP_GAP = 7.0               # ka grid | 400 | resonances
FAMILY_NAME = dict(A="Circle", B="Smooth curves", C="Convex polygons", D="Re-entrant polygons", E="Cavities")
ML_NAME = dict(smooth="Smooth", polygon=r"Polygons, interior $\geq 60\degree$", sharp=r"Sharp, interior $20\degree$–$60\degree$", cavity="Cavities")
RULE = (0.60, 0.60, 0.60)             # thin line under the header and frame of the "no case" legend box


def data():
    NAMES = list(S.SHAPES)
    family = {name: S.SHAPES[name][0] for name in NAMES}
    V = O.read_jsonl(CORE_DATA)
    res = collections.defaultdict(set)
    for v in V:
        if v["slice"] == "resonance":
            res[v["shape"]].add(v["ka"])
    res = {k: sorted(x) for k, x in res.items()}
    cell = {}
    for v in V:
        if v["slice"] == "resonance":
            col = ("res", res[v["shape"]].index(v["ka"]))
        elif v["ka"] == 400.0:
            col = ("ka400", 0)
        else:
            assert v["ka"] in KA, v["ka"]
            col = ("ka", KA.index(v["ka"]))
        k = (v["shape"], col, v["polarization"])
        assert k not in cell
        # tier = the worse of far and near field (checked against the data)
        rank = ["tier0", "tier1", "tier2"]
        assert v["tier"] == max(v["tier_far"], v["tier_near"], key=rank.index), k
        cell[k] = v["tier"]
    assert len(cell) == len(V) == 2268
    MK = json.load(open(ML_CATALOG, encoding="utf-8"))["shapes"]
    M = O.read_jsonl(ML_DATA)
    table = collections.defaultdict(collections.Counter)
    for v in M:
        line = "yphi0" if v["slice"] == "y_phi0" else MK[v["shape"]]["subfamily"]
        assert v["ka"] in KA_ML
        table[(line, int(v["ka"]))][v["tier"]] += 1
    assert sum(sum(c.values()) for c in table.values()) == len(M) == 8024
    J = dict(script="analysis/figures/fig_S2_coverage.py", kind="text width",
             core=dict(case=len(V), tier=dict(sorted(collections.Counter(V_["tier"] for V_ in V).items())),
                       column_tier={}, resonance_ka=res,
                       ka400_shapes=[name for name in NAMES if (name, ("ka400", 0), "TM") in cell]),
             ml=dict(case=len(M), tier=dict(sorted(collections.Counter(v["tier"] for v in M).items())),
                     table={f"{a}|{k}": dict(c) for (a, k), c in sorted(table.items())},
                     shape=dict(collections.Counter(MK[name]["subfamily"] for name in MK))))
    for (name, col, pol), kt in cell.items():
        key = f"{col[0]}:{KA[col[1]] if col[0] == 'ka' else (400 if col[0] == 'ka400' else col[1] + 1)}"
        J["core"]["column_tier"].setdefault(key, collections.Counter())[kt] += 1
    J["core"]["column_tier"] = {k: dict(v) for k, v in J["core"]["column_tier"].items()}
    return NAMES, family, cell, res, table, J


def draw(NAMES, family, cell, res, table, J):
    n_family = len(set(family.values()))
    h_grid = len(NAMES) * ROW + (n_family - 1) * FAMILY_GAP
    y_table = 6 * 11.5 + 14.0
    H = 4 + 14 + 40 + h_grid + 16 + 26 + y_table + 6
    fig = plt.figure(figsize=(W / 72.0, H / 72.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    txt = lambda x, y, s, **kw: ax.text(x, y, s, **{"fontsize": O.FS, "zorder": 30, **kw})  # noqa: E731
    jc, jm = J["core"], J["ml"]
    # ---- header (a)
    yb = H - 4.0
    txt(4.0, yb, "(a)", ha="left", va="top", fontsize=9.5, fontweight="bold")
    txt(22.0, yb - 0.3, f"Core set: {O.tsep(jc['case'])} cases (Tier 0: {jc['tier']['tier0']}, Tier 1: {O.tsep(jc['tier']['tier1'])}, "
                        f"Tier 2: {jc['tier']['tier2']})", ha="left", va="top")
    t_tmte = txt(W - 6.0, yb - 0.3, "TM left  ·  TE right", ha="right", va="top", fontsize=O.FS_S)
    # ---- column positions
    n_ka = len(KA)
    usable = W - 6.0 - X_GRID - 2 * GROUP_GAP
    sw = usable / (n_ka + 1 + 3)
    col_x = {}
    x = X_GRID
    for i in range(n_ka):
        col_x[("ka", i)] = x; x += sw
    x += GROUP_GAP
    col_x[("ka400", 0)] = x; x += sw
    x += GROUP_GAP
    for i in range(3):
        col_x[("res", i)] = x; x += sw
    J["grid"] = dict(column_pt=round(sw, 3), row_pt=ROW, height_pt=round(H, 1), height_mm=round(H / O.MM, 1))
    # ---- row positions (top to bottom, gap between families)
    y_top = yb - 14.0 - 40.0
    row_y = {}
    y = y_top
    prev = None
    family_block = {}
    for name in NAMES:
        if prev is not None and family[name] != prev:
            y -= FAMILY_GAP
        row_y[name] = y - ROW
        family_block.setdefault(family[name], [y, None])
        family_block[family[name]][1] = y - ROW
        y -= ROW
        prev = family[name]
    y_bottom = y
    # ---- header row: ka (single axis, on top)
    y_ka = y_top + 12.5
    txt(X_GRID - 4.0, y_ka, r"$ka$", ha="right", va="center")
    for i, ka in enumerate(KA):
        txt(col_x[("ka", i)] + sw / 2, y_ka, f"{ka}", ha="center", va="center", fontsize=O.FS_S)
    txt(col_x[("ka400", 0)] + sw / 2, y_ka, "400", ha="center", va="center", fontsize=O.FS_S)
    x_r0 = col_x[("res", 0)]; x_r1 = col_x[("res", 2)] + sw
    txt(0.5 * (x_r0 + x_r1), y_ka, "peak 1–3", ha="center", va="center", fontsize=O.FS_S)
    txt(x_r1 + 2.0, y_ka + 21.0, "quasi-resonances", ha="right", va="center", fontsize=O.FS_S)   # right aligned (narrow group)
    txt(col_x[("ka400", 0)] + sw / 2, y_ka + 11.0, f"{len(jc['ka400_shapes'])} shapes", ha="center", va="center", fontsize=O.FS_S)
    txt(0.5 * (col_x[("ka", 0)] + col_x[("ka", n_ka - 1)] + sw), y_ka + 11.0, f"{len(KA)} values, all {len(NAMES)} shapes", ha="center",
        va="center", fontsize=O.FS_S)
    y_cz = y_top + 5.5
    for xa_, xb_ in ((col_x[("ka", 0)], col_x[("ka", n_ka - 1)] + sw), (col_x[("ka400", 0)], col_x[("ka400", 0)] + sw), (x_r0, x_r1)):
        ax.plot([xa_ + COL_GAP / 2, xb_ - COL_GAP / 2], [y_cz, y_cz], color=RULE, lw=0.5, zorder=2, solid_capstyle="butt")
    # ---- cells: cases as half cells (left TM, right TE); consecutive empty rows of "no case" as one PLAIN grey block, cut at family borders
    empty, filled, colors = [], [], []
    hw = (sw - COL_GAP - HALF_GAP) / 2
    for name in NAMES:
        for col, x0 in col_x.items():
            present = [(name, col, pol) in cell for pol in ("TM", "TE")]
            assert present[0] == present[1], (name, col)          # no case with one polarization and not the other
            for q, pol in enumerate(("TM", "TE")):
                xx = x0 + COL_GAP / 2 + q * (hw + HALF_GAP)
                k = (name, col, pol)
                if k in cell:
                    filled.append(Rectangle((xx, row_y[name] + ROW_GAP / 2), hw, ROW - ROW_GAP)); colors.append(O.TIER_COLOR[cell[k]])
    n_empty_cells = 0
    for col, x0 in col_x.items():
        for h, (yt_, yb2) in family_block.items():
            rank = [name for name in NAMES if family[name] == h]
            run = None
            for name in rank + [None]:
                is_empty = name is not None and (name, col, "TM") not in cell
                if is_empty:
                    n_empty_cells += 2
                    if run is None:
                        run = [name, name]
                    else:
                        run[1] = name
                elif run is not None:
                    y_top_k = row_y[run[0]] + ROW - ROW_GAP / 2
                    y_bottom_k = row_y[run[1]] + ROW_GAP / 2
                    empty.append(Rectangle((x0 + COL_GAP / 2, y_bottom_k), sw - COL_GAP, y_top_k - y_bottom_k))
                    run = None
    ax.add_collection(PatchCollection(empty, facecolor=O.EMPTY_CELL, edgecolor="none", lw=0, zorder=3))
    ax.add_collection(PatchCollection(filled, facecolor=colors, edgecolor="none", lw=0, zorder=4))
    J["grid"]["case_cells"] = len(filled); J["grid"]["empty_cells"] = n_empty_cells; J["grid"]["empty_blocks"] = len(empty)
    # ---- family labels
    count = collections.Counter(family.values())
    for h, (yt, yb_) in family_block.items():
        ym = 0.5 * (yt + yb_)
        if h == "A":
            txt(6.0, ym, rf"$\mathbf{{{h}}}$", ha="left", va="center")
            txt(17.0, ym, FAMILY_NAME[h], ha="left", va="center")
            txt(X_GRID - 4.0, ym, f"{count[h]}", ha="right", va="center", fontsize=O.FS_S)
        else:
            txt(6.0, ym + 6.2, rf"$\mathbf{{{h}}}$", ha="left", va="center")
            txt(17.0, ym + 6.2, FAMILY_NAME[h].split()[0], ha="left", va="center")
            if len(FAMILY_NAME[h].split()) > 1:
                txt(17.0, ym - 6.2, FAMILY_NAME[h].split()[1], ha="left", va="center")
            txt(X_GRID - 4.0, ym, f"{count[h]}", ha="right", va="center", fontsize=O.FS_S)
    txt(X_GRID - 4.0, y_ka + 11.0, "shapes", ha="right", va="center", fontsize=O.FS_S)
    # ---- (b) ML table
    yt0 = y_bottom - 16.0
    txt(4.0, yt0, "(b)", ha="left", va="top", fontsize=9.5, fontweight="bold")
    txt(22.0, yt0 - 0.3, f"ML set: {O.tsep(jm['case'])} cases (Tier 0: {jm['tier']['tier0']}, Tier 1: {O.tsep(jm['tier']['tier1'])}, "
                         f"Tier 2: {jm['tier']['tier2']})", ha="left", va="top")
    txt(22.0, yt0 - 13.3, "Cell entries: Tier 0 / Tier 1 / Tier 2", ha="left", va="top", fontsize=O.FS_S, color=(0.25, 0.25, 0.25))
    y_head = yt0 - 34.0
    x_name = 4.0
    x_k = [152.0 + 50.0 * i for i in range(4)]
    txt(x_name, y_head, r"subfamily (shapes)", ha="left", va="center", fontsize=O.FS_S, color=(0.25, 0.25, 0.25))
    txt(x_k[0] - 26.0, y_head, r"$ka$", ha="right", va="center")
    for xk, ka in zip(x_k, KA_ML):
        txt(xk, y_head, f"{ka}", ha="center", va="center", fontsize=O.FS_S)
    ax.plot([x_name, x_k[-1] + 25.0], [y_head - 6.2, y_head - 6.2], color=(0.6, 0.6, 0.6), lw=0.5, zorder=2)
    lines = [(a, f"{ML_NAME[a]} ({jm['shape'][a]})") for a in ("smooth", "polygon", "sharp", "cavity")]
    lines.append(("yphi0", "Fixed core shapes (4)"))   # Y-phi0 task; the name is in the caption (no subscript: printed text >= 7.9 pt)
    for j, (a, lab) in enumerate(lines):
        yy = y_head - 14.5 - j * 11.5
        txt(x_name, yy, lab, ha="left", va="center", fontsize=O.FS_S)
        for xk, ka in zip(x_k, KA_ML):
            c = table.get((a, ka))
            s = "—" if not c else f"{c['tier0']} / {O.tsep(c['tier1'])} / {c['tier2']}"
            txt(xk, yy, s, ha="center", va="center", fontsize=O.FS_S)
    # ---- legend (on the right, next to the table)
    legend_sample = {}
    xl = x_k[-1] + 33.0
    yl = y_head
    for j, (k, lab) in enumerate((("tier0", "Tier 0"), ("tier1", "Tier 1"), ("tier2", "Tier 2"), (None, "no case"))):
        yy = yl - j * 11.5
        ax.add_patch(Rectangle((xl, yy - 2.6), 9.0, 5.2, fc=O.TIER_COLOR[k] if k else O.EMPTY_CELL,
                               ec=("none" if k else RULE), lw=(0 if k else 0.5), zorder=4))
        txt(xl + 12.0, yy, lab, ha="left", va="center", fontsize=O.FS_S)
        legend_sample[k or "empty"] = (xl + 4.5, yy)
    # sample points of the greyscale check: first cell of every tier, empty cell
    samples = {}
    for r_, c_ in zip(filled, colors):
        for k, v in O.TIER_COLOR.items():
            if c_ == v and k not in samples and r_.get_width() > 3:
                samples[k] = (r_.get_x() + r_.get_width() / 2, r_.get_y() + r_.get_height() / 2)
    bb_ = max(empty, key=lambda r_: r_.get_height())
    samples["empty"] = (bb_.get_x() + bb_.get_width() / 2, bb_.get_y() + bb_.get_height() / 2)
    samples.update({"legend_" + k: v for k, v in legend_sample.items()})
    return fig, ax, H, samples


def greyscale(png, grey_png, samples, H):
    """Colour PNG -> grey (linear luminance Y), grey PNG saved; L* at the sample points (median of 3 x 3 pixels)."""
    im = plt.imread(png)[..., :3].astype(float)
    lin = O._lin(im)
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    g = np.where(Y <= 0.0031308, 12.92 * Y, 1.055 * np.clip(Y, 0, 1) ** (1 / 2.4) - 0.055)
    plt.imsave(grey_png, np.dstack([g, g, g]), dpi=O.DPI_PNG)
    Lm = np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
    Hp, Wp = Lm.shape
    L = {}
    for name, (x, y) in samples.items():
        px = int(round(x / W * Wp)); py = int(round((1 - y / H) * Hp))
        L[name] = round(float(np.median(Lm[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2])), 1)
    tiers = ["tier0", "tier1", "tier2", "empty"]
    d = {f"{a}|{b}": round(abs(L[a] - L[b]), 1) for i, a in enumerate(tiers) for b in tiers[i + 1:]}
    leg = {k: round(abs(L[k] - L["legend_" + k]), 1) for k in tiers}
    name_ = {"tier0": "Tier 0", "tier1": "Tier 1", "tier2": "Tier 2", "empty": "no case"}
    return dict(L={name_.get(k, k): v for k, v in L.items()}, delta_L={"|".join(name_[x] for x in k.split("|")): v for k, v in d.items()},
                legend_grid_diff={name_[k]: v for k, v in leg.items()},
                passed=bool(min(d.values()) >= 10 and max(leg.values()) <= 1.5),
                threshold="Delta L* >= 10 between the tiers and 'no case'; legend box <-> grid cell |Delta L*| <= 1.5")


def main():
    import re
    NAMES, family, cell, res, table, J = data()
    fig, ax, H, samples = draw(NAMES, family, cell, res, table, J)
    report = O.check(fig, "S2")
    texts = [t.get_text() for t, _, _ in O._drawn_texts(fig)]
    report["term_check"] = dict(K_abbreviation=[s_ for s_ in texts if re.search(r"\bK[0-2]\b", s_)],
                                Tier_count=sum("Tier" in s_ for s_ in texts),
                                degree_spaced=[s_ for s_ in texts if "^\\circ" in s_ or "^{\\circ}" in s_])
    assert not report["term_check"]["K_abbreviation"] and not report["term_check"]["degree_spaced"]

    def add(f):
        ka_t = [t for t, _, _ in O._drawn_texts(f) if t.get_text() == "50"][0]
        p = ka_t.get_position()
        t1 = ax.text(p[0] + 2.0, p[1], "test on tick", fontsize=O.FS_S, ha="center", va="center")
        t2 = ax.text(X_GRID + 60.0, H * 0.55, "test on cells", fontsize=O.FS_S, ha="center", va="center")
        t3 = ax.text(*samples["empty"], "test on no case", fontsize=O.FS_S, ha="center", va="center")
        return [(t1, "ka label 50"), (t2, "cell grid"), (t3, "no case block")]
    report["negative_check"] = O.negative_test_figure(fig, "S2", add)
    os.makedirs(FIG, exist_ok=True)
    pdf = os.path.join(FIG, "S2_coverage.pdf"); png = os.path.join(FIG, "S2_coverage.png"); gpng = os.path.join(FIG, "S2_coverage_grey.png")
    fig.savefig(pdf); fig.savefig(png, dpi=O.DPI_PNG)
    J["greyscale"] = greyscale(png, gpng, samples, H)
    J["greyscale"]["palette_L"] = {k.replace("tier", "Tier "): round(O.Lstar(v), 1) for k, v in {**O.TIER_COLOR, "no case": O.EMPTY_CELL}.items()}
    J["greyscale"]["colorblind_dE76"] = {f"{t}:{a.replace('tier', 'Tier ')}|{b.replace('tier', 'Tier ')}":
                                         round(float(np.linalg.norm(O.Lab(O.cvd_simulate(O.TIER_COLOR[a], t))
                                                                    - O.Lab(O.cvd_simulate(O.TIER_COLOR[b], t)))), 1)
                                         for t in ("protan", "deutan") for a, b in (("tier0", "tier1"), ("tier0", "tier2"), ("tier1", "tier2"))}
    J["pdf_fonts"] = O.pdf_fonts(pdf)
    report["font_size"] = O.font_size_check(fig, pdf)
    J["grid"]["width_mm"] = round(W / O.MM, 1)
    plt.close(fig)
    with open(os.path.join(FIG, "S2_coverage.json"), "w", encoding="utf-8") as f:
        json.dump(J, f, ensure_ascii=False, indent=1, default=float)
    O.write_check("S2_coverage", report, FIG)
    print(f"S2: {J['grid']['width_mm']} x {J['grid']['height_mm']} mm; texts {report['n_texts']}, obstacles {report['n_obstacles']}, "
          f"problems {report['total']}")
    for k in ("text_text", "text_obstacle", "boundary", "inside_axes"):
        if report[k]:
            print("  ", k, report[k][:12])
    print("  terms:", report["term_check"])
    print("  negative:", report["negative_check"])
    print("  font size:", {k: v for k, v in report["font_size"].items() if k != "subscript_texts"})
    print("  grey:", J["greyscale"]["L"], J["greyscale"]["delta_L"], J["greyscale"]["legend_grid_diff"], "passed:", J["greyscale"]["passed"])
    print("  empty:", J["grid"]["empty_cells"], "cells,", J["grid"]["empty_blocks"], "blocks; case cells", J["grid"]["case_cells"])


if __name__ == "__main__":
    main()
