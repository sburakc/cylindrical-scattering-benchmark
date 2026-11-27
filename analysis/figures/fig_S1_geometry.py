#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S1 - problem geometry + family gallery.

  (a) top    - 3-D U channel (shading, fading along z, right-handed x/y/z triad); the incident plane wave approaches the body with
               3-D wave fronts, k arrow; TM/TE as two separate arrows parallel to the z arrow ("TM: E || z", "TE: H || z").
  (a) bottom - scaled cross-section (x/a, y/a axes, O, circumscribed circle of radius a, d, w): psi at the convex outer corner (270 deg),
               phi0 = 120 deg away from the corners, measured from the x/a axis, propagation arrow (k) on the incidence line.
  (b) gallery (4 examples per subfamily, psi arcs, d/w and g/w, 2a scale bar, M column separate): "225 deg" without a space
               (\\degree), the arc of the star in row D at the corner away from the text, the definition of g in column E, margins
               between column E and the separator and at the right edge.
  The 3-D view and the cross-section show the same shape: the vertices of `U_1` of the core catalogue (d/a = w/a = 1.0847),
  `shapes.catalog()`.

Run: python fig_S1_geometry.py
  -> FIG/S1_geometry.pdf, .png (300 dpi), _grey.png, .json, S1_S2_layout_check.json (key 'S1_geometry')
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from matplotlib.transforms import Bbox

import fig_common as O
from cylscat.benchmark import shapes as S
from cylscat.engine.bie.geometry import corner_info, geo_build, smallest_circle

FIG = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(O.ROOT, "analysis", "output")), "figures")
ML_CATALOG = os.path.join(O.ROOT, "src", "cylscat", "benchmark", "ml_catalog_v1.json")

# ============================== LAYOUT (pt) ==============================
# Printed at text width in the article (elsarticle preprint, \textwidth = 137.6 mm = 390 pt; style.WIDTH_MM['full']).
# The figure is drawn directly at this width: texts print 1:1, the smallest text is 8 pt (limit 7.9 pt, style.FS_MIN).
# Layout: (a) on top (perspective on the left, cross-section on the right), (b) gallery below; gallery in COLUMNS (family = column,
# 4 examples one below the other). With a gallery in rows the figure was 162 mm and too tall for the page; columns save about 80 pt.
W = 137.6 * O.MM                      # 390.0 pt
GAL_ROWS = [37.0, 37.0, 46.0, 37.0]   # example rows (row 3 has the two-line "d/w = 4 / thin wall")
GAL_TITLE = 18.0                      # title of (b)
GAL_COL_TITLE = 36.0                  # family titles (at most three lines: name, count, definition of g in E)
GAL_H = GAL_TITLE + GAL_COL_TITLE + sum(GAL_ROWS) + 3.0
A_BLOCK = 158.0                       # height of the (a) block
H = GAL_H + 8.0 + A_BLOCK             # about 134 mm
Y_A_BOTTOM = GAL_H + 8.0              # lower edge of the (a) block
X_MID = 200.0                         # perspective | cross-section border
BAND_H = 14.0
Y_BAND = H - 18.0 - BAND_H            # lower edge of the cross-section title band
BOX_PERSP = (4.0, Y_A_BOTTOM, X_MID - 4.0, H - 18.0)        # perspective box (28 pt at the bottom: axis triad and TM/TE key)
BOX_SEC = (X_MID + 6.0, Y_A_BOTTOM, W - 4.0, Y_BAND - 4.0)  # cross-section box

# ============================== PERSPECTIVE ==============================
SHAPE = "U_1"
PHI0 = 120.0                          # degrees; the SAME as in the cross-section (away from the corners, measured from the x/a axis)
CAM_AZ, CAM_EL, CAM_DIST = 30.0, 36.0, 9.0   # elevation 36 deg: the wave fronts are not seen edge-on (|u0 . camera| >= 0.3)
TARGET = (-0.3, 0.45, -1.0)
LENGTH = 3.3                          # drawn length of the cylinder (a); fades at the rear end
FADE_START = 0.9
BANDS = 36
LIGHT = np.array([-0.35, 0.65, 0.68])
R_FRONT = (2.00, 2.35, 2.70)          # distance of the wave fronts from the axis (a)
FRONT_HALF = 0.80                     # half width of a front in the cross-section (a)
FRONT_Z = (-2.00, -0.10)              # z range of the fronts (a)
K_Z = -1.05                            # z of the k arrow
K_TAIL, K_TIP = 3.05, 1.30            # distance of the k arrow from the axis (a)
FRONT_FILL = (0.83, 0.90, 0.96)

# ============================== CROSS-SECTION ==============================
A_SEC = 39.0                          # a in the cross-section (pt)
O_SEC = (X_MID + 6.0 + 1.3 * A_SEC + 10.0, Y_A_BOTTOM + 14.0 + A_SEC + 5.0)    # O in the cross-section (note line below)
R_INC = 1.55                          # length of the incidence line (a)
A_ANGLE = 160.0                       # angle of the radius arrow a (degrees): outside the phi0 arc (0-120 deg) and the w dimension
Y_W = -0.36                           # height of the w dimension (a; inside the cavity, below O: not crossed by the incidence line)
X_D = -1.15                           # x of the d dimension (a; outside the circle)
I_PSI = 1                             # psi arc: lower right outer corner (psi = 270 deg)

# ============================== GALLERY ==============================
A_GAL = 11.0                          # a in the gallery (pt)
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
BAND_COLOR = (0.922, 0.937, 0.949)
GALLERY = [
    ("A", "Circle", ["1 shape"], [("circle", "exact series", None)]),
    ("B", "Smooth", ["24 curves"], [("ellipse_2", "2 : 1", None), ("ellipse_4", "4 : 1", None), ("star_g1", "five lobes", None),
                                    ("_fourier", "random Fourier", None)]),
    ("C", "Convex", ["24 polygons"], [("octagon", None, "max"), ("square", None, "max"), ("rhombus_30", None, "max"), ("triangle_20", None, "max")]),
    ("D", "Re-entrant", ["16 polygons"], [("star_5", None, "min"), ("arrow_240", None, "min"), ("L", None, "min"), ("arrow_300", None, "min")]),
    ("E", "Cavity", ["12 shapes", r"$g$: mouth width"], [("U_05", "d/w", None), ("U_2", "d/w", None), ("U_4_thin", "d/w", None),
                                                         ("neck_2_25", "g/w", None)]),
    ("M", "ML set", [O.tsep(1000) + " random"], [("ml:smooth", "smooth 400", None), ("ml:polygon", "polygon 400", None),
                                         ("ml:sharp", "sharp 100", None), ("ml:cavity", "cavity 100", None)]),
]


# ============================== CAMERA ==============================
class Camera:
    def __init__(self, az, el, far, target):
        az, el = np.radians(az), np.radians(el)
        cd = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        self.C = np.asarray(target, float) + far * cd
        self.f = -cd
        r = np.cross(self.f, [0.0, 1.0, 0.0]); self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.far = far
        self.k, self.o = 1.0, np.zeros(2)

    def raw(self, P):
        P = np.atleast_2d(P)
        v = P - self.C
        d = v @ self.f
        s = self.far / d
        return np.c_[(v @ self.r) * s, (v @ self.u) * s], d

    def __call__(self, P):
        q, _ = self.raw(P)
        return q * self.k + self.o

    def depth(self, P):
        return self.raw(P)[1]

    def fit(self, P, box):
        q, _ = self.raw(P)
        x0, y0, x1, y1 = box
        k = min((x1 - x0) / np.ptp(q[:, 0]), (y1 - y0) / np.ptp(q[:, 1]))
        self.k = k
        self.o = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - k * (q.min(0) + q.max(0)) / 2


def plane(xy, z=0.0):
    xy = np.atleast_2d(xy)
    return np.c_[xy, np.full(len(xy), z)]


def color_mix(a, b, t):
    return tuple(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t)


# ============================== CANVAS + AUTOMATIC PLACEMENT ==============================
class Canvas:
    def __init__(self):
        self.fig = plt.figure(figsize=(W / 72.0, H / 72.0))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, H); self.ax.axis("off")
        self.exempt, self.on_face, self.record = [], [], {}

    def write(self, x, y, s, on_face=False, halo=True, **kw):
        kw.setdefault("fontsize", O.FS); kw.setdefault("zorder", 40)
        if on_face and halo:
            kw.setdefault("path_effects", HALO)
        t = self.ax.text(x, y, s, **kw)
        if on_face:
            self.on_face.append(t)
        return t

    def line(self, xy, **kw):
        xy = np.asarray(xy, float)
        ln = Line2D(xy[:, 0], xy[:, 1], **kw)
        self.ax.add_line(ln)
        return ln

    def arrow(self, p1, p2, color=O.DARK_GREY, lw=0.6, ms=6, both=False, z=30):
        a = FancyArrowPatch(tuple(p1), tuple(p2), arrowstyle=("<|-|>" if both else "-|>"), mutation_scale=ms, color=color, lw=lw,
                            shrinkA=0, shrinkB=0, zorder=z)
        self.ax.add_patch(a)
        return a

    def place(self, s, target, candidates, name=None, on_face=False, **kw):
        """Tries the candidates in turn; the criterion is the same as in the check (text box + 2 pt; line, patch, other text, frame). The first fitting candidate stays."""
        fig = self.fig
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        margin = O.MARGIN_PT * fig.dpi / 72.0
        obstacles = O._obstacles(fig, r)
        texts = [t.get_window_extent(r) for t, _, _ in O._drawn_texts(fig)]
        reason = []
        for no, (dx, dy) in enumerate(candidates):
            t = self.write(target[0] + dx, target[1] + dy, s, on_face=on_face, ha="center", va="center", **kw)
            bb = t.get_window_extent(r)
            big = Bbox.from_extents(bb.x0 - margin, bb.y0 - margin, bb.x1 + margin, bb.y1 + margin)
            ok_ = not any(big.overlaps(o) for o in texts)
            if not ok_:
                reason.append("text")
            ok_ = ok_ and margin <= bb.x0 and bb.x1 <= fig.bbox.width - margin and margin <= bb.y0 and bb.y1 <= fig.bbox.height - margin
            if ok_:
                for e, n, segment, filled, box in obstacles:
                    if n == "face" and on_face:
                        continue
                    d = filled and not on_face
                    if any(pp.intersects_bbox(big, filled=d) for pp in O._clip_segments(segment, box)):
                        ok_ = False
                        reason.append(n)
                        break
            if ok_:
                if name:
                    self.record[name] = dict(dx=round(float(dx), 2), dy=round(float(dy), 2), candidate_no=no)
                return t
            t.remove()
            if on_face:
                self.on_face.remove(t)
        dx, dy = candidates[0]
        t = self.write(target[0] + dx, target[1] + dy, s, on_face=on_face, ha="center", va="center", **kw)
        self.record[name or s] = dict(not_placed=True, reasons=sorted(set(reason)))
        return t


def ring(t1, t2, radii=(6, 7, 8, 9, 10, 11.5, 13, 15), step=10):
    return [(r_ * np.cos(np.radians(t)), r_ * np.sin(np.radians(t))) for r_ in radii for t in np.arange(t1, t2 + 1e-9, step)]


# ============================== DATA ==============================
def shape_xy(geometry, n=720):
    if geometry["kind"] == "polygon":
        return np.asarray(geometry["vertices"], float)
    d = geo_build(geometry, 1.0).node(n)
    return np.c_[d["ax"] + d["ox"], d["ay"] + d["oy"]]


def curvature_min(geometry, n=4096):
    d = geo_build(geometry, 1.0).node(n)
    xp, xpp = d["xp"], d["xpp"]
    return float(np.min((xp[0] * xpp[1] - xp[1] * xpp[0]) / np.hypot(xp[0], xp[1]) ** 3))


def cavity_measures(V):
    """d/w, g/w, t/w of the U cavity (8 vertices) and of the necked cavity (12 vertices); vertex order as in shapes.U_cavity / necked_cavity."""
    V = np.asarray(V, float)
    if len(V) == 8:
        w = V[3, 0] - V[6, 0]; d = V[3, 1] - V[4, 1]; g = w; t = V[2, 0] - V[3, 0]
        return dict(d_w=d / w, g_w=g / w, t_w=t / w, w=w, d=d, x_in=(V[6, 0], V[3, 0]), y_floor=V[4, 1], y_top=V[3, 1])
    w = V[5, 0] - V[8, 0]; d = V[5, 1] - V[6, 1]; g = V[3, 0] - V[10, 0]; t = V[2, 0] - V[5, 0]
    return dict(d_w=d / w, g_w=g / w, t_w=t / w, w=w, d=d)


def ml_examples(MK):
    """One example of every ML subfamily (documented rule): smooth: smallest r_min/r_max with mmax = 5; polygon: first concave with M = 7;
    sharp: the concave one with the narrowest interior angle; cavity: first necked one with g/w < 0.35."""
    L = {a: [name for name in MK if MK[name]["subfamily"] == a] for a in ("smooth", "polygon", "sharp", "cavity")}
    select = dict(
        smooth=min([name for name in L["smooth"] if MK[name]["measures"]["mmax"] == 5], key=lambda name: MK[name]["measures"]["r_ratio"]),
        polygon=[name for name in L["polygon"] if MK[name]["kind"] == "concave" and MK[name]["measures"]["M"] == 7][0],
        sharp=min([name for name in L["sharp"] if MK[name]["kind"] == "concave"], key=lambda name: MK[name]["measures"]["interior_min"]),
        cavity=[name for name in L["cavity"] if MK[name]["kind"] == "neck" and MK[name]["measures"]["mouth_width"] < 0.35][0],
    )
    return select, {a: len(v) for a, v in L.items()}


def corner_select(V, psis, rule):
    """Corner to be marked: rule 'max' or 'min' psi; on a tie the highest (then the rightmost) corner, so that the arc stays away from the text below."""
    target = np.max(psis) if rule == "max" else np.min(psis)
    candidate = [i for i in range(len(V)) if abs(psis[i] - target) < 1e-6]
    return max(candidate, key=lambda i: (round(V[i, 1], 9), round(V[i, 0], 9)))


def psi_arc(V, i, psi):
    """Angle range (degrees) of the psi arc on the air side at corner i: from the edge to the previous corner, psi counter-clockwise (CCW polygon)."""
    e1 = V[(i - 1) % len(V)] - V[i]
    a1 = np.degrees(np.arctan2(e1[1], e1[0]))
    return a1, a1 + psi


# ============================== (a) TOP: PERSPECTIVE ==============================
def perspective(T, V, J):
    M = len(V)
    T.write(4.0, H - 4.0, "(a)", ha="left", va="top", fontsize=9.5, fontweight="bold")
    T.write(22.0, H - 4.3, "Problem geometry", ha="left", va="top", fontsize=O.FS)
    cam = Camera(CAM_AZ, CAM_EL, CAM_DIST, target=TARGET)
    u0 = np.array([np.cos(np.radians(PHI0)), np.sin(np.radians(PHI0))])
    nrm = np.array([-u0[1], u0[0]])

    def front_corners(r_):
        a_, b_ = r_ * u0 + FRONT_HALF * nrm, r_ * u0 - FRONT_HALF * nrm
        return np.array([[*a_, FRONT_Z[1]], [*b_, FRONT_Z[1]], [*b_, FRONT_Z[0]], [*a_, FRONT_Z[0]]])

    scene = [plane(V, 0.0), plane(V, -LENGTH), plane([K_TAIL * u0], K_Z)] + [front_corners(r_) for r_ in R_FRONT]
    x0, y0, x1, y1 = BOX_PERSP
    cam.fit(np.vstack(scene), (x0 + 4.0, y0 + 30.0, x1 - 4.0, y1 - 2.0))

    def fade(z, start=FADE_START, end=LENGTH):
        t = np.clip((-z - start) / (end - start), 0, 1)
        return t * t * (3 - 2 * t)

    zk = np.linspace(0.0, -LENGTH, BANDS + 1)
    # ---- side faces (the visible ones, far to near)
    faces = []
    for i in range(M):
        P0, P1 = V[i], V[(i + 1) % M]
        e = P1 - P0
        n = np.array([e[1], -e[0], 0.0]) / np.hypot(*e)
        if (cam.C - np.r_[P0, 0.0]) @ n <= 0:
            continue
        faces.append((cam.depth(np.r_[(P0 + P1) / 2, -LENGTH / 2])[0], i, P0, P1, n))
    faces.sort(key=lambda t: -t[0])
    dark, light = (0.44, 0.49, 0.56), (0.76, 0.80, 0.87)
    l = LIGHT / np.linalg.norm(LIGHT)
    face_color, silhouette = {}, []
    for _, i, P0, P1, n in faces:
        base = color_mix(dark, light, 0.5 + 0.5 * float(n @ l))
        face_color[i] = base
        silhouette.append(cam(np.array([[*P0, 0.0], [*P1, 0.0], [*P1, -LENGTH], [*P0, -LENGTH]])))
        for k in reversed(range(BANDS)):
            za, zb = zk[k], zk[k + 1]
            q = cam(np.array([[*P0, za], [*P1, za], [*P1, zb], [*P0, zb]]))
            c = color_mix(base, (1, 1, 1), fade(0.5 * (za + zb)))
            T.ax.add_patch(Polygon(q, closed=True, fc=c, ec=c, lw=0.25, zorder=5, gid="face"))
        for P in (P0, P1):
            for k in range(BANDS):
                q = cam(np.array([[*P, zk[k]], [*P, zk[k + 1]]]))
                c = color_mix(O.BODY_EDGE, (1, 1, 1), fade(0.5 * (zk[k] + zk[k + 1])))
                T.ax.add_line(Line2D(q[:, 0], q[:, 1], color=c, lw=0.55, zorder=5, solid_capstyle="butt"))
    front = cam(plane(V))
    silhouette.append(front)
    T.ax.add_patch(Polygon(front, closed=True, fc=O.BODY_FRONT, ec=O.BODY_EDGE, lw=0.8, zorder=8, joinstyle="miter"))

    # ---- incident plane wave: 3-D fronts (planes extending along z, fading towards the rear), the k arrow points at the body
    front_polys = []
    zc = np.linspace(FRONT_Z[1], FRONT_Z[0], 25)
    for r_ in R_FRONT[::-1]:                     # far to near
        a_, b_ = r_ * u0 + FRONT_HALF * nrm, r_ * u0 - FRONT_HALF * nrm
        front_polys.append(cam(front_corners(r_)))
        for k in range(len(zc) - 1):
            za, zb = zc[k], zc[k + 1]
            q = cam(np.array([[*a_, za], [*b_, za], [*b_, zb], [*a_, zb]]))
            c = color_mix(FRONT_FILL, (1, 1, 1), fade(0.5 * (za + zb), start=0.9, end=2.6))
            T.ax.add_patch(Polygon(q, closed=True, fc=c, ec=c, lw=0.25, zorder=3, gid="face"))
            for P in (a_, b_):
                qq = cam(np.array([[*P, za], [*P, zb]]))
                cc = color_mix(O.BLUE, (1, 1, 1), fade(0.5 * (za + zb), start=0.9, end=2.6))
                T.ax.add_line(Line2D(qq[:, 0], qq[:, 1], color=cc, lw=0.6, zorder=3.5, solid_capstyle="butt"))
        T.line(cam(np.array([[*a_, FRONT_Z[1]], [*b_, FRONT_Z[1]]])), color=O.BLUE, lw=0.6, zorder=3.5)
    kq0 = cam(plane([K_TAIL * u0], K_Z))[0]; kq1 = cam(plane([K_TIP * u0], K_Z))[0]
    T.arrow(kq0, kq1, color=O.BLUE, lw=1.0, ms=7, z=16)

    # ---- TM / TE: two separate arrows, parallel to the z arrow; E and H are not drawn on the same wave
    o0 = cam(np.array([[0.0, 0.0, 0.0]]))[0]
    ez = cam(np.array([[0.0, 0.0, 1.0]]))[0] - o0; ez /= np.linalg.norm(ez)
    ex = cam(np.array([[1.0, 0.0, 0.0]]))[0] - o0; ex /= np.linalg.norm(ex)
    ey = cam(np.array([[0.0, 1.0, 0.0]]))[0] - o0; ey /= np.linalg.norm(ey)
    L_ARROW = 13.0
    key, arrows = [], []
    labels_tmte = []
    for j, (s_, name) in enumerate(((r"TM: $\mathbf{E}\parallel z$", "TM"), (r"TE: $\mathbf{H}\parallel z$", "TE"))):
        x_lab = x0 + 82.0 + j * 60.0
        yy = y0 + 10.0
        tail = np.array([x_lab - 3.0, yy + 5.0])
        tip = tail + L_ARROW * ez
        T.arrow(tail, tip, color=O.INK, lw=0.65, ms=5, z=16)
        arrows.append(np.array([tail, tip]))
        labels_tmte.append((x_lab, yy, s_))
        key.append(dict(name=name, tail=tail.tolist(), tip=tip.tolist()))
    # ---- axis triad (right-handed: x to the right, y up, z towards the viewer)
    o3 = np.array([x0 + 22.0, y0 + 13.0])
    tips_xy = {}
    for v2, s_ in ((ex, "x"), (ey, "y"), (ez, "z")):
        T.arrow(o3, o3 + 13.0 * v2, lw=0.55, ms=5, z=16)
        tips_xy[s_] = (o3 + 13.0 * v2).tolist()
        arrows.append(np.array([o3, o3 + 13.0 * v2]))
    # ---- texts (after all lines are drawn: the automatic placement sees all of them)
    for x_, y_, s_ in labels_tmte:
        T.write(x_, y_, s_, ha="left", va="center", fontsize=O.FS_S)
    for s_ in ("x", "y", "z"):
        T.place(rf"${s_}$", np.array(tips_xy[s_]), ring(0, 350, radii=(5.5, 6.5, 7.5), step=30), fontsize=O.FS_S, name="axis_" + s_)
    T.place(r"$\mathbf{k}$", kq0, ring(0, 359, radii=(6, 7, 8, 9, 10), step=15), name="k_persp", on_face=True)
    # right-hand check: on the screen x to the right, y up and the z axis towards the camera (viewer) -> the triad is right-handed
    right_handed = bool(ex[0] > 0 and ey[1] > 0 and float(np.dot(np.cross([1, 0, 0], [0, 1, 0]), cam.C - np.array(TARGET))) > 0)
    assert right_handed
    # ---- crossing checks (by script): fronts <-> body silhouette; key and axis arrows <-> body and fronts
    def intersects(A, B, filled=True):
        return MPath(np.vstack([A, A[:1]]) if filled else A).intersects_path(MPath(np.vstack([B, B[:1]])), filled=True)
    front_body = [[int(i), int(j)] for i, A in enumerate(front_polys) for j, B in enumerate(silhouette) if intersects(A, B)]
    arrow_body = [int(i) for i, A in enumerate(arrows) if any(intersects(A, B, filled=False) for B in silhouette + front_polys)]
    J["perspective"] = dict(shape=SHAPE, phi0_deg=PHI0, camera=dict(az=CAM_AZ, el=CAM_EL, distance_a=CAM_DIST, target=TARGET),
                            drawn_length_a=LENGTH, scale_pt_a=round(float(cam.k), 3), front_axis_distance_a=R_FRONT,
                            front_z_a=FRONT_Z, k_arrow_a=dict(tail=K_TAIL, tip=K_TIP, z=K_Z), right_handed_triad=right_handed,
                            screen_directions=dict(x=ex.round(3).tolist(), y=ey.round(3).tolist(), z=ez.round(3).tolist()),
                            axis_tip_pt=tips_xy, tm_te_key=key,
                            crossing_front_body=front_body, crossing_arrow_body_front=arrow_body,
                            crossing_count=len(front_body) + len(arrow_body),
                            front_visibility=round(float(abs(np.dot(np.r_[u0, 0.0], -cam.f))), 3),
                            front_narrowest_pt=[round(float(abs(np.cross(np.r_[q[1] - q[0], 0], np.r_[q[3] - q[0], 0])[2])
                                                    / max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[3] - q[0])))), 1) for q in front_polys])
    light_face = max(face_color, key=lambda i: O.Lstar(face_color[i]))
    dark_face = min(face_color, key=lambda i: O.Lstar(face_color[i]))

    def face_point(i):
        P0, P1 = V[i], V[(i + 1) % M]
        return cam(np.array([[*(0.5 * (P0 + P1)), -0.30]]))[0]
    return dict(front_face=cam(plane([[0.65, 0.0]]))[0], light_side_face=face_point(light_face), dark_side_face=face_point(dark_face),
                front=cam(np.array([[*(R_FRONT[-1] * u0 + 0.45 * nrm), -0.6]]))[0])


# ============================== (a) BOTTOM: CROSS-SECTION ==============================
def section(T, V, cav, J):
    Ox, Oy = O_SEC
    P = lambda xy: np.asarray(O_SEC) + A_SEC * np.atleast_2d(xy)            # noqa: E731
    p1 = lambda xy: P(xy)[0]                                                 # noqa: E731
    x0, y0, x1, y1 = BOX_SEC
    # ---- title band; the filled band counts as 'face' (no edge line), that the texts stay inside the band is checked separately
    T.ax.add_patch(Rectangle((x0, Y_BAND), x1 - x0, BAND_H, fc=BAND_COLOR, ec="none", zorder=1, gid="face"))
    band_texts = [T.write(x0 + 4.0, Y_BAND + BAND_H / 2, r"Cross-section ($z$ = const)", on_face=True, halo=False, ha="left", va="center",
                          fontsize=O.FS),
                  T.write(x1 - 4.0, Y_BAND + BAND_H / 2, r"U cavity, $d/w = 1$", on_face=True, halo=False, ha="right", va="center",
                          fontsize=O.FS_S)]
    th = np.linspace(0, 2 * np.pi, 361)
    # ================= LINES =================
    T.line(P(np.c_[np.cos(th), np.sin(th)]), color=(0.42, 0.42, 0.42), lw=0.55, ls=(0, (2.2, 1.6)), zorder=6)
    T.ax.add_patch(Polygon(P(V), closed=True, fc=O.BODY_FRONT, ec=O.BODY_EDGE, lw=0.8, zorder=8, joinstyle="miter"))
    T.arrow((Ox, Oy), p1([1.42, 0.0]), lw=0.55, ms=5, z=14)                       # x/a
    T.arrow((Ox, Oy), p1([0.0, 1.22]), lw=0.55, ms=5, z=14)                       # y/a
    T.ax.plot([Ox], [Oy], "o", ms=2.4, color=O.INK, zorder=15)
    ua = np.array([np.cos(np.radians(A_ANGLE)), np.sin(np.radians(A_ANGLE))])
    T.arrow((Ox, Oy), p1(ua), lw=0.6, ms=5, z=14)                                 # a
    u0 = np.array([np.cos(np.radians(PHI0)), np.sin(np.radians(PHI0))])
    T.line([(Ox, Oy), p1(R_INC * u0)], color=O.BLUE, lw=0.7, ls=(0, (3.0, 2.0)), zorder=12)
    T.arrow(p1(1.50 * u0), p1(1.12 * u0), color=O.BLUE, lw=0.9, ms=6.5, z=16)    # direction of propagation (towards O)
    ta = np.radians(np.linspace(0.0, PHI0, 121))
    R_PHI = 0.30
    T.line(P(R_PHI * np.c_[np.cos(ta), np.sin(ta)]), color=O.DARK_GREY, lw=0.6, zorder=13)
    yt, yb = cav["y_top"], cav["y_floor"]
    T.line([p1([V[7, 0] - 0.03, yt]), p1([X_D - 0.06, yt])], color=O.DARK_GREY, lw=0.4, zorder=13)
    T.line([p1([cav["x_in"][0], yb]), p1([X_D - 0.06, yb])], color=O.DARK_GREY, lw=0.4, zorder=13)
    T.arrow(p1([X_D, yb]), p1([X_D, yt]), lw=0.55, ms=4.5, both=True, z=14)        # d
    xa, xb = cav["x_in"]
    T.arrow(p1([xa, Y_W]), p1([xb, Y_W]), lw=0.55, ms=4.5, both=True, z=14)        # w
    kb = corner_info(V)
    psi = float(kb["psi_deg"][I_PSI])
    assert abs(psi - 270.0) < 1e-9
    a1, a2 = psi_arc(V, I_PSI, psi)
    ts = np.radians(np.linspace(a1, a2, 160))
    RR = 0.13
    T.line(P(V[I_PSI] + RR * np.c_[np.cos(ts), np.sin(ts)]), color=O.CINNABAR, lw=0.95, zorder=15)
    # ================= TEXTS =================
    T.write(x0, y0 + 6.0, rf"$\psi = {psi:.0f}\degree$,  $n = \psi/\pi = 3/2$,   $d/a = w/a = {cav['d']:.3f}$", ha="left", va="center",
            fontsize=O.FS_S)
    T.place(r"$x/a$", p1([1.42, 0.0]), [(dx, dy) for dx in (11, 12, 13, 14) for dy in (0, -1, 1)], name="x_a")
    T.place(r"$y/a$", p1([0.0, 1.22]), [(dx, dy) for dy in (7, 8, 9) for dx in (9, 10, 11, 12, 14)], name="y_a")
    T.place(r"$\mathbf{k}$", p1(1.31 * u0), ring(15, 75, radii=(6, 7, 8, 9), step=10), name="k_section")
    T.place(r"$\phi_0$", p1(0.47 * np.array([np.cos(np.radians(45)), np.sin(np.radians(45))])),
            [(dx, dy) for dx in (0, 2, 4, 6, -2) for dy in (0, 2, -2, 4)], name="phi0", on_face=True)
    T.place(r"$O$", (Ox, Oy), ring(205, 245, radii=(6, 6.5, 7, 7.5, 8, 9), step=5), name="O", on_face=True)
    T.place(r"$a$", p1(0.55 * ua), ring(60, 110, radii=(5.5, 6, 6.5, 7, 7.5, 8), step=5), name="a", on_face=True)
    T.place(r"$d$", p1([X_D, 0.5 * (yt + yb)]), [(dx, dy) for dx in (-6, -7, -8) for dy in (0, -3, 3, 6)], name="d")
    T.place(r"$w$", p1([0.36, Y_W]), [(dx, dy) for dy in (7, 7.5, 8, 8.5) for dx in (0, 2, 4, 6)], name="w", on_face=True)
    hd = p1(V[I_PSI] + RR * np.array([np.cos(np.radians(-45)), np.sin(np.radians(-45))]))
    T.place(r"$\psi$", hd, ring(-80, -10, radii=(6, 7, 8, 9, 10), step=10), name="psi")
    T.band_texts = band_texts
    # ---- checks: distance of the incidence line from the corners (a), angular distance of phi0 from the corner directions
    dists = [float(abs(u0[0] * v[1] - u0[1] * v[0])) if np.dot(u0, v) > 0 else float(np.hypot(*v)) for v in V]
    angles = np.degrees(np.arctan2(V[:, 1], V[:, 0]))
    J["section"] = dict(shape=SHAPE, a_pt=A_SEC, O_pt=list(O_SEC), phi0_deg=PHI0, psi_corner=I_PSI, psi_deg=psi, n=psi / 180.0,
                        d_a=cav["d"], w_a=cav["w"], d_w=cav["d_w"], t_w=cav["t_w"], a_arrow_angle=A_ANGLE, w_dim_y_a=Y_W, d_dim_x_a=X_D,
                        incidence_line_min_corner_distance_a=round(min(dists), 4),
                        phi0_min_angle_to_corner_deg=round(float(np.min(np.abs(((angles - PHI0) + 180) % 360 - 180))), 2),
                        circumcircle=dict(center=smallest_circle(V)[0].tolist(), radius=float(smallest_circle(V)[1])))
    return dict(section_face=p1([0.65, -0.55]))


# ============================== (b) GALLERY ==============================
def gallery(T, cat, MK, J):
    """Gallery in columns: every family is a column (A, B, C, D, E | M), examples one below the other, all at one scale (a = A_GAL)."""
    col = (W - 8.0) / len(GALLERY)
    x_col = [4.0 + k * col for k in range(len(GALLERY))]
    y_head = GAL_H - GAL_TITLE                       # top of the family titles
    y_row0 = y_head - GAL_COL_TITLE                  # top of the first example row
    T.write(4.0, GAL_H - 3.0, "(b)", ha="left", va="top", fontsize=9.5, fontweight="bold")
    T.write(22.0, GAL_H - 3.3, "Shape families at one scale", ha="left", va="top", fontsize=O.FS)
    xs1 = W - 7.0; xs0 = xs1 - 2 * A_GAL; ys = GAL_H - 9.5
    T.line([[xs0, ys], [xs1, ys]], color=O.INK, lw=0.8, zorder=20)
    for xx in (xs0, xs1):
        T.line([[xx, ys - 2.0], [xx, ys + 2.0]], color=O.INK, lw=0.8, zorder=20)
    T.write(xs0 - 3.5, ys, r"$2a$", ha="right", va="center", fontsize=O.FS_S)
    four = min([name for name in cat if name.startswith("fourier_r")], key=lambda name: curvature_min(cat[name]["geometry"]))
    ml_sel, ml_count = ml_examples(MK)
    J["gallery"] = dict(layout="columns", a_pt=A_GAL, column_pt=round(col, 2), row_pt=GAL_ROWS,
                        fourier_choice=dict(name=four, rule="smallest signed curvature within fourier_r1..21"),
                        ml_choice=ml_sel, ml_counts=ml_count, lines=[])
    count = {h: sum(1 for v in cat.values() if v["family"] == h) for h in "ABCDE"}
    arc_text = []
    column_texts = {}
    for k, (letter, name1, lower, examples) in enumerate(GALLERY):
        cx = x_col[k] + col / 2
        if letter in count:
            assert lower[0].startswith(str(count[letter])), (letter, lower[0], count[letter])
        texts_ = [T.write(cx, y_head - 6.0, rf"$\mathbf{{{letter}}}$  {name1}", ha="center", va="center", fontsize=O.FS)]
        for j, s_ in enumerate(lower):
            texts_.append(T.write(cx, y_head - 17.5 - 11.0 * j, s_, ha="center", va="center", fontsize=O.FS_S, color=(0.25, 0.25, 0.25)))
        record, labels = [], []
        for j, (name, lab, corner) in enumerate(examples):
            ytop = y_row0 - sum(GAL_ROWS[:j])
            ys_ = ytop - 3.0 - A_GAL                 # shape centre
            yl_ = ys_ - A_GAL - 7.0                  # shape text (first line of a two-line text)
            if name == "_fourier":
                name = four
            if name.startswith("ml:"):
                g = MK[ml_sel[name[3:]]]["geometry"]; name = ml_sel[name[3:]]
            else:
                g = cat[name]["geometry"]
            xy = shape_xy(g) * A_GAL + np.array([cx, ys_])
            T.ax.add_patch(Polygon(xy, closed=True, fc=O.BODY_FRONT, ec=O.BODY_EDGE, lw=0.6, joinstyle="round", zorder=8))
            arc = None
            if corner:
                V = np.asarray(g["vertices"], float); kb = corner_info(V)
                psis = kb["psi_deg"]
                i = corner_select(V, psis, corner)
                psi = float(psis[i])
                a1, a2 = psi_arc(V, i, psi)
                ts = np.radians(np.linspace(a1, a2, 120))
                m = V[i] * A_GAL + np.array([cx, ys_])
                arc = T.line(m + 3.4 * np.c_[np.cos(ts), np.sin(ts)], color=O.CINNABAR, lw=0.8, zorder=10)
                lab = rf"$\psi = {psi:.0f}\degree$"
                record.append(dict(name=name, corner=int(i), psi=psi, n=psi / 180))
            elif lab in ("d/w", "g/w"):
                oo = cavity_measures(g["vertices"])
                v = oo["d_w"] if lab == "d/w" else oo["g_w"]
                thin = lab == "d/w" and oo["t_w"] < 0.15
                lab = rf"${lab} = {v:g}$" + ("\nthin wall" if thin else "")
                record.append(dict(name=name, **{k_: float(oo[k_]) for k_ in ("d_w", "g_w", "t_w")}))
            else:
                record.append(dict(name=name))
            two_lines = "\n" in lab
            t_ = T.write(cx, yl_ - (4.6 if two_lines else 0.0), lab, ha="center", va="center", fontsize=O.FS_S, linespacing=1.15)
            labels.append(t_)
            if arc is not None:
                arc_text.append((arc, t_, name))
        column_texts[letter] = labels + texts_
        J["gallery"]["lines"].append(dict(family=letter, examples=record))
    xM = x_col[5]
    separator = T.line([[xM, y_head + 1.0], [xM, 4.0]], color=(0.80, 0.80, 0.80), lw=0.4, zorder=2)
    return dict(arc_text=arc_text, column_texts=column_texts, separator=separator,
                gallery_face=(x_col[0] + col / 2, y_row0 - 3.0 - A_GAL))


# ============================== MEASURES ==============================
def set_measures(cat):
    count, psi, cav = {}, {}, {}
    for name, k in cat.items():
        h = S.SHAPES[name][0]
        count[h] = count.get(h, 0) + 1
        g = k["geometry"]
        if "vertices" in g:
            p = corner_info(np.asarray(g["vertices"], float))["psi_deg"]
            lo, hi = psi.get(h, (999.0, -1.0))
            psi[h] = (min(lo, float(np.min(p))), max(hi, float(np.max(p))))
        if h == "E":
            o = cavity_measures(np.asarray(g["vertices"], float))
            for kk in ("d_w", "g_w", "t_w"):
                lo, hi = cav.get(kk, (1e9, -1e9))
                cav[kk] = (min(lo, o[kk]), max(hi, o[kk]))
    return dict(shape_count=dict(sorted(count.items())), total=sum(count.values()),
                psi_deg_range={h: [round(v[0], 2), round(v[1], 2)] for h, v in sorted(psi.items())},
                cavity_ratio_range={k: [round(v[0], 3), round(v[1], 3)] for k, v in cav.items()})


def extra_checks(T, gal):
    """Extra layout checks (by script): arc <-> text gap, column E <-> separator and right edge, edge margin of the texts."""
    fig = T.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pt = 72.0 / fig.dpi
    end = {}
    yy = []
    for arc, t_, name in gal["arc_text"]:
        bb = t_.get_window_extent(r)
        P = arc.get_transform().transform(np.c_[arc.get_xdata(), arc.get_ydata()])
        dx = np.maximum(np.maximum(bb.x0 - P[:, 0], P[:, 0] - bb.x1), 0)
        dy = np.maximum(np.maximum(bb.y0 - P[:, 1], P[:, 1] - bb.y1), 0)
        yy.append(dict(shape=name, text=t_.get_text(), gap_pt=round(float(np.min(np.hypot(dx, dy))) * pt, 2)))
    end["psi_arc_text_gap"] = yy
    end["psi_arc_text_min_pt"] = min(d["gap_pt"] for d in yy)
    sep = gal["separator"]
    x_sep = sep.get_transform().transform([[sep.get_xdata()[0], 0]])[0, 0]
    E_right = max(t.get_window_extent(r).x1 for t in gal["column_texts"]["E"])
    M_left = min(t.get_window_extent(r).x0 for t in gal["column_texts"]["M"])
    end["E_column_separator_gap_pt"] = round(float(x_sep - E_right) * pt, 2)
    end["separator_M_column_gap_pt"] = round(float(M_left - x_sep) * pt, 2)
    Wd = fig.bbox.width
    right = max(t.get_window_extent(r).x1 for t, _, _ in O._drawn_texts(fig))
    left = min(t.get_window_extent(r).x0 for t, _, _ in O._drawn_texts(fig))
    upper = max(t.get_window_extent(r).y1 for t, _, _ in O._drawn_texts(fig))
    lower = min(t.get_window_extent(r).y0 for t, _, _ in O._drawn_texts(fig))
    end["text_edge_margin_pt"] = dict(right=round(float(Wd - right) * pt, 2), left=round(float(left) * pt, 2),
                                      upper=round(float(fig.bbox.height - upper) * pt, 2), lower=round(float(lower) * pt, 2))
    band = Bbox.from_extents(*T.ax.transData.transform([[BOX_SEC[0], Y_BAND], [BOX_SEC[2], Y_BAND + BAND_H]]).ravel())
    end["band_texts_inner_margin_pt"] = [round(float(min(b.x0 - band.x0, band.x1 - b.x1, b.y0 - band.y0, band.y1 - b.y1)) * pt, 2)
                                         for b in (t.get_window_extent(r) for t in T.band_texts)]
    end["thresholds"] = dict(psi_arc_text_pt=3.0, E_separator_pt=4.0, edge_pt=3.0, band_inner_pt=1.0)
    end["passed"] = bool(end["psi_arc_text_min_pt"] >= 3.0 and end["E_column_separator_gap_pt"] >= 4.0
                         and end["separator_M_column_gap_pt"] >= 4.0 and min(end["text_edge_margin_pt"].values()) >= 3.0
                         and min(end["band_texts_inner_margin_pt"]) >= 1.0)
    return end


# ============================== GREYSCALE ==============================
def greyscale(png, grey_png, points):
    """Colour PNG -> grey (linear luminance Y, back to sRGB), grey PNG saved; L* at the sample points and in colour masks."""
    im = plt.imread(png)[..., :3].astype(float)
    lin = O._lin(im)
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    g = np.where(Y <= 0.0031308, 12.92 * Y, 1.055 * np.clip(Y, 0, 1) ** (1 / 2.4) - 0.055)
    plt.imsave(grey_png, np.dstack([g, g, g]), dpi=O.DPI_PNG)
    Lm = np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)
    Hp, Wp = Lm.shape
    L = {}
    for name, (x, y) in points.items():
        px = int(round(x / W * Wp)); py = int(round((1 - y / H) * Hp))
        L[name] = round(float(np.median(Lm[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3])), 1)

    def mask(color, tol=0.06):
        m = np.all(np.abs(im - np.asarray(color)[None, None, :]) < tol, axis=2)
        return int(m.sum()), (round(float(np.median(Lm[m])), 1) if m.any() else None)
    for name, color in (("psi_arc", O.CINNABAR), ("wave_k", O.BLUE), ("edge", O.BODY_EDGE)):
        n, v = mask(color)
        L[name] = v
        L[name + "_pixels"] = n
    pairs = {("background", "psi_arc"): 25, ("psi_arc", "gallery_face"): 25, ("psi_arc", "edge"): 25,
             ("background", "wave_k"): 25, ("front_face", "light_side_face"): 10, ("light_side_face", "dark_side_face"): 10,
             ("background", "section_face"): 6, ("background", "front"): 6}
    d = {f"{a}|{b}": round(abs(L[a] - L[b]), 1) for a, b in pairs}
    return dict(L=L, delta_L=d, threshold={f"{a}|{b}": v for (a, b), v in pairs.items()},
                passed=all(d[f"{a}|{b}"] >= v for (a, b), v in pairs.items()),
                note="The face fills (cross-section, gallery, front) are told from the background only by the dark edge line (Delta L* "
                     "threshold 6, edge Delta L* >= 80); the orange psi arc differs from background, face and edge by Delta L* >= 25.")


# ============================== MAIN ==============================
def main():
    cat = S.catalog()
    MK = json.load(open(ML_CATALOG, encoding="utf-8"))["shapes"]
    V = np.asarray(cat[SHAPE]["geometry"]["vertices"], float)
    cav = cavity_measures(V)
    J = dict(script="analysis/figures/fig_S1_geometry.py", kind="text width", width_mm=round(W / O.MM, 1), height_mm=round(H / O.MM, 1),
             source=["src/cylscat/benchmark/catalog_v1.json (shapes.catalog)", "src/cylscat/benchmark/ml_catalog_v1.json", "src/cylscat/engine/bie/geometry.py"])
    J["set_measures"] = set_measures(cat)
    T = Canvas()
    pts = perspective(T, V, J)
    pts.update(section(T, V, cav, J))
    gal = gallery(T, cat, MK, J)
    pts["gallery_face"] = gal["gallery_face"]
    pts["background"] = (X_MID - 2.0, Y_A_BOTTOM + 60.0)
    T.line([[4.0, Y_A_BOTTOM - 4.0], [W - 4.0, Y_A_BOTTOM - 4.0]], color=(0.82, 0.82, 0.82), lw=0.4, zorder=1)
    report = O.check(T.fig, "S1", exempt=T.exempt, halo_texts=T.on_face)
    report["auto_place"] = T.record
    report["on_face_texts"] = [t.get_text() for t in T.on_face]
    report["extra"] = extra_checks(T, gal)

    def add(fig):
        a = T.ax
        tx = {t.get_text(): t for t, _, _ in O._drawn_texts(fig)}
        p = tx[r"$d$"].get_position()
        t1 = a.text(p[0] + 1.0, p[1], "test on d", fontsize=O.FS_S, ha="center", va="center")
        t2 = a.text(*pts["gallery_face"], "test on shape", fontsize=O.FS_S, ha="center", va="center")
        t3 = a.text(*pts["section_face"], "test on section", fontsize=O.FS_S, ha="center", va="center")
        return [(t1, "d label"), (t2, "gallery shape"), (t3, "cross-section polygon")]
    report["negative_check"] = O.negative_test_figure(T.fig, "S1", add, T.exempt, T.on_face)
    os.makedirs(FIG, exist_ok=True)
    pdf = os.path.join(FIG, "S1_geometry.pdf"); png = os.path.join(FIG, "S1_geometry.png"); gpng = os.path.join(FIG, "S1_geometry_grey.png")
    T.fig.savefig(pdf); T.fig.savefig(png, dpi=O.DPI_PNG)
    J["greyscale"] = greyscale(png, gpng, pts)
    J["greyscale"]["palette_L"] = {k: round(O.Lstar(v), 1) for k, v in dict(body=O.BODY_FRONT, edge=O.BODY_EDGE, wave=O.BLUE,
                                                                            psi_arc=O.CINNABAR, front=FRONT_FILL).items()}
    J["pdf_fonts"] = O.pdf_fonts(pdf)
    report["font_size"] = O.font_size_check(T.fig, pdf)
    plt.close(T.fig)
    with open(os.path.join(FIG, "S1_geometry.json"), "w", encoding="utf-8") as f:
        json.dump(J, f, ensure_ascii=False, indent=1, default=float)
    O.write_check("S1_geometry", report, FIG)
    print(f"S1: {J['width_mm']} x {J['height_mm']} mm; texts {report['n_texts']}, obstacles {report['n_obstacles']}, problems {report['total']}")
    for k in ("text_text", "text_obstacle", "boundary", "inside_axes"):
        if report[k]:
            print("  ", k, report[k][:12])
    print("  not placed:", {k: v for k, v in T.record.items() if v.get("not_placed")})
    print("  extra:", json.dumps(report["extra"], ensure_ascii=False))
    print("  negative:", report["negative_check"])
    print("  font size:", {k: v for k, v in report["font_size"].items() if k != "subscript_texts"})
    print("  front:", J["perspective"]["front_visibility"], J["perspective"]["front_narrowest_pt"], "arrow crossing:", J["perspective"]["crossing_arrow_body_front"])
    print("  perspective crossing:", J["perspective"]["crossing_front_body"], " cross-section:", {k: J["section"][k] for k in
                                                                                     ("incidence_line_min_corner_distance_a", "phi0_min_angle_to_corner_deg")})
    print("  grey:", json.dumps(J["greyscale"]["delta_L"]), "passed:", J["greyscale"]["passed"])


if __name__ == "__main__":
    main()
