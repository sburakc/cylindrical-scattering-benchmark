"""Common 3-D drawing tools for S0 (example case) and the graphical abstract.

Scene: the field map lies in the plane z = 0 (the "ground"); a slice of the PEC cylinder stands on it as the prism z in [0, H].
In the 2-D problem the field does not depend on z; the ground is the field of any cross-section z = const. The prism height H is
only a drawing device. The camera is a true perspective camera (same mathematics as `Camera` in S1; here the world up is +z).
Visibility by painter's order: ground -> side faces (far to near, split into short pieces) -> top cap. The ground cells are
drawn with `pcolormesh` as perspective-projected quadrilaterals (the computation grid, not image pixels; rasterized in the PDF).
No pixel comes from a generative tool: the colours come from the computed |u|, the shading from Lambert's rule (n . light).
"""
import numpy as np
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from matplotlib.path import Path

BODY_TOP = (0.875, 0.905, 0.945)         # S1 BODY_FRONT
BODY_EDGE = (0.10, 0.12, 0.16)           # S1 BODY_EDGE
SIDE_DARK = (0.40, 0.45, 0.53)
SIDE_LIGHT = (0.74, 0.79, 0.86)
LIGHT = np.array([-0.45, -0.55, 0.70])   # from front-left-top


def mix(a, b, t):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return tuple(a + (b - a) * float(np.clip(t, 0, 1)))


class Camera:
    """Perspective camera. az: direction of the camera around the target (0: on the -y side, increasing counter-clockwise), el: elevation angle."""

    def __init__(self, az, el, far, target=(0.0, 0.0, 0.0)):
        az, el = np.radians(az), np.radians(el)
        cd = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
        self.T = np.asarray(target, float)
        self.C = self.T + far * cd
        self.f = -cd
        r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.far = far

    def __call__(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        v = P - self.C
        d = v @ self.f
        s = self.far / d
        return np.c_[(v @ self.r) * s, (v @ self.u) * s]

    def depth(self, P):
        return (np.atleast_2d(np.asarray(P, float)) - self.C) @ self.f


def ground(ax, cam, x, U, cmap, norm, z=0.0, zorder=1):
    """U (ny x nx), cell CENTRES x (uniform step, the same on both axes). The cell corners are projected, pcolormesh with flat shading."""
    h = x[1] - x[0]
    xe = np.r_[x - h / 2, x[-1] + h / 2]
    XE, YE = np.meshgrid(xe, xe)
    q = cam(np.c_[XE.ravel(), YE.ravel(), np.full(XE.size, z)])
    QX = q[:, 0].reshape(XE.shape); QY = q[:, 1].reshape(XE.shape)
    m = ax.pcolormesh(QX, QY, U, cmap=cmap, norm=norm, shading='flat', rasterized=True, zorder=zorder, antialiased=False, linewidth=0)
    return m, (QX, QY)


def prism(ax, cam, V, H, segment=0.02, bands=6, z0=0.0, zorder=5, edge_lw=0.45):
    """V (M x 2) counter-clockwise polygon. The visible side faces are split into short pieces (painter's order: far to near); each
    piece is split in height into `bands` bands that darken slightly towards the base. The vertical corner line and the base line
    are added together with the piece, at the same zorder and right after it (matplotlib keeps the insertion order at equal zorder),
    so the front face hides the line behind it.
    Returns: the display coordinates of the drawn polygons."""
    V = np.asarray(V, float)
    M = len(V)
    L = LIGHT / np.linalg.norm(LIGHT)
    segments = []
    for i in range(M):
        P0, P1 = V[i], V[(i + 1) % M]
        e = P1 - P0
        Ln = np.hypot(*e)
        n = np.array([e[1], -e[0], 0.0]) / Ln          # outward normal (CCW polygon)
        k = max(1, int(np.ceil(Ln / segment)))
        for j in range(k):
            A = P0 + e * j / k; B = P0 + e * (j + 1) / k
            mid = np.r_[(A + B) / 2, z0 + H / 2]
            if (cam.C - mid) @ n <= 0:
                continue
            segments.append((float(cam.depth(mid)[0]), A, B, n, j == 0, j == k - 1))
    segments.sort(key=lambda t: -t[0])
    drawn = []
    zk = np.linspace(z0, z0 + H, bands + 1)
    for _, A, B, n, start, end in segments:
        base = mix(SIDE_DARK, SIDE_LIGHT, 0.5 + 0.5 * float(n @ L))
        for s in range(bands):
            za, zb = zk[s], zk[s + 1]
            q = cam(np.array([[*A, za], [*B, za], [*B, zb], [*A, zb]]))
            c = mix(base, (0.0, 0.0, 0.0), 0.22 * (1 - (s + 0.5) / bands))      # at most 22 % darker towards the base
            ax.add_patch(Polygon(q, closed=True, fc=c, ec=c, lw=0.3, zorder=zorder, gid='face'))
        q = cam(np.array([[*A, z0], [*B, z0]]))
        ax.add_line(Line2D(q[:, 0], q[:, 1], color=BODY_EDGE, lw=edge_lw * 0.8, zorder=zorder, solid_capstyle='round', gid='edge'))
        for P, present in ((A, start), (B, end)):
            if present:
                q = cam(np.array([[*P, z0], [*P, z0 + H]]))
                ax.add_line(Line2D(q[:, 0], q[:, 1], color=BODY_EDGE, lw=edge_lw, zorder=zorder, solid_capstyle='round', gid='edge'))
        drawn.append(cam(np.array([[*A, z0], [*B, z0], [*B, z0 + H], [*A, z0 + H]])))
    cap = cam(np.c_[V, np.full(M, z0 + H)])
    ax.add_patch(Polygon(cap, closed=True, fc=BODY_TOP, ec=BODY_EDGE, lw=edge_lw * 1.6, zorder=zorder + 1, joinstyle='miter', gid='cap'))
    base = cam(np.c_[V, np.full(M, z0)])
    return dict(faces=drawn, cap=cap, base=base)


def visibility(cam, V, H, points_xy):
    """Fraction of ground points (xy, z = 0) hidden by the body: are their projections inside a side-face or cap polygon?
    (The ground is always behind the body: the camera is above the ground plane.)"""
    V = np.asarray(V, float)
    M = len(V)
    q = cam(np.c_[points_xy, np.zeros(len(points_xy))])
    covered = np.zeros(len(q), bool)
    cap = Path(cam(np.c_[V, np.full(M, H)]))
    covered |= cap.contains_points(q)
    for i in range(M):
        A, B = V[i], V[(i + 1) % M]
        e = B - A
        n = np.array([e[1], -e[0], 0.0])
        if (cam.C - np.r_[(A + B) / 2, H / 2]) @ n <= 0:
            continue
        p = Path(cam(np.array([[*A, 0], [*B, 0], [*B, H], [*A, H]])))
        covered |= p.contains_points(q)
    return covered


def fill_nearest(U, valid):
    """For display only: fills invalid (NaN) cells with the value of the nearest valid cell (boundary strip D_MASK and body
    interior). NOT used in any number; only so that no gap is left between the ground and the foot of the wall in the drawing."""
    from scipy.ndimage import distance_transform_edt
    _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
    return U[iy, ix]
