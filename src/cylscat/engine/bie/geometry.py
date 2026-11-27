"""General geometries and the node rule for the Nystrom solver.

The classes share the interface of `nystrom2d.Nystrom`: `node(N)` → dict(t, ax, ay, ox, oy, xp, xpp, xppp), `vertices` (None without corners).
  GeneralPolygon  polygon from a vertex list (convex, concave, cavity); a DIFFERENT node count per edge; Kress grading
  EllipseCurve    x = a cos t, y = b sin t
  FourierStar     r(t) = r0 [1 + Σ_m (ac_m cos mt + bs_m sin mt)], x(t) = scale·(r e^{jt} − center)

Circumradius definition (all shapes): a = radius of the SMALLEST circle that contains the shape; the centre of that circle is the origin.
`polygon_normalize` and `fourier_normalize` move the shape into this frame (unit shape: smallest circle = unit circle).

Corner notation (Umul, Opt. Express 13, 216 (2005) §2): interior angle of the wedge 2π − ψ, n = ψ/π.
If the interior angle of the polygon is α, then ψ = 2π − α, n = 2 − α/π (α = 90° → n = 3/2).
"""
import numpy as np
from .nystrom2d import kress_w


# ============================================================ smallest circle, polygon measures
def _circle3(p, q, s):
    ax, ay = q - p; bx, by = s - p
    d = 2.0 * (ax * by - ay * bx)
    if abs(d) < 1e-300:
        return None
    ux = (by * (ax * ax + ay * ay) - ay * (bx * bx + by * by)) / d
    uy = (ax * (bx * bx + by * by) - bx * (ax * ax + ay * ay)) / d
    c = p + np.array([ux, uy])
    return c, float(np.hypot(ux, uy))


def smallest_circle(P, tol=1e-13):
    """Smallest circle that contains the points (Welzl, iterative; shuffle with a fixed seed). P: (n, 2). Returns: centre (2,), radius."""
    P = np.unique(np.asarray(P, float), axis=0)
    if len(P) > 64:
        from scipy.spatial import ConvexHull
        P = P[ConvexHull(P).vertices]
    P = P[np.random.default_rng(20261125).permutation(len(P))]
    c, r = P[0].copy(), 0.0
    for i in range(1, len(P)):
        p = P[i]
        if np.hypot(*(p - c)) <= r * (1 + tol):
            continue
        c, r = p.copy(), 0.0
        for j in range(i):
            q = P[j]
            if np.hypot(*(q - c)) <= r * (1 + tol):
                continue
            c, r = 0.5 * (p + q), 0.5 * float(np.hypot(*(p - q)))
            for l in range(j):
                s = P[l]
                if np.hypot(*(s - c)) <= r * (1 + tol):
                    continue
                cr = _circle3(p, q, s)
                if cr is not None:
                    c, r = cr
    return c, float(r)


def polygon_area(V):
    V = np.asarray(V, float)
    x, y = V[:, 0], V[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_perimeter(V):
    V = np.asarray(V, float)
    return float(np.sum(np.hypot(*(np.roll(V, -1, axis=0) - V).T)))


def polygon_normalize(V):
    """Orders the vertices counter-clockwise, moves the centre of the smallest circle to the origin, scales the radius to 1. Returns: V_unit (M, 2)."""
    V = np.asarray(V, float)
    if polygon_area(V) < 0:
        V = V[::-1]
    c, r = smallest_circle(V)
    return (V - c) / r


def corner_info(V):
    """Polygon corners (counter-clockwise). Returns: dict(interior_angle_deg α_i, psi_deg = 360 − α_i, n = ψ/π, edge (length of vertex i → i+1))."""
    V = np.asarray(V, float)
    M = len(V)
    inner = np.zeros(M)
    for i in range(M):
        e1 = V[(i - 1) % M] - V[i]; e2 = V[(i + 1) % M] - V[i]
        ang = np.arctan2(e1[0] * e2[1] - e1[1] * e2[0], e1 @ e2)      # signed angle from e1 to e2
        inner[i] = np.degrees((-ang) % (2 * np.pi))                        # interior angle of a counter-clockwise polygon
    psi = 360.0 - inner
    return dict(interior_angle_deg=inner, psi_deg=psi, n=psi / 180.0, edge=np.hypot(*(np.roll(V, -1, axis=0) - V).T))


# ============================================================ geometry classes
class GeneralPolygon:
    """Polygon from a vertex list; edge i: vertex i → vertex i+1. Kress sigmoid grading (order p), shifted nodes.

    n_edge: node counts per edge (M,). If None, N is split equally over the edges (bit-identical to `nystrom2d.RegularPolygon` for a regular M-gon).
    Global parameter t ∈ [0, 2π): edge i covers an interval of length 2π n_i / N; local s = 2π (t − T_i) / (T_{i+1} − T_i), ds/dt = N / n_i.
    """
    name = "polygon"

    def __init__(self, vertices, p=16, n_edge=None):
        V = np.asarray(vertices, float)
        assert V.ndim == 2 and V.shape[1] == 2 and len(V) >= 3, "vertices must be (M, 2)"
        assert polygon_area(V) > 0, "vertices must be ordered counter-clockwise"
        self.V, self.M, self.p = V, len(V), int(p)
        self.vertices = V.T.copy()
        self.n_edge = None if n_edge is None else np.asarray(n_edge, int)

    @property
    def N_base(self):
        return None if self.n_edge is None else int(self.n_edge.sum())

    def _nk(self, N):
        if self.n_edge is None:
            assert N % self.M == 0, "N must be divisible by the number of edges"
            return np.full(self.M, N // self.M)
        c, remaining = divmod(int(N), int(self.n_edge.sum()))
        assert remaining == 0 and c >= 1, "N must be an integer multiple of the n_edge sum"
        return self.n_edge * c

    def node(self, N):
        M, p = self.M, self.p
        nk = self._nk(N)
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        ax = np.zeros(N); ay = np.zeros(N); ox = np.zeros(N); oy = np.zeros(N)
        xp = np.zeros((2, N)); xpp = np.zeros((2, N)); xppp = np.zeros((2, N))
        i0 = 0
        cache = {}
        for i in range(M):
            ns = int(nk[i])
            if ns not in cache:
                s = (np.arange(ns) + 0.5) * 2 * np.pi / ns
                cache[ns] = (s <= np.pi,) + kress_w(s, p)
            half, f0, g0, w1, w2, w3 = cache[ns]
            c0 = self.vertices[:, i]; c1 = self.vertices[:, (i + 1) % M]
            e = c1 - c0
            sl = slice(i0, i0 + ns)
            ax[sl] = np.where(half, c0[0], c1[0]); ay[sl] = np.where(half, c0[1], c1[1])
            ox[sl] = np.where(half, f0 * e[0], -g0 * e[0]); oy[sl] = np.where(half, f0 * e[1], -g0 * e[1])
            c = N / ns                                           # ds/dt
            fk = c / (2 * np.pi)
            xp[:, sl] = np.outer(e, w1 * fk)
            xpp[:, sl] = np.outer(e, w2 * fk * c)
            xppp[:, sl] = np.outer(e, w3 * fk * c * c)
            i0 += ns
        return dict(t=t, ax=ax, ay=ay, ox=ox, oy=oy, xp=xp, xpp=xpp, xppp=xppp)

    def perimeter(self):
        return polygon_perimeter(self.V)

    def area(self):
        return polygon_area(self.V)


class EllipseCurve:
    """x = a cos t, y = b sin t (a ≥ b: circumradius a)."""
    name = "ellipse"

    def __init__(self, a=1.0, b=0.5):
        self.a, self.b = float(a), float(b)
        self.vertices = None

    def node(self, N):
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        a, b = self.a, self.b
        c, s = np.cos(t), np.sin(t)
        z = np.zeros(N)
        return dict(t=t, ax=z, ay=z, ox=a * c, oy=b * s, xp=np.array([-a * s, b * c]), xpp=np.array([-a * c, -b * s]),
                    xppp=np.array([a * s, -b * c]))

    def area(self):
        return float(np.pi * self.a * self.b)

    def perimeter(self):
        from scipy.special import ellipe
        a, b = max(self.a, self.b), min(self.a, self.b)
        return float(4 * a * ellipe(1 - (b / a) ** 2))


class FourierStar:
    """r(t) = r0 [1 + Σ_{m=1..} (ac[m−1] cos mt + bs[m−1] sin mt)];  x(t) + j y(t) = scale·(r(t) e^{jt} − center)."""
    name = "fourier"

    def __init__(self, r0, ac, bs=None, center=(0.0, 0.0), scale=1.0):
        self.r0 = float(r0)
        self.ac = np.atleast_1d(np.asarray(ac, float))
        self.bs = np.zeros_like(self.ac) if bs is None else np.atleast_1d(np.asarray(bs, float))
        assert self.ac.shape == self.bs.shape
        self.center = complex(center[0], center[1])
        self.scale = float(scale)
        self.vertices = None

    def _r(self, t):
        r = np.ones_like(t); r1 = np.zeros_like(t); r2 = np.zeros_like(t); r3 = np.zeros_like(t)
        for i, (a, b) in enumerate(zip(self.ac, self.bs)):
            m = i + 1
            if a == 0.0 and b == 0.0:
                continue
            c, s = np.cos(m * t), np.sin(m * t)
            r += a * c + b * s
            r1 += m * (-a * s + b * c)
            r2 += -m * m * (a * c + b * s)
            r3 += m ** 3 * (a * s - b * c)
        return self.r0 * r, self.r0 * r1, self.r0 * r2, self.r0 * r3

    def node(self, N):
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        r, r1, r2, r3 = self._r(t)
        E = np.exp(1j * t)
        g = self.scale
        z0 = g * (r * E - self.center)
        z1 = g * (r1 + 1j * r) * E
        z2 = g * (r2 + 2j * r1 - r) * E
        z3 = g * (r3 + 3j * r2 - 3 * r1 - 1j * r) * E
        z = np.zeros(N)
        return dict(t=t, ax=z, ay=z, ox=z0.real, oy=z0.imag, xp=np.array([z1.real, z1.imag]), xpp=np.array([z2.real, z2.imag]),
                    xppp=np.array([z3.real, z3.imag]))

    def point(self, t):
        t = np.asarray(t, float)
        z = self.scale * (self._r(t)[0] * np.exp(1j * t) - self.center)
        return z.real, z.imag

    def area(self, M=4096):
        d = self.node(M)
        return float(0.5 * np.sum(d["ox"] * d["xp"][1] - d["oy"] * d["xp"][0]) * 2 * np.pi / M)

    def perimeter(self, M=4096):
        d = self.node(M)
        return float(np.sum(np.hypot(d["xp"][0], d["xp"][1])) * 2 * np.pi / M)


def fourier_normalize(ac, bs=None, M=1 << 16):
    """Finds the smallest circle of the r0 = 1 curve. Returns: (center (cx, cy), scale) → FourierStar(1, ac, bs, center, scale·a) is the shape with circumradius a.
    Accuracy: sampling with M points, relative ≈ (π/M)² (≈ 2e-9 at M = 65 536); the shape is defined by the numbers in the JSON, a is a naming value."""
    g = FourierStar(1.0, ac, bs)
    t = 2 * np.pi * np.arange(M) / M
    x, y = g.point(t)
    assert np.min(g._r(t)[0]) > 0, "r(t) > 0 required (star-shaped)"
    c, r = smallest_circle(np.c_[x, y])
    return (float(c[0]), float(c[1])), float(1.0 / r)


# ============================================================ node rule
def edge_nodes(V, k, factor=1.0, n_base=512, n_lambda=18.0, fold=12, ratio_upper=2.0):
    """Node count per polygon edge (from convergence measurements; for p = 16).

    n_i = max( n_angle(α_i), n_angle(α_{i+1}), n_lambda · L_i/λ ),  n_angle(α) = n_base · max(1, 90°/α)   (α: interior angles at the edge ends)
      · n_base = 512: square (α = 90°) N = 2048; concave corner (α > 180°) and wide corner use the same base.
      · 90°/α: 3 times at α = 30°, 4.5 times at α = 20° (target: 3–5 times for interior angles ≤ 30°).
      · n_lambda = 18: on the square N ≈ 16·ka (node spacing at mid-edge is 2 times the mean → ≈ 9 nodes/λ).
    Neighbour-edge balance: n_i ≥ max(n_{i−1}, n_{i+1}) / ratio_upper (ratio_upper = 2). Measurement (triangle_20, ka = 10): with neighbour ratio 4
    ([2304, 576, 2304]) the TE system has κ₁ = 1.1e9 and optical residual 4.5e-12; at ratio 2–3 κ₁ = 5.8e5, optical 1.5e-13 (equal counts 5.3e5). TM is not affected.
    The result is rounded to a multiple of `fold` (12): the levels N/1.5, N and 1.5N are all even integers. `factor` scales the base count."""
    V = np.asarray(V, float)
    kb = corner_info(V)
    wl = 2 * np.pi / k
    M = len(V)
    na = n_base * np.maximum(1.0, 90.0 / kb["interior_angle_deg"])
    n = np.zeros(M, int)
    for i in range(M):
        need = max(na[i], na[(i + 1) % M], n_lambda * kb["edge"][i] / wl)
        n[i] = int(fold * np.ceil(need / fold))
    if ratio_upper:
        for _ in range(4 * M):                                     # neighbour-edge balance (only raises; until a fixed point)
            m = np.array([int(fold * np.ceil(max(n[i], max(n[i - 1], n[(i + 1) % M]) / ratio_upper) / fold)) for i in range(M)])
            if np.array_equal(m, n):
                break
            n = m
    if factor != 1.0:
        n = np.array([int(2 * round(factor * v / 2)) for v in n])
    return n


def N_smooth(geo, k, factor=1.0, c=6.0, N0=48, fold=12):
    """Node count on a smooth (corner-free) curve: N = c · k · max|x'(t)| + N0 · hard; for the circle this is the rule 6 ka + 48.
    hard: highest harmonic for FourierStar (star_g1: 5 → 240), a/b for the ellipse."""
    d = geo.node(2048)
    speedmax = float(np.max(np.hypot(d["xp"][0], d["xp"][1])))
    hard = 1.0
    if isinstance(geo, FourierStar):
        nz = np.nonzero((geo.ac != 0) | (geo.bs != 0))[0]
        hard = float(nz.max() + 1) if len(nz) else 1.0
    elif isinstance(geo, EllipseCurve):
        hard = max(geo.a, geo.b) / min(geo.a, geo.b)
    elif getattr(geo, "name", "") == "star":
        hard = float(geo.m)
    N = int(fold * np.ceil((c * k * speedmax + N0 * hard) / fold))
    if factor != 1.0:
        N = int(2 * round(factor * N / 2))
    return N


# ============================================================ Nystrom geometry from the case JSON
def geo_build(geometry, a, p=16):
    """Nystrom geometry object with circumradius a from the geometry dict of the case JSON (unit shape).
    The FEM side reads the same dict with ITS OWN code (`engine/fem/fem_general._scat_face`); only the dict is shared."""
    from .nystrom2d import CircleCurve
    kind = geometry["kind"]
    if kind == "circle":
        return CircleCurve(a)
    if kind == "ellipse":
        return EllipseCurve(a, a * float(geometry["b_a"]))
    if kind == "polygon":
        return GeneralPolygon(a * np.asarray(geometry["vertices"], float), p=p)
    if kind == "fourier":
        return FourierStar(1.0, geometry["ac"], geometry.get("bs"), geometry.get("center", (0.0, 0.0)), a * float(geometry.get("scale", 1.0)))
    raise ValueError(kind)


def node_rule(geo, k, factor=1.0):
    """Node count N for a geometry object. For a polygon `geo.n_edge` is also set (counts per edge)."""
    if isinstance(geo, GeneralPolygon):
        geo.n_edge = edge_nodes(geo.V, k, factor)
        return int(geo.n_edge.sum())
    return N_smooth(geo, k, factor)


def geo_measures(geo):
    """Perimeter and area (Nystrom side; compared with the FEM values `perimeter_fem`, `area_fem`)."""
    if hasattr(geo, "perimeter") and hasattr(geo, "area"):
        return float(geo.perimeter()), float(geo.area())
    d = geo.node(4096)                                           # CircleCurve, Star (nystrom2d classes): trapezoidal rule (converges exponentially)
    h = 2 * np.pi / 4096
    return float(np.sum(np.hypot(d["xp"][0], d["xp"][1])) * h), float(0.5 * np.sum((d["ax"] + d["ox"]) * d["xp"][1] - (d["ay"] + d["oy"]) * d["xp"][0]) * h)
