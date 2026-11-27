"""General-geometry FEM-PML (NGSolve): polygon (convex, concave, cavity), ellipse, Fourier star, circle; several right-hand sides; reduced-setting runs (δ_F);
memory estimate. PEC, e^{jωt}, scattered-field formulation. The numerical steps are the same as in the earlier FEM-PML solver.

INDEPENDENT of Nystrom: the geometry is built here with netgen/OCC from the case JSON (vertex coordinates / Fourier coefficients);
`engine/bie` is not imported. Only the case definition, the incident-field definition and the measurement points are shared.

Units: λ = 1 (k = 2π), a = ka/(2π) = radius of the smallest circumscribed circle (centred at the origin).
Geometry dict (unit shape, circumradius 1):
  {"kind": "circle"} · {"kind": "ellipse", "b_a": 0.5} · {"kind": "polygon", "vertices": [[x, y], …]} (counter-clockwise)
  {"kind": "fourier", "ac": […], "bs": […], "center": [cx, cy], "scale": s}   r(θ) = 1 + Σ_m (ac_m cos mθ + bs_m sin mθ),  z = s (r e^{jθ} − center)
"""
import time, resource, sys
import numpy as np
from scipy.special import hankel2

K = 2 * np.pi
# On a curved scatterer boundary the mesh is tied to the local RADIUS OF CURVATURE.
#   CURVE_ELEM  minimum boundary elements per local radius of curvature R(x): local mesh size on the boundary h(x) = min(h_edge, R(x) / CURVE_ELEM).
#   CURVE_SPL   minimum nodes per R(x) in the spline of a Fourier curve: node spacing ≤ R(x) / CURVE_SPL (everywhere).
# Why: the rule h = 0.3λ (and h_scat = a / (2.5 m_max) for Fourier) sees only λ and the highest harmonic; where R < λ (small ka, ellipse tip,
# Fourier notch) the field and the boundary scale with R. With the old rule the TM trace ∂u/∂n had errors 1e-7 … 1e-5 (circle ka = 1–5, ellipse), and at a Fourier notch
# (R = 0.02λ, element 0.1λ) the boundary deviated from the exact curve by up to 8e-3 λ.
CURVE_ELEM = 6.0
CURVE_SPL = 96.0


def base_setting_g1(geometry, ka):
    """Earlier base setting (fixed before the first runs; kept only to reproduce earlier checks): h = 0.3λ, order 10 (ka < 100) /
    12 (ka ≥ 100), PML 1λ (every ka), α0 = 2.5, air 0.75λ, RefineHP 8 × 0.125 at the corners of a cornered shape."""
    setting = dict(h=0.3, p=12 if ka >= 100 else 10, d_air=0.75, d_pml=1.0, alpha0=2.5, hp_sev=8 if geometry["kind"] == "polygon" else 0, hp_factor=0.125)
    if geometry["kind"] == "fourier":
        # Geometry error of curved elements: ≈ 16 boundary elements per wavelength of the shortest harmonic are needed (measured:
        # at ka = 10 the perimeter error is 6e-7 … 1e-3 with h = 0.3λ, ≈ 1e-9 with h_scat = 0.1λ). h_scat = min(h, a / (2.5 m_max)).
        ac = np.asarray(geometry["ac"], float); bs = np.asarray(geometry.get("bs", np.zeros_like(ac)), float)
        filled = np.nonzero((ac != 0) | (bs != 0))[0]
        mmax = int(filled.max() + 1) if len(filled) else 1
        setting["h_scat"] = float(min(setting["h"], (ka / K) / (2.5 * mmax)))
    return setting


def base_setting(geometry, ka):
    """Base FEM setting:
    h = 0.3λ, order 10 (ka < 100) / 12 (ka ≥ 100), **PML 1λ (ka < 100) / 1.5λ (ka ≥ 100)**, α0 = 2.5, air 0.75λ, RefineHP 8 × 0.125 at the corners.
    Basis (measured with a PML sweep, Tier 0 circle, FEM ↔ 30-digit series): with PML 1λ the FEM error is 1.6e-7 / 3.6e-7 at ka = 100,
    6.0e-6 / 1.6e-5 at ka = 200 (above the Tier 1 threshold); with PML 1.5λ it is 3.2e-9 / 9.1e-9 at ka = 200 (DOFs × 1.42).
    **Curved boundary:** for corner-free shapes (circle, ellipse, Fourier) the local mesh size on the scatterer boundary is min(h_edge, R / CURVE_ELEM), the node
    spacing of the Fourier spline is ≤ R / CURVE_SPL (R: local radius of curvature; `ag_build`, `_scat_face`). Where R / CURVE_ELEM ≥ h_edge (large ka) the mesh is unchanged.
    For polygons the setting dict and the mesh do NOT change. For ka < 100 the polygon setting equals `base_setting_g1`."""
    setting = base_setting_g1(geometry, ka)
    if ka >= 100:
        setting["d_pml"] = 1.5
    if geometry["kind"] != "polygon":
        setting["curve_elem"] = CURVE_ELEM
        if geometry["kind"] == "fourier":
            setting["curve_spl"] = CURVE_SPL
    return setting


def tight_setting(geometry, ka, base=None, pml_extra=0.5):
    """FEM setting tightened once: PML thickness + 0.5λ (ka < 100: 1λ → 1.5λ; ka ≥ 100: 1.5λ → 2λ).
    Basis (same measurement): with PML 2λ the Tier 0 circle at ka = 200 gives 6e-13 / 1.9e-12 (DOFs × 1.83 relative to PML 1λ). For the same gain, thickening
    is cheaper than raising α0 (α0 = 4: DOFs × 2.0–2.2; h_pml ∝ 1/sqrt(1 + α0²)); a larger air margin helps little (1.5λ: only 5 times)."""
    setting = dict(base_setting(geometry, ka) if base is None else base)
    setting["d_pml"] = setting["d_pml"] + pml_extra
    return setting


def reduced_settings(geometry, base, pml_factor=0.8, orders=(1, 2)):
    """Reduced settings for δ_F: order p − 1 and p − 2; weakened PML (α0 → pml_factor·α0); half the nodes on a spline curve.
    Returns: [(label, category, setting dict)], category ∈ {"p", "pml", "geo"}."""
    L = [(f"p-{m}", "p", dict(base, p=base["p"] - m)) for m in orders]
    L.append(("pml", "pml", dict(base, alpha0=pml_factor * base["alpha0"])))
    if geometry["kind"] == "fourier":
        L.append(("spl/2", "geo", dict(base, nspl_factor=0.5)))
    return L


def memory_estimate(ndof):
    """FEM peak-memory estimate (GB) from the number of degrees of freedom. Returns: (lower, upper).
    lower: 2.4 GB / M DOFs (linear). upper: empirical batch model 0.15 + 2.2e-6·DOFs·(1 + 0.15·log2⁺(DOFs/5e5))."""
    lower = 2.4e-6 * ndof
    upper = 0.15 + 2.2e-6 * ndof * (1 + 0.15 * max(0.0, np.log2(ndof / 5e5)))
    return float(lower), float(upper)


def fourier_r(th, ac, bs):
    r = np.ones_like(th)
    for i, (a_, b_) in enumerate(zip(ac, bs)):
        r += a_ * np.cos((i + 1) * th) + b_ * np.sin((i + 1) * th)
    return r


def boundary_curve(geometry, a, t):
    """Corner-free scatterer boundary from the case definition (not from the mesh or the spline), at parameter t (n,).
    Returns: X, Y, speed |x'(t)|, radius of curvature R = 1/|κ| (all in λ; R is a large number at an inflection point). None for a polygon.
      circle  x = a e^{jt}:  speed = R = a
      ellipse x = (a cos t, b sin t):  speed = sqrt(a² sin² t + b² cos² t),  R = speed³ / (a b)
      fourier z = s (r e^{jt} − center):  speed = s sqrt(r² + r'²),  κ = (r² + 2 r'² − r r'') / [s (r² + r'²)^{3/2}]"""
    kind = geometry["kind"]
    t = np.asarray(t, float)
    if kind == "circle":
        return a * np.cos(t), a * np.sin(t), np.full(t.shape, float(a)), np.full(t.shape, float(a))
    if kind == "ellipse":
        b = a * float(geometry["b_a"])
        hz = np.sqrt(a * a * np.sin(t) ** 2 + b * b * np.cos(t) ** 2)
        return a * np.cos(t), b * np.sin(t), hz, hz ** 3 / (a * b)
    if kind == "fourier":
        ac = np.asarray(geometry["ac"], float); bs = np.asarray(geometry.get("bs", np.zeros_like(ac)), float)
        cx, cy = geometry.get("center", (0.0, 0.0)); s_ = a * float(geometry.get("scale", 1.0))
        r = np.ones_like(t); r1 = np.zeros_like(t); r2 = np.zeros_like(t)
        for i, (a_, b_) in enumerate(zip(ac, bs)):
            m = i + 1
            c, sn = np.cos(m * t), np.sin(m * t)
            r += a_ * c + b_ * sn; r1 += m * (-a_ * sn + b_ * c); r2 += -m * m * (a_ * c + b_ * sn)
        g2 = r * r + r1 * r1
        curv = np.abs(r * r + 2 * r1 * r1 - r * r2) / (s_ * g2 ** 1.5)
        return s_ * (r * np.cos(t) - cx), s_ * (r * np.sin(t) - cy), s_ * np.sqrt(g2), 1.0 / np.maximum(curv, 1e-300)
    return None


def boundary_distances(geometry, a, z0, n=20000):
    """Smallest and largest distance (λ) from point z0 to the scatterer boundary. The boundary is sampled from the case definition (not from the mesh)."""
    kind = geometry["kind"]
    th = 2 * np.pi * np.arange(n) / n
    if kind == "circle":
        X, Y = a * np.cos(th), a * np.sin(th)
    elif kind == "ellipse":
        X, Y = a * np.cos(th), a * float(geometry["b_a"]) * np.sin(th)
    elif kind == "polygon":
        V = a * np.asarray(geometry["vertices"], float)
        u = (np.arange(max(8, n // len(V))) / max(8, n // len(V)))[:, None]
        P = np.concatenate([V[i][None] + u * (V[(i + 1) % len(V)] - V[i])[None] for i in range(len(V))])
        X, Y = P[:, 0], P[:, 1]
    elif kind == "fourier":
        ac = np.asarray(geometry["ac"], float); bs = np.asarray(geometry.get("bs", np.zeros_like(ac)), float)
        cx, cy = geometry.get("center", (0.0, 0.0)); s_ = a * float(geometry.get("scale", 1.0))
        r = fourier_r(th, ac, bs)
        X, Y = s_ * (r * np.cos(th) - cx), s_ * (r * np.sin(th) - cy)
    else:
        raise ValueError(kind)
    d = np.hypot(X - z0[0], Y - z0[1])
    return float(d.min()), float(d.max())


def hankel2_cf(nu, z, zmin, zmax, tol=1e-14, n_upper=400):
    """NGSolve coefficient function for H_ν^(2)(z) (NGSolve has no Bessel/Hankel). z: real CF, zmin ≤ z ≤ zmax.
    H_ν^(2)(z) = sqrt(2/(πz)) · exp(−j(z − νπ/2 − π/4)) · Q_ν(t),  t = 1/z;  Q_ν is built by Chebyshev interpolation on [1/zmax, 1/zmin]
    (scipy `hankel2e` at the nodes) and evaluated in CF arithmetic as Σ c_m cos(m·acos s). The degree is raised until the largest
    relative fit error at 4 000 test points is ≤ tol. Returns: (CF, measured fit error, degree)."""
    import ngsolve as ng
    from scipy.special import hankel2e
    from numpy.polynomial import chebyshev as C
    t0, t1 = 1.0 / zmax, 1.0 / zmin
    phase = complex(np.exp(1j * (nu * np.pi / 2 + np.pi / 4)))

    def Q(t):
        zz = 1.0 / t
        return hankel2e(nu, zz) * np.sqrt(np.pi * zz / 2) / phase

    ts = t0 + (t1 - t0) * (0.5 - 0.5 * np.cos(np.pi * (np.arange(4000) + 0.5) / 4000))
    Qs = Q(ts)
    n = 16
    while True:
        nd = np.cos(np.pi * (np.arange(n + 1) + 0.5) / (n + 1))
        qd = Q(0.5 * (t0 + t1) + 0.5 * (t1 - t0) * nd)
        c = C.chebfit(nd, qd.real, n) + 1j * C.chebfit(nd, qd.imag, n)
        error = float(np.max(np.abs(C.chebval((2 * ts - (t0 + t1)) / (t1 - t0), c) - Qs) / np.abs(Qs)))
        if error <= tol or n >= n_upper:
            break
        n = int(n * 1.5)
    # CF tree: Σ c_m cos(m·acos s). The Clenshaw recursion is not used: NGSolve does not cache common subexpressions, so
    # the tree b_k = c_k + 2 s b_{k+1} − b_{k+2} grows exponentially with the degree (minutes at degree 36). This form is linear in the degree.
    # The caller passes zmin, zmax with a 10% margin: s does not touch the ends (±1), so the loss of precision of acos at the ends does not enter.
    sv = (2.0 / z - (t0 + t1)) / (t1 - t0)
    angle = ng.acos(sv)
    q = ng.CF(complex(c[0]))
    for kk in range(1, n + 1):
        q = q + complex(c[kk]) * ng.cos(kk * angle)
    return ng.sqrt(2 / (np.pi * z)) * ng.exp(-1j * z) * phase * q, error, n


def _scat_face(geometry, a, nspl=None, nspl_factor=1.0, curve_spl=None):
    """OCC face of the scatterer. Returns: (face, vertex array (M, 2) or None, info dict).
    curve_spl (Fourier): number of spline nodes such that the node spacing (arc length) is ≤ R / curve_spl everywhere (R: local radius of curvature). The nodes are
    equally spaced in θ: nspl ≥ 2π · curve_spl · max_θ(speed / R). Position error of the cubic spline ∝ (Δs / R)⁴. Largest measured boundary deviation (on the mesh, 24 shapes, ka = 1, 10, 50):
    ≤ 5e-9 λ at curve_spl = 48, ≤ 2e-10 λ at 96. The node count has no cost (mesh time + 0.02 s).
    None: old rule (only ka and the highest harmonic); at a notch with R = 0.02λ the node spacing reached R / 4 (error ≈ 6e-7 λ, measured)."""
    import netgen.occ as occ
    kind = geometry["kind"]
    info = {}
    if kind == "circle":
        return occ.WorkPlane().Circle(0, 0, a).Face(), None, info
    if kind == "ellipse":
        return occ.WorkPlane().Ellipse(a, a * float(geometry["b_a"])).Face(), None, info
    if kind == "polygon":
        V = a * np.asarray(geometry["vertices"], float)
        wp = occ.WorkPlane().MoveTo(float(V[0, 0]), float(V[0, 1]))
        for i in range(1, len(V)):
            wp = wp.LineTo(float(V[i, 0]), float(V[i, 1]))
        return wp.Close().Face(), V, info
    if kind == "fourier":
        ac = np.asarray(geometry["ac"], float); bs = np.asarray(geometry.get("bs", np.zeros_like(ac)), float)
        cx, cy = geometry.get("center", (0.0, 0.0)); s = a * float(geometry.get("scale", 1.0))
        if nspl is None:
            mmax = max(1, int(np.max(np.nonzero((ac != 0) | (bs != 0))[0]) + 1)) if np.any((ac != 0) | (bs != 0)) else 1
            nspl = int(max(600, 60 * K * a) * max(1.0, mmax / 5.0))
            if curve_spl:
                _, _, hz, R = boundary_curve(geometry, a, 2 * np.pi * np.arange(20000) / 20000)
                nspl = max(nspl, int(np.ceil(2 * np.pi * float(curve_spl) * np.max(hz / R))))
        nspl = int(max(16, round(nspl * nspl_factor)))
        th = 2 * np.pi * np.arange(nspl) / nspl
        r = fourier_r(th, ac, bs)
        X = s * (r * np.cos(th) - cx); Y = s * (r * np.sin(th) - cy)
        pts = [occ.Pnt(float(X[i]), float(Y[i]), 0.0) for i in range(nspl)]
        ed = occ.SplineInterpolation(pts, periodic=True, tol=1e-12)        # periodic cubic spline interpolation
        info["nspl"] = nspl
        return occ.Face(occ.Wire([ed])), None, info
    raise ValueError(kind)


def curvature_constraints(geometry, a, h_edge, curve_elem, n0=20000, samples=4.0):
    """Local mesh-size constraints on a curved scatterer boundary: h(x) = min(h_edge, R(x) / curve_elem), R: local radius of curvature (`boundary_curve`).
    Returns: (X, Y, H) constraint points (only where h(x) < h_edge; spacing along the arc ≈ h(x) / samples), or None if no constraint is needed.
    The points are passed to netgen's local mesh-size function with `MeshingParameters.RestrictH`; away from them the mesh size grows with netgen's grading
    (grading 0.3): the fine region is only the neighbourhood of high curvature."""
    t = 2 * np.pi * np.arange(n0) / n0
    eg = boundary_curve(geometry, a, t)
    if eg is None:
        return None
    _, _, hz, R = eg
    hl = np.minimum(h_edge, R / float(curve_elem))
    if not np.any(hl < h_edge):
        return None
    dens = samples * hz / hl                                           # point density per unit t
    cum = np.concatenate([[0.0], np.cumsum(dens) * (2 * np.pi / n0)])
    m = int(np.ceil(cum[-1]))
    tq = np.interp((np.arange(m) + 0.5) * cum[-1] / m, cum, np.r_[t, 2 * np.pi])
    Xq, Yq, _, Rq = boundary_curve(geometry, a, tq)
    hq = np.minimum(h_edge, Rq / float(curve_elem))
    select = hq < h_edge
    return Xq[select], Yq[select], hq[select]


def ag_build(geometry, a, d_air, d_pml, h, h_pml, hp_sev=0, hp_factor=0.125, h_scat=None, nspl=None, nspl_factor=1.0, curve_elem=None, curve_spl=None):
    """Mesh: scatterer + air ring + PML ring. curve_elem: minimum boundary elements per local radius of curvature on a curved scatterer boundary (`curvature_constraints`);
    curve_spl: nodes per radius in the Fourier spline (`_scat_face`). When both are None, and for polygons, the mesh is built the OLD way (same call)."""
    import ngsolve as ng
    import netgen.occ as occ
    Ri, Ro = a + d_air, a + d_air + d_pml
    scat, V, info = _scat_face(geometry, a, nspl, nspl_factor, curve_spl)
    scat.edges.name = "scat"
    if h_scat:
        scat.edges.maxh = h_scat
    inner = occ.WorkPlane().Circle(0, 0, Ri).Face()
    air = inner - scat
    air.faces.name = "air"; air.faces.maxh = h
    pml = occ.WorkPlane().Circle(0, 0, Ro).Face() - inner
    pml.faces.name = "pml"; pml.faces.maxh = h_pml
    shape = occ.Glue([air, pml])
    for e in shape.edges:
        if abs(e.mass - 2 * np.pi * Ro) < 1e-6 * Ro:
            e.name = "outer"
        elif abs(e.mass - 2 * np.pi * Ri) < 1e-6 * Ri and e.name != "scat":
            e.name = "ara"
    nk = 0
    if V is not None and hp_sev > 0:
        for v in shape.vertices:
            if np.min(np.hypot(v.p.x - V[:, 0], v.p.y - V[:, 1])) < 1e-9 * a:
                v.hpref = 1; nk += 1
        assert nk >= len(V), (nk, len(V))
    t0 = time.time()
    cons = curvature_constraints(geometry, a, float(h_scat) if h_scat else float(h), curve_elem) if (curve_elem and V is None) else None
    if cons is None:
        mesh = ng.Mesh(occ.OCCGeometry(shape, dim=2).GenerateMesh(maxh=max(h, h_pml)))
    else:
        from netgen.meshing import MeshingParameters
        mp = MeshingParameters(maxh=max(h, h_pml))
        for x_, y_, h_ in zip(*cons):
            mp.RestrictH(x=float(x_), y=float(y_), z=0.0, h=float(h_))
        mesh = ng.Mesh(occ.OCCGeometry(shape, dim=2).GenerateMesh(mp=mp))
        info.update(curve_constraint=int(len(cons[2])), curve_h_min=float(np.min(cons[2])))
    if V is not None and hp_sev > 0:
        mesh.RefineHP(hp_sev, hp_factor)
    info.update(corner_count=0 if V is None else len(V), hp_corner=nk)
    return mesh, Ri, Ro, time.time() - t0, info


def _peak_GB():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)


class FemPML:
    """Mesh + space + factorization for one (geometry, ka, polarization, setting); `solve` solves many incidence angles with the same factorization."""

    def __init__(self, geometry, ka, pol, h=0.3, p=10, d_air=0.75, d_pml=1.0, alpha0=2.5, h_pml=None, hp_sev=0, hp_factor=0.125, h_scat=None,
                 solver="sparsecholesky", dense=True, bonus=4, nthreads=4, R0=None, nspl=None, nspl_factor=1.0, dry=False, curve_elem=None, curve_spl=None):
        import ngsolve as ng
        from ngsolve import CF
        ng.SetNumThreads(int(nthreads))
        self.ng = ng
        self.pol, self.ka, self.a = pol, float(ka), float(ka) / K
        self.geometry = geometry
        self.dense, self.bonus = bool(dense), bonus
        a = self.a
        if h_pml is None:
            h_pml = h / np.sqrt(1 + alpha0 ** 2) * 1.5
        self.t_start = time.time()
        self.mesh, self.Ri, self.Ro, t_ag, info = ag_build(geometry, a, d_air, d_pml, h, h_pml, hp_sev, hp_factor, h_scat, nspl, nspl_factor, curve_elem, curve_spl)
        if curve_elem or curve_spl:                                    # present only in the setting of corner-free shapes (`base_setting`); the polygon record is unchanged
            info.update(curve_elem=curve_elem, curve_spl=curve_spl)
        mesh = self.mesh
        mesh.Curve(p)
        self.record = dict(kind=geometry["kind"], ka=float(ka), pol=pol, h=h, p=p, d_air=d_air, d_pml=d_pml, alpha0=alpha0, h_pml=h_pml, hp_sev=hp_sev,
                          hp_factor=hp_factor, solver=solver, dense=bool(dense), nthreads=nthreads, n_elements=int(mesh.ne), t_ag=t_ag, **info)
        # geometry diagnostic (compared with the closed-form values on the Nystrom side): perimeter and area
        self.record["perimeter_fem"] = float(ng.Integrate(CF(1.0), mesh, ng.BND, definedon=mesh.Boundaries("scat"), order=2 * p + 4))
        area_air = float(ng.Integrate(CF(1.0), mesh, ng.VOL, definedon=mesh.Materials("air"), order=2 * p + 4))
        self.record["area_fem"] = float(np.pi * self.Ri ** 2 - area_air)
        mesh.SetPML(ng.pml.Radial(origin=(0, 0), rad=self.Ri, alpha=-1j * alpha0), "pml")
        self.fes = ng.H1(mesh, order=p, complex=True, dirichlet="scat|outer" if pol == "TM" else "outer")
        fes = self.fes
        self.record["ndof"] = int(fes.ndof)
        self.record["n_free_dofs"] = int(sum(fes.FreeDofs(bool(dense))))
        self.record["memory_estimate_GB"] = list(memory_estimate(fes.ndof))
        self.R0 = a + 0.625 if R0 is None else R0
        if dry:
            mesh.UnSetPML("pml")
            return
        u, v = fes.TnT()
        dx = ng.dx(bonus_intorder=bonus)
        self.A = ng.BilinearForm(fes, symmetric=True, condense=bool(dense))
        self.A += (ng.grad(u) * ng.grad(v) - K ** 2 * u * v) * dx
        if pol == "TE":
            nu = ng.specialcf.normal(2)
            bnd = mesh.Boundaries("scat")
            from ngsolve import x, y
            s1 = ng.Integrate(nu[0] * x + nu[1] * y, mesh, ng.BND, definedon=bnd, order=2 * p + 4)
            s2 = ng.Integrate(ng.IfPos(nu[0] * x + nu[1] * y, 1.0, -1.0), mesh, ng.BND, definedon=bnd)
            L0 = ng.Integrate(CF(1.0), mesh, ng.BND, definedon=bnd)
            # normal direction: ∮ ν·x ds = ±2·area (divergence theorem; valid for every shape). The sign selects the normal pointing into the scatterer.
            self.sg = -1.0 if s1.real > 0 else 1.0
            self.record["normal_single_sign"] = bool(abs(abs(s2) - L0) < 1e-10 * L0)        # expected only for shapes star-shaped with respect to the origin
            self.record["normal_area_ratio"] = float(abs(s1.real) / (2 * self.record["area_fem"]))   # must be 1 (consistent orientation)
        self.gfu = ng.GridFunction(fes)
        t1 = time.time()
        with ng.TaskManager():
            self.A.Assemble()
            t2 = time.time()
            self.inv = self.A.mat.Inverse(fes.FreeDofs(bool(dense)), inverse=solver)
            t3 = time.time()
        mesh.UnSetPML("pml")
        self.record.update(t_build=t2 - t1, t_factor=t3 - t2, peak_GB_factor=_peak_GB())
        # far-field circle
        M = int(2 ** np.ceil(np.log2(8 * (K * self.R0 + 40))))
        th = 2 * np.pi * np.arange(M) / M
        self._circle = mesh(self.R0 * np.cos(th), self.R0 * np.sin(th))
        self._M = M
        n = np.fft.fftfreq(M, 1.0 / M).astype(int)
        nmax = int(K * self.R0 + 40)
        self._select = np.abs(n) <= nmax
        self._n = n
        self._Hn = hankel2(n[self._select], K * self.R0)
        self.record.update(R0=self.R0, M_circle=M, nmax=nmax)

    def _single(self, phi0):
        """Plane wave: u_s = −u_i in TM, ∂u_s/∂n = −∂u_i/∂n in TE (on the boundary)."""
        ng = self.ng
        from ngsolve import x, y, exp
        c0, s0 = float(np.cos(phi0)), float(np.sin(phi0))
        ui = exp(1j * K * (c0 * x + s0 * y))
        if self.pol == "TE":
            nu = ng.specialcf.normal(2)
            self._solve_data(None, -1j * K * self.sg * (c0 * nu[0] + s0 * nu[1]) * ui)
        else:
            self._solve_data(-ui, None)

    def _solve_data(self, dirichlet, neumann):
        """Solve with boundary data: u_s = dirichlet in TM (on the boundary), ∂u_s/∂n_air = neumann in TE (n_air: outward normal of the air region)."""
        ng = self.ng
        mesh, fes, A, gfu = self.mesh, self.fes, self.A, self.gfu
        F = ng.LinearForm(fes)
        if self.pol == "TE":
            F += neumann * fes.TestFunction() * ng.ds("scat", bonus_intorder=self.bonus + 4)
        with ng.TaskManager():
            F.Assemble()
            gfu.vec[:] = 0.0
            if self.pol == "TM":
                gfu.Set(dirichlet, ng.BND, definedon=mesh.Boundaries("scat"))
            r = F.vec.CreateVector()
            r.data = F.vec - A.mat * gfu.vec
            if self.dense:
                r.data += A.harmonic_extension_trans * r
            gfu.vec.data += self.inv * r
            if self.dense:
                gfu.vec.data += A.harmonic_extension * gfu.vec
                gfu.vec.data += A.inner_solve * r

    def boundary_points(self, X, Y, NX, NY, shifts=(1e-9, 1e-7, 1e-5)):
        """Mesh points of points on the scatterer boundary (measurement points given by the caller). The point itself is searched first; a point not found
        (round-off at a corner or on a curved edge) is searched again after a shift of 1e-9λ, 1e-7λ, 1e-5λ along the given outward normal (NX, NY: from scatterer to air).
        Returns: (mesh points, found mask, applied shift (λ))."""
        X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
        NX = np.asarray(NX, float).ravel(); NY = np.asarray(NY, float).ravel()
        pts = self.mesh(X, Y)
        shift = np.zeros(len(X))
        for d in shifts:
            poor = np.nonzero(pts["nr"] < 0)[0]
            if len(poor) == 0:
                break
            pts[poor] = self.mesh(X[poor] + d * NX[poor], Y[poor] + d * NY[poor])
            shift[poor] = d
        return pts, pts["nr"] >= 0, shift

    def solve(self, phi0, phi=None, near=None, boundary=None):
        """phi0: incidence angles (m,). Returns: dict(F (n_phi × m), us_near (point × m), queue (m,), t_solve, peak_GB).
        boundary = (X, Y, NX, NY): points on the scatterer boundary and their outward normals (from scatterer to air). Added to the result: `boundary` (point × m; TE: trace
        of the scattered field u_s, TM: ∂u_s/∂n = ∇u_s·(NX, NY)), `boundary_found` (mask), `boundary_shift`. The value is NaN at a point not found.
        (Cross comparison of the surface current with the second solver; the TM derivative is weak near corners.)"""
        phi0 = np.atleast_1d(np.asarray(phi0, float))
        t0 = time.time()
        out = dict(queue=[])
        if boundary is not None:
            try:
                spts, s_good, s_shift = self.boundary_points(*boundary)
                snx = np.asarray(boundary[2], float).ravel()[s_good]; sny = np.asarray(boundary[3], float).ravel()[s_good]
                out["boundary"] = np.full((len(s_good), len(phi0)), np.nan + 0j)
                out["boundary_found"] = s_good; out["boundary_shift"] = s_shift
            except Exception as e:                                 # a point-search error does not abort the FEM run; the current comparison is skipped
                out["boundary_error"] = repr(e)[:200]
                boundary = None
        if phi is not None:
            phi = np.asarray(phi, float)
            En = np.exp(1j * np.outer(phi, self._n[self._select])) * ((1j) ** (self._n[self._select] % 4))[None, :]
            out["F"] = np.zeros((len(phi), len(phi0)), complex)
        if near is not None:
            ypts = self.mesh(np.asarray(near[0], float).ravel(), np.asarray(near[1], float).ravel())
            out["us_near"] = np.zeros((len(ypts), len(phi0)), complex)
        for j, f0 in enumerate(phi0):
            self._single(float(f0))
            tips = np.asarray(self.gfu(self._circle)).ravel()
            b = np.fft.fft(tips) / self._M
            an = b[self._select] / self._Hn
            out["queue"].append(float(np.max(np.abs(b[~self._select])) / np.max(np.abs(b))))
            if phi is not None:
                out["F"][:, j] = En @ an
            if near is not None:
                out["us_near"][:, j] = np.asarray(self.gfu(ypts)).ravel()
            if boundary is not None:
                try:
                    if self.pol == "TE":
                        out["boundary"][s_good, j] = np.asarray(self.gfu(spts[s_good])).ravel()
                    else:
                        gv = np.asarray(self.ng.grad(self.gfu)(spts[s_good])).reshape(-1, 2)
                        out["boundary"][s_good, j] = gv[:, 0] * snx + gv[:, 1] * sny
                except Exception as e:
                    out["boundary_error"] = repr(e)[:200]
                    out["boundary"] = None
                    boundary = None
        out["t_solve"] = time.time() - t0
        out["peak_GB"] = _peak_GB()
        out["t_total"] = time.time() - self.t_start
        return out


    def solve_source(self, z0, phi=None, near=None, tol=1e-14):
        """Manufactured solution: the field of a line source at a point z0 INSIDE the scatterer, v = H0^(2)(k|x − z0|),
        satisfies the Helmholtz equation and the radiation condition exactly outside. The boundary data come from v (TM: u_s = v; TE: ∂u_s/∂n = ∂v/∂n);
        the exact FEM answer is v itself: far field f(φ) = exp[jk(x0 cos φ + y0 sin φ)], near field H0^(2)(k|x − z0|).
        Contains NO corner singularity (v is smooth at the corners): it measures PML, pollution, geometry and the far-field transform, not corner resolution.
        Returns: dict(F, F_exact, us_near, us_exact, eps_far, eps_near, hankel_fit, hankel_deg)."""
        ng = self.ng
        from ngsolve import x, y
        x0, y0 = float(z0[0]), float(z0[1])
        dmin, dmax = boundary_distances(self.geometry, self.a, (x0, y0))
        r = ng.sqrt((x - x0) * (x - x0) + (y - y0) * (y - y0))
        zmin, zmax = 0.9 * K * dmin, 1.1 * K * dmax
        out = dict(source=[x0, y0], source_boundary_lambda=[dmin, dmax])
        if self.pol == "TM":
            h0, error, n = hankel2_cf(0, K * r, zmin, zmax, tol)
            self._solve_data(h0, None)
        else:
            h1, error, n = hankel2_cf(1, K * r, zmin, zmax, tol)
            nu = ng.specialcf.normal(2)
            self._solve_data(None, self.sg * (-K) * h1 * ((x - x0) * nu[0] + (y - y0) * nu[1]) / r)
        out.update(hankel_fit=error, hankel_deg=n)
        tips = np.asarray(self.gfu(self._circle)).ravel()
        bq = np.fft.fft(tips) / self._M
        an = bq[self._select] / self._Hn
        if phi is not None:
            phi = np.asarray(phi, float)
            En = np.exp(1j * np.outer(phi, self._n[self._select])) * ((1j) ** (self._n[self._select] % 4))[None, :]
            out["F"] = En @ an
            out["F_exact"] = np.exp(1j * K * (x0 * np.cos(phi) + y0 * np.sin(phi)))
            out["eps_far"] = float(np.linalg.norm(out["F"] - out["F_exact"]) / np.linalg.norm(out["F_exact"]))
        if near is not None:
            X = np.asarray(near[0], float).ravel(); Y = np.asarray(near[1], float).ravel()
            out["us_near"] = np.asarray(self.gfu(self.mesh(X, Y))).ravel()
            out["us_exact"] = hankel2(0, K * np.hypot(X - x0, Y - y0))
            out["eps_near"] = float(np.linalg.norm(out["us_near"] - out["us_exact"]) / np.linalg.norm(out["us_exact"]))
        return out


def fem_run(geometry, ka, pol, phi0, phi, near=None, setting=None, nthreads=4, dry=False, boundary=None):
    """Single FEM run (base or given setting). Returns: record dict + F, us_near (+ boundary, boundary_found, boundary_shift)."""
    setting = dict(base_setting(geometry, ka) if setting is None else setting)
    fem = FemPML(geometry, ka, pol, nthreads=nthreads, dry=dry, **setting)
    if dry:
        return dict(fem.record)
    o = fem.solve(phi0, phi=phi, near=near, boundary=boundary)
    record = dict(fem.record)
    record.update(queue=float(np.max(o["queue"])), t_solve=o["t_solve"], t_total=o["t_total"], peak_GB=o["peak_GB"], n_phi0=int(len(np.atleast_1d(phi0))))
    record["F"] = o.get("F"); record["us_near"] = o.get("us_near")
    for a in ("boundary", "boundary_found", "boundary_shift", "boundary_error"):
        record[a] = o.get(a)
    return record
