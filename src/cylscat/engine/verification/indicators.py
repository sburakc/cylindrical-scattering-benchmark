"""Consistency indicators and helpers: full far-field matrix, optical theorem, S unitarity, reciprocity,
band tail, interior-field zero (interior curve + corner tip), multi-column near field. The indicators are GATES, not error measures.

Far-field matrix: F[i, j] = f(φ_i; φ0_j), φ and φ0 on the same grid (φ_i = 2π i / M0), M0 even.
S matrix: S = I + (2/M0) A, A[i, j] = f(φ_i + π; φ0_j)  (u_s ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f;  from the far-field expansion of the incident plane wave).
"""
import numpy as np
from scipy.special import j0, y0, j1, y1


# ============================================================ far-field matrix
def M0_band(ka):
    """Band-limited sample count: M0 = 2⌈ka + 12 ka^{1/3} + 25⌉ + 2 (even)."""
    return 2 * int(np.ceil(ka + 12 * ka ** (1 / 3) + 25)) + 2


def far_matrix(ny, pol, M0):
    """All incidence angles with a single LU. Returns: F (M0×M0), phi (M0), dens (N×M0)."""
    assert M0 % 2 == 0
    phi = 2 * np.pi * np.arange(M0) / M0
    dens = ny.solve(pol, phi)
    return ny.far(pol, dens, phi), phi, dens


def optical_matrix(F):
    """Optical-theorem residual for each φ0 column, |∫|f|² dφ + 2π Re f(φ0 + π)| / ∫|f|² dφ. Returns: (M0,) array."""
    M0 = F.shape[0]
    j = np.arange(M0)
    I = 2 * np.pi * np.mean(np.abs(F) ** 2, axis=0)
    fw = F[(j + M0 // 2) % M0, j]
    return np.abs(I + 2 * np.pi * fw.real) / I


def s_unitarity(F):
    """‖S^H S − I‖₂,  S = I + (2/M0) A,  A[i, j] = F[i + M0/2, j]."""
    M0 = F.shape[0]
    S = np.eye(M0) + (2.0 / M0) * np.roll(F, -M0 // 2, axis=0)
    return float(np.linalg.norm(S.conj().T @ S - np.eye(M0), 2))


def reciprocity(F):
    """‖F − F^T‖_F / ‖F‖_F  (f(φ; φ0) = f(φ0; φ))."""
    return float(np.linalg.norm(F - F.T) / np.linalg.norm(F))


def band_tail(F, ratio=0.45):
    """Relative size (Frobenius) of the harmonics |n| > ratio·M0 (in the φ or φ0 direction)."""
    M0 = F.shape[0]
    C = np.fft.fft2(F) / M0 ** 2
    n = np.abs(np.fft.fftfreq(M0, 1.0 / M0))
    outer = (n[:, None] > ratio * M0) | (n[None, :] > ratio * M0)
    return float(np.linalg.norm(C[outer]) / np.linalg.norm(C))


def _trig_E(phi_new, M0):
    n = np.fft.fftfreq(M0, 1.0 / M0)
    E = np.exp(1j * np.outer(np.atleast_1d(phi_new), n))
    E[:, M0 // 2] = np.cos(0.5 * M0 * np.atleast_1d(phi_new))        # Nyquist mode as a cosine
    return E


def interp(F, phi_new, phi0_new=None):
    """Trigonometric interpolation from the band-limited matrix: F(φ_new, φ0_new). If phi0_new is None, only the φ axis (columns are kept)."""
    M0 = F.shape[0]
    C = np.fft.fft(F, axis=0) / M0
    G = _trig_E(phi_new, M0) @ C
    if phi0_new is None:
        return G
    C2 = np.fft.fft(G, axis=1) / M0
    return C2 @ _trig_E(phi0_new, M0).T


# ============================================================ multi-column near field
def refine_many(ny, Dens, fold):
    """Multi-column form of `Nystrom._refine`: the density (N×m) is moved to fold×N nodes by trigonometric interpolation."""
    N = ny.N
    Dens = np.asarray(Dens)
    if Dens.ndim == 1:
        Dens = Dens[:, None]
    if fold == 1:
        return ny.geo.node(N), Dens
    Nu = N * fold
    du = ny.geo.node(Nu)
    tu = du["t"]
    G = np.fft.fft(Dens, axis=0) / N
    m = np.fft.fftfreq(N, 1.0 / N)
    t0 = ny.d["t"][0]
    n = N // 2
    Fm = G * np.exp(-1j * m * t0)[:, None]
    Fu = np.zeros((Nu, Dens.shape[1]), complex)
    Fu[:n] = Fm[:n]; Fu[-(n - 1):] = Fm[-(n - 1):]
    Fu[n] = 0.5 * G[n] * np.exp(-1j * n * t0)
    Fu[Nu - n] = 0.5 * G[n] * np.exp(1j * n * t0)
    mu = np.fft.fftfreq(Nu, 1.0 / Nu)
    return du, np.fft.ifft(Fu * np.exp(1j * mu * tu[0])[:, None], axis=0) * Nu


def fold_select(ny, d_min, margin=8.0, upper=64):
    """Density refinement factor: fine node spacing ≤ d_min / margin (d_min: smallest distance of the target points to the boundary)."""
    hmax = 2 * np.pi * float(np.max(ny.speed)) / ny.N
    return int(min(upper, max(1, np.ceil(hmax / (d_min / margin)))))


def near_many(ny, pol, Dens, X, Y, fold=4, element=4e6):
    """Scattered field u_s at target points (X, Y), density columns Dens (N×m). Returns: (point, m). TM: u_s = −S ψ; TE: u_s = D u."""
    du, yu = refine_many(ny, Dens, fold)
    xs = du["ax"] + du["ox"]; ys = du["ay"] + du["oy"]
    hu = 2 * np.pi / len(xs)
    k = ny.k
    X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
    out = np.zeros((len(X), yu.shape[1]), complex)
    segment = int(max(1, element // len(xs)))
    if pol == "TE":
        nux, nuy = du["xp"][1], -du["xp"][0]
    for i0 in range(0, len(X), segment):
        sl = slice(i0, i0 + segment)
        dx = X[sl, None] - xs[None, :]; dy = Y[sl, None] - ys[None, :]
        r = np.hypot(dx, dy); kr = k * r
        if pol == "TM":
            out[sl] = -hu * ((-0.25j * j0(kr) - 0.25 * y0(kr)) @ yu)
        else:
            gg = (nux[None, :] * dx + nuy[None, :] * dy) / r
            out[sl] = hu * ((-0.25 * k * (y1(kr) + 1j * j1(kr)) * gg) @ yu)
    return out


# ============================================================ interior points (interior-field zero)
def _distance(P, V):
    """Smallest distance of the points (n, 2) to the closed polygon boundary (vertices V)."""
    P = np.asarray(P, float); V = np.asarray(V, float)
    A = V; B = np.roll(V, -1, axis=0)
    e = B - A
    L2 = np.sum(e * e, axis=1)
    w = P[:, None, :] - A[None, :, :]
    u = np.clip(np.sum(w * e[None], axis=2) / L2[None], 0.0, 1.0)
    q = w - u[..., None] * e[None]
    return np.sqrt(np.min(np.sum(q * q, axis=2), axis=1))


def inside(P, V):
    """Even-odd rule (ray casting). P (n, 2), V (M, 2)."""
    P = np.asarray(P, float); V = np.asarray(V, float)
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    x1, y1_ = V[:, 0][None], V[:, 1][None]
    x2, y2 = np.roll(V[:, 0], -1)[None], np.roll(V[:, 1], -1)[None]
    est = ((y1_ > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1_) / np.where(y2 == y1_, 1.0, (y2 - y1_)) + x1)
    return np.sum(est, axis=1) % 2 == 1


def boundary_polygon(geo, M=720):
    """Returns the boundary of a geometry object as a polygon: the vertices for a true polygon, M samples on a smooth curve."""
    if getattr(geo, "vertices", None) is not None:
        return np.asarray(geo.vertices, float).T.copy(), True
    d = geo.node(M)
    return np.c_[d["ax"] + d["ox"], d["ay"] + d["oy"]], False


def interior_radius(V, n=60):
    """Estimate of the incircle radius (grid scan): the innermost point and its distance to the boundary."""
    lo, hi = V.min(0), V.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n + 2)[1:-1], np.linspace(lo[1], hi[1], n + 2)[1:-1])
    P = np.c_[gx.ravel(), gy.ravel()]
    P = P[inside(P, V)]
    u = _distance(P, V)
    i = int(np.argmax(u))
    return P[i], float(u[i])


def interior_curve(geo, wl, d_lambda=0.1, M=64):
    """≈ M points on a curve INSIDE the scatterer, at depth d from the boundary. d = min(d_lambda·λ, 0.3·inner radius).
    Points closer than d to the boundary (beside corners) are dropped. Returns: P (n, 2), d."""
    V, true = boundary_polygon(geo)
    _, rin = interior_radius(V)
    d = min(d_lambda * wl, 0.3 * rin)
    A = V; B = np.roll(V, -1, axis=0)
    e = B - A
    L = np.hypot(e[:, 0], e[:, 1])
    nic = np.c_[-e[:, 1], e[:, 0]] / L[:, None]                 # inward normal of a counter-clockwise polygon
    if true:
        P = []
        for i in range(len(V)):
            m = max(2, int(round(M * L[i] / L.sum())))
            u = (np.arange(m) + 0.5) / m
            P.append(A[i] + u[:, None] * e[i] + d * nic[i])
        P = np.vstack(P)
    else:
        select = np.linspace(0, len(V), M, endpoint=False).astype(int)
        P = 0.5 * (A[select] + B[select]) + d * nic[select]
    good = inside(P, V) & (_distance(P, V) >= 0.98 * d)
    return P[good], float(d)


def endpoint_set(geo, wl, de_lambda=(0.1, 0.05)):
    """Interior points on the bisector of every convex corner (interior angle < 180°), at normal distance de·λ from the edges ('near the corner tip').
    Distance from the corner ρ = de / sin(α/2); ρ is capped at 0.45 times the shorter adjacent edge. Returns: P (n, 2), smallest boundary distance."""
    if getattr(geo, "vertices", None) is None:
        return np.zeros((0, 2)), np.inf
    from ..bie.geometry import corner_info
    V = np.asarray(geo.vertices, float).T
    kb = corner_info(V)
    M = len(V)
    P = []
    for i in range(M):
        al = np.radians(kb["interior_angle_deg"][i])
        if al >= np.pi - 1e-9:
            continue
        e1 = V[(i - 1) % M] - V[i]; e2 = V[(i + 1) % M] - V[i]
        l1, l2 = np.hypot(*e1), np.hypot(*e2)
        b = e1 / l1 + e2 / l2
        b = b / np.hypot(*b)                                    # inner bisector (points inward at a convex corner)
        for de in de_lambda:
            rho = min(de * wl / np.sin(al / 2), 0.45 * min(l1, l2))
            P.append(V[i] + rho * b)
    P = np.array(P).reshape(-1, 2)
    if len(P) == 0:
        return P, np.inf
    u = _distance(P, V)
    good = inside(P, V) & (u > 0)
    return P[good], float(np.min(u[good])) if np.any(good) else np.inf


def interior_residual(ny, pol, Dens, phi0, P, d_min):
    """|u_i + u_s| at interior points (incident-wave amplitude 1). Returns: (max, rms) over all points and incidence angles.
    Without points (endpoints of a corner-free shape) the measure is NOT APPLIED: returns (None, None); the record gets `null` (not NaN; benchmark/strictjson.py)."""
    if len(P) == 0:
        return None, None
    phi0 = np.atleast_1d(phi0)
    us = near_many(ny, pol, Dens, P[:, 0], P[:, 1], fold=fold_select(ny, d_min))
    ui = np.exp(1j * ny.k * (P[:, 0][:, None] * np.cos(phi0)[None] + P[:, 1][:, None] * np.sin(phi0)[None]))
    r = np.abs(us + ui)
    return float(np.max(r)), float(np.sqrt(np.mean(r ** 2)))


def indicator_digest(ny, pol, F, dens, phi, n_interior=8):
    """All gate indicators of one Nystrom solution. The interior-field residual is measured at n_interior equally spaced incidence angles."""
    wl = 2 * np.pi / ny.k
    M0 = F.shape[0]
    select = (np.arange(n_interior) * M0) // n_interior
    Pe, d = interior_curve(ny.geo, wl)
    Pu, du = endpoint_set(ny.geo, wl)
    e_max, e_rms = interior_residual(ny, pol, dens[:, select], phi[select], Pe, d)
    u_max, u_rms = interior_residual(ny, pol, dens[:, select], phi[select], Pu, du)
    curv = ny.condition(pol)
    ot = optical_matrix(F)
    return dict(optical=float(np.max(ot)), optical_rms=float(np.sqrt(np.mean(ot ** 2))), S_unitarity=s_unitarity(F), reciprocity=reciprocity(F),
                band_tail=band_tail(F), interior_curve=e_max, interior_curve_rms=e_rms, interior_curve_d=d, interior_point_count=int(len(Pe)),
                endpoints=u_max, endpoints_rms=u_rms, endpoint_count=int(len(Pu)), tip_d_min=(None if not np.isfinite(du) else du),
                kappa=curv, kappa_eps=(None if curv is None else curv * 2.220446049250313e-16))
