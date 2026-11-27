"""2-D Nystrom / BIE solver (PEC, TM and TE), time convention e^{jωt}, outgoing wave H^(2).

Method (Colton & Kress; Martensen–Kussmaul logarithmic splitting + trigonometric (trapezoidal) quadrature):
  G(x,y) = (1/(4j)) H0^(2)(k|x−y|),  (∇² + k²)G = −δ.
  Incidence: u_i = exp[jk(x cos φ0 + y sin φ0)]  (φ0 = direction the wave COMES FROM; equivalently u_i = exp[jkρ cos(φ−φ0)]).
  TM (E_z, Dirichlet), direct CFIE:  (½I + K' + jη S) ψ = ∂_n u_i + jη u_i,   ψ = ∂u/∂n (total),  u_s = −S ψ.
  TE (H_z, Neumann),  direct CFIE:  (½I − D) u + (j/η) T u = u_i − (j/η) ∂_n u_i,  u_s = D u.
  η = k.  T hypersingular operator: Maue identity + Kress's cotangent quadrature.
Weighted form: in TM the unknown is ψ^w = ψ|x'(t)|; rows are multiplied by |x'(t_i)| (all entries stay finite even where |x'| → 0 at a corner).
Cornered obstacle: same code; the parametrization is Kress's sigmoid grading (x(t) C^p smooth, x' = 0 at the corner). The nodes are shifted
(t_i = (i+½)h), so no node falls on a corner. Near a corner, difference vectors are computed as "anchor + relative position" (no round-off).

Far-field definition:  u_s(ρ,φ) ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).

The exact circle series is in `engine/exact/circle.py`, not in this module
(independence rule: the reference solution does not live in a solver module).
"""
import numpy as np
from scipy.special import j0, y0, j1, y1
from scipy.linalg import lu_factor, lu_solve

EULER = 0.57721566490153286


# ============================================================ geometries
class CircleCurve:
    name = "circle"

    def __init__(self, a=1.0):
        self.a = a
        self.vertices = None

    def node(self, N):
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        a = self.a
        c, s = np.cos(t), np.sin(t)
        z = np.zeros(N)
        return dict(t=t, ax=z, ay=z, ox=a * c, oy=a * s, xp=np.array([-a * s, a * c]), xpp=np.array([-a * c, -a * s]),
                    xppp=np.array([a * s, -a * c]))


class Star:
    """r(t) = a (1 + eps cos(m t)) / (1 + eps); circumradius a."""
    name = "star"

    def __init__(self, a=1.0, eps=0.3, m=5):
        self.a, self.eps, self.m = a, eps, m
        self.vertices = None

    def node(self, N):
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        a, e, m = self.a / (1 + self.eps), self.eps, self.m
        r = a * (1 + e * np.cos(m * t))
        r1 = -a * e * m * np.sin(m * t)
        r2 = -a * e * m * m * np.cos(m * t)
        r3 = a * e * m ** 3 * np.sin(m * t)
        E = np.exp(1j * t)
        z0 = r * E
        z1 = (r1 + 1j * r) * E
        z2 = (r2 + 2j * r1 - r) * E
        z3 = (r3 + 3j * r2 - 3 * r1 - 1j * r) * E
        z = np.zeros(N)
        return dict(t=t, ax=z, ay=z, ox=z0.real, oy=z0.imag, xp=np.array([z1.real, z1.imag]), xpp=np.array([z2.real, z2.imag]),
                    xppp=np.array([z3.real, z3.imag]))

    def point(self, t):
        a, e, m = self.a / (1 + self.eps), self.eps, self.m
        r = a * (1 + e * np.cos(m * t))
        return r * np.cos(t), r * np.sin(t)


def kress_w(s, p):
    """Kress sigmoid: w(s)/(2π) and its derivatives (with respect to s), s ∈ (0, 2π).  Returns: f0 = w/2π, g0 = 1 − w/2π, w1, w2, w3 (derivatives of w)."""
    c3 = 1.0 / p - 0.5

    def v_(sg):   # v(s) = σ[(3/2 − 2/p) + 3 c3 σ − c3 σ²], σ = s/π  (no cancellation as s → 0)
        return sg * ((1.5 - 2.0 / p) + 3 * c3 * sg - c3 * sg * sg)

    sg = s / np.pi
    v = v_(sg)
    vb = v_(2.0 - sg)
    v1 = (-3 * c3 * (1 - sg) ** 2 + 1.0 / p) / np.pi
    v2 = 6 * c3 * (1 - sg) / np.pi ** 2
    v3 = -6 * c3 / np.pi ** 3 + 0 * sg
    sb = 2.0 - sg
    vb1 = -(-3 * c3 * (1 - sb) ** 2 + 1.0 / p) / np.pi
    vb2 = 6 * c3 * (1 - sb) / np.pi ** 2
    vb3 = 6 * c3 / np.pi ** 3 + 0 * sg
    lq = p * (np.log(vb) - np.log(v))            # ln q, q = (vb/v)^p
    g = p * (vb1 / vb - v1 / v)
    g1 = p * (vb2 / vb - (vb1 / vb) ** 2 - v2 / v + (v1 / v) ** 2)
    g2 = p * (vb3 / vb - 3 * vb1 * vb2 / vb ** 2 + 2 * (vb1 / vb) ** 3 - v3 / v + 3 * v1 * v2 / v ** 2 - 2 * (v1 / v) ** 3)
    # w = 2π/(1+q);  overflow-free: f0 = 1/(1+q) = expit(−lq), g0 = q/(1+q) = expit(lq)
    f0 = 1.0 / (1.0 + np.exp(np.clip(lq, -700, 700)))
    g0 = 1.0 / (1.0 + np.exp(np.clip(-lq, -700, 700)))
    # forms q^n/(1+q)^m via f0, g0:  q/(1+q)^2 = f0 g0,  q^2/(1+q)^3 = f0 g0^2,  q^3/(1+q)^4 = f0 g0^3
    q1_ = g                                       # q'/q
    q2_ = g * g + g1                              # q''/q
    q3_ = g ** 3 + 3 * g * g1 + g2                # q'''/q
    w1 = -2 * np.pi * (q1_ * f0 * g0)
    w2 = -2 * np.pi * (q2_ * f0 * g0 - 2 * q1_ ** 2 * f0 * g0 ** 2)
    w3 = -2 * np.pi * (q3_ * f0 * g0 - 6 * q1_ * q2_ * f0 * g0 ** 2 + 6 * q1_ ** 3 * f0 * g0 ** 3)
    return f0, g0, w1, w2, w3


class RegularPolygon:
    """Regular M-gon (square: M = 4), circumradius a; Kress grading of order p. Vertices counter-clockwise."""
    name = "square"

    def __init__(self, a=1.0, M=4, p=8, phase=None):
        self.a, self.M, self.p = a, M, p
        if phase is None:
            phase = np.pi / M        # square: vertices at 45°, 135°, ... (edges parallel to the axes)
        th = phase + 2 * np.pi * np.arange(M) / M
        self.vertices = np.array([a * np.cos(th), a * np.sin(th)])   # (2, M)

    def node(self, N):
        M, p = self.M, self.p
        assert N % M == 0, "N must be divisible by the number of edges"
        ns = N // M
        t = (np.arange(N) + 0.5) * 2 * np.pi / N
        s = (np.arange(ns) + 0.5) * 2 * np.pi / ns            # local parameter along the edge
        f0, g0, w1, w2, w3 = kress_w(s, p)
        ax = np.zeros(N); ay = np.zeros(N); ox = np.zeros(N); oy = np.zeros(N)
        xp = np.zeros((2, N)); xpp = np.zeros((2, N)); xppp = np.zeros((2, N))
        half = s <= np.pi
        for i in range(M):
            c0 = self.vertices[:, i]; c1 = self.vertices[:, (i + 1) % M]
            e = c1 - c0
            sl = slice(i * ns, (i + 1) * ns)
            # anchor: nearest vertex; relative position with full relative precision
            ax[sl] = np.where(half, c0[0], c1[0]); ay[sl] = np.where(half, c0[1], c1[1])
            ox[sl] = np.where(half, f0 * e[0], -g0 * e[0]); oy[sl] = np.where(half, f0 * e[1], -g0 * e[1])
            fk = M / (2 * np.pi)                                # dt → ds: d/dt = M d/ds;  x = c0 + e w/(2π)
            xp[:, sl] = np.outer(e, w1 * fk)
            xpp[:, sl] = np.outer(e, w2 * fk * M)
            xppp[:, sl] = np.outer(e, w3 * fk * M * M)
        return dict(t=t, ax=ax, ay=ay, ox=ox, oy=oy, xp=xp, xpp=xpp, xppp=xppp)


# ============================================================ quadratures
def mk_weight(N):
    """R(Δ): ∫ ln(4 sin²((t−τ)/2)) f(τ) dτ ≈ Σ R(t−τ_j) f(τ_j);  Tc(Δ): (1/2π) PV∫ cot((τ−t)/2) f'(τ) dτ ≈ Σ Tc(t−τ_j) f(τ_j)."""
    assert N % 2 == 0
    n = N // 2
    m = np.fft.fftfreq(N, 1.0 / N)
    am = np.abs(m)
    cR = np.zeros(N); cT = -am.copy()
    cR[am > 0] = -2 * np.pi / am[am > 0]
    R = np.fft.ifft(cR).real
    Tc = np.fft.ifft(cT).real
    return R, Tc


def deriv_vec(N):
    """Trigonometric derivative (circulant vector): (Dt f)_i = Σ Dv[(i−j) mod N] f_j; the Nyquist mode is set to zero."""
    m = np.fft.fftfreq(N, 1.0 / N)
    c = 1j * m
    c[N // 2] = 0.0
    return np.fft.ifft(c).real


def _traversal(v, N):
    i = np.arange(N)
    return v[(i[:, None] - i[None, :]) % N]


# ============================================================ solver
class Nystrom:
    def __init__(self, geo, k, N, eta=None, pole=("TM", "TE"), T_form="maue", store=True, block=None, threads=1):
        """T_form: 'maue'  → |x'|T = ½Tc + [∂_t M − cot/(4π)]·Dt + k² M x'(t)·x'(τ)   (derivative of the weighted density; valid on cornered curves too)
                   'kress' → |x'|T = ½Tc + N(t,τ)  (kernel of Kress 1995; smooth curves only).
        block: None → classic assembly (the path that reproduces earlier results bit for bit; all intermediate arrays N×N).
               integer → memory-lean assembly: the system matrix is filled in slices of `block` rows, intermediate arrays block×N; LU in place.
               On this path the derivative product of T uses the FFT (same mathematics, different round-off) and ‖A‖₁ is kept for the κ(A) estimate.
        threads: number of threads that fill the slices in parallel on the block path."""
        self.geo, self.k, self.N = geo, float(k), int(N)
        self.T_form = T_form
        self.store = store      # False: operator matrices are not kept, intermediate arrays are freed early (production / throughput mode)
        self.eta = float(k) if eta is None else eta
        d = geo.node(N)
        self.d = d
        self.x = d["ax"] + d["ox"]; self.y = d["ay"] + d["oy"]
        self.h = 2 * np.pi / N
        self.xp = d["xp"]; self.speed = np.hypot(d["xp"][0], d["xp"][1])
        self.nu = np.array([d["xp"][1], -d["xp"][0]])           # |x'| n (outward normal, counter-clockwise curve)
        self.lu = {}
        self.anorm = {}         # ‖A‖₁ (filled only on the block path)
        if block is None:
            self._build(pole)
        else:
            self._build_block(pole, int(block), int(threads))

    # ---------------- memory-lean (row-block) assembly
    def _build_block(self, pole, B, nt=1):
        assert self.T_form == "maue", "block path only with the Maue form"
        k, N, h, d = self.k, self.N, self.h, self.d
        t = d["t"]; ax, ay, ox, oy = d["ax"], d["ay"], d["ox"], d["oy"]
        speed = self.speed; xp, xpp = d["xp"], d["xpp"]
        nu0, nu1 = self.nu[0], self.nu[1]
        Rv, Tv = mk_weight(N)
        crv = (xp[1] * xpp[0] - xp[0] * xpp[1]) / speed ** 2 / (4 * np.pi)
        a2 = speed ** 2
        ab = xp[0] * xpp[0] + xp[1] * xpp[1]
        kosS = -0.25j - (np.log(0.5 * k * speed) + EULER) / (2 * np.pi)       # M2(t,t)
        I = np.arange(N)
        TM, TE = "TM" in pole, "TE" in pole
        A = {pol: np.empty((N, N), complex, order="F") for pol in pole}
        if TE:
            cD = 1j * np.fft.fftfreq(N, 1.0 / N)
            cD[N // 2] = 0.0
        eta = self.eta

        def row_slice(i0):
            sl = slice(i0, min(i0 + B, N))
            ii = I[sl]; nb = len(ii); lok = np.arange(nb)
            dx = (ax[sl, None] - ax[None, :]) + (ox[sl, None] - ox[None, :])
            dy = (ay[sl, None] - ay[None, :]) + (oy[sl, None] - oy[None, :])
            r = np.hypot(dx, dy)
            r[lok, ii] = 1.0
            kr = k * r
            J0 = j0(kr); Y0 = y0(kr); J1 = j1(kr); Y1 = y1(kr)
            del kr
            dt = 0.5 * (t[sl, None] - t[None, :])
            sn = np.sin(dt)
            sn[lok, ii] = 1.0
            lnS = np.log(4 * sn * sn)
            lnS[lok, ii] = 0.0
            R = Rv[(ii[:, None] - I[None, :]) % N]
            m1 = -J0 / (4 * np.pi)
            m2 = (-0.25j * J0 - 0.25 * Y0) - m1 * lnS
            m2[lok, ii] = kosS[sl]
            m1[lok, ii] = -1.0 / (4 * np.pi)
            Sb = R * m1 + h * m2                                  # S (acts on the weighted density) = quadrature form of M
            del m1, m2, J0, Y0
            H1 = 0.25 * k * (Y1 + 1j * J1)
            J1 *= k / (4 * np.pi)
            del Y1
            col = {}
            if TM:
                g = (nu0[sl, None] * dx + nu1[sl, None] * dy) / r
                l1 = J1 * g
                l2 = H1 * g - l1 * lnS
                l1[lok, ii] = 0.0; l2[lok, ii] = crv[sl]
                blk = R * l1 + h * l2
                blk += (1j * eta) * speed[sl, None] * Sb
                blk[lok, ii] += 0.5
                A["TM"][sl, :] = blk
                col["TM"] = np.abs(blk).sum(0)
                del g, l1, l2, blk
            if TE:
                gp = (nu0[None, :] * dx + nu1[None, :] * dy) / r
                L1 = -J1 * gp
                L2 = -H1 * gp - L1 * lnS
                L1[lok, ii] = 0.0; L2[lok, ii] = crv[sl]
                Db = R * L1 + h * L2
                del gp, L1, L2
                q = (dx * xp[0][sl, None] + dy * xp[1][sl, None]) / r
                C1 = J1 * q
                C2 = H1 * q + np.cos(dt) / (4 * np.pi * sn) - C1 * lnS
                C1[lok, ii] = 0.0; C2[lok, ii] = -ab[sl] / (4 * np.pi * a2[sl])
                CC = R * C1 + h * C2
                del q, C1, C2
                Tw = np.fft.fft(cD[None, :] * np.fft.ifft(CC, axis=1), axis=1)       # CC · Dt  (Dt: trigonometric derivative, circulant)
                del CC
                pp = xp[0][sl, None] * xp[0][None, :] + xp[1][sl, None] * xp[1][None, :]
                Tw += (k * k) * pp * Sb
                Tw += 0.5 * Tv[(ii[:, None] - I[None, :]) % N]
                Tw *= (1j / eta)
                Tw -= speed[sl, None] * Db
                Tw[lok, ii] += 0.5 * speed[sl]
                A["TE"][sl, :] = Tw
                col["TE"] = np.abs(Tw).sum(0)
            return col

        starts = list(range(0, N, B))
        if nt > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(nt) as ex:
                cols = list(ex.map(row_slice, starts))
        else:
            cols = [row_slice(i0) for i0 in starts]
        for pol in pole:
            self.anorm[pol] = float(np.max(sum(s_[pol] for s_ in cols)))
            if self.store:
                setattr(self, "A_" + pol, np.ascontiguousarray(A[pol]))
            self.lu[pol] = lu_factor(A[pol], check_finite=False, overwrite_a=True)
        del A

    def condition(self, pol):
        """κ₁(A) estimate (LAPACK zgecon, from the LU). On the block path or with store=True; otherwise None."""
        from scipy.linalg.lapack import zgecon
        an = self.anorm.get(pol)
        if an is None:
            Am = getattr(self, "A_" + pol, None)
            if Am is None:
                return None
            an = float(np.max(np.abs(Am).sum(0)))
        rc, info = zgecon(self.lu[pol][0], an, norm="1")
        return float(1.0 / rc) if rc > 0 else float("inf")

    def _build(self, pole):
        k, N, h, d = self.k, self.N, self.h, self.d
        t = d["t"]
        dx = (d["ax"][:, None] - d["ax"][None, :]) + (d["ox"][:, None] - d["ox"][None, :])
        dy = (d["ay"][:, None] - d["ay"][None, :]) + (d["oy"][:, None] - d["oy"][None, :])
        r = np.hypot(dx, dy)
        np.fill_diagonal(r, 1.0)
        kr = k * r
        J0 = j0(kr); Y0 = y0(kr); J1 = j1(kr); Y1 = y1(kr)
        sn = np.sin(0.5 * (t[:, None] - t[None, :]))
        np.fill_diagonal(sn, 1.0)
        lnS = np.log(4 * sn * sn)
        np.fill_diagonal(lnS, 0.0)
        Rv, Tv = mk_weight(N)
        R = _traversal(Rv, N)
        speed = self.speed
        xp, xpp, xppp = d["xp"], d["xpp"], d["xppp"]
        crv = (xp[1] * xpp[0] - xp[0] * xpp[1]) / speed ** 2 / (4 * np.pi)     # L2(t,t) = L'2(t,t)
        I = np.arange(N)
        if "TM" in pole:
            m1 = -J0 / (4 * np.pi)
            m = -0.25j * J0 - 0.25 * Y0
            m2 = m - m1 * lnS
            m2[I, I] = -0.25j - (np.log(0.5 * k * speed) + EULER) / (2 * np.pi)
            m1[I, I] = -1.0 / (4 * np.pi)
            S = R * m1 + h * m2                                  # acts on the weighted density
            del m, m1, m2
            g = (self.nu[0][:, None] * dx + self.nu[1][:, None] * dy) / r     # ν(t_i)·d / r
            l1 = (k / (4 * np.pi)) * J1 * g
            l = 0.25 * k * (Y1 + 1j * J1) * g
            l2 = l - l1 * lnS
            l1[I, I] = 0.0; l2[I, I] = crv
            Kt = R * l1 + h * l2
            del g, l, l1, l2
            if self.store:
                self.S, self.Kt = S, Kt
                A = Kt + 1j * self.eta * speed[:, None] * S
            else:
                A = Kt
                S *= 1j * self.eta * speed[:, None]
                A += S
                del S, Kt
            A[I, I] += 0.5
            self.lu["TM"] = lu_factor(A, check_finite=False, overwrite_a=not self.store)
            if self.store:
                self.A_TM = A
            del A
        if "TE" in pole:
            gp = (self.nu[0][None, :] * dx + self.nu[1][None, :] * dy) / r    # ν(τ_j)·d / r
            L1 = -(k / (4 * np.pi)) * J1 * gp
            L = -0.25 * k * (Y1 + 1j * J1) * gp
            L2 = L - L1 * lnS
            L1[I, I] = 0.0; L2[I, I] = crv
            D = R * L1 + h * L2
            del gp, L, L1, L2
            # hypersingular operator
            pp = xp[0][:, None] * xp[0][None, :] + xp[1][:, None] * xp[1][None, :]         # x'(t)·x'(τ)
            a2 = speed ** 2
            ab = xp[0] * xpp[0] + xp[1] * xpp[1]
            if self.T_form == "kress":
                Nt = (dx * xp[0][:, None] + dy * xp[1][:, None]) * (dx * xp[0][None, :] + dy * xp[1][None, :]) / (r * r)
                Aa = pp - Nt
                Bb = pp - 2 * Nt
                H0 = J0 - 1j * Y0; H1 = J1 - 1j * Y1
                Nk = (-0.25j) * (k * k * H0 * Aa - (k / r) * H1 * Bb) - 1.0 / (8 * np.pi * sn * sn)
                N1 = -(k * k * J0 * Aa - (k / r) * J1 * Bb) / (4 * np.pi)
                N2 = Nk - N1 * lnS
                ac = xp[0] * xppp[0] + xp[1] * xppp[1]
                b2 = xpp[0] ** 2 + xpp[1] ** 2
                N1[I, I] = -k * k * a2 / (8 * np.pi)
                N2[I, I] = (-(k * k * a2 / (8 * np.pi)) * (1j * np.pi + 2 * np.log(0.5 * k * speed) + 2 * EULER - 1.0)
                            - 1.0 / (24 * np.pi) + ac / (12 * np.pi * a2) + b2 / (8 * np.pi * a2) - ab ** 2 / (4 * np.pi * a2 ** 2))
                Tw = 0.5 * _traversal(Tv, N) + R * N1 + h * N2          # |x'(t)| T
            else:
                q = (dx * xp[0][:, None] + dy * xp[1][:, None]) / r                         # d·x'(t)/r
                cs = np.cos(0.5 * (t[:, None] - t[None, :]))
                C1 = (k / (4 * np.pi)) * J1 * q
                C2 = 0.25 * k * (Y1 + 1j * J1) * q + cs / (4 * np.pi * sn) - C1 * lnS
                C1[I, I] = 0.0; C2[I, I] = -ab / (4 * np.pi * a2)
                m1 = -J0 / (4 * np.pi)
                m2 = (-0.25j * J0 - 0.25 * Y0) - m1 * lnS
                m2[I, I] = -0.25j - (np.log(0.5 * k * speed) + EULER) / (2 * np.pi)
                m1[I, I] = -1.0 / (4 * np.pi)
                CC = R * C1 + h * C2
                del C1, C2, q, cs
                Tw = CC @ _traversal(deriv_vec(N), N)
                del CC
                m2 *= h
                m2 += R * m1
                m2 *= (k * k) * pp
                Tw += m2
                del m1, m2, pp
                Tw += 0.5 * _traversal(Tv, N)
            if self.store:
                self.D, self.Tw = D, Tw
                A = -speed[:, None] * D + (1j / self.eta) * Tw
            else:
                A = Tw
                A *= (1j / self.eta)
                D *= -speed[:, None]
                A += D
                del D, Tw
            A[I, I] += 0.5 * speed
            self.lu["TE"] = lu_factor(A, check_finite=False, overwrite_a=not self.store)
            if self.store:
                self.A_TE = A
            del A

    # ---------------- incident plane wave
    def incoming(self, phi0, X=None, Y=None):
        X = self.x if X is None else X; Y = self.y if Y is None else Y
        return np.exp(1j * self.k * (X * np.cos(phi0) + Y * np.sin(phi0)))

    def solve(self, pol, phi0):
        """phi0 scalar or array (several right-hand sides). Returns: density (N,) or (N, nphi)."""
        phi0 = np.atleast_1d(np.asarray(phi0, float))
        ui = np.exp(1j * self.k * (self.x[:, None] * np.cos(phi0)[None, :] + self.y[:, None] * np.sin(phi0)[None, :]))
        dn = 1j * self.k * (self.nu[0][:, None] * np.cos(phi0)[None, :] + self.nu[1][:, None] * np.sin(phi0)[None, :]) * ui   # |x'| ∂_n u_i
        if pol == "TM":
            b = dn + 1j * self.eta * self.speed[:, None] * ui
        else:
            b = self.speed[:, None] * ui - (1j / self.eta) * dn
        return lu_solve(self.lu[pol], b, check_finite=False)

    # ---------------- far field
    def far(self, pol, dens, phi):
        phi = np.atleast_1d(phi)
        k, h = self.k, self.h
        E = np.exp(1j * k * (np.cos(phi)[:, None] * self.x[None, :] + np.sin(phi)[:, None] * self.y[None, :]))
        if pol == "TM":
            return -(h / 4j) * (E @ dens)
        rn = np.cos(phi)[:, None] * self.nu[0][None, :] + np.sin(phi)[:, None] * self.nu[1][None, :]
        return (k * h / 4) * ((E * rn) @ dens)

    # ---------------- near field (scattered), density refined by FFT
    def _refine(self, dens, fold):
        """To fold×N nodes by trigonometric interpolation (the shifted grid is preserved)."""
        N = self.N
        if fold == 1:
            return self.geo.node(N), dens
        Nu = N * fold
        du = self.geo.node(Nu)
        tu = du["t"]
        G = np.fft.fft(dens) / N                            # G_m = F_m e^{jm t0},  dens(t) = Σ F_m e^{jm t}
        m = np.fft.fftfreq(N, 1.0 / N)
        t0 = self.d["t"][0]
        n = N // 2
        F = G * np.exp(-1j * m * t0)
        Fu = np.zeros(Nu, complex)
        Fu[:n] = F[:n]; Fu[-(n - 1):] = F[-(n - 1):]
        Fu[n] = 0.5 * G[n] * np.exp(-1j * n * t0)          # Nyquist mode: split in two as a cos(n(t − t0))
        Fu[Nu - n] = 0.5 * G[n] * np.exp(1j * n * t0)
        mu = np.fft.fftfreq(Nu, 1.0 / Nu)
        yu = np.fft.ifft(Fu * np.exp(1j * mu * tu[0])) * Nu
        return du, yu

    def near(self, pol, dens, X, Y, fold=4, segment=400):
        du, yu = self._refine(dens, fold)
        xs = du["ax"] + du["ox"]; ys = du["ay"] + du["oy"]
        hu = 2 * np.pi / len(xs)
        k = self.k
        X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
        out = np.zeros(X.shape, complex)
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


# ============================================================ measures
def brms(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def optical_theorem(f, fwd):
    """f: uniformly sampled pattern (M points, 0..2π), fwd: f(φ0+π). Residual = |∫|f|² dφ + 2π Re f_fwd| / ∫|f|² dφ."""
    I = 2 * np.pi * np.mean(np.abs(f) ** 2)
    return float(abs(I + 2 * np.pi * fwd.real) / I)
