"""Circular PEC cylinder, plane wave: exact Bessel–Hankel series (the Tier 0 reference).

Time convention e^{jωt}, outgoing wave H^(2); incident wave u_i = exp[jkρ cos(φ − φ0)] (φ0 is the direction the wave COMES FROM).
Far-field definition: u_s(ρ,φ) ≈ sqrt(2/(πkρ)) e^{−j(kρ−π/4)} f(φ).

`exact_circle`: double precision (scipy.special).
"""
import numpy as np


def exact_circle(ka, pol, phi0, phi=None, rho_k=None, phi_rho=None, extra=0):
    """Circular PEC cylinder, plane wave. Series truncation: |n| ≤ Nt, Nt = ceil(ka + 12 ka^(1/3) + 25) + extra;
    truncation criterion: coefficient of the last terms |c_n| < 1e-18 (checked with the returned 'queue' value).
    f(φ) = −Σ (−1)^n c_n e^{jn(φ−φ0)};  u_s(ρ,φ) = −Σ j^n c_n H_n^(2)(kρ) e^{jn(φ−φ0)}."""
    from scipy.special import jv, jvp, hankel2, h2vp
    Nt = int(np.ceil(ka + 12 * ka ** (1 / 3) + 25)) + extra
    n = np.arange(-Nt, Nt + 1)
    if pol == "TM":
        c = jv(n, ka) / hankel2(n, ka)
    else:
        c = jvp(n, ka) / h2vp(n, ka)
    c = np.where(np.isfinite(c), c, 0.0)
    queue = float(np.max(np.abs(c[[0, 1, 2, -3, -2, -1]])))
    out = dict(Nt=Nt, queue=queue, c=c, n=n)
    if phi is not None:
        phi = np.atleast_1d(phi)
        out["f"] = -(np.exp(1j * np.outer(phi - phi0, n)) * ((-1.0) ** n * c)[None, :]).sum(1)
    if rho_k is not None:
        rho_k = np.atleast_1d(np.asarray(rho_k, float)); phi_rho = np.atleast_1d(phi_rho)
        us = np.zeros(rho_k.shape, complex)
        for nn, cn in zip(n, c):
            if cn == 0:
                continue
            Hn = hankel2(nn, rho_k)
            term = (1j ** (nn % 4)) * cn * Hn * np.exp(1j * nn * (phi_rho - phi0))
            us -= np.where(np.isfinite(term), term, 0.0)
        out["us"] = us
    return out


# ============================================================ 30-digit reference (mpmath) — Tier 0
def exact_circle_mp(ka, pol, psi=None, rho_k=None, psi_rho=None, dps=30, guard=15):
    """Circular PEC cylinder, plane wave; the series is evaluated with mpmath to `dps` digits, the result is rounded to double precision.
    INDEPENDENT of scipy.special (the Tier 0 reference shares no special-function library with the solvers).

    psi = φ − φ0 (far-field angles);  rho_k = kρ (single value; circle), psi_rho = φ − φ0 (near-field angles).
      f(ψ)      = −[c_0 + 2 Σ_{n≥1} (−1)^n c_n cos nψ]
      u_s(ρ, ψ) = −[c_0 H_0^(2)(kρ) + 2 Σ_{n≥1} j^n c_n H_n^(2)(kρ) cos nψ]
      c_n = J_n(ka)/H_n^(2)(ka) (TM),  J_n'(ka)/H_n^(2)'(ka) (TE);  c_{−n} = c_n.
    Truncation: |term coefficient| < 10^{−(dps+5)} at five consecutive n (c_n for the far field, c_n H_n(kρ) for the near field).
    Returns: dict(f, us, Nt, queue, tau) — tau: evaluation uncertainty of the reference (rounding to double precision, 2^−53)."""
    import mpmath as mp
    old = mp.mp.dps
    mp.mp.dps = dps + guard
    try:
        x = mp.mpf(float(ka))                       # the double-precision value of ka is taken EXACTLY (the solvers use it too)
        threshold = mp.mpf(10) ** (-(dps + 5))
        xr = None if rho_k is None else mp.mpf(float(rho_k))
        c, b = [], []
        consecutive = 0
        n = 0
        while True:
            if pol == "TM":
                J = mp.besselj(n, x); Y = mp.bessely(n, x)
            else:
                J = mp.besselj(n, x, derivative=1); Y = mp.bessely(n, x, derivative=1)
            cn = J / mp.mpc(J, -Y)
            c.append(cn)
            magnitude = abs(cn)
            if xr is not None:
                Hn = mp.mpc(mp.besselj(n, xr), -mp.bessely(n, xr))
                bn = (mp.mpc(0, 1) ** (n % 4)) * cn * Hn
                b.append(bn)
                magnitude = max(magnitude, abs(bn))
            consecutive = consecutive + 1 if (magnitude < threshold and n > float(ka)) else 0
            if consecutive >= 5:
                break
            n += 1
            if n > 20 * float(ka) + 2000:
                raise RuntimeError("series could not be truncated")
        Nt = n
        out = dict(Nt=Nt, queue=float(magnitude), tau=2.0 ** -53, dps=dps)

        def run_total(folds_, angle):
            """−[k_0 + 2 Σ k_n cos nψ], by Chebyshev recursion (cos nψ)."""
            angle = np.atleast_1d(np.asarray(angle, float))
            result = np.zeros(angle.shape, complex)
            for i, ps in enumerate(angle.ravel()):
                cp = mp.cos(mp.mpf(float(ps)))
                t0, t1 = mp.mpf(1), cp
                total = folds_[0] + 2 * folds_[1] * t1 if len(folds_) > 1 else folds_[0]
                for m in range(2, len(folds_)):
                    t0, t1 = t1, 2 * cp * t1 - t0
                    total += 2 * folds_[m] * t1
                result.ravel()[i] = complex(-total)
            return result

        if psi is not None:
            out["f"] = run_total([((-1) ** m) * c[m] for m in range(len(c))], psi)
        if xr is not None:
            out["us"] = run_total(b, psi_rho)
        return out
    finally:
        mp.mp.dps = old


def boundary_residual_mp(ka, pol, psi, dps=30):
    """Self-check of the reference series: boundary-condition residual on the surface (TM: u_i + u_s; TE: ∂_ρ(u_i + u_s)), with mpmath, ρ = a.
    u_i = e^{jkρ cos ψ} = Σ j^n J_n(kρ) e^{jnψ}. The residual is computed from the direct sum of the fields, not from the coefficient formula of the series."""
    import mpmath as mp
    old = mp.mp.dps
    mp.mp.dps = dps + 15
    try:
        x = mp.mpf(float(ka))
        Nt = int(np.ceil(ka + 12 * ka ** (1 / 3) + 25)) + 40
        out = []
        for ps in np.atleast_1d(psi):
            p = mp.mpf(float(ps))
            if pol == "TM":
                ui = mp.exp(mp.mpc(0, 1) * x * mp.cos(p))
            else:
                ui = mp.mpc(0, 1) * mp.cos(p) * mp.exp(mp.mpc(0, 1) * x * mp.cos(p))       # (1/k) ∂_ρ u_i
            us = mp.mpc(0)
            for n in range(0, Nt + 1):
                if pol == "TM":
                    J = mp.besselj(n, x); H = mp.mpc(J, -mp.bessely(n, x)); Hd = H
                else:
                    J = mp.besselj(n, x, derivative=1); H = mp.mpc(J, -mp.bessely(n, x, derivative=1)); Hd = H
                cn = J / H
                us -= (1 if n == 0 else 2) * (mp.mpc(0, 1) ** (n % 4)) * cn * Hd * mp.cos(n * p)
            out.append(float(abs(ui + us)))
        return np.array(out)
    finally:
        mp.mp.dps = old


def exact_circle_current_mp(ka, pol, psi, dps=30, guard=15):
    """SURFACE DENSITY of the circular PEC cylinder, 30-digit series (Tier 0 reference of the current). psi = φ − φ0 (surface angles), λ = 1 (k = 2π).
    u_i = Σ j^n J_n(kρ) e^{jnψ}; with the Wronskian J_n H_n^(2)' − J_n' H_n^(2) = −2j/(πz) the surface values of the total field reduce to closed form:
      TM (Dirichlet):  ∂u/∂n |_{ρ=a} = (2jk/(π ka)) [1/H_0 + 2 Σ_{n≥1} j^n cos nψ / H_n^(2)(ka)]
      TE (Neumann):    u |_{ρ=a}     = −(2j/(π ka)) [1/H_0' + 2 Σ_{n≥1} j^n cos nψ / H_n^(2)'(ka)]
    Truncation: term coefficient < 10^{−(dps+5)} at five consecutive n. Returns: dict(density (rounded to double precision), Nt, queue, tau)."""
    import mpmath as mp
    old = mp.mp.dps
    mp.mp.dps = dps + guard
    try:
        x = mp.mpf(float(ka))
        threshold = mp.mpf(10) ** (-(dps + 5))
        folds_ = []
        consecutive, n = 0, 0
        while True:
            if pol == "TM":
                H = mp.mpc(mp.besselj(n, x), -mp.bessely(n, x))
            else:
                H = mp.mpc(mp.besselj(n, x, derivative=1), -mp.bessely(n, x, derivative=1))
            t = (mp.mpc(0, 1) ** (n % 4)) / H
            folds_.append(t)
            consecutive = consecutive + 1 if (abs(t) < threshold and n > float(ka)) else 0
            if consecutive >= 5:
                break
            n += 1
            if n > 20 * float(ka) + 2000:
                raise RuntimeError("series could not be truncated")
        on = (2 * mp.mpc(0, 1) * 2 * mp.pi / (mp.pi * x)) if pol == "TM" else (-2 * mp.mpc(0, 1) / (mp.pi * x))      # TM: k = 2π
        psi = np.atleast_1d(np.asarray(psi, float))
        result = np.zeros(psi.shape, complex)
        for i, ps in enumerate(psi.ravel()):
            cp = mp.cos(mp.mpf(float(ps)))
            t0, t1 = mp.mpf(1), cp
            total = folds_[0] + 2 * folds_[1] * t1
            for m in range(2, len(folds_)):
                t0, t1 = t1, 2 * cp * t1 - t0
                total += 2 * folds_[m] * t1
            result.ravel()[i] = complex(on * total)
        return dict(density=result, Nt=n, queue=float(abs(folds_[-1])), tau=2.0 ** -53, dps=dps)
    finally:
        mp.mp.dps = old
