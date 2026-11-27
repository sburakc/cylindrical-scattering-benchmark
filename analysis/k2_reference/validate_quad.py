"""Validation of the quadruple-precision reference (`quad_nystrom.py`).

Sections (each one answers the question "what would show it if this reference were wrong"):
  bessel    libquadmath J0, Y0, J1, Y1 against mpmath (45 digits); small, medium and large arguments.
  fft       mixed-radix quadruple FFT against numpy (prime and composite lengths).
  matrix    matrix of the quadruple kernels rounded to double precision against the matrix of the engine (same N, p, η): entry by entry. Shows a porting error.
  residual  residual with double-double summation against the residual entirely in quadruple precision.
  circle    quadruple Nystrom against the exact Bessel–Hankel series (mpmath, 45 digits): far field, near field, surface density; exponential convergence with N,
            BELOW the double-precision floor.
  polygon   quadruple solution against the double-precision solution of the engine (same discretization: the difference must be at rounding level) and the
            convergence of the quadruple solution with N, 1.5N, 2N.
  interp    trigonometric interpolation of the density: FFT path (`refine`) against direct sum (`to_nodes`).
Output: OUT/k2_reference/quad_validation.json.   Usage: python validate_quad.py [section ...]
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
import quad_nystrom as Q
from cylscat.benchmark import strictjson
K = 2 * np.pi
CD, CI = Q.CD, Q.CI


def b_bessel():
    import mpmath as mp
    mp.mp.dps = 45
    L = Q.library()
    rng = np.random.default_rng(1)
    x = np.r_[10.0 ** rng.uniform(-45, -1, 30), rng.uniform(0.1, 40, 60), rng.uniform(40, 900, 40), [2.404825557695773, 3.8317059702075125, 0.8935769662791675]]
    n = len(x)
    A = [np.zeros(n) for _ in range(8)]
    L.qn_bessel(CI(n), Q._p(x, CD), *[Q._p(a, CD) for a in A])
    worst = {}
    for name, i, f in (("J0", 0, lambda v: mp.besselj(0, v)), ("Y0", 2, lambda v: mp.bessely(0, v)), ("J1", 4, lambda v: mp.besselj(1, v)), ("Y1", 6, lambda v: mp.bessely(1, v))):
        e = 0.0
        for j in range(n):
            exact = f(mp.mpf(float(x[j])))
            q = mp.mpf(float(A[i][j])) + mp.mpf(float(A[i + 1][j]))
            e = max(e, float(abs(q - exact) / max(abs(exact), mp.mpf(1e-3))))        # relative where the magnitude is ≥ 1e-3, absolute / 1e-3 near zeros
        worst[name] = e
    print("  bessel: largest error (relative; absolute/1e-3 near zeros), the hi + lo pair is limited by 2^-106:", {k: f"{v:.1e}" for k, v in worst.items()})
    return worst


def b_fft():
    L = Q.library()
    rng = np.random.default_rng(2)
    out = {}
    for n in (1, 2, 12, 97, 210, 211, 516, 2 * 3 * 43 * 5):
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        xr = np.ascontiguousarray(x.real); xi = np.ascontiguousarray(x.imag); yr = np.zeros(n); yi = np.zeros(n)
        for isgn, ref in ((-1, np.fft.fft(x)), (1, np.fft.ifft(x) * n)):
            L.qn_fft_test(CI(n), Q._p(xr, CD), Q._p(xi, CD), Q._p(yr, CD), Q._p(yi, CD), CI(isgn))
            out[f"{n}:{isgn}"] = float(np.max(np.abs(yr + 1j * yi - ref)) / np.max(np.abs(ref)))
    print("  fft: quadruple FFT against numpy, largest relative difference", f"{max(out.values()):.1e}")
    return out


SHAPE_SMALL = {
    "circle": (dict(kind="circle"), None),
    "ellipse_4": (dict(kind="ellipse", b_a=0.25), None),
}


def _shape(name):
    from cylscat.benchmark.shapes import shape
    return shape(name)["geometry"]


def b_matrix():
    from cylscat.engine.bie.nystrom2d import deriv_vec, _traversal
    out = {}
    for name, ka, N, nk in (("circle", 10.0, 96, None), ("ellipse_4", 10.0, 120, None), ("fourier_r14", 10.0, 144, None), ("square", 10.0, 192, [48] * 4), ("triangle_20", 10.0, 240, [96, 48, 96]),
                            ("arrow_300", 10.0, 288, [96, 96, 48, 48]), ("U_1", 10.0, 384, [48] * 8), ("square", 100.0, 480, [120] * 4)):
        g = _shape(name)
        for pol in ("TM", "TE"):
            for eta_fold in (1.0, 2.0):
                ny = Q.engine_nystrom(g, ka, pol, N, nk, eta_fold=eta_fold, block=64, store=True)
                d = Q.Quad(g, ka, (pol if eta_fold == 1.0 else "both"), threads=4)      # the η = 2k trials test the joint build of both polarizations
                d.build(N, nk, eta_fold=eta_fold)
                if eta_fold != 1.0:
                    d.select(pol)
                if pol == "TM":
                    Aq = d.matrix(1); Am = ny.A_TM
                else:
                    Aq = d.matrix(1) + d.matrix(2) @ _traversal(deriv_vec(N), N); Am = ny.A_TE
                x, y, spd = d.node()
                e = float(np.max(np.abs(Aq - Am)) / np.max(np.abs(Am)))
                eg = float(max(np.max(np.abs(x - ny.x)), np.max(np.abs(y - ny.y))) / (ka / K))
                eh = float(np.max(np.abs(spd - ny.speed) / ny.speed))
                out[f"{name}:{ka:g}:{pol}:{eta_fold:g}"] = dict(matrix=e, node=eg, speed=eh, N=N)
                print(f"  matrix {name:12s} ka = {ka:g} {pol} η = {eta_fold:g}k N = {N}: largest |A_q − A_engine| / largest |A| = {e:.1e}; nodes {eg:.1e}; |x'| relative {eh:.1e}")
                d.free()
    return out


def b_residual():
    out = {}
    for name, ka, N, nk in (("square", 10.0, 192, [48] * 4), ("triangle_20", 10.0, 240, [96, 48, 96])):
        g = _shape(name)
        for pol in ("TM", "TE"):
            ny = Q.engine_nystrom(g, ka, pol, N, nk)
            phi0 = np.array([0.3, 1.1, 2.9])
            X = {}
            for dq in (False, True):
                d = Q.Quad(g, ka, pol, threads=4); d.build(N, nk)
                passes = d.solve(phi0, Q.lu_solver(ny, pol), quad_residual=dq)
                X[dq] = (d.x(), passes); d.free()
            f = Q.diff_cc(X[False][0], X[True][0])
            e = float(np.max(np.abs(f)) / np.max(np.abs(X[True][0][0])))
            out[f"{name}:{pol}"] = dict(diff=e, history_cc=X[False][1], history_quad=X[True][1])
            print(f"  residual {name} {pol}: difference of the solutions with double-double and quadruple residual {e:.1e}; residual history (double-double) " + ", ".join(f"{a['residual']:.1e}" for a in X[False][1])
                  + " | (quadruple) " + ", ".join(f"{a['residual']:.1e}" for a in X[True][1]))
    return out


def _mp_circle(ka, pol, psi_f, XY, phi0, psi_a):
    """Exact series, 45 digits; returns lists of mp numbers: f(psi_f), u_s(XY points; incidence phi0), solved density (psi_a; TM: ψ·a, TE: u)."""
    import mpmath as mp
    mp.mp.dps = 45
    x = mp.mpf(float(ka)); j = mp.mpc(0, 1)
    a = x / (2 * mp.pi)
    threshold = mp.mpf(10) ** -42
    cn, hn, n, consec = [], [], 0, 0
    while True:
        if pol == "TM":
            J = mp.besselj(n, x); H = mp.mpc(J, -mp.bessely(n, x))
        else:
            J = mp.besselj(n, x, derivative=1); H = mp.mpc(J, -mp.bessely(n, x, derivative=1))
        cn.append(J / H); hn.append(H)
        consec = consec + 1 if (abs(J / H) < threshold and abs(1 / H) < threshold and n > ka) else 0
        if consec >= 5:
            break
        n += 1
    f = []
    for ps in psi_f:
        p = ps if isinstance(ps, mp.mpf) else mp.mpf(float(ps))
        f.append(-(cn[0] + 2 * mp.fsum(((-1) ** m) * cn[m] * mp.cos(m * p) for m in range(1, len(cn)))))
    us = []
    for (X, Y) in XY:
        Xm, Ym = mp.mpf(float(X)), mp.mpf(float(Y))
        kr = 2 * mp.pi * mp.sqrt(Xm * Xm + Ym * Ym); p = mp.atan2(Ym, Xm) - mp.mpf(float(phi0))
        total = cn[0] * mp.hankel2(0, kr)
        for m in range(1, len(cn)):
            Hm = mp.hankel2(m, kr)
            t = 2 * (j ** (m % 4)) * cn[m] * Hm * mp.cos(m * p)
            total += t
        us.append(-total)
    surf = []
    for ps in psi_a:
        p = ps if isinstance(ps, mp.mpf) else mp.mpf(float(ps))
        total = 1 / hn[0] + 2 * mp.fsum((j ** (m % 4)) * mp.cos(m * p) / hn[m] for m in range(1, len(hn)))
        if pol == "TM":
            surf.append((2 * j * 2 * mp.pi / (mp.pi * x)) * total * a)          # ψ |x'|, |x'| = a
        else:
            surf.append((-2 * j / (mp.pi * x)) * total)
    return f, us, surf


def b_circle():
    import mpmath as mp
    mp.mp.dps = 45
    out = {}
    g = dict(kind="circle")
    for ka, Ns in ((10.0, (120, 180, 240)), (100.0, (660, 990))):
        a = ka / K
        phi0 = 0.3
        phi = np.array([0.0, 0.7, 1.9, 3.3, 4.4, 5.9])
        th = np.array([0.2, 2.2, 4.9]); X = (a + 0.5) * np.cos(th); Y = (a + 0.5) * np.sin(th)
        dw = [0, 7, 31]
        for pol in ("TM", "TE"):
            for N in Ns:
                t0 = time.time()
                ny = Q.engine_nystrom(g, ka, pol, N)
                d = Q.Quad(g, ka, pol, threads=4); d.build(N)
                passes = d.solve([phi0], Q.lu_solver(ny, pol))
                fh, fl = d.far(phi); uh, ul = d.near(X, Y, 2); xh, xl = d.x()
                psi_a = [(mp.mpf(i) + mp.mpf(1) / 2) * 2 * mp.pi / N - mp.mpf(phi0) for i in dw]          # node angle EXACT (the quadruple code builds it in the same way)
                # ψ = φ − φ0 is subtracted inside mpmath: the rounding of a double-precision subtraction (≈ 1e-16 rad) moves the far field by ka · 1e-16 (relative)
                f_ex, u_ex, y_ex = _mp_circle(ka, pol, [mp.mpf(float(v)) - mp.mpf(phi0) for v in phi], list(zip(X, Y)), phi0, psi_a)
                f_double, _, _ = _mp_circle(ka, pol, phi - phi0, [], phi0, [])                       # ψ subtracted in double precision (the path of `pipeline.exact_pipeline`)
                mpc = lambda h, l: mp.mpc(float(h.real), float(h.imag)) + mp.mpc(float(l.real), float(l.imag))
                ef = max(float(abs(mpc(fh[i, 0], fl[i, 0]) - f_ex[i]) / abs(f_ex[i])) for i in range(len(phi)))
                eu = max(float(abs(mpc(uh[i, 0], ul[i, 0]) - u_ex[i]) / abs(u_ex[i])) for i in range(len(th)))
                ey = max(float(abs(mpc(xh[i, 0], xl[i, 0]) - y_ex[q]) / abs(y_ex[q])) for q, i in enumerate(dw))
                # the double-precision solution of the engine with the same measures
                dens = ny.solve(pol, np.array([phi0]))
                fm = ny.far(pol, dens, phi)
                efm = max(float(abs(mp.mpc(complex(fm[i, 0])) - f_ex[i]) / abs(f_ex[i])) for i in range(len(phi)))
                efc = max(float(abs(f_double[i] - f_ex[i]) / abs(f_ex[i])) for i in range(len(phi)))
                efmc = max(float(abs(mp.mpc(complex(fm[i, 0])) - f_double[i]) / abs(f_ex[i])) for i in range(len(phi)))
                out[f"{ka:g}:{pol}:{N}"] = dict(far=ef, near=eu, density=ey, engine_far=efm, series_psi_double=efc, engine_far_psi_double=efmc, residual=passes[-1]["residual"], step=len(passes))
                print(f"  circle ka = {ka:g} {pol} N = {N}: quadruple against exact series: far {ef:.1e}, near {eu:.1e}, density {ey:.1e} | engine (double) far {efm:.1e} (against the series with ψ subtracted in double precision {efmc:.1e}; between the two series {efc:.1e}) | residual {passes[-1]['residual']:.1e} ({len(passes)} steps) {time.time() - t0:.0f} s", flush=True)
                d.free()
    return out


def b_polygon():
    from cylscat.engine.verification.indicators import near_many, refine_many
    out = {}
    for name, ka, nk0 in (("square", 10.0, [96] * 4), ("triangle_20", 10.0, [192, 96, 192]), ("arrow_300", 10.0, [192, 192, 96, 96]), ("L", 10.0, [96] * 6)):
        g = _shape(name)
        a = ka / K
        phi0 = np.array([0.3, 2.0]); phi = 2 * np.pi * np.arange(90) / 90
        th = 2 * np.pi * (np.arange(24) + 0.5) / 24; X = (a + 0.5) * np.cos(th); Y = (a + 0.5) * np.sin(th)
        for pol in ("TM", "TE"):
            S = {}
            for c in (2, 3, 4):                                   # N, 1.5N, 2N (nk0·c/2 per edge)
                nk = [n * c // 2 for n in nk0]; N = sum(nk)
                ny = Q.engine_nystrom(g, ka, pol, N, nk)
                d = Q.Quad(g, ka, pol, threads=4); d.build(N, nk)
                passes = d.solve(phi0, Q.lu_solver(ny, pol))
                S[c] = dict(f=d.far(phi), u=d.near(X, Y, 2), x=d.x(), i2=d.refine(2), passes=passes, N=N)
                dens = ny.solve(pol, phi0)
                S[c]["mf"] = ny.far(pol, dens, phi); S[c]["mu"] = near_many(ny, pol, dens, X, Y, fold=2); S[c]["mx"] = dens; S[c]["mi2"] = refine_many(ny, dens, 2)[1]
                S[c]["speed"] = ny.speed
                d.free()
            r = {}
            for c in (2, 3, 4):
                s = S[c]
                r[f"engine_quad_{c}"] = dict(far=float(np.max(Q.rel_column(Q.diff(s["mf"], s["f"]), s["f"]))), near=float(np.max(Q.rel_column(Q.diff(s["mu"], s["u"]), s["u"]))),
                                              density=float(np.max(Q.rel_column(Q.diff(s["mx"], s["x"]), s["x"]))), refine=float(np.max(Q.rel_column(Q.diff(s["mi2"], s["i2"]), s["i2"]))),
                                              residual=s["passes"][-1]["residual"], step=len(s["passes"]), N=s["N"])
            for c1, c2 in ((2, 3), (3, 4)):
                r[f"quad_{c1}_{c2}"] = dict(far=float(np.max(Q.rel_column(Q.diff_cc(S[c1]["f"], S[c2]["f"]), S[c2]["f"]))), near=float(np.max(Q.rel_column(Q.diff_cc(S[c1]["u"], S[c2]["u"]), S[c2]["u"]))))
            out[f"{name}:{pol}"] = r
            print(f"  polygon {name} ka = {ka:g} {pol}: engine against quadruple (same discretization) far " + " / ".join(f"{r[f'engine_quad_{c}']['far']:.1e}" for c in (2, 3, 4))
                  + "; near " + " / ".join(f"{r[f'engine_quad_{c}']['near']:.1e}" for c in (2, 3, 4)) + "; density " + " / ".join(f"{r[f'engine_quad_{c}']['density']:.1e}" for c in (2, 3, 4))
                  + "; interpolation " + " / ".join(f"{r[f'engine_quad_{c}']['refine']:.1e}" for c in (2, 3, 4))
                  + f" | quadruple convergence N→1.5N far {r['quad_2_3']['far']:.1e}, 1.5N→2N {r['quad_3_4']['far']:.1e}; near {r['quad_2_3']['near']:.1e}, {r['quad_3_4']['near']:.1e}"
                  + f" | residual {r['engine_quad_4']['residual']:.1e} ({r['engine_quad_4']['step']} steps), N = " + ", ".join(str(S[c]['N']) for c in (2, 3, 4)), flush=True)
    return out


def b_interp():
    """`to_nodes` (direct sum, for non-nested levels) against `refine(2)[1::3]` (FFT, 1.5N → N nodes): the same trigonometric interpolation."""
    out = {}
    for name, ka, nk in (("triangle_20", 10.0, [288, 144, 288]), ("ellipse_4", 10.0, None)):
        g = _shape(name)
        Nq = 360 if nk is None else sum(nk); N = 2 * Nq // 3
        for pol in ("TM", "TE"):
            ny = Q.engine_nystrom(g, ka, pol, Nq, nk)
            d = Q.Quad(g, ka, pol, threads=4); d.build(Nq, nk)
            d.solve(np.array([0.3, 2.0]), Q.lu_solver(ny, pol))
            a = d.refine(2); a = (a[0][1::3], a[1][1::3]); b = d.to_nodes(N)
            e = float(np.max(np.abs(Q.diff_cc(a, b))) / np.max(np.abs(b[0])))
            out[f"{name}:{pol}"] = e
            print(f"  interpolation {name} {pol}: N_q = {Nq} → N = {N}: FFT path against direct sum, largest relative difference {e:.1e}")
            d.free()
    return out


if __name__ == "__main__":
    B = dict(bessel=b_bessel, fft=b_fft, matrix=b_matrix, residual=b_residual, circle=b_circle, polygon=b_polygon, interp=b_interp)
    select = [a for a in sys.argv[1:] if a in B] or list(B)
    path_ = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "k2_reference", "quad_validation.json")
    os.makedirs(os.path.dirname(path_), exist_ok=True)
    O = json.load(open(path_)) if os.path.exists(path_) else {}
    for name in select:
        print(f"SECTION {name}", flush=True)
        t0 = time.time()
        O[name] = B[name]()
        O[name + "_time_s"] = time.time() - t0
        strictjson.dump(O, open(path_, "w"), indent=1)
