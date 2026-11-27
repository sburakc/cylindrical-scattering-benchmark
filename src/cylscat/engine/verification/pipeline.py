"""Verification pipeline: case → Nystrom (three levels + second η) → exact solution (Tier 0) → FEM (base + reduced settings) → bar and tier.

Nystrom and FEM are only CALLED in this module; each builds the geometry from the case dict with its own code (independence rule).
Shared items: case definition, incident-field definition, measurement points, comparison (this file).

Features:
  · the order reduction of δ_F is p − 1 by default (p − 2 stays in the record);
  · indicators of the FEM runs themselves (optical theorem and reciprocity at 8 incidence angles) and the difference of every FEM run to Nystrom (FEM side of the indicator-versus-error data);
  · surface current: Nystrom self-convergence and η invariance (on a common grid), comparison with the FEM boundary trace (TE: u, TM: ∂u/∂n), exact series for the circle.
Further features:
  · Tier 2 bar max(2 · max(δ_s, δ_η), κ₁ε, 1e-11) (`tiers.tier2_bar`, formula E);
  · corner mask (`corners.py`): the `outside_corners` measure uses ρ_m = min(0.01λ, 0.1 · shorter adjacent edge) per node; in cornered TM the masked current and the whole-
    boundary current carry separate tiers; mask, |x'| and distance to the corner are in the record and in HDF5;
  · corner-exponent check in every cornered case (`corners.corner_exponent`; base level, 8 incidence angles): result in the `corner_exponent` record, written to `flags` above the threshold (no rejection).
"""
import os, time, resource, sys, platform, subprocess
import numpy as np
from ..bie.nystrom2d import Nystrom
from ..bie.geometry import geo_build, node_rule, geo_measures, GeneralPolygon
from .indicators import M0_band, far_matrix, indicator_digest, near_many, fold_select, refine_many, interp
from .tiers import tier_assign, gates, corner_exponent_flag, THRESHOLDS
from .corners import RHO_CORNER, RHO_EDGE, mask_node, corner_exponent

K = 2 * np.pi
PHI_1440 = 2 * np.pi * np.arange(1440) / 1440
N_CURRENT = 32
BASE_CURRENT = 1e-13      # round-off floor of the solved density (relative to the largest of the column)
ORDER = "p-1"          # order reduction of δ_F (δ_F = max(p − 1, weak PML, geometry))


def brms(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b))


def brms_column(A, B):
    """Largest relative L2 difference, column by column (per incidence angle)."""
    return float(max(brms(A[:, j], B[:, j]) for j in range(A.shape[1])))


def _peak_GB():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)


def engine_commit():
    """Code version stamp. The production driver runs from a snapshot of the code and passes the sha256 tree digest of the snapshot in `CYLSCAT_CODE_STAMP` (during a long
    run HEAD changes with unrelated commits; the stamp is tied to the snapshot). Without the environment variable: git HEAD (manual runs, tests)."""
    if os.environ.get("CYLSCAT_CODE_STAMP"):
        return "snapshot:" + os.environ["CYLSCAT_CODE_STAMP"]
    try:
        root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
        return subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ============================================================ indicators at 8 incidence angles (SAME definition for both solvers)
def indicators8(F, phi0):
    """Indicators from the far field (1440 × m; column j: incidence angle phi0_j). With band-limited trigonometric interpolation
      optical_8: largest over the columns of |∫|f|² dφ + 2π Re f(φ0 + π)| / ∫|f|² dφ;
      reciprocity_8: ‖R − Rᵀ‖_F / ‖R‖_F for R[i, j] = f(φ0_i; φ0_j).
    They are the 8-angle counterparts of the full-matrix indicators (indicators.py); FEM runs at only 8 angles, so these are what is measured for it."""
    phi0 = np.asarray(phi0, float)
    m = len(phi0)
    I = 2 * np.pi * np.mean(np.abs(F) ** 2, axis=0)
    G = interp(F, np.r_[phi0 + np.pi, phi0])
    forward = G[np.arange(m), np.arange(m)]
    R = G[m:, :]
    return dict(optical_8=float(np.max(np.abs(I + 2 * np.pi * forward.real) / I)), reciprocity_8=float(np.linalg.norm(R - R.T) / np.linalg.norm(R)))


# ============================================================ surface-current measures
MASK_RADII = (1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)      # λ; fixed mask radii at which the FEM trace ↔ Nystrom difference is recorded


def current_meas(A, B, speed, rho, pol, full_valid=True, rho_m=None):
    """Surface-density difference, B is the reference. A, B (node × m): density in SOLVED form (TM: ψ|x'|, ψ = ∂u/∂n; TE: u). speed = |x'|, rho: distance to the nearest
    corner (λ; inf on a corner-free curve). Returns the largest over the columns; NaN rows (points not found by FEM) are dropped.
      full             L2(ds), whole boundary. In TM |ψ|² ds = |ψ|x'||² dt / |x'|: needs relative accuracy at the corner nodes; meaningless for an
                       interpolated density (full_valid=False → None).
      outside_corners  L2(ds) over the nodes outside the corner mask: ρ ≥ ρ_m (rho_m: mask radius per node, `corners.mask_node`;
                       None means RHO_CORNER = 0.01λ). Same as `full` on a corner-free curve.
      weighted         TM: L2(dt) norm of the solved density = ∫|ψ|² |x'| ds (weight that suppresses the corner); TE: same as `full`."""
    A = np.asarray(A); B = np.asarray(B)
    assert A.shape == B.shape, (A.shape, B.shape)
    good = np.all(np.isfinite(A), axis=1) & np.all(np.isfinite(B), axis=1)
    outer = good & (rho >= (RHO_CORNER if rho_m is None else rho_m))
    w = (1.0 / speed) if pol == "TM" else speed

    def norm(mask, weight):
        d2 = np.sum(weight[mask, None] * np.abs(A[mask] - B[mask]) ** 2, axis=0)
        b2 = np.sum(weight[mask, None] * np.abs(B[mask]) ** 2, axis=0)
        return float(np.sqrt(np.max(d2 / b2))) if mask.any() else None

    full = norm(good, w) if full_valid else None
    ag = norm(good, np.ones_like(speed)) if pol == "TM" else full
    return dict(full=full, outside_corners=norm(outer, w), weighted=ag, n_node=int(len(good)), n_not_found=int(np.sum(~good)), n_corner_outside=int(np.sum(outer)))


def _current_large(L, keys=("full", "outside_corners", "weighted")):
    """Key-by-key maximum of measure dicts of the same form (None values are skipped)."""
    out = {}
    for a in keys:
        v = [x[a] for x in L if x.get(a) is not None]
        out[a] = max(v) if v else None
    return out


# ============================================================ Nystrom
def nystrom_run(case, phi0_extra, measurement, factor=1.0, eta_fold=1.0, p=16, block=256, threads=4, indicator=True, current=False, current_folds=()):
    """Nystrom solution at one level. Returns: F (M0×M0), phi, F_extra (1440 × m), us {collection: (point × m)}, indicators, current, record.
    current_folds: fine grids (fold × N) onto which the solved density (32 angles) is moved by trigonometric interpolation; for the current difference between levels."""
    ka, pol = case["ka"], case["polarization"]
    a = ka / K
    t0 = time.time()
    geo = geo_build(case["geometry"], a, p)
    N = node_rule(geo, K, factor)
    ny = Nystrom(geo, K, N, eta=eta_fold * K, pole=(pol,), store=False, block=block, threads=threads)
    t_build = time.time() - t0
    M0 = M0_band(ka)
    F, phi, dens = far_matrix(ny, pol, M0)
    out = dict(N=int(N), M0=int(M0), F=F, phi=phi, eta=float(eta_fold * K), p=p,
               n_edge=(geo.n_edge.tolist() if isinstance(geo, GeneralPolygon) else None))
    if indicator:
        out["indicators"] = indicator_digest(ny, pol, F, dens, phi)
    dens_e = ny.solve(pol, phi0_extra)
    out["F_extra"] = ny.far(pol, dens_e, PHI_1440)
    points, distance = measurement
    out["us"] = {name: near_many(ny, pol, dens_e, X, Y, fold=fold_select(ny, distance[name], upper=256)) for name, (X, Y) in points.items()}
    cornered = getattr(geo, "vertices", None) is not None
    select = (np.arange(N_CURRENT) * M0) // N_CURRENT
    rho_n = np.hypot(ny.d["ox"], ny.d["oy"]) if cornered else np.full(N, np.inf)        # distance to the anchor corner (anchor + relative position: no round-off)
    rho_m = mask_node(geo, N)                                                       # mask radius per node (λ = 1); 0 without corners
    if current:
        dens_sel = dens[:, select] / ny.speed[:, None] if pol == "TM" else dens[:, select]           # TM: ψ = ∂u/∂n;  TE: u
        mask = rho_n >= rho_m
        # reliability (node × angle): outside the mask AND solved density above the round-off floor (|solved| ≥ BASE_CURRENT · largest of the column).
        # In cornered TM, ψ|x'| drops below the floor at nodes near the corner and ψ = solved / |x'| is noise there.
        base_above = np.abs(dens[:, select]) >= BASE_CURRENT * np.max(np.abs(dens[:, select]), axis=0)[None, :]
        out["current"] = dict(density=dens_sel, node_xy=np.c_[ny.x, ny.y], weight=ny.h * ny.speed, phi0=phi[select], speed=ny.speed,
                           rho_corner=(rho_n if cornered else None), mask=mask, solved=(dens[:, select] if pol == "TM" else None),
                           reliable=(mask[:, None] & base_above), base=BASE_CURRENT)
        # for the FEM comparison and the exact series: SOLVED density at 8 angles, nodes, outward normal, distance to the corner, mask radius
        out["current_extra"] = dict(dens=dens_e, speed=ny.speed, x=ny.x, y=ny.y, nx=ny.nu[0] / ny.speed, ny=ny.nu[1] / ny.speed, rho=rho_n, rho_m=rho_m)
        if cornered:                                                                    # corner-exponent check: base level, 8 incidence angles
            try:
                out["corner_exponent"] = corner_exponent(geo, N, dens_e, ny.speed, rho_n, pol, phi0_extra)
            except Exception as e:                                                    # a check error does not abort the case; it is written to the record
                out["corner_exponent"] = dict(deviation=None, error=repr(e)[:200], corner_count=int(geo.M), unmeasurable=int(geo.M))
    if current_folds:
        out["current_raw"] = dict(dens=dens[:, select], speed=ny.speed, rho=rho_n, rho_m=rho_m)
        out["current_common"] = {}
        for fold in current_folds:
            du, yu = refine_many(ny, dens[:, select], fold)
            out["current_common"][fold] = dict(dens=yu, speed=np.hypot(du["xp"][0], du["xp"][1]),
                                          rho=(np.hypot(du["ox"], du["oy"]) if cornered else np.full(N * fold, np.inf)), rho_m=mask_node(geo, N * fold))
    perim, area = geo_measures(geo)
    out.update(perimeter=perim, area=area, kappa=ny.condition(pol), cornered=bool(cornered), t_build=t_build, t_total=time.time() - t0, peak_GB=_peak_GB())
    return out


def nystrom_pipeline(case, phi0_extra, measurement, levels=(2.0 / 3.0, 1.0, 1.5), eta2=2.0, threads=4, current=True, extra_levels=(), scale=1.0, **kw):
    """Three levels (N/1.5, N, 1.5N) + second η (at the base level). Returns: base solution + delta dict + record.
    scale: factor of the node rule (raised when a gate fails); the three levels scale together.
    extra_levels: deliberately UNDER-RESOLVED factors (e.g. 0.2, 0.3, 0.45; not scaled). For each, the indicators and an error proxy against the fine solution
    are recorded (data for the finding 'indicators are not error measures').
    Current (delta['current']): the levels are compared on a common grid (N/1.5 ↔ N: 2N; N ↔ 1.5N: 3N; the shifted nodes are not nested, so
    the solved density is moved by trigonometric interpolation); the η difference directly on the same nodes."""
    box = case["polarization"]
    coarse_c, medium, fine_c = levels
    folds = {coarse_c: (3,), medium: (2, 3), fine_c: (2,)} if current else {}
    R = {c: nystrom_run(case, phi0_extra, measurement, factor=c * scale, threads=threads, indicator=(c == medium), current=(current and c == medium),
                        current_folds=folds.get(c, ()), **kw) for c in levels}
    coarse, tab, fine = (R[c] for c in levels)
    Re = nystrom_run(case, phi0_extra, measurement, factor=medium * scale, eta_fold=eta2, threads=threads, indicator=False, current_folds=((2,) if current else ()), **kw)

    def diff(A, B):
        return dict(far=max(brms(A["F"], B["F"]), brms_column(A["F_extra"], B["F_extra"])), near=max(brms_column(A["us"][s], B["us"][s]) for s in B["us"]))

    delta = dict(self=diff(tab, fine), self_coarse=diff(coarse, tab), eta=diff(Re, tab))
    # indicators at 8 angles with the SAME definition as for the second solver (Nystrom side)
    tab["indicators"].update(indicators8(tab["F_extra"], phi0_extra))
    if current:
        cornered = tab["cornered"]
        da = {}

        def common(A, foldA, B, foldB):
            a_, b_ = A["current_common"][foldA], B["current_common"][foldB]
            if a_["dens"].shape != b_["dens"].shape:
                return None                                       # node counts not exactly 2:3 (round-off at an enlarged scale): no comparison possible
            return current_meas(a_["dens"], b_["dens"], b_["speed"], b_["rho"], box, full_valid=(box == "TE" or not cornered), rho_m=b_["rho_m"])

        da["self"] = common(tab, 3, fine, 2)
        da["self_coarse"] = common(coarse, 3, tab, 2)
        da["eta"] = current_meas(Re["current_raw"]["dens"], tab["current_raw"]["dens"], tab["current_raw"]["speed"], tab["current_raw"]["rho"], box, rho_m=tab["current_raw"]["rho_m"])
        delta["current"] = da
    record = dict(N=tab["N"], N_coarse=coarse["N"], N_fine=fine["N"], M0=tab["M0"], p=tab["p"], eta=tab["eta"], eta2=Re["eta"], n_edge=tab["n_edge"], node_scale=scale,
                 kappa=tab["kappa"], time_s=sum(r["t_total"] for r in (coarse, tab, fine, Re)), peak_GB=_peak_GB())
    if extra_levels:
        c2 = []
        for c in extra_levels:
            r = nystrom_run(case, phi0_extra, measurement, factor=c, threads=threads, indicator=True, **kw)
            r["indicators"].update(indicators8(r["F_extra"], phi0_extra))
            c2.append(dict(factor=c, N=r["N"], error_proxy=diff(r, fine), indicators=r["indicators"]))
        record["c2_levels"] = c2
    for r in (coarse, fine, Re):
        r.pop("current_common", None); r.pop("current_raw", None)
    tab.pop("current_common", None); tab.pop("current_raw", None)
    return tab, delta, record


# ============================================================ exact solution (Tier 0)
def exact_pipeline(case, tab, phi0_extra, measurement, current=True):
    """Circle: Nystrom ↔ 30-digit series (mpmath). Far field over the whole matrix (for the circle F[i, j] = f(φ_i − φ0_j)); near field on the ring;
    surface density at 8 incidence angles on all nodes (`exact_circle_current_mp`)."""
    from ..exact.circle import exact_circle_mp, exact_circle_current_mp
    ka, pol = case["ka"], case["polarization"]
    M0 = tab["M0"]
    t0 = time.time()
    rho_k = float(K * np.hypot(measurement[0]["ring"][0][0], measurement[0]["ring"][1][0]))
    phi_c = np.arctan2(measurement[0]["ring"][1], measurement[0]["ring"][0])
    psi_y = (phi_c[:, None] - np.asarray(phi0_extra)[None, :])
    psi_f = PHI_1440[:, None] - np.asarray(phi0_extra)[None, :]
    ex = exact_circle_mp(ka, pol, psi=np.r_[tab["phi"][: M0 // 2 + 1], psi_f.ravel()], rho_k=rho_k, psi_rho=psi_y.ravel())
    half = ex["f"][: M0 // 2 + 1]
    full = np.r_[half, half[1:M0 // 2][::-1]]                     # f(ψ) = f(−ψ)
    i = np.arange(M0)
    F_ex = full[(i[:, None] - i[None, :]) % M0]
    Fx_ex = ex["f"][M0 // 2 + 1:].reshape(psi_f.shape)
    us_ex = ex["us"].reshape(psi_y.shape)
    d = dict(far=max(brms(tab["F"], F_ex), brms_column(tab["F_extra"], Fx_ex)), near=brms_column(tab["us"]["ring"], us_ex))
    out = dict(F=F_ex, F_extra=Fx_ex, us=us_ex, Nt=ex["Nt"], queue=ex["queue"], tau=ex["tau"], dps=ex["dps"])
    da = None
    if current and "current_extra" in tab:
        ae = tab["current_extra"]
        psi_a = np.arctan2(ae["y"], ae["x"])[:, None] - np.asarray(phi0_extra)[None, :]
        exa = exact_circle_current_mp(ka, pol, psi_a.ravel())
        dens_ex = exa["density"].reshape(psi_a.shape)
        out["current_solved"] = dens_ex * ae["speed"][:, None] if pol == "TM" else dens_ex          # solved form (TM: ψ|x'|)
        da = current_meas(ae["dens"], out["current_solved"], ae["speed"], ae["rho"], pol, rho_m=ae.get("rho_m"))
    out["time_s"] = time.time() - t0
    return d, out, da


# ============================================================ FEM
def fem_pipeline(case, phi0_extra, measurement, nthreads=8, memory_limit=12.0, lower=True, setting=None, orders=(1, 2), pml_factor=0.8, ref=None, boundary=None):
    """Base FEM run + reduced-setting runs. Not run if the memory estimate (lower bound) exceeds the limit. Returns: dict (ran, F, us, delta_F, record).
    ref      = dict(F (1440 × m), us {collection: …}): Nystrom solution; if given, the difference of EVERY FEM run (base and reduced settings) to Nystrom is recorded.
    boundary = dict(x, y, nx, ny, speed, rho, dens (solved Nystrom density, N × m)): surface-current comparison (TE: u trace, TM: ∂u/∂n).
    Every run also records the FEM indicators themselves (`indicators8`)."""
    from ..fem.fem_general import fem_run, base_setting, reduced_settings
    g, ka, pol = case["geometry"], case["ka"], case["polarization"]
    base = dict(base_setting(g, ka) if setting is None else setting)
    dry = fem_run(g, ka, pol, phi0_extra, None, setting=base, nthreads=nthreads, dry=True)
    lower_GB, upper_GB = dry["memory_estimate_GB"]
    out = dict(ran=False, ndof=dry["ndof"], memory_estimate_GB=[lower_GB, upper_GB], setting=base)
    if lower_GB > memory_limit:
        out["reason"] = f"memory estimate {lower_GB:.1f}–{upper_GB:.1f} GB > {memory_limit:g} GB"
        return out
    points = measurement[0]
    names = list(points)
    X = np.concatenate([points[s][0] for s in names]); Y = np.concatenate([points[s][1] for s in names])
    split = np.cumsum([0] + [len(points[s][0]) for s in names])
    snr = None
    if boundary is not None:
        # boundary values of the incident field (SHARED definition layer): u_i in TE, ∂u_i/∂n in TM; FEM gives the scattered field, total = scattered + incident
        c0, s0 = np.cos(np.asarray(phi0_extra))[None, :], np.sin(np.asarray(phi0_extra))[None, :]
        ui = np.exp(1j * K * (boundary["x"][:, None] * c0 + boundary["y"][:, None] * s0))
        incoming = ui if pol == "TE" else 1j * K * (boundary["nx"][:, None] * c0 + boundary["ny"][:, None] * s0) * ui
        snr = (boundary["x"], boundary["y"], boundary["nx"], boundary["ny"])

    def run(setting_):
        o = fem_run(g, ka, pol, phi0_extra, PHI_1440, near=(X, Y), setting=setting_, nthreads=nthreads, boundary=snr)
        us = {s: o["us_near"][split[i]:split[i + 1]] for i, s in enumerate(names)}
        cur = None
        if snr is not None and o.get("boundary") is not None:
            total = o["boundary"] + incoming
            cur = total * boundary["speed"][:, None] if pol == "TM" else total          # solved form (TM: ψ|x'|)
        measure = dict(ind=indicators8(o["F"], phi0_extra))
        if ref is not None:
            measure["nys"] = dict(far=brms_column(o["F"], ref["F"]), near=max(brms_column(us[s], ref["us"][s]) for s in names))
        if cur is not None:
            measure["current_nys"] = current_meas(cur, boundary["dens"], boundary["speed"], boundary["rho"], pol, rho_m=boundary.get("rho_m"))
            if np.any(np.isfinite(boundary["rho"])):                         # cornered: the same difference at several FIXED mask radii (λ), so the radius can be changed later
                measure["current_nys_radius"] = {f"{r:g}": current_meas(cur, boundary["dens"], boundary["speed"], boundary["rho"], pol, rho_m=np.full(len(boundary["rho"]), r))["outside_corners"]
                                            for r in MASK_RADII}
        return o, us, cur, measure

    o, us, cur, measure = run(base)
    out.update(ran=True, F=o["F"], us=us, current=cur, record={k: v for k, v in o.items() if k not in ("F", "us_near", "boundary", "boundary_found", "boundary_shift")}, **measure)
    if o.get("boundary_shift") is not None:
        out["record"]["boundary_shifted"] = int(np.sum(o["boundary_shift"] > 0)); out["record"]["boundary_not_found"] = int(np.sum(~o["boundary_found"]))
        # largest shift (λ): at a shifted point the trace is read at distance d from the surface; relative effect ≈ d / R in TM (R: local radius of curvature), ≈ k d in TE
        out["record"]["boundary_shift_max"] = float(np.max(o["boundary_shift"])) if len(o["boundary_shift"]) else 0.0
    if o.get("boundary_error"):
        out["record"]["boundary_error"] = o["boundary_error"]
    dF = {}
    if lower:
        for label, category, setting_ in reduced_settings(g, base, pml_factor=pml_factor, orders=orders):
            oa, usa, cur_a, meas_a = run(setting_)
            dF[label] = dict(category=category, far=brms_column(oa["F"], o["F"]), near=max(brms_column(usa[s], us[s]) for s in names),
                              ndof=oa["ndof"], t_total=oa["t_total"], peak_GB=oa["peak_GB"], **meas_a)
            if cur_a is not None and cur is not None:
                dF[label]["current"] = current_meas(cur_a, cur, boundary["speed"], boundary["rho"], pol, rho_m=boundary.get("rho_m"))
            del oa, usa, cur_a
    out["delta_F_detail"] = dF
    out["peak_GB"] = _peak_GB()
    return out


def delta_F_select(dF, order=ORDER):
    """δ_F: largest of the selected order reduction + PML + geometry differences (per field)."""
    select = [v for e, v in dF.items() if v["category"] != "p" or e == order]
    if not select:
        return None
    return dict(far=max(v["far"] for v in select), near=max(v["near"] for v in select))


def delta_F_current_select(dF, order=ORDER):
    select = [v["current"] for e, v in dF.items() if (v["category"] != "p" or e == order) and v.get("current")]
    return _current_large(select) if select else None


# ============================================================ full pipeline
def case_run(case, fem=True, nthreads=8, threads=4, memory_limit=12.0, order=ORDER, current=True, phi0_extra=None, extra_levels=(), growth=2, tighten=True,
             orders=(1, 2), fem_info=None):
    """Full verification record of one case. Returns: record (with arrays). Written to HDF5 with `benchmark.h5io.write`.
    With fem=False, a given `fem_info` (dict: reason, [memory_estimate_GB], [ndof]) is written to the record as 'FEM not run' information (by the driver, from the dry-estimate
    cache: a case above the memory limit does not repeat the dry run; in the ka = 400 slice FEM is not attempted at all)."""
    from ...benchmark.schema import incidence_angles, measurement_points
    t0 = time.time()
    box = case["polarization"]
    phi0_extra = incidence_angles(case) if phi0_extra is None else np.asarray(phi0_extra, float)
    measurement = measurement_points(case)
    # if a gate fails the node count is raised by 1.5 times (at most twice); if it still fails, the tier assignment gives a rejection
    history = []
    for scale in (1.0, 1.5, 2.25)[: 1 + max(0, int(growth))]:
        tab, delta, nk = nystrom_pipeline(case, phi0_extra, measurement, threads=threads, current=current, extra_levels=extra_levels, scale=scale)
        passed, remaining = gates(tab["indicators"])
        history.append(dict(scale=scale, N=nk["N"], gates_passed=passed, failed_gates=remaining))
        if passed:
            break
    nk["growth_history"] = history
    record = dict(case=case, phi0_extra=phi0_extra, point_xy={s: np.c_[X, Y] for s, (X, Y) in measurement[0].items()}, nystrom=tab, delta=delta,
                 solvers=dict(nystrom=dict(nk, commit=engine_commit())))
    delta["tau"] = 0.0
    if case["geometry"]["kind"] == "circle":
        dk, ex, dka = exact_pipeline(case, tab, phi0_extra, measurement, current=current)
        delta["exact"] = dk; delta["tau"] = ex["tau"]
        if dka is not None:
            delta.setdefault("current", {})["exact"] = dka
        record["exact"] = ex
    if fem:
        ref = dict(F=tab["F_extra"], us=tab["us"])
        boundary = tab.get("current_extra") if current else None

        def process(f):
            """Feeds the FEM result into the delta dict; returns: bar of the Tier 1 formula (worse of the two fields)."""
            usf = f["us"]
            delta["cross_detail"] = dict(far=brms_column(f["F"], tab["F_extra"]), near={s: brms_column(usf[s], tab["us"][s]) for s in usf})
            delta["cross_nys_reference"] = True
            dc = dict(far=delta["cross_detail"]["far"], near=max(delta["cross_detail"]["near"].values()))
            delta["F"] = delta_F_select(f["delta_F_detail"], order)
            delta["F_detail"] = f["delta_F_detail"]
            record["solvers"]["fem"] = dict(f["record"], commit=engine_commit(), delta_F_order=order, ind=f.get("ind"), peak_GB_pipeline=f.get("peak_GB"))
            # geometry diagnostic: perimeter and area of the two solvers
            record["geometry_diagnostics"] = dict(perimeter_nys=tab["perimeter"], perimeter_fem=f["record"]["perimeter_fem"], area_nys=tab["area"], area_fem=f["record"]["area_fem"],
                                            perimeter_diff=abs(f["record"]["perimeter_fem"] / tab["perimeter"] - 1), area_diff=abs(f["record"]["area_fem"] / tab["area"] - 1))
            if "exact" in delta:
                # in a Tier 0 case the Tier 1 formula is also computed (calibration of the bar against the true error); the true FEM error is recorded too
                ex = record["exact"]
                delta["fem_exact"] = dict(far=brms_column(f["F"], ex["F_extra"]), near=brms_column(usf["ring"], ex["us"]))
                delta["tier1_formula"] = dict(far=dc["far"] + delta["F"]["far"], near=dc["near"] + delta["F"]["near"])
                delta["cross_tier0"] = dc
                delta.pop("cross", None)
            else:
                delta["cross"] = dc
            # surface current: FEM boundary trace ↔ Nystrom; current counterpart of δ_F; true error of the FEM trace for the circle
            if f.get("current_nys") is not None:
                da = delta.setdefault("current", {})
                da["cross"] = f["current_nys"]
                if f.get("current_nys_radius") is not None:
                    da["cross_radius"] = f["current_nys_radius"]         # FEM trace ↔ Nystrom at fixed mask radii (λ); rule: `corner_mask`
                da["F"] = delta_F_current_select(f["delta_F_detail"], order)
                if "exact" in record and "current_solved" in record["exact"] and f.get("current") is not None:
                    da["fem_exact"] = current_meas(f["current"], record["exact"]["current_solved"], boundary["speed"], boundary["rho"], box, rho_m=boundary.get("rho_m"))
            return max(dc["far"] + delta["F"]["far"], dc["near"] + delta["F"]["near"])

        f = fem_pipeline(case, phi0_extra, measurement, nthreads=nthreads, memory_limit=memory_limit, ref=ref, boundary=boundary, orders=orders)
        record["fem"] = f
        if f["ran"]:
            bar = process(f)
            if tighten and bar > THRESHOLDS["tier1"]:
                # if Tier 1 does not hold, the FEM setting is tightened ONCE (the summary of the first pass stays in the record)
                from ..fem.fem_general import tight_setting
                first = dict(setting=f["setting"], ndof=f["ndof"], tier1_bar=bar, cross=delta.get("cross") or delta.get("cross_tier0"), F=delta["F"],
                           F_detail=f["delta_F_detail"], fem_exact=delta.get("fem_exact"), ind=f.get("ind"), current=dict(delta.get("current") or {}), peak_GB=f.get("peak_GB"))
                f.pop("F", None); f.pop("us", None); f.pop("current", None)
                f2 = fem_pipeline(case, phi0_extra, measurement, nthreads=nthreads, memory_limit=memory_limit, setting=tight_setting(case["geometry"], case["ka"], first["setting"]),
                             ref=ref, boundary=boundary, orders=orders)
                record["fem_first"] = first
                if f2["ran"]:
                    record["fem"] = f2
                    first["tightening"] = dict(ran=True, setting=f2["setting"], tier1_bar=process(f2))
                else:
                    first["tightening"] = dict(ran=False, reason=f2.get("reason"), setting=f2["setting"], memory_estimate_GB=f2["memory_estimate_GB"])
    elif fem_info:
        record["fem"] = dict(ran=False, **fem_info)
    ka_ = tier_assign(delta, tab["indicators"], pol=box, cornered=tab["cornered"])
    # corner-exponent check: a FLAG; does not change the tier
    ku = tab.pop("corner_exponent", None)
    if ku is not None:
        record["corner_exponent"] = ku
        consistent, mark, status = corner_exponent_flag(ku)
        ka_["corner_exponent_deviation"] = ku.get("deviation"); ka_["corner_exponent_consistent"] = consistent; ka_["corner_exponent_status"] = status
        ka_["corner_exponent_no_data"] = ku.get("no_data"); ka_["corner_exponent_info_deviation"] = ku.get("info_deviation")
        if mark:
            ka_["flags"].append(mark)
    if tab["cornered"]:
        ka_["corner_mask"] = dict(rho_lambda=RHO_CORNER, edge_ratio=RHO_EDGE, rule="rho_m = min(rho_lambda * lambda, edge_ratio * min(two adjacent edges)); a node enters the measure when its distance to the anchor corner is >= rho_m")
    record["verification"] = dict(ka_, thresholds=dict(THRESHOLDS), date=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=f"{platform.machine()} {platform.system()} {platform.release()}",
                              time_s=time.time() - t0, peak_GB=_peak_GB())
    return record
