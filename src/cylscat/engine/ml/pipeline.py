"""ML case pipeline: a SIMPLIFIED composition of the core verification pipeline (`verification/pipeline.py`) for the ML set.

The core pipeline is UNCHANGED; the functions here call its parts (`nystrom_pipeline`, `exact_pipeline`, `fem_pipeline`, `tier_assign`, measures). Differences:
  1. FEM runs at 4 incidence angles (8 in the core set). The angles come from the common definition layer (`schema.incidence_angles`): for a polygon the general
     angle 0.3 rad, grazing along the longest edge, bisector of the sharpest corner, cavity mouth / most concave corner (otherwise seeded random per shape);
     for a smooth curve 0.3, 0, π/2 and seeded random.
  2. ALL reduced FEM settings run in every case: order p − 1, weak PML (α0 → 0.8 α0) and half the spline nodes on a Fourier curve. The function called
     is the core one (`verification.pipeline.fem_pipeline`, `orders=(1,)`: setting of the production driver), so
         δ_F = max(p − 1 difference, PML difference, [Fourier: geometry difference])                (core definition of δ_F; all MEASURED, the stamp uses the measured value)
     The table of the worst differences measured in the core set at the same ka (`margin_table.py`, frozen `benchmark/ml_fem_margin_v1.json`) is only a CROSS CHECK:
     `delta.F_margin` (table), `delta.F_margin_check` (measured per reduced-setting category ↔ table), `delta.F_tabulated` (old rule: max(measured p − 1, table margin))
     are in the record; the tier under the old rule is in `simplification.other_combination.table_with_margin`. The ONLY simplification is item 1 (4 angles).
  3. For ka ≤ 20, near-field grid (task Y-geo): 128², [−1.6a, 1.6a]², 8 random φ0 seeded by the case identifier. The densities need no extra solve:
     the 8 angles are given to the Nystrom pipeline together with the FEM angles (same LU). Two measurement sets from the grid (`grid`, `grid_near`) go to both
     solvers, so the field at the grid points enters the near-field tier (at the points inside the FEM air region, at the 4 FEM angles).
The Nystrom side is the same as in the core set: three levels + second η, all indicators, full far-field matrix (task U), surface density at 32 φ0 (task J),
corner mask and corner exponent flag, nodes × 1.5 when a gate fails (at most twice), one FEM tightening when Tier 1 is not met.

`simplify=False`: one-to-one composition of the core pipeline (8 angles, no grid and no table record). For TESTING only: same result as `case_run`.
"""
import time, platform, copy
import numpy as np
from ..verification import pipeline as H
from ..verification.tiers import tier_assign, gates, corner_exponent_flag, THRESHOLDS
from ..verification.corners import RHO_CORNER, RHO_EDGE
from ..bie.geometry import geo_build, node_rule
from . import grid as GRD
from . import margin_table as PT

K = 2 * np.pi
N_FEM = 4
N_GRID = 8
KA_GRID_UPPER = 20.0
R_SAMPLE_MARGIN = 0.6      # λ; grid sample ρ ≤ a + 0.6λ (FEM air region a + 0.75λ: `fem_general.base_setting` d_air)
FAMILY_KIND = dict(smooth="smooth", polygon="polygon", sharp="polygon", cavity="cavity")


def ml_incidence_angles(case):
    """The 4 incidence angles of the FEM comparison: subset of `schema.incidence_angles` (8 angles). Polygon: [general 0.3, grazing along the longest edge,
    bisector of the sharpest corner, cavity mouth | most concave corner | seeded random]; smooth curve: [0.3, 0, π/2, seeded random]."""
    from ...benchmark.schema import incidence_angles
    L = incidence_angles(case, 8)
    return L[[0, 1, 4, 5]] if case["geometry"]["kind"] == "polygon" else L[[0, 1, 2, 5]]


def grid_angles(case, n=N_GRID):
    """The n random incidence angles of task Y-geo, seeded by the case identifier (uniform in [0, 2π))."""
    return np.random.default_rng([int(case["case_id"], 16), 20261126]).uniform(0.0, 2 * np.pi, n)


def kind_name(case):
    """Category for the family-based margin table (record only): from the ML subfamily; for a core shape (task Y-φ0) from the family."""
    if case.get("subfamily"):
        return FAMILY_KIND[case["subfamily"]]
    return PT.KIND[case["family"]]


MEASURES = ("full", "outside_corners", "weighted")


def margin_check(dF, margin):
    """Cross check of the table margin: per reduced-setting category (pml, geo), the difference MEASURED in this case ↔ the worst difference measured in
    the core set at the same ka (general and family-based). `table_enough`: measured ≤ table (in both the far and the near field). With current measures, the same comparison under `current`."""
    out = {}
    for category in ("pml", "geo"):
        meas = [(e, v) for e, v in dF.items() if v["category"] == category]
        if not meas or category not in margin["general"]["detail"]:
            continue
        e, v = meas[0]
        d = dict(label=e, measured=dict(far=v["far"], near=v["near"]))
        if v.get("current"):
            d["measured"]["current"] = {o: v["current"].get(o) for o in MEASURES}
        for name in ("general", "family"):
            t = margin[name]["detail"][category]
            d["table_" + name] = dict(far=t["far"], near=t["near"], current=t["current"], n=t["n"])
            d["ratio_" + name] = {x: (None if not t[x] else v[x] / t[x]) for x in ("far", "near")}
            d["table_enough_" + name] = bool(all(t[x] is not None and v[x] <= t[x] for x in ("far", "near")))
            if v.get("current"):
                d["ratio_" + name]["current"] = {o: (None if (v["current"].get(o) is None or not t["current"].get(o)) else v["current"][o] / t["current"][o]) for o in MEASURES}
        out[category] = d
    return out


def _large(*L):
    L = [x for x in L if x is not None]
    return max(L) if L else None


def ml_case_run(case, fem=True, nthreads=2, threads=2, memory_limit=12.0, order=H.ORDER, current=True, growth=2, tighten=True,
                simplify=True, grid=None, fem_info=None, ny_freeze=False):
    """Full record of one ML case (with arrays). Written to HDF5 with `ml.record.write`.
    grid: None → the simplified pipeline produces a grid when ka ≤ 20. ny_freeze: the geometry holder of the base level is returned too (for the task Y-φ0 slice)."""
    from ...benchmark.schema import incidence_angles, measurement_points
    t0 = time.time()
    duration = {}
    box, ka = case["polarization"], float(case["ka"])
    a = ka / K
    if grid is None:
        grid = bool(simplify and ka <= KA_GRID_UPPER + 1e-9)
    phi0_fem = ml_incidence_angles(case) if simplify else incidence_angles(case)
    phi0_y = grid_angles(case) if grid else np.zeros(0)
    phi0_extra = np.r_[phi0_fem, phi0_y]
    m = len(phi0_fem)
    measurement = measurement_points(case)
    trace = None
    if grid:
        t1 = time.time()
        X, Y = GRD.grid_xy(a)
        d = GRD.flagged_distance(geo_build(case["geometry"], a, 16), X, Y)
        mask = d >= GRD.D_MASK * a
        No, Do, Io = GRD.sample_select(case, a, X, Y, d, mask, a + R_SAMPLE_MARGIN, np.random.default_rng([int(case["case_id"], 16), 20261127]))
        measurement[0].update(No); measurement[1].update(Do)
        trace = dict(X=X, Y=Y, d=d, mask=mask, samples=Io)
        duration["grid_prep"] = time.time() - t1
    # ---- Nystrom (same as the core set): nodes × 1.5 when a gate fails, at most twice
    t1 = time.time()
    history = []
    for scale in (1.0, 1.5, 2.25)[: 1 + max(0, int(growth))]:
        tab, delta, nk = H.nystrom_pipeline(case, phi0_extra, measurement, threads=threads, current=current, scale=scale)
        passed, remaining = gates(tab["indicators"])
        history.append(dict(scale=scale, N=nk["N"], gates_passed=passed, failed_gates=remaining))
        if passed:
            break
    nk["growth_history"] = history
    duration["nystrom"] = time.time() - t1
    record = dict(case=case, phi0_extra=phi0_extra, phi0_fem=phi0_fem, phi0_grid=phi0_y, point_xy={s: np.c_[X_, Y_] for s, (X_, Y_) in measurement[0].items()}, nystrom=tab, delta=delta,
                 solvers=dict(nystrom=dict(nk, commit=H.engine_commit())))
    delta["tau"] = 0.0
    if case["geometry"]["kind"] == "circle":
        t1 = time.time()
        dk, ex, dka = H.exact_pipeline(case, tab, phi0_extra, measurement, current=current)
        delta["exact"] = dk; delta["tau"] = ex["tau"]
        if dka is not None:
            delta.setdefault("current", {})["exact"] = dka
        record["exact"] = ex
        duration["exact"] = time.time() - t1
    margin = PT.margin(ka, box, kind_name(case), case["geometry"]["kind"] == "fourier") if simplify else None
    if fem:
        t1 = time.time()
        ref = dict(F=tab["F_extra"][:, :m], us={s: u[:, :m] for s, u in tab["us"].items()})
        boundary = None
        if current and tab.get("current_extra") is not None:
            boundary = dict(tab["current_extra"]); boundary["dens"] = boundary["dens"][:, :m]

        def run_fem(setting=None):
            # the core function with the setting of the production driver (p − 1, weak PML, half spline on Fourier); the only ML difference is the angle count (phi0_fem: 4)
            return H.fem_pipeline(case, phi0_fem, measurement, nthreads=nthreads, memory_limit=memory_limit, setting=setting, ref=ref, boundary=boundary, orders=(1,))

        def process(f):
            """Puts the FEM result into the delta dict (same steps as the core `case_run.process` + margin); returns: error bar of the Tier 1 formula (worse of the two fields)."""
            usf = f["us"]
            delta["cross_detail"] = dict(far=H.brms_column(f["F"], ref["F"]), near={s: H.brms_column(usf[s], ref["us"][s]) for s in usf})
            delta["cross_nys_reference"] = True
            dc = dict(far=delta["cross_detail"]["far"], near=max(delta["cross_detail"]["near"].values()))
            delta["F"] = H.delta_F_select(f["delta_F_detail"], order)          # same as the core set: the largest measured reduced-setting difference
            if simplify:
                g, al = margin["general"], margin["family"]
                p1 = f["delta_F_detail"].get(order) or {}
                delta["F_margin"] = dict(general=g, family=al, source_ka=margin["source_ka"], version=margin["version"], role="cross check; the tier is assigned with the measured delta_F")
                delta["F_margin_check"] = margin_check(f["delta_F_detail"], margin)
                # old rule: PML and geometry are not run, the table margin takes their place → max(measured p − 1, margin). Comparison record only.
                delta["F_tabulated"] = dict(far=_large(p1.get("far"), g["far"]), near=_large(p1.get("near"), g["near"]))
                # cross difference + δ_F per measurement set (δ_F is the LARGEST over the sets: the core function keeps no per-set detail). Sets: 'ring' (ρ = a + 0.5λ;
                # the core set), 'cavity' for a cavity, grid samples 'grid' and 'grid_near'. Shows which set determines the cross difference.
                delta["near_set_bar"] = {s_: delta["cross_detail"]["near"][s_] + delta["F"]["near"] for s_ in delta["cross_detail"]["near"]}
            delta["F_detail"] = f["delta_F_detail"]
            record["solvers"]["fem"] = dict(f["record"], commit=H.engine_commit(), delta_F_order=order, ind=f.get("ind"), peak_GB_pipeline=f.get("peak_GB"))
            record["geometry_diagnostics"] = dict(perimeter_nys=tab["perimeter"], perimeter_fem=f["record"]["perimeter_fem"], area_nys=tab["area"], area_fem=f["record"]["area_fem"],
                                            perimeter_diff=abs(f["record"]["perimeter_fem"] / tab["perimeter"] - 1), area_diff=abs(f["record"]["area_fem"] / tab["area"] - 1))
            if "exact" in delta:
                ex = record["exact"]
                delta["fem_exact"] = dict(far=H.brms_column(f["F"], ex["F_extra"][:, :m]), near=H.brms_column(usf["ring"], ex["us"][:, :m]))
                delta["tier1_formula"] = dict(far=dc["far"] + delta["F"]["far"], near=dc["near"] + delta["F"]["near"])
                delta["cross_tier0"] = dc
                delta.pop("cross", None)
            else:
                delta["cross"] = dc
            if f.get("current_nys") is not None:
                da = delta.setdefault("current", {})
                da["cross"] = f["current_nys"]
                if f.get("current_nys_radius") is not None:
                    da["cross_radius"] = f["current_nys_radius"]
                da["F"] = H.delta_F_current_select(f["delta_F_detail"], order)        # same as the core set (measured)
                Fp1 = (f["delta_F_detail"].get(order) or {}).get("current")
                if simplify and Fp1 is not None:                                # old rule (comparison record): max(measured p − 1, table margin)
                    da["F_tabulated"] = {o: (None if Fp1.get(o) is None else _large(Fp1[o], margin["general"]["current"].get(o))) for o in MEASURES}
                if "exact" in record and "current_solved" in record["exact"] and f.get("current") is not None:
                    da["fem_exact"] = H.current_meas(f["current"], record["exact"]["current_solved"][:, :m], boundary["speed"], boundary["rho"], box, rho_m=boundary.get("rho_m"))
            return max(dc["far"] + delta["F"]["far"], dc["near"] + delta["F"]["near"])

        f = run_fem()
        record["fem"] = f
        if f["ran"]:
            bar = process(f)
            if tighten and bar > THRESHOLDS["tier1"]:
                from ..fem.fem_general import tight_setting
                first = dict(setting=f["setting"], ndof=f["ndof"], tier1_bar=bar, cross=delta.get("cross") or delta.get("cross_tier0"), F=delta["F"],
                           F_detail=f["delta_F_detail"], fem_exact=delta.get("fem_exact"), ind=f.get("ind"), current=dict(delta.get("current") or {}), peak_GB=f.get("peak_GB"))
                f.pop("F", None); f.pop("us", None); f.pop("current", None)
                f2 = run_fem(tight_setting(case["geometry"], case["ka"], first["setting"]))
                record["fem_first"] = first
                if f2["ran"]:
                    record["fem"] = f2
                    first["tightening"] = dict(ran=True, setting=f2["setting"], tier1_bar=process(f2))
                else:
                    first["tightening"] = dict(ran=False, reason=f2.get("reason"), setting=f2["setting"], memory_estimate_GB=f2["memory_estimate_GB"])
        duration["fem"] = time.time() - t1
    elif fem_info:
        record["fem"] = dict(ran=False, **fem_info)
    ka_ = tier_assign(delta, tab["indicators"], pol=box, cornered=tab["cornered"])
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
    if simplify:
        fk = record.get("fem") or {}
        dF = (fk.get("delta_F_detail") or {}) if fk.get("ran") else {}
        sd = dict(collection="ml", scope="reduced verification of the machine-learning set", fem_incidence_angle=int(m), fem_incidence_angle_core=8,
                  fem_reduced_setting=sorted(dF), fem_reduced_setting_core=["p-1", "pml", "spl/2 (Fourier)"],
                  delta_F_rule="same as the core set: delta_F = max(measured p-1, measured weak PML, [Fourier: measured half spline]); the only simplification is the number of FEM angles of incidence (4)",
                  margin_table=margin["version"], margin_source_ka=margin["source_ka"], margin_role="cross check only (delta.F_margin, delta.F_margin_check); not used for the tier assignment",
                  margin_general=dict(far=margin["general"]["far"], near=margin["general"]["near"], current=margin["general"]["current"]),
                  grid=bool(grid), grid_incidence_angle=int(len(phi0_y)), grid_tier="the grid samples (grid, grid_near) enter the near-field tier",
                  nystrom="same as the core set (three levels + second eta, full far-field matrix, current at 32 phi0)")
        if fk.get("ran") and delta.get("F_margin_check") is not None:
            pd = delta["F_margin_check"]
            sd["margin_check"] = {sn: dict(table_enough_general=x["table_enough_general"], table_enough_family=x["table_enough_family"], ratio_general=x["ratio_general"]) for sn, x in pd.items()}
        if fk.get("ran") and delta.get("F_tabulated") and (delta.get("cross") or delta.get("cross_tier0")):
            # tier under the old rule (no PML / geometry runs, table margin instead): same measurement, only δ_F changes. `tier_assign` is a pure function of delta.
            dt = copy.deepcopy({k_: v_ for k_, v_ in delta.items() if k_ not in ("F_detail", "F_margin", "F_margin_check")})
            dt["F"] = delta["F_tabulated"]
            if dt.get("current") and dt["current"].get("F_tabulated") is not None:
                dt["current"]["F"] = dt["current"]["F_tabulated"]
            kt = tier_assign(dt, tab["indicators"], pol=box, cornered=tab["cornered"])
            sd["other_combination"] = dict(table_with_margin={x: kt.get(x) for x in ("tier", "tier_far", "tier_near", "tier_current", "error_bar", "error_bar_far",
                                                                                  "error_bar_near", "error_bar_current", "error_bar_current_fem")})
        record["simplification"] = sd
    # ---- near-field grid (task Y-geo): base-level density, no extra solve
    if grid:
        t1 = time.time()
        geo = geo_build(case["geometry"], a, tab["p"])
        N = int(node_rule(geo, K, 1.0 * nk["node_scale"]))
        assert N == tab["N"], (N, tab["N"])
        keep = GRD.Holder(geo, N, K)
        ae = tab["current_extra"]
        assert np.array_equal(keep.d["ax"] + keep.d["ox"], ae["x"]) and np.array_equal(keep.d["ay"] + keep.d["oy"], ae["y"]), "holder nodes differ from the Nystrom nodes"
        X, Y, mask = trace["X"], trace["Y"], trace["mask"]
        us, folds, d_self = GRD.area(keep, box, ae["dens"][:, m:], X[mask], Y[mask], threads=threads)
        mask_last = mask.copy(); mask_last[mask] = folds > 0
        US = np.zeros((len(phi0_y),) + X.shape, complex)
        US[:, mask] = us.T
        den = {}
        # check 1: per-point fold evaluation at the sample points (FEM angles) ↔ production function (`near_many`, one fold from the smallest distance of the set)
        for name, ix in trace["samples"].items():
            u1, k1, _ = GRD.area(keep, box, ae["dens"][:, :m], X.ravel()[ix], Y.ravel()[ix])
            good = k1 > 0
            den["production_" + name] = (H.brms(u1[good], tab["us"][name][good, :m]) if good.any() else None)
        # check 2: fold × 2 on the near-band sample (grid angles)
        ix = trace["samples"].get("grid_near")
        if ix is not None:
            u1, k1, _ = GRD.area(keep, box, ae["dens"][:, m:], X.ravel()[ix], Y.ravel()[ix])
            u2, k2, _ = GRD.area(keep, box, ae["dens"][:, m:], X.ravel()[ix], Y.ravel()[ix], fold_factor=2)
            good = k1 > 0
            den["fold_two"] = (H.brms(u1[good], u2[good]) if good.any() else None)
        ya = (delta.get("cross_detail") or {}).get("near") or {}
        record["grid"] = dict(us=US, mask=mask_last, phi0=phi0_y, NG=GRD.NG, LK=GRD.LK, d_mask=GRD.D_MASK, summary=dict(
            d_self, outer_point=int(mask_last.sum()), interior_point=int((trace["d"] < 0).sum()), to_boundary_near_dropped=int(((trace["d"] >= 0) & ~mask).sum()), check=den,
            samples={name: int(len(ix)) for name, ix in trace["samples"].items()}, sample_d_min_lambda={name: measurement[1][name] for name in trace["samples"]},
            fem_cross={name: ya.get(name) for name in trace["samples"]},
            us_rms=float(np.sqrt(np.mean(np.abs(us[folds > 0]) ** 2))) if np.any(folds > 0) else None,
            tier="same as tier_near (the measurement sets grid and grid_near enter the near-field tier)"))
        duration["grid"] = time.time() - t1
        if ny_freeze:
            record["_holder"] = keep
    record["time_detail"] = duration
    record["verification"] = dict(ka_, thresholds=dict(THRESHOLDS), date=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=f"{platform.machine()} {platform.system()} {platform.release()}",
                              time_s=time.time() - t0, peak_GB=H._peak_GB())
    return record


def y_phi0_run(case, record, n=None, threads=2, p=16, block=256, block_angle=32):
    """Task Y-φ0 slice (4 fixed shapes × ka ∈ {10, 20, 40} × 2 polarizations; n = 16 · ka random φ0). A new Nystrom solve at the base level
    (same node rule, η = k) → density at n incidence angles → grid. The verification of the case is the `ml_case_run` record (same level, same LU type).
    The angles are processed in blocks of `block_angle`: for points near the boundary the density is carried to fold × N nodes (`refine_many`); with all angles
    in one block this intermediate array (fold N × n) sets the peak memory (measured: U_1, ka = 40, n = 640, without blocks 5.67 GB).
    Returns: dict(us (n × NG × NG), mask, phi0, summary)."""
    from ..bie.nystrom2d import Nystrom
    t0 = time.time()
    box, ka = case["polarization"], float(case["ka"])
    a = ka / K
    n = int(round(16 * ka)) if n is None else int(n)
    phi0 = np.random.default_rng([int(case["case_id"], 16), 20261128]).uniform(0.0, 2 * np.pi, n)
    scale = record["solvers"]["nystrom"]["node_scale"]
    geo = geo_build(case["geometry"], a, p)
    N = int(node_rule(geo, K, 1.0 * scale))
    assert N == record["nystrom"]["N"]
    ny = Nystrom(geo, K, N, eta=K, pole=(box,), store=False, block=block, threads=threads)
    X, Y = GRD.grid_xy(a)
    d = GRD.flagged_distance(geo_build(case["geometry"], a, p), X, Y)
    mask = d >= GRD.D_MASK * a
    US = np.zeros((n,) + X.shape, np.complex64)
    folds = d_self = None
    for b0 in range(0, n, int(block_angle)):
        sl = slice(b0, min(n, b0 + int(block_angle)))
        us, folds_b, d_self = GRD.area(ny, box, ny.solve(box, phi0[sl]), X[mask], Y[mask], threads=threads)
        assert folds is None or np.array_equal(folds, folds_b)      # the refinement fold depends on the geometry only
        folds = folds_b
        straight = np.zeros((us.shape[1], X.size), np.complex64)
        straight[:, mask.ravel()] = us.T
        US[sl] = straight.reshape((-1,) + X.shape)
        del us, straight
    mask_last = mask.copy(); mask_last[mask] = folds > 0
    # check: does the density re-solved with the same LU type reproduce the 8-angle grid of the verified run (first 2 angles)
    den = {}
    if record.get("grid") is not None:
        f8 = record["grid"]["phi0"][:2]
        u8, k8, _ = GRD.area(ny, box, ny.solve(box, f8), X[mask], Y[mask], threads=threads)
        den["with_verified_grid"] = H.brms(u8[k8 > 0], record["grid"]["us"][:2][:, mask].T[k8 > 0])
    return dict(us=US, mask=mask_last, phi0=phi0, NG=GRD.NG, LK=GRD.LK, d_mask=GRD.D_MASK,
                summary=dict(d_self, n=n, N=N, block_angle=int(block_angle), outer_point=int(mask_last.sum()), check=den, time_s=time.time() - t0, peak_GB=H._peak_GB()))
