"""Tier 2 bar test: the TRUE error of v1.0 cases against an independent quadruple-precision reference.

Tested: the Nystrom solution in the v1.0 records (HDF5: `far_8/F`, `far/F`, `near/<collection>/us`, `current/solved|density`) and the δ_s, δ_s,coarse,
δ_η, κ₁ values of the same record (`cases.jsonl`). Nothing is recomputed: the bar candidates are tested with the published numbers.
Reference: `quad_nystrom.Quad` (binary128). Three levels:
  tab     N,     p = 16, η = k    SAME discretization as the tested solution → (tested − tab) = ROUNDING error of the tested solution (no discretization part)
  fine    c · N, p = 16, η = 2k   proxy of the TRUE solution (c = 1.5; 4/3, 5/4 … when it does not fit in memory); (tab − fine) = discretization (+ η) error
                                  in exact arithmetic
  coarse  N/1.5, p = 16, η = k    convergence ratio R = ‖coarse − tab‖ / ‖tab − fine‖ → error of the reference itself ≲ ‖tab − fine‖ / (R − 1)
True error = ‖tested − fine‖ / ‖fine‖ (same measures as the pipeline: largest over the columns; for the current the weights of `pipeline.current_meas`).
Incidence angles: `phi0_8` (far field at 1440 angles, near-field collections) + every fourth of `phi0_32` (8 angles: these columns of the full matrix and the
surface density).
Record keys: "rounding" = tested − tab, "true" = tested − fine, "separation" = tab − fine and "separation_coarse" = coarse − tab (discretization errors in
exact arithmetic).

Usage:
  python run_reference.py --list                          selected cases, levels and memory estimate (does not run)
  python run_reference.py --run [--set name] [--threads 6]  runs in order (one process per case); skips the finished cases
  python run_reference.py --single shape ka pol           one case (in this process)
Output: OUT/k2_reference/quad_reference_cases.jsonl (one line per case, APPENDED).
"""
import os, sys, json, time, subprocess, resource
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "6")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")              # read only; do not lock against a writing process
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(ROOT, "src")); sys.path.insert(0, HERE)
CORE_DATA = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA")), "v1.0")
OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "k2_reference", "quad_reference_cases.jsonl")
EPS = 2.220446049250313e-16
K = 2 * np.pi
LIMIT_GB = 11.0                                                       # estimated peak per process
STORE_DIR = os.path.join(os.environ["CYLSCAT_QUAD_BUILD"], "fine_fields") if os.environ.get("CYLSCAT_QUAD_BUILD") else None      # temporary folder of the stored reference fields (outside the package)

# ---------------------------------------------------------------- case sets (shape, ka list); each one TM + TE
# Selection: every family; ka ∈ {1, 10, 50, 100, 200, 400}; (shape, ka) pairs that are Tier 2 in v1.0 first; hard corners (arrow_300, 20° triangle, 30°
# rhombus, five-pointed star); cavities with large κ₁; Fourier shapes whose FEM solution does not agree (r14, r18, r8).
SETS = {
    # core: reduced scope (1–2 shapes per family, ka ∈ {10, 100, 400}) + hard corners (arrow_300: ka = 400 is not in v1.0 → 10 and 200)
    "core": [("circle", (10, 100, 400)), ("ellipse_4", (10, 100, 400)), ("fourier_r14", (10, 100)), ("fourier_r2", (400,)),
             ("square", (10, 100, 400)), ("arrow_300", (10,)), ("triangle_20", (10, 100, 400)), ("L", (10, 100, 400)),
             ("U_1", (10, 100)), ("neck_1_25", (10, 100)), ("arrow_300", (200,))],
    # resonance: the 5 Tier 2 cases of the resonance slice of v1.0 (ka = ka_peak) + the two resonances with the largest m (Tier 1); the largest Tier 2 bars and the largest κ₁ are here
    "resonance": [("neck_1_50", (9.827593,)), ("neck_2_50", (10.941606,)), ("neck_1_25", (4.352006,)), ("neck_2_25", (6.139361, 7.80755)), ("neck_2_50", (8.750319,)), ("neck_1_50", (6.254339,))],
    # extra 1 (order: first the cornered / cavity shapes at large ka that are Tier 2 in v1.0, then the smooth shapes, then polygons at small ka)
    "extra1": [("neck_1_50", (9.827593,)),
               # the cases with the largest κ₁ first (test of whether the κ₁ε term is needed): U_05_thin ka = 200 TE κ₁ε = 5.3e-8 (Tier 2 in v1.0)
               ("U_05_thin", (200,)), ("neck_2_50", (8.750319,)), ("neck_1_50", (6.254339,)), ("concave_r10", (2,)),
               ("neck_2_50", (10.941606,)), ("neck_1_25", (4.352006,)), ("neck_2_25", (6.139361, 7.80755)),
               # cornered shapes with the highest TE plateau at small ka (Tier 1 in v1.0; m 6e-12 … 3e-11, δ_coarse < δ_s)
               ("arrow_300", (2,)), ("rhombus_30", (1,)), ("U_4", (0.729834,)), ("triangle_20", (1,)),
               # cornered / cavity shapes at large ka that are Tier 2 in v1.0 (κ₁ε from large to small)
               ("neck_1_25", (200,)), ("U_2_thin", (200,)), ("rhombus_30", (200,)), ("U_1", (200,)), ("triangle_40", (200,)), ("polygon_r1", (200,)), ("rectangle_8", (200,)), ("arrow_240", (400,)),
               ("ellipse_4", (200,)), ("fourier_r14", (1, 50, 200)), ("fourier_r18", (10, 200)), ("fourier_r8", (50, 200)), ("star_g1", (10, 400)), ("ellipse_2", (400,)), ("fourier_r6", (200,)),
               ("fourier_r1", (400,)), ("circle", (1, 50, 200)), ("ellipse_4", (1, 50)),
               ("square", (1, 50, 200)), ("L", (1, 50, 200)), ("U_1", (1, 50)), ("triangle_20", (50,)), ("arrow_240", (10,)), ("rectangle_8", (10,)),
               ("neck_1_25", (0.602521,))],
    # final: decisive cases tested IN FULL after the flagged window: the remaining 4 Tier 2 cases of the resonance slice of v1.0 (the largest Tier 2 bars) + the single Tier 1 TM case with a large m (polygon_r2 ka = 200)
    "final": [("neck_2_50", (10.941606,)), ("neck_1_25", (4.352006,)), ("neck_2_25", (6.139361, 7.80755)), ("polygon_r2", (200,))],
    # extra 2: remaining large cases (if time allows)
    "extra2": [("rhombus_30", (10, 400)), ("U_4_thin", (50, 200)), ("neck_2_25", (10, 200)), ("star_5", (10,)), ("arrow_300", (50,)), ("U_1", (400,)), ("rectangle_4", (400,)),
               ("concave_r1", (100,)), ("plus", (200,)), ("U_2", (100,)), ("T", (100,)), ("hexagon", (400,)), ("triangle_20", (200,))],
}


PEAK_FLAG = os.environ.get("CYLSCAT_PEAK_FLAG", os.path.join(os.path.expanduser("~"), ".cache", "cylscat", "PEAK_FLAG"))      # flagged heavy window (another process): while it is present NO new case is started


def flag_wait(write=print, step=20.0):
    """Waits while the flag file exists (does not touch the running case; only does not start a new one)."""
    first = True
    while os.path.exists(PEAK_FLAG):
        if first:
            write(f"[{time.strftime('%H:%M:%S')}] flag present ({PEAK_FLAG}); no new case is started, waiting"); first = False
        time.sleep(step)
    if not first:
        write(f"[{time.strftime('%H:%M:%S')}] flag removed; continuing")


def records():
    S = {}
    for s in open(os.path.join(CORE_DATA, "cases.jsonl")):
        s = json.loads(s)
        S[(s["shape"], float(s["ka"]), s["polarization"])] = s
    return S


def selection(set_names):
    L = []
    for cset in set_names:
        for name, kas in SETS[cset]:
            for ka in kas:
                for pol in ("TM", "TE"):
                    if (name, float(ka), pol) not in [(a, b, c) for a, b, c, _ in L]:
                        L.append((name, float(ka), pol, cset))
    return L


# ---------------------------------------------------------------- memory (macOS)
def memory():
    """(free + inactive GB, used swap MB)."""
    try:
        o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(o.split("page size of")[1].split()[0])
        pages = lambda name: int([x for x in o.splitlines() if x.startswith(name)][0].split()[-1].rstrip("."))
        free = (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative")) * page / 2 ** 30
        t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        swap = float(t.split("used =")[1].split("M")[0])
        return free, swap
    except Exception:
        return float("nan"), float("nan")


def memory_wait(need_GB, write=print, max_s=1800):
    """Admission condition: free + inactive ≥ max(6 GB, peak + 1 GB) and the swap does not grow. Waits until it holds; returns False when the time runs out."""
    t0 = time.time()
    threshold = max(6.0, need_GB + 1.0)
    while True:
        b1, t1 = memory()
        time.sleep(5)
        b2, t2 = memory()
        if not (b2 == b2) or (min(b1, b2) >= threshold and t2 <= t1 + 16):
            return True, b2, t2
        if time.time() - t0 > max_s:
            return False, b2, t2
        write(f"    waiting for memory: free + inactive {b2:.1f} GB (needed ≥ {threshold:.1f}), swap {t1:.0f} → {t2:.0f} MB")
        time.sleep(25)


def memory_estimate(N, pol):
    """Estimate of the process peak (GB). Quadruple kernels TM 24 N², TE 48 N² bytes (hi complex128 + lo complex64); double-precision LU 16 N²;
    build temporaries of the engine + Python ≈ 1.5 GB. pol = "both": kernels of both polarizations together (72 N²), LU one after the other (16 N²)."""
    # Measured peaks (with plenty of free memory): TE alone 11.6 GB (N = 12320) → 76 N²; joint 11.5 GB (N = 9792), 9.1 GB (N = 8694), 8.3 GB (N = 8640) → 105–118 N².
    # The difference comes from the TE build temporaries of the engine (≈ 28–46 N²); hence the coefficients TE 60 (+16), both 100 (+16).
    return ((16 + dict(TM=24, TE=60, both=100)[pol]) * N * N) / 2 ** 30 + 1.5


def fine_option(N, nk, pol, limit=LIMIT_GB, options=((3, 2), (4, 3), (5, 4), (7, 6))):
    """Factor of the fine level: the largest one that fits in memory. The counts per edge must stay even integers. Returns: (num, den, N_fine) or None."""
    for num, den in options:
        if nk is not None:
            if any((n * num) % den or ((n * num) // den) % 2 for n in nk):
                continue
            Nq = sum((n * num) // den for n in nk)
        else:
            if (N * num) % den or ((N * num) // den) % 2:
                continue
            Nq = (N * num) // den
        if memory_estimate(Nq, pol) <= limit:
            return num, den, Nq
    return None


def joint_ok(N, nk):
    """Can both polarizations run in one process (shared Bessel values): when the fine level with factor 3/2 fits in memory."""
    return fine_option(N, nk, "both", options=((3, 2),)) is not None


# ---------------------------------------------------------------- measures
def col(D, B):
    return float(np.max(np.linalg.norm(D, axis=0) / np.linalg.norm(B, axis=0)))


def current_measures(D, B, speed, mask, pol, cornered):
    """Same weights as `pipeline.current_meas`; D = difference (node × column), B = reference. Returns: {full, outside_corners, weighted} (largest over the columns).
    In cornered TM, `full` (L2(ds), corner nodes included) is not a tier measure in the pipeline either (`full_valid = False`): None."""
    w = (1.0 / speed) if pol == "TM" else speed

    def norm(ms, wt):
        d2 = np.sum(wt[ms, None] * np.abs(D[ms]) ** 2, axis=0); b2 = np.sum(wt[ms, None] * np.abs(B[ms]) ** 2, axis=0)
        return float(np.sqrt(np.max(d2 / b2)))

    every = np.ones(len(speed), bool)
    full = None if (pol == "TM" and cornered) else norm(every, w)
    return dict(full=full, outside_corners=norm(mask, w), weighted=(norm(every, np.ones_like(speed)) if pol == "TM" else full))


# ---------------------------------------------------------------- one (shape, ka): one or both polarizations
def interior_residual_q(uh, ul, P, phi0):
    """Interior field zero in quadruple precision: largest |u_i + u_s| (unit incident amplitude) over the interior points P and the incidence angles phi0.
    u_s = uh + ul (near field of the quadruple Nystrom); u_i = exp(j k (x cos φ0 + y sin φ0)) with mpmath at 40 digits, k = 2π.
    It is zero for the exact solution of the direct (physical density) formulation: a measure of the ABSOLUTE error of the reference that does not rely on a
    second numerical solution."""
    import mpmath as mp
    mp.mp.dps = 40
    k = 2 * mp.pi
    worst = 0.0
    for j, f0 in enumerate(phi0):
        c, s_ = mp.cos(mp.mpf(float(f0))), mp.sin(mp.mpf(float(f0)))
        for i in range(len(P)):
            ui = mp.expj(k * (mp.mpf(float(P[i, 0])) * c + mp.mpf(float(P[i, 1])) * s_))
            worst = max(worst, float(abs(mp.mpc(complex(uh[i, j])) + mp.mpc(complex(ul[i, j])) + ui)))
    return worst


COARSE_LIMIT = 4200          # when N ≤ this, the coarse level (N/1.5) is also solved in quadruple precision (direct measurement of the convergence ratio); for larger N the recorded δ_coarse is used


def _read(s):
    import h5py
    ka, pol = s["ka"], s["polarization"]
    path = f"{s['family']}_resonance.h5" if s.get("slice") == "resonance" else f"{s['family']}_ka{int(ka)}.h5"
    with h5py.File(os.path.join(CORE_DATA, path), "r") as f:
        g = f[s["case_id"]]
        v = dict(case=json.loads(g.attrs["case_json"]), F8=g["far_8/F"][...], phi8=g["far_8/phi"][...], phi0_8=g["far_8/phi0_8"][...], FM=g["far/F"][...], phiM=g["far/phi"][...],
                 phi0_32=g["current/phi0_32"][...], speed=g["current/speed"][...], mask=g["current/mask"][...].astype(bool), cornered=("rho_corner" in g["current"]),
                 current_t=(g["current/solved"][...] if pol == "TM" else g["current/density"][...])[:, ::4],
                 collections={collection: (g[f"near/{collection}/point_xy"][...], g[f"near/{collection}/us"][...]) for collection in g["near"] if collection != "phi0_8"})
    M0 = len(v["phiM"])
    select = ((np.arange(32) * M0) // 32)[::4]
    assert np.array_equal(v["phiM"][select], v["phi0_32"][::4])
    v["FMs"] = v["FM"][:, select]; del v["FM"]
    v["phi0"] = np.r_[v["phi0_8"], v["phi0_32"][::4]]
    return v


def shape_run(name, ka, pols, threads=8, write=print, p_fine=16, skip_fine=False, coarse=None):
    import quad_nystrom as Q
    from cylscat.engine.verification.indicators import fold_select, interior_curve
    from cylscat.benchmark.schema import measurement_points
    t_start = time.time()
    S = records()
    rec = {pol: S[(name, float(ka), pol)] for pol in pols}
    V = {pol: _read(rec[pol]) for pol in pols}
    nys = rec[pols[0]]["solvers"]["nystrom"]
    for pol in pols:
        n_ = rec[pol]["solvers"]["nystrom"]
        assert n_["node_scale"] == 1.0 and n_["p"] == 16 and abs(n_["eta"] - K) < 1e-12 and n_["N"] == nys["N"] and n_["n_edge"] == nys["n_edge"]
        assert np.array_equal(V[pol]["phi0"], V[pols[0]]["phi0"])
    N = nys["N"]; nk = nys["n_edge"]
    geo = V[pols[0]]["case"]["geometry"]
    distance = measurement_points(V[pols[0]]["case"])[1]
    mode = "both" if len(pols) == 2 else pols[0]
    phi0 = V[pols[0]]["phi0"]
    level = [("tab", N, nk, 1.0, 16)]
    if (N <= COARSE_LIMIT) if coarse is None else coarse:
        nkk = None if nk is None else [2 * n // 3 for n in nk]
        assert nk is None or (all(3 * a == 2 * b for a, b in zip(nkk, nk)) and sum(nkk) == nys["N_coarse"])
        level.append(("coarse", nys["N_coarse"], nkk, 1.0, 16))
    fine = None if skip_fine else fine_option(N, nk, mode)
    if fine is not None:
        num, den, Nq = fine
        level.append(("fine", Nq, (None if nk is None else [n * num // den for n in nk]), 2.0, p_fine))
    R = {pol: {} for pol in pols}
    D = {}
    for label, Nl, nkl, eta_fold, p in level:
        need = memory_estimate(Nl, mode)
        ok, free, swap = memory_wait(need, write)
        if not ok:
            write(f"    {label}: memory condition not met (free + inactive {free:.1f} GB, needed {max(6.0, need + 1):.1f}); level skipped")
            D[label] = dict(N=Nl, skipped="memory", free_GB=free)
            continue
        t0 = time.time()
        d = Q.Quad(geo, ka, mode, p=p, threads=threads)
        d.build(Nl, nkl, eta_fold=eta_fold)
        t1 = time.time()
        D[label] = dict(N=Nl, eta_fold=eta_fold, p=p, memory_estimate_GB=need, free_GB=free, swap_MB=swap, build_s=t1 - t0, pol={})
        for pol in pols:
            v = V[pol]
            t2 = time.time()
            if mode == "both":
                d.select(pol)
            ny = Q.engine_nystrom(geo, ka, pol, Nl, nkl, eta_fold=eta_fold, p=p, threads=min(4, threads), block=128)
            t3 = time.time()
            passes = d.solve(phi0, Q.lu_solver(ny, pol))
            t4 = time.time()
            r = dict(f8=d.far(v["phi8"], (0, 8)), fM=d.far(v["phiM"], (8, 16)), u={}, fold={})
            for collection, (xy, _) in v["collections"].items():
                fold = fold_select(ny, distance[collection], margin=16.0, upper=512)      # node spacing of the reference ≤ d/16 (pipeline: d/8)
                uh, ul = d.near(xy[:, 0], xy[:, 1], fold)
                r["u"][collection] = (np.ascontiguousarray(uh[:, :8]), np.ascontiguousarray(ul[:, :8])); r["fold"][collection] = int(fold)
            if label in ("tab", "fine"):                             # interior field zero (quadruple): absolute error of the level, without another solution
                Pic, dic = interior_curve(ny.geo, 1.0)
                if len(Pic):
                    foldc = int(fold_select(ny, dic, margin=16.0, upper=512))
                    ch, cl = d.near(Pic[:, 0], Pic[:, 1], foldc)
                    r["inner"] = dict(residual=interior_residual_q(ch[:, :8], cl[:, :8], Pic, phi0[:8]), d=float(dic), point=int(len(Pic)), fold=foldc)
            if label == "tab":
                xh, xl = d.x(); r["x"] = (xh[:, 8:].copy(), xl[:, 8:].copy())
            elif label == "fine":
                if (fine[0], fine[1]) == (3, 2):
                    yh, yl = d.refine(2); r["x"] = (yh[1::3, 8:].copy(), yl[1::3, 8:].copy())      # 2 · 1.5N = 3N grid; the nodes of level N are j = 3i + 1
                else:
                    yh, yl = d.to_nodes(N); r["x"] = (yh[:, 8:].copy(), yl[:, 8:].copy())
            t5 = time.time()
            del ny
            R[pol][label] = r
            if label == "fine" and STORE_DIR:                            # reference fields (hi, lo) to the temporary folder: later tests (rotation) use them without solving again
                os.makedirs(STORE_DIR, exist_ok=True)
                np.savez(os.path.join(STORE_DIR, f"{name}_{ka:g}_{pol}.npz"), phi8=v["phi8"], phi0_8=v["phi0_8"], f8h=r["f8"][0], f8l=r["f8"][1], phiM=v["phiM"], fMh=r["fM"][0], fMl=r["fM"][1],
                         xh=r["x"][0], xl=r["x"][1], N_fine=Nl, **{f"u_{q}_h": r["u"][q][0] for q in r["u"]}, **{f"u_{q}_l": r["u"][q][1] for q in r["u"]})
            D[label]["pol"][pol] = dict(residual=passes[-1]["residual"], step=len(passes), history=passes, fold=r["fold"], time_s=dict(engine=t3 - t2, solution=t4 - t3, fields=t5 - t4))
            write(f"    {label} {pol}: N = {Nl}, η = {eta_fold:g}k, p = {p}; residual {passes[-1]['residual']:.1e} ({len(passes)} steps); build {t1 - t0:.0f} s (shared), engine {t3 - t2:.0f} + solve {t4 - t3:.0f} + fields {t5 - t4:.0f} s; "
                  f"peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.1f} GB")
        d.free()
    output = []
    for pol in pols:
        v = V[pol]; s = rec[pol]; Rk = R[pol]

        def fields(A, B):
            """A − B, B the reference. A: 'tested' or a level result."""
            o = {}
            if A == "tested":
                D8 = Q.diff(v["F8"], B["f8"]); DM = Q.diff(v["FMs"], B["fM"])
            else:
                D8 = Q.diff_cc(A["f8"], B["f8"]); DM = Q.diff_cc(A["fM"], B["fM"])
            o["far_8"] = col(D8, B["f8"][0]); o["far_M"] = col(DM, B["fM"][0]); o["far"] = max(o["far_8"], o["far_M"])
            # column by column (per incidence angle), and an estimate of the far-field measure of the pipeline: max(‖ΔF‖_F / ‖F‖_F (whole M0 × M0), worst column of far_8).
            # Here the Frobenius term is estimated from the 8 sampled columns of the matrix F (`far_frob_k`); the exact value needs all incidence angles.
            o["far_8_column"] = [float(q) for q in np.linalg.norm(D8, axis=0) / np.linalg.norm(B["f8"][0], axis=0)]
            o["far_M_column"] = [float(q) for q in np.linalg.norm(DM, axis=0) / np.linalg.norm(B["fM"][0], axis=0)]
            o["far_frob_k"] = float(np.linalg.norm(DM) / np.linalg.norm(B["fM"][0])); o["far_pipeline_k"] = max(o["far_frob_k"], o["far_8"])
            yk = {}
            for collection, (xy, us) in v["collections"].items():
                Du = Q.diff(us, B["u"][collection]) if A == "tested" else Q.diff_cc(A["u"][collection], B["u"][collection])
                yk[collection] = col(Du, B["u"][collection][0])
            o["near_set"] = yk; o["near"] = max(yk.values())
            if "x" in B and (A == "tested" or "x" in A):
                Dx = Q.diff(v["current_t"], B["x"]) if A == "tested" else Q.diff_cc(A["x"], B["x"])
                o["current"] = current_measures(Dx, B["x"][0], v["speed"], v["mask"], pol, v["cornered"])
            return o

        n_ = s["solvers"]["nystrom"]
        out = dict(case_id=s["case_id"], shape=name, family=s["family"], ka=float(ka), pol=pol, tier=s["tier"], tier_far=s["tier_far"], tier_near=s["tier_near"],
                   tier_current=s["tier_current"], tier_current_full=s["tier_current_full"], N=N, cornered=bool(v["cornered"]), kappa=n_["kappa"], kappa_eps=n_["kappa"] * EPS,
                   joint=(mode == "both"), fine=(None if fine is None else dict(num=fine[0], den=fine[1], N=fine[2], eta_fold=2.0, p=p_fine)),
                   levels={e: dict({a: b for a, b in D[e].items() if a != "pol"}, **(D[e].get("pol", {}).get(pol) or {})) for e in D})
        if "tab" in Rk:
            out["rounding"] = fields("tested", Rk["tab"])              # tested − exact-arithmetic solution of the same discretization
            if "coarse" in Rk:
                out["separation_coarse"] = fields(Rk["coarse"], Rk["tab"])
        if "fine" in Rk:
            out["true"] = fields("tested", Rk["fine"])                # tested − proxy of the true solution
            if "tab" in Rk:
                out["separation"] = fields(Rk["tab"], Rk["fine"])             # discretization (+ η) error of level N in exact arithmetic
        out["interior_residual"] = {e: Rk[e]["inner"] for e in ("tab", "fine") if e in Rk and "inner" in Rk[e]}
        dlt = s["delta"]
        out["delta"] = dict(far=dict(self=dlt["self"]["far"], coarse=dlt["self_coarse"]["far"], eta=dlt["eta"]["far"]),
                            near=dict(self=dlt["self"]["near"], coarse=dlt["self_coarse"]["near"], eta=dlt["eta"]["near"]))
        if dlt.get("current"):
            for measure in ("full", "outside_corners", "weighted"):
                out["delta"]["current_" + measure] = dict(self=(dlt["current"].get("self") or {}).get(measure), coarse=(dlt["current"].get("self_coarse") or {}).get(measure), eta=(dlt["current"].get("eta") or {}).get(measure))
            if dlt["current"].get("exact"):
                out["delta"]["current_exact"] = {o: dlt["current"]["exact"].get(o) for o in ("full", "outside_corners", "weighted")}
        if dlt.get("exact"):
            out["delta"]["exact"] = dict(far=dlt["exact"]["far"], near=dlt["exact"]["near"], tau=dlt.get("tau", 0.0))
        out["bar_v10"] = dict(far=s["error_bar_far"], near=s["error_bar_near"], current=s.get("error_bar_current"), current_full=s.get("error_bar_current_full"),
                              current_measure=s.get("current_measure"), current_full_measure=s.get("current_full_measure"))
        out["time_s"] = time.time() - t_start
        out["peak_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
        out["threads"] = threads
        out["date"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        output.append(out)
    return output


def second_reference(name, ka, pol, p=20, factor=(3, 2), eta_fold=2.0, threads=8, write=print):
    """Second, independent fine reference (another grading exponent p and/or another node factor) against the first fine reference stored by the run (p = 16, η = 2k).
    The difference of the two references is a direct measure of the error of the reference itself: it does not rely on the convergence-ratio assumption. The density
    is compared only when p = 16 (when p changes, the same t is another physical point). Returns: record dictionary."""
    import quad_nystrom as Q
    from cylscat.engine.verification.indicators import fold_select
    from cylscat.benchmark.schema import measurement_points
    t0 = time.time()
    s = records()[(name, float(ka), pol)]; v = _read(s)
    T = np.load(os.path.join(STORE_DIR, f"{name}_{float(ka):g}_{pol}.npz"))
    nys = s["solvers"]["nystrom"]; N = nys["N"]; nk = nys["n_edge"]
    num, den = factor
    assert (N * num) % den == 0 and (nk is None or all((n * num) % den == 0 and ((n * num) // den) % 2 == 0 for n in nk))
    nkl = None if nk is None else [n * num // den for n in nk]
    Nl = (N * num) // den
    geo = v["case"]["geometry"]; distance = measurement_points(v["case"])[1]; phi0 = v["phi0"]
    need = memory_estimate(Nl, pol)
    ok, free, swap = memory_wait(need, write)
    if not ok:
        raise SystemExit(f"memory condition not met (free + inactive {free:.1f} GB)")
    d = Q.Quad(geo, ka, pol, p=p, threads=threads)
    d.build(Nl, nkl, eta_fold=eta_fold)
    ny = Q.engine_nystrom(geo, ka, pol, Nl, nkl, eta_fold=eta_fold, p=p, threads=min(4, threads), block=128)
    passes = d.solve(phi0, Q.lu_solver(ny, pol))
    f8 = d.far(v["phi8"], (0, 8))
    out = dict(shape=name, ka=float(ka), pol=pol, N=N, first=dict(N=int(T["N_fine"]), p=16, eta_fold=2.0), second=dict(N=Nl, p=p, eta_fold=eta_fold, factor=[num, den]), residual=passes[-1]["residual"])
    Tf = (T["f8h"], T["f8l"])
    out["reference_diff"] = dict(far=col(Q.diff_cc(f8, Tf), Tf[0]))
    out["true_first"] = dict(far=col(Q.diff(v["F8"], Tf), Tf[0])); out["true_second"] = dict(far=col(Q.diff(v["F8"], f8), f8[0]))
    yk, g1, g2 = {}, {}, {}
    for collection, (xy, us) in v["collections"].items():
        fold = fold_select(ny, distance[collection], margin=16.0, upper=512)
        uh, ul = d.near(xy[:, 0], xy[:, 1], fold)
        U2 = (np.ascontiguousarray(uh[:, :8]), np.ascontiguousarray(ul[:, :8])); U1 = (T[f"u_{collection}_h"], T[f"u_{collection}_l"])
        yk[collection] = col(Q.diff_cc(U2, U1), U1[0]); g1[collection] = col(Q.diff(us, U1), U1[0]); g2[collection] = col(Q.diff(us, U2), U2[0])
    out["reference_diff"]["near"] = max(yk.values()); out["true_first"]["near"] = max(g1.values()); out["true_second"]["near"] = max(g2.values())
    if p == 16:
        yh, yl = d.to_nodes(N)
        X2 = (yh[:, 8:].copy(), yl[:, 8:].copy()); X1 = (T["xh"], T["xl"])
        out["reference_diff"]["current"] = current_measures(Q.diff_cc(X2, X1), X1[0], v["speed"], v["mask"], pol, v["cornered"])
    d.free()
    out["time_s"] = time.time() - t0; out["peak_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30; out["date"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write(f"  {name} ka = {ka:g} {pol}: first reference (N = {out['first']['N']}, p = 16) against the second (N = {Nl}, p = {p}): difference far {out['reference_diff']['far']:.2e}, near {out['reference_diff']['near']:.2e}; "
          f"true error of the tested solution against the first: far {out['true_first']['far']:.3e} near {out['true_first']['near']:.3e}, against the second: far {out['true_second']['far']:.3e} near {out['true_second']['near']:.3e} "
          f"({out['time_s']:.0f} s, peak {out['peak_GB']:.1f} GB)")
    return out


def finished():
    B = {}
    if os.path.exists(OUTPUT):
        for s in open(OUTPUT):
            if s.strip():
                r = json.loads(s)
                B[(r["shape"], float(r["ka"]), r["pol"])] = r
    return B


def summary_write(r, write=print):
    def g(a, k):
        v = (r.get(a) or {}).get(k)
        return "    —   " if v is None else f"{v:8.1e}"
    for quantity in ("far", "near"):
        dlt = r["delta"][quantity]
        write(f"    {quantity:5s}: true {g('true', quantity)}  rounding {g('rounding', quantity)}  discr(q) {g('separation', quantity)}  discr coarse(q) {g('separation_coarse', quantity)}"
              f" | record δ_s {dlt['self']:.1e} δ_coarse {dlt['coarse']:.1e} δ_η {dlt['eta']:.1e}")
    for measure in ("full", "outside_corners", "weighted"):
        e_true = ((r.get("true") or {}).get("current") or {}).get(measure); e_round = ((r.get("rounding") or {}).get("current") or {}).get(measure); e_discr = ((r.get("separation") or {}).get("current") or {}).get(measure)
        dlt = r["delta"].get("current_" + measure) or {}
        f = lambda v: "    —   " if v is None else f"{v:8.1e}"
        write(f"    current {measure:15s}: true {f(e_true)}  rounding {f(e_round)}  discr(q) {f(e_discr)} | record δ_s {f(dlt.get('self'))} δ_η {f(dlt.get('eta'))}")
    inner = r.get("interior_residual") or {}
    if inner:
        write("    interior field zero (quadruple, largest |u_i + u_s|): " + ", ".join(f"{e} {inner[e]['residual']:.1e}" for e in inner) + f" (d = {next(iter(inner.values()))['d']:.3g} λ, {next(iter(inner.values()))['point']} points)")


if __name__ == "__main__":
    a = sys.argv[1:]
    nt = int(a[a.index("--threads") + 1]) if "--threads" in a else 8
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    if "--second" in a:                                               # second reference: python run_reference.py --second SHAPE KA POL [--p-fine 20] [--factor 4 3]
        i = a.index("--second"); name, ka, pol = a[i + 1], float(a[i + 2]), a[i + 3]
        cr = (int(a[a.index("--factor") + 1]), int(a[a.index("--factor") + 2])) if "--factor" in a else (3, 2)
        r = second_reference(name, ka, pol, p=(int(a[a.index("--p-fine") + 1]) if "--p-fine" in a else 20), factor=cr, threads=nt, write=lambda *q: print(*q, flush=True))
        with open(os.path.join(os.path.dirname(OUTPUT), "quad_reference_second.jsonl"), "a") as f:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        sys.exit(0)
    if "--single" in a or "--both" in a:
        if "--single" in a:
            i = a.index("--single"); name, ka, pols = a[i + 1], float(a[i + 2]), [a[i + 3]]
        else:
            i = a.index("--both"); name, ka, pols = a[i + 1], float(a[i + 2]), ["TM", "TE"]
        rs = shape_run(name, ka, pols, threads=nt, p_fine=(int(a[a.index("--p-fine") + 1]) if "--p-fine" in a else 16), skip_fine=("--no-fine" in a),
                       coarse=(True if "--coarse" in a else (False if "--no-coarse" in a else None)))
        target = a[a.index("--output") + 1] if "--output" in a else OUTPUT
        for r in rs:
            print(f"  {r['shape']} ka = {r['ka']:g} {r['pol']} ({r['tier']}), N = {r['N']}, κ₁ε = {r['kappa_eps']:.1e}; {r['time_s']:.0f} s, peak {r['peak_GB']:.1f} GB")
            summary_write(r)
            with open(target, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        sys.exit(0)
    if "--scan" in a:
        # SCAN (only the `tab` level; NO fine level): tested − quadruple `tab` = deviation of the double-precision computation. It is the rounding part of the true
        # error; indicator of the discretization part: interior residual of the quadruple `tab` solution. Cases without a full test (fine level) are scanned.
        #   --selection tier2_te (default): cornered / cavity (C, D, E) TE cases that are Tier 2 in v1.0, the kind for which m is partly blind; the FLOOR question
        #   --selection m5_te           : all TE cases with m = max(δ_s, δ_η) ≥ 5e-12 (any tier); the FACTOR question (large m in the rounding regime)
        #   --selection tier2_tm | tier2_ab : cornered / cavity TM cases that are Tier 2 in v1.0 | smooth shapes that are Tier 2
        # Usage: python run_reference.py --scan [--selection tier2_te|m5_te] [--list] [--n-min N] [--n-max N] [--output file] [--threads 8]
        target_main = os.path.join(os.path.dirname(OUTPUT), "quad_reference_scan.jsonl")
        target = a[a.index("--output") + 1] if "--output" in a else target_main
        sel_t = a[a.index("--selection") + 1] if "--selection" in a else "tier2_te"
        n_min = int(a[a.index("--n-min") + 1]) if "--n-min" in a else 0
        n_max = int(a[a.index("--n-max") + 1]) if "--n-max" in a else 10 ** 9
        S = records(); B = finished()
        T = set()
        for pth in {target, target_main}:
            if os.path.exists(pth):
                for q in open(pth):
                    if q.strip():
                        r = json.loads(q); T.add((r["shape"], float(r["ka"]), r["pol"]))
        m_ = lambda v: max(v["delta"]["self"]["far"], v["delta"]["eta"]["far"], v["delta"]["self"]["near"], v["delta"]["eta"]["near"])
        if sel_t == "tier2_te":
            eligible = lambda k, v: v["tier"] == "tier2" and k[2] == "TE" and v["family"] in "CDE"
        elif sel_t == "m5_te":
            eligible = lambda k, v: k[2] == "TE" and m_(v) >= 5e-12
        elif sel_t == "tier2_tm":                                         # cornered / cavity TM cases that are Tier 2 in v1.0 (gives only the ROUNDING part)
            eligible = lambda k, v: v["tier"] == "tier2" and k[2] == "TM" and v["family"] in "CDE"
        elif sel_t == "tier2_ab":                                         # smooth shapes (A, B) that are Tier 2 in v1.0, both polarizations
            eligible = lambda k, v: v["tier"] == "tier2" and v["family"] in "AB"
        else:
            raise SystemExit("--selection tier2_te | m5_te | tier2_tm | tier2_ab")
        L = [(k, v) for k, v in S.items() if eligible(k, v) and k not in B and k not in T and n_min <= v["solvers"]["nystrom"]["N"] <= n_max]
        L.sort(key=lambda kv: kv[1]["solvers"]["nystrom"]["N"])
        for (name, ka, pol), v in L:
            n = v["solvers"]["nystrom"]
            if "--list" in a:
                print(f"  {name:13s} ka = {ka:8g} {pol} {v['tier']} N = {n['N']:6d}, memory {memory_estimate(n['N'], pol):5.1f} GB, κ₁ε = {n['kappa'] * EPS:.1e}, m = {m_(v):.1e}")
                continue
            if memory_estimate(n["N"], pol) > LIMIT_GB:
                print(f"[{time.strftime('%H:%M:%S')}] scan {name} {ka:g} {pol}: memory estimate {memory_estimate(n['N'], pol):.1f} GB > {LIMIT_GB}; skipped", flush=True); continue
            flag_wait(lambda *q: print(*q, flush=True))
            print(f"[{time.strftime('%H:%M:%S')}] scan ({sel_t}) --single {name} {ka!r} {pol}", flush=True)
            rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--single", name, repr(ka), pol, "--no-fine", "--no-coarse", "--output", target, "--threads", str(nt)]).returncode
            if rc != 0:
                print(f"    ERROR: rc = {rc}", flush=True)
        print(f"scan ({sel_t}): {len(L)} cases" + ("" if "--list" in a else " done"), flush=True)
        sys.exit(0)
    set_names = [a[a.index("--set") + 1]] if "--set" in a else list(SETS)
    L = selection(set_names)
    S = records()
    B = finished()
    if "--list" in a:
        total = 0.0
        for name, ka, pol, cset in L:
            s = S.get((name, ka, pol))
            if s is None:
                print(f"  {name:13s} ka = {ka:5g} {pol}: NOT in v1.0"); continue
            n = s["solvers"]["nystrom"]
            is_joint = joint_ok(n["N"], n["n_edge"])
            fine = fine_option(n["N"], n["n_edge"], "both" if is_joint else pol)
            Nq = fine[2] if fine else 0
            cost = (n["N"] ** 2 + (n["N_coarse"] ** 2 if n["N"] <= COARSE_LIMIT else 0) + Nq ** 2) / 1e6 * (0.66 if is_joint else 1.0)
            total += cost
            print(f"  {cset:8s} {name:13s} ka = {ka:5g} {pol} {s['tier']}: N = {n['N']:6d}, fine {('%d/%d → %d' % fine) if fine else 'NONE':>16s}, {'joint   ' if is_joint else 'separate'}, "
                  f"memory {memory_estimate(max(Nq, n['N']), 'both' if is_joint else pol):5.1f} GB, κ₁ε = {n['kappa'] * EPS:.1e}, m_far = {max(s['delta']['self']['far'], s['delta']['eta']['far']):.1e}, "
                  f"cost {cost:6.0f} M entries{'  [done]' if (name, ka, pol) in B else ''}")
        print(f"total {len(L)} cases, {total:.0f} M entries (scaled by 0.66 for the joint runs)")
        sys.exit(0)
    if "--run" in a:
        seen = set()
        for name, ka, pol, cset in L:
            if (name, ka) in seen:
                continue
            seen.add((name, ka))
            remaining = [q for q in ("TM", "TE") if (name, ka, q) not in B and (name, ka, q) in S and (name, ka, q, cset) in L]
            if not remaining:
                continue
            n = S[(name, ka, remaining[0])]["solvers"]["nystrom"]
            if len(remaining) == 2 and joint_ok(n["N"], n["n_edge"]):
                jobs = [["--both", name, str(ka)]]
            else:
                jobs = [["--single", name, str(ka), q] for q in remaining]
            for job in jobs:
                flag_wait(lambda *q: print(*q, flush=True))
                print(f"[{time.strftime('%H:%M:%S')}] {cset} {' '.join(job)}", flush=True)
                rc = subprocess.run([sys.executable, os.path.abspath(__file__)] + job + ["--threads", str(nt)]).returncode
                if rc != 0:
                    print(f"    ERROR: rc = {rc}", flush=True)
