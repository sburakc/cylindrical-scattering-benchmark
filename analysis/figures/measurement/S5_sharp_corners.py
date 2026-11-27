"""S5 measurement: nodes needed by the Nystrom solver at a sharp corner. Error vs nodes per edge (EQUAL on all edges), TM and TE.

Shapes (catalogue v1.0; exterior angle psi = 360 deg - interior angle, n = psi/pi):
  square (psi = 270 deg), triangle_60 (300 deg), rhombus_30 (330 deg and 210 deg), triangle_20 (340 deg and 280 deg);  negative control:
  rectangle_8 (thin, but all corners 270 deg).
Reference: the RECORDED solution of the core set v1.0 (HDF5 `far_8/F`, `near/ring/us`; production node rule, three-level
self-convergence + FEM cross-check; for square and triangle_20 at ka = 10 its true error is measured against the quadruple precision
reference: `OUT/k2_reference/quad_reference_cases.jsonl`).
The reference solver is not rerun; the same 8 incidence angles (`benchmark.schema.incidence_angles`) are used.
FINE reference (shapes with interior angle <= 30 deg): in the production rule the edges of the sharpest corner already carry 1 536 / 2 304
nodes, and the true error of the recorded solution is 4.4e-12 for triangle_20 ka = 10 TM (quadruple precision measurement). For these
shapes a solution with NS_FINE = 3 456 nodes per edge is also computed (cache: S5_CACHE) and the error against it is recorded too
(`eps_far_fine`). Check: ||recorded - fine|| must agree with the quadruple precision measurement.
Error: relative L2 (complex), far field at 1 440 angles and near field (enclosing circle + 0.5 lambda, 720 points); worst of the
8 incidence angles.
At every level all consistency indicators are recorded too (`indicator_digest`, `indicators8`): the resolution-sweep data of S6.

Groups (the results are APPENDED line by line to `FIG/S5_sharp_corners_measurement.jsonl`; an existing run is skipped):
  main   5 shapes x TM, TE x p = 16 x ns in NS, ka = 10
  ka30   square and triangle_20 x TM, TE x p = 16 x ns in NS, ka = 30           (does the corner or the wavelength set the node need?)
  p      triangle_20 and rhombus_30 x TM, TE x p in {8, 12, 20} x ns in NS      (Kress order)
  dense  triangle_20 x TM x p in {8, 12, 16} x ns = 96, 128, ..., 1024 (step 32) (check of the observed non-monotone convergence at p = 12)
  dense2 triangle_20 x TM x p = 16 x ns = 1088, 1152, ..., 2304 (step 64)        (is there an error peak in the production node range?)
  earlier_test  square x TM, TE x ka = 200 x ns = 512                             (square case of an earlier test; compared in S6 with the earlier number)
  peak   triangle_20 x TM x p = 12 x ns = 448 ... 576 (step 8) x eta/k in {1, 2, 0.5}  (error peak at ns = 512: dependence on the condition
         number and on the coupling parameter)

Usage:  nice -n 10 python S5_sharp_corners.py [group ...]
"""
import os, sys, json, time, glob, resource, subprocess
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.append(os.path.join(ROOT, "src"))
from cylscat.benchmark.shapes import shape as shape_get
from cylscat.benchmark.schema import make_case, incidence_angles, measurement_points
from cylscat.engine.bie.geometry import geo_build, corner_info, edge_nodes
from cylscat.engine.bie.nystrom2d import Nystrom
from cylscat.engine.verification.indicators import M0_band, far_matrix, indicator_digest, near_many, fold_select
from cylscat.engine.verification.pipeline import indicators8, brms_column

V10 = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA")), "v1.0")
OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "figures", "S5_sharp_corners_measurement.jsonl")
K = 2 * np.pi
PHI = 2 * np.pi * np.arange(1440) / 1440
NS = (48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2304)
N_MAX = 9300                                          # memory per process: at N = 9 216 the system matrix is 1.4 GB
NS_FINE = 3456                                        # fine reference (interior angle <= 30 deg): N = 10 368 (triangle), 13 824 (rhombus; matrix 3.1 GB)
CACHE = os.environ.get("S5_CACHE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "s5_cache")


def items(groups):
    L = []
    if "main" in groups:
        for shape in ("square", "triangle_60", "rhombus_30", "triangle_20", "rectangle_8"):
            for pol in ("TM", "TE"):
                for ns in NS:
                    L.append(dict(group="main", shape=shape, ka=10.0, pol=pol, p=16, ns=ns))
    if "ka30" in groups:
        for shape in ("square", "triangle_20"):
            for pol in ("TM", "TE"):
                for ns in NS:
                    L.append(dict(group="ka30", shape=shape, ka=30.0, pol=pol, p=16, ns=ns))
    if "p" in groups:
        for shape in ("triangle_20", "rhombus_30"):
            for pol in ("TM", "TE"):
                for p in (8, 12, 20):
                    for ns in NS:
                        L.append(dict(group="p", shape=shape, ka=10.0, pol=pol, p=p, ns=ns))
    if "dense" in groups:
        for p in (8, 12, 16):
            for ns in range(96, 1025, 32):
                L.append(dict(group="dense", shape="triangle_20", ka=10.0, pol="TM", p=p, ns=ns))
    if "dense2" in groups:                                          # is there a peak in the production range (p = 16; N <= 6 912, matrix 0.8 GB)
        for ns in range(1088, 2305, 64):
            L.append(dict(group="dense2", shape="triangle_20", ka=10.0, pol="TM", p=16, ns=ns))
    if "earlier_test" in groups:                                           # square case of the earlier test with the current solver (S6): ka = 200, 512 nodes per edge (N = 2 048)
        for pol in ("TM", "TE"):
            L.append(dict(group="earlier_test", shape="square", ka=200.0, pol=pol, p=16, ns=512))
    if "peak" in groups:
        for eta_fold in (1.0, 2.0, 0.5):
            for ns in range(448, 577, 8):
                L.append(dict(group="peak", shape="triangle_20", ka=10.0, pol="TM", p=12, ns=ns, eta_fold=eta_fold))
    return L


def key(s):
    d = {k: s[k] for k in ("shape", "ka", "pol", "p", "ns")}
    if s.get("eta_fold", 1.0) != 1.0:
        d["eta_fold"] = s["eta_fold"]
    return json.dumps(d, sort_keys=True)


_INDEX = {}


def reference(case):
    """Recorded solution of v1.0: far_8/F (1440 x 8), near/ring/us (720 x 8), phi0_8 and the summary line."""
    if not _INDEX:
        for f in sorted(glob.glob(os.path.join(V10, "*.h5"))):
            with h5py.File(f, "r") as h:
                for k in h.keys():
                    _INDEX[k] = f
        _INDEX["__record"] = {}
        for s_ in open(os.path.join(V10, "cases.jsonl")):
            r = json.loads(s_)
            _INDEX["__record"][r["case_id"]] = r
    sid = case["case_id"]
    with h5py.File(_INDEX[sid], "r") as h:
        g = h[sid]
        return dict(F=g["far_8/F"][...], us=g["near/ring/us"][...], phi0=g["far_8/phi0_8"][...], record=_INDEX["__record"][sid])


def solve(case, p, ns, indicator=True, eta_fold=1.0):
    """Solution with ns nodes per edge: F8 (1440 x 8), us (720 x 8), indicators, time."""
    pol, ka = case["polarization"], case["ka"]
    geo = geo_build(case["geometry"], ka / K, p)
    geo.n_edge = np.full(geo.M, int(ns))
    N = int(ns) * geo.M
    phi0 = incidence_angles(case)
    measurement = measurement_points(case)
    ny = Nystrom(geo, K, N, eta=eta_fold * K, pole=(pol,), store=False, block=256, threads=2)
    ind = None
    if indicator:
        Fm, phi, dens = far_matrix(ny, pol, M0_band(ka))
        ind = indicator_digest(ny, pol, Fm, dens, phi)
    dens_e = ny.solve(pol, phi0)
    F8 = ny.far(pol, dens_e, PHI)
    if indicator:
        ind.update(indicators8(F8, phi0))
    X, Y = measurement[0]["ring"]
    us = near_many(ny, pol, dens_e, X, Y, fold=fold_select(ny, measurement[1]["ring"], upper=256))
    return geo, N, F8, us, ind


def fine_reference(case, name):
    """Solution with NS_FINE nodes per edge (p = 16), cached. Returns dict(F, us) or None (shape not sharp)."""
    ci = corner_info(np.asarray(case["geometry"]["vertices"], float))
    if ci["interior_angle_deg"].min() > 30.0 + 1e-9:
        return None
    os.makedirs(CACHE, exist_ok=True)
    path_ = os.path.join(CACHE, f"fine_{name}_ka{case['ka']:g}_{case['polarization']}_ns{NS_FINE}.npz")
    if not os.path.exists(path_):
        t0 = time.time()
        geo, N, F8, us, _ = solve(case, 16, NS_FINE, indicator=False)
        np.savez(path_, F=F8, us=us, N=N, time_s=time.time() - t0, peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30)
        print(f"   fine reference {name} ka={case['ka']:g} {case['polarization']}: N = {N}, {time.time() - t0:.0f} s", flush=True)
    z = np.load(path_)
    return dict(F=z["F"], us=z["us"], N=int(z["N"]))


def run(s, ref_cache={}):
    case = make_case(shape_get(s["shape"]), s["ka"], s["pol"])
    pol, ka = s["pol"], s["ka"]
    ck = (s["shape"], ka, pol)
    if ck not in ref_cache:
        ref_cache.clear()
        ref_cache[ck] = (reference(case), fine_reference(case, s["shape"]))
    ref, fine = ref_cache[ck]
    phi0 = incidence_angles(case)
    assert np.array_equal(phi0, ref["phi0"]), "incidence angles differ from the record"
    t0 = time.time()
    geo, N, F8, us, ind = solve(case, s["p"], s["ns"], eta_fold=s.get("eta_fold", 1.0))
    M = geo.M

    def diff(A, B):
        return [float(np.linalg.norm(A[:, j] - B[:, j]) / np.linalg.norm(B[:, j])) for j in range(8)]

    e_far, e_near = diff(F8, ref["F"]), diff(us, ref["us"])
    ci = corner_info(geo.V)
    rec = ref["record"]
    o = dict(key=key(s), **s, N=N, M=M, psi_max=float(360.0 - ci["interior_angle_deg"].min()), interior_angle_min=float(ci["interior_angle_deg"].min()),
             eps_far=e_far, eps_near=e_near, eps_far_max=max(e_far), eps_near_max=max(e_near), indicators=ind,
             rule_n_edge=[int(x) for x in edge_nodes(geo.V, K)],
             reference=dict(case_id=rec["case_id"], N=rec["solvers"]["nystrom"]["N"], n_edge=rec["solvers"]["nystrom"]["n_edge"], tier=rec["tier"],
                            error_bar_far=rec["error_bar_far"], delta_self_far=rec["delta"]["self"]["far"], delta_eta_far=rec["delta"]["eta"]["far"]),
             time_s=round(time.time() - t0, 2), peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, timestamp=time.strftime("%F %T"))
    if fine is not None:
        e_far_fine, e_near_fine = diff(F8, fine["F"]), diff(us, fine["us"])
        o.update(eps_far_fine=e_far_fine, eps_near_fine=e_near_fine, eps_far_fine_max=max(e_far_fine), eps_near_fine_max=max(e_near_fine), ns_fine=NS_FINE,
                 recorded_fine_diff=dict(far=max(diff(ref["F"], fine["F"])), near=max(diff(ref["us"], fine["us"]))))
    return o


def level():
    return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout.strip() or 0)


if __name__ == "__main__":
    groups = [x for x in sys.argv[1:] if not x.startswith("-")] or ["main", "ka30", "p", "dense"]
    present = set()
    if os.path.exists(OUTPUT):
        present = {json.loads(x)["key"] for x in open(OUTPUT) if x.strip()}
    for s in items(groups):
        if key(s) in present:
            continue
        M = len(shape_get(s["shape"])["geometry"]["vertices"])
        if s["ns"] * M > N_MAX:
            continue
        for _ in range(120):
            if level() >= 40:
                break
            print("   memory level < 40, waiting", flush=True); time.sleep(30)
        o = run(s)
        present.add(o["key"])
        with open(OUTPUT, "a") as f:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
        g = o["indicators"]
        print(f"{s['group']:5s} {s['shape']:12s} ka={s['ka']:<4g} {s['pol']} p={s['p']:<2d} ns={s['ns']:<5d} N={o['N']:<5d} far {o['eps_far_max']:.2e} (fine {o.get('eps_far_fine_max', float('nan')):.2e}) near {o['eps_near_max']:.2e} "
              f"| optical8 {g['optical_8']:.1e} S {g['S_unitarity']:.1e} int {g['interior_curve']:.1e} end {g['endpoints']:.1e} | {o['time_s']} s, {o['peak_GB']:.2f} GB", flush=True)
    print("DONE", time.strftime("%F %T"), flush=True)
