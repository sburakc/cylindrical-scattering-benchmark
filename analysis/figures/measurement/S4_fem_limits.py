"""S4 measurement: limits of the FEM-PML reference (corner refinement, order, PML). Reproduced with the current solver
(`cylscat.engine.fem.fem_general`).

Groups (every run in a SEPARATE subprocess; the peak memory is the measure of that process; the results are APPENDED line by line
to `FIG/S4_fem_limits_measurement.jsonl`, an existing run is skipped):
  vertices  square, ka = 10, 30, 100, TM and TE: corner refinement level L in {0, 1, 2, 3, 4, 6, 8} (RefineHP, factor 0.125); the other
         settings are the current base. Extra: triangle_60, rhombus_30, triangle_20, L (ka = 10): L in {0, 2, 4, 6, 8}. Reference: Nystrom
         (production nodes).
  g1     square ka = 100, G1 base setting (PML 1 lambda): L in {0, 2, 4, 8}  ->  comparison with the earlier numbers of test G1.
         Square ka = 10 and 30, L = 0, 2, 4 are the same with the G1 setting (the base did not change for ka < 100); they are read from
         the `vertices` group.
  p      square ka = 10: order p in {4, 6, 8, 10, 12, 14}, L = 0 and L = 8 (discriminating test: without refinement the FEM error does
         not converge exponentially in p); circle ka = 10 with the same p sequence (control: exponential without corners; reference
         30-digit series).
  generate  NEGATIVE CONTROL: square ka = 10, L = 0, manufactured solution (line source inside the scatterer; exact answer H0^(2),
         SMOOTH at the corner). If the floor comes from the corner singularity, the error of this solution must stay small; if it
         comes from the mesh / geometry, it stays at the same floor.
  pml    circle (Tier 0; reference 30-digit series, independent of Nystrom): ka in {10, 20, 30, 50, 70, 100, 150, 200} x PML thickness
         in {0.5, 1, 1.5, 2} lambda, alpha0 = 2.5; also alpha0 = 4 (PML 1 lambda). A setting whose dry-run lower memory estimate exceeds
         4.2 GB is NOT run (rule <= 6 GB per process; measured peak / lower estimate <= 1.40).
Error: relative L2 (complex); far field at 1 440 angles, near field at 720 points on the enclosing circle + 0.5 lambda; recorded per
incidence angle (polygons: the 8 angles of `benchmark.schema.incidence_angles`, the first 0.3 rad = the single angle of G1; circle:
4 angles).

Usage:  nice -n 10 python S4_fem_limits.py [group ...]       (default: all)
        ... --single '<json>'   single run (subprocess; not called by hand)
"""
import os, sys, json, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIG = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "figures")
OUTPUT = os.path.join(FIG, "S4_fem_limits_measurement.jsonl")
CACHE = os.environ.get("S4_CACHE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "s4_cache")
NT = 4
MEMORY_LOWER_LIMIT = float(os.environ.get("S4_MEMORY_LOWER", 4.2))      # GB (lower bound of the dry-run estimate). Second pass (S4_MEMORY_LOWER=5.1):
# for two settings whose measured peak is known from earlier runs (circle ka = 200, PML 1.5 lambda: 4.6-4.7 GB [record v1.0, PML scan];
# ka = 150, PML 2 lambda). A skipped record is tried again; when reading, the LAST line per key is valid.


def items(groups):
    L = []
    if "vertices" in groups:
        for ka in (10, 30, 100):
            for pol in ("TM", "TE"):
                for lev in (0, 1, 2, 3, 4, 6, 8):
                    L.append(dict(group="vertices", shape="square", ka=ka, pol=pol, extra=dict(hp_sev=lev)))
        for shape in ("triangle_60", "rhombus_30", "triangle_20", "L"):
            for pol in ("TM", "TE"):
                for lev in (0, 2, 4, 6, 8):
                    L.append(dict(group="vertices", shape=shape, ka=10, pol=pol, extra=dict(hp_sev=lev)))
    if "g1" in groups:
        for pol in ("TM", "TE"):
            for lev in (0, 2, 4, 8):
                L.append(dict(group="g1", shape="square", ka=100, pol=pol, base="g1", extra=dict(hp_sev=lev)))
    if "p" in groups:
        for pol in ("TM", "TE"):
            for lev in (0, 8):
                for p in (4, 6, 8, 10, 12, 14):
                    L.append(dict(group="p", shape="square", ka=10, pol=pol, extra=dict(hp_sev=lev, p=p)))
            for p in (4, 6, 8, 10, 12, 14):
                L.append(dict(group="p", shape="circle", ka=10, pol=pol, extra=dict(p=p)))
    if "generate" in groups:
        for pol in ("TM", "TE"):
            for lev in (0, 8):
                L.append(dict(group="generate", shape="square", ka=10, pol=pol, extra=dict(hp_sev=lev), manufactured=True))
    if "pml" in groups:
        for ka in (10, 20, 30, 50, 70, 100, 150, 200):
            for pol in ("TM", "TE"):
                for d in (0.5, 1.0, 1.5, 2.0):
                    L.append(dict(group="pml", shape="circle", ka=ka, pol=pol, extra=dict(d_pml=d)))
                L.append(dict(group="pml", shape="circle", ka=ka, pol=pol, extra=dict(d_pml=1.0, alpha0=4.0)))
    return L


def key(s):
    return json.dumps({k: s[k] for k in ("group", "shape", "ka", "pol", "extra") if k in s} | {"base": s.get("base", "today"), "manufactured": bool(s.get("manufactured"))},
                      sort_keys=True)


# ============================================================ single run (subprocess)
def single(s):
    for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "2")
    sys.path.append(os.path.join(ROOT, "src"))
    import numpy as np
    from cylscat.benchmark.shapes import shape as shape_get
    from cylscat.benchmark.schema import make_case, incidence_angles, measurement_points
    from cylscat.engine.fem.fem_general import FemPML, fem_run, base_setting, base_setting_g1
    K = 2 * np.pi
    PHI = 2 * np.pi * np.arange(1440) / 1440
    case = make_case(shape_get(s["shape"]), s["ka"], s["pol"])
    g, ka, pol = case["geometry"], float(s["ka"]), s["pol"]
    a = ka / K
    setting = dict((base_setting_g1 if s.get("base") == "g1" else base_setting)(g, ka), **s["extra"])
    out = dict(key=key(s), **{k: s[k] for k in ("group", "shape", "ka", "pol", "extra")}, base=s.get("base", "today"), setting=setting,
               timestamp=time.strftime("%F %T"))

    def brms(A, B):
        return float(np.linalg.norm(A - B) / np.linalg.norm(B))

    th = 2 * np.pi * (np.arange(720) + 0.5) / 720
    Xc, Yc = (a + 0.5) * np.cos(th), (a + 0.5) * np.sin(th)
    if s.get("manufactured"):
        # manufactured solution: source inside the scatterer, shifted from the centre (not on a symmetry axis)
        fem = FemPML(g, ka, pol, nthreads=NT, **setting)
        z0 = (0.23 * a, 0.11 * a)
        o = fem.solve_source(z0, phi=PHI, near=(Xc, Yc))
        out.update(ndof=fem.record["ndof"], eps_far=o["eps_far"], eps_near=o["eps_near"], source=list(z0), hankel_fit=o["hankel_fit"],
                   peak_GB=__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 2 ** 30)
        return out
    circle = g["kind"] == "circle"
    if circle:
        I0 = np.array([68, 436, 756, 1146])                      # on the 1440 grid; the exact solution is a shift of a single evaluation
        phi0 = PHI[I0]
    else:
        phi0 = incidence_angles(case)
    dry = fem_run(g, ka, pol, phi0, None, setting=setting, nthreads=NT, dry=True)
    out.update(ndof=dry["ndof"], n_elements=dry["n_elements"], memory_estimate_GB=dry["memory_estimate_GB"], phi0=[float(x) for x in phi0])
    if dry["memory_estimate_GB"][0] > MEMORY_LOWER_LIMIT:
        out["skipped"] = f"lower memory estimate {dry['memory_estimate_GB'][0]:.1f} GB > {MEMORY_LOWER_LIMIT} GB"
        return out
    # ---- reference
    os.makedirs(CACHE, exist_ok=True)
    if circle:
        path_ = os.path.join(CACHE, f"exact_circle_ka{ka:g}_{pol}.npz")
        if not os.path.exists(path_):
            from cylscat.engine.exact.circle import exact_circle_mp
            ex = exact_circle_mp(ka, pol, psi=PHI, rho_k=float(K * (a + 0.5)), psi_rho=2 * np.pi * np.arange(1440) / 1440 + th[0])
            np.savez(path_, f=ex["f"], us=ex["us"], Nt=ex["Nt"], queue=ex["queue"])
        ex = np.load(path_)
        Fref = np.stack([np.roll(ex["f"], i0) for i0 in I0], axis=1)
        # near field: th_m = (m + 1/2)*2pi/720; psi = th_m - phi0 = (2m + 1 - 2 i0)*pi/720*... -> picked from the half-shifted 1440 grid
        usg = ex["us"]                                           # usg[q] = u_s(psi = q*2pi/1440 + th[0])
        Uref = np.stack([usg[(2 * np.arange(720) - i0) % 1440] for i0 in I0], axis=1)
        out["reference"] = "30-digit series (mpmath)"
    else:
        path_ = os.path.join(CACHE, f"nys_{s['shape']}_ka{ka:g}_{pol}.npz")
        if not os.path.exists(path_):
            from cylscat.engine.verification.pipeline import nystrom_run
            r = nystrom_run(case, phi0, measurement_points(case), factor=1.0, threads=2, indicator=False)
            np.savez(path_, F=r["F_extra"], us=r["us"]["ring"], N=r["N"])
        ex = np.load(path_)
        Fref, Uref = ex["F"], ex["us"]
        out["reference"] = f"Nystrom, N = {int(ex['N'])}"
    r = fem_run(g, ka, pol, phi0, PHI, near=(Xc, Yc), setting=setting, nthreads=NT)
    e_far = [brms(r["F"][:, j], Fref[:, j]) for j in range(len(phi0))]
    e_near = [brms(r["us_near"][:, j], Uref[:, j]) for j in range(len(phi0))]
    out.update(eps_far=e_far, eps_near=e_near, eps_far_max=max(e_far), eps_near_max=max(e_near), peak_GB=r["peak_GB"], t_total=r["t_total"],
               perimeter_fem=r.get("perimeter_fem"), hp_corner=r.get("hp_corner"))
    return out


# ============================================================ driver
def level():
    return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout.strip() or 0)


if __name__ == "__main__":
    if "--single" in sys.argv:
        s = json.loads(sys.argv[sys.argv.index("--single") + 1])
        print("RESULT" + json.dumps(single(s)), flush=True)
        sys.exit(0)
    groups = [x for x in sys.argv[1:] if not x.startswith("-")] or ["vertices", "g1", "p", "generate", "pml"]
    os.makedirs(FIG, exist_ok=True)
    present = set()
    if os.path.exists(OUTPUT):
        present = {json.loads(x)["key"] for x in open(OUTPUT) if x.strip() and "skipped" not in json.loads(x)}
    for s in items(groups):
        if key(s) in present:
            continue
        for _ in range(120):
            if level() >= 40:
                break
            print("   memory level < 40, waiting", flush=True); time.sleep(30)
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--single", json.dumps(s)], capture_output=True, text=True)
        end = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
        if not end:
            print("ERROR", s, r.stderr.strip().splitlines()[-3:], flush=True)
            continue
        o = json.loads(end[-1][6:])
        o["time_process_s"] = round(time.time() - t0, 2)
        if "skipped" in o and any(json.loads(x)["key"] == o["key"] for x in open(OUTPUT) if x.strip()):
            print("   (skipped again)", s["shape"], s["ka"], s["pol"], s["extra"], flush=True)
            continue
        with open(OUTPUT, "a") as f:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
        msg = o.get("skipped") or f"far {o.get('eps_far_max', o.get('eps_far')):.2e}  near {o.get('eps_near_max', o.get('eps_near')):.2e}  dof {o.get('ndof')}  peak {o.get('peak_GB', 0):.2f} GB"
        print(f"{s['group']:5s} {s['shape']:10s} ka={s['ka']:<4g} {s['pol']} {json.dumps(s['extra'])} {s.get('base', '')}: {msg}  ({o['time_process_s']} s)", flush=True)
    print("DONE", time.strftime("%F %T"), flush=True)
