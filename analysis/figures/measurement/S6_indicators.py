"""S6 measurement: consistency indicators vs true error; deliberately under-resolved Nystrom levels, OVER THE WHOLE SET (77 shapes).

For every case (shape x ka x polarization) a Nystrom solution is computed with FACTOR times the production node rule (0.15 ... 0.8,
12 levels) (`verification.pipeline.nystrom_run`, the solver's own pipeline; p = 16, eta = k). Recorded:
  error     : difference to the RECORDED solution of the core set v1.0 (HDF5 `far_8/F`, `near/ring/us`), relative L2, the same 8
              incidence angles, column by column. The recorded solution is at the production nodes (factor 1) and has passed the
              three-level self-convergence + FEM cross-check; its own delta_s, delta_eta and bar are written to the record (the plot uses
              only the points with error >= 100 * max(delta_s, delta_eta)).
  indicators: `indicator_digest` (optical theorem, S unitarity, reciprocity, band tail, interior curve and endpoint residuals, kappa_1)
              and their 8-angle counterparts (`indicators8`: optical_8, reciprocity_8); also the optical theorem residual column by column
              (8 angles).
The reference solver is not rerun. The solver is not changed.

Output: FIG/S6_indicators_measurement.jsonl (APPENDED line by line; an existing run is skipped; two processes may write to the same file
       with O_APPEND). After the run `--gzip` writes FIG/S6_indicators_measurement.jsonl.gz (sorted by key, mtime = 0); only the .gz is kept.
Usage:  nice -n 10 python S6_indicators.py [ka ...]        (default ka: 3 10 30 100)
Resources: <= 2 threads / process; largest N = 0.8 x 9 264 = 7 411 (system matrix 0.9 GB).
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
from cylscat.engine.verification.indicators import interp
from cylscat.engine.verification.pipeline import nystrom_run, indicators8

V10 = os.path.join(os.environ.get("CYLSCAT_DATA", os.path.join(ROOT, "DATA")), "v1.0")
OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "figures", "S6_indicators_measurement.jsonl")
FACTOR = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8)      # convergence is exponential on smooth shapes: dense levels in a narrow range are needed
KA = (3.0, 10.0, 30.0, 100.0)


def key(s):
    return json.dumps({k: s[k] for k in ("shape", "ka", "pol", "factor")}, sort_keys=True)


def case_index():
    """v1.0: case_id -> HDF5 file and summary line."""
    D, R = {}, {}
    for f in sorted(glob.glob(os.path.join(V10, "*.h5"))):
        with h5py.File(f, "r") as h:
            for k in h.keys():
                D[k] = f
    for s_ in open(os.path.join(V10, "cases.jsonl")):
        r = json.loads(s_)
        R[r["case_id"]] = r
    return D, R


def optical_column(F, phi0):
    """Optical theorem residual column by column (same definition as indicators8; 8 angles)."""
    phi0 = np.asarray(phi0, float)
    m = len(phi0)
    I = 2 * np.pi * np.mean(np.abs(F) ** 2, axis=0)
    G = interp(F, np.r_[phi0 + np.pi, phi0])
    forward = G[np.arange(m), np.arange(m)]
    return [float(x) for x in np.abs(I + 2 * np.pi * forward.real) / I]


def level():
    return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout.strip() or 0)


def gzip_write():
    import gzip
    R = {}
    for x in open(OUTPUT):
        if x.strip():
            r = json.loads(x)
            R[r["key"]] = r
    rank = sorted(R.values(), key=lambda r: (r["ka"], r["family"], r["shape"], r["pol"], r["factor"]))
    with open(OUTPUT + ".gz", "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as g:
            for r in rank:
                g.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    print(f"{len(rank)} records -> {OUTPUT}.gz ({os.path.getsize(OUTPUT + '.gz') / 2 ** 20:.1f} MB)")


if __name__ == "__main__":
    if "--gzip" in sys.argv:
        gzip_write()
        sys.exit(0)
    kas = [float(x) for x in sys.argv[1:]] or list(KA)
    D, R = case_index()
    present = set()
    if not os.path.exists(OUTPUT) and os.path.exists(OUTPUT + ".gz"):       # only the .gz exists: unpacked to continue
        import gzip
        with gzip.open(OUTPUT + ".gz", "rb") as g, open(OUTPUT, "wb") as f:
            f.write(g.read())
    if os.path.exists(OUTPUT):
        present = {json.loads(x)["key"] for x in open(OUTPUT) if x.strip()}
    # order: case order of the record file (family, shape), the requested ka values
    cases = [r for r in R.values() if r["ka"] in kas and r["case_id"] in D and "resonance" not in os.path.basename(D[r["case_id"]])]
    cases.sort(key=lambda r: (kas.index(r["ka"]), r["family"], r["shape"], r["polarization"]))
    print(f"{len(cases)} cases x {len(FACTOR)} levels; ka = {kas}", flush=True)
    fd = os.open(OUTPUT, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    t_start = time.time()
    for rec in cases:
        need = [c for c in FACTOR if key(dict(shape=rec["shape"], ka=rec["ka"], pol=rec["polarization"], factor=c)) not in present]
        if not need:
            continue
        case = make_case(shape_get(rec["shape"]), rec["ka"], rec["polarization"])
        assert case["case_id"] == rec["case_id"], "case_id does not match"
        phi0 = incidence_angles(case)
        measurement = measurement_points(case)
        with h5py.File(D[rec["case_id"]], "r") as h:
            g = h[rec["case_id"]]
            Fr, usr, phi0r = g["far_8/F"][...], g["near/ring/us"][...], g["far_8/phi0_8"][...]
        assert np.array_equal(phi0, phi0r), "incidence angles differ from the record"
        for c in need:
            for _ in range(120):
                if level() >= 40:
                    break
                print("   memory level < 40, waiting", flush=True); time.sleep(30)
            t0 = time.time()
            s = dict(shape=rec["shape"], ka=rec["ka"], pol=rec["polarization"], factor=c)
            try:
                r = nystrom_run(case, phi0, measurement, factor=c, threads=2, indicator=True)
            except Exception as e:                                           # the solver may fail at a very coarse level: written to the record, the run goes on
                o = dict(key=key(s), **s, family=rec["family"], error=repr(e)[:300], timestamp=time.strftime("%F %T"))
                os.write(fd, (json.dumps(o, ensure_ascii=False) + "\n").encode())
                print(f"ERROR {s}: {repr(e)[:120]}", flush=True)
                continue
            F8, us = r["F_extra"], r["us"]["ring"]
            e_far = [float(np.linalg.norm(F8[:, j] - Fr[:, j]) / np.linalg.norm(Fr[:, j])) for j in range(8)]
            e_near = [float(np.linalg.norm(us[:, j] - usr[:, j]) / np.linalg.norm(usr[:, j])) for j in range(8)]
            gs = dict(r["indicators"])
            gs.update(indicators8(F8, phi0))
            o = dict(key=key(s), **s, family=rec["family"], cornered=bool(r["cornered"]), N=int(r["N"]), M0=int(r["M0"]),
                     eps_far=e_far, eps_near=e_near, eps_far_max=max(e_far), eps_near_max=max(e_near), indicators=gs, optical_column=optical_column(F8, phi0),
                     reference=dict(case_id=rec["case_id"], N=rec["solvers"]["nystrom"]["N"], tier=rec["tier"], error_bar_far=rec["error_bar_far"],
                                    delta_self_far=rec["delta"]["self"]["far"], delta_eta_far=rec["delta"]["eta"]["far"],
                                    delta_self_near=rec["delta"]["self"]["near"], delta_eta_near=rec["delta"]["eta"]["near"]),
                     time_s=round(time.time() - t0, 2), peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, timestamp=time.strftime("%F %T"))
            os.write(fd, (json.dumps(o, ensure_ascii=False) + "\n").encode())
            print(f"{rec['family']} {rec['shape']:16s} ka={rec['ka']:<4g} {rec['polarization']} c={c:<4g} N={o['N']:<5d} far {o['eps_far_max']:.2e} near {o['eps_near_max']:.2e} | "
                  f"optical8 {gs['optical_8']:.1e} S {gs['S_unitarity']:.1e} recip8 {gs['reciprocity_8']:.1e} int {gs['interior_curve']:.1e} end {(gs['endpoints'] or float('nan')):.1e} | "
                  f"{o['time_s']} s, {o['peak_GB']:.2f} GB", flush=True)
    os.close(fd)
    print("DONE", time.strftime("%F %T"), f"{time.time() - t_start:.0f} s", flush=True)
