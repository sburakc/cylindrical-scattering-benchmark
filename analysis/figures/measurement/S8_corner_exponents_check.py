"""S8 discriminating test: is the measured corner exponent a product of the grading of the mesh (Kress order p) or of the node count?

The solved quantity psi|x'| behaves like t^{p/n - 1} in the graded parameter. If the exponent came from the parametrization it would
change with p; if it is physical, (1/n - 1) stays independent of p. In addition the node count is raised by a factor 1.5.
Cases: square, triangle_20, L, arrow_240 (ka = 10; TM and TE). Settings: (p = 16, N), (p = 12, N), (p = 20, N), (p = 16, 1.5 N).
Measure: the solver's own check (`verification/corners.py corner_exponent`, sliding band, 8 incidence angles): slope median per corner.
Output: FIG/S8_corner_exponents_check.json.   Usage: nice -n 10 python S8_corner_exponents_check.py
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.append(os.path.join(ROOT, "src"))
from cylscat.benchmark.shapes import shape as shape_get
from cylscat.benchmark.schema import make_case, incidence_angles, measurement_points
from cylscat.engine.verification.pipeline import nystrom_run

OUTPUT = os.path.join(os.environ.get("CYLSCAT_ANALYSIS_OUT", os.path.join(ROOT, "analysis", "output")), "figures", "S8_corner_exponents_check.json")
SETTINGS = [("p16", dict(p=16, factor=1.0)), ("p12", dict(p=12, factor=1.0)), ("p20", dict(p=20, factor=1.0)), ("p16_1.5N", dict(p=16, factor=1.5))]

if __name__ == "__main__":
    t0 = time.time()
    out = []
    for name in ("square", "triangle_20", "L", "arrow_240"):
        for pol in ("TM", "TE"):
            case = make_case(shape_get(name), 10.0, pol)
            phi0 = incidence_angles(case)
            measurement = measurement_points(case)
            R = {}
            for lab, cfg in SETTINGS:
                r = nystrom_run(case, phi0, measurement, factor=cfg["factor"], p=cfg["p"], threads=2, indicator=False, current=True)
                R[lab] = dict(N=r["N"], corners=r["corner_exponent"]["corners"])
            M = len(R["p16"]["corners"])
            for c in range(M):
                k0 = R["p16"]["corners"][c]
                s = dict(shape=name, pol=pol, vertices=c, interior_angle=k0["interior_angle_deg"], n=k0["n"], expected=k0["expected"], info=k0["info"])
                for lab, _ in SETTINGS:
                    k = R[lab]["corners"][c]
                    s[lab] = dict(N=R[lab]["N"], slope=k.get("slope_median"), deviation=k.get("deviation_median"), band_start=k.get("band_start"), curve=k.get("curve"))
                e0 = s["p16"]["slope"]
                s["diff"] = {lab: (None if (e0 is None or s[lab]["slope"] is None) else abs(s[lab]["slope"] - e0)) for lab, _ in SETTINGS[1:]}
                out.append(s)
                print(name, pol, c, f"interior {s['interior_angle']:.0f}° expected {s['expected']:+.5f}",
                      " ".join(f"{lab}: {s[lab]['slope'] if s[lab]['slope'] is None else format(s[lab]['slope'], '+.8f')}" for lab, _ in SETTINGS), flush=True)
    meas = [s for s in out if not s["info"] and s["p16"]["slope"] is not None]
    summary = dict(vertices=len(out), measured=len(meas))
    for lab, _ in SETTINGS[1:]:
        f = [s["diff"][lab] for s in meas if s["diff"][lab] is not None]
        summary[lab] = dict(n=len(f), diff_median=float(np.median(f)), diff_max=float(np.max(f)))
    summary["deviation_p16_max"] = float(max(s["p16"]["deviation"] for s in meas))
    # "spurious" exponent of the parametrization: if psi|x'| ~ t^m (m integer) the exponent would be (m + 1)/p - 1; distance of the nearest values to the true exponent for p = 12, 16, 20
    json.dump(dict(description="S8 test: is the corner exponent independent of the Kress order (p = 12, 16, 20) and of the node count (N, 1.5 N)?", settings=dict(SETTINGS),
                   summary=summary, lines=out, time_s=time.time() - t0, date=time.strftime("%F %T")), open(OUTPUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))
