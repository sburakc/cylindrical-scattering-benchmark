"""CPU test run: no GPU, one command, under a few minutes. Reproduces one Tier 0 and one Tier 1 result and compares them with the expected output.

    python tests/cpu_test.py            run and compare with `expected/` (exit code 0: PASSED)
    python tests/cpu_test.py --write    regenerate the expected output (only when the engine changes on purpose)

What it produces (4 cases, λ = 1 unit, e^{jωt}):
  Tier 0  circle, ka = 30, TM and TE: Nystrom ↔ Bessel–Hankel series with 30 target digits (45 working digits) (MEASURED error δ_e + τ). FEM also runs on the same case and
      the Tier 1 formula bar (δ_c + δ_F) is compared with the true error (calibration of the bar against the exact solution).
  Tier 1  square, ka = 30, TM and TE: Nystrom ↔ FEM-PML (8 incidence angles), bar = δ_c + δ_F (ESTIMATED upper bound; δ_F = the larger of the FEM differences to its p − 1 and weak-PML sub-settings; frozen before the production of version 1.0).
Each case: full far-field matrix F (band-limited M0 × M0), far field at 8 angles (1440) and near field (circumscribed circle + 0.5λ, 720 points), surface density (32 angles),
indicators (optical theorem, S unitarity, reciprocity, interior field), self-convergence (N/1.5, N, 1.5N), η invariance.

Output: output/cpu_test.h5 (4 cases), output/cpu_test_summary.json.  Expected: expected/cpu_test_summary.json, expected/cpu_test_far.npz.
Comparison (with tolerances; on another machine, rounding and the mesh generator version change the last digits):
  tier labels identical · Nystrom far field within 1e-9 of expected · Tier 0 measured error ≤ 1e-10 · Tier 1 bar ≤ 1e-5 and within a factor 10 of expected ·
  gates below threshold · at Tier 0 the Tier 1 formula bar lies above the measured error · outputs are strict (standard) JSON: no NaN / Infinity.
Requirements: numpy, scipy, mpmath, h5py, ngsolve (netgen). Resources: ≤ 8 threads, peak ≈ 1.5 GB.
"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "src")))
from cylscat.benchmark.shapes import shape
from cylscat.benchmark.schema import make_case
from cylscat.benchmark import h5io, strictjson
from cylscat.engine.verification.pipeline import case_run, brms

CASES = (("circle", 30.0, "TM"), ("circle", 30.0, "TE"), ("square", 30.0, "TM"), ("square", 30.0, "TE"))
OUTPUT = os.path.join(HERE, "output"); EXPECTED = os.path.join(HERE, "expected")


def run():
    os.makedirs(OUTPUT, exist_ok=True)
    h5 = os.path.join(OUTPUT, "cpu_test.h5")
    if os.path.exists(h5):
        os.remove(h5)
    summary, far = {}, {}
    for name, ka, pol in CASES:
        t0 = time.time()
        k = case_run(make_case(shape(name), ka, pol), nthreads=8, threads=4)
        cid = h5io.write(h5, k)
        d, s, g = k["delta"], k["verification"], k["nystrom"]["indicators"]
        label = f"{name}_ka{ka:g}_{pol}"
        o = dict(case_id=cid, tier=s["tier"], tier_far=s["tier_far"], tier_near=s["tier_near"], error_bar=s["error_bar"],
                 N=k["solvers"]["nystrom"]["N"], M0=k["solvers"]["nystrom"]["M0"], delta_self=d["self"], delta_self_coarse=d["self_coarse"], delta_eta=d["eta"],
                 indicators={a: g[a] for a in ("optical", "S_unitarity", "reciprocity", "interior_curve", "endpoints", "band_tail", "kappa")},
                 gates_passed=s["gates_passed"], time_s=time.time() - t0)
        if "exact" in d:
            o.update(delta_exact=d["exact"], tau=d["tau"], fem_true_error=d["fem_exact"], tier1_formula_bar=d["tier1_formula"], delta_cross=d["cross_tier0"],
                     tier1_formula_covers=bool(all(d["tier1_formula"][f] >= d["exact"][f] for f in d["tier1_formula"])))      # per field (far, near)
        else:
            o.update(delta_cross=d["cross"], delta_F=d["F"])
        o["delta_F_detail"] = {e: dict(far=x["far"], near=x["near"]) for e, x in d["F_detail"].items()}
        o["fem"] = {a: k["solvers"]["fem"][a] for a in ("ndof", "p", "h", "alpha0", "d_pml", "hp_sev")}
        summary[label] = o
        far[label] = k["nystrom"]["F_extra"][::8]                       # 180 observation angles × 8 incidence angles
        cb = "measured error" if s["tier"] == "tier0" else "estimated upper bound"
        print(f"{label:16s} tier {s['tier']}  bar {s['error_bar']:.2e} ({cb})  δ_s {max(d['self'].values()):.1e}  δ_c {max(o['delta_cross'].values()):.1e}  "
              f"optical {g['optical']:.1e}  S {g['S_unitarity']:.1e}  {o['time_s']:.1f} s", flush=True)
    strictjson.dump(summary, open(os.path.join(OUTPUT, "cpu_test_summary.json"), "w"), indent=1)        # strict JSON (NaN / Inf → null, allow_nan=False)
    np.savez(os.path.join(OUTPUT, "cpu_test_far.npz"), **far)
    return summary, far


def compare(summary, far):
    b = json.load(open(os.path.join(EXPECTED, "cpu_test_summary.json")))
    this = np.load(os.path.join(EXPECTED, "cpu_test_far.npz"))
    all_ok = True
    for et, o in summary.items():
        e = b[et]
        d = []
        d.append(("same tier", o["tier"] == e["tier"] and o["tier_far"] == e["tier_far"] and o["tier_near"] == e["tier_near"], f"{o['tier']} / {e['tier']}"))
        fu = brms(far[et], this[et])
        d.append(("Nystrom far field ≤ 1e-9", fu <= 1e-9, f"{fu:.1e}"))
        d.append(("same ID", o["case_id"] == e["case_id"], o["case_id"]))
        d.append(("gates", bool(o["gates_passed"]), ""))
        if "delta_exact" in o:
            dk = max(o["delta_exact"].values())
            d.append(("Tier 0: measured error ≤ 1e-10", dk + o["tau"] <= 1e-10, f"{dk:.1e}"))
            d.append(("Tier 0: Tier 1 formula covers the measured error in each field", bool(o["tier1_formula_covers"]),
                      ", ".join(f"{f} {o['tier1_formula_bar'][f]:.1e} ≥ {o['delta_exact'][f]:.1e}" for f in o["tier1_formula_bar"])))
        else:
            c, ce = o["error_bar"], e["error_bar"]
            d.append(("Tier 1: bar ≤ 1e-5 and within a factor 10 of expected", c <= 1e-5 and ce / 10 <= c <= ce * 10, f"{c:.1e} / {ce:.1e}"))
        for name, ok, not_ in d:
            all_ok &= bool(ok)
            print(f"  {et:16s} {'PASSED' if ok else 'FAILED'}  {name}  {not_}")
    # strict JSON: the produced summary, the expected summary and the JSON-text attributes in HDF5 must open with a standard parser (no NaN / Infinity);
    # HDF5 must hold no NaN numeric attribute ("not applicable" = null or no attribute; benchmark/strictjson.py)
    n1, h1, _ = strictjson.file_check(os.path.join(OUTPUT, "cpu_test_summary.json"))
    n2, h2, _ = strictjson.file_check(os.path.join(EXPECTED, "cpu_test_summary.json"))
    h5 = strictjson.h5_check(os.path.join(OUTPUT, "cpu_test.h5"))
    strict = (h1 + h2 + h5["json_error"] + h5["numeric_inf_nan"] == 0)
    all_ok &= strict
    print(f"  {'all outputs':16s} {'PASSED' if strict else 'FAILED'}  strict JSON (summary, expected, HDF5 attributes)  "
          f"invalid {h1 + h2} / {n1 + n2} documents, {h5['json_error']} / {h5['json_attr']} attributes; NaN numeric attributes {h5['numeric_inf_nan']} / {h5['numeric_attr']}")
    return all_ok


if __name__ == "__main__":
    t0 = time.time()
    summary, far = run()
    if "--write" in sys.argv:
        os.makedirs(EXPECTED, exist_ok=True)
        strictjson.dump(summary, open(os.path.join(EXPECTED, "cpu_test_summary.json"), "w"), indent=1)
        np.savez(os.path.join(EXPECTED, "cpu_test_far.npz"), **far)
        print(f"expected output written ({time.time() - t0:.0f} s)")
        sys.exit(0)
    ok = compare(summary, far)
    print(f"CPU TEST RUN: {'PASSED' if ok else 'FAILED'}  ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok else 1)
